import argparse
import json
import sys
import os
import pdb 
from PIL import Image
import random

import numpy as np
from tqdm import tqdm
import cv2
import multiprocessing as mlp
from pcd_hoi4d.pixel2category import get_mask_and_label
from pcd_hoi4d.scene2frame import get_foreground_depths_and_labels
import random
from scipy.spatial.transform import Rotation as Rt

import open3d as o3d

from hoi4d_tool import read_rtd, num2d, transform_vec2mat, objpose2mseg, get_class
from pcd_hoi4d.scene2frame import scene2pcd

from cotracker_utils import _sample_depth_at_uv, _union_masks_by_ids, _sample_uv_per_id, _sample_uv_from_mask,\
_query_tensor_from_uv, _backproject_uvd_to_xyz, _to_base_camera, _maybe_gripperify_pid_by_uv, HandCoTracker, CoTrackerConfig

# from utils.util import save_pickle

################################################################################
# Intrusive additions are decoupled into intrusive_hand.py for easier debugging.
################################################################################

from intrusive_hand import (
    HandIdInferer,
    HandIdInferConfig,
    GripperifyConfig,
    HandTrajConfig,
    gripperify_hand_points,
    build_hand_pointcloud_sequence,
    build_hand_kpst_by_nn,
    filter_spcd_keep_obj_and_hand,
    compute_confident_mask_by_warp,
    parse_int_list,
    gripperify_hand_pid_by_xyz,
    gripperify_hand_keep_idx_by_xyz,
    sample_points,
    _semantic_hand_motion_labels,
    _rows_by_mseg_ids,
    _nn_dist
)

# -----------------------------------------------------------------------------
# Intrusive hand-id selection logic (explicit override vs. inference)
# -----------------------------------------------------------------------------

ac_actions = [
    "open", "carry", "close", "smash", "push", "pull", "dump",
    "pick up", "pickup", "put down", "putdown", 
    "turn on", "turnon",  "cut", 
    "paper-cut",
    "carry both hands", "carrybothhands"
]

# Ignore: un-chosen actions
uc_actions = [
    "binding", "dig", "decap", "stop", "press", 
    "grasp"  # eg. bucket
]

# Flag: un-activate actions
ua_actions = [
    "rest", "look around", "read", "go", "sit", "squat",
    "reach out", "reachout"
]

cls_name = {
    'C1': 'Toy Car', 'C2': 'Mug', 'C3': 'Laptop', 'C4': 'Storage Furniture',
    'C5': 'Bottle', 'C6': 'Safe', 'C7': 'Bowl', 'C8': 'Bucket', 'C9': 'Scissors',
    'C11': 'Pliers', 'C12': 'Kettle', 'C13': 'Knife', 'C14': 'Trash Can',
    'C17': 'Lamp', 'C18': 'Stapler', 'C20': 'Chair'
}
large_static_multipart = ['Storage Furniture', 'Laptop', 'Safe', 'Trash Can', 'Bucket']

# CUDA_VISIBLE_DEVICES=0 python label_gen.py --data_root /media/ljx/UBU/data/HOI4D/HOI4D_release \
# --anno_root /media/ljx/UBU/data/HOI4D/HOI4D_annotations --idx_file /media/ljx/UBU/data/HOI4D/HOI4D-Instructions/release.txt\
# --output_root "/home/ljx/文档/work/general_flow/process_data/HOI4D"

def main_step1_clips_gen(args):

    def get_st_time(action, mark_type):
        if mark_type == 0:
            return action['startTime']
        elif mark_type == 1:
            return action['hdTimeStart']
        
    def get_ed_time(action, mark_type):
        if mark_type == 0:
            return action['endTime']
        elif mark_type == 1:
            return action['hdTimeEnd']

    with open(args.idx_file, "r") as fp:
        idx_list = fp.readlines()
    idx_list = [idx.strip() for idx in idx_list]

    clip_list = []

    for idx in tqdm(idx_list):
        fp = os.path.join(args.anno_root, idx, "action/color.json")
        with open(fp, "r") as fp_json:
            actions = json.load(fp_json)

        # There are 104 video's fps=30 & duration=10.0 , while others fps=15 & duration=20.0

        if 'duration' in actions['info'].keys():
            duration_t = actions['info']['duration']
        elif 'Duration' in actions['info'].keys():
            duration_t = actions['info']['Duration']
        else:
            raise ValueError(f"duration not in clip, idx={idx}: {actions['info']}")
        
        if duration_t != 20:
            fps = 30
        else:
            fps = 15

        if 'events' in actions.keys():
            actions = actions['events']
            mark_type = 0   # {'filePath', 'info', 'events'}
        elif 'markResult' in actions.keys():
            actions = actions['markResult']['marks']
            mark_type = 1   # {'markResult', 'info', 'workload'}
        else:
            raise ValueError(f"Unknown mark type. Keys={actions.keys()}")

        for idx_action, action in enumerate(actions):
            clip = {'index': idx}
            event = action['event'].lower()
            if event not in ac_actions:
                continue
            clip['action'] = event
            clip['object'] = cls_name[get_class(idx)]
            clip['trj_start'] = int(np.max([0, int(get_st_time(action, mark_type) * fps)]))
            clip['trj_end'] = int(np.min([int(get_ed_time(action, mark_type) * fps), 299]))    # each sequence has 300 frames in HOI4D.
            clip['img_pos'] = clip['trj_start']
            clip['fps'] = fps

            idx_pre = idx_action
            pre_act_list = []
            while idx_pre > 0 and (actions[idx_pre-1]['event'].lower() in ua_actions):
                idx_pre = idx_pre - 1
                pre_act_list.append(actions[idx_pre]['event'].lower())
            clip['img_pre'] = int(np.max([0, int(get_st_time(actions[idx_pre], mark_type) * fps)]))
            clip['pre_act_list'] = pre_act_list

            clip_list.append(clip)
    

    # Debug: keep only a few clips for quick end-to-end testing
    if getattr(args, 'debug', False):
        # deterministic but still representative: shuffle then keep first N
        rng = np.random.default_rng(getattr(args, 'debug_seed', 0))
        rng.shuffle(clip_list)
        clip_list = clip_list[:max(0, int(getattr(args, 'debug_n_clips', 2)))]
        print(f"[DEBUG] Keeping {len(clip_list)} clips for step1.")

    if not os.path.exists(args.output_root):
        os.mkdir(args.output_root)

    fp = os.path.join(args.output_root, 'step1_clips.json')
    with open(fp, 'w') as f:
        json.dump(clip_list, f, indent=4)
    

def main_step2_trajs_gen(args):

    with open(args.output_root + "/step1_clips.json", "r") as fp:
        org_clip_list = json.load(fp)
    print("Total number of step1_clips: ", len(org_clip_list))

    zero_rot = np.array([0,0,0])

    clip_list = []

    for idx_clip, org_clip in tqdm(enumerate(org_clip_list)):

        ################################ Init ##############################
        obj_pose_root = os.path.join(args.anno_root, org_clip['index'], 'objpose')
        
        camera_fp = os.path.join(args.anno_root, org_clip['index'], '3Dseg', 'output.log')
        outCam = o3d.io.read_pinhole_camera_trajectory(camera_fp).parameters

        traj_st = org_clip['trj_start']
        traj_ed = org_clip['trj_end']
        img_pos = org_clip['img_pos']
        img_pre = org_clip['img_pre']
        fps = org_clip['fps']

        # trajectory clip sampling
        clip_duration = int(args.clip_duration * fps)
        clip_interval = int(args.aft_clip_interval * fps)
        # pre sampling
        if img_pos - img_pre < args.pre_sample:  
            if img_pos == img_pre: 
                pre_idx_st = []
            else:
                pre_idx_st = [iii for iii in range(img_pre, img_pos)]
        else:
            pre_idx_st = np.linspace(0, 1.0, args.pre_sample + 1).tolist()[:-1]
            pre_idx_st = [img_pre + int((img_pos - img_pre) * idx) for idx in pre_idx_st]
        if traj_ed - traj_st < clip_duration:
            traj_clip_idx = [(pre_idx_st[i], traj_st, traj_ed) for i in range(len(pre_idx_st))]
        else:
            traj_clip_idx = [(pre_idx_st[i], traj_st, traj_st + clip_duration) for i in range(len(pre_idx_st))]
        # aft sampling
        if traj_ed - traj_st < clip_duration:
            traj_clip_idx.append((img_pos, traj_st, traj_ed))
        else:
            current = traj_st
            while current + clip_duration <= traj_ed:
                traj_clip_idx.append((current, current, current + clip_duration))
                current = current + clip_interval

            if traj_clip_idx[-1][0] + clip_duration != traj_ed:
                last_st = traj_ed - clip_duration
                traj_clip_idx.append((last_st, last_st, traj_ed))

        for st, traj_st_real, traj_ed_real in traj_clip_idx:
            if traj_ed_real - traj_st_real < args.traj_len:
                continue
            traj_idx = np.linspace(traj_st_real, traj_ed_real, args.traj_len + 1).tolist()
            traj_idx = [int(idx) for idx in traj_idx]

            # Coordination Adjustment (Base_Prepare)
            camera_ex_base = outCam[st].extrinsic
            obj_pose_list = []

            for iiii, traj in enumerate(traj_idx):
                fp = os.path.join(obj_pose_root, f"{traj}.json")
                if os.path.exists(fp):
                    obj_pose = json.load(open(fp, 'r'))
                else:
                    fp = os.path.join(obj_pose_root, num2d(traj)+".json")
                    obj_pose = json.load(open(fp, 'r'))
                if "dataList" in obj_pose.keys():
                    obj_pose = obj_pose["dataList"]
                else:
                    obj_pose = obj_pose["objects"]

                # Coordination Adjustment (Matrix_Prepare)
                camera_ex = outCam[traj].extrinsic
                coord_adjustment = camera_ex_base @ np.linalg.inv(camera_ex)
                    
                n_object = len(obj_pose)
                obj_pose_timestamp = []
                for obj_i in range(n_object):
                    anno = obj_pose[obj_i]
                    rot, trans, _ = read_rtd(anno)

                    # Coordination Adjustment (Final Adjust, from Future to Current)
                    trans = (coord_adjustment @ 
                            np.concatenate([trans, np.ones([1])], axis=0).reshape(4, 1))[:3, 0]

                    obj_pose_timestamp.append({
                        "id": anno['id'],
                        "label": anno['label'],
                        "rot": rot, "trans": trans
                    })
                obj_pose_list.append(obj_pose_timestamp)
                
            final_obj_trans_list = []
            
            for i in range(n_object):
                
                trans_pose_list = []
                rot_current, trans_current = obj_pose_list[0][i]["rot"], obj_pose_list[0][i]["trans"]
                trans_pose_list = [(zero_rot, trans_current)]
                
                for idx in range(len(obj_pose_list) - 1):
                    rot_next, trans_next = obj_pose_list[idx+1][i]["rot"], obj_pose_list[idx+1][i]["trans"]
                    rot_diff = Rt.from_rotvec(rot_next) * (Rt.from_rotvec(rot_current).inv())
                    rot_diff = rot_diff.as_rotvec()

                    trans_pose_list.append((rot_diff, trans_next))


                final_obj_trans_list.append({
                    "id": obj_pose_list[0][i]["id"],
                    "label": obj_pose_list[0][i]["label"],
                    "camera_coord_rot_diff": [transf[0].tolist() for transf in trans_pose_list],
                    "camera_coord_trans": [transf[1].tolist() for transf in trans_pose_list]
                })

            clip = {
                'id': len(clip_list),
                'index': org_clip['index'],
                'img': st,
                'action': org_clip['action'],
                'object': org_clip['object'],
                'traj_idx': traj_idx,
                'camera_coord_transformation': final_obj_trans_list
            }
            clip_list.append(clip)

    fp = os.path.join(args.output_root, 'step2_clips_transformation.json')

    with open(fp, 'w') as f:
        json.dump(clip_list, f, indent=4)


def proc_step3_masks_gen(start_idx, end_idx, org_clip_list, args):

    def save_mask(mask, output_dir_fp, obj_id, traj_id):
        save_mask_fp = os.path.join(output_dir_fp, f"mask_obj{obj_id}traj{traj_id}.png")
        mask_image = Image.fromarray(np.uint8(mask.astype(np.uint8) * 255), 'L')
        mask_image.save(save_mask_fp)

    os.makedirs(os.path.join(args.output_root, "data"), exist_ok=True)
    print("Total number of step2_clips_trans: ", len(org_clip_list))

    # Intrinsics (same as your original)
    camera_in = o3d.camera.PinholeCameraIntrinsicParameters.Kinect2ColorCameraDefault
    camera_intrinsic = o3d.camera.PinholeCameraIntrinsic(camera_in)
    camera_in = camera_intrinsic.intrinsic_matrix
    camera_in_inv = np.linalg.inv(camera_in)

    for idx_clip_info, org_clip in tqdm(enumerate(org_clip_list[start_idx:end_idx])):

        idx_clip = start_idx + idx_clip_info

        if org_clip['index'] == 'ZY20210800004/H4/C5/N15/S56/s02/T1':
            continue

        img_idx = int(org_clip['img'])
        output_dir_fp = os.path.join(args.output_root, "data", str(idx_clip))
        cls = get_class(org_clip['index'])

        if cls == 'C8' or cls =='C20':
            continue

        
        rgb_dir = os.path.join(args.data_root, org_clip['index'], 'align_rgb')
        mx_img_idx = len(os.listdir(rgb_dir)) - 1



        # camera trajectory
        camera_fp = os.path.join(args.anno_root, org_clip['index'], '3Dseg', 'output.log')
        outCam = o3d.io.read_pinhole_camera_trajectory(camera_fp).parameters

        # ----------------------------
        # build traj frames (NO T_guess): forward + backward within mask_filter_len
        # ----------------------------
        n_fwd = int(np.min([args.mask_filter_len, mx_img_idx - img_idx]))
        traj_frames = [img_idx + i for i in range(n_fwd + 1)]
        n_bwd = int(np.min([args.mask_filter_len, img_idx]))
        traj_frames += [img_idx - i for i in range(1, n_bwd + 1)]
        traj_frames = [int(fr) for fr in traj_frames if 0 <= int(fr) < len(outCam)]
        if len(traj_frames) < 2:
            continue

        camera_ex_base = outCam[traj_frames[0]].extrinsic

        # ----------------------------
        # collect per-frame masks/depths/extrinsics
        # ----------------------------
        per_frame_masks = []   # list of (masks, labels)
        per_frame_depths = []  # list aligned to masks
        per_frame_ex = []      # per-frame camera extrinsic (4x4)

        msk_dir = os.path.join(args.anno_root, org_clip['index'], '2Dseg')
        folder_name = os.listdir(msk_dir)[0]

        ok = True
        for fr in traj_frames:
            msk_fp_t = os.path.join(msk_dir, folder_name, f'{num2d(fr)}.png')
            dpt_fp_t = os.path.join(args.data_root, org_clip['index'], 'align_depth', f'{num2d(fr)}.png')
            if (not os.path.exists(msk_fp_t)) or (not os.path.exists(dpt_fp_t)):
                ok = False
                break

            masks, labels = get_mask_and_label(msk_fp_t)
            depths = get_foreground_depths_and_labels(dpt_fp_t, msk_fp_t, masks)

            per_frame_masks.append((masks, labels))
            per_frame_depths.append(depths)
            per_frame_ex.append(outCam[fr].extrinsic)

        if not ok or len(per_frame_masks) < 2:
            continue



        # ----------------------------
        # Active object ids from step2 transformation
        # ----------------------------
        transformation = org_clip['camera_coord_transformation']
        active_obj_ids = []
        obj_has = []

        for obj in transformation:
            obj_name = obj['label']
            if obj_name in obj_has:
                continue
            mseg_info = objpose2mseg(cls, obj_name, num=0)
            if not mseg_info:
                continue
            obj_mseg_idx, obj_mseg_part = mseg_info
            active_obj_ids.append(int(obj_mseg_idx))
            obj_has.append(obj_name)

        if len(active_obj_ids) == 0:
            continue

        # if not os.path.exists(output_dir_fp):
        #     os.mkdir(output_dir_fp)

        # ----------------------------
        # Step3: confident mask for each active object id
        # (warp masks from other frames back to base and AND)
        # ----------------------------
        for mid in active_obj_ids:
            mask_obj = compute_confident_mask_by_warp(
                target_ids=[int(mid)],
                per_frame_masks=per_frame_masks,
                per_frame_depths=per_frame_depths,
                camera_in=camera_in,
                camera_in_inv=camera_in_inv,
                depth_metric=args.depth_metric,
                camera_ex_base=camera_ex_base,
                per_frame_camera_ex=per_frame_ex,
                base_mask_override=None,
                dilate_px=int(getattr(args, 'obj_confident_dilate_px', 0)),  # 你愿意也可以加一点点
            )
            if mask_obj is None or int(mask_obj.sum()) == 0:
                continue

            np.save(os.path.join(output_dir_fp, f"confident_mask_{int(mid)}.npy"), mask_obj.astype(np.uint8))
            save_mask(mask_obj.astype(np.uint8), output_dir_fp, int(mid), -1)

        # ----------------------------
        # Step3: confident hand mask (按你原逻辑：semantic==47 的 motion ids)
        # ----------------------------
        hand_ids = _semantic_hand_motion_labels(cls)
        if hand_ids is not None and len(hand_ids) > 0:
            mask_hand = compute_confident_mask_by_warp(
                target_ids=[int(x) for x in hand_ids],
                per_frame_masks=per_frame_masks,
                per_frame_depths=per_frame_depths,
                camera_in=camera_in,
                camera_in_inv=camera_in_inv,
                depth_metric=args.depth_metric,
                camera_ex_base=camera_ex_base,
                per_frame_camera_ex=per_frame_ex,
                base_mask_override=None,
                dilate_px=int(getattr(args, 'hand_confident_dilate_px', 1)),
            )
            if mask_hand is not None and int(mask_hand.sum()) > 0:
                np.save(os.path.join(output_dir_fp, "confident_mask_hand.npy"), mask_hand.astype(np.uint8))
                save_mask(mask_hand.astype(np.uint8), output_dir_fp, "hand", -1)


import torch
def proc_step4_kpsts_gen(start_idx, end_idx, org_clip_list, json_fp, args):
    """
    Step4 (Decoupled):
      - Object: same as official (uses camera_coord_transformation)
      - Hand: CoTracker 2D tracking -> lift to 3D with depth+K -> transform to base camera with extrinsics
    """

    clip_list = []

    camera_in = o3d.camera.PinholeCameraIntrinsicParameters.Kinect2ColorCameraDefault
    camera_intrinsic = o3d.camera.PinholeCameraIntrinsic(camera_in)
    K = camera_intrinsic.intrinsic_matrix.astype(np.float32)
    K_inv = np.linalg.inv(K).astype(np.float32)
    zero_trans = np.array([0, 0, 0], dtype=np.float32)

    camera_in_mat = camera_intrinsic.intrinsic_matrix
    camera_in_inv = np.linalg.inv(camera_in_mat)

    hand_tracker = getattr(args, "hand_tracker", None)
    if hand_tracker is None:
        print("[WARN] args.kps_tracker is None -> will skip hand CoTracker. Objects still generated.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for idx_clip_info, org_clip in tqdm(enumerate(org_clip_list[start_idx:end_idx])):
        idx_clip = int(idx_clip_info + start_idx)

        if org_clip['index'] == 'ZY20210800004/H4/C5/N15/S56/s02/T1':
            continue

        img_idx = int(org_clip['img'])
        cls = get_class(org_clip['index'])

        rgb_dir = os.path.join(args.data_root, org_clip['index'], 'align_rgb')
        dpt_dir = os.path.join(args.data_root, org_clip['index'], 'align_depth')
        msk_dir = os.path.join(args.anno_root, org_clip['index'], '2Dseg')
        folder_name = os.listdir(msk_dir)[0]

        rgb_fp = os.path.join(rgb_dir, f'{num2d(img_idx)}.jpg')
        dpt_fp = os.path.join(dpt_dir, f'{num2d(img_idx)}.png')
        msk_fp = os.path.join(msk_dir, folder_name, f'{num2d(img_idx)}.png')

        output_dir_fp = os.path.join(args.output_root, "data", str(idx_clip))
        os.makedirs(output_dir_fp, exist_ok=True)

        camera_fp = os.path.join(args.anno_root, org_clip['index'], '3Dseg', 'output.log')
        outCam = o3d.io.read_pinhole_camera_trajectory(camera_fp).parameters

        spcd = scene2pcd(args, cls, rgb_fp, dpt_fp, msk_fp, camera_in, output_dir_fp)
        if spcd is None:
            continue
        try:
            np.save(os.path.join(output_dir_fp, 'pcd.npy'), spcd)
        except Exception:
            pass

        clip = {
            'id': idx_clip,
            'index': org_clip['index'],
            'action': org_clip['action'],
            'object': org_clip['object'],
            'img': img_idx,
            'kpst_part': [],
        }

        kpst_traj_list = []
        kpst_pid_list = []

        transformation = org_clip['camera_coord_transformation']
        obj_has = []
        active_obj_ids = []

        # 1) Object kpst (same as official)

        
        for obj in transformation:
            obj_name = obj['label']
            if obj_name in obj_has:
                continue

            mseg_info = objpose2mseg(cls, obj_name, num=0)
            if not mseg_info:
                continue
            obj_mseg_idx, obj_mseg_part = mseg_info

            filtered_rows = spcd[np.abs(spcd[:, 6] - float(obj_mseg_idx)) <= 0.01]
            if filtered_rows.shape[0] <= 0:
                continue



            rot_diff_l = obj['camera_coord_rot_diff']
            trans_l = obj['camera_coord_trans']
            if rot_diff_l is None or trans_l is None or len(rot_diff_l) < 2:
                continue

            kps = filtered_rows[:, :3].astype(np.float32)
            kpst = [kps]

            kps_h = np.concatenate(
                [kps - np.array(trans_l[0], dtype=np.float32),
                 np.ones((kps.shape[0], 1), dtype=np.float32)],
                axis=1
            )

            obj_has.append(obj_name)
            active_obj_ids.append(int(obj_mseg_idx))
            kpst_pid_list.append(np.ones((kps.shape[0], 1), dtype=np.float32) * float(obj_mseg_idx))
            clip['kpst_part'].append(obj_mseg_part)

            for it in range(len(rot_diff_l) - 1):
                rot_diff = np.array(rot_diff_l[it + 1], dtype=np.float32)
                trans_pose = np.array(trans_l[it + 1], dtype=np.float32)

                transformation_matrix = transform_vec2mat(rot_diff, zero_trans).astype(np.float32)
                kps_future = (transformation_matrix @ kps_h.T).T
                kps_future = kps_future[:, :3] + trans_pose.reshape(1, 3)
                kpst.append(kps_future.astype(np.float32))

            kpst = np.stack(kpst, axis=1).astype(np.float32)  # (Nobj,T,3)
            kpst_traj_list.append(kpst)

        if len(kpst_traj_list) == 0:
            continue

        kpst_traj = np.concatenate(kpst_traj_list, axis=0).astype(np.float32)      # (Nobj,T,3)
        kpst_part_id = np.concatenate(kpst_pid_list, axis=0).astype(np.float32)    # (Nobj,1)
        T_obj = int(kpst_traj.shape[1])

        #  关键：ref_obj_xyz0 在这里就能拿到（此时 kpst_traj 只有物体点）
        # ref_obj_xyz0 = kpst_traj[:, 0, :].copy()   # (Nobj,3)

        # 2) Hand kpst via CoTracker (decoupled)
        hand_tracker = getattr(args, "hand_tracker", None)
        if hand_tracker is not None and T_obj >= 2:

            T_obj = int(T_obj)
            T_track = max(int(getattr(args, "hand_track_len", 16)), T_obj)
            n_hand = int(getattr(args, "hand_n_points", 256))

            rgb_dir = os.path.join(args.data_root, org_clip['index'], 'align_rgb')
            dpt_dir = os.path.join(args.data_root, org_clip['index'], 'align_depth')

            max_fr = min(
                len(outCam) - 1,
                len(os.listdir(rgb_dir)) - 1,
                len(os.listdir(dpt_dir)) - 1,
            )
            traj_frames = [img_idx + i for i in range(T_track) if (img_idx + i) <= max_fr]
            if len(traj_frames) >= T_obj:

                video = np.stack(
                    [cv2.imread(os.path.join(rgb_dir, f"{num2d(fr)}.jpg"))[:, :, ::-1] for fr in traj_frames],
                    axis=0
                )
                depths = [cv2.imread(os.path.join(dpt_dir, f"{num2d(fr)}.png"), cv2.IMREAD_UNCHANGED) for fr in traj_frames]
                ex_list = [outCam[fr].extrinsic for fr in traj_frames]
                ex_base = ex_list[0]

                hand_ids = parse_int_list(getattr(args, "hand_mseg_ids", ""), default=[])
                if len(hand_ids) == 0:
                    hand_ids = _semantic_hand_motion_labels(cls)

                if hand_ids is not None and len(hand_ids) > 0:
                    msk_dir = os.path.join(args.anno_root, org_clip['index'], '2Dseg')
                    folder_name = os.listdir(msk_dir)[0]
                    msk_fp_0 = os.path.join(msk_dir, folder_name, f'{num2d(traj_frames[0])}.png')

                    masks0, labels0 = get_mask_and_label(msk_fp_0)
                    _, id2mask0 = _union_masks_by_ids(masks0, labels0, hand_ids)
                    if id2mask0 is not None:
                        uv0, pid0 = _sample_uv_per_id(
                            id2mask=id2mask0,
                            target_ids=hand_ids,
                            n_total=n_hand,
                            seed=int(getattr(args, "debug_seed", 0)) + idx_clip,
                        )

                        if uv0 is not None and uv0.shape[0] > 0:
                            tracks_uv, vis = hand_tracker.track_2d(video, uv0.astype(np.int32), vis_dir=output_dir_fp)
                            if tracks_uv is not None and tracks_uv.shape[0] >= T_obj:

                                hand_masks = []
                                msk_dir = os.path.join(args.anno_root, org_clip['index'], '2Dseg')
                                folder_name = os.listdir(msk_dir)[0]
                                for fr in traj_frames:
                                    msk_fp_t = os.path.join(msk_dir, folder_name, f'{num2d(fr)}.png')
                                    masks_t, labels_t = get_mask_and_label(msk_fp_t)
                                    union_t, _ = _union_masks_by_ids(masks_t, labels_t, hand_ids)
                                    if union_t is None:
                                        union_t = np.zeros(depths[0].shape[:2], dtype=np.uint8)
                                    hand_masks.append(union_t.astype(np.uint8))

                                hand_kpst = hand_tracker.lift_tracks_to_3d(
                                    tracks_uv=tracks_uv,
                                    depths=depths,
                                    K_inv=camera_in_inv,
                                    K=camera_in_mat,
                                    depth_metric=float(args.depth_metric),
                                    ex_base=ex_base,
                                    ex_list=ex_list,
                                    hand_masks=hand_masks,
                                    erode_iter=10,
                                    mask_uv_win=0,
                                    jump_th=0.10,
                                )[:, :T_obj, :].astype(np.float32)

                                # ✅ lift 内部筛掉的点，同步筛 pid0
                                keep = hand_tracker.last_keep_idx
                                pid0 = pid0[keep]

                                #  gripperify：基于 3D + ref_obj_xyz0，返回 keep_idx（手点行索引）
                                # if getattr(args, "gripperify_hand", True) and ref_obj_xyz0 is not None and ref_obj_xyz0.shape[0] > 0:
                                #     keep_idx = gripperify_hand_keep_idx_by_xyz(
                                #         hand_xyz0=hand_kpst[:, 0, :],
                                #         ref_obj_xyz0=ref_obj_xyz0,
                                #         tau_q=float(getattr(args, "gripper_tau_q", 0.10)),
                                #         min_pts=int(getattr(args, "gripper_min_pts", 80)),
                                #         fallback_q=float(getattr(args, "gripper_fallback_q", 0.20)),
                                #         enforce_balance=True,
                                #         rng_seed=0,
                                #     )
                                #     hand_kpst = hand_kpst[keep_idx, :, :]
                                #     pid0 = pid0[keep_idx]

                                spcd_filtered = None
                                hand_rows_gripper = None

                                if getattr(args, "filter_spcd_after_gripperify", True):

                                    # 1) dense object union only for computing distances (NOT for output filtering)
                                    obj_rows_dense = _rows_by_mseg_ids(spcd, active_obj_ids, tol=0.01)
                                    obj_dense_xyz0 = obj_rows_dense[:, :3].astype(np.float32)

                                    # 2) dense hand from spcd (this is what we will replace)
                                    hand_rows_dense = _rows_by_mseg_ids(spcd, hand_ids, tol=0.01)
                                    hand_dense_xyz0 = hand_rows_dense[:, :3].astype(np.float32)

                                    # 3) gripperify dense hand by dense object
                                    if getattr(args, "gripperify_hand", True) and hand_dense_xyz0.shape[0] > 0 and obj_dense_xyz0.shape[0] > 0:
                                        keep_dense = gripperify_hand_keep_idx_by_xyz(
                                            hand_xyz0=hand_dense_xyz0,
                                            ref_obj_xyz0=obj_dense_xyz0,
                                            tau_q=float(getattr(args, "gripper_tau_q_dense", getattr(args, "gripper_tau_q", 0.10))),
                                            min_pts=int(getattr(args, "gripper_min_pts_dense", 500)),
                                            fallback_q=float(getattr(args, "gripper_fallback_q", 0.20)),
                                            enforce_balance=False,
                                            rng_seed=0,
                                        )
                                        hand_rows_gripper = hand_rows_dense[keep_dense]
                                    else:
                                        hand_rows_gripper = hand_rows_dense

                                    # 4) IMPORTANT: remove only HAND rows from original spcd, keep everything else (background included)
                                    # build hand mask over spcd rows
                                    tol = 0.01
                                    hand_mask = np.zeros((spcd.shape[0],), dtype=bool)
                                    for _id in hand_ids:
                                        hand_mask |= (np.abs(spcd[:, 6] - float(_id)) <= tol)

                                    spcd_wo_hand = spcd[~hand_mask]

                                    # 5) new spcd = (all non-hand points) + (gripperified hand points)
                                    spcd_filtered = np.concatenate([spcd_wo_hand, hand_rows_gripper], axis=0)

                                    # 6) overwrite pcd.npy with background kept
                                    if getattr(args, "overwrite_pcd_npy", True):
                                        np.save(os.path.join(output_dir_fp, 'pcd.npy'), spcd_filtered)
                                    

                                    if (spcd_filtered is not None) and getattr(args, "query_must_be_in_spcd", True):

                                        ref_xyz = hand_rows_gripper[:, :3].astype(np.float32)  # 只允许落在夹爪化的手点上
                                        q_xyz0 = hand_kpst[:, 0, :].astype(np.float32)

                                        d = _nn_dist(q_xyz0, ref_xyz)
                                        th = float(getattr(args, "query_in_spcd_nn_th", 0.012))
                                        keep_q = np.where(d <= th)[0]

                                        hand_kpst = hand_kpst[keep_q, :, :]
                                        pid0 = pid0[keep_q]


                                # append
                                kpst_traj = np.concatenate([kpst_traj, hand_kpst], axis=0)
                                kpst_part_id = np.concatenate([kpst_part_id, pid0.astype(np.float32)], axis=0)

                                clip['kpst_part'].append(
                                    "Hand-Gripper-CoTracker" if getattr(args, "gripperify_hand", False) else "Hand-CoTracker"
                                )

        kpst_dis = np.linalg.norm(kpst_traj[:, 0, :] - kpst_traj[:, -1, :], axis=1)

        if org_clip['object'] in large_static_multipart:
            shake_idx = np.where(kpst_dis < args.static_threshold)[0]
        else:
            shake_idx = np.where(kpst_dis < args.static_threshold / 8.0)[0]

        if shake_idx.shape[0] > 0:
            relative_kpst = kpst_traj - kpst_traj[:, 0:1, :]
            shaking_fixed = relative_kpst[shake_idx, :, :].mean(axis=0, keepdims=True)
            kpst_traj = kpst_traj - shaking_fixed

        np.save(os.path.join(output_dir_fp, 'kpst_traj.npy'), kpst_traj.astype(np.float32))
        np.save(os.path.join(output_dir_fp, 'kpst_part_id.npy'), kpst_part_id.astype(np.float32))

        clip_list.append(clip)

    fp = os.path.join(json_fp, f'step3_clips_kpst_{start_idx}_{end_idx-1}.json')
    with open(fp, 'w') as f:
        json.dump(clip_list, f, indent=4)






def main_step34_kpst_gen(args):

    def step34_gather(start_idx, end_idx, org_clip_list, json_fp, args):
        proc_step3_masks_gen(start_idx, end_idx, org_clip_list, args)  
        proc_step4_kpsts_gen(start_idx, end_idx, org_clip_list, json_fp, args)

    os.makedirs(args.output_root, exist_ok=True)
    with open(args.output_root + "/step2_clips_transformation.json", "r") as fp:
        org_clip_list = json.load(fp)
    print("Total number of step2_clips_trans: ", len(org_clip_list))

    json_fp = os.path.join(args.output_root, "json_cache")
    if not os.path.exists(json_fp):
        os.mkdir(json_fp)

    n_clip = len(org_clip_list)
    numFramesPerThread = np.ceil(n_clip / args.num_threads).astype(np.uint32)
    # numFramesPerThread = np.ceil(args.num_threads).astype(np.uint32)

    if args.num_threads > 1:
        procs = []

        for proc_index in range(args.num_threads):
            startIdx = proc_index * numFramesPerThread
            endIdx = min(startIdx + numFramesPerThread, n_clip)
            print(f"proc-{proc_index}: [startIdx={startIdx}] [endIdx={endIdx}]")
            proc_args = (startIdx, endIdx, org_clip_list, json_fp, args)
            proc = mlp.Process(target=step34_gather, args=proc_args)

            proc.start()
            procs.append(proc)
            # break

        for i in range(len(procs)):
            procs[i].join()

    else:
        step34_gather(0, len(org_clip_list), org_clip_list, json_fp, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--num_threads', type=int, default=10)

    # data paths
    parser.add_argument('--data_root', type=str, default='/media/ljx/UBU/data/HOI4D/HOI4D_release')
    parser.add_argument('--anno_root', type=str, default='/media/ljx/UBU/data/HOI4D/HOI4D_annotations')
    parser.add_argument('--idx_file', type=str, default='/media/ljx/UBU/data/HOI4D/HOI4D-Instructions/release.txt')
    parser.add_argument('--depth_metric', type=float, default=1000.0)

    # image_position sampling & duration
    parser.add_argument('--pre_sample', type=int, default=4)
    parser.add_argument('--aft_clip_interval', type=float, default=0.15)
    parser.add_argument('--clip_duration', type=float, default=1.5)

    # data setting
    parser.add_argument('--traj_len', type=int, default=3)
    parser.add_argument('--voxel_size', type=float, default=0.02)
    parser.add_argument('--obj_erode_iter', type=int, default=2, help='erode inside for object-mask.')
    parser.add_argument('--hand_erode_iter', type=int, default=8, help='erode outside for hand-mask.')
    parser.add_argument('--mask_filter_len', type=int, default=1)
    parser.add_argument('--static_threshold', type=float, default=0.02, help='unit: meter')


    # debug / intrusive options
    parser.add_argument('--debug', action='store_true', help='If set, only generate a small number of clips for quick testing.')
    parser.add_argument('--debug_n_clips', type=int, default=2, help='Number of clips to keep when --debug is set.')
    parser.add_argument('--debug_seed', type=int, default=0, help='Random seed used for sampling points in debug/intrusive mode.')


    # hand-as-gripper + hand trajectory options (Step3/4)
    parser.add_argument('--hand_mseg_ids', type=str, default='')

    parser.add_argument('--hand_n_points', type=int, default=256, help='Number of hand (gripper) points to sprinkle.')
    parser.add_argument('--hand_nn_k', type=int, default=1, help='KNN used for per-timestep correspondence (nearest neighbor).')
    parser.add_argument('--gripperify_hand', action='store_true', help='If set, convert hand point cloud to a 2-finger gripper-like shape.')
    parser.add_argument('--gripper_finger_length', type=float, default=0.06, help='Gripper finger length in meters.')
    parser.add_argument('--gripper_finger_width', type=float, default=0.04, help='Distance between two fingers in meters.')

    # parser.add_argument('--output_root', type=str, default='HOI4D_KPST')
    parser.add_argument('--output_root', type=str, default='/home/ljx/文档/work/general_flow/process_data/debug_data')
    # parser.add_argument('--output_root', type=str, default='/cache0/ycb/kpst/HOI4D_KPST')
    from cotracker.predictor import CoTrackerPredictor
    
    cotracker_model = CoTrackerPredictor(checkpoint='/home/ljx/文档/work/general_flow/tool_repos/co-tracker/checkpoints/cotracker_stride_8_wind_16.pth')
    cotracker_model = cotracker_model.to("cuda").eval()
    args = parser.parse_args()

    # --- wrap with HandCoTracker ---
    args.hand_tracker = HandCoTracker(
        cotracker_model,
        CoTrackerConfig(
            device="cuda",
            depth_win=2,              # depth fallback window
            min_visible_ratio=0.0,    # 先不筛
        )
    )


    main_step1_clips_gen(args)
    main_step2_trajs_gen(args)
    main_step34_kpst_gen(args)

# CUDA_VISIBLE_DEVICES=0 python label_gen.py --data_root /home/ljx/文档/work/general_flow/a \
# --anno_root /home/ljx/文档/work/general_flow/a --idx_file /home/ljx/文档/work/general_flow/a.txt\
# --output_root /home/ljx/文档/work/general_flow/process_data/debug_data



# python /home/ljx/文档/work/general_flow/data/HOI4D/label_gen_intrusive_decoupled.py \
#   --data_root /media/ljx/UBU/data/HOI4D/HOI4D_release \
#   --anno_root /media/ljx/UBU/data/HOI4D/HOI4D_annotations \
#   --idx_file  /media/ljx/UBU/data/HOI4D/HOI4D-Instructions/release.txt \
#   --output_root /home/ljx/文档/work/general_flow/process_data_debug/debug_full_bg \
#   --num_threads 1 \
#   --debug --debug_n_clips 5 --debug_seed 0 \
#   --mask_filter_len 1 \
#   --traj_len 3 \
#   --voxel_size 0.02 \
#   --obj_erode_iter 2 \
#   --hand_erode_iter 8 \
#   --hand_n_points 256 --hand_nn_k 1 \
#   --gripperify_hand \
#   --gripper_finger_length 0.06 \
#   --gripper_finger_width 0.04



# python label_gen_intrusive_decoupled.py \
#   --data_root /media/ljx/UBU/data/HOI4D/HOI4D_release \
#   --anno_root /media/ljx/UBU/data/HOI4D/HOI4D_annotations \
#   --idx_file  /media/ljx/UBU/data/HOI4D/HOI4D-Instructions/release.txt \
#   --output_root /home/ljx/文档/work/general_flow/process_data/debug_data \
#   --num_threads 10 \
#   --mask_filter_len 1 \
#   --traj_len 3 \
#   --voxel_size 0.02 \
#   --obj_erode_iter 2 \
#   --hand_erode_iter 8 \
#   --hand_n_points 256 --hand_nn_k 1 \
#   --gripperify_hand \
#   --gripper_finger_length 0.06 \
#   --gripper_finger_width 0.04
