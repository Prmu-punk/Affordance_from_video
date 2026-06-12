#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""HOI4D lightweight DEBUG pipeline (segmentation + gripper-like hand only).

This is a CLEAN debug version based on your pipeline that ONLY does:
  1) Segment point clouds: keep ONLY {active object parts + hand motion parts} (drop background).
  2) Apply gripper-like hand processing (contact-like subset of hand points).

Everything else (step1 clip mining, step2 camera-coord transformation generation,
output folder layout, per-class limiting / exclusion args) stays conceptually the same.

Example (debug sampling):
  CUDA_VISIBLE_DEVICES=0 python hoi4d_pipeline_debug_seg_gripper.py \
    --data_root /path/to/HOI4D_release \
    --anno_root /path/to/HOI4D_annotations \
    --idx_file  /path/to/release.txt \
    --output_root /tmp/HOI4D_debug \
    --exclude_classes C8,C20 \
    --per_class_limit 2

"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm
import cv2

try:
    import open3d as o3d
except Exception as e:
    raise ImportError("Please install open3d: pip install open3d") from e

from scipy.spatial.transform import Rotation as Rt

# local helpers (same repo layout as your debug script)
from hoi4d_tool import read_rtd, num2d, transform_vec2mat, get_class
from pixel2category import get_mask_and_label

# extracted helpers you already use in your debug script
from data.HOI4D.O2O.O2O_tool.utils_func import (
    _read_json_any,
    _ensure_dir,
    _find_2dseg_png,
    _rgb_path,
    _depth_path,
    _load_rgb,
    _load_depth,
    _semantic_hand_motion_labels,
    _collect_active_mseg_ids,
    _erode_inside,
    _erode_outside,
    _gripper_like_hand,
    _masked_pcd_open3d,
    _adaptive_masked_pcd,
    _save_overlay,
)



# ----------------------------- constants -----------------------------
ac_actions = [
    "open", "close", "push", 
    "pick up", "pickup", "put down", "putdown",
    "turn on", "turnon", "cut",
]

uc_actions = [
    "binding", "dig", "decap", "stop", "press", "grasp",
]

ua_actions = [
    "rest", "look around", "read", "go", "sit", "squat",
    "reach out", "reachout", "paper-cut", "dump",
    "carry both hands", "carrybothhands", "smash", "carry", "pull"
]

cls_name = {
    'C1': 'Toy Car', 'C2': 'Mug', 'C3': 'Laptop', 'C4': 'Storage Furniture',
    'C5': 'Bottle', 'C6': 'Safe', 'C7': 'Bowl', 'C8': 'Bucket', 'C9': 'Scissors',
    'C11': 'Pliers', 'C12': 'Kettle', 'C13': 'Knife', 'C14': 'Trash Can',
    'C17': 'Lamp', 'C18': 'Stapler', 'C20': 'Chair'
}


# ----------------------------- small utils -----------------------------

def _parse_csv_list(s: str) -> List[str]:
    s = (s or "").strip()
    if not s:
        return []
    return [x.strip() for x in s.split(",") if x.strip()]


def _safe_find_2dseg_png(anno_root: str, seq_index: str, frame: int) -> Optional[str]:
    try:
        return _find_2dseg_png(anno_root, seq_index, frame)
    except Exception:
        return None


def _safe_read_json(path: str):
    try:
        return _read_json_any(path)
    except Exception:
        return None


def _dilate(mask_u8: np.ndarray, iters: int) -> np.ndarray:
    if iters <= 0:
        return mask_u8
    kernel = np.ones((3, 3), np.uint8)
    return cv2.dilate(mask_u8, kernel, iterations=int(iters))


def _compute_flying_valid_mask(
    rgb: np.ndarray,
    depth_u16: np.ndarray,
    fp_edge_mm: float,
    fp_rgb_edge: bool,
    fp_rgb_edge_px: int,
    fp_local_mm: float,
) -> np.ndarray:
    """Depth/RGB based validity mask to suppress flying pixels."""
    dep = depth_u16.astype(np.float32)
    valid = (dep > 0)

    if fp_edge_mm > 0:
        gx = np.abs(np.diff(dep, axis=1, prepend=dep[:, :1]))
        gy = np.abs(np.diff(dep, axis=0, prepend=dep[:1, :]))
        edge_d = (gx > fp_edge_mm) | (gy > fp_edge_mm)
        valid &= (~edge_d)

    if fp_local_mm > 0:
        blur = cv2.blur(dep, (3, 3))
        valid &= (np.abs(dep - blur) < fp_local_mm)

    if fp_rgb_edge:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        e = cv2.Canny(gray, 60, 120)
        k = 2 * int(fp_rgb_edge_px) + 1
        if k >= 3:
            e = cv2.dilate(e, np.ones((k, k), np.uint8), iterations=1)
        valid &= (e == 0)

    return valid.astype(np.uint8)


def _apply_valid_to_mask(mask_u8: np.ndarray, valid_u8: Optional[np.ndarray]) -> np.ndarray:
    if valid_u8 is None:
        return mask_u8
    if mask_u8.shape != valid_u8.shape:
        return mask_u8
    return (mask_u8.astype(bool) & valid_u8.astype(bool)).astype(np.uint8)


# ----------------------------- Step1 -----------------------------

def step1_clips_gen(args) -> str:
    def get_st_time(action, mark_type):
        return action['startTime'] if mark_type == 0 else action['hdTimeStart']

    def get_ed_time(action, mark_type):
        return action['endTime'] if mark_type == 0 else action['hdTimeEnd']

    with open(args.idx_file, "r") as fp:
        idx_list = [x.strip() for x in fp.readlines()]

    if args.only_seq is not None:
        idx_list = [x for x in idx_list if x == args.only_seq]

    clip_list = []
    per_cls_cnt: Dict[str, int] = {}

    valid_cls_set = set(cls_name.keys()) if args.only_known_classes else None
    exclude_cls_set = set(_parse_csv_list(args.exclude_classes))

    for idx in tqdm(idx_list, desc="step1"):
        cls = get_class(idx)

        if valid_cls_set is not None and cls not in valid_cls_set:
            continue
        if cls in exclude_cls_set:
            continue
        if args.per_class_limit > 0 and per_cls_cnt.get(cls, 0) >= args.per_class_limit:
            continue

        fp_action = os.path.join(args.anno_root, idx, "action", "color.json")
        actions_all = _safe_read_json(fp_action)
        if actions_all is None:
            continue

        duration_t = actions_all.get('info', {}).get('duration', actions_all.get('info', {}).get('Duration', None))
        if duration_t is None:
            continue
        fps = 30 if duration_t != 20 else 15

        if 'events' in actions_all:
            actions = actions_all['events']
            mark_type = 0
        elif 'markResult' in actions_all:
            actions = actions_all['markResult']['marks']
            mark_type = 1
        else:
            continue

        for idx_action, action in enumerate(actions):
            if args.per_class_limit > 0 and per_cls_cnt.get(cls, 0) >= args.per_class_limit:
                break

            event = str(action.get('event', '')).lower()
            if event in uc_actions:
                continue
            if event not in ac_actions:
                continue

            clip = {'index': idx}
            clip['action'] = event
            clip['object'] = cls_name.get(cls, cls)
            clip['trj_start'] = int(max(0, int(get_st_time(action, mark_type) * fps)))
            clip['trj_end'] = int(min(int(get_ed_time(action, mark_type) * fps), 299))
            clip['img_pos'] = clip['trj_start']
            clip['fps'] = int(fps)

            idx_pre = idx_action
            pre_act_list = []
            while idx_pre > 0 and (str(actions[idx_pre - 1].get('event', '')).lower() in ua_actions):
                idx_pre = idx_pre - 1
                pre_act_list.append(str(actions[idx_pre].get('event', '')).lower())
            clip['img_pre'] = int(max(0, int(get_st_time(actions[idx_pre], mark_type) * fps)))
            clip['pre_act_list'] = pre_act_list

            clip_list.append(clip)
            per_cls_cnt[cls] = per_cls_cnt.get(cls, 0) + 1

            if args.max_total_clips > 0 and len(clip_list) >= args.max_total_clips:
                break

        if args.max_total_clips > 0 and len(clip_list) >= args.max_total_clips:
            break

    _ensure_dir(args.output_root)
    fp_out = os.path.join(args.output_root, 'step1_clips.json')
    with open(fp_out, 'w') as f:
        json.dump(clip_list, f, indent=2)

    print(f"[step1] saved {len(clip_list)} clips -> {fp_out}")
    return fp_out


# ----------------------------- Step2 -----------------------------

def step2_trajs_gen(args) -> str:
    step1_fp = os.path.join(args.output_root, 'step1_clips.json')
    with open(step1_fp, 'r') as fp:
        org_clip_list = json.load(fp)

    zero_rot = np.array([0.0, 0.0, 0.0], dtype=np.float32)

    clip_list = []

    for _idx_clip, org_clip in tqdm(list(enumerate(org_clip_list)), desc="step2"):
        seq_index = org_clip['index']

        obj_pose_root = os.path.join(args.anno_root, seq_index, 'objpose')

        camera_fp = os.path.join(args.anno_root, seq_index, '3Dseg', 'output.log')
        if not os.path.exists(camera_fp):
            continue
        try:
            outCam = o3d.io.read_pinhole_camera_trajectory(camera_fp).parameters
        except Exception:
            continue

        traj_st = int(org_clip['trj_start'])
        traj_ed = int(org_clip['trj_end'])
        img_pos = int(org_clip['img_pos'])
        img_pre = int(org_clip['img_pre'])
        fps = int(org_clip['fps'])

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

        traj_clip_idx = []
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
            if traj_clip_idx and (traj_clip_idx[-1][0] + clip_duration != traj_ed):
                last_st = traj_ed - clip_duration
                traj_clip_idx.append((last_st, last_st, traj_ed))

        for st, traj_st_real, traj_ed_real in traj_clip_idx:
            if traj_ed_real - traj_st_real < args.traj_len:
                continue

            traj_idx = np.linspace(traj_st_real, traj_ed_real, args.traj_len + 1).tolist()
            traj_idx = [int(x) for x in traj_idx]

            # base camera extrinsic
            if st < 0 or st >= len(outCam):
                continue
            camera_ex_base = outCam[st].extrinsic

            # load objpose per frame and adjust to base
            obj_pose_list = []

            for t in traj_idx:
                fp_json = os.path.join(obj_pose_root, f"{t}.json")
                if not os.path.exists(fp_json):
                    fp_json = os.path.join(obj_pose_root, num2d(t) + ".json")
                if not os.path.exists(fp_json):
                    obj_pose_list = []
                    break

                obj_pose = _safe_read_json(fp_json)
                if obj_pose is None:
                    obj_pose_list = []
                    break

                if "dataList" in obj_pose:
                    objs = obj_pose["dataList"]
                else:
                    objs = obj_pose.get("objects", [])

                if t < 0 or t >= len(outCam):
                    obj_pose_list = []
                    break

                camera_ex = outCam[t].extrinsic
                coord_adjustment = camera_ex_base @ np.linalg.inv(camera_ex)

                obj_pose_timestamp = []
                for anno in objs:
                    rot, trans, _ = read_rtd(anno)
                    trans = (coord_adjustment @ np.concatenate([trans, np.ones([1])], axis=0).reshape(4, 1))[:3, 0]
                    obj_pose_timestamp.append({
                        "id": anno.get('id', None),
                        "label": anno.get('label', None),
                        "rot": rot,
                        "trans": trans,
                    })

                obj_pose_list.append(obj_pose_timestamp)

            if len(obj_pose_list) == 0:
                continue

            n_object = len(obj_pose_list[0])
            if n_object == 0:
                continue

            final_obj_trans_list = []
            for i in range(n_object):
                rot_current = obj_pose_list[0][i]["rot"]
                trans_current = obj_pose_list[0][i]["trans"]

                trans_pose_list = [(zero_rot, trans_current)]
                for k in range(len(obj_pose_list) - 1):
                    rot_next = obj_pose_list[k + 1][i]["rot"]
                    trans_next = obj_pose_list[k + 1][i]["trans"]
                    rot_diff = Rt.from_rotvec(rot_next) * (Rt.from_rotvec(rot_current).inv())
                    rot_diff = rot_diff.as_rotvec()
                    trans_pose_list.append((rot_diff, trans_next))

                final_obj_trans_list.append({
                    "id": obj_pose_list[0][i].get("id", None),
                    "label": obj_pose_list[0][i].get("label", None),
                    "camera_coord_rot_diff": [x[0].tolist() for x in trans_pose_list],
                    "camera_coord_trans": [x[1].tolist() for x in trans_pose_list],
                })

            clip_list.append({
                'id': len(clip_list),
                'index': seq_index,
                'img': int(st),
                'action': org_clip['action'],
                'object': org_clip['object'],
                'traj_idx': traj_idx,
                'camera_coord_transformation': final_obj_trans_list,
            })

            if args.max_total_step2 > 0 and len(clip_list) >= args.max_total_step2:
                break

        if args.max_total_step2 > 0 and len(clip_list) >= args.max_total_step2:
            break

    fp_out = os.path.join(args.output_root, 'step2_clips_transformation.json')
    with open(fp_out, 'w') as f:
        json.dump(clip_list, f, indent=2)

    print(f"[step2] saved {len(clip_list)} clips -> {fp_out}")
    return fp_out


# ----------------------------- Step3/4 (seg + gripper only) -----------------------------

def _seg_masks_one_clip(args, clip: dict, out_dir_fp: str) -> Optional[Tuple[np.ndarray, np.ndarray, List[int], List[str]]]:
    seq_index = clip['index']
    img_idx = int(clip['img'])

    rgb_fp = _rgb_path(args.data_root, seq_index, img_idx)
    depth_fp = _depth_path(args.data_root, seq_index, img_idx)
    msk_fp = _safe_find_2dseg_png(args.anno_root, seq_index, img_idx)

    if (msk_fp is None) or (not os.path.exists(rgb_fp)) or (not os.path.exists(depth_fp)):
        return None

    try:
        rgb = _load_rgb(rgb_fp)
        depth = _load_depth(depth_fp)
        msk_list, labels = get_mask_and_label(msk_fp)
        labels = [int(x) for x in labels]
    except Exception:
        return None

    valid_base = None
    if bool(args.fp_enable):
        valid_base = _compute_flying_valid_mask(
            rgb, depth,
            fp_edge_mm=float(args.fp_edge_mm),
            fp_rgb_edge=bool(args.fp_rgb_edge),
            fp_rgb_edge_px=int(args.fp_rgb_edge_px),
            fp_local_mm=float(args.fp_local_mm),
        )

    cls = get_class(seq_index)
    cam_trans = clip.get('camera_coord_transformation', [])
    active_ids, parts = _collect_active_mseg_ids(cls, cam_trans, labels)

    hand_motion_labels = _semantic_hand_motion_labels(cls)
    msk_by_id: Dict[int, np.ndarray] = {int(lb): (msk_list[i] > 0).astype(np.uint8) for i, lb in enumerate(labels)}

    # hand mask
    hand_mask = np.zeros(depth.shape, dtype=np.uint8)
    for hid in hand_motion_labels:
        if hid in msk_by_id:
            hand_mask |= msk_by_id[hid]

    # object union mask (active parts)
    obj_union = np.zeros(depth.shape, dtype=np.uint8)
    for mid in active_ids:
        if mid in msk_by_id:
            obj_union |= msk_by_id[mid]

    # valid mask
    hand_mask = _apply_valid_to_mask(hand_mask, valid_base)
    obj_union = _apply_valid_to_mask(obj_union, valid_base)

    # keep your morphology tricks
    obj_union_e = _erode_inside(obj_union, int(args.obj_erode_iter))
    hand_mask_e = _erode_outside(hand_mask, int(args.hand_erode_iter))
    hand_mask_e = _dilate(hand_mask_e, int(args.hand_dilate_iter))

    _ensure_dir(out_dir_fp)
    cv2.imwrite(os.path.join(out_dir_fp, 'mask_hand.png'), hand_mask_e * 255)
    cv2.imwrite(os.path.join(out_dir_fp, 'mask_obj.png'), obj_union_e * 255)
    _save_overlay(rgb, hand_mask_e, obj_union_e, os.path.join(out_dir_fp, 'overlay_obj_hand.png'))

    return hand_mask_e, obj_union_e, active_ids, parts


def _save_np_points(out_dir_fp: str, name: str, xyz: np.ndarray, rgb: np.ndarray):
    np.save(os.path.join(out_dir_fp, f'{name}_xyz.npy'), xyz.astype(np.float32))
    np.save(os.path.join(out_dir_fp, f'{name}_rgb.npy'), rgb.astype(np.float32))

    # rgb_xyz = np.concatenate([xyz, rgb], axis=0)
    # np.save(os.path.join(out_dir_fp, f'{name}_pcd.ply'), rgb_xyz.astype(np.float32))



def step34_seg_gripper(args) -> str:
    step2_fp = os.path.join(args.output_root, 'step2_clips_transformation.json')
    with open(step2_fp, 'r') as fp:
        clip_list = json.load(fp)

    out_data_root = os.path.join(args.output_root, 'data')
    _ensure_dir(out_data_root)

    camera_in = o3d.camera.PinholeCameraIntrinsicParameters.Kinect2ColorCameraDefault

    kept = 0
    for clip in tqdm(clip_list, desc='seg+gripper'):
        out_dir_fp = os.path.join(out_data_root, str(int(clip['id'])))

        seg = _seg_masks_one_clip(args, clip, out_dir_fp)
        if seg is None:
            continue
        hand_mask, obj_mask, active_ids, parts = seg

        seq_index = clip['index']
        img_idx = int(clip['img'])
        rgb_fp = _rgb_path(args.data_root, seq_index, img_idx)
        depth_fp = _depth_path(args.data_root, seq_index, img_idx)
        if (not os.path.exists(rgb_fp)) or (not os.path.exists(depth_fp)):
            continue

        rgb = _load_rgb(rgb_fp)
        depth = _load_depth(depth_fp)

        # build point clouds (object + hand), no background
        obj_xyz, obj_rgb, _ = _adaptive_masked_pcd(
            rgb, depth, obj_mask,
            depth_scale=float(args.depth_metric),
            voxel_init=float(args.voxel_size),
            target_min=int(args.obj_points_min),
            target_max=int(args.obj_points_max),
        )

        hand_xyz, hand_rgb, _ = _adaptive_masked_pcd(
            rgb, depth, hand_mask,
            depth_scale=float(args.depth_metric),
            voxel_init=float(args.hand_voxel_size),
            target_min=int(args.hand_points_min),
            target_max=int(args.hand_points_max),
        )

        if obj_xyz.shape[0] == 0 or hand_xyz.shape[0] == 0:
            continue

        # gripper-like hand (keep contact-like subset)
        hand_g_xyz, hand_g_rgb = _gripper_like_hand(
            hand_xyz, hand_rgb, obj_xyz,
            q_contact=float(args.q_contact),
            min_pts=int(args.min_hand_pts),
        )
        if hand_g_xyz.shape[0] == 0:
            continue

        # save
        _ensure_dir(out_dir_fp)
        _save_np_points(out_dir_fp, 'obj', obj_xyz, obj_rgb)
        _save_np_points(out_dir_fp, 'hand_raw', hand_xyz, hand_rgb)
        _save_np_points(out_dir_fp, 'hand_gripper', hand_g_xyz, hand_g_rgb)

        # combined cloud (label: 0=obj, 1=hand_gripper)
        xyz = np.concatenate([obj_xyz, hand_g_xyz], axis=0).astype(np.float32)
        rgbc = np.concatenate([obj_rgb, hand_g_rgb], axis=0).astype(np.float32)
        lab = np.concatenate([
            np.zeros((obj_xyz.shape[0], 1), np.float32),
            np.ones((hand_g_xyz.shape[0], 1), np.float32),
        ], axis=0)
        pcd = np.concatenate([xyz, rgbc, lab], axis=1)  # (N, 7)
        np.save(os.path.join(out_dir_fp, 'pcd_obj_hand.npy'), pcd)

        meta = {
            'id': int(clip['id']),
            'index': seq_index,
            'action': clip.get('action', None),
            'object': clip.get('object', None),
            'img': img_idx,
            'active_mseg_ids': [int(x) for x in active_ids],
            'active_parts': [str(x) for x in parts],
            'n_obj': int(obj_xyz.shape[0]),
            'n_hand_raw': int(hand_xyz.shape[0]),
            'n_hand_gripper': int(hand_g_xyz.shape[0]),
        }
        with open(os.path.join(out_dir_fp, 'meta_seg_gripper.json'), 'w') as f:
            json.dump(meta, f, indent=2)

        kept += 1
        if args.max_total_step34 > 0 and kept >= args.max_total_step34:
            break

    print(f"[step34] kept {kept} clips -> {out_data_root}")
    return out_data_root


# ----------------------------- main -----------------------------

def parse_args():
    p = argparse.ArgumentParser('HOI4D DEBUG: segmentation + gripper-like hand only')

    # paths
    p.add_argument('--data_root', type=str, required=True)
    p.add_argument('--anno_root', type=str, required=True)
    p.add_argument('--idx_file', type=str, required=True)
    p.add_argument('--output_root', type=str, required=True)

    # debug sampling
    p.add_argument('--exclude_classes', type=str, default='')
    p.add_argument('--per_class_limit', type=int, default=0)
    p.add_argument('--max_total_clips', type=int, default=0)
    p.add_argument('--max_total_step2', type=int, default=0)
    p.add_argument('--max_total_step34', type=int, default=0)
    p.add_argument('--only_seq', type=str, default=None)
    p.add_argument('--only_known_classes', action='store_true')

    # sampling params (same meaning as label_gen)
    p.add_argument('--pre_sample', type=int, default=4)
    p.add_argument('--aft_clip_interval', type=float, default=0.15)
    p.add_argument('--clip_duration', type=float, default=1.5)
    p.add_argument('--traj_len', type=int, default=3)

    # segmentation morphology (keep your existing knobs)
    p.add_argument('--depth_metric', type=float, default=1000.0)
    p.add_argument('--voxel_size', type=float, default=0.02)
    p.add_argument('--hand_voxel_size', type=float, default=0.02)
    p.add_argument('--obj_erode_iter', type=int, default=2, help='erode inside for object-mask')
    p.add_argument('--hand_erode_iter', type=int, default=8, help='erode outside for hand-mask')
    p.add_argument('--hand_dilate_iter', type=int, default=0)

    # point cloud density targets
    p.add_argument('--obj_points_min', type=int, default=1200)
    p.add_argument('--obj_points_max', type=int, default=8000)
    p.add_argument('--hand_points_min', type=int, default=1200)
    p.add_argument('--hand_points_max', type=int, default=8000)

    # gripper-like
    p.add_argument('--q_contact', type=float, default=0.15, help='Quantile for selecting hand points near object')
    p.add_argument('--min_hand_pts', type=int, default=300, help='Minimum hand points after gripper-like filtering')

    # optional flying pixel filter
    p.add_argument('--fp_enable', action='store_true')
    p.add_argument('--fp_edge_mm', type=float, default=80.0)
    p.add_argument('--fp_local_mm', type=float, default=60.0)
    p.add_argument('--fp_rgb_edge', action='store_true')
    p.add_argument('--fp_rgb_edge_px', type=int, default=1)

    return p.parse_args()


def main():
    args = parse_args()
    _ensure_dir(args.output_root)

    # if not args.only_step34:
    step1_clips_gen(args)
    step2_trajs_gen(args)

    step34_seg_gripper(args)


if __name__ == '__main__':
    main()



# python /home/ljx/文档/work/general_flow/data/HOI4D/O2O/hoi4d_pipeline_debug.py \
#   --data_root /media/ljx/UBU/data/HOI4D/HOI4D_release \
#   --anno_root /media/ljx/UBU/data/HOI4D/HOI4D_annotations \
#   --idx_file  /media/ljx/UBU/data/HOI4D/HOI4D-Instructions/release.txt \
#   --output_root /home/ljx/文档/work/general_flow/process_data_debug/HOI4D_TEST \
#   --exclude_classes C8,C20 \
#   --per_class_limit 2
