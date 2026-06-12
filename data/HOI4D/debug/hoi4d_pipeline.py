#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""HOI4D lightweight *full* pipeline debug (step1->step2->step3/4) with:

- step1_clips.json (action clip discovery)
- step2_clips_transformation.json (objpose trajectory + camera coord adjustment)
- step3: confident masks for ACTIVE object parts (same projection+AND idea as original label_gen.py)
- step4: kpst_traj.npy, kpst_part_id.npy (object parts only, like original)
- plus: pcd.npy built ONLY from {gripper-like hand, active object union}, no environment

This script is designed to be run on a *small* subset first (e.g. one sequence).
It intentionally avoids any GUI window (no Open3D draw). It writes images to disk for debugging.

Dependencies: numpy, opencv-python, pillow, tqdm, scipy, open3d

Run example:
python hoi4d_pipeline_debug_v2.py \
  --data_root /media/ljx/UBU/data/HOI4D/HOI4D_release \
  --anno_root /media/ljx/UBU/data/HOI4D/HOI4D_annotations \
  --idx_file  /media/ljx/UBU/data/HOI4D/HOI4D-Instructions/release.txt \
  --output_root /home/ljx/.../HOI4D_TEST \
  --only_seq "ZY20210800004/H4/C8/N14/S71/s03/T2" \
  --max_clips 5 \
  --max_clips_step34 3 \
  --n_pcd_points 1024 \
  --tool_point_ratio 0.7 \
  --q_contact 0.10
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm
from PIL import Image
import cv2

try:
    import open3d as o3d
except Exception as e:
    raise ImportError("Please install open3d: pip install open3d") from e

from scipy.spatial.transform import Rotation as Rt

# local helpers (copied from your repo)
from pcd_hoi4d.hoi4d_tool import read_rtd, num2d, transform_vec2mat, objpose2mseg, get_class
from pcd_hoi4d.pixel2category import get_mask_and_label
from pcd_hoi4d.scene2frame import get_foreground_depths_and_labels
from pcd_hoi4d.utils import category2label_map

# ----------------------------- constants (from original label_gen.py) -----------------------------
ac_actions = [
    "open", "carry", "close", "smash", "push", "pull", "dump",
    "pick up", "pickup", "put down", "putdown",
    "turn on", "turnon", "cut", "paper-cut",
    "carry both hands", "carrybothhands",
]

ua_actions = [
    "rest", "look around", "read", "go", "sit", "squat",
    "reach out", "reachout",
]

uc_actions = [
    "binding", "dig", "decap", "stop", "press",
    "grasp",
]

cls_name = {
    'C1': 'Toy Car', 'C2': 'Mug', 'C3': 'Laptop', 'C4': 'Storage Furniture',
    'C5': 'Bottle', 'C6': 'Safe', 'C7': 'Bowl', 'C8': 'Bucket', 'C9': 'Scissors',
    'C11': 'Pliers', 'C12': 'Kettle', 'C13': 'Knife', 'C14': 'Trash Can',
    'C17': 'Lamp', 'C18': 'Stapler', 'C20': 'Chair'
}

large_static_multipart = ['Storage Furniture', 'Laptop', 'Safe', 'Trash Can', 'Bucket']


# ----------------------------- utils -----------------------------

def _ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def _read_json_any(path: str) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def _list_first_subdir(path: str) -> "Optional[str]":
    """Return first subdir name under path; return None if path missing/empty."""
    if not os.path.isdir(path):
        return None
    subs = [d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))]
    subs.sort()
    return subs[0] if len(subs) > 0 else None


def _find_2dseg_png(anno_root: str, seq_index: str, frame: int) -> "Optional[str]":
    """Find a 2Dseg png for (seq_index, frame).

    Returns None if 2Dseg folder / png is missing.
    """
    base = os.path.join(anno_root, seq_index, "2Dseg")
    if not os.path.isdir(base):
        return None
    for cand in ["shift_mask", "mask", "masks"]:
        d = os.path.join(base, cand)
        if os.path.isdir(d):
            fp = os.path.join(d, f"{num2d(frame)}.png")
            if os.path.exists(fp):
                return fp
    sub = _list_first_subdir(base)
    if sub is None:
        return None
    fp = os.path.join(base, sub, f"{num2d(frame)}.png")
    return fp if os.path.exists(fp) else None


def _rgb_path(data_root: str, seq_index: str, frame: int) -> str:
    return os.path.join(data_root, seq_index, "align_rgb", f"{num2d(frame)}.jpg")


def _depth_path(data_root: str, seq_index: str, frame: int) -> str:
    return os.path.join(data_root, seq_index, "align_depth", f"{num2d(frame)}.png")


def _load_rgb(rgb_fp: str) -> np.ndarray:
    bgr = cv2.imread(rgb_fp, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(rgb_fp)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _load_depth(depth_fp: str) -> np.ndarray:
    dep = cv2.imread(depth_fp, cv2.IMREAD_UNCHANGED)
    if dep is None:
        raise FileNotFoundError(depth_fp)
    if dep.ndim != 2:
        raise ValueError(f"depth must be HxW uint16, got {dep.shape} {dep.dtype}")
    return dep


def _semantic_hand_motion_labels(cls: str) -> List[int]:
    """Return motion-label ids whose semantic label == 47 (hand) for that class."""
    if cls not in category2label_map:
        return []
    sem = category2label_map[cls]
    hand = []
    for i, s in enumerate(sem):
        # motion label ids are 1-based (same as label output in get_mask_and_label)
        if int(s) == 47:
            hand.append(i + 1)
    return hand


def _erode_inside(mask01: np.ndarray, it: int) -> np.ndarray:
    if it <= 0:
        return mask01
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = (mask01 > 0).astype(np.uint8) * 255
    m = cv2.erode(m, k, iterations=int(it))
    return (m > 0).astype(np.uint8)


def _erode_outside(mask01: np.ndarray, it: int) -> np.ndarray:
    # outside-erode: dilate then erode? (for hand: remove boundary noise)
    if it <= 0:
        return mask01
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = (mask01 > 0).astype(np.uint8) * 255
    m = cv2.erode(m, k, iterations=int(it))
    return (m > 0).astype(np.uint8)


def _save_overlay(rgb: np.ndarray, hand_m: np.ndarray, obj_m: np.ndarray, out_fp: str):
    """Save an overlay for quick sanity check."""
    vis = rgb.copy()
    # force 2D masks
    hand_m = (hand_m > 0)
    obj_m = (obj_m > 0)
    if hand_m.any():
        vis[hand_m] = np.array([60, 255, 60], dtype=np.uint8)
    if obj_m.any():
        vis[obj_m] = np.array([255, 60, 60], dtype=np.uint8)
    cv2.imwrite(out_fp, cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))


def _masked_pcd_open3d(rgb: np.ndarray, depth_u16: np.ndarray, mask01: np.ndarray,
                      voxel: float = 0.0, depth_scale: float = 1000.0) -> Tuple[np.ndarray, np.ndarray]:
    """Build point cloud from (rgb, depth) but only where mask==1.

    Returns xyz (N,3) float32 in meters and rgb (N,3) float32 in [0,1].
    """
    mask01 = (mask01 > 0).astype(np.uint8)
    if mask01.ndim == 3:
        mask01 = mask01.squeeze()
    if mask01.ndim != 2:
        raise ValueError(f"mask must be HxW, got {mask01.shape}")

    depth = depth_u16.copy()
    depth[mask01 == 0] = 0

    # Open3D images
    o3d_color = o3d.geometry.Image(np.ascontiguousarray(rgb))
    o3d_depth = o3d.geometry.Image(np.ascontiguousarray(depth))

    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        o3d_color, o3d_depth,
        depth_scale=depth_scale,
        depth_trunc=10.0,
        convert_rgb_to_intensity=False,
    )

    intr = o3d.camera.PinholeCameraIntrinsic(
        o3d.camera.PinholeCameraIntrinsicParameters.Kinect2ColorCameraDefault
    )

    pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, intr, extrinsic=np.eye(4))

    if voxel and float(voxel) > 0:
        pcd = pcd.voxel_down_sample(voxel_size=float(voxel))

    xyz = np.asarray(pcd.points).astype(np.float32)
    col = np.asarray(pcd.colors).astype(np.float32)

    return xyz, col


def _gripper_like_hand(tool_xyz: np.ndarray, tool_rgb: np.ndarray,
                       obj_xyz: np.ndarray, q_contact: float, min_pts: int) -> Tuple[np.ndarray, np.ndarray]:
    """Keep only near-contact shell points on hand: nearest distance to object <= quantile."""
    if tool_xyz.shape[0] == 0 or obj_xyz.shape[0] == 0:
        return tool_xyz, tool_rgb

    try:
        from scipy.spatial import cKDTree

        d, _ = cKDTree(obj_xyz).query(tool_xyz, k=1, workers=-1)
        q = float(np.clip(q_contact, 0.0, 1.0))
        thr = float(np.quantile(d, q))
        idx = np.where(d <= thr)[0]

        # if too few points, relax
        if idx.shape[0] < int(min_pts):
            thr = float(np.quantile(d, min(0.90, q + 0.15)))
            idx = np.where(d <= thr)[0]

        if idx.shape[0] == 0:
            return tool_xyz, tool_rgb

        return tool_xyz[idx], tool_rgb[idx]

    except Exception:
        # if scipy missing or other error, return original
        return tool_xyz, tool_rgb


def _balanced_sample_tool_obj(tool_xyz, tool_rgb, obj_xyz, obj_rgb,
                              total_points: int, tool_ratio: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample points from tool+object only. If insufficient points, return all."""
    tool_ratio = float(np.clip(tool_ratio, 0.0, 1.0))
    total_points = int(total_points)

    nt = tool_xyz.shape[0]
    no = obj_xyz.shape[0]

    if nt + no == 0:
        return (
            np.zeros((0, 3), np.float32),
            np.zeros((0, 3), np.float32),
            np.zeros((0, 1), np.float32),
        )

    # target counts
    kt = int(round(total_points * tool_ratio))
    ko = int(total_points - kt)

    # cap by availability
    kt = min(kt, nt)
    ko = min(ko, no)

    # if still short, take more from the other side if possible
    remain = total_points - (kt + ko)
    if remain > 0:
        add_t = min(remain, nt - kt)
        kt += add_t
        remain -= add_t
    if remain > 0:
        add_o = min(remain, no - ko)
        ko += add_o
        remain -= add_o

    # if still short, just return all
    if (kt + ko) == 0:
        return (
            np.zeros((0, 3), np.float32),
            np.zeros((0, 3), np.float32),
            np.zeros((0, 1), np.float32),
        )

    def _choice(n, k):
        if k <= 0:
            return np.zeros((0,), np.int64)
        if k >= n:
            return np.arange(n, dtype=np.int64)
        return np.random.choice(n, size=k, replace=False)

    it = _choice(nt, kt)
    io = _choice(no, ko)

    xyz = np.concatenate([tool_xyz[it], obj_xyz[io]], axis=0)
    rgb = np.concatenate([tool_rgb[it], obj_rgb[io]], axis=0)

    label = np.concatenate([
        np.ones((it.shape[0], 1), np.float32) * 1.0,
        np.ones((io.shape[0], 1), np.float32) * 2.0,
    ], axis=0)

    return xyz, rgb, label


def _safe_objpose2mseg(cls: str, objpose_label: str, num: int):
    """Robust wrapper for objpose2mseg.

    Your objpose2mseg has an off-by-one (num == len(list)) that may raise IndexError.
    We treat any exception as "no more mapping" and return None.
    """
    try:
        return objpose2mseg(cls, objpose_label, num=num)
    except Exception:
        return None

def _collect_active_mseg_ids(cls: str, cam_transformation: list, labels_present: List[int]) -> Tuple[List[int], List[str]]:
    """Mimic the original 'active object' choice: iterate cam_transformation order, map objpose label -> mseg id.

    BUT: each objpose label may map to multiple mseg ids via num=0/1/... . We keep the ones that are present.

    Returns:
      active_ids: list of mseg ids (motion labels)
      parts: list of part names (aligned with active_ids)
    """
    present = set(int(x) for x in labels_present)
    active_ids: List[int] = []
    parts: List[str] = []

    seen_objpose = set()
    for obj in cam_transformation:
        objpose_label = obj.get("label", None)
        if objpose_label is None:
            continue
        if objpose_label in seen_objpose:
            continue
        seen_objpose.add(objpose_label)

        # try num=0,1,2,... until objpose2mseg returns None
        for num in range(100):  # robust scan like original
            info = _safe_objpose2mseg(cls, objpose_label, num=num)
            if info is None:
                break
            mid, part = info
            mid = int(mid)
            if mid in present and mid not in active_ids:
                active_ids.append(mid)
                parts.append(str(part))

    return active_ids, parts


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

    for idx in tqdm(idx_list, desc="step1"):
        fp = os.path.join(args.anno_root, idx, "action", "color.json")
        actions = _read_json_any(fp)

        # fps rule in original code
        duration_t = actions['info'].get('duration', actions['info'].get('Duration', None))
        if duration_t is None:
            raise ValueError(f"duration not in clip, idx={idx}: {actions['info']}")
        fps = 30 if duration_t != 20 else 15

        if 'events' in actions:
            actions = actions['events']
            mark_type = 0
        elif 'markResult' in actions:
            actions = actions['markResult']['marks']
            mark_type = 1
        else:
            raise ValueError(f"Unknown mark type. Keys={actions.keys()}")

        for idx_action, action in enumerate(actions):
            event = action['event'].lower()
            if event in uc_actions:
                continue
            if event not in ac_actions:
                continue

            clip = {'index': idx}
            clip['action'] = event
            cls = get_class(idx)
            clip['object'] = cls_name.get(cls, cls)
            clip['trj_start'] = int(max(0, int(get_st_time(action, mark_type) * fps)))
            clip['trj_end'] = int(min(int(get_ed_time(action, mark_type) * fps), 299))
            clip['img_pos'] = clip['trj_start']
            clip['fps'] = fps

            idx_pre = idx_action
            pre_act_list = []
            while idx_pre > 0 and (actions[idx_pre - 1]['event'].lower() in ua_actions):
                idx_pre = idx_pre - 1
                pre_act_list.append(actions[idx_pre]['event'].lower())
            clip['img_pre'] = int(max(0, int(get_st_time(actions[idx_pre], mark_type) * fps)))
            clip['pre_act_list'] = pre_act_list

            clip_list.append(clip)

            if args.max_clips is not None and len(clip_list) >= int(args.max_clips):
                break
        if args.max_clips is not None and len(clip_list) >= int(args.max_clips):
            break

    _ensure_dir(args.output_root)
    out_fp = os.path.join(args.output_root, 'step1_clips.json')
    with open(out_fp, 'w') as f:
        json.dump(clip_list, f, indent=4)
    print("[STEP1] saved:", out_fp, "clips:", len(clip_list))
    return out_fp


# ----------------------------- Step2 -----------------------------

def step2_trajs_gen(args, step1_fp: str) -> str:
    org_clip_list = _read_json_any(step1_fp)
    print("Total step1 clips:", len(org_clip_list))

    zero_rot = np.array([0, 0, 0], dtype=np.float32)

    clip_list = []

    for org_clip in tqdm(org_clip_list, desc="step2"):
        idx = org_clip['index']
        obj_pose_root = os.path.join(args.anno_root, idx, 'objpose')

        camera_fp = os.path.join(args.anno_root, idx, '3Dseg', 'output.log')
        outCam = o3d.io.read_pinhole_camera_trajectory(camera_fp).parameters

        traj_st = int(org_clip['trj_start'])
        traj_ed = int(org_clip['trj_end'])
        img_pos = int(org_clip['img_pos'])
        img_pre = int(org_clip['img_pre'])
        fps = int(org_clip['fps'])

        clip_duration = int(float(args.clip_duration) * fps)
        clip_interval = int(float(args.aft_clip_interval) * fps)

        # pre sampling
        if img_pos - img_pre < int(args.pre_sample):
            pre_idx_st = [] if img_pos == img_pre else [iii for iii in range(img_pre, img_pos)]
        else:
            pre_idx_st = np.linspace(0, 1.0, int(args.pre_sample) + 1).tolist()[:-1]
            pre_idx_st = [img_pre + int((img_pos - img_pre) * x) for x in pre_idx_st]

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
            if traj_ed_real - traj_st_real < int(args.traj_len):
                continue

            traj_idx = np.linspace(traj_st_real, traj_ed_real, int(args.traj_len) + 1).tolist()
            traj_idx = [int(x) for x in traj_idx]

            camera_ex_base = outCam[st].extrinsic
            obj_pose_list = []

            n_object = None
            for traj in traj_idx:
                fp = os.path.join(obj_pose_root, f"{traj}.json")
                if not os.path.exists(fp):
                    fp = os.path.join(obj_pose_root, num2d(traj) + ".json")
                obj_pose = _read_json_any(fp)
                obj_pose = obj_pose.get("dataList", obj_pose.get("objects"))

                if n_object is None:
                    n_object = len(obj_pose)

                camera_ex = outCam[traj].extrinsic
                coord_adjustment = camera_ex_base @ np.linalg.inv(camera_ex)

                obj_pose_timestamp = []
                for anno in obj_pose:
                    rot, trans, _ = read_rtd(anno)
                    trans = (coord_adjustment @ np.concatenate([trans, np.ones([1], dtype=np.float32)], axis=0).reshape(4, 1))[:3, 0]
                    obj_pose_timestamp.append({
                        "id": anno.get('id', None),
                        "label": anno.get('label', None),
                        "rot": rot,
                        "trans": trans,
                    })

                obj_pose_list.append(obj_pose_timestamp)

            if n_object is None or n_object == 0:
                continue

            # build final_obj_trans_list (same as original)
            final_obj_trans_list = []
            for i in range(n_object):
                rot_current = obj_pose_list[0][i]["rot"]
                trans_current = obj_pose_list[0][i]["trans"]

                trans_pose_list = [(zero_rot, trans_current)]
                for idx_t in range(len(obj_pose_list) - 1):
                    rot_next = obj_pose_list[idx_t + 1][i]["rot"]
                    trans_next = obj_pose_list[idx_t + 1][i]["trans"]
                    rot_diff = Rt.from_rotvec(rot_next) * (Rt.from_rotvec(rot_current).inv())
                    rot_diff = rot_diff.as_rotvec()
                    trans_pose_list.append((rot_diff, trans_next))

                final_obj_trans_list.append({
                    "id": obj_pose_list[0][i]["id"],
                    "label": obj_pose_list[0][i]["label"],
                    "camera_coord_rot_diff": [x[0].tolist() for x in trans_pose_list],
                    "camera_coord_trans": [x[1].tolist() for x in trans_pose_list],
                })

            clip = {
                'id': len(clip_list),
                'index': idx,
                'img': int(st),
                'action': org_clip['action'],
                'object': org_clip['object'],
                'traj_idx': traj_idx,
                'camera_coord_transformation': final_obj_trans_list,
            }
            clip_list.append(clip)

            if args.max_clips is not None and len(clip_list) >= int(args.max_clips):
                break

        if args.max_clips is not None and len(clip_list) >= int(args.max_clips):
            break

    out_fp = os.path.join(args.output_root, 'step2_clips_transformation.json')
    with open(out_fp, 'w') as f:
        json.dump(clip_list, f, indent=4)
    print("[STEP2] saved:", out_fp, "clips:", len(clip_list))
    return out_fp


# ----------------------------- Step3/4 -----------------------------

def proc_step3_confident_masks_one_clip(args, clip: dict, out_dir_fp: str) -> Tuple[np.ndarray, np.ndarray, List[int], List[str]]:
    """Generate confident masks for active object parts for a single clip.

    Returns:
      hand_mask_base (H,W) uint8
      obj_union_mask_base (H,W) uint8
      active_ids: list of mseg ids (motion labels)
      parts: list of part names

    Saves:
      confident_mask_<id>.npy (H,W) bool
      mask_hand.png / mask_obj.png overlay_obj_hand.png
    """

    seq_index = clip['index']
    img_idx = int(clip['img'])

    rgb_fp = _rgb_path(args.data_root, seq_index, img_idx)
    depth_fp = _depth_path(args.data_root, seq_index, img_idx)
    msk_fp = _find_2dseg_png(args.anno_root, seq_index, img_idx)
    if msk_fp is None or (not os.path.exists(rgb_fp)) or (not os.path.exists(depth_fp)):
        print(f"[WARN] step3 skip clip id={clip.get('id','?')} (missing rgb/depth/2Dseg): {seq_index} frame={img_idx}")
        return

    rgb = _load_rgb(rgb_fp)
    depth = _load_depth(depth_fp)

    msk_list, labels = get_mask_and_label(msk_fp)
    labels = [int(x) for x in labels]

    cls = get_class(seq_index)
    cam_trans = clip.get('camera_coord_transformation', [])

    active_ids, parts = _collect_active_mseg_ids(cls, cam_trans, labels)

    # hand: semantic mapping (47)
    hand_motion_labels = _semantic_hand_motion_labels(cls)

    msk_by_id: Dict[int, np.ndarray] = {int(lb): (msk_list[i] > 0).astype(np.uint8) for i, lb in enumerate(labels)}

    # base masks
    hand_mask = np.zeros(depth.shape, dtype=np.uint8)
    for hid in hand_motion_labels:
        if hid in msk_by_id:
            hand_mask |= msk_by_id[hid]

    obj_union = np.zeros(depth.shape, dtype=np.uint8)
    for mid in active_ids:
        if mid in msk_by_id:
            obj_union |= msk_by_id[mid]

    # erode for stability (same idea as original)
    obj_union_e = _erode_inside(obj_union, int(args.obj_erode_iter))
    hand_mask_e = _erode_outside(hand_mask, int(args.hand_erode_iter))

    _ensure_dir(out_dir_fp)
    cv2.imwrite(os.path.join(out_dir_fp, "mask_hand.png"), hand_mask_e * 255)
    cv2.imwrite(os.path.join(out_dir_fp, "mask_obj.png"), obj_union_e * 255)
    _save_overlay(rgb, hand_mask_e, obj_union_e, os.path.join(out_dir_fp, "overlay_obj_hand.png"))

    # build camera intrinsics/extrinsics for projection
    camera_in = o3d.camera.PinholeCameraIntrinsic(
        o3d.camera.PinholeCameraIntrinsicParameters.Kinect2ColorCameraDefault
    ).intrinsic_matrix
    camera_in_inv = np.linalg.inv(camera_in)

    camera_fp = os.path.join(args.anno_root, seq_index, '3Dseg', 'output.log')
    outCam = o3d.io.read_pinhole_camera_trajectory(camera_fp).parameters

    mx_img_idx = len(os.listdir(os.path.join(args.data_root, seq_index, 'align_rgb'))) - 1

    # build traj indices around img_idx (same as original)
    n1 = int(min(int(args.mask_filter_len), mx_img_idx - img_idx))
    traj_idx = [img_idx + ia for ia in range(n1 + 1)]
    n2 = int(min(int(args.mask_filter_len), img_idx))
    traj_idx = traj_idx + [img_idx - ia for ia in range(1, n2 + 1)]

    # cache masks/depths for those frames
    traj_dict: Dict[int, List[Tuple[np.ndarray, np.ndarray]]] = {mid: [] for mid in active_ids}
    traj_ex: List[np.ndarray] = []

    for t in traj_idx:
        msk_fp_t = _find_2dseg_png(args.anno_root, seq_index, t)
        if msk_fp_t is None:
            continue
        dpt_fp_t = _depth_path(args.data_root, seq_index, t)
        if not os.path.exists(dpt_fp_t):
            continue

        msk_list_t, labels_t = get_mask_and_label(msk_fp_t)
        labels_t = [int(x) for x in labels_t]
        msk_by_t = {int(lb): (msk_list_t[i] > 0).astype(np.uint8) for i, lb in enumerate(labels_t)}

        # depth for each mask (same helper as original)
        # build a "msk" list ordered as labels_t for compatibility
        dpt_list_t = get_foreground_depths_and_labels(dpt_fp_t, msk_fp_t, msk_list_t)
        # dpt_list_t aligns with msk_list_t

        # keep only active ids
        for mid in active_ids:
            if mid not in msk_by_t:
                continue
            # find index in labels_t
            j = labels_t.index(mid)
            traj_dict[mid].append((msk_by_t[mid], dpt_list_t[j]))

        traj_ex.append(outCam[t].extrinsic)

    if len(traj_ex) == 0:
        return hand_mask_e, obj_union_e, active_ids, parts

    camera_ex_base = traj_ex[0]

    # confident mask for each active mid
    for mid in active_ids:
        if mid not in traj_dict or len(traj_dict[mid]) == 0:
            continue

        mask_obj = traj_dict[mid][0][0].astype(bool)
        depth_base = traj_dict[mid][0][1]

        for i_step, (mask_i, depth_i) in enumerate(traj_dict[mid][1:]):
            mask_i = (mask_i > 0)
            v_coords, u_coords = np.where(mask_i)
            if v_coords.size == 0:
                continue

            depth_values = depth_i[v_coords, u_coords].astype(np.float32) / float(args.depth_metric)
            valid = depth_values > 0
            if valid.sum() == 0:
                continue

            v_coords = v_coords[valid]
            u_coords = u_coords[valid]
            depth_values = depth_values[valid]

            ones = np.ones((depth_values.shape[0], 1), dtype=np.float32)
            uv_depth = np.stack((u_coords * depth_values, v_coords * depth_values, depth_values), axis=-1).astype(np.float32)

            pts_cam1 = (camera_in_inv @ uv_depth.T).T  # (N,3)
            pts_cam1_h = np.concatenate([pts_cam1, ones], axis=-1)  # (N,4)

            ex_i = traj_ex[i_step + 1]
            pts_cam2 = (camera_ex_base @ (np.linalg.inv(ex_i) @ pts_cam1_h.T)).T
            pts_cam2 = pts_cam2[:, :3]

            proj = (camera_in @ pts_cam2.T).T
            z = proj[:, 2:3]
            z[z == 0] = 1e-6
            proj = proj / z

            pu = proj[:, 0].astype(np.int32)
            pv = proj[:, 1].astype(np.int32)
            H, W = mask_obj.shape
            valid2 = (pu >= 0) & (pu < W) & (pv >= 0) & (pv < H)
            new_mask = np.zeros((H, W), dtype=np.bool_)
            new_mask[pv[valid2], pu[valid2]] = True

            mask_obj = mask_obj & new_mask

        if mask_obj.sum() == 0:
            continue

        np.save(os.path.join(out_dir_fp, f"confident_mask_{mid}.npy"), mask_obj)
        cv2.imwrite(os.path.join(out_dir_fp, f"mask_obj{mid}traj-1.png"), (mask_obj.astype(np.uint8) * 255))

    return hand_mask_e, obj_union_e, active_ids, parts


def proc_step4_kpst_and_pcd_one_clip(args, clip: dict, out_dir_fp: str,
                                    hand_mask: np.ndarray, obj_union_mask: np.ndarray,
                                    active_ids: List[int], parts: List[str]):
    """Generate:
      - kpst_traj.npy, kpst_part_id.npy, step3 json entry
      - pcd.npy from {gripper-like hand, active object union}

    This uses the same rigid transform logic as original label_gen.py step4.
    """

    seq_index = clip['index']
    img_idx = int(clip['img'])

    rgb_fp = _rgb_path(args.data_root, seq_index, img_idx)
    depth_fp = _depth_path(args.data_root, seq_index, img_idx)
    msk_fp = _find_2dseg_png(args.anno_root, seq_index, img_idx)
    if msk_fp is None or (not os.path.exists(rgb_fp)) or (not os.path.exists(depth_fp)):
        print(f"[WARN] step4 skip clip id={clip.get('id','?')} (missing rgb/depth/2Dseg): {seq_index} frame={img_idx}")
        return

    rgb = _load_rgb(rgb_fp)
    depth = _load_depth(depth_fp)

    msk_list, labels = get_mask_and_label(msk_fp)
    labels = [int(x) for x in labels]
    msk_by_id: Dict[int, np.ndarray] = {int(lb): (msk_list[i] > 0).astype(np.uint8) for i, lb in enumerate(labels)}

    # 1) build object part pcds for kpst
    kpst_traj_list = []
    kpst_part_id_list = []
    kpst_part_names = []

    zero_trans = np.array([0, 0, 0], dtype=np.float32)

    cls = get_class(seq_index)

    # map objpose label -> its chosen mseg ids (same order as active_ids)
    # build a dict mid -> corresponding transformation entry
    trans_entries: Dict[int, dict] = {}
    for obj in clip.get('camera_coord_transformation', []):
        lab = obj.get('label', None)
        if lab is None:
            continue
        for num in range(100):  # robust scan
            info = _safe_objpose2mseg(cls, lab, num=num)
            if info is None:
                break
            mid, part = info
            mid = int(mid)
            if mid in active_ids and mid not in trans_entries:
                trans_entries[mid] = obj

    # For each active mid: get points from confident mask if exists else base mask
    for mid in active_ids:
        if mid not in trans_entries:
            continue

        conf_fp = os.path.join(out_dir_fp, f"confident_mask_{mid}.npy")
        if os.path.exists(conf_fp):
            conf_mask = np.load(conf_fp)
            conf_mask = (conf_mask > 0).astype(np.uint8)
        else:
            conf_mask = msk_by_id.get(mid, np.zeros_like(obj_union_mask, dtype=np.uint8))

        if conf_mask.sum() == 0:
            continue

        xyz, col = _masked_pcd_open3d(rgb, depth, conf_mask, voxel=float(args.voxel_size), depth_scale=float(args.depth_metric))
        if xyz.shape[0] == 0:
            continue

        # downsample kpst points if too many (keep deterministic: first K)
        max_k = int(args.max_kpst_per_part)
        if max_k > 0 and xyz.shape[0] > max_k:
            xyz = xyz[:max_k]

        obj = trans_entries[mid]
        rot_diff_l = obj['camera_coord_rot_diff']
        trans_l = obj['camera_coord_trans']

        kps = xyz.astype(np.float32)
        kpst = [kps]

        kps_h = np.concatenate([kps - np.array(trans_l[0], dtype=np.float32).reshape(1, 3),
                                np.ones((kps.shape[0], 1), dtype=np.float32)], axis=1)

        for it in range(len(rot_diff_l) - 1):
            rot_diff = np.array(rot_diff_l[it + 1], dtype=np.float32)
            trans_pose = np.array(trans_l[it + 1], dtype=np.float32)

            Tmat = transform_vec2mat(rot_diff, zero_trans)
            kps_future = (Tmat @ kps_h.T).T
            kps_future = kps_future[:, :3] + trans_pose.reshape(1, 3)
            kpst.append(kps_future.astype(np.float32))

        kpst = np.stack(kpst, axis=1)  # (N,T,3)
        kpst_traj_list.append(kpst)
        kpst_part_id_list.append(np.ones((kpst.shape[0], 1), dtype=np.float32) * float(mid))

        # part name
        try:
            i_mid = active_ids.index(mid)
            kpst_part_names.append(parts[i_mid])
        except Exception:
            kpst_part_names.append(str(mid))

    if len(kpst_traj_list) > 0:
        kpst_traj = np.concatenate(kpst_traj_list, axis=0)
        kpst_part_id = np.concatenate(kpst_part_id_list, axis=0)

        # camera shaking filter (same as original)
        kpst_dis = np.linalg.norm(kpst_traj[:, 0, :] - kpst_traj[:, -1, :], axis=1)
        if clip.get('object', '') in large_static_multipart:
            shake_idx = np.where(kpst_dis < float(args.static_threshold))[0]
        else:
            shake_idx = np.where(kpst_dis < float(args.static_threshold) / 8.0)[0]

        if shake_idx.shape[0] > 0:
            relative_kpst = kpst_traj - kpst_traj[:, 0:1, :]
            shaking_fixed = relative_kpst[shake_idx, :, :].mean(axis=0, keepdims=True)
            kpst_traj = kpst_traj - shaking_fixed

        np.save(os.path.join(out_dir_fp, 'kpst_traj.npy'), kpst_traj)
        np.save(os.path.join(out_dir_fp, 'kpst_part_id.npy'), kpst_part_id)

        # json meta (like step3_clips_kpst_*.json)
        clip['kpst_part'] = kpst_part_names

    # 2) build pcd.npy (tool+object only)
    # object union pcd
    obj_xyz, obj_rgb = _masked_pcd_open3d(rgb, depth, obj_union_mask, voxel=float(args.voxel_size), depth_scale=float(args.depth_metric))
    hand_xyz, hand_rgb = _masked_pcd_open3d(rgb, depth, hand_mask, voxel=float(args.voxel_size), depth_scale=float(args.depth_metric))

    if hand_xyz.shape[0] > 0 and obj_xyz.shape[0] > 0:
        hand_xyz_g, hand_rgb_g = _gripper_like_hand(hand_xyz, hand_rgb, obj_xyz, q_contact=float(args.q_contact), min_pts=int(args.min_hand_pts))
    else:
        hand_xyz_g, hand_rgb_g = hand_xyz, hand_rgb

    xyz_s, rgb_s, label_s = _balanced_sample_tool_obj(
        hand_xyz_g, hand_rgb_g,
        obj_xyz, obj_rgb,
        total_points=int(args.n_pcd_points),
        tool_ratio=float(args.tool_point_ratio),
    )

    spcd = np.concatenate([xyz_s, rgb_s, label_s], axis=1).astype(np.float32)
    np.save(os.path.join(out_dir_fp, 'pcd.npy'), spcd)



def step34_generate(args, step2_fp: str) -> str:
    org_clip_list = _read_json_any(step2_fp)
    print("Total step2 clips:", len(org_clip_list))

    json_cache = os.path.join(args.output_root, "json_cache")
    _ensure_dir(json_cache)

    clip_list_out = []

    # limit count only when > 0; 0/negative means no limit
    if args.max_clips_step34 is not None and int(args.max_clips_step34) > 0:
        org_clip_list = org_clip_list[:int(args.max_clips_step34)]

    for clip in tqdm(org_clip_list, desc="step34"):
        out_dir_fp = os.path.join(args.output_root, "data", str(int(clip["id"])))
        _ensure_dir(out_dir_fp)

        try:
            # step3 masks
            hand_m, obj_m, active_ids, parts = proc_step3_confident_masks_one_clip(args, clip, out_dir_fp)
            if obj_m is None or (hasattr(obj_m, "sum") and obj_m.sum() == 0):
                continue

            # step4 kpst + pcd
            proc_step4_kpst_and_pcd_one_clip(args, clip, out_dir_fp, hand_m, obj_m, active_ids, parts)

            clip_out = {
                "id": int(clip["id"]),
                "index": clip["index"],
                "action": clip["action"],
                "object": clip["object"],
                "img": int(clip["img"]),
                "kpst_part": clip.get("kpst_part", parts),
            }
            clip_list_out.append(clip_out)
        except FileNotFoundError as e:
            print(f"[WARN] step34 skip clip id={clip.get('id')} missing files: {e}")
            continue
        except Exception as e:
            print(f"[WARN] step34 skip clip id={clip.get('id')} due to error: {e}")
            continue

    out_fp = os.path.join(json_cache, f"step3_clips_kpst_0_{len(clip_list_out)-1}.json")
    with open(out_fp, "w") as f:
        json.dump(clip_list_out, f, indent=4)

    print("[STEP34] saved json:", out_fp, "clips:", len(clip_list_out))
    return out_fp

# ----------------------------- main -----------------------------

def main():
    ap = argparse.ArgumentParser()

    ap.add_argument('--data_root', type=str, required=True)
    ap.add_argument('--anno_root', type=str, required=True)
    ap.add_argument('--idx_file', type=str, required=True)
    ap.add_argument('--output_root', type=str, required=True)

    ap.add_argument('--only_seq', type=str, default=None, help='process only one sequence index')
    ap.add_argument('--max_clips', type=int, default=None, help='limit number of clips in step1/2')
    ap.add_argument('--max_clips_step34', type=int, default=3, help='limit number of clips for step3/4 debug')

    # sampling and masks
    ap.add_argument('--depth_metric', type=float, default=1000.0)
    ap.add_argument('--pre_sample', type=int, default=4)
    ap.add_argument('--aft_clip_interval', type=float, default=0.15)
    ap.add_argument('--clip_duration', type=float, default=1.5)
    ap.add_argument('--traj_len', type=int, default=3)

    ap.add_argument('--voxel_size', type=float, default=0.0)
    ap.add_argument('--obj_erode_iter', type=int, default=2)
    ap.add_argument('--hand_erode_iter', type=int, default=2)
    ap.add_argument('--mask_filter_len', type=int, default=1)

    ap.add_argument('--static_threshold', type=float, default=0.02)

    # pcd sampling
    ap.add_argument('--n_pcd_points', type=int, default=1024)
    ap.add_argument('--tool_point_ratio', type=float, default=0.7)
    ap.add_argument('--q_contact', type=float, default=0.10)
    ap.add_argument('--min_hand_pts', type=int, default=200)

    # kpst
    ap.add_argument('--max_kpst_per_part', type=int, default=800)

    args = ap.parse_args()

    _ensure_dir(args.output_root)
    _ensure_dir(os.path.join(args.output_root, "data"))

    step1_fp = step1_clips_gen(args)
    step2_fp = step2_trajs_gen(args, step1_fp)
    step34_generate(args, step2_fp)


if __name__ == '__main__':
    main()