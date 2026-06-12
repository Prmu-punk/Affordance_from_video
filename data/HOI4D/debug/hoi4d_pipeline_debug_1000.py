#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
HOI4D lightweight *full* pipeline DEBUG (step1->step2->step3/4) - v3

Fixes over v2:
A) Contact-gated start frame is STRICT and STABLE:
   - require_contact + consecutive K frames with 3D contact (hand->obj distance quantile)
B) Never "borrow object points to fill tool points" (prevents far object points labeled as tool)
C) Tool points must be near object:
   - keep only tool points within tool_max_dist to object (after gripper filtering)
D) If tool/object has zero points after filtering -> skip this clip (instead of faking labels)

"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Tuple, Optional

import numpy as np
from tqdm import tqdm
import cv2

try:
    import open3d as o3d
except Exception as e:
    raise ImportError("Please install open3d: pip install open3d") from e

from scipy.spatial.transform import Rotation as Rt

# local helpers (copied from your repo)
from hoi4d_tool import read_rtd, num2d, transform_vec2mat, get_class
from pixel2category import get_mask_and_label
from scene2frame import get_foreground_depths_and_labels  # noqa: F401

# your extracted helpers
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
    _safe_objpose2mseg,
    _save_overlay,
    _masked_pcd_open3d,
    _gripper_like_hand,
)

# ----------------------------- constants -----------------------------
ac_actions = [
    "open", "close", "push", "pull",
    "pick up", "pickup", "put down", "putdown",
    "turn on", "turnon", "cut",
]

uc_actions = [
    "binding", "dig", "decap", "stop", "press", "grasp",
]

ua_actions = [
    "rest", "look around", "read", "go", "sit", "squat",
    "reach out", "reachout", "paper-cut", "dump",
    "carry both hands", "carrybothhands", "smash", "carry",
]

cls_name = {
    'C1': 'Toy Car', 'C2': 'Mug', 'C3': 'Laptop', 'C4': 'Storage Furniture',
    'C5': 'Bottle', 'C6': 'Safe', 'C7': 'Bowl', 'C8': 'Bucket', 'C9': 'Scissors',
    'C11': 'Pliers', 'C12': 'Kettle', 'C13': 'Knife', 'C14': 'Trash Can',
    'C17': 'Lamp', 'C18': 'Stapler', 'C20': 'Chair'
}
large_static_multipart = ['Storage Furniture', 'Laptop', 'Safe', 'Trash Can', 'Bucket']


# ----------------------------- small utils -----------------------------

def _parse_csv_list(s: str) -> List[str]:
    s = (s or "").strip()
    if not s:
        return []
    return [x.strip() for x in s.split(",") if x.strip()]


def _safe_find_2dseg_png(anno_root: str, seq_index: str, frame: int):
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
    dep = depth_u16.astype(np.float32)
    valid = (dep > 0)

    # depth discontinuity
    if fp_edge_mm > 0:
        gx = np.abs(np.diff(dep, axis=1, prepend=dep[:, :1]))
        gy = np.abs(np.diff(dep, axis=0, prepend=dep[:1, :]))
        edge_d = (gx > fp_edge_mm) | (gy > fp_edge_mm)
        valid &= (~edge_d)

    # local consistency
    if fp_local_mm > 0:
        blur = cv2.blur(dep, (3, 3))
        valid &= (np.abs(dep - blur) < fp_local_mm)

    # RGB edge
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
    return (mask_u8.astype(bool) & (valid_u8.astype(bool))).astype(np.uint8)


def _mask_touch_2d(hand_mask: np.ndarray, obj_mask: np.ndarray, dilate_px: int = 5, min_inter: int = 50) -> bool:
    if hand_mask is None or obj_mask is None:
        return False
    if hand_mask.sum() == 0 or obj_mask.sum() == 0:
        return False
    k = 2 * int(dilate_px) + 1
    ker = np.ones((k, k), np.uint8)
    h = cv2.dilate(hand_mask.astype(np.uint8), ker, iterations=1)
    o = cv2.dilate(obj_mask.astype(np.uint8),  ker, iterations=1)
    inter = (h & o).sum()
    return int(inter) >= int(min_inter)


def _touch_3d_by_min_dist(
    rgb: np.ndarray, depth: np.ndarray,
    hand_mask: np.ndarray, obj_mask: np.ndarray,
    depth_scale: float,
    voxel: float,
    dist_th: float,
    q: float,
    max_obj_pts: int = 2000
) -> Tuple[bool, float, float, float]:
    """
    Return (ok, qdist, med, mindist)
    """
    hand_xyz, _ = _masked_pcd_open3d(rgb, depth, hand_mask, voxel=voxel, depth_scale=depth_scale)
    obj_xyz,  _ = _masked_pcd_open3d(rgb, depth, obj_mask,  voxel=voxel, depth_scale=depth_scale)
    if hand_xyz.shape[0] < 50 or obj_xyz.shape[0] < 80:
        return False, 1e9, 1e9, 1e9

    M = obj_xyz.shape[0]
    if M > max_obj_pts:
        idx = np.random.choice(M, max_obj_pts, replace=False)
        obj_s = obj_xyz[idx]
    else:
        obj_s = obj_xyz

    d2 = ((hand_xyz[:, None, :] - obj_s[None, :, :]) ** 2).sum(axis=-1)
    dmin = np.sqrt(d2.min(axis=1))
    qdist = float(np.quantile(dmin, q))
    med = float(np.quantile(dmin, 0.5))
    mind = float(dmin.min())
    ok = qdist < float(dist_th)
    return ok, qdist, med, mind


def _fixed_sample_points(
    xyz: np.ndarray,
    rgb: np.ndarray,
    n: int,
    allow_upsample: bool = True,
    seed: int = 0
) -> Tuple[np.ndarray, np.ndarray]:
    if xyz.shape[0] == 0 or n <= 0:
        return xyz, rgb
    rng = np.random.default_rng(seed)
    m = int(xyz.shape[0])
    if m == n:
        return xyz, rgb
    if m > n:
        idx = rng.choice(m, size=n, replace=False)
        return xyz[idx], rgb[idx]
    if not allow_upsample:
        return xyz, rgb
    idx = rng.choice(m, size=n, replace=True)
    return xyz[idx], rgb[idx]


def _keep_largest_cluster_np(xyz: np.ndarray, eps: float = 0.02, min_points: int = 30) -> np.ndarray:
    '''Keep only the largest DBSCAN cluster (Open3D) to suppress far-away outliers.'''
    if xyz is None or xyz.shape[0] == 0:
        return xyz
    if min_points <= 1 or xyz.shape[0] < min_points:
        return xyz
    try:
        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(np.ascontiguousarray(xyz.astype(np.float64)))
        labels = np.array(pc.cluster_dbscan(eps=float(eps), min_points=int(min_points), print_progress=False))
        if labels.size == 0:
            return xyz
        valid = labels >= 0
        if valid.sum() == 0:
            return xyz
        counts = np.bincount(labels[valid])
        largest = int(counts.argmax())
        keep = labels == largest
        if keep.sum() == 0:
            return xyz
        return xyz[keep]
    except Exception:
        return xyz


def _step_gate_points(prev_xyz: np.ndarray, curr_xyz: np.ndarray, max_step: float) -> np.ndarray:
    '''If a point jumps too far between frames, freeze it to previous position.'''
    if prev_xyz is None or curr_xyz is None or prev_xyz.shape != curr_xyz.shape:
        return curr_xyz
    if max_step <= 0:
        return curr_xyz
    d = np.linalg.norm(curr_xyz - prev_xyz, axis=1)
    bad = d > float(max_step)
    if bad.any():
        out = curr_xyz.copy()
        out[bad] = prev_xyz[bad]
        return out
    return curr_xyz


def _drop_bad_tool_query_points(tool_kpst: np.ndarray, base_obj_xyz: np.ndarray | None, args) -> np.ndarray:
    '''Drop tool query points with obviously broken trajectories (flying to infinity).

    Heuristics (per point):
      - max per-step displacement <= tool_bad_max_step
      - overall span <= tool_bad_span
      - optional: distance to object <= tool_obj_max_dist (using base object cloud)
      - outlier step fraction <= tool_bad_outlier_frac
    '''
    if tool_kpst is None or tool_kpst.size == 0:
        return tool_kpst

    P, T, _ = tool_kpst.shape
    if T < 2 or P == 0:
        return tool_kpst

    bad_max_step = float(getattr(args, 'tool_bad_max_step', 0.12))
    bad_span = float(getattr(args, 'tool_bad_span', 0.25))
    step_thr = float(getattr(args, 'tool_step_max', 0.06))
    bad_frac = float(getattr(args, 'tool_bad_outlier_frac', 0.25))
    obj_max = float(getattr(args, 'tool_obj_max_dist', 0.20))

    step = np.linalg.norm(tool_kpst[:, 1:, :] - tool_kpst[:, :-1, :], axis=2)  # (P, T-1)
    max_step = step.max(axis=1)
    outlier_frac = (step > step_thr).mean(axis=1)
    span = np.linalg.norm(tool_kpst[:, -1, :] - tool_kpst[:, 0, :], axis=1)

    keep = (max_step <= bad_max_step) & (span <= bad_span) & (outlier_frac <= bad_frac)

    if base_obj_xyz is not None and base_obj_xyz.shape[0] > 0 and obj_max > 0:
        # subsample object for fast distance
        obj = base_obj_xyz
        if obj.shape[0] > 3000:
            rs = np.random.RandomState(0)
            obj = obj[rs.choice(obj.shape[0], 3000, replace=False)]
        # distance from tool points at base frame to object
        p0 = tool_kpst[:, 0, :]
        # (P, M) -> (P)
        d2 = ((p0[:, None, :] - obj[None, :, :]) ** 2).sum(axis=2)
        dmin = np.sqrt(d2.min(axis=1))
        keep = keep & (dmin <= obj_max)

    # ensure not drop everything
    if keep.sum() < max(16, int(P * 0.1)):
        # keep the most stable points
        score = max_step + 0.5 * span
        order = np.argsort(score)
        k = max(16, int(P * 0.25))
        keep = np.zeros_like(keep)
        keep[order[:k]] = True

    return tool_kpst[keep]


def _adaptive_masked_pcd(
    rgb: np.ndarray,
    depth: np.ndarray,
    mask_u8: np.ndarray,
    depth_scale: float,
    voxel_init: float,
    target_min: int,
    target_max: int,
    max_tries: int = 7,
) -> Tuple[np.ndarray, np.ndarray, float]:
    base = float(voxel_init)
    candidates = []
    for s in [1.0, 0.7, 0.5, 0.35, 0.25, 0.18]:
        v = base * s
        if v > 1e-4:
            candidates.append(v)
    for s in [1.4, 2.0, 3.0]:
        candidates.append(base * s)

    best_xyz = np.zeros((0, 3), np.float32)
    best_rgb = np.zeros((0, 3), np.float32)
    best_vox = base
    best_score = 1e18

    tries = 0
    for vox in candidates:
        tries += 1
        if tries > max_tries:
            break
        xyz, col = _masked_pcd_open3d(rgb, depth, mask_u8, voxel=float(vox), depth_scale=float(depth_scale))
        n = int(xyz.shape[0])
        if target_min <= n <= target_max:
            return xyz, col, vox
        if n < target_min:
            score = (target_min - n) * 2.0
        else:
            score = (n - target_max) * 1.0
        if score < best_score:
            best_score = score
            best_xyz, best_rgb, best_vox = xyz, col, vox

    return best_xyz, best_rgb, best_vox


def _balanced_sample_tool_obj_strict(
    tool_xyz: np.ndarray, tool_rgb: np.ndarray,
    obj_xyz: np.ndarray, obj_rgb: np.ndarray,
    total_points: int,
    tool_ratio: float,
    allow_upsample_tool: bool,
    allow_upsample_obj: bool,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    IMPORTANT CHANGE (v3):
    - NEVER borrow obj points to fill tool points (and vice versa).
    - If one class is empty -> caller should skip clip.
    """
    rng = np.random.default_rng(seed)
    total_points = int(total_points)
    tool_n = int(round(total_points * float(tool_ratio)))
    obj_n = total_points - tool_n

    def sample(xyz, rgb, n, allow_up):
        if xyz.shape[0] == 0 or n <= 0:
            return np.zeros((0,3), np.float32), np.zeros((0,3), np.float32)
        m = xyz.shape[0]
        if m >= n:
            idx = rng.choice(m, size=n, replace=False)
        else:
            if not allow_up:
                idx = np.arange(m)
            else:
                idx = rng.choice(m, size=n, replace=True)
        return xyz[idx].astype(np.float32), rgb[idx].astype(np.float32)

    txyz, trgb = sample(tool_xyz, tool_rgb, tool_n, allow_up=allow_upsample_tool)
    oxyz, orgb = sample(obj_xyz,  obj_rgb,  obj_n,  allow_up=allow_upsample_obj)

    # final safety: enforce exact total length by upsampling WITHIN SAME CLASS
    if txyz.shape[0] != tool_n:
        if txyz.shape[0] == 0:
            # caller should have skipped
            pass
        else:
            need = tool_n - txyz.shape[0]
            idx = rng.choice(txyz.shape[0], size=need, replace=True)
            txyz = np.concatenate([txyz, txyz[idx]], axis=0)
            trgb = np.concatenate([trgb, trgb[idx]], axis=0)

    if oxyz.shape[0] != obj_n:
        if oxyz.shape[0] == 0:
            pass
        else:
            need = obj_n - oxyz.shape[0]
            idx = rng.choice(oxyz.shape[0], size=need, replace=True)
            oxyz = np.concatenate([oxyz, oxyz[idx]], axis=0)
            orgb = np.concatenate([orgb, orgb[idx]], axis=0)

    xyz = np.concatenate([txyz, oxyz], axis=0)
    rgb = np.concatenate([trgb, orgb], axis=0)
    label = np.concatenate([
        np.ones((txyz.shape[0],1), np.float32),
        np.zeros((oxyz.shape[0],1), np.float32),
    ], axis=0)

    # truncate if any drift
    if xyz.shape[0] > total_points:
        xyz = xyz[:total_points]
        rgb = rgb[:total_points]
        label = label[:total_points]

    # pad within existing points (rare)
    if xyz.shape[0] < total_points:
        need = total_points - xyz.shape[0]
        if xyz.shape[0] > 0:
            idx = rng.choice(xyz.shape[0], size=need, replace=True)
            xyz = np.concatenate([xyz, xyz[idx]], axis=0)
            rgb = np.concatenate([rgb, rgb[idx]], axis=0)
            label = np.concatenate([label, label[idx]], axis=0)
        else:
            xyz = np.zeros((total_points,3), np.float32)
            rgb = np.zeros((total_points,3), np.float32)
            label = np.zeros((total_points,1), np.float32)

    return xyz.astype(np.float32), rgb.astype(np.float32), label.astype(np.float32)


def _keep_tool_near_object(tool_xyz: np.ndarray, tool_rgb: np.ndarray, obj_xyz: np.ndarray,
                          max_dist: float, keep_at_least: int = 50) -> Tuple[np.ndarray, np.ndarray]:
    """
    Hard constraint: tool points must be near object (prevents far tool outliers).
    """
    if tool_xyz.shape[0] == 0 or obj_xyz.shape[0] == 0:
        return tool_xyz, tool_rgb

    # subsample obj for speed
    M = obj_xyz.shape[0]
    if M > 2000:
        idx = np.random.choice(M, 2000, replace=False)
        obj_s = obj_xyz[idx]
    else:
        obj_s = obj_xyz

    d2 = ((tool_xyz[:, None, :] - obj_s[None, :, :]) ** 2).sum(axis=-1)
    dmin = np.sqrt(d2.min(axis=1))
    keep = dmin <= float(max_dist)

    if keep.sum() >= int(keep_at_least):
        return tool_xyz[keep], tool_rgb[keep]

    # if too strict, fall back: keep nearest K
    order = np.argsort(dmin)
    k = min(int(keep_at_least), tool_xyz.shape[0])
    sel = order[:k]
    return tool_xyz[sel], tool_rgb[sel]


def _find_contact_frame(args, clip: dict) -> Optional[int]:
    """
    Search from clip['img'] forward for the first frame where
    contact is satisfied for CONSECUTIVE K frames.
    """
    seq_index = clip['index']
    start = int(clip['img'])

    hit = 0
    first_hit = None

    for t in range(start, start + int(args.contact_search_len)):
        rgb_fp = _rgb_path(args.data_root, seq_index, t)
        dep_fp = _depth_path(args.data_root, seq_index, t)
        msk_fp = _safe_find_2dseg_png(args.anno_root, seq_index, t)
        if (msk_fp is None) or (not os.path.exists(rgb_fp)) or (not os.path.exists(dep_fp)):
            hit = 0
            first_hit = None
            continue

        try:
            rgb = _load_rgb(rgb_fp)
            depth = _load_depth(dep_fp)
            msk_list, labels = get_mask_and_label(msk_fp)
            labels = [int(x) for x in labels]
        except Exception:
            hit = 0
            first_hit = None
            continue

        # masks
        cls = get_class(seq_index)
        cam_trans = clip.get('camera_coord_transformation', [])
        active_ids, _parts = _collect_active_mseg_ids(cls, cam_trans, labels)
        msk_by_id = {int(lb): (msk_list[i] > 0).astype(np.uint8) for i, lb in enumerate(labels)}

        hand_motion_labels = _semantic_hand_motion_labels(cls)
        hand_mask = np.zeros(depth.shape, dtype=np.uint8)
        for hid in hand_motion_labels:
            if hid in msk_by_id:
                hand_mask |= msk_by_id[hid]

        obj_union = np.zeros(depth.shape, dtype=np.uint8)
        for mid in active_ids:
            if mid in msk_by_id:
                obj_union |= msk_by_id[mid]

        # optional flying-pixel filtering
        valid_base = _compute_flying_valid_mask(
            rgb, depth,
            fp_edge_mm=float(args.fp_edge_mm),
            fp_rgb_edge=bool(args.fp_rgb_edge),
            fp_rgb_edge_px=int(args.fp_rgb_edge_px),
            fp_local_mm=float(args.fp_local_mm),
        ) if args.fp_enable else None
        hand_mask = _apply_valid_to_mask(hand_mask, valid_base)
        obj_union = _apply_valid_to_mask(obj_union, valid_base)

        obj_union_e = _erode_inside(obj_union, int(args.obj_erode_iter))
        hand_mask_e = _erode_outside(hand_mask, int(args.hand_erode_iter))
        hand_mask_e = _dilate(hand_mask_e, int(args.hand_dilate_iter))

        # 2D quick precheck (optional but helps speed)
        if args.contact_use_2d and (not _mask_touch_2d(hand_mask_e, obj_union_e,
                                                      dilate_px=int(args.contact_dilate_px),
                                                      min_inter=int(args.contact_min_inter))):
            hit = 0
            first_hit = None
            continue

        ok3d, qdist, med, mind = _touch_3d_by_min_dist(
            rgb, depth,
            hand_mask_e, obj_union_e,
            depth_scale=float(args.depth_metric),
            voxel=float(args.contact_voxel),
            dist_th=float(args.contact_dist_th),
            q=float(args.contact_q),
        )

        if args.contact_debug_print:
            print(f"[contact] t={t} ok={ok3d} q={qdist:.4f} med={med:.4f} min={mind:.4f}")

        if ok3d:
            if first_hit is None:
                first_hit = t
            hit += 1
            if hit >= int(args.contact_consecutive):
                return int(first_hit)
        else:
            hit = 0
            first_hit = None

    return None




# ----------------------------- Traj/Shake utilities -----------------------------

def _robust_shake_filter(kpst_traj: np.ndarray,
                         kpst_part_id: np.ndarray | None,
                         obj_name: str,
                         static_threshold: float,
                         **kwargs) -> np.ndarray:
    """Official-style camera shaking filter from HOI4D label_gen.py.

    - Pick "static" points whose displacement between t0 and t_last is small.
    - Estimate camera shake as the mean *relative* motion of those points.
    - Subtract it from all points.

    Note: we exclude tool points (part_id == 2) from being used as "static" anchors.
    """
    if kpst_traj is None or kpst_traj.size == 0:
        return kpst_traj

    # displacement magnitude
    kpst_dis = np.linalg.norm(kpst_traj[:, 0, :] - kpst_traj[:, -1, :], axis=1)  # (N,)

    if kpst_part_id is not None and kpst_part_id.size == kpst_dis.size:
        pid = kpst_part_id.reshape(-1)
        kpst_dis = kpst_dis.copy()
        kpst_dis[pid == 2] = np.inf  # never use tool points as static anchors

    if obj_name in large_static_multipart:
        thr = float(static_threshold)            # e.g. 4cm for large multi-part objects
    else:
        thr = float(static_threshold) / 8.0      # e.g. 0.5cm for small rigid objects

    shake_idx = np.where(kpst_dis < thr)[0]
    if shake_idx.shape[0] > 0:
        relative_kpst = kpst_traj - kpst_traj[:, 0:1, :]
        shaking_fixed = relative_kpst[shake_idx, :, :].mean(axis=0, keepdims=True)  # (1,T,3)
        kpst_traj = kpst_traj - shaking_fixed
    return kpst_traj
def _pc_to_base(points: np.ndarray, ex_base: np.ndarray, ex_t: np.ndarray) -> np.ndarray:
    """Transform points from camera-t coordinates into base camera coordinates."""
    if points.shape[0] == 0:
        return points
    P = np.concatenate([points.astype(np.float32), np.ones((points.shape[0], 1), np.float32)], axis=1)
    T = ex_base @ np.linalg.inv(ex_t)
    Pb = (T @ P.T).T[:, :3]
    return Pb


def _rigid_icp_transform(src: np.ndarray, tgt: np.ndarray, max_corr: float, max_iter: int, min_fitness: float = 0.15, max_rmse: float = 0.02) -> np.ndarray | None:
    """Estimate rigid transform (4x4) aligning src->tgt using Open3D ICP (point-to-point)."""
    if src.shape[0] < 50 or tgt.shape[0] < 50:
        return None
    try:
        psrc = o3d.geometry.PointCloud()
        ptgt = o3d.geometry.PointCloud()
        psrc.points = o3d.utility.Vector3dVector(src.astype(np.float64, copy=False))
        ptgt.points = o3d.utility.Vector3dVector(tgt.astype(np.float64, copy=False))
        reg = o3d.pipelines.registration.registration_icp(
            psrc, ptgt,
            float(max_corr),
            np.eye(4, dtype=np.float64),
            o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=int(max_iter))
        )
        # Reject unstable ICP results (prevents trajectory exploding)
        if hasattr(reg, 'fitness') and reg.fitness < float(min_fitness):
            return None
        if hasattr(reg, 'inlier_rmse') and reg.inlier_rmse > float(max_rmse):
            return None
        return reg.transformation.astype(np.float32)
    except Exception:
        return None


def _compute_tool_query_traj(args, clip: dict, base_frame: int,
                            out_dir_fp: str,
                            base_tool_xyz: np.ndarray,
                            base_obj_xyz: np.ndarray,
                            hand_motion_labels: list[int]) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """Generate tool(query) trajectories (hand points) in *base camera coordinates*.

    We follow the spirit of HOI4D's official pipeline: rely on per-frame masking + camera extrinsics,
    and track hand query points by nearest-neighbor association across frames (non-rigid, more stable
    than forcing a global rigid ICP).

    Returns:
      tool_kpst: (P,T,3)
      tool_pid : (P,1) all 2
    """
    if base_tool_xyz is None or base_tool_xyz.shape[0] == 0:
        return None, None

    # optional: keep only the largest spatial cluster for tool to suppress far outliers
    if bool(getattr(args, 'tool_cluster_enable', True)):
        base_tool_xyz = _keep_largest_cluster_np(
            base_tool_xyz,
            eps=float(getattr(args, 'tool_cluster_eps', 0.02)),
            min_points=int(getattr(args, 'tool_cluster_min_pts', 30))
        )
        if base_tool_xyz is None or base_tool_xyz.shape[0] == 0:
            return None, None

    seq_index = clip['index']
    traj_idx = clip.get('traj_idx', None)
    if traj_idx is None or len(traj_idx) < 2:
        return None, None

    camera_fp = os.path.join(args.anno_root, seq_index, '3Dseg', 'output.log')
    if not os.path.exists(camera_fp):
        return None, None
    try:
        outCam = o3d.io.read_pinhole_camera_trajectory(camera_fp).parameters
    except Exception:
        return None, None

    if base_frame < 0 or base_frame >= len(outCam):
        return None, None

    ex_base = outCam[base_frame].extrinsic

    # sample query points on tool (fixed count)
    P = int(getattr(args, 'tool_traj_points', 256))
    if P <= 0:
        return None, None

    tool_xyz_q, _ = _fixed_sample_points(
        base_tool_xyz,
        np.zeros_like(base_tool_xyz),
        P,
        allow_upsample=True,
        seed=int(clip.get('id', 0)) + 2025
    )
    tool_xyz_q = tool_xyz_q.astype(np.float32)

    tool_kpst = [tool_xyz_q]

    # NN tracking threshold (meters)
    nn_max = float(getattr(args, 'tool_nn_max_dist', 0.03))
    step_max = float(getattr(args, 'tool_step_max', 0.06))
    step_gate = bool(getattr(args, 'tool_step_gate_enable', True))

    for t in traj_idx[1:]:
        if t < 0 or t >= len(outCam):
            tool_kpst.append(tool_kpst[-1].copy())
            continue

        rgb_fp = _rgb_path(args.data_root, seq_index, int(t))
        depth_fp = _depth_path(args.data_root, seq_index, int(t))
        msk_fp = _safe_find_2dseg_png(args.anno_root, seq_index, int(t))
        if (msk_fp is None) or (not os.path.exists(rgb_fp)) or (not os.path.exists(depth_fp)):
            tool_kpst.append(tool_kpst[-1].copy())
            continue

        try:
            rgb = _load_rgb(rgb_fp)
            depth = _load_depth(depth_fp)
            msk_list, labels = get_mask_and_label(msk_fp)
            labels = [int(x) for x in labels]
            msk_by_id = {int(lb): (msk_list[i] > 0).astype(np.uint8) for i, lb in enumerate(labels)}
        except Exception:
            tool_kpst.append(tool_kpst[-1].copy())
            continue

        hand_mask = np.zeros(depth.shape, dtype=np.uint8)
        for hid in hand_motion_labels:
            if hid in msk_by_id:
                hand_mask |= msk_by_id[hid]

        # keep your existing morphology knobs
        if int(getattr(args, 'hand_dilate_iter', 0)) > 0:
            k = int(args.hand_dilate_iter)
            ker = np.ones((3, 3), np.uint8)
            hand_mask = cv2.dilate(hand_mask.astype(np.uint8), ker, iterations=k)

        if int(getattr(args, 'hand_erode_iter', 0)) > 0:
            hand_mask = _erode_outside(hand_mask, int(args.hand_erode_iter))

        # flying pixel filtering (depth-based)
        if getattr(args, 'fp_enable', False):
            valid_depth = _depth_valid_mask(
                depth,
                edge_mm=float(getattr(args, 'fp_edge_mm', 80.0)),
                local_mm=float(getattr(args, 'fp_local_mm', 60.0))
            )
            hand_mask = (hand_mask.astype(bool) & valid_depth).astype(np.uint8)

        # build hand points in this frame
        hand_xyz, hand_rgb = _adaptive_masked_pcd(
            rgb, depth, hand_mask,
            voxel=float(getattr(args, 'hand_voxel_size', args.voxel_size)),
            depth_scale=float(args.depth_metric),
            min_pts=int(getattr(args, 'hand_points_min', 800)),
            max_pts=int(getattr(args, 'hand_points_max', 6000)),
            allow_upsample=bool(getattr(args, 'allow_upsample_hand', False)),
            seed=int(clip.get('id', 0)) + int(t) + 17
        )
        if hand_xyz.shape[0] == 0:
            tool_kpst.append(tool_kpst[-1].copy())
            continue

        # map to base camera coord
        hand_xyz_b = _pc_to_base(hand_xyz, ex_base, outCam[int(t)].extrinsic)

        # optional: suppress far-away clusters in this frame's hand cloud
        if bool(getattr(args, 'tool_cluster_enable', True)):
            hand_xyz_b = _keep_largest_cluster_np(
                hand_xyz_b,
                eps=float(getattr(args, 'tool_cluster_eps', 0.02)),
                min_points=int(getattr(args, 'tool_cluster_min_pts', 30))
            )
            if hand_xyz_b is None or hand_xyz_b.shape[0] == 0:
                tool_kpst.append(tool_kpst[-1].copy())
                continue

        # focus on gripper neighborhood of object in base frame (avoid arm-only drift)
        if base_obj_xyz is not None and base_obj_xyz.shape[0] > 0:
            hand_xyz_b, _ = _keep_tool_near_object(
                hand_xyz_b, hand_rgb, base_obj_xyz,
                max_dist=float(getattr(args, 'tool_max_dist_relax', 0.06)),
                keep_at_least=int(getattr(args, 'tool_keep_at_least', 150))
            )
            if hand_xyz_b is None or hand_xyz_b.shape[0] == 0:
                tool_kpst.append(tool_kpst[-1].copy())
                continue

        # downsample target for speed
        max_tgt = int(getattr(args, 'tool_nn_max_tgt', 3000))
        if max_tgt > 0 and hand_xyz_b.shape[0] > max_tgt:
            rs = np.random.RandomState(int(clip.get('id', 0)) + 19 + int(t))
            sel = rs.choice(hand_xyz_b.shape[0], max_tgt, replace=False)
            tgt = hand_xyz_b[sel]
        else:
            tgt = hand_xyz_b

        prev = tool_kpst[-1].astype(np.float32, copy=False)  # (P,3)

        # nearest neighbor association (P x Nt) => OK for P~256, Nt~2000~3000
        d2 = ((prev[:, None, :] - tgt[None, :, :]) ** 2).sum(axis=-1)
        nn = d2.argmin(axis=1)
        mind = np.sqrt(d2[np.arange(prev.shape[0]), nn] + 1e-12)
        pqt = tgt[nn].astype(np.float32, copy=False)

        # reject too-far matches (likely occlusion / mask error)
        far = mind > nn_max
        if np.any(far):
            pqt = pqt.copy()
            pqt[far] = prev[far]

        # step gate to avoid "flying" due to occasional bad matching
        if step_gate:
            pqt = _step_gate_points(prev, pqt, max_step=step_max)

        tool_kpst.append(pqt.astype(np.float32))

    tool_kpst = np.stack(tool_kpst, axis=1)  # (P,T,3)
    tool_pid = np.ones((tool_kpst.shape[0], 1), dtype=np.float32) * 2.0

    if getattr(args, 'save_tool_traj', False):
        np.save(os.path.join(out_dir_fp, 'tool_traj.npy'), tool_kpst)

    return tool_kpst, tool_pid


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
    out_fp = os.path.join(args.output_root, 'step1_clips.json')
    with open(out_fp, 'w') as f:
        json.dump(clip_list, f, indent=4)

    print(f"[STEP1] saved: {out_fp} clips: {len(clip_list)} exclude={args.exclude_classes}")
    return out_fp


# ----------------------------- Step2 -----------------------------

def step2_trajs_gen(args, step1_fp: str) -> str:
    org_clip_list = _read_json_any(step1_fp)
    print("Total step1 clips:", len(org_clip_list))

    zero_rot = np.array([0, 0, 0], dtype=np.float32)
    clip_list = []
    exclude_cls_set = set(_parse_csv_list(args.exclude_classes))

    for org_clip in tqdm(org_clip_list, desc="step2"):
        idx = org_clip['index']
        cls = get_class(idx)
        if cls in exclude_cls_set:
            continue

        obj_pose_root = os.path.join(args.anno_root, idx, 'objpose')
        camera_fp = os.path.join(args.anno_root, idx, '3Dseg', 'output.log')
        if not os.path.isdir(obj_pose_root) or not os.path.exists(camera_fp):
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

            if st < 0 or st >= len(outCam):
                continue

            camera_ex_base = outCam[st].extrinsic
            obj_pose_list = []

            n_object = None
            ok = True
            for traj in traj_idx:
                fp = os.path.join(obj_pose_root, f"{traj}.json")
                if not os.path.exists(fp):
                    fp = os.path.join(obj_pose_root, num2d(traj) + ".json")
                if not os.path.exists(fp):
                    ok = False
                    break

                obj_pose = _safe_read_json(fp)
                if obj_pose is None:
                    ok = False
                    break

                obj_pose = obj_pose.get("dataList", obj_pose.get("objects", None))
                if obj_pose is None:
                    ok = False
                    break

                if n_object is None:
                    n_object = len(obj_pose)

                if traj < 0 or traj >= len(outCam):
                    ok = False
                    break

                camera_ex = outCam[traj].extrinsic
                coord_adjustment = camera_ex_base @ np.linalg.inv(camera_ex)

                obj_pose_timestamp = []
                for anno in obj_pose:
                    try:
                        rot, trans, _ = read_rtd(anno)
                        trans = (coord_adjustment @ np.concatenate([trans, np.ones([1], dtype=np.float32)], axis=0).reshape(4, 1))[:3, 0]
                        obj_pose_timestamp.append({
                            "id": anno.get('id', None),
                            "label": anno.get('label', None),
                            "rot": rot,
                            "trans": trans,
                        })
                    except Exception:
                        ok = False
                        break

                if not ok:
                    break
                obj_pose_list.append(obj_pose_timestamp)

            if not ok or n_object is None or n_object == 0:
                continue

            final_obj_trans_list = []
            for i in range(n_object):
                try:
                    rot_current = obj_pose_list[0][i]["rot"]
                    trans_current = obj_pose_list[0][i]["trans"]
                except Exception:
                    ok = False
                    break

                trans_pose_list = [(np.array([0,0,0], np.float32), trans_current)]
                for idx_t in range(len(obj_pose_list) - 1):
                    rot_next = obj_pose_list[idx_t + 1][i]["rot"]
                    trans_next = obj_pose_list[idx_t + 1][i]["trans"]
                    rot_diff = Rt.from_rotvec(rot_next) * (Rt.from_rotvec(rot_current).inv())
                    rot_diff = rot_diff.as_rotvec()
                    trans_pose_list.append((rot_diff, trans_next))

                final_obj_trans_list.append({
                    "id": obj_pose_list[0][i].get("id", None),
                    "label": obj_pose_list[0][i].get("label", None),
                    "camera_coord_rot_diff": [x[0].tolist() for x in trans_pose_list],
                    "camera_coord_trans": [x[1].tolist() for x in trans_pose_list],
                })

            if not ok:
                continue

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

    out_fp = os.path.join(args.output_root, 'step2_clips_transformation.json')
    with open(out_fp, 'w') as f:
        json.dump(clip_list, f, indent=4)

    print("[STEP2] saved:", out_fp, "clips:", len(clip_list))
    return out_fp


# ----------------------------- Step3/4 -----------------------------

def proc_step3_confident_masks_one_clip(args, clip: dict, out_dir_fp: str):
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
    except Exception:
        return None

    valid_base = _compute_flying_valid_mask(
        rgb, depth,
        fp_edge_mm=float(args.fp_edge_mm),
        fp_rgb_edge=bool(args.fp_rgb_edge),
        fp_rgb_edge_px=int(args.fp_rgb_edge_px),
        fp_local_mm=float(args.fp_local_mm),
    ) if args.fp_enable else None

    try:
        msk_list, labels = get_mask_and_label(msk_fp)
        labels = [int(x) for x in labels]
    except Exception:
        return None

    cls = get_class(seq_index)
    cam_trans = clip.get('camera_coord_transformation', [])
    active_ids, parts = _collect_active_mseg_ids(cls, cam_trans, labels)

    hand_motion_labels = _semantic_hand_motion_labels(cls)
    msk_by_id: Dict[int, np.ndarray] = {int(lb): (msk_list[i] > 0).astype(np.uint8) for i, lb in enumerate(labels)}

    hand_mask = np.zeros(depth.shape, dtype=np.uint8)
    for hid in hand_motion_labels:
        if hid in msk_by_id:
            hand_mask |= msk_by_id[hid]

    obj_union = np.zeros(depth.shape, dtype=np.uint8)
    for mid in active_ids:
        if mid in msk_by_id:
            obj_union |= msk_by_id[mid]

    hand_mask = _apply_valid_to_mask(hand_mask, valid_base)
    obj_union = _apply_valid_to_mask(obj_union, valid_base)

    obj_union_e = _erode_inside(obj_union, int(args.obj_erode_iter))
    hand_mask_e = _erode_outside(hand_mask, int(args.hand_erode_iter))
    hand_mask_e = _dilate(hand_mask_e, int(args.hand_dilate_iter))

    _ensure_dir(out_dir_fp)
    cv2.imwrite(os.path.join(out_dir_fp, "mask_hand.png"), hand_mask_e * 255)
    cv2.imwrite(os.path.join(out_dir_fp, "mask_obj.png"), obj_union_e * 255)
    _save_overlay(rgb, hand_mask_e, obj_union_e, os.path.join(out_dir_fp, "overlay_obj_hand.png"))

    # v3: 这里不改你“多帧 confident mask”逻辑（你目前主要问题不在这）
    return hand_mask_e, obj_union_e, active_ids, parts


def proc_step4_kpst_and_pcd_one_clip(
    args,
    clip: dict,
    out_dir_fp: str,
    hand_mask: np.ndarray,
    obj_union_mask: np.ndarray,
    active_ids: List[int],
    parts: List[str],
):
    """
    DEBUG v4 (simplified & closer to label_gen):

    Given *already filtered* masks (object union + hand, and gripper-like hand will be applied),
    we do TWO things:

      1) Sample query points on OBJECT + HAND (gripper-like hand) with fixed budgets.
      2) Generate KPST trajectories using the SAME rigid transform logic as label_gen:
         - object points are tracked by their matched (mid -> transformation entry)
         - hand points are kept static (repeat base positions), but will receive the same
           camera-shake compensation as object points (so they stay in the same frame).

    We intentionally DO NOT:
      - generate per-part dense KPST from confident masks
      - do tool ICP / cluster / extra tool tricks
    to keep the debug signal clean and avoid redundant chains that can introduce "long tails".
    """
    seq_index = clip['index']
    img_idx = int(clip['img'])

    rgb_fp = _rgb_path(args.data_root, seq_index, img_idx)
    depth_fp = _depth_path(args.data_root, seq_index, img_idx)
    msk_fp = _safe_find_2dseg_png(args.anno_root, seq_index, img_idx)
    if (msk_fp is None) or (not os.path.exists(rgb_fp)) or (not os.path.exists(depth_fp)):
        return

    try:
        rgb = _load_rgb(rgb_fp)
        depth = _load_depth(depth_fp)
        msk_list, labels = get_mask_and_label(msk_fp)
        labels = [int(x) for x in labels]
    except Exception:
        return

    # -------- optional flying-pixel valid mask --------
    valid_base = _compute_flying_valid_mask(
        rgb, depth,
        fp_edge_mm=float(args.fp_edge_mm),
        fp_rgb_edge=bool(args.fp_rgb_edge),
        fp_rgb_edge_px=int(args.fp_rgb_edge_px),
        fp_local_mm=float(args.fp_local_mm),
    ) if getattr(args, "fp_enable", False) else None

    hand_mask = _apply_valid_to_mask(hand_mask, valid_base)
    obj_union_mask = _apply_valid_to_mask(obj_union_mask, valid_base)

    # build id->mask (base frame, from 2Dseg)
    msk_by_id: Dict[int, np.ndarray] = {int(lb): (msk_list[i] > 0).astype(np.uint8) for i, lb in enumerate(labels)}

    # -----------------------------------------
    # (1) Build object UNION PCD (for hand gripper filtering)
    # -----------------------------------------
    obj_xyz_all, obj_rgb_all, _ = _adaptive_masked_pcd(
        rgb, depth, obj_union_mask,
        depth_scale=float(args.depth_metric),
        voxel_init=float(args.voxel_size),
        target_min=int(args.obj_points_min),
        target_max=int(args.obj_points_max),
    )
    if obj_xyz_all.shape[0] == 0:
        return

    # -----------------------------------------
    # (2) Build HAND PCD -> gripper-like hand
    # -----------------------------------------
    hand_xyz, hand_rgb, _ = _adaptive_masked_pcd(
        rgb, depth, hand_mask,
        depth_scale=float(args.depth_metric),
        voxel_init=float(args.hand_voxel_size),
        target_min=int(args.hand_points_min),
        target_max=int(args.hand_points_max),
    )
    if hand_xyz.shape[0] == 0:
        return

    hand_xyz_g, hand_rgb_g = _gripper_like_hand(
        hand_xyz, hand_rgb, obj_xyz_all,
        q_contact=float(args.q_contact),
        min_pts=int(args.min_hand_pts),
    )
    if hand_xyz_g.shape[0] == 0:
        return

    # -----------------------------------------
    # (3) Decide sampling budgets (OBJECT + HAND)
    # -----------------------------------------
    n_total = int(getattr(args, "n_pcd_points", 4096))
    tool_ratio = float(getattr(args, "tool_point_ratio", 0.5))
    n_hand = int(round(n_total * tool_ratio))
    n_hand = max(1, min(n_total - 1, n_hand))
    n_obj = int(n_total - n_hand)

    seed_base = int(clip.get("id", 0)) + 123

    hand_xyz_s, hand_rgb_s = _fixed_sample_points(hand_xyz_g, hand_rgb_g, n_hand, allow_upsample=True, seed=seed_base + 7)

    # -----------------------------------------
    # (4) Match active_ids (mid) -> transformation entry
    # -----------------------------------------
    cls = get_class(seq_index)

    # label -> obj entry from step2
    label_entries = clip.get('camera_coord_transformation', []) or []
    trans_by_mid: Dict[int, dict] = {}

    # We follow your existing safe mapping trick: try multiple num for objpose2mseg
    for obj in label_entries:
        lab = obj.get('label', None)
        if lab is None:
            continue
        for num in range(100):
            info = _safe_objpose2mseg(cls, lab, num=num)
            if info is None:
                break
            mid, _part_name = info
            mid = int(mid)
            if (mid in active_ids) and (mid not in trans_by_mid):
                trans_by_mid[mid] = obj

    # -----------------------------------------
    # (5) Sample OBJECT points per mid (so each point knows its mid)
    # -----------------------------------------
    # Build per-mid point pools using base-frame masks (already filtered/eroded by obj_union_mask).
    # Optionally AND with confident_mask_{mid}.npy if it exists.
    pools_xyz: Dict[int, np.ndarray] = {}
    pools_rgb: Dict[int, np.ndarray] = {}
    pools_cnt: Dict[int, int] = {}

    for mid in active_ids:
        if mid not in trans_by_mid:
            continue
        base_mask = msk_by_id.get(int(mid), None)
        if base_mask is None:
            continue

        # ensure we only keep pixels that are in your processed object union mask
        mask_mid = (base_mask.astype(bool) & obj_union_mask.astype(bool)).astype(np.uint8)

        # use confident mask if available (keeps logic close to official step3, but optional)
        conf_fp = os.path.join(out_dir_fp, f"confident_mask_{mid}.npy")
        if os.path.exists(conf_fp):
            try:
                conf = (np.load(conf_fp) > 0).astype(np.uint8)
                mask_mid = (mask_mid.astype(bool) & conf.astype(bool)).astype(np.uint8)
            except Exception:
                pass

        mask_mid = _apply_valid_to_mask(mask_mid, valid_base)
        if mask_mid.sum() == 0:
            continue

        xyz_mid, rgb_mid, _ = _adaptive_masked_pcd(
            rgb, depth, mask_mid,
            depth_scale=float(args.depth_metric),
            voxel_init=float(args.kpst_voxel_size),
            target_min=int(args.kpst_points_min),
            target_max=int(args.kpst_points_max),
        )
        if xyz_mid.shape[0] == 0:
            continue

        pools_xyz[mid] = xyz_mid
        pools_rgb[mid] = rgb_mid
        pools_cnt[mid] = int(xyz_mid.shape[0])

    if len(pools_cnt) == 0:
        return

    # allocate n_obj across mids proportionally to pool sizes
    mids = list(pools_cnt.keys())
    counts = np.array([pools_cnt[m] for m in mids], dtype=np.float64)
    w = counts / counts.sum()

    alloc = np.floor(w * n_obj).astype(int)
    # ensure at least 1 for as many mids as possible
    if n_obj >= len(mids):
        alloc = np.maximum(alloc, 1)
    # fix sum
    s = int(alloc.sum())
    # distribute remainder
    if s < n_obj:
        rem = n_obj - s
        order = np.argsort(-w)
        for i in range(rem):
            alloc[order[i % len(order)]] += 1
    elif s > n_obj:
        rem = s - n_obj
        order = np.argsort(w)  # remove from smallest weights first
        i = 0
        while rem > 0 and i < len(order):
            j = order[i]
            if alloc[j] > 0:
                alloc[j] -= 1
                rem -= 1
            else:
                i += 1

    # now sample per mid
    obj_xyz_s_list = []
    obj_rgb_s_list = []
    obj_mid_list = []
    for mid, k in zip(mids, alloc.tolist()):
        if k <= 0:
            continue
        xyz_mid = pools_xyz[mid]
        rgb_mid = pools_rgb[mid]
        xyz_s, rgb_s = _fixed_sample_points(xyz_mid, rgb_mid, int(k), allow_upsample=True, seed=seed_base + 1000 + int(mid))
        obj_xyz_s_list.append(xyz_s)
        obj_rgb_s_list.append(rgb_s)
        obj_mid_list.append(np.ones((xyz_s.shape[0], 1), dtype=np.float32) * float(mid))

    if len(obj_xyz_s_list) == 0:
        return

    obj_xyz_s = np.concatenate(obj_xyz_s_list, axis=0).astype(np.float32)
    obj_rgb_s = np.concatenate(obj_rgb_s_list, axis=0).astype(np.float32)
    obj_mid_s = np.concatenate(obj_mid_list, axis=0).astype(np.float32)  # (Nobj,1)

    # -----------------------------------------
    # (6) KPST trajectory generation (label_gen style)
    # -----------------------------------------
    # Determine T from any transformation entry
    any_mid = int(obj_mid_s[0, 0])
    rot_diff_l = trans_by_mid[any_mid]["camera_coord_rot_diff"]
    trans_l = trans_by_mid[any_mid]["camera_coord_trans"]
    T = int(len(rot_diff_l))  # equals traj_len+1

    # object traj (Nobj, T, 3)
    kpst_obj = np.zeros((obj_xyz_s.shape[0], T, 3), dtype=np.float32)

    zero_trans = np.array([0, 0, 0], dtype=np.float32)
    # compute per mid in batches
    for mid in np.unique(obj_mid_s.astype(int).reshape(-1)):
        mid = int(mid)
        sel = np.where(obj_mid_s.reshape(-1).astype(int) == mid)[0]
        if sel.size == 0:
            continue
        obj_entry = trans_by_mid.get(mid, None)
        if obj_entry is None:
            continue

        rot_diff_l = obj_entry["camera_coord_rot_diff"]
        trans_l = obj_entry["camera_coord_trans"]
        t_use = min(T, len(rot_diff_l), len(trans_l))

        kps = obj_xyz_s[sel]  # (P,3)
        kpst = [kps]

        kps_h = np.concatenate(
            [kps - np.array(trans_l[0], dtype=np.float32).reshape(1, 3),
             np.ones((kps.shape[0], 1), dtype=np.float32)],
            axis=1
        )

        for it in range(t_use - 1):
            rot_diff = np.array(rot_diff_l[it + 1], dtype=np.float32)
            trans_pose = np.array(trans_l[it + 1], dtype=np.float32)
            Tmat = transform_vec2mat(rot_diff, zero_trans)
            kps_future = (Tmat @ kps_h.T).T
            kps_future = kps_future[:, :3] + trans_pose.reshape(1, 3)
            kpst.append(kps_future.astype(np.float32))

        # pad if needed (rare): repeat last
        while len(kpst) < T:
            kpst.append(kpst[-1].copy())

        kpst_mid = np.stack(kpst, axis=1)  # (P,T,3)
        kpst_obj[sel] = kpst_mid

    # hand traj: keep static in base frame, then will receive shake compensation
    kpst_hand = np.repeat(hand_xyz_s.astype(np.float32)[:, None, :], repeats=T, axis=1)  # (Nh,T,3)

    # concat all
    kpst_traj = np.concatenate([kpst_obj, kpst_hand], axis=0)  # (N,T,3)
    kpst_part_id = np.concatenate([obj_mid_s, -np.ones((hand_xyz_s.shape[0], 1), dtype=np.float32)], axis=0)

    # -----------------------------------------
    # (7) Official camera shaking filter (computed on OBJECT points only)
    # -----------------------------------------
    try:
        kpst_dis = np.linalg.norm(kpst_obj[:, 0, :] - kpst_obj[:, -1, :], axis=1)
        if clip.get('object', '') in large_static_multipart:
            shake_idx = np.where(kpst_dis < float(args.static_threshold))[0]
        else:
            shake_idx = np.where(kpst_dis < float(args.static_threshold) / 8.0)[0]

        if shake_idx.shape[0] > 0:
            relative_kpst = kpst_obj - kpst_obj[:, 0:1, :]
            shaking_fixed = relative_kpst[shake_idx, :, :].mean(axis=0, keepdims=True)  # (1,T,3)
            kpst_traj = kpst_traj - shaking_fixed  # apply to both object+hand
    except Exception:
        pass

    # -----------------------------------------
    # (8) Save outputs (query pcd + kpst)
    # -----------------------------------------
    _ensure_dir(out_dir_fp)

    # query pcd: xyz rgb label (0=obj, 1=hand)
    query_xyz = np.concatenate([obj_xyz_s, hand_xyz_s.astype(np.float32)], axis=0)
    query_rgb = np.concatenate([obj_rgb_s, hand_rgb_s.astype(np.float32)], axis=0)

    query_lbl = np.concatenate(
        [np.zeros((obj_xyz_s.shape[0], 1), dtype=np.float32),
         np.ones((hand_xyz_s.shape[0], 1), dtype=np.float32)],
        axis=0
    )
    query_pcd = np.concatenate([query_xyz, query_rgb, query_lbl], axis=1)  # (N,7)

    np.save(os.path.join(out_dir_fp, 'pcd_query.npy'), query_pcd)
    np.save(os.path.join(out_dir_fp, 'kpst_traj.npy'), kpst_traj)
    np.save(os.path.join(out_dir_fp, 'kpst_part_id.npy'), kpst_part_id)

    # minimal meta
    meta = {
        "index": seq_index,
        "img": img_idx,
        "action": clip.get("action", ""),
        "object": clip.get("object", ""),
        "n_obj": int(obj_xyz_s.shape[0]),
        "n_hand": int(hand_xyz_s.shape[0]),
        "active_ids": [int(x) for x in mids],
        "T": int(T),
        "note": "obj traj via label_gen rigid transforms; hand traj static; shake compensation applied using object static points",
    }
    with open(os.path.join(out_dir_fp, 'debug_meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)


def step34_generate(args, step2_fp: str) -> str:
    org_clip_list = _read_json_any(step2_fp)
    print("Total step2 clips:", len(org_clip_list))

    json_cache = os.path.join(args.output_root, "json_cache")
    _ensure_dir(json_cache)
    clip_list_out = []

    if args.max_clips_step34 is not None and int(args.max_clips_step34) > 0:
        org_clip_list = org_clip_list[:int(args.max_clips_step34)]

    exclude_cls_set = set(_parse_csv_list(args.exclude_classes))

    for clip in tqdm(org_clip_list, desc="step34"):

        seq_index = clip["index"]
        cls = get_class(seq_index)
        if cls in exclude_cls_set:
            continue

        # v3: contact-gated start
        if args.require_contact:
            t_contact = _find_contact_frame(args, clip)
            if t_contact is None:
                continue
            clip = dict(clip)
            clip["img"] = int(t_contact)

        out_id = len(clip_list_out)
        out_dir_fp = os.path.join(args.output_root, "data", str(out_id))
        _ensure_dir(out_dir_fp)

        res = proc_step3_confident_masks_one_clip(args, clip, out_dir_fp)
        if res is None:
            continue
        hand_m, obj_m, active_ids, parts = res
        if obj_m is None or obj_m.sum() == 0:
            continue

        proc_step4_kpst_and_pcd_one_clip(args, clip, out_dir_fp, hand_m, obj_m, active_ids, parts)

        # must have pcd.npy to be considered valid
        if not os.path.exists(os.path.join(out_dir_fp, "pcd.npy")):
            continue

        clip_out = {
            "id": int(out_id),
            "orig_id": int(clip["id"]),
            "index": clip["index"],
            "action": clip["action"],
            "object": clip["object"],
            "img": int(clip["img"]),
            "kpst_part": clip.get("kpst_part", parts),
        }
        clip_list_out.append(clip_out)

    out_fp = os.path.join(json_cache, f"step3_clips_kpst_0_{len(clip_list_out)-1}.json")
    with open(out_fp, 'w') as f:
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

    ap.add_argument('--only_seq', type=str, default=None)
    ap.add_argument('--per_class_limit', type=int, default=2)
    ap.add_argument('--max_total_clips', type=int, default=0)
    ap.add_argument('--only_known_classes', action='store_true')
    ap.add_argument('--exclude_classes', type=str, default="")

    ap.add_argument('--max_clips_step34', type=int, default=0)

    ap.add_argument('--depth_metric', type=float, default=1000.0)
    ap.add_argument('--pre_sample', type=int, default=4)
    ap.add_argument('--aft_clip_interval', type=float, default=0.15)
    ap.add_argument('--clip_duration', type=float, default=1.5)
    ap.add_argument('--traj_len', type=int, default=3)

    ap.add_argument('--voxel_size', type=float, default=0.02)
    ap.add_argument('--hand_voxel_size', type=float, default=0.01)

    ap.add_argument('--obj_erode_iter', type=int, default=2)
    ap.add_argument('--hand_erode_iter', type=int, default=2)
    ap.add_argument('--hand_dilate_iter', type=int, default=1)

    ap.add_argument('--n_pcd_points', type=int, default=4096)
    ap.add_argument('--tool_point_ratio', type=float, default=0.6)

    ap.add_argument('--q_contact', type=float, default=0.10)
    ap.add_argument('--min_hand_pts', type=int, default=250)

    # v3: tool strictness
    ap.add_argument('--tool_max_dist', type=float, default=0.03, help='tool pts farther than this (m) will be removed')
    ap.add_argument('--tool_keep_at_least', type=int, default=150, help='if too strict, keep nearest K tool pts')

    ap.add_argument('--min_tool_points', type=int, default=1200)
    ap.add_argument('--allow_upsample_tool', action='store_true')
    ap.add_argument('--allow_upsample_obj', action='store_true')

    # adaptive ranges
    ap.add_argument('--obj_points_min', type=int, default=1200)
    ap.add_argument('--obj_points_max', type=int, default=6000)
    ap.add_argument('--hand_points_min', type=int, default=800)
    ap.add_argument('--hand_points_max', type=int, default=6000)

    # flying pixel filters
    ap.add_argument('--fp_enable', action='store_true')
    ap.add_argument('--fp_edge_mm', type=float, default=80.0)
    ap.add_argument('--fp_local_mm', type=float, default=60.0)
    ap.add_argument('--fp_rgb_edge', action='store_true')
    ap.add_argument('--fp_rgb_edge_px', type=int, default=3)

    # contact gate
    ap.add_argument('--require_contact', action='store_true')
    ap.add_argument('--contact_search_len', type=int, default=20)
    ap.add_argument('--contact_consecutive', type=int, default=3, help='need K consecutive frames of contact')
    ap.add_argument('--contact_use_2d', action='store_true', help='enable 2D overlap precheck')
    ap.add_argument('--contact_dilate_px', type=int, default=6)
    ap.add_argument('--contact_min_inter', type=int, default=80)

    ap.add_argument('--contact_voxel', type=float, default=0.01)
    ap.add_argument('--contact_dist_th', type=float, default=0.012, help='3D contact threshold (m)')
    ap.add_argument('--contact_q', type=float, default=0.02, help='quantile of hand->obj distances for contact')
    ap.add_argument('--contact_debug_print', action='store_true')

    # KPST
    ap.add_argument('--kpst_voxel_size', type=float, default=0.01)
    ap.add_argument('--kpst_points_min', type=int, default=300)
    ap.add_argument('--kpst_points_max', type=int, default=4000)
    ap.add_argument('--max_kpst_per_part', type=int, default=800)

    # hand/obj 点少的兜底
    ap.add_argument('--allow_upsample_hand', action='store_true')  # 新增
    # 你原本可能已有 allow_upsample_obj / allow_upsample_tool

    # tool 约束降级策略
    ap.add_argument('--tool_min_after_clip', type=int, default=200)
    ap.add_argument('--tool_fallback_relax', type=bool, default=True)
    # ap.add_argument('--tool_max_dist', type=float, default=0.03)
    ap.add_argument('--tool_max_dist_relax', type=float, default=0.06)  # 放宽到 6cm
    # ap.add_argument('--tool_keep_at_least', type=int, default=150)
    ap.add_argument('--debug_tool_dist', action='store_true')


    

    # camera shaking filter (official trick + robust)
    ap.add_argument('--static_threshold', type=float, default=0.02, help='meters; see official label_gen camera shaking filter')
    ap.add_argument('--shake_use_mean', action='store_true', help='use mean over static points (less robust)')
    ap.add_argument('--shake_smooth_win', type=int, default=3, help='temporal smoothing window for shake (odd >=3)')
    ap.add_argument('--shake_clip_m', type=float, default=0.05, help='clip estimated camera shake magnitude per frame (meters)')
    ap.add_argument('--shake_disable_if_gt', type=float, default=0.12, help='disable shake correction if estimated shake exceeds this (meters)')
    ap.add_argument('--tool_icp_min_fitness', type=float, default=0.15, help='reject ICP if fitness below this')
    ap.add_argument('--tool_icp_max_rmse', type=float, default=0.02, help='reject ICP if inlier RMSE above this')

    # tool(query) traj
    ap.add_argument('--add_tool_traj', action='store_true', help='also sample query points on hand/tool and output in kpst_traj (part_id==2)')
    ap.add_argument('--tool_traj_points', type=int, default=256, help='how many tool query points to track')
    ap.add_argument('--tool_cluster_enable', type=int, default=1, help='1: keep largest DBSCAN cluster for tool (suppress outliers)')
    ap.add_argument('--tool_cluster_eps', type=float, default=0.02, help='DBSCAN eps (m) for tool clustering')
    ap.add_argument('--tool_cluster_min_pts', type=int, default=30, help='DBSCAN min_points for tool clustering')
    ap.add_argument('--tool_step_gate_enable', type=int, default=1, help='1: freeze tool points if per-step jump too large')
    ap.add_argument('--tool_step_max', type=float, default=0.06, help='max allowed per-step displacement (m) for tool query points')
    ap.add_argument('--tool_drop_bad_traj', type=int, default=1, help='1: drop tool points with broken trajectories')
    ap.add_argument('--tool_bad_max_step', type=float, default=0.12, help='drop tool point if max step > this (m)')
    ap.add_argument('--tool_bad_span', type=float, default=0.25, help='drop tool point if overall span > this (m)')
    ap.add_argument('--tool_bad_outlier_frac', type=float, default=0.25, help='drop tool point if fraction of steps > tool_step_max exceeds this')
    ap.add_argument('--tool_obj_max_dist', type=float, default=0.20, help='drop tool point if distance to object at base frame > this (m)')
    ap.add_argument('--save_tool_traj', action='store_true', help='also save tool_traj.npy for debugging')
    ap.add_argument('--tool_icp_max_corr', type=float, default=0.05)
    ap.add_argument('--tool_icp_max_iter', type=int, default=50)
    ap.add_argument('--tool_icp_max_src', type=int, default=2000)
    ap.add_argument('--tool_icp_max_tgt', type=int, default=2000)


    args = ap.parse_args()

    _ensure_dir(args.output_root)
    _ensure_dir(os.path.join(args.output_root, 'data'))

    step1_fp = step1_clips_gen(args)
    step2_fp = step2_trajs_gen(args, step1_fp)
    step34_generate(args, step2_fp)


if __name__ == '__main__':
    main()





# python /home/ljx/文档/work/general_flow/data/HOI4D/O2O/hoi4d_pipeline_debug_1000.py \
#   --data_root /media/ljx/UBU/data/HOI4D/HOI4D_release \
#   --anno_root /media/ljx/UBU/data/HOI4D/HOI4D_annotations \
#   --idx_file  /media/ljx/UBU/data/HOI4D/HOI4D-Instructions/release.txt \
#   --output_root /home/ljx/文档/work/general_flow/process_data_debug/HOI4D_TEST \
#   --exclude_classes C8,C20 \
#   --per_class_limit 2 \
