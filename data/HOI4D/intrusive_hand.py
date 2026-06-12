
"""
Decoupled intrusive modules for HOI4D label_gen Step3/4.

Design goals:
- Keep label_gen original pipeline mostly intact.
- Put all *intrusive* hand/gripper + hand-trajectory logic here for easier debugging.
- Provide small, testable functions/classes with minimal coupling.

This module does NOT depend on label_gen internal variables, except:
- `get_mask_and_label` style output: (masks, labels) where masks is list aligned with labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import cv2
import open3d as o3d


from pcd_hoi4d.utils import category2label_map

# -----------------------------------------------------------------------------
# Small utilities
# -----------------------------------------------------------------------------

def parse_int_list(x, default: Optional[List[int]] = None) -> Optional[List[int]]:
    """Parse comma-separated ints from CLI (e.g. '1,2,3')."""
    if x is None:
        return default
    if isinstance(x, (list, tuple)):
        return [int(v) for v in x]
    s = str(x).strip()
    if s == "":
        return default
    out: List[int] = []
    for tok in s.split(","):
        tok = tok.strip()
        if tok:
            out.append(int(tok))
    return out if out else default


def combine_masks_depths(mask_depth_list: Sequence[Tuple[np.ndarray, np.ndarray]]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Combine multiple (mask, depth) into one union mask and depth map.
    For depth, keep the first non-zero depth at each pixel (stable enough for debug).
    """
    if not mask_depth_list:
        return None, None

    H, W = mask_depth_list[0][0].shape
    um = np.zeros((H, W), dtype=np.uint8)
    ud = np.zeros((H, W), dtype=np.uint16)

    for m, d in mask_depth_list:
        if m is None or d is None:
            continue
        m = (m > 0).astype(np.uint8)
        um |= m
        # fill missing depths only
        fill = (ud == 0) & (d > 0) & (m > 0)
        ud[fill] = d[fill]

    if um.sum() == 0:
        return None, None
    return um, ud


def backproject_mask_to_points(mask: np.ndarray, depth: np.ndarray, camera_in_inv: np.ndarray, depth_metric: float) -> np.ndarray:
    """mask: HxW {0,1}; depth: HxW raw units. Return Nx3 in camera coords."""
    if mask is None or depth is None:
        return np.zeros((0, 3), dtype=np.float32)
    ys, xs = np.where(mask > 0)
    if ys.size == 0:
        return np.zeros((0, 3), dtype=np.float32)

    d = depth[ys, xs].astype(np.float32) / float(depth_metric)
    valid = d > 1e-6
    ys, xs, d = ys[valid], xs[valid], d[valid]
    if ys.size == 0:
        return np.zeros((0, 3), dtype=np.float32)

    uv_depth = np.stack((xs * d, ys * d, d), axis=-1)  # (N,3)
    pts = (camera_in_inv @ uv_depth.T).T
    return pts.astype(np.float32)


def to_base_camera(points_cam_t: np.ndarray, camera_ex_base: np.ndarray, camera_ex_t: np.ndarray) -> np.ndarray:
    """Transform Nx3 points from camera_t coord to camera_base coord."""
    if points_cam_t is None or points_cam_t.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32)
    ones = np.ones((points_cam_t.shape[0], 1), dtype=np.float32)
    pts_h = np.concatenate([points_cam_t, ones], axis=1)  # Nx4
    pts_base_h = (camera_ex_base @ (np.linalg.inv(camera_ex_t) @ pts_h.T)).T
    return pts_base_h[:, :3].astype(np.float32)


def nn_correspond(base_pts: np.ndarray, frame_pts: np.ndarray, k: int = 1) -> np.ndarray:
    """For each point in base_pts, find nearest neighbor in frame_pts."""
    if base_pts is None or base_pts.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32)
    if frame_pts is None or frame_pts.shape[0] == 0:
        return base_pts.copy().astype(np.float32)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(frame_pts.astype(np.float64))
    kdt = o3d.geometry.KDTreeFlann(pcd)

    out = np.zeros_like(base_pts, dtype=np.float32)
    kk = max(1, int(k))
    for i, p in enumerate(base_pts.astype(np.float64)):
        _, idx, _ = kdt.search_knn_vector_3d(p, kk)
        out[i] = frame_pts[idx[0]].astype(np.float32)
    return out


def sample_points(points: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    if points is None or points.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32)
    if n <= 0:
        return points.astype(np.float32)
    rng = np.random.default_rng(seed)
    if points.shape[0] >= n:
        idx = rng.choice(points.shape[0], size=n, replace=False)
    else:
        idx = rng.choice(points.shape[0], size=n, replace=True)
    return points[idx].astype(np.float32)


# -----------------------------------------------------------------------------
# Hand id inference (参考 segment_and_gripper 的“hand motion labels”思路，但做成可插拔)
# -----------------------------------------------------------------------------

@dataclass
class HandIdInferConfig:
    max_hand_ids: int = 2
    obj_dilate_px: int = 15
    min_area_px: int = 50
    # If provided, try these ids first (e.g. "1,2")
    prefer_ids: Optional[List[int]] = None
    # Optional class-specific mapping, e.g. {"C3":[1,2]}
    hand_ids_by_class: Optional[Dict[str, List[int]]] = None


class HandIdInferer:
    """
    Infer which semantic ids correspond to hand/gripper from a 2Dseg sequence.

    Inputs are per-frame id2mask dicts (id -> HxW uint8 mask).
    This mirrors your snippet:
      - active_obj_mids inferred elsewhere
      - hand ids inferred from semantic labels (here: via heuristics / optional mapping)
    """

    def __init__(self, cfg: Optional[HandIdInferConfig] = None):
        self.cfg = cfg or HandIdInferConfig()

    def infer(
        self,
        frames_id2mask: Sequence[Dict[int, np.ndarray]],
        active_obj_mids: Sequence[int],
        obj_masks: Optional[Sequence[np.ndarray]] = None,
        cls: Optional[str] = None,
    ) -> List[int]:
        # 1) class-specific mapping
        if cls and self.cfg.hand_ids_by_class and cls in self.cfg.hand_ids_by_class:
            mids = [int(x) for x in self.cfg.hand_ids_by_class[cls]]
            present = self._keep_present(mids, frames_id2mask)
            if present:
                return present[: self.cfg.max_hand_ids]

        # 2) prefer_ids
        if self.cfg.prefer_ids:
            present = self._keep_present([int(x) for x in self.cfg.prefer_ids], frames_id2mask)
            if present:
                return present[: self.cfg.max_hand_ids]

        # 3) heuristic scoring (contact + motion)
        return self._heuristic(frames_id2mask, active_obj_mids, obj_masks)

    @staticmethod
    def _keep_present(cands: List[int], frames_id2mask: Sequence[Dict[int, np.ndarray]]) -> List[int]:
        present = []
        for cid in cands:
            ok = any((cid in d and d[cid].sum() > 0) for d in frames_id2mask)
            if ok:
                present.append(cid)
        return present

    def _heuristic(
        self,
        frames_id2mask: Sequence[Dict[int, np.ndarray]],
        active_obj_mids: Sequence[int],
        obj_masks: Optional[Sequence[np.ndarray]],
    ) -> List[int]:
        active = set(int(x) for x in active_obj_mids)
        all_ids = set()
        for d in frames_id2mask:
            all_ids |= set(int(k) for k in d.keys())
        cand_ids = sorted([i for i in all_ids if i not in active and i != 0])

        if not cand_ids:
            return []

        # prepare per-frame dilated object masks if available
        dilated_obj = None
        if obj_masks is not None and len(obj_masks) == len(frames_id2mask):
            k = 2 * int(self.cfg.obj_dilate_px) + 1
            ker = np.ones((k, k), np.uint8)
            dilated_obj = [cv2.dilate((m > 0).astype(np.uint8), ker, iterations=1) for m in obj_masks]

        scores = {}
        for cid in cand_ids:
            area = 0.0
            contact = 0.0
            motion = 0.0
            prev = None
            for t, d in enumerate(frames_id2mask):
                m = d.get(cid, None)
                if m is None:
                    continue
                m = (m > 0).astype(np.uint8)
                a = float(m.sum())
                if a < self.cfg.min_area_px:
                    continue
                area += a

                if dilated_obj is not None:
                    contact += float((m & dilated_obj[t]).sum())

                if prev is not None:
                    motion += float(np.abs(m.astype(np.int16) - prev.astype(np.int16)).sum())
                prev = m

            if area <= 0:
                continue

            # Normalize and score
            # Prefer: high contact (touching object) + high motion; penalize huge area (likely background)
            c_ratio = contact / (area + 1e-6)
            m_ratio = motion / (area + 1e-6)
            a_norm = np.clip(area / (1e6), 0.0, 1.0)  # coarse
            score = 2.0 * c_ratio + 0.8 * m_ratio - 0.3 * a_norm
            scores[cid] = score

        if not scores:
            # fallback: smallest few ids
            return cand_ids[: self.cfg.max_hand_ids]

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        return [int(k) for k, _ in ranked[: self.cfg.max_hand_ids]]


# -----------------------------------------------------------------------------
# Hand -> gripper conversion (可独立调试)
# -----------------------------------------------------------------------------

def _pca_axes(pts: np.ndarray) -> np.ndarray:
    """Return principal axes (3x3) columns sorted by descending variance."""
    if pts.shape[0] < 3:
        return np.eye(3, dtype=np.float32)
    X = pts - pts.mean(axis=0, keepdims=True)
    C = (X.T @ X) / max(1, (X.shape[0] - 1))
    w, v = np.linalg.eigh(C)
    order = np.argsort(w)[::-1]
    v = v[:, order]
    if np.linalg.det(v) < 0:
        v[:, -1] *= -1
    return v.astype(np.float32)


@dataclass
class GripperifyConfig:
    n_points: int = 256
    finger_length: float = 0.06
    finger_width: float = 0.04
    jitter_min: float = 0.001
    jitter_max: float = 0.006


def gripperify_hand_points(hand_pts: np.ndarray, cfg: GripperifyConfig, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert a hand point set into a simple two-finger gripper point set.

    Returns:
      pts_gripper: (n_points, 3)
      finger_id:   (n_points, 1) with values {0,1}
    """
    if hand_pts is None or hand_pts.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 1), dtype=np.float32)

    rng = np.random.default_rng(seed)
    cen = hand_pts.mean(axis=0)
    axes = _pca_axes(hand_pts)
    fdir = axes[:, 0]
    wdir = axes[:, 1]

    fdir = fdir / (np.linalg.norm(fdir) + 1e-9)
    wdir = wdir / (np.linalg.norm(wdir) + 1e-9)

    root0 = cen - (cfg.finger_width / 2.0) * wdir
    root1 = cen + (cfg.finger_width / 2.0) * wdir

    n0 = cfg.n_points // 2
    n1 = cfg.n_points - n0
    t0 = rng.random(n0).reshape(-1, 1)
    t1 = rng.random(n1).reshape(-1, 1)

    pts0 = root0.reshape(1, 3) + t0 * cfg.finger_length * fdir.reshape(1, 3)
    pts1 = root1.reshape(1, 3) + t1 * cfg.finger_length * fdir.reshape(1, 3)

    spread = np.median(np.linalg.norm(hand_pts - cen.reshape(1, 3), axis=1)) if hand_pts.shape[0] > 3 else 0.02
    jitter = float(np.clip(spread * 0.1, cfg.jitter_min, cfg.jitter_max))
    pts0 += rng.normal(scale=jitter, size=pts0.shape)
    pts1 += rng.normal(scale=jitter, size=pts1.shape)

    pts = np.concatenate([pts0, pts1], axis=0).astype(np.float32)
    fid = np.concatenate(
        [np.zeros((n0, 1), dtype=np.float32), np.ones((n1, 1), dtype=np.float32)], axis=0
    )
    return pts, fid


# -----------------------------------------------------------------------------
# End-to-end helper: build hand kpst with correspondence from per-frame masks/depth
# -----------------------------------------------------------------------------

@dataclass
class HandTrajConfig:
    nn_k: int = 1


def build_hand_pointcloud_sequence(
    hand_ids: Sequence[int],
    per_frame_masks: Sequence[Tuple[List[np.ndarray], List[int]]],
    per_frame_depths: Sequence[List[np.ndarray]],
    camera_in_inv: np.ndarray,
    depth_metric: float,
    camera_ex_base: np.ndarray,
    per_frame_camera_ex: Sequence[np.ndarray],
    confident_hand_mask_base: Optional[np.ndarray] = None,
) -> List[np.ndarray]:
    """
    Build per-timestep hand point clouds in base camera coord.
    Inputs:
      - per_frame_masks: list of (masks, labels) from get_mask_and_label
      - per_frame_depths: list aligned with masks (depth for each mask id)
    """
    hand_ids_set = set(int(x) for x in hand_ids)
    pts_ts: List[np.ndarray] = []

    for t, ((masks, labels), depths, ex_t) in enumerate(zip(per_frame_masks, per_frame_depths, per_frame_camera_ex)):
        md_list = []
        for i, lb in enumerate(labels):
            if int(lb) in hand_ids_set:
                md_list.append((masks[i], depths[i]))
        um, ud = combine_masks_depths(md_list)
        if um is None:
            pts_ts.append(np.zeros((0, 3), dtype=np.float32))
            continue
        if t == 0 and confident_hand_mask_base is not None:
            um = np.logical_and(um > 0, confident_hand_mask_base > 0).astype(np.uint8)

        pts_cam = backproject_mask_to_points(um, ud, camera_in_inv, depth_metric)
        pts_base = to_base_camera(pts_cam, camera_ex_base, ex_t)
        pts_ts.append(pts_base)

    return pts_ts



def compute_confident_mask_by_warp(
    *,
    target_ids: Sequence[int],
    per_frame_masks: Sequence[Tuple[List[np.ndarray], List[int]]],
    per_frame_depths: Sequence[List[np.ndarray]],
    camera_in: np.ndarray,
    camera_in_inv: np.ndarray,
    depth_metric: float,
    camera_ex_base: np.ndarray,
    per_frame_camera_ex: Sequence[np.ndarray],
    base_mask_override: Optional[np.ndarray] = None,
    dilate_px: int = 0,
) -> Optional[np.ndarray]:
    """Compute a 'confident' mask in the BASE frame by warping masks from other frames back to base and ANDing.

    This mirrors label_gen step3 object confident mask logic, but for an arbitrary set of semantic ids (e.g., hand ids).

    Args:
      target_ids: semantic ids to union.
      per_frame_masks: list of (masks, labels) from get_mask_and_label.
      per_frame_depths: depths aligned with masks for each frame.
      camera_in / camera_in_inv: intrinsic matrix and its inverse.
      depth_metric: depth scale.
      camera_ex_base: base extrinsic (4x4) in Open3D convention.
      per_frame_camera_ex: per-frame extrinsics aligned with per_frame_masks.
      base_mask_override: if provided, base union mask will be ANDed with this first.
      dilate_px: if >0, dilate each warped mask before AND to reduce sparsity.

    Returns:
      mask_base: (H,W) uint8 mask in base frame, or None if cannot be computed.
    """
    if target_ids is None or len(target_ids) == 0:
        return None
    n_ts = len(per_frame_masks)
    if n_ts == 0:
        return None

    target_set = set(int(x) for x in target_ids)

    # Build base union mask/depth
    md0 = []
    masks0, labels0 = per_frame_masks[0]
    depths0 = per_frame_depths[0] if len(per_frame_depths) > 0 else []
    for i, lb in enumerate(labels0):
        if int(lb) in target_set:
            if i < len(depths0):
                md0.append((masks0[i], depths0[i]))
    um0, _ud0 = combine_masks_depths(md0)
    if um0 is None:
        return None

    mask_base = (um0 > 0).astype(np.uint8)
    if base_mask_override is not None:
        mask_base = np.logical_and(mask_base > 0, base_mask_override > 0).astype(np.uint8)

    # Warp and AND
    for t in range(1, n_ts):
        masks_t, labels_t = per_frame_masks[t]
        depths_t = per_frame_depths[t] if t < len(per_frame_depths) else []

        md_list = []
        for i, lb in enumerate(labels_t):
            if int(lb) in target_set:
                if i < len(depths_t):
                    md_list.append((masks_t[i], depths_t[i]))
        um, ud = combine_masks_depths(md_list)
        if um is None:
            continue

        pts_cam_t = backproject_mask_to_points(um, ud, camera_in_inv, depth_metric)
        if pts_cam_t.shape[0] == 0:
            continue

        ex_t = per_frame_camera_ex[t]
        pts_base = to_base_camera(pts_cam_t, camera_ex_base, ex_t)
        if pts_base.shape[0] == 0:
            continue

        proj = (camera_in @ pts_base.T).T
        proj = proj / (proj[:, 2:3] + 1e-9)

        new_mask = np.zeros(mask_base.shape, dtype=np.uint8)
        pu = proj[:, 0].astype(np.int32)
        pv = proj[:, 1].astype(np.int32)
        valid = (pu >= 0) & (pu < new_mask.shape[1]) & (pv >= 0) & (pv < new_mask.shape[0])
        new_mask[pv[valid], pu[valid]] = 1

        if dilate_px and int(dilate_px) > 0:
            k = 2 * int(dilate_px) + 1
            new_mask = cv2.dilate(new_mask, np.ones((k, k), np.uint8), iterations=1)

        mask_base = (mask_base & new_mask).astype(np.uint8)

        if mask_base.sum() == 0:
            break

    return mask_base

def build_hand_kpst_by_nn(
    base_sel: np.ndarray,
    hand_pts_ts: Sequence[np.ndarray],
    cfg: HandTrajConfig,
) -> np.ndarray:
    """Given base points and per-frame hand point clouds, build (Nh,T,3) with NN correspondence."""
    if base_sel is None or base_sel.shape[0] == 0:
        return np.zeros((0, len(hand_pts_ts), 3), dtype=np.float32)

    kpst = [base_sel.astype(np.float32)]
    for t in range(1, len(hand_pts_ts)):
        kpst.append(nn_correspond(base_sel, hand_pts_ts[t], k=cfg.nn_k))
    return np.stack(kpst, axis=1).astype(np.float32)


def filter_spcd_keep_obj_and_hand(
    spcd: np.ndarray,
    active_obj_ids: Sequence[int],
    hand_xyz_base: np.ndarray,
    hand_pid: np.ndarray,
    rgb_mean: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return filtered spcd that keeps only active object points + provided hand points."""
    if spcd is None or spcd.shape[0] == 0:
        return spcd

    keep_ids = np.array([int(i) for i in active_obj_ids], dtype=int)
    obj_rows = spcd[np.isin(np.round(spcd[:, 6]).astype(int), keep_ids)] if keep_ids.size > 0 else spcd[:0]

    # infer rgb scale from obj rows
    if obj_rows.shape[0] > 0:
        rgb_scale = 255.0 if obj_rows[:, 3:6].max() > 1.5 else 1.0
    else:
        rgb_scale = 1.0

    if rgb_mean is None:
        rgb_mean = np.array([127, 127, 127], dtype=np.float32) if rgb_scale == 255.0 else np.array([0.5, 0.5, 0.5], dtype=np.float32)
    else:
        rgb_mean = rgb_mean.astype(np.float32)
        if rgb_scale == 1.0 and rgb_mean.max() > 1.5:
            rgb_mean = rgb_mean / 255.0
        if rgb_scale == 255.0 and rgb_mean.max() <= 1.5:
            rgb_mean = rgb_mean * 255.0

    hand_rows = np.zeros((hand_xyz_base.shape[0], spcd.shape[1]), dtype=spcd.dtype)
    hand_rows[:, 0:3] = hand_xyz_base.astype(hand_rows.dtype)
    hand_rows[:, 3:6] = rgb_mean.reshape(1, 3).astype(hand_rows.dtype)
    hand_rows[:, 6] = hand_pid[:, 0].astype(hand_rows.dtype)

    return np.concatenate([obj_rows, hand_rows], axis=0)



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





import numpy as np

def _nn_dist_to_set(src_xyz: np.ndarray, ref_xyz: np.ndarray) -> np.ndarray:
    """
    Nearest-neighbor distance from each src point to ref point set.
    Returns d: (Ns,)
    """
    if src_xyz.shape[0] == 0 or ref_xyz.shape[0] == 0:
        return np.full((src_xyz.shape[0],), np.inf, dtype=np.float32)

    try:
        from scipy.spatial import cKDTree
        d, _ = cKDTree(ref_xyz).query(src_xyz, k=1, workers=-1)
        return d.astype(np.float32)
    except Exception:
        # Chunked O(N*M) fallback
        d = np.empty((src_xyz.shape[0],), dtype=np.float32)
        chunk = 2048
        for i in range(0, src_xyz.shape[0], chunk):
            a = src_xyz[i:i + chunk]
            d2 = np.sum((a[:, None, :] - ref_xyz[None, :, :]) ** 2, axis=-1)
            d[i:i + chunk] = np.sqrt(np.min(d2, axis=1))
        return d


def _split_two_jaws(C_xyz: np.ndarray, min_pts: int = 80, rng_seed: int = 0):
    """
    Split point set C into two halves A/B to mimic two gripper jaws.
    Prefer PCA split; fallback to farthest-pair split if unbalanced.
    """
    if C_xyz.shape[0] == 0:
        return C_xyz, C_xyz

    # PCA split
    mu = C_xyz.mean(axis=0, keepdims=True)
    X = C_xyz - mu
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    axis = vt[0]  # first principal direction
    s = X @ axis
    A = C_xyz[s >= 0]
    B = C_xyz[s < 0]

    if A.shape[0] >= min_pts and B.shape[0] >= min_pts:
        return A, B

    # Fallback: farthest-pair split on a subsample
    rng = np.random.default_rng(rng_seed)
    sub_n = min(512, C_xyz.shape[0])
    sub = rng.choice(C_xyz.shape[0], size=sub_n, replace=False)
    Cs = C_xyz[sub]

    d2 = np.sum((Cs[:, None, :] - Cs[None, :, :]) ** 2, axis=-1)
    i, j = np.unravel_index(np.argmax(d2), d2.shape)
    c1, c2 = Cs[i], Cs[j]
    g = c1 - c2
    g = g / (np.linalg.norm(g) + 1e-9)
    mid = 0.5 * (c1 + c2)

    s2 = (C_xyz - mid) @ g
    A = C_xyz[s2 >= 0]
    B = C_xyz[s2 < 0]
    return A, B



def _nn_dist_to_set(src_xyz: np.ndarray, ref_xyz: np.ndarray) -> np.ndarray:
    """Nearest neighbor distance from each src point to ref point set."""
    if src_xyz.shape[0] == 0 or ref_xyz.shape[0] == 0:
        return np.full((src_xyz.shape[0],), np.inf, dtype=np.float32)

    try:
        from scipy.spatial import cKDTree
        d, _ = cKDTree(ref_xyz).query(src_xyz, k=1, workers=-1)
        return d.astype(np.float32)
    except Exception:
        d = np.empty((src_xyz.shape[0],), dtype=np.float32)
        chunk = 2048
        for i in range(0, src_xyz.shape[0], chunk):
            a = src_xyz[i:i + chunk]
            d2 = np.sum((a[:, None, :] - ref_xyz[None, :, :]) ** 2, axis=-1)
            d[i:i + chunk] = np.sqrt(np.min(d2, axis=1))
        return d


def gripperify_hand_keep_idx_by_xyz(
    hand_xyz0: np.ndarray,
    ref_obj_xyz0: np.ndarray,
    tau_q: float = 0.10,
    min_pts: int = 80,
    fallback_q: float = 0.20,
    enforce_balance: bool = True,
    rng_seed: int = 0,
) -> np.ndarray:
    """
    Return keep_idx (indices into hand_xyz0) for gripper-like hand:
      1) keep near-contact shell: d(hand->obj) <= quantile(tau_q) (fallback to fallback_q if too few)
      2) split into 2 jaws using PCA first axis (fallback farthest-pair plane)
      3) if cannot keep balance, return shell only (or full hand if shell empty)
    """
    Nh = int(hand_xyz0.shape[0])
    if Nh == 0 or ref_obj_xyz0 is None or ref_obj_xyz0.shape[0] == 0:
        return np.arange(Nh, dtype=np.int64)

    d = _nn_dist_to_set(hand_xyz0.astype(np.float32), ref_obj_xyz0.astype(np.float32))
    if not np.isfinite(d).any():
        return np.arange(Nh, dtype=np.int64)

    thr = float(np.quantile(d, float(tau_q)))
    idxC = np.where(d <= thr)[0]

    if idxC.size < 2 * int(min_pts):
        thr2 = float(np.quantile(d, float(fallback_q)))
        idxC = np.where(d <= thr2)[0]

    if idxC.size == 0:
        return np.arange(Nh, dtype=np.int64)

    C = hand_xyz0[idxC].astype(np.float32)

    # PCA split
    mu = C.mean(axis=0, keepdims=True)
    X = C - mu
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    axis = vt[0]
    s = X @ axis
    idxA = idxC[np.where(s >= 0)[0]]
    idxB = idxC[np.where(s < 0)[0]]

    # balance check + fallback split
    if enforce_balance and (idxA.size < min_pts or idxB.size < min_pts):
        rng = np.random.default_rng(int(rng_seed))
        sub_n = min(512, C.shape[0])
        sub = rng.choice(C.shape[0], size=sub_n, replace=False)
        Cs = C[sub]
        d2 = np.sum((Cs[:, None, :] - Cs[None, :, :]) ** 2, axis=-1)
        i, j = np.unravel_index(np.argmax(d2), d2.shape)
        c1, c2 = Cs[i], Cs[j]
        g = c1 - c2
        g = g / (np.linalg.norm(g) + 1e-9)
        mid = 0.5 * (c1 + c2)

        s2 = (C - mid) @ g
        idxA = idxC[np.where(s2 >= 0)[0]]
        idxB = idxC[np.where(s2 < 0)[0]]

        # still unbalanced -> just use shell
        if idxA.size < min_pts or idxB.size < min_pts:
            return idxC.astype(np.int64)

    keep_idx = np.concatenate([idxA, idxB], axis=0).astype(np.int64)
    return keep_idx



def gripperify_hand_pid_by_xyz(
    xyz_all: np.ndarray,
    hand_ids: np.ndarray,
    obj_ids: np.ndarray,
    tau_q: float = 0.10,
    min_pts: int = 80,
    fallback_q: float = 0.20,
    enforce_balance: bool = True,
    rng_seed: int = 0,
):
    """
    Convert full hand point set into gripper-like by:
    1) keep near-contact shell points (distance to object <= quantile tau_q)
    2) split into two jaws (PCA split, fallback farthest-pair)
    Return: pid_hand_gripper (global indices into xyz_all)
    """
    hand_ids = np.asarray(hand_ids, dtype=np.int64)
    obj_ids  = np.asarray(obj_ids, dtype=np.int64)

    if hand_ids.size == 0 or obj_ids.size == 0:
        return hand_ids

    hand_xyz = xyz_all[hand_ids]
    obj_xyz  = xyz_all[obj_ids]

    d = _nn_dist_to_set(hand_xyz, obj_xyz)  # (Nh,)
    if not np.isfinite(d).any():
        return hand_ids

    thr = float(np.quantile(d, float(tau_q)))
    idxC = np.where(d <= thr)[0]

    # If too few points, relax threshold
    if idxC.size < 2 * int(min_pts):
        thr2 = float(np.quantile(d, float(fallback_q)))
        idxC = np.where(d <= thr2)[0]

    if idxC.size == 0:
        return hand_ids

    C_xyz = hand_xyz[idxC]

    A_xyz, B_xyz = _split_two_jaws(C_xyz, min_pts=int(min_pts), rng_seed=int(rng_seed))

    if enforce_balance:
        if A_xyz.shape[0] < min_pts or B_xyz.shape[0] < min_pts:
            # still too unbalanced -> just return the contact shell
            return hand_ids[idxC]

    # Map back: we want ids of points in A and B.
    # A/B are subsets of C, which is subset of hand_xyz. We can recover indices by matching boolean mask via split scores.
    # Recompute split using same PCA axis to get stable indices.
    mu = C_xyz.mean(axis=0, keepdims=True)
    X = C_xyz - mu
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    axis = vt[0]
    s = X @ axis
    idxA = idxC[np.where(s >= 0)[0]]
    idxB = idxC[np.where(s < 0)[0]]

    # If PCA split unbalanced but fallback produced better, use fallback assignment
    if enforce_balance and (idxA.size < min_pts or idxB.size < min_pts):
        # fallback assignment by farthest-pair plane
        rng = np.random.default_rng(int(rng_seed))
        sub_n = min(512, C_xyz.shape[0])
        sub = rng.choice(C_xyz.shape[0], size=sub_n, replace=False)
        Cs = C_xyz[sub]
        d2 = np.sum((Cs[:, None, :] - Cs[None, :, :]) ** 2, axis=-1)
        i, j = np.unravel_index(np.argmax(d2), d2.shape)
        c1, c2 = Cs[i], Cs[j]
        g = c1 - c2
        g = g / (np.linalg.norm(g) + 1e-9)
        mid = 0.5 * (c1 + c2)
        s2 = (C_xyz - mid) @ g
        idxA = idxC[np.where(s2 >= 0)[0]]
        idxB = idxC[np.where(s2 < 0)[0]]

        if idxA.size < min_pts or idxB.size < min_pts:
            return hand_ids[idxC]

    pid_hand_gripper = np.concatenate([hand_ids[idxA], hand_ids[idxB]], axis=0)
    return pid_hand_gripper




def _rows_by_mseg_ids(spcd: np.ndarray, ids, tol=0.01):
    if ids is None or len(ids) == 0:
        return np.zeros((0, spcd.shape[1]), dtype=spcd.dtype)
    mask = np.zeros((spcd.shape[0],), dtype=bool)
    for _id in ids:
        mask |= (np.abs(spcd[:, 6] - float(_id)) <= tol)
    return spcd[mask]

def _nn_dist(src_xyz: np.ndarray, ref_xyz: np.ndarray) -> np.ndarray:
    if src_xyz.shape[0] == 0 or ref_xyz.shape[0] == 0:
        return np.full((src_xyz.shape[0],), np.inf, dtype=np.float32)
    try:
        from scipy.spatial import cKDTree
        d, _ = cKDTree(ref_xyz).query(src_xyz, k=1, workers=-1)
        return d.astype(np.float32)
    except Exception:
        d = np.empty((src_xyz.shape[0],), dtype=np.float32)
        chunk = 2048
        for i in range(0, src_xyz.shape[0], chunk):
            a = src_xyz[i:i+chunk]
            d2 = np.sum((a[:, None, :] - ref_xyz[None, :, :])**2, axis=-1)
            d[i:i+chunk] = np.sqrt(np.min(d2, axis=1))
        return d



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




def _masked_pcd_open3d(rgb: np.ndarray, depth_u16: np.ndarray, mask01: np.ndarray,
                      voxel: float = 0.01, depth_scale: float = 1000.0) -> Tuple[np.ndarray, np.ndarray]:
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
