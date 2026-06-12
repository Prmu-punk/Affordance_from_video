#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lightweight HOI4D debug runner

Goal:
- Follow the *original* HOI4D processing idea in label_gen.py (step2 -> step3/4), but only for ONE clip/frame.
- Use HOI4D provided 2Dseg instance mask PNG (NOT DINO/SAM) to get instance ids.
- Choose the active object instance id via objpose2mseg(cls, obj_name, num=0) exactly like label_gen.py.
- Choose hand instance id as "the other" instance (HOI4D is single-object manipulation most of the time).
- Build masked point clouds from RGB+Depth using Open3D Kinect2ColorCameraDefault intrinsics (same as label_gen.py step3).
- Convert hand mask/points into a gripper-like hand by keeping near-contact shell points wrt object points.
- Save outputs (.npy) and a couple of debug visualizations.

This file is intentionally standalone + light to help you understand the pipeline.

Example:
python hoi4d_light_debug.py \
  --data_root /media/ljx/UBU/data/HOI4D/HOI4D_release \
  --anno_root /media/ljx/UBU/data/HOI4D/HOI4D_annotations \
  --step2_json /home/ljx/文档/work/general_flow/process_data/HOI4D/step2_clips_transformation.json \
  --clip_id 0 \
  --out_dir /home/ljx/文档/work/general_flow/process_data_debug/hoi4d_light/0 \
  --q_contact 0.10

Or select by sequence index string:
python hoi4d_light_debug.py ... --seq_index 'ZY20210800001/H1/C1/N19/S100/s02/T1' --frame 0
"""

import os
import json
import argparse
from typing import Dict, Tuple, Optional, List

import numpy as np
from PIL import Image
import cv2

try:
    import open3d as o3d
except Exception as e:
    raise ImportError("Please install open3d: pip install open3d") from e

# --- reuse your project helpers (same as label_gen.py) ---
from hoi4d_tool import num2d, objpose2mseg, get_class
from pcd_hoi4d.pixel2category import get_mask_and_label
from pcd_hoi4d.scene2frame import get_foreground_depths_and_labels


def _load_instance_id_map(msk_fp: str) -> Tuple[np.ndarray, List[np.ndarray], np.ndarray]:
    """Load HOI4D 2Dseg instance-id map robustly.

    Some HOI4D 2Dseg pngs are stored as RGB/palette images; directly
    calling `np.array(Image.open(...))` may yield an HxWx3 array, and then
    `(seg==id)` becomes HxWx3 masks (causing later failures).

    We reuse your project's `get_mask_and_label` to obtain per-instance
    binary masks + ids, then reconstruct a 2D instance-id map.

    Returns:
      seg_id: (H,W) int32 instance id per pixel (0=background)
      masks: list of (H,W) uint8 masks (0/1)
      labels: (K,) int ids (non-zero)
    """
    masks, labels = get_mask_and_label(msk_fp)
    labels = np.asarray(labels).astype(int)

    # normalize masks to a list of 2D arrays
    if isinstance(masks, np.ndarray):
        # could be (K,H,W) or (H,W)
        if masks.ndim == 2:
            masks_list = [masks.astype(np.uint8)]
        elif masks.ndim == 3:
            masks_list = [m.astype(np.uint8) for m in masks]
        else:
            raise ValueError(f"Unexpected masks ndim={masks.ndim} from get_mask_and_label")
    else:
        masks_list = [np.asarray(m).astype(np.uint8) for m in masks]

    if len(masks_list) == 0:
        return np.zeros((0, 0), dtype=np.int32), [], labels

    H, W = masks_list[0].shape[:2]
    seg_id = np.zeros((H, W), dtype=np.int32)
    for m, lb in zip(masks_list, labels.tolist()):
        m2 = np.asarray(m)
        if m2.ndim == 3:
            # accept 1xHxW or HxWx1
            if m2.shape[0] == 1:
                m2 = m2[0]
            elif m2.shape[2] == 1:
                m2 = m2[:, :, 0]
            else:
                m2 = (m2 > 0).any(axis=2)
        seg_id[m2 > 0] = int(lb)

    # drop 0 if present
    labels = labels[labels != 0]
    return seg_id, masks_list, labels


def _find_2dseg_mask_png(anno_root: str, seq_index: str, frame: int) -> str:
    """HOI4D 2Dseg path is .../<seq>/2Dseg/<folder_name>/<00000>.png"""
    msk_dir = os.path.join(anno_root, seq_index, "2Dseg")
    folder_name = os.listdir(msk_dir)[0]
    return os.path.join(msk_dir, folder_name, f"{num2d(frame)}.png")


def _load_rgb_depth(data_root: str, seq_index: str, frame: int) -> Tuple[np.ndarray, np.ndarray]:
    rgb_fp = os.path.join(data_root, seq_index, "align_rgb", f"{num2d(frame)}.jpg")
    dpt_fp = os.path.join(data_root, seq_index, "align_depth", f"{num2d(frame)}.png")

    bgr = cv2.imread(rgb_fp, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(rgb_fp)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    depth = cv2.imread(dpt_fp, cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise FileNotFoundError(dpt_fp)

    return rgb, depth


def _infer_hand_id_from_labels(labels: np.ndarray, obj_id: int) -> Optional[int]:
    labels = [int(x) for x in labels.tolist()]
    if obj_id not in labels:
        return None
    others = [x for x in labels if x != obj_id]
    if len(others) == 0:
        return None
    # HOI4D often has exactly 2 instances (hand + object)
    if len(others) == 1:
        return int(others[0])
    # if more than one other instance, pick the one closest to object in 2D later
    return int(others[0])


def _pick_hand_id_by_2d_proximity(seg_png: np.ndarray, labels: np.ndarray, obj_id: int) -> Optional[int]:
    """If more than 2 instances exist, pick the instance whose pixels are closest to object pixels."""
    labels = [int(x) for x in labels.tolist()]
    candidates = [x for x in labels if x != obj_id]
    if len(candidates) == 0:
        return None

    obj_mask = (seg_png == obj_id).astype(np.uint8)
    if obj_mask.sum() == 0:
        return None

    # distance transform: distance from background to nearest object pixel
    inv = (obj_mask == 0).astype(np.uint8)
    dist = cv2.distanceTransform(inv, distanceType=cv2.DIST_L2, maskSize=3)

    best_id, best_val = None, 1e9
    for cid in candidates:
        m = (seg_png == cid)
        if m.sum() == 0:
            continue
        v = float(dist[m].min())
        if v < best_val:
            best_val = v
            best_id = cid
    return best_id


def infer_hand_id_multi(seg_png: np.ndarray, obj_id: int, labels: np.ndarray,
                        *, min_area: int = 50, max_area_ratio: float = 0.35,
                        topk_nearest: int = 3, verbose: bool = False) -> Optional[int]:
    '''Robust hand/tool instance id inference for multi-instance 2Dseg.

    Heuristic:
      - 후보 = labels에서 obj_id를 제외한 모든 instance
      - dist_to_obj (2D) 가 작은 것 우선
      - 너무 작은 area(노이즈) / 너무 큰 area(桌面等) 제거
      - 가까운 상위 topk 중 area가 가장 큰 것을 선택

    seg_png: (H,W) instance-id map
    labels: np.ndarray of instance ids (can contain 0; 0 will be ignored)
    '''
    H, W = seg_png.shape[:2]
    img_area = float(H * W)

    obj_id = int(obj_id)
    obj_mask = (seg_png == obj_id)
    if obj_mask.sum() == 0:
        return None

    # distance to nearest object pixel
    obj_u8 = obj_mask.astype(np.uint8)
    inv = (1 - obj_u8).astype(np.uint8)
    dist_to_obj = cv2.distanceTransform(inv, distanceType=cv2.DIST_L2, maskSize=3)

    labels_list = [int(x) for x in labels.tolist()] if hasattr(labels, 'tolist') else [int(x) for x in labels]
    labels_list = [x for x in labels_list if x != 0 and x != obj_id]

    candidates = []
    for lb in labels_list:
        m = (seg_png == lb)
        area = int(m.sum())
        if area < int(min_area):
            continue
        if area > float(max_area_ratio) * img_area:
            continue
        dmin = float(dist_to_obj[m].min()) if m.any() else 1e9
        # sort key: dmin asc, area desc
        candidates.append((dmin, -area, lb, area))

    if not candidates:
        return None

    candidates.sort()
    topk = candidates[:max(1, int(topk_nearest))]
    topk.sort(key=lambda x: x[1])  # -area (more negative => larger area)
    pick = int(topk[0][2])

    if verbose:
        print('[infer_hand_id_multi] obj_id:', obj_id)
        for (dmin, neg_area, lb, area) in candidates[:10]:
            print(f'  cand id={lb} area={area} dmin(px)={dmin:.2f}')
        print('[infer_hand_id_multi] pick:', pick)

    return pick


def _erode(mask01: np.ndarray, it: int) -> np.ndarray:
    if it <= 0:
        return mask01
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    out = cv2.erode(mask01.astype(np.uint8), k, iterations=int(it))
    return (out > 0).astype(np.uint8)


def _masked_pcd_open3d(rgb: np.ndarray, depth_u16: np.ndarray, mask01: np.ndarray,
                       voxel: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Build point cloud from masked RGBD. depth is in mm (uint16)."""
    assert rgb.ndim == 3 and rgb.shape[2] == 3
    assert depth_u16.ndim == 2

    # Robustify mask shape: accept (H,W), (1,H,W), (H,W,1), even (H,W,3)
    mask01 = np.asarray(mask01)
    if mask01.ndim == 3:
        if mask01.shape[0] == 1:
            mask01 = mask01[0]
        elif mask01.shape[2] == 1:
            mask01 = mask01[:, :, 0]
        else:
            # e.g. HxWx3 from wrong load; treat as any-channel
            mask01 = (mask01 > 0).any(axis=2).astype(np.uint8)
    if mask01.ndim != 2:
        raise ValueError(f"mask01 must be 2D after squeeze, got shape {mask01.shape}")

    depth_masked = depth_u16.copy()
    depth_masked[mask01 == 0] = 0

    # Open3D images
    color_o3d = o3d.geometry.Image(rgb.astype(np.uint8))
    depth_o3d = o3d.geometry.Image(depth_masked.astype(np.uint16))

    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        color_o3d, depth_o3d,
        depth_scale=1000.0,  # mm -> m
        depth_trunc=10.0,
        convert_rgb_to_intensity=False,
    )

    intr = o3d.camera.PinholeCameraIntrinsic(
        o3d.camera.PinholeCameraIntrinsicParameters.Kinect2ColorCameraDefault
    )

    pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, intr, extrinsic=np.eye(4))

    if voxel and voxel > 0:
        pcd = pcd.voxel_down_sample(voxel_size=float(voxel))

    xyz = np.asarray(pcd.points).astype(np.float32)
    col = np.asarray(pcd.colors).astype(np.float32)
    return xyz, col


def _near_contact_shell(tool_xyz: np.ndarray, tool_rgb: np.ndarray,
                        obj_xyz: np.ndarray,
                        q: float = 0.10,
                        min_pts: int = 200) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Keep tool points near the object (gripper-like)."""
    meta = {"method": "knn_to_object", "q": float(q), "min_pts": int(min_pts)}
    if tool_xyz.shape[0] == 0 or obj_xyz.shape[0] == 0:
        meta["kept"] = 0
        return tool_xyz, tool_rgb, meta

    # Try SciPy cKDTree first, fallback to Open3D KDTreeFlann
    try:
        from scipy.spatial import cKDTree  # type: ignore
        d, _ = cKDTree(obj_xyz).query(tool_xyz, k=1, workers=-1)
        d = d.astype(np.float32)
    except Exception:
        kdt = o3d.geometry.KDTreeFlann(o3d.utility.Vector3dVector(obj_xyz.astype(np.float64)))
        d = np.empty((tool_xyz.shape[0],), dtype=np.float32)
        for i, p in enumerate(tool_xyz):
            _, _, dist2 = kdt.search_knn_vector_3d(p.astype(np.float64), 1)
            d[i] = float(np.sqrt(dist2[0])) if len(dist2) else 1e9

    thr = float(np.quantile(d, q))
    idx = np.where(d <= thr)[0]

    # ensure not too few
    if idx.shape[0] < min_pts:
        q2 = min(0.5, max(q, 0.20))
        thr2 = float(np.quantile(d, q2))
        idx = np.where(d <= thr2)[0]
        meta["q_fallback"] = float(q2)

    tool_xyz2 = tool_xyz[idx]
    tool_rgb2 = tool_rgb[idx]
    meta["thr"] = thr
    meta["kept"] = int(tool_xyz2.shape[0])
    meta["total"] = int(tool_xyz.shape[0])
    return tool_xyz2, tool_rgb2, meta


def _save_overlay(rgb: np.ndarray, obj_m: np.ndarray, hand_m: np.ndarray, out_fp: str) -> None:
    """Overlay masks on RGB for debugging.

    This function is intentionally robust:
    - rgb may be HxW (grayscale) or HxWx3/4
    - obj_m / hand_m may be HxW or 1xHxW
    - mask size may mismatch rgb (will be resized with nearest neighbor)
    """
    if rgb is None:
        raise ValueError("rgb is None")

    # --- normalize rgb to HxWx3 uint8 ---
    if rgb.ndim == 2:
        rgb3 = np.repeat(rgb[:, :, None], 3, axis=2)
    elif rgb.ndim == 3 and rgb.shape[2] == 4:
        rgb3 = rgb[:, :, :3]
    else:
        rgb3 = rgb

    if rgb3.dtype != np.uint8:
        # assume 0-1 or 0-255; just clip and cast
        mx = float(rgb3.max()) if rgb3.size else 255.0
        if mx <= 1.5:
            rgb3 = (np.clip(rgb3, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            rgb3 = np.clip(rgb3, 0.0, 255.0).astype(np.uint8)

    H, W = rgb3.shape[:2]

    def _norm_mask(m):
        if m is None:
            return np.zeros((H, W), dtype=np.uint8)
        m = np.asarray(m)
        if m.ndim == 3:
            m = m[0]
        if m.shape[0] != H or m.shape[1] != W:
            m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        return (m > 0).astype(np.uint8)

    obj_m2 = _norm_mask(obj_m)
    hand_m2 = _norm_mask(hand_m)

    vis = rgb3.copy()

    # boolean masks
    obj_b = obj_m2.astype(bool)
    hand_b = hand_m2.astype(bool)

    # object red, hand green
    vis[obj_b] = np.array([255, 60, 60], dtype=np.uint8)
    vis[hand_b] = np.array([60, 255, 60], dtype=np.uint8)

    blend = (0.55 * rgb3.astype(np.float32) + 0.45 * vis.astype(np.float32)).astype(np.uint8)
    cv2.imwrite(out_fp, cv2.cvtColor(blend, cv2.COLOR_RGB2BGR))


def _save_pcd_npy(out_fp: str, xyz: np.ndarray, rgb: np.ndarray, label: int) -> str:
    # xyz (N,3), rgb (N,3) in [0,1]
    lab = np.full((xyz.shape[0], 1), float(label), dtype=np.float32)
    arr = np.concatenate([xyz.astype(np.float32), rgb.astype(np.float32), lab], axis=1)
    np.save(out_fp, arr)
    return out_fp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, required=True)
    ap.add_argument("--anno_root", type=str, required=True)
    ap.add_argument("--step2_json", type=str, default=None,
                    help="step2_clips_transformation.json from label_gen.py. Use this to follow the original 'contact start' (img field).")
    ap.add_argument("--clip_id", type=int, default=None, help="clip id inside step2_json")
    ap.add_argument("--seq_index", type=str, default=None, help="sequence index like ZY.../H1/C1/.../T1")
    ap.add_argument("--frame", type=int, default=None, help="frame idx when you don't use step2_json")

    ap.add_argument("--out_dir", type=str, required=True)

    ap.add_argument("--obj_erode", type=int, default=2)
    ap.add_argument("--hand_erode", type=int, default=2)
    ap.add_argument("--voxel", type=float, default=0.0)
    ap.add_argument("--q_contact", type=float, default=0.10, help="quantile of nearest distance to keep for gripper-like hand")
    ap.add_argument("--min_hand_pts", type=int, default=200)

    ap.add_argument("--vis_open3d", action="store_true", help="also open an Open3D window")

    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # ---------- pick one sample (preserve original logic if step2_json is provided) ----------
    clip = None
    if args.step2_json is not None:
        with open(args.step2_json, "r") as f:
            clips = json.load(f)
        if args.clip_id is None:
            raise ValueError("When --step2_json is provided, you must set --clip_id")
        clip = clips[int(args.clip_id)]
        seq_index = clip["index"]
        frame = int(clip["img"])  # <-- this is what original pipeline uses as starting frame
        transformation = clip.get("camera_coord_transformation", [])
    else:
        if args.seq_index is None or args.frame is None:
            raise ValueError("Provide either (--step2_json,--clip_id) OR (--seq_index,--frame)")
        seq_index = args.seq_index
        frame = int(args.frame)
        transformation = []

    print("[INFO] seq_index:", seq_index)
    print("[INFO] frame:", frame)

    # ---------- load 2Dseg instance map (robust) ----------
    msk_fp = _find_2dseg_mask_png(args.anno_root, seq_index, frame)
    seg_png, msk_list, labels = _load_instance_id_map(msk_fp)  # seg_png is now (H,W) int ids
    print("[INFO] 2Dseg mask:", msk_fp)
    print("[INFO] labels(unique instances):", labels.tolist())

    # ---------- decide which instance is the active object (same logic as label_gen.py) ----------
    cls = get_class(seq_index)

    obj_id = None
    obj_name = None
    if len(transformation) > 0:
        # pick first active object with valid mapping
        seen = set()
        for obj in transformation:
            name = obj.get("label", None)
            if name is None or name in seen:
                continue
            seen.add(name)
            mseg_info = objpose2mseg(cls, name, num=0)
            if not mseg_info:
                continue
            _obj_id, _ = mseg_info
            if int(_obj_id) in set(int(x) for x in labels.tolist()):
                obj_id = int(_obj_id)
                obj_name = name
                break

    if obj_id is None:
        # fallback: choose the largest non-zero instance as object
        areas = []
        for lb in labels.tolist():
            lb = int(lb)
            if lb == 0:
                continue
            areas.append((int((seg_png == lb).sum()), lb))
        areas.sort(reverse=True)
        if len(areas) == 0:
            raise RuntimeError("No foreground instances found in 2Dseg png")
        obj_id = int(areas[0][1])
        obj_name = "(fallback-largest)"

    # ---------- decide which instance is hand (tool) ----------
    if labels.size <= 1:
        # dump a quick overlay (object only) then fail
        try:
            rgb, _depth = _load_rgb_depth(args.data_root, seq_index, frame)
            obj_tmp = (seg_png == obj_id).astype(np.uint8)
            _save_overlay(rgb, obj_tmp, np.zeros_like(obj_tmp), os.path.join(args.out_dir, 'overlay_fail_only_obj.png'))
        except Exception:
            pass
        raise RuntimeError(f"Only {labels.tolist()} found; cannot infer hand+object")

    # 1) robust multi-instance heuristic (distance-to-object + area sanity)
    hand_id = infer_hand_id_multi(seg_png, obj_id=obj_id, labels=labels, verbose=(labels.size > 2))

    # 2) fallback: if multi-heuristic fails, use proximity-only
    if hand_id is None:
        hand_id = _infer_hand_id_from_labels(labels, obj_id)

    if hand_id is None and labels.size > 2:
        hand_id = _pick_hand_id_by_2d_proximity(seg_png, labels, obj_id)

    if hand_id is None:
        # dump overlay to help debug
        try:
            rgb, _depth = _load_rgb_depth(args.data_root, seq_index, frame)
            obj_tmp = (seg_png == obj_id).astype(np.uint8)
            _save_overlay(rgb, obj_tmp, np.zeros_like(obj_tmp), os.path.join(args.out_dir, 'overlay_fail_no_hand.png'))
        except Exception:
            pass
        raise RuntimeError("Failed to infer hand instance id")

    print(f"[INFO] picked object: id={obj_id} name={obj_name}")
    print(f"[INFO] picked hand:   id={hand_id}")

    # ---------- build hand/object 2D masks (uint8 0/1) ----------
    obj_mask = (seg_png == obj_id).astype(np.uint8)
    hand_mask = (seg_png == hand_id).astype(np.uint8)

    # optional erosion like original pipeline style
    obj_mask_e = _erode(obj_mask, args.obj_erode)
    hand_mask_e = _erode(hand_mask, args.hand_erode)

    np.save(os.path.join(args.out_dir, "mask_object.npy"), obj_mask_e)
    np.save(os.path.join(args.out_dir, "mask_hand.npy"), hand_mask_e)

    # overlay for quick sanity
    rgb, depth = _load_rgb_depth(args.data_root, seq_index, frame)
    _save_overlay(rgb, obj_mask_e, hand_mask_e, os.path.join(args.out_dir, "overlay_obj_hand.png"))

    # ---------- point clouds from masks ----------
    obj_xyz, obj_rgb = _masked_pcd_open3d(rgb, depth, obj_mask_e, voxel=args.voxel)
    hand_xyz, hand_rgb = _masked_pcd_open3d(rgb, depth, hand_mask_e, voxel=args.voxel)

    print("[INFO] obj pcd:", obj_xyz.shape, "hand pcd:", hand_xyz.shape)

    # ---------- gripper-like hand (near-contact shell) ----------
    hand_g_xyz, hand_g_rgb, meta = _near_contact_shell(
        hand_xyz, hand_rgb, obj_xyz,
        q=float(args.q_contact),
        min_pts=int(args.min_hand_pts),
    )
    print("[INFO] gripper-like meta:", meta)

    # save gripper mask (2D) is ambiguous after voxel+3D filtering; we save 3D point set instead
    np.save(os.path.join(args.out_dir, "hand_gripper_xyz.npy"), hand_g_xyz)

    # save per-part pcd.npy like your later pipeline expects: (N,7) = xyz rgb label
    _save_pcd_npy(os.path.join(args.out_dir, "pcd_object.npy"), obj_xyz, obj_rgb, label=2)
    _save_pcd_npy(os.path.join(args.out_dir, "pcd_hand_raw.npy"), hand_xyz, hand_rgb, label=1)
    _save_pcd_npy(os.path.join(args.out_dir, "pcd_hand_gripper.npy"), hand_g_xyz, hand_g_rgb, label=1)

    # unified pcd for quick Open3D viewing
    xyz = np.concatenate([hand_g_xyz, obj_xyz], axis=0)
    rgb_u = np.concatenate([hand_g_rgb, obj_rgb], axis=0)
    label_u = np.concatenate([
        np.full((hand_g_xyz.shape[0], 1), 1, dtype=np.float32),
        np.full((obj_xyz.shape[0], 1), 2, dtype=np.float32),
    ], axis=0)
    np.save(os.path.join(args.out_dir, "pcd.npy"), np.concatenate([xyz, rgb_u, label_u], axis=1))

    # optional Open3D window
    if args.vis_open3d:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
        pcd.colors = o3d.utility.Vector3dVector(rgb_u.astype(np.float64))
        axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05)
        o3d.visualization.draw_geometries([pcd, axis], window_name="HOI4D light debug")

    print("[DONE] wrote outputs to:", args.out_dir)


if __name__ == "__main__":
    main()
