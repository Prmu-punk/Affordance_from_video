#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""HOI4D: extract HAND mask + ACTIVE OBJECT mask from a single frame.

What this script does (lightweight debug helper):

Input:
  - RGB image (optional, for visualization)
  - 2Dseg mask png (required)  (HOI4D_annotations/.../2Dseg/*/*.png)
  - Optional step2_clips_transformation.json + clip_id (to know which object(s) are active)
  - Optional objpose json for that frame (to disambiguate objpose2mseg num=0 vs num=1)

Output (out_dir):
  - mask_hand.npy, mask_hand.png  (uint8 0/1)
  - mask_obj.npy,  mask_obj.png   (uint8 0/1)  (union of all active object parts)
  - overlay.png  (RGB overlay for quick sanity)
  - debug.json   (what labels/mseg_ids were picked)

Notes:
  - Hand is inferred using obj_hand_dict in pcd_hoi4d/scene2frame.py.
  - Active object parts are inferred using step2 transformation labels + objpose2mseg mapping.
  - When a label has multiple candidate mseg ids (num=0/1), we pick the one that best matches
    the objpose 2dBox (IoU between bbox and mask bbox), if objpose json exists.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

# HOI4D utils you provided
# Try both "pcd_hoi4d.*" package style and local-file style.
try:
    from pcd_hoi4d.pixel2category import get_mask_and_label  # type: ignore
except Exception:
    from pixel2category import get_mask_and_label  # type: ignore

try:
    from pcd_hoi4d.scene2frame import obj_hand_dict  # type: ignore
except Exception:
    from scene2frame import obj_hand_dict  # type: ignore

from hoi4d_tool import get_class, num2d, objpose2mseg


def _ensure_u8_mask(m: np.ndarray) -> np.ndarray:
    m = (m > 0).astype(np.uint8)
    if m.ndim != 2:
        m = np.squeeze(m)
    assert m.ndim == 2, f"mask must be 2D, got {m.shape}"
    return m


def _bbox_from_mask(mask01: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    ys, xs = np.where(mask01 > 0)
    if ys.size == 0:
        return None
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    return x1, y1, x2, y2


def _iou_xyxy(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1 + 1), max(0, iy2 - iy1 + 1)
    inter = float(iw * ih)
    aa = float((ax2 - ax1 + 1) * (ay2 - ay1 + 1))
    bb = float((bx2 - bx1 + 1) * (by2 - by1 + 1))
    denom = aa + bb - inter
    return inter / denom if denom > 0 else 0.0


def _find_2dseg_mask_png(anno_root: str, seq_index: str, frame: int) -> str:
    base = os.path.join(anno_root, seq_index, "2Dseg")
    if not os.path.isdir(base):
        raise FileNotFoundError(f"2Dseg folder not found: {base}")

    cand = []
    for sub in os.listdir(base):
        subfp = os.path.join(base, sub)
        if not os.path.isdir(subfp):
            continue
        fp = os.path.join(subfp, f"{num2d(frame)}.png")
        if os.path.exists(fp):
            cand.append(fp)
    if len(cand) == 0:
        raise FileNotFoundError(f"Cannot find 2Dseg png for frame={frame} under {base}")
    # prefer shift_mask if exists
    cand.sort(key=lambda p: ("shift_mask" not in p, p))
    return cand[0]


def _find_rgb(data_root: str, seq_index: str, frame: int) -> str:
    fp = os.path.join(data_root, seq_index, "align_rgb", f"{num2d(frame)}.jpg")
    if not os.path.exists(fp):
        fp = os.path.join(data_root, seq_index, "align_rgb", f"{num2d(frame)}.png")
    if not os.path.exists(fp):
        raise FileNotFoundError(f"RGB not found for frame={frame}: {fp}")
    return fp


def _load_objpose_for_frame(anno_root: str, seq_index: str, frame: int) -> Optional[Dict]:
    objpose_root = os.path.join(anno_root, seq_index, "objpose")
    if not os.path.isdir(objpose_root):
        return None

    # HOI4D sometimes uses "32.json" and sometimes "00032.json"
    fp1 = os.path.join(objpose_root, f"{frame}.json")
    fp2 = os.path.join(objpose_root, f"{num2d(frame)}.json")
    fp = fp1 if os.path.exists(fp1) else fp2 if os.path.exists(fp2) else None
    if fp is None:
        return None

    with open(fp, "r") as f:
        js = json.load(f)
    # unify
    if "dataList" in js:
        js["objects"] = js["dataList"]
    return js


def _get_objpose_bbox(objpose_js: Optional[Dict], objpose_label: str) -> Optional[Tuple[int, int, int, int]]:
    if not objpose_js:
        return None
    objs = objpose_js.get("objects", [])
    for o in objs:
        if str(o.get("label", "")) == str(objpose_label):
            box = o.get("2dBox", {}).get("camera1", None)
            if box is None or len(box) != 2:
                return None
            (x1, y1), (x2, y2) = box
            return int(min(x1, x2)), int(min(y1, y2)), int(max(x1, x2)), int(max(y1, y2))
    return None


def _pick_mseg_id_for_label(cls: str,
                            objpose_label: str,
                            msk_by_id: dict,
                            bbox_xyxy: Optional[List[float]] = None,
                            max_tries: int = 8) -> Optional[int]:
    """
    Map an objpose label (e.g. 'bucket', 'Buckethandle') to a motion-seg id that exists in this frame.

    NOTE: hoi4d_tool.objpose2mseg has an off-by-one bug: it checks `if num > len(list)` (should be >=),
    so calling with num == len(list) raises IndexError. Here we guard calls with try/except and stop
    when out-of-range happens.

    Strategy:
      1) Enumerate candidate mseg ids via objpose2mseg(cls,label,num) for num=0.. until it fails.
      2) Keep only candidates that appear in msk_by_id (present in this frame).
      3) If bbox is provided, pick candidate whose mask bbox best matches (IoU) the objpose bbox.
         Otherwise pick the largest-area candidate.
    """
    candidates = []  # list of (mid, part)
    for num in range(int(max_tries)):
        try:
            info = objpose2mseg(cls, objpose_label, num=num)
        except IndexError:
            break
        except Exception:
            break
        if not info:
            break
        mid, part = int(info[0]), str(info[1])
        candidates.append((mid, part))

    if len(candidates) == 0:
        return None

    candidates = [(mid, part) for (mid, part) in candidates if mid in msk_by_id]
    if len(candidates) == 0:
        return None

    if bbox_xyxy is not None:
        bx1, by1, bx2, by2 = [float(v) for v in bbox_xyxy]
        best_mid, best_score = None, -1.0
        for mid, _part in candidates:
            mk = msk_by_id[mid]
            x1, y1, x2, y2 = _mask_bbox_xyxy(mk)
            score = _bbox_iou([bx1, by1, bx2, by2], [x1, y1, x2, y2])
            if score > best_score:
                best_score = score
                best_mid = mid
        if best_mid is not None:
            return int(best_mid)

    # fallback: largest area
    areas = [(int(msk_by_id[mid].sum()), mid) for mid, _ in candidates]
    areas.sort(reverse=True)
    return int(areas[0][1])


def _save_mask_png(mask01: np.ndarray, fp: str):
    im = Image.fromarray((mask01 > 0).astype(np.uint8) * 255)
    im.save(fp)


def _save_overlay(rgb: Optional[np.ndarray], obj_m: np.ndarray, hand_m: np.ndarray, fp: str):
    """Overlay: obj=green, hand=red."""
    obj_m = _ensure_u8_mask(obj_m)
    hand_m = _ensure_u8_mask(hand_m)
    H, W = obj_m.shape

    if rgb is None:
        vis = np.zeros((H, W, 3), dtype=np.uint8)
    else:
        if rgb.ndim == 2:
            rgb = np.stack([rgb] * 3, axis=-1)
        if rgb.shape[:2] != (H, W):
            # resize if needed
            rgb = np.array(Image.fromarray(rgb).resize((W, H)))
        vis = rgb.copy().astype(np.uint8)

    # solid color overlay (simple and robust)
    vis[obj_m > 0, 1] = 255
    vis[obj_m > 0, 0] = (vis[obj_m > 0, 0] * 0.3).astype(np.uint8)
    vis[obj_m > 0, 2] = (vis[obj_m > 0, 2] * 0.3).astype(np.uint8)

    vis[hand_m > 0, 0] = 255
    vis[hand_m > 0, 1] = (vis[hand_m > 0, 1] * 0.3).astype(np.uint8)
    vis[hand_m > 0, 2] = (vis[hand_m > 0, 2] * 0.3).astype(np.uint8)

    Image.fromarray(vis).save(fp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anno_root", type=str, default=None, help="HOI4D_annotations root (for auto path resolving)")
    ap.add_argument("--data_root", type=str, default=None, help="HOI4D_release root (for rgb visualization)")

    ap.add_argument("--seq_index", type=str, default=None, help="seq index like ZY.../H4/C8/.../T2")
    ap.add_argument("--frame", type=int, default=None)

    ap.add_argument("--mask_png", type=str, default=None, help="explicit 2Dseg mask png path")
    ap.add_argument("--rgb", type=str, default=None, help="explicit rgb path (optional)")

    ap.add_argument("--step2_json", type=str, default=None, help="step2_clips_transformation.json (optional)")
    ap.add_argument("--clip_id", type=int, default=None)

    ap.add_argument(
        "--active_labels",
        type=str,
        default=None,
        help="comma-separated objpose labels to treat as active object parts, e.g. 'bucket,Buckethandle' (optional)",
    )

    ap.add_argument("--out_dir", type=str, required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # --------- resolve seq_index/frame (needed for cls + optional objpose) ---------
    transformation: List[Dict] = []
    if args.step2_json is not None:
        if args.clip_id is None:
            raise ValueError("--clip_id is required when --step2_json is provided")
        with open(args.step2_json, "r") as f:
            clips = json.load(f)
        clip = clips[int(args.clip_id)]
        args.seq_index = clip["index"]
        args.frame = int(clip["img"])
        transformation = clip.get("camera_coord_transformation", [])
        print("[INFO] step2 objects (camera_coord_transformation):", len(transformation))
        for i, o in enumerate(transformation):
            print(f"  - [{i}] id={o.get('id')} label={o.get('label')}")

    if args.seq_index is None or args.frame is None:
        raise ValueError("Provide either (--step2_json,--clip_id) OR (--seq_index,--frame)")

    seq_index = args.seq_index
    frame = int(args.frame)
    cls = get_class(seq_index)
    print("[INFO] seq_index:", seq_index)
    print("[INFO] frame:", frame)
    print("[INFO] class:", cls)

    # --------- resolve paths ---------
    if args.mask_png is None:
        if args.anno_root is None:
            raise ValueError("Need --mask_png OR (--anno_root with --seq_index,--frame)")
        args.mask_png = _find_2dseg_mask_png(args.anno_root, seq_index, frame)
    print("[INFO] 2Dseg png:", args.mask_png)

    if args.rgb is None and args.data_root is not None:
        try:
            args.rgb = _find_rgb(args.data_root, seq_index, frame)
        except Exception:
            args.rgb = None
    if args.rgb is not None:
        print("[INFO] rgb:", args.rgb)

    # --------- load masks from 2Dseg png (motion labels) ---------
    msk_list, labels = get_mask_and_label(args.mask_png)
    labels = np.asarray(labels, dtype=np.int32)
    print("[INFO] motion labels present:", labels.tolist())
    msk_by_id: Dict[int, np.ndarray] = {int(lb): _ensure_u8_mask(msk_list[i]) for i, lb in enumerate(labels.tolist())}

    # --------- load objpose json (for bbox disambiguation) ---------
    objpose_js = None
    if args.anno_root is not None:
        objpose_js = _load_objpose_for_frame(args.anno_root, seq_index, frame)

    # --------- decide ACTIVE OBJECT mseg ids ---------
    active_objpose_labels: List[str] = []
    if args.active_labels is not None:
        # Manual override: comma-separated objpose labels, e.g. "bucket,Buckethandle"
        active_objpose_labels = [x.strip() for x in args.active_labels.split(",") if x.strip()]
    elif len(transformation) > 0:
        # Same as the original pipeline: all labels in step2 camera_coord_transformation are active parts
        active_objpose_labels = [str(o.get("label")) for o in transformation if o.get("label") is not None]
    elif objpose_js is not None:
        # No step2_json: fall back to the current frame's objpose annotations.
        # This mimics step2's source of object labels (objpose/*.json), but only for this timestamp.
        # Note: it may include multiple objects; later we still map them onto 2Dseg ids via objpose2mseg+bbox overlap.
        try:
            objs = objpose_js.get("dataList", None)
            if objs is None:
                objs = objpose_js.get("objects", [])
            active_objpose_labels = [str(o.get("label")) for o in objs if o.get("label") is not None]
            # keep unique order
            seen = set()
            active_objpose_labels = [x for x in active_objpose_labels if not (x in seen or seen.add(x))]
        except Exception:
            active_objpose_labels = []

    active_mseg_ids: List[int] = []
    picked_parts: List[Dict] = []
    if len(active_objpose_labels) > 0:
        for lab in active_objpose_labels:
            bbox = _get_objpose_bbox(objpose_js, lab)
            mid = _pick_mseg_id_for_label(cls, lab, msk_by_id, bbox)
            if mid is None:
                picked_parts.append({"objpose_label": lab, "picked_mseg_id": None})
                continue
            active_mseg_ids.append(int(mid))
            picked_parts.append({"objpose_label": lab, "picked_mseg_id": int(mid), "objpose_bbox": bbox})
    else:
        print("[WARN] No active object labels provided (no step2_json and no --active_labels).")
        # fallback: use all non-hand labels as object
        picked_parts.append({"fallback": "all non-hand labels"})

    active_mseg_ids = sorted(list(set(active_mseg_ids)))
    print("[INFO] picked active object mseg ids:", active_mseg_ids)

    # --------- decide HAND mseg ids ---------
    # obj_hand_dict in HOI4D codebase is typically: {"C8": [2,6], ...}
    hand_ids_cfg = obj_hand_dict.get(cls, [2])
    if isinstance(hand_ids_cfg, (int, np.integer)):
        hand_ids_cfg = [int(hand_ids_cfg)]
    else:
        hand_ids_cfg = [int(x) for x in list(hand_ids_cfg)]
    hand_mseg_ids = [hid for hid in hand_ids_cfg if hid in msk_by_id]

    if len(hand_mseg_ids) == 0:
        # fallback: pick label not in active_mseg_ids with smallest area (often hand is smaller)
        cands = [lb for lb in labels.tolist() if lb not in set(active_mseg_ids)]
        if len(cands) == 0:
            cands = labels.tolist()
        cands_sorted = sorted([(int(msk_by_id[int(lb)].sum()), int(lb)) for lb in cands])
        hand_mseg_ids = [cands_sorted[0][1]] if len(cands_sorted) > 0 else []
        print("[WARN] hand label not found by obj_hand_dict; fallback hand_mseg_ids=", hand_mseg_ids)

    print("[INFO] hand mseg ids:", hand_mseg_ids)

    # --------- build final masks ---------
    H, W = next(iter(msk_by_id.values())).shape
    mask_hand = np.zeros((H, W), dtype=np.uint8)
    for hid in hand_mseg_ids:
        mask_hand |= msk_by_id[int(hid)]

    if len(active_mseg_ids) > 0:
        mask_obj = np.zeros((H, W), dtype=np.uint8)
        for mid in active_mseg_ids:
            mask_obj |= msk_by_id[int(mid)]
    else:
        # fallback: everything except hand
        mask_obj = np.zeros((H, W), dtype=np.uint8)
        for lb in labels.tolist():
            if int(lb) in set(hand_mseg_ids):
                continue
            mask_obj |= msk_by_id[int(lb)]

    # --------- optional visualization ---------
    rgb = None
    if args.rgb is not None and os.path.exists(args.rgb):
        rgb = np.array(Image.open(args.rgb).convert("RGB"))

    np.save(os.path.join(args.out_dir, "mask_hand.npy"), mask_hand)
    np.save(os.path.join(args.out_dir, "mask_obj.npy"), mask_obj)
    _save_mask_png(mask_hand, os.path.join(args.out_dir, "mask_hand.png"))
    _save_mask_png(mask_obj, os.path.join(args.out_dir, "mask_obj.png"))
    _save_overlay(rgb, mask_obj, mask_hand, os.path.join(args.out_dir, "overlay.png"))

    debug = {
        "seq_index": seq_index,
        "frame": frame,
        "cls": cls,
        "mask_png": args.mask_png,
        "rgb": args.rgb,
        "present_motion_labels": labels.tolist(),
        "hand_ids_cfg": hand_ids_cfg,
        "hand_mseg_ids": hand_mseg_ids,
        "active_objpose_labels": active_objpose_labels,
        "picked_parts": picked_parts,
        "active_mseg_ids": active_mseg_ids,
    }
    with open(os.path.join(args.out_dir, "debug.json"), "w") as f:
        json.dump(debug, f, indent=2)

    print("[SAVE]", os.path.join(args.out_dir, "mask_hand.png"))
    print("[SAVE]", os.path.join(args.out_dir, "mask_obj.png"))
    print("[SAVE]", os.path.join(args.out_dir, "overlay.png"))
    print("[SAVE]", os.path.join(args.out_dir, "debug.json"))


if __name__ == "__main__":
    main()
