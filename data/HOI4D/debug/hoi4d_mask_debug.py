#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import cv2
from PIL import Image


def _try_import():
    """Support both your project layout and running this file standalone."""
    # get_mask_and_label
    try:
        from pcd_hoi4d.pixel2category import get_mask_and_label  # type: ignore
    except Exception:
        from pixel2category import get_mask_and_label  # type: ignore

    # palette for consistent colors
    try:
        from pcd_hoi4d.palette import pal_color_map  # type: ignore
    except Exception:
        try:
            from palette import pal_color_map  # type: ignore
        except Exception:
            pal_color_map = None

    # hand/object motion-part dictionaries
    try:
        from pcd_hoi4d.scene2frame import obj_hand_dict, obj_not_hand_dict  # type: ignore
    except Exception:
        from scene2frame import obj_hand_dict, obj_not_hand_dict  # type: ignore

    # HOI4D helpers
    try:
        from hoi4d_tool import get_class, num2d, objpose2mseg  # type: ignore
    except Exception:
        # minimal fallbacks
        def get_class(index: str) -> str:
            return index.split("/")[2]

        def num2d(x: int) -> str:
            return f"{x:05d}"

        def objpose2mseg(cls: str, objpose_label: str, num: int):
            return None

    return get_mask_and_label, pal_color_map, obj_hand_dict, obj_not_hand_dict, get_class, num2d, objpose2mseg


def _find_2dseg_png(anno_root: str, seq_index: str, frame: int) -> str:
    base = Path(anno_root) / seq_index / "2Dseg"
    if not base.exists():
        raise FileNotFoundError(f"2Dseg folder not found: {base}")

    # prefer common folder names
    cand_dirs = []
    for name in ["shift_mask", "mask"]:
        d = base / name
        if d.exists() and d.is_dir():
            cand_dirs.append(d)
    if len(cand_dirs) == 0:
        # fallback: pick first subfolder
        subs = [p for p in base.iterdir() if p.is_dir()]
        if len(subs) == 0:
            raise FileNotFoundError(f"No subfolder in {base}")
        cand_dirs = [subs[0]]

    # file name often 5-digit
    fn = f"{frame:05d}.png"
    for d in cand_dirs:
        p = d / fn
        if p.exists():
            return str(p)

    # sometimes 0-padded with different length (unlikely)
    alt = f"{frame:03d}.png"
    for d in cand_dirs:
        p = d / alt
        if p.exists():
            return str(p)

    raise FileNotFoundError(f"2Dseg png not found under {cand_dirs} for frame={frame}")


def _rgb_depth_paths(data_root: str, seq_index: str, frame: int) -> Tuple[str, str]:
    rgb = Path(data_root) / seq_index / "align_rgb" / f"{frame:05d}.jpg"
    depth = Path(data_root) / seq_index / "align_depth" / f"{frame:05d}.png"
    return str(rgb), str(depth)


def _bbox_from_mask(mask01: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    ys, xs = np.where(mask01 > 0)
    if ys.size == 0:
        return None
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    return x1, y1, x2, y2


def _color_for_id(lb: int, pal_map) -> Tuple[int, int, int]:
    # returns RGB in [0,255]
    if pal_map is not None:
        cm = pal_map()
        if lb in cm:
            c = cm[lb]
            return int(c[0]), int(c[1]), int(c[2])
    # deterministic pseudo-random fallback
    rng = np.random.default_rng(lb * 1337)
    c = (rng.random(3) * 255).astype(np.uint8)
    return int(c[0]), int(c[1]), int(c[2])


def _save_overlay(rgb_bgr: np.ndarray, overlays: List[Tuple[np.ndarray, Tuple[int, int, int], str]], out_fp: str):
    """overlays: [(mask01(H,W), RGB_color, text), ...]"""
    vis = rgb_bgr.copy()
    H, W = vis.shape[:2]

    # paint masks (in BGR)
    for mask01, rgb, _ in overlays:
        if mask01 is None:
            continue
        if mask01.ndim != 2:
            mask01 = mask01.squeeze()
        mask01 = (mask01 > 0)
        if mask01.shape[0] != H or mask01.shape[1] != W:
            raise ValueError(f"mask shape {mask01.shape} != rgb shape {(H,W)}")
        r, g, b = rgb
        # cv2 uses BGR
        vis[mask01] = (b, g, r)

    # draw bboxes + text
    for mask01, rgb, text in overlays:
        if mask01 is None:
            continue
        if mask01.ndim != 2:
            mask01 = mask01.squeeze()
        bb = _bbox_from_mask(mask01.astype(np.uint8))
        if bb is None:
            continue
        x1, y1, x2, y2 = bb
        r, g, b = rgb
        cv2.rectangle(vis, (x1, y1), (x2, y2), (b, g, r), 2)
        cv2.putText(vis, text, (x1, max(0, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (b, g, r), 2)

    cv2.imwrite(out_fp, vis)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, default=None, help="HOI4D_release root (for rgb/depth). Optional.")
    ap.add_argument("--anno_root", type=str, required=True, help="HOI4D_annotations root")

    ap.add_argument("--step2_json", type=str, default=None, help="step2_clips_transformation.json (optional)")
    ap.add_argument("--clip_id", type=int, default=None, help="clip id inside step2_json")

    ap.add_argument("--seq_index", type=str, default=None, help="sequence index like ZY.../H1/C1/.../T1")
    ap.add_argument("--frame", type=int, default=None, help="frame idx")

    ap.add_argument("--out_dir", type=str, required=True)
    args = ap.parse_args()

    get_mask_and_label, pal_color_map, obj_hand_dict, obj_not_hand_dict, get_class, num2d, objpose2mseg = _try_import()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- pick sample ---
    transformation = []
    if args.step2_json is not None:
        if args.clip_id is None:
            raise ValueError("When --step2_json is provided, you must set --clip_id")
        with open(args.step2_json, "r") as f:
            clips = json.load(f)
        clip = clips[int(args.clip_id)]
        seq_index = clip["index"]
        frame = int(clip["img"])
        transformation = clip.get("camera_coord_transformation", [])
    else:
        if args.seq_index is None or args.frame is None:
            raise ValueError("Provide either (--step2_json,--clip_id) OR (--seq_index,--frame)")
        seq_index = args.seq_index
        frame = int(args.frame)

    print("[INFO] seq_index:", seq_index)
    print("[INFO] frame:", frame)

    # --- step2 objects (if provided) ---
    print("[INFO] step2 objects (camera_coord_transformation):", len(transformation))
    for i, obj in enumerate(transformation):
        print(f"  - [{i}] id={obj.get('id')} label={obj.get('label')}")

    # --- load 2Dseg ---
    msk_fp = _find_2dseg_png(args.anno_root, seq_index, frame)
    print("[INFO] 2Dseg png:", msk_fp)

    masks, labels = get_mask_and_label(msk_fp)
    labels = np.asarray(labels).astype(int)
    print("[INFO] motion ids:", labels.tolist(), " (count=", int(labels.size), ")")

    # load raw RGB seg image for sanity (palette colors)
    seg_rgb = cv2.imread(msk_fp)[:, :, ::-1]

    # --- determine class and hand/object ids ---
    cls = get_class(seq_index)
    hand_motion_ids = set(obj_hand_dict.get(cls, []))
    obj_motion_ids = set(obj_not_hand_dict.get(cls, []))

    present = set(int(x) for x in labels.tolist())
    hand_ids_present = sorted([i for i in present if i in hand_motion_ids])
    obj_ids_present = sorted([i for i in present if i in obj_motion_ids])
    other_ids_present = sorted([i for i in present if (i not in hand_motion_ids and i not in obj_motion_ids)])

    print(f"[INFO] cls={cls} hand_ids_present={hand_ids_present} obj_ids_present={obj_ids_present} other_ids_present={other_ids_present}")

    # --- optional rgb/depth ---
    rgb_bgr = None
    depth = None
    if args.data_root is not None:
        rgb_fp, depth_fp = _rgb_depth_paths(args.data_root, seq_index, frame)
        print("[INFO] rgb:", rgb_fp)
        print("[INFO] depth:", depth_fp)
        if os.path.exists(rgb_fp):
            rgb_bgr = cv2.imread(rgb_fp, cv2.IMREAD_COLOR)
        if os.path.exists(depth_fp):
            depth = cv2.imread(depth_fp, cv2.IMREAD_UNCHANGED)
            if depth is not None:
                print(f"[INFO] depth shape={depth.shape} dtype={depth.dtype}")

    # --- print per-motion stats ---
    print("\n[MOTION PARTS] id | pixels | bbox(x1,y1,x2,y2) | depth_nonzero/pixels")
    per_id: Dict[int, Dict] = {}

    # build lookup from label->mask
    id2mask = {int(lb): (m.astype(np.uint8)) for lb, m in zip(labels.tolist(), masks)}

    for lb in sorted(present):
        m = id2mask[lb]
        if m.ndim != 2:
            m = m.squeeze()
        pix = int(m.sum())
        bb = _bbox_from_mask(m)
        if depth is not None:
            dnz = int(((depth > 0) & (m > 0)).sum())
            ratio = (dnz / max(pix, 1))
            depth_str = f"{dnz}/{pix} = {ratio:.3f}"
        else:
            depth_str = "-"

        print(f"  {lb:>3d} | {pix:>7d} | {bb} | {depth_str}")

        per_id[lb] = {
            "pixels": pix,
            "bbox": bb,
            "is_hand": bool(lb in hand_motion_ids),
            "is_object": bool(lb in obj_motion_ids),
        }

    # --- map step2 object labels -> motion ids (if possible) ---
    print("\n[MAP step2 label -> motion id via objpose2mseg]")
    if len(transformation) == 0:
        print("  (no step2_json provided, or this run used --seq_index/--frame)")
    else:
        for obj in transformation:
            name = obj.get("label", None)
            if name is None:
                continue
            mseg = objpose2mseg(cls, name, num=0)
            if not mseg:
                print(f"  - {name}: mseg_id=None")
                continue
            mid, part = mseg
            print(f"  - {name}: mseg_id={mid} part={part} ==> in_2Dseg={int(mid) in present}")

    # --- save per-motion masks ---
    mask_dir = out_dir / "motion_masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    for lb in sorted(present):
        m = (id2mask[lb] > 0).astype(np.uint8) * 255
        cv2.imwrite(str(mask_dir / f"motion_{lb}.png"), m)

    # --- save overlays ---
    # 1) instance overlay: each motion id colored
    if rgb_bgr is None:
        # fallback: visualize on seg itself
        rgb_bgr = seg_rgb[:, :, ::-1].copy()  # seg_rgb is RGB, make BGR

    overlays = []
    for lb in sorted(present):
        c = _color_for_id(lb, pal_color_map)
        overlays.append((id2mask[lb], c, f"m{lb}"))

    _save_overlay(rgb_bgr, overlays, str(out_dir / "instance_overlay.png"))

    # 2) combined overlay: hand (red) object (green) other (blue)
    H, W = rgb_bgr.shape[:2]
    hand_mask = np.zeros((H, W), dtype=np.uint8)
    obj_mask = np.zeros((H, W), dtype=np.uint8)
    other_mask = np.zeros((H, W), dtype=np.uint8)

    for lb in hand_ids_present:
        hand_mask |= (id2mask[lb] > 0).astype(np.uint8)
    for lb in obj_ids_present:
        obj_mask |= (id2mask[lb] > 0).astype(np.uint8)
    for lb in other_ids_present:
        other_mask |= (id2mask[lb] > 0).astype(np.uint8)

    overlays2 = [
        (obj_mask, (60, 255, 60), "obj"),
        (hand_mask, (255, 60, 60), "hand"),
        (other_mask, (60, 60, 255), "other"),
    ]
    _save_overlay(rgb_bgr, overlays2, str(out_dir / "overlay_hand_obj_other.png"))

    # --- save report json ---
    report = {
        "seq_index": seq_index,
        "frame": frame,
        "cls": cls,
        "2dseg_png": msk_fp,
        "present_motion_ids": sorted(list(present)),
        "hand_ids_present": hand_ids_present,
        "obj_ids_present": obj_ids_present,
        "other_ids_present": other_ids_present,
        "per_motion": per_id,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n[SAVE] instance overlay:", str(out_dir / "instance_overlay.png"))
    print("[SAVE] combined overlay:", str(out_dir / "overlay_hand_obj_other.png"))
    print("[SAVE] per-motion masks:", str(mask_dir))
    print("[SAVE] report:", str(out_dir / "report.json"))


if __name__ == "__main__":
    main()
