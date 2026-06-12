#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

_THIS = Path(__file__).resolve()
_ROOT = _THIS.parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "data" / "RVideo") not in sys.path:
    sys.path.insert(0, str(_ROOT / "data" / "RVideo"))

from label_gen_demo_dino_modified import EgoHOIAnalysts


def erode_mask(mask_u8: np.ndarray, px: int = 2):
    m = (mask_u8 > 0).astype(np.uint8)
    if px <= 0:
        return m
    k = np.ones((3, 3), np.uint8)
    return cv2.erode(m, k, iterations=int(px))


def highlight_two_masks_2d(
    rgb_u8: np.ndarray,
    mask_tool: np.ndarray,
    mask_other: np.ndarray,
    alpha: float = 0.28,
    border_px: int = 2,
):
    out = rgb_u8.astype(np.float32) / 255.0

    m1 = (mask_tool > 0).astype(np.uint8)
    m2 = (mask_other > 0).astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    border_px = int(max(1, border_px))
    b1 = cv2.dilate(m1, k, iterations=border_px) - m1
    b2 = cv2.dilate(m2, k, iterations=border_px) - m2

    m1v = m1.astype(bool)
    m2v = m2.astype(bool)
    b1v = b1.astype(bool)
    b2v = b2.astype(bool)
    overlap = m1v & m2v
    m1_only = m1v & (~m2v)
    m2_only = m2v

    c1 = np.array([1.0, 0.15, 0.10], dtype=np.float32).reshape(1, 1, 3)
    c2 = np.array([0.10, 0.95, 1.00], dtype=np.float32).reshape(1, 1, 3)
    c1b = np.clip(c1 * 0.70, 0.0, 1.0)
    c2b = np.clip(c2 * 0.70, 0.0, 1.0)

    out[m1_only] = (1.0 - float(alpha)) * out[m1_only] + float(alpha) * c1.reshape(3)
    out[m2_only] = (1.0 - float(alpha)) * out[m2_only] + float(alpha) * c2.reshape(3)
    out[b1v] = c1b.reshape(3)
    out[b2v] = c2b.reshape(3)
    if np.any(overlap):
        out[overlap] = np.array([0.60, 0.44, 0.98], dtype=np.float32)

    out_u8 = np.clip(out * 255.0, 0, 255).astype(np.uint8)
    return out_u8


def process_one_image(
    analysts: EgoHOIAnalysts,
    image_path: Path,
    save_dir: Path,
    tool_name: str,
    object_name: str,
    mask_erode_px: int,
    mask_alpha: float,
    border_px: int,
):
    if not image_path.exists():
        print(f"[SKIP] missing {image_path}")
        return False

    rgb0 = np.asarray(Image.open(str(image_path))).astype(np.uint8)
    stem = image_path.stem  # e.g. rgb_20

    mask_tool, mask_other = analysts.segment_hoi_pair(
        rgb0,
        tool_name=tool_name,
        object_name=object_name,
        image_path=str(image_path),
        vis_dir=str(save_dir),
    )
    if mask_tool is None or mask_other is None:
        print(f"[SKIP] segment failed: {image_path}")
        return False

    m_tool = erode_mask(mask_tool[0].astype(np.uint8), px=int(mask_erode_px))
    m_other = erode_mask(mask_other[0].astype(np.uint8), px=int(mask_erode_px))
    vis = highlight_two_masks_2d(
        rgb_u8=rgb0,
        mask_tool=m_tool,
        mask_other=m_other,
        alpha=float(mask_alpha),
        border_px=int(border_px),
    )

    np.save(save_dir / f"mask_tool_{stem}.npy", m_tool.astype(np.uint8))
    np.save(save_dir / f"mask_other_{stem}.npy", m_other.astype(np.uint8))
    cv2.imwrite(str(save_dir / f"rgb_highlight_{stem}.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(save_dir / f"rgb_raw_{stem}.png"), cv2.cvtColor(rgb0, cv2.COLOR_RGB2BGR))
    print(f"[OK] {image_path.name}")
    return True


def main():
    ap = argparse.ArgumentParser("Generate only 2D masks and highlighted 2D visualization for one selected image")
    ap.add_argument("--image_path", type=Path, default=None, help="single input RGB image path")
    ap.add_argument("--traj_dir", type=Path, default=Path("/media/ljx/UBU/data/Record/cut_knife_to_fruit/traj_019"))
    ap.add_argument("--batch_start", type=int, default=None, help="batch start frame id, e.g. 0")
    ap.add_argument("--batch_end", type=int, default=None, help="batch end frame id (inclusive), e.g. 50")
    ap.add_argument("--save_root", type=Path, default=Path("/home/ljx/文档/work/general_flow/process_data/traj019_2d_mask_vis"))
    ap.add_argument("--tool_name", type=str, default="knife")
    ap.add_argument("--object_name", type=str, default="fruit")
    ap.add_argument("--mask_erode_px", type=int, default=2)
    ap.add_argument("--mask_alpha", type=float, default=0.28)
    ap.add_argument("--border_px", type=int, default=2)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    save_dir = args.save_root
    save_dir.mkdir(parents=True, exist_ok=True)
    analysts = EgoHOIAnalysts(device=args.device)

    # Single-image mode
    if args.image_path is not None:
        ok = process_one_image(
            analysts=analysts,
            image_path=args.image_path,
            save_dir=save_dir,
            tool_name=args.tool_name,
            object_name=args.object_name,
            mask_erode_px=args.mask_erode_px,
            mask_alpha=args.mask_alpha,
            border_px=args.border_px,
        )
        if not ok:
            raise RuntimeError("single image processing failed")
        print(f"[DONE] saved to {save_dir}")
        return

    # Batch mode
    if args.batch_start is None or args.batch_end is None:
        raise ValueError("For batch mode, provide both --batch_start and --batch_end (or provide --image_path).")

    st = int(min(args.batch_start, args.batch_end))
    ed = int(max(args.batch_start, args.batch_end))
    ok_cnt = 0
    total = ed - st + 1
    for fid in range(st, ed + 1):
        img_fp = args.traj_dir / f"rgb_{fid}.png"
        ok_cnt += int(
            process_one_image(
                analysts=analysts,
                image_path=img_fp,
                save_dir=save_dir,
                tool_name=args.tool_name,
                object_name=args.object_name,
                mask_erode_px=args.mask_erode_px,
                mask_alpha=args.mask_alpha,
                border_px=args.border_px,
            )
        )
    print(f"[DONE] {ok_cnt}/{total} images processed. outputs in {save_dir}")


if __name__ == "__main__":
    main()
