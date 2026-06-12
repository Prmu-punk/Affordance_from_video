#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import numpy as np

try:
    import open3d as o3d
except Exception as e:
    raise ImportError("Please install open3d: pip install open3d") from e


def _normalize_rgb(rgb: np.ndarray) -> np.ndarray:
    """pcd.npy里一般是0~1的float。若是0~255也兼容。"""
    rgb = rgb.astype(np.float32)
    mx = float(np.max(rgb)) if rgb.size else 1.0
    if mx > 1.5:  # assume 0~255
        rgb = rgb / 255.0
    return np.clip(rgb, 0.0, 1.0)


def _color_by_label(labels: np.ndarray) -> np.ndarray:
    """给不同label分配稳定伪随机颜色（可复现）。"""
    labels = labels.astype(np.int64).reshape(-1)
    uniq = np.unique(labels)

    # 固定几种常用label的颜色（可按需改）
    fixed = {
        1: np.array([0.1, 1.0, 0.1], dtype=np.float32),  # tool/hand: 绿色
        2: np.array([1.0, 0.1, 0.1], dtype=np.float32),  # object: 红色
    }

    colors = np.zeros((labels.shape[0], 3), dtype=np.float32)

    for lb in uniq:
        if int(lb) in fixed:
            c = fixed[int(lb)]
        else:
            # 其他label用可复现随机色
            rng = np.random.RandomState(int(lb) * 9973 + 17)
            c = rng.rand(3).astype(np.float32) * 0.9 + 0.1
        colors[labels == lb] = c

    return np.clip(colors, 0.0, 1.0)


def load_spcd(npy_path: str) -> np.ndarray:
    spcd = np.load(npy_path)
    if spcd.ndim != 2 or spcd.shape[1] < 7:
        raise ValueError(f"Expect spcd shape (N,>=7) = [x y z r g b label], got {spcd.shape}")
    return spcd


def build_o3d_pcd(spcd: np.ndarray, color_mode: str = "rgb") -> o3d.geometry.PointCloud:
    xyz = spcd[:, 0:3].astype(np.float32)
    rgb = spcd[:, 3:6].astype(np.float32)
    lab = spcd[:, 6].astype(np.float32)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))

    if color_mode == "rgb":
        colors = _normalize_rgb(rgb)
    elif color_mode == "label":
        colors = _color_by_label(lab)
    else:
        raise ValueError(f"Unknown --color {color_mode}. Use rgb|label")

    pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))
    return pcd


def filter_by_only(spcd: np.ndarray, only: str) -> np.ndarray:
    if only == "all":
        return spcd
    labels = spcd[:, 6]
    if only == "tool":
        return spcd[np.abs(labels - 1.0) < 1e-3]
    if only == "obj":
        return spcd[np.abs(labels - 2.0) < 1e-3]
    raise ValueError(f"Unknown --only {only}. Use all|tool|obj")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcd", type=str, required=True, help="path to pcd.npy")
    ap.add_argument("--color", type=str, default="label", choices=["rgb", "label"], help="colorization mode")
    ap.add_argument("--only", type=str, default="all", choices=["all", "tool", "obj"], help="filter by label")
    ap.add_argument("--voxel", type=float, default=0.0, help="voxel downsample size (meters), 0=disable")
    ap.add_argument("--point_size", type=float, default=2.0, help="render point size")
    args = ap.parse_args()

    if not os.path.exists(args.pcd):
        raise FileNotFoundError(args.pcd)

    spcd = load_spcd(args.pcd)
    spcd = filter_by_only(spcd, args.only)

    if spcd.shape[0] == 0:
        print("[WARN] empty pointcloud after filtering.")
        return

    pcd = build_o3d_pcd(spcd, color_mode=args.color)

    if args.voxel and args.voxel > 0:
        pcd = pcd.voxel_down_sample(voxel_size=float(args.voxel))

    # 可视化
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="pcd.npy viewer", width=1280, height=720)
    vis.add_geometry(pcd)

    opt = vis.get_render_option()
    opt.point_size = float(args.point_size)
    opt.background_color = np.array([255.0, 255.0, 255.0], dtype=np.float32)

    # 坐标轴
    axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2)
    vis.add_geometry(axis)


    print(f"[INFO] Loaded points: {np.asarray(pcd.points).shape[0]}")
    print("[INFO] Keys: mouse drag=rotate, shift+drag=pan, wheel=zoom")
    vis.run()
    vis.destroy_window()


if __name__ == "__main__":
    main()


# python /home/ljx/文档/work/general_flow/data/HOI4D/vis/vis.py --pcd /home/ljx/文档/work/general_flow/process_data/full_bg_RV_2/pickup_cup/data/0/pcd.npy --color rgb
# python /home/ljx/文档/work/general_flow/data/HOI4D/vis/vis.py --pcd /home/ljx/文档/work/general_flow/process_data_debug/debug_full_bg/data/1538/pcd.npy --only tool --color rgb


# /home/ljx/文档/work/general_flow/process_data_debug/debug_full_bg/data
