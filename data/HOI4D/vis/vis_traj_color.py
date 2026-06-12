#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
import numpy as np
import open3d as o3d


def load_scene_pcd(pcd_npy: str):
    """
    pcd.npy format: (N, 7) = xyz(3) + rgb(3) + label(1)
    rgb expected in [0,1] (if it's 0-255 we auto normalize)
    """
    arr = np.load(pcd_npy).astype(np.float32)
    if arr.ndim != 2 or arr.shape[1] < 6:
        raise ValueError(f"pcd.npy must be (N,>=6), got {arr.shape}")

    xyz = arr[:, 0:3]
    rgb = arr[:, 3:6]

    if rgb.max() > 1.5:
        rgb = rgb / 255.0
    rgb = np.clip(rgb, 0.0, 1.0)

    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
    pc.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64))
    return pc


def load_kpst(kpst_traj_fp: str, kpst_part_id_fp):
    kpst = np.load(kpst_traj_fp).astype(np.float32)  # (P,T,3)
    if kpst.ndim != 3 or kpst.shape[-1] != 3:
        raise ValueError(f"kpst_traj must be (P,T,3), got {kpst.shape}")

    pid = None
    if kpst_part_id_fp and os.path.exists(kpst_part_id_fp):
        pid = np.load(kpst_part_id_fp).astype(np.float32).reshape(-1)  # (P,)
        if pid.shape[0] != kpst.shape[0]:
            raise ValueError(f"kpst_part_id length {pid.shape[0]} != kpst P {kpst.shape[0]}")
    return kpst, pid


def filter_and_sample_indices(P: int, pid, part, sample_n: int, seed: int = 0):
    idx = np.arange(P)

    if part is not None:
        if pid is None:
            print("[WARN] --part is set but kpst_part_id.npy not found; ignoring part filter.")
        else:
            idx = idx[pid.astype(np.int32) == int(part)]

    if idx.size == 0:
        return idx

    if sample_n > 0 and idx.size > sample_n:
        rng = np.random.default_rng(seed)
        idx = rng.choice(idx, size=sample_n, replace=False)

    return idx


def lerp_color(c0: np.ndarray, c1: np.ndarray, a: float):
    a = float(np.clip(a, 0.0, 1.0))
    return (1.0 - a) * c0 + a * c1


def make_traj_lineset(kpst: np.ndarray, indices: np.ndarray, c0, c1):
    """
    Build one Open3D LineSet for many trajectories.
    Trajectory segment colors follow a time gradient (yellow -> orange by default).
    """
    if indices.size == 0:
        return None

    sub = kpst[indices]  # (K,T,3)
    K, T, _ = sub.shape
    if T < 2:
        return None

    points = sub.reshape(-1, 3)
    lines = []
    colors = []

    c0 = np.asarray(c0, dtype=np.float64)
    c1 = np.asarray(c1, dtype=np.float64)
    denom = max(1, T - 2)

    for k in range(K):
        base = k * T
        for t in range(T - 1):
            lines.append([base + t, base + t + 1])
            colors.append(lerp_color(c0, c1, t / denom))

    ls = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(points.astype(np.float64)),
        lines=o3d.utility.Vector2iVector(np.asarray(lines, dtype=np.int32)),
    )
    ls.colors = o3d.utility.Vector3dVector(np.asarray(colors, dtype=np.float64))
    return ls


def make_kpst_points_at_t(kpst: np.ndarray, indices: np.ndarray, t: int, c0, c1):
    """
    Show KPST points at one time step and color them consistently with trajectory gradient.
    """
    if indices.size == 0:
        return None

    _, T, _ = kpst.shape
    t = int(np.clip(t, 0, T - 1))
    sub = kpst[indices]  # (K,T,3)
    pts = sub[:, t, :]   # (K,3)

    col = lerp_color(np.asarray(c0, dtype=np.float64), np.asarray(c1, dtype=np.float64), t / max(1, T - 1))
    cols = np.repeat(col.reshape(1, 3), pts.shape[0], axis=0)

    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    pc.colors = o3d.utility.Vector3dVector(cols.astype(np.float64))
    return pc


def main():
    ap = argparse.ArgumentParser("Visualize HOI4D scene point cloud + KPST trajectory (Open3D, gradient colors)")
    ap.add_argument("--data_dir", required=True, help="folder like .../data/66 containing pcd.npy/kpst_traj.npy")
    ap.add_argument("--no_scene", action="store_true", help="do not show scene pcd.npy")
    ap.add_argument("--traj_sample", type=int, default=300, help="how many trajectories to draw (random sample)")
    ap.add_argument("--max_points", type=int, default=0, help="cap total rendered trajectory points; 0 means no cap")
    ap.add_argument("--part", type=int, default=None, help="only show one part id (requires kpst_part_id.npy)")
    ap.add_argument("--t", type=int, default=None, help="only show KPST points at time step t")
    ap.add_argument("--seed", type=int, default=0, help="random seed for sampling")
    ap.add_argument("--c0", type=float, nargs=3, default=[1.0, 0.92, 0.18], help="start color RGB in [0,1]")
    ap.add_argument("--c1", type=float, nargs=3, default=[1.0, 0.60, 0.10], help="end color RGB in [0,1]")
    args = ap.parse_args()

    pcd_fp = os.path.join(args.data_dir, "pcd.npy")
    kpst_fp = os.path.join(args.data_dir, "kpst_traj.npy")
    pid_fp = os.path.join(args.data_dir, "kpst_part_id.npy")

    geoms = []

    if not args.no_scene:
        if os.path.exists(pcd_fp):
            scene_pc = load_scene_pcd(pcd_fp)
            geoms.append(scene_pc)
        else:
            print("[WARN] pcd.npy not found:", pcd_fp)

    if not os.path.exists(kpst_fp):
        print("[ERR] kpst_traj.npy not found:", kpst_fp)
        return

    kpst, pid = load_kpst(kpst_fp, pid_fp)
    indices = filter_and_sample_indices(
        P=kpst.shape[0],
        pid=pid,
        part=args.part,
        sample_n=int(args.traj_sample),
        seed=int(args.seed),
    )

    if args.max_points and args.max_points > 0 and indices.size > 0:
        # In line mode each trajectory contributes T points; in --t mode contributes 1 point.
        per_traj_pts = 1 if args.t is not None else int(kpst.shape[1])
        keep_n = int(args.max_points) // max(1, per_traj_pts)
        keep_n = max(1, keep_n)
        if indices.size > keep_n:
            rng = np.random.default_rng(int(args.seed))
            indices = rng.choice(indices, size=keep_n, replace=False)

    if indices.size == 0:
        print("[ERR] no trajectories selected (maybe wrong --part?)")
        return

    if args.t is not None:
        kpst_pts = make_kpst_points_at_t(kpst, indices, t=int(args.t), c0=args.c0, c1=args.c1)
        if kpst_pts is not None:
            geoms.append(kpst_pts)
    else:
        ls = make_traj_lineset(kpst, indices, c0=args.c0, c1=args.c1)
        if ls is not None:
            geoms.append(ls)

    if not geoms:
        print("[ERR] nothing to visualize")
        return

    title = f"KPST traj vis (gradient) | dir={os.path.basename(os.path.normpath(args.data_dir))}"
    o3d.visualization.draw_geometries(geoms, window_name=title)


if __name__ == "__main__":
    main()



# python data/HOI4D/vis/vis_traj_color.py \
#   --data_dir /home/ljx/文档/work/general_flow/process_data/full_bg_RV_2/cut_knife_to_fruit/data/19 \
#   --traj_sample 300 \
#   --max_points 256

