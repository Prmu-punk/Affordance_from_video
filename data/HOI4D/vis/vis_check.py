#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
import numpy as np
import open3d as o3d


def load_scene_xyz(pcd_npy: str) -> np.ndarray:
    """
    pcd.npy expected (N, >=3), typically (N,7)=xyz rgb label
    """
    arr = np.load(pcd_npy).astype(np.float32)
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError(f"pcd.npy must be (N,>=3), got {arr.shape}")
    return arr[:, 0:3].astype(np.float32)


def load_scene_pcd(pcd_npy: str) -> o3d.geometry.PointCloud:
    """
    (N,7)=xyz rgb label or (N,6)=xyz rgb
    """
    arr = np.load(pcd_npy).astype(np.float32)
    xyz = arr[:, 0:3]
    rgb = None
    if arr.shape[1] >= 6:
        rgb = arr[:, 3:6]
        if rgb.max() > 1.5:
            rgb = rgb / 255.0
        rgb = np.clip(rgb, 0.0, 1.0)

    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
    if rgb is not None:
        pc.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64))
    else:
        pc.paint_uniform_color([0.7, 0.7, 0.7])
    return pc


def load_kpst(kpst_traj_fp: str) -> np.ndarray:
    kpst = np.load(kpst_traj_fp).astype(np.float32)  # (P,T,3)
    if kpst.ndim != 3 or kpst.shape[-1] != 3:
        raise ValueError(f"kpst_traj must be (P,T,3), got {kpst.shape}")
    return kpst


def build_kdtree(scene_xyz: np.ndarray) -> o3d.geometry.KDTreeFlann:
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(scene_xyz.astype(np.float64))
    kdt = o3d.geometry.KDTreeFlann(pc)
    return kdt, pc


def nn_distances(kdt: o3d.geometry.KDTreeFlann, query_xyz: np.ndarray) -> np.ndarray:
    """
    For each query point, find 1-NN distance to scene.
    Returns (P,) float32 distances.
    """
    d = np.empty((query_xyz.shape[0],), dtype=np.float32)
    for i in range(query_xyz.shape[0]):
        q = query_xyz[i].astype(np.float64)
        k, idx, dist2 = kdt.search_knn_vector_3d(q, 1)
        if k <= 0:
            d[i] = np.inf
        else:
            d[i] = np.sqrt(float(dist2[0]))
    return d


def make_points_pc(points_xyz: np.ndarray, color) -> o3d.geometry.PointCloud:
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(points_xyz.astype(np.float64))
    pc.paint_uniform_color(list(color))
    return pc


def main():
    ap = argparse.ArgumentParser("Check if KPST query points at t=0 exist in scene point cloud (NN distance)")
    ap.add_argument("--data_dir", required=True, help="folder containing pcd.npy and kpst_traj.npy")
    ap.add_argument("--thr", type=float, default=0.01,
                    help="distance threshold (meters). NN dist <= thr => exists. default=0.01")
    ap.add_argument("--traj_sample", type=int, default=0,
                    help="optional: only check random subset of trajectories P. 0 means all.")
    ap.add_argument("--seed", type=int, default=0, help="random seed for sampling")
    ap.add_argument("--save_bad", action="store_true", help="save bad indices to bad_idx.npy")
    ap.add_argument("--vis", action="store_true", help="visualize scene + good(green)/bad(red) query points")
    ap.add_argument("--no_scene", action="store_true", help="visualize without scene (only query points)")
    args = ap.parse_args()

    pcd_fp = os.path.join(args.data_dir, "pcd.npy")
    kpst_fp = os.path.join(args.data_dir, "kpst_traj.npy")

    if not os.path.exists(pcd_fp):
        print("[ERR] pcd.npy not found:", pcd_fp)
        return
    if not os.path.exists(kpst_fp):
        print("[ERR] kpst_traj.npy not found:", kpst_fp)
        return

    scene_xyz = load_scene_xyz(pcd_fp)
    kpst = load_kpst(kpst_fp)
    P, T, _ = kpst.shape
    q0 = kpst[:, 0, :]  # (P,3)

    # optional sample
    idx = np.arange(P)
    if args.traj_sample and args.traj_sample > 0 and args.traj_sample < P:
        rng = np.random.default_rng(int(args.seed))
        idx = rng.choice(idx, size=int(args.traj_sample), replace=False)
        q0 = q0[idx]

    kdt, scene_pc_for_tree = build_kdtree(scene_xyz)
    d = nn_distances(kdt, q0)

    thr = float(args.thr)
    ok = d <= thr
    bad = ~ok

    print("=== KPST t=0 query existence check ===")
    print("data_dir:", args.data_dir)
    print(f"scene points N = {scene_xyz.shape[0]}")
    print(f"checked trajectories P = {q0.shape[0]} (original P={P}, T={T})")
    print(f"thr = {thr:.6f} m")
    print(f"OK  = {int(ok.sum())}")
    print(f"BAD = {int(bad.sum())}")

    # distance stats
    finite = np.isfinite(d)
    if finite.any():
        dd = d[finite]
        print(f"dist: min={dd.min():.6f}  med={np.median(dd):.6f}  p90={np.quantile(dd,0.90):.6f}  max={dd.max():.6f}")
    else:
        print("[WARN] all NN distances are inf (KDTree search failed?)")

    # bad indices in original P space
    if idx.shape[0] == P:
        bad_idx = np.where(bad)[0]
    else:
        bad_idx = idx[np.where(bad)[0]]

    if bad_idx.size > 0:
        print("bad_idx (first 50):", bad_idx[:50].tolist(), "..." if bad_idx.size > 50 else "")
    else:
        print("bad_idx: []")

    if args.save_bad:
        out_fp = os.path.join(args.data_dir, "bad_idx.npy")
        np.save(out_fp, bad_idx.astype(np.int32))
        print("[SAVE] bad_idx.npy ->", out_fp)

    if args.vis:
        geoms = []
        if not args.no_scene:
            geoms.append(load_scene_pcd(pcd_fp))

        good_pts = q0[ok]
        bad_pts = q0[bad]
        if good_pts.shape[0] > 0:
            geoms.append(make_points_pc(good_pts, color=[0.0, 1.0, 0.0]))
        if bad_pts.shape[0] > 0:
            geoms.append(make_points_pc(bad_pts, color=[1.0, 0.0, 0.0]))

        title = f"t0 query check | thr={thr} | ok={int(ok.sum())} bad={int(bad.sum())}"
        o3d.visualization.draw_geometries(geoms, window_name=title)


if __name__ == "__main__":
    main()

# Example:
# python /home/ljx/文档/work/general_flow/data/HOI4D/vis/vis_check.py --data_dir /home/ljx/文档/work/general_flow/process_data/full_bg_RV_2/press_the-bottle/data/1 --thr 0.005 --vis 
# --save_bad
