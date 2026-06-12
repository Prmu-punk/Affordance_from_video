#!/usr/bin/env python3
"""
Standalone gripper-like hand segmentation demo.

Goal:
- Input: object point cloud O (No,3), hand point cloud H (Nh,3)
- Output: contact shell C (Nc,3) and split into two "jaws" (C1, C2)

This file is intentionally standalone so it won't pollute your existing pipeline.
It can:
1) Run on a synthetic scene (default).
2) Optionally run on a cached .npy like your `pcd.npy` if you provide --pcd_npy.
   Expected format for --pcd_npy: (N, 7) = [x,y,z,r,g,b,label], with label 1=object, 2=hand.
"""

import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def knn_min_dist(A: np.ndarray, B: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """Return min Euclidean distance from each point in A to set B (chunked pure numpy)."""
    Na = A.shape[0]
    out = np.empty((Na,), dtype=np.float32)
    for i in range(0, Na, chunk):
        a = A[i:i + chunk]
        d2 = np.sum((a[:, None, :] - B[None, :, :]) ** 2, axis=-1)
        out[i:i + chunk] = np.sqrt(np.min(d2, axis=1))
    return out

def segment_hand_as_gripper(
    hand_xyz: np.ndarray,
    obj_xyz: np.ndarray,
    tau: str,
    min_pts_per_jaw: int = 80,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    1) Contact shell: keep hand points close to object.
    2) Split into 2 jaws: PCA first axis sign split.
    3) Fallback: farthest-pair axis split if PCA degenerates.
    """
    d = knn_min_dist(hand_xyz, obj_xyz)

    # tau can be "quantile:0.10" or a float string like "0.01"
    if isinstance(tau, str) and tau.startswith("quantile:"):
        q = float(tau.split(":")[1])
        thr = float(np.quantile(d, q))
    else:
        thr = float(tau)

    C = hand_xyz[d <= thr]

    # Not enough contact points -> relax threshold once
    if C.shape[0] < 2 * min_pts_per_jaw:
        thr2 = float(np.quantile(d, 0.20))
        C = hand_xyz[d <= thr2]
        thr = thr2

    if C.shape[0] == 0:
        return C, C, C, {"contact_threshold": thr, "status": "no_contact_points"}

    # PCA split
    mu = C.mean(axis=0, keepdims=True)
    X = C - mu
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    u1 = vt[0]
    s = X @ u1
    jawA = C[s >= 0]
    jawB = C[s < 0]

    # Fallback if one jaw too small
    if jawA.shape[0] < min_pts_per_jaw or jawB.shape[0] < min_pts_per_jaw:
        rng = np.random.default_rng(0)
        idx = rng.choice(C.shape[0], size=min(512, C.shape[0]), replace=False)
        Cs = C[idx]
        d2 = np.sum((Cs[:, None, :] - Cs[None, :, :]) ** 2, axis=-1)
        i, j = np.unravel_index(np.argmax(d2), d2.shape)
        c1, c2 = Cs[i], Cs[j]
        g = c1 - c2
        g = g / (np.linalg.norm(g) + 1e-9)
        mid = 0.5 * (c1 + c2)
        s2 = (C - mid) @ g
        jawA = C[s2 >= 0]
        jawB = C[s2 < 0]

    meta = {
        "contact_threshold": float(thr),
        "contact_points": int(C.shape[0]),
        "jawA": int(jawA.shape[0]),
        "jawB": int(jawB.shape[0]),
        "status": "ok",
    }
    return C, jawA, jawB, meta

def make_synthetic_scene(n_obj=2500, n_hand=2500, seed=3):
    rng = np.random.default_rng(seed)
    obj_center = np.array([0.0, 0.0, 0.04])
    box = np.array([0.08, 0.06, 0.06])
    obj = rng.uniform(-0.5, 0.5, size=(n_obj, 3)) * box + obj_center

    def finger(mean, radii, n):
        pts = rng.normal(size=(n, 3))
        pts = pts / (np.linalg.norm(pts, axis=1, keepdims=True) + 1e-9)
        pts = pts * radii
        pts += rng.normal(scale=0.003, size=pts.shape)
        return pts + mean

    f1 = finger(mean=np.array([0.02, 0.045, 0.04]), radii=np.array([0.018, 0.010, 0.012]), n=n_hand // 2)
    f2 = finger(mean=np.array([0.02, -0.045, 0.04]), radii=np.array([0.018, 0.010, 0.012]), n=n_hand // 2)
    palm = rng.uniform(-1, 1, size=(n_hand // 5, 3)) * np.array([0.10, 0.10, 0.04]) + np.array([-0.05, 0.0, 0.03])
    hand = np.concatenate([f1, f2, palm], axis=0)
    return obj, hand

def scatter3(ax, pts, s=1, alpha=0.7):
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=s, alpha=alpha)

def vis_and_save(obj, hand, C, jawA, jawB, out_dir: Path, prefix: str, tau: float):
    out_dir.mkdir(parents=True, exist_ok=True)

    def _plot(title, path, show_contact=False, show_jaws=False):
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection="3d")
        # Default colors only (no explicit color setting)
        scatter3(ax, obj, s=1, alpha=0.35)
        scatter3(ax, hand, s=1, alpha=0.18)
        if show_contact and C is not None and C.shape[0] > 0:
            scatter3(ax, C, s=6, alpha=0.9)
        if show_jaws and jawA is not None and jawB is not None:
            scatter3(ax, jawA, s=10, alpha=0.95)
            scatter3(ax, jawB, s=10, alpha=0.95)
        ax.set_title(title)
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
        ax.view_init(elev=18, azim=35)
        plt.tight_layout()
        plt.savefig(path, dpi=180)
        plt.close(fig)

    _plot("Raw: object + full hand", out_dir / f"{prefix}_01_raw.png")
    _plot(f"Contact shell: d<=tau (tau={tau:.4f})", out_dir / f"{prefix}_02_contact_shell.png", show_contact=True)
    _plot("Split contact shell into 2 jaws (PCA axis)", out_dir / f"{prefix}_03_two_jaws.png", show_jaws=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default="gripper_vis_out")
    ap.add_argument("--pcd_npy", type=str, default="", help="Optional: path to pcd.npy (N,7)=[xyz rgb label], label 1=obj, 2=hand")
    ap.add_argument("--tau", type=str, default="quantile:0.10", help='e.g. "quantile:0.10" or "0.01" (meters)')
    ap.add_argument("--min_pts_per_jaw", type=int, default=80)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)

    if args.pcd_npy:
        arr = np.load(args.pcd_npy)
        xyz = arr[:, 0:3]
        label = arr[:, 6].astype(np.int64)
        obj = xyz[label == 1]
        hand = xyz[label == 2]
        if obj.shape[0] == 0 or hand.shape[0] == 0:
            raise ValueError("pcd_npy must contain label 1 (object) and label 2 (hand).")
    else:
        obj, hand = make_synthetic_scene()

    C, jawA, jawB, meta = segment_hand_as_gripper(hand, obj, tau=args.tau, min_pts_per_jaw=args.min_pts_per_jaw)
    print("meta:", meta)

    vis_and_save(obj, hand, C, jawA, jawB, out_dir, prefix="demo", tau=meta.get("contact_threshold", 0.0))
    print("Saved to:", out_dir.resolve())

if __name__ == "__main__":
    main()
