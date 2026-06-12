import argparse
import json
import os
import pickle
import sys
import shutil

import matplotlib

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


VIEWS = {
    "front": (15, -70),
    "side": (15, 20),
    "top": (90, -90),
}


def _load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _equal_axes(ax, xyz):
    center = xyz.mean(axis=0)
    span = float(np.max(xyz.max(axis=0) - xyz.min(axis=0)))
    span = max(span, 1e-3)
    half = span * 0.55
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)


def _sample_indices(n, max_n, seed=0):
    if n <= max_n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return rng.choice(n, size=max_n, replace=False)


def _focus_points(xyz, traj, margin_ratio=0.45):
    cloud_min = xyz.min(axis=0)
    cloud_max = xyz.max(axis=0)
    tr_min = traj.reshape(-1, 3).min(axis=0)
    tr_max = traj.reshape(-1, 3).max(axis=0)
    tr_span = np.maximum(tr_max - tr_min, 1e-3)
    cloud_span = np.maximum(cloud_max - cloud_min, 1e-3)
    margin = np.maximum(tr_span * margin_ratio, cloud_span * 0.08)
    lo = tr_min - margin
    hi = tr_max + margin
    mask = np.all((xyz >= lo) & (xyz <= hi), axis=1)
    if mask.sum() < min(len(xyz), 600):
        center = traj.reshape(-1, 3).mean(axis=0)
        dist = np.linalg.norm(xyz - center, axis=1)
        keep = np.argsort(dist)[: min(len(xyz), 2500)]
        mask = np.zeros(len(xyz), dtype=bool)
        mask[keep] = True
    return mask


def _brighten_rgb(rgb):
    rgb = np.clip(rgb, 0.0, 1.0)
    return np.clip(np.sqrt(rgb) * 1.12, 0.0, 1.0)


def _metadata_from_result(result):
    if "metadata" in result:
        return result["metadata"]
    desc = str(result.get("description", ""))
    parts = desc.split()
    if len(parts) >= 3 and parts[0] in {"train", "val", "test"} and parts[1] == "sample":
        split, idx = parts[0], int(parts[2])
        cache_root = "/root/ljx/unified_flow/full_bg"
        traj_path = os.path.join(cache_root, f"kpst_hoi4d_{split}_traj.pkl")
        if os.path.exists(traj_path):
            with open(traj_path, "rb") as f:
                traj_cache = pickle.load(f)
            return traj_cache["metadata"][idx]
    return None


def save_rgb_reference(result, out_dir, raw_root="/public/datasets_yl/HOI4D"):
    meta = _metadata_from_result(result)
    if not meta:
        return None
    index = "_".join(str(meta["index"]).split(" "))
    img = int(meta["img"])
    candidates = [
        os.path.join(raw_root, index, "align_rgb", f"{img:05d}.jpg"),
        os.path.join(raw_root, index, "align_rgb", f"{img:05d}.png"),
        os.path.join(raw_root, index, f"rgb_{img}.png"),
        os.path.join(raw_root, index, f"rgb_{img:06d}.png"),
    ]
    for src in candidates:
        if os.path.exists(src):
            os.makedirs(out_dir, exist_ok=True)
            dst = os.path.join(out_dir, "rgb_reference" + os.path.splitext(src)[1])
            shutil.copyfile(src, dst)
            meta_path = os.path.join(out_dir, "sample_metadata.json")
            with open(meta_path, "w") as f:
                json.dump(meta, f, indent=2)
            return dst
    return None


def render_rgb_projection(result, out_path, max_points=20000):
    pcd = np.asarray(result["pcd"])
    xyz = pcd[:, :3]
    rgb = _brighten_rgb(pcd[:, 3:6])
    idx = _sample_indices(len(xyz), max_points)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=180, facecolor="#0b1020")
    projections = [("XY", 0, 1), ("XZ", 0, 2), ("YZ", 1, 2)]
    for ax, (name, a, b) in zip(axes, projections):
        ax.set_facecolor("#0b1020")
        ax.scatter(xyz[idx, a], xyz[idx, b], c=rgb[idx], s=2.0, alpha=0.9, linewidths=0)
        ax.set_title(name, color="white", fontsize=11)
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.tight_layout(pad=0.6)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.03, facecolor=fig.get_facecolor())
    plt.close(fig)


def render_one(result, out_path, traj_idx=None, max_points=12000, max_traj=160, view="front", focus=True):
    pcd = np.asarray(result["pcd"])
    traj = np.asarray(result["traj_prediction"])

    if pcd.shape[1] < 6:
        raise ValueError(f"pcd must be (N,6), got {pcd.shape}")
    if traj.ndim != 4 or traj.shape[-1] != 3:
        raise ValueError(f"traj_prediction must be (M,Q,T,3), got {traj.shape}")

    if traj_idx is None:
        traj_idx = int(result.get("min_ade_idx", 0))
    traj_idx = max(0, min(int(traj_idx), traj.shape[0] - 1))

    xyz = pcd[:, :3]
    rgb = np.clip(pcd[:, 3:6], 0.0, 1.0)
    pidx = _sample_indices(len(xyz), max_points)

    one_traj = traj[traj_idx]
    qidx = _sample_indices(one_traj.shape[0], max_traj)
    one_traj = one_traj[qidx]

    if focus:
        mask = _focus_points(xyz, one_traj)
    else:
        mask = np.ones(len(xyz), dtype=bool)
    focus_idx = np.where(mask)[0]
    pidx = focus_idx[_sample_indices(len(focus_idx), max_points)]

    fig = plt.figure(figsize=(10, 8), dpi=190, facecolor="#0b1020")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("#0b1020")
    ax.scatter(
        xyz[pidx, 0],
        xyz[pidx, 1],
        xyz[pidx, 2],
        c=_brighten_rgb(rgb[pidx]),
        s=2.0,
        alpha=0.82,
        linewidths=0,
    )

    for tr in one_traj:
        ax.plot(tr[:, 0], tr[:, 1], tr[:, 2], color="#22c55e", linewidth=1.8, alpha=0.9)
        ax.scatter(tr[0, 0], tr[0, 1], tr[0, 2], color="#38bdf8", s=18, alpha=1.0)
        ax.scatter(tr[-1, 0], tr[-1, 1], tr[-1, 2], color="#f43f5e", s=18, alpha=1.0)

    if "traj_target" in result:
        target = np.asarray(result["traj_target"])
        if target.ndim == 3 and target.shape[-1] == 3:
            tidx = qidx[qidx < target.shape[0]]
            for tr in target[tidx[: max_traj // 2]]:
                ax.plot(tr[:, 0], tr[:, 1], tr[:, 2], color="#fbbf24", linewidth=1.0, alpha=0.6)

    elev, azim = VIEWS.get(view, VIEWS["front"])
    ax.view_init(elev=elev, azim=azim)
    _equal_axes(ax, np.concatenate([xyz[pidx], one_traj.reshape(-1, 3)], axis=0))
    ax.set_axis_off()
    ax.set_title(
        f"KPST inference | sample M={traj_idx} | "
        f"traj_prediction={tuple(traj.shape)} | shown Q={len(one_traj)}",
        fontsize=10,
        color="white",
    )

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.tight_layout(pad=0)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.04, facecolor=fig.get_facecolor())
    plt.close(fig)


def render_projection_panel(result, out_path, traj_idx=None, max_points=12000, max_traj=220, focus=True):
    pcd = np.asarray(result["pcd"])
    traj = np.asarray(result["traj_prediction"])
    if traj_idx is None:
        traj_idx = int(result.get("min_ade_idx", 0))
    one_traj = traj[traj_idx]
    qidx = _sample_indices(one_traj.shape[0], max_traj)
    one_traj = one_traj[qidx]
    xyz = pcd[:, :3]
    rgb = _brighten_rgb(pcd[:, 3:6])
    mask = _focus_points(xyz, one_traj) if focus else np.ones(len(xyz), dtype=bool)
    focus_idx = np.where(mask)[0]
    pidx = focus_idx[_sample_indices(len(focus_idx), max_points)]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), dpi=190, facecolor="#0b1020")
    projections = [("XY top", 0, 1), ("XZ front", 0, 2), ("YZ side", 1, 2)]
    for ax, (name, a, b) in zip(axes, projections):
        ax.set_facecolor("#0b1020")
        ax.scatter(xyz[pidx, a], xyz[pidx, b], c=rgb[pidx], s=2.2, alpha=0.82, linewidths=0)
        for tr in one_traj:
            ax.plot(tr[:, a], tr[:, b], color="#22c55e", linewidth=1.35, alpha=0.92)
            ax.scatter(tr[0, a], tr[0, b], color="#38bdf8", s=12)
            ax.scatter(tr[-1, a], tr[-1, b], color="#f43f5e", s=12)
        if "traj_target" in result:
            target = np.asarray(result["traj_target"])
            tidx = qidx[qidx < target.shape[0]]
            for tr in target[tidx[: max_traj // 2]]:
                ax.plot(tr[:, a], tr[:, b], color="#fbbf24", linewidth=0.85, alpha=0.55)
        ax.set_title(name, color="white", fontsize=11)
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.tight_layout(pad=0.6)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.03, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser("Render KPST robot_exec.pkl to PNG without Open3D window")
    parser.add_argument("-r", "--result_path", default="results/vis_kpst_sample/robot_exec.pkl")
    parser.add_argument("--out_dir", default="results/vis_kpst_sample/render")
    parser.add_argument("--traj_idx", type=int, default=None)
    parser.add_argument("--max_points", type=int, default=12000)
    parser.add_argument("--max_traj", type=int, default=160)
    parser.add_argument("--raw_root", default="/public/datasets_yl/HOI4D")
    parser.add_argument("--no_focus", action="store_true")
    args = parser.parse_args()

    result = _load_pickle(args.result_path)
    for view in VIEWS:
        out_path = os.path.join(args.out_dir, f"kpst_{view}_focus.png")
        render_one(
            result,
            out_path=out_path,
            traj_idx=args.traj_idx,
            max_points=args.max_points,
            max_traj=args.max_traj,
            view=view,
            focus=not args.no_focus,
        )
        print(f"saved: {out_path}")
    proj_path = os.path.join(args.out_dir, "kpst_projection_panel.png")
    render_projection_panel(
        result,
        out_path=proj_path,
        traj_idx=args.traj_idx,
        max_points=args.max_points,
        max_traj=max(args.max_traj, 220),
        focus=not args.no_focus,
    )
    print(f"saved: {proj_path}")

    rgb_proj = os.path.join(args.out_dir, "pcd_rgb_projection.png")
    render_rgb_projection(result, rgb_proj)
    print(f"saved: {rgb_proj}")

    rgb_ref = save_rgb_reference(result, args.out_dir, raw_root=args.raw_root)
    if rgb_ref is None:
        print("raw RGB reference not found; saved pcd_rgb_projection.png instead")
    else:
        print(f"saved: {rgb_ref}")


if __name__ == "__main__":
    main()
