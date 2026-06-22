#!/usr/bin/env python3
import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np


DATASETS = {
    "full_bg": "/root/ljx/unified_flow/full_bg",
    "postprocess_GT": "/mnt/luye/postprocess_GT",
}

LABEL_COLORS = {
    0: (150, 150, 150),
    1: (40, 220, 80),
    2: (70, 130, 255),
    3: (240, 180, 40),
}

LABEL_NAMES = {
    0: "background",
    1: "target",
    2: "tool_or_hand",
    3: "other_object",
}


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def to_u8_rgb(rgb):
    rgb = np.asarray(rgb)
    if rgb.size == 0:
        return rgb.astype(np.uint8)
    if float(np.nanmax(rgb)) <= 1.5:
        rgb = rgb * 255.0
    return np.clip(rgb, 0, 255).astype(np.uint8)


def label_rgb(labels):
    labels = np.asarray(labels).reshape(-1).astype(np.int64)
    colors = np.empty((labels.shape[0], 3), dtype=np.uint8)
    for i, label in enumerate(labels):
        colors[i] = LABEL_COLORS.get(int(label), (255, 255, 255))
    return colors


def write_ply_points(path, xyz, rgb):
    xyz = np.asarray(xyz, dtype=np.float32)
    rgb = to_u8_rgb(rgb)
    with open(path, "w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(xyz)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for p, c in zip(xyz, rgb):
            f.write(f"{p[0]:.7f} {p[1]:.7f} {p[2]:.7f} {int(c[0])} {int(c[1])} {int(c[2])}\n")


def write_obj_points(path, xyz, rgb):
    xyz = np.asarray(xyz, dtype=np.float32)
    rgb = to_u8_rgb(rgb).astype(np.float32) / 255.0
    with open(path, "w", encoding="utf-8") as f:
        for p, c in zip(xyz, rgb):
            f.write(f"v {p[0]:.7f} {p[1]:.7f} {p[2]:.7f} {c[0]:.6f} {c[1]:.6f} {c[2]:.6f}\n")


def write_ply_vertices_edges(path, xyz, rgb, edges):
    xyz = np.asarray(xyz, dtype=np.float32)
    rgb = to_u8_rgb(rgb)
    edges = np.asarray(edges, dtype=np.int64)
    with open(path, "w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(xyz)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write(f"element edge {len(edges)}\n")
        f.write("property int vertex1\nproperty int vertex2\n")
        f.write("end_header\n")
        for p, c in zip(xyz, rgb):
            f.write(f"{p[0]:.7f} {p[1]:.7f} {p[2]:.7f} {int(c[0])} {int(c[1])} {int(c[2])}\n")
        for e0, e1 in edges:
            f.write(f"{int(e0)} {int(e1)}\n")


def write_obj_vertices_edges(path, xyz, rgb, edges):
    xyz = np.asarray(xyz, dtype=np.float32)
    rgb = to_u8_rgb(rgb).astype(np.float32) / 255.0
    edges = np.asarray(edges, dtype=np.int64)
    with open(path, "w", encoding="utf-8") as f:
        for p, c in zip(xyz, rgb):
            f.write(f"v {p[0]:.7f} {p[1]:.7f} {p[2]:.7f} {c[0]:.6f} {c[1]:.6f} {c[2]:.6f}\n")
        for e0, e1 in edges:
            f.write(f"l {int(e0) + 1} {int(e1) + 1}\n")


def make_traj_mesh(traj, max_traj):
    traj = np.asarray(traj, dtype=np.float32)
    if traj.ndim != 3 or traj.shape[-1] != 3:
        raise ValueError(f"trajectory must be (Q,T,3), got {traj.shape}")
    q, t, _ = traj.shape
    if max_traj is not None and q > max_traj:
        idx = np.linspace(0, q - 1, max_traj, dtype=np.int64)
        traj = traj[idx]
        q = traj.shape[0]

    vertices = traj.reshape(q * t, 3)
    colors = np.zeros((q * t, 3), dtype=np.uint8)
    time_colors = np.array([
        [255, 40, 40],
        [255, 150, 40],
        [255, 230, 40],
        [60, 220, 80],
        [40, 160, 255],
    ], dtype=np.uint8)
    for qi in range(q):
        for ti in range(t):
            colors[qi * t + ti] = time_colors[min(ti, len(time_colors) - 1)]

    edges = []
    for qi in range(q):
        base = qi * t
        for ti in range(t - 1):
            edges.append((base + ti, base + ti + 1))
    return vertices, colors, np.asarray(edges, dtype=np.int64), q


def make_flow_mesh(traj, max_traj):
    traj = np.asarray(traj, dtype=np.float32)
    if traj.ndim != 3 or traj.shape[-1] != 3:
        raise ValueError(f"trajectory must be (Q,T,3), got {traj.shape}")

    displacement = np.linalg.norm(traj[:, -1, :] - traj[:, 0, :], axis=-1)
    if max_traj is not None and traj.shape[0] > max_traj:
        idx = np.argsort(displacement)[-max_traj:]
        traj = traj[idx]
        displacement = displacement[idx]

    q, t, _ = traj.shape
    vertices = traj.reshape(q * t, 3)
    colors = np.zeros((q * t, 3), dtype=np.uint8)
    for qi in range(q):
        for ti in range(t):
            alpha = ti / max(t - 1, 1)
            colors[qi * t + ti] = np.array([
                int(255 * (1.0 - alpha)),
                int(60 + 180 * alpha),
                40,
            ], dtype=np.uint8)

    edges = []
    for qi in range(q):
        base = qi * t
        for ti in range(t - 1):
            edges.append((base + ti, base + ti + 1))
    return vertices, colors, np.asarray(edges, dtype=np.int64), q


def write_mask(path, scene, mask, color):
    scene = np.asarray(scene, dtype=np.float32)
    mask = np.asarray(mask).reshape(-1)
    xyz = scene[mask, :3]
    rgb = np.tile(np.asarray(color, dtype=np.uint8), (len(xyz), 1))
    write_ply_points(path, xyz, rgb)


def write_mask_obj(path, scene, mask, color):
    scene = np.asarray(scene, dtype=np.float32)
    mask = np.asarray(mask).reshape(-1)
    xyz = scene[mask, :3]
    rgb = np.tile(np.asarray(color, dtype=np.uint8), (len(xyz), 1))
    write_obj_points(path, xyz, rgb)


def load_metadata(root, split):
    with open(os.path.join(root, "metadata.json"), "r", encoding="utf-8") as f:
        return json.load(f)[split]


def resolve_scene_and_traj(root, split, idx, traj_cache=None, data_cache=None):
    if traj_cache is None:
        traj_cache = load_pickle(os.path.join(root, f"kpst_hoi4d_{split}_traj.pkl"))
    metadata = traj_cache.get("metadata")
    if metadata is None:
        metadata = load_metadata(root, split)
    meta = metadata[idx]

    raw_dir = os.path.join(root, "data", str(meta["id"]))
    raw_scene_fp = os.path.join(raw_dir, "pcd.npy")
    raw_traj_fp = os.path.join(raw_dir, "kpst_traj.npy")
    raw_part_fp = os.path.join(raw_dir, "kpst_part_id.npy")

    if os.path.exists(raw_scene_fp) and os.path.exists(raw_traj_fp):
        scene = np.load(raw_scene_fp).astype(np.float32)
        traj = np.load(raw_traj_fp).astype(np.float32)
        part = np.load(raw_part_fp).reshape(-1) if os.path.exists(raw_part_fp) else None
        source_kind = "raw_full_scene"
    else:
        if data_cache is None:
            data_cache = load_pickle(os.path.join(root, f"kpst_hoi4d_{split}_data_unit_0.8_0.02_4096.pkl"))
        scene = np.asarray(data_cache[idx], dtype=np.float32)
        traj = np.asarray(traj_cache["dtraj"][idx], dtype=np.float32)
        part = np.asarray(traj_cache["part"][idx]).reshape(-1) if "part" in traj_cache else None
        source_kind = "cache_cropped_4096"

    return scene, traj, part, meta, source_kind


def choose_indices(n, count):
    if count >= n:
        return list(range(n))
    return np.linspace(0, n - 1, count, dtype=np.int64).tolist()


def export_one(dataset_name, root, split, idx, out_dir, max_traj):
    traj_cache = load_pickle(os.path.join(root, f"kpst_hoi4d_{split}_traj.pkl"))
    data_cache = None
    if not os.path.isdir(os.path.join(root, "data")):
        data_cache = load_pickle(os.path.join(root, f"kpst_hoi4d_{split}_data_unit_0.8_0.02_4096.pkl"))
    scene, traj, part, meta, source_kind = resolve_scene_and_traj(
        root, split, idx, traj_cache=traj_cache, data_cache=data_cache)

    sample_dir = out_dir / dataset_name / split / f"{idx:06d}"
    sample_dir.mkdir(parents=True, exist_ok=True)

    scene_xyz = scene[:, :3]
    scene_rgb = scene[:, 3:6]
    scene_label = scene[:, 6]

    flow_xyz, flow_rgb, flow_edges, kept_traj = make_flow_mesh(traj, max_traj=max_traj)

    target_mask = np.isclose(scene_label, 1)
    tool_mask = np.isclose(scene_label, 2)
    other_mask = scene_label > 2.5

    write_ply_points(sample_dir / "full_scene_rgb.ply", scene_xyz, scene_rgb)
    write_ply_points(sample_dir / "full_scene_label_color.ply", scene_xyz, label_rgb(scene_label))
    write_mask(sample_dir / "target_mask_label1.ply", scene, target_mask, LABEL_COLORS[1])
    write_mask(sample_dir / "tool_or_hand_mask_label2.ply", scene, tool_mask, LABEL_COLORS[2])
    write_mask(sample_dir / "other_object_mask_label3plus.ply", scene, other_mask, LABEL_COLORS[3])
    write_ply_vertices_edges(sample_dir / "gt_point_flow_top_motion.ply", flow_xyz, flow_rgb, flow_edges)

    write_obj_points(sample_dir / "full_scene_rgb.obj", scene_xyz, scene_rgb)
    write_obj_points(sample_dir / "full_scene_label_color.obj", scene_xyz, label_rgb(scene_label))
    write_mask_obj(sample_dir / "target_mask_label1.obj", scene, target_mask, LABEL_COLORS[1])
    write_mask_obj(sample_dir / "tool_or_hand_mask_label2.obj", scene, tool_mask, LABEL_COLORS[2])
    write_mask_obj(sample_dir / "other_object_mask_label3plus.obj", scene, other_mask, LABEL_COLORS[3])
    write_obj_vertices_edges(sample_dir / "gt_point_flow_top_motion.obj", flow_xyz, flow_rgb, flow_edges)

    overlay_scene_rgb = np.tile(np.array([[120, 120, 120]], dtype=np.uint8), (len(scene_xyz), 1))
    overlay_scene_rgb[target_mask] = LABEL_COLORS[1]
    overlay_scene_rgb[tool_mask] = LABEL_COLORS[2]
    overlay_scene_rgb[other_mask] = LABEL_COLORS[3]
    overlay_xyz = np.concatenate([scene_xyz, flow_xyz], axis=0)
    overlay_rgb = np.concatenate([overlay_scene_rgb, flow_rgb], axis=0)
    overlay_edges = flow_edges + len(scene_xyz)
    write_ply_vertices_edges(sample_dir / "overlay_scene_masks_flow.ply", overlay_xyz, overlay_rgb, overlay_edges)
    write_obj_vertices_edges(sample_dir / "overlay_scene_masks_flow.obj", overlay_xyz, overlay_rgb, overlay_edges)

    info = {
        "dataset": dataset_name,
        "root": root,
        "split": split,
        "cache_index": int(idx),
        "source_kind": source_kind,
        "metadata": meta,
        "label_semantics": LABEL_NAMES,
        "scene_shape": list(scene.shape),
        "gt_traj_shape": list(traj.shape),
        "gt_part_shape": list(part.shape) if part is not None else None,
        "point_counts": {
            "all_scene": int(len(scene)),
            "background_label0": int(np.sum(np.isclose(scene_label, 0))),
            "target_label1": int(np.sum(target_mask)),
            "tool_or_hand_label2": int(np.sum(tool_mask)),
            "other_label3plus": int(np.sum(other_mask)),
        },
        "exported_traj_count": int(kept_traj),
        "files": [
            "full_scene_rgb.ply",
            "full_scene_label_color.ply",
            "target_mask_label1.ply",
            "tool_or_hand_mask_label2.ply",
            "other_object_mask_label3plus.ply",
            "gt_point_flow_top_motion.ply",
            "overlay_scene_masks_flow.ply",
            "full_scene_rgb.obj",
            "full_scene_label_color.obj",
            "target_mask_label1.obj",
            "tool_or_hand_mask_label2.obj",
            "other_object_mask_label3plus.obj",
            "gt_point_flow_top_motion.obj",
            "overlay_scene_masks_flow.obj",
        ],
    }
    with open(sample_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    return info


def main():
    parser = argparse.ArgumentParser("Export cached KPST scenes and GT trajectories to PLY")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--out_dir", default="results/gt_sample_vis")
    parser.add_argument("--samples_per_dataset", type=int, default=3)
    parser.add_argument("--max_traj", type=int, default=256)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    all_infos = []
    for dataset_name, root in DATASETS.items():
        traj_cache = load_pickle(os.path.join(root, f"kpst_hoi4d_{args.split}_traj.pkl"))
        n = len(traj_cache["dtraj"])
        for idx in choose_indices(n, args.samples_per_dataset):
            info = export_one(dataset_name, root, args.split, idx, out_dir, args.max_traj)
            all_infos.append(info)
            print(f"[export] {dataset_name}/{args.split}/{idx:06d}: "
                  f"scene={info['scene_shape']} gt={info['gt_traj_shape']} -> "
                  f"{out_dir / dataset_name / args.split / f'{idx:06d}'}")

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "index.json", "w", encoding="utf-8") as f:
        json.dump(all_infos, f, ensure_ascii=False, indent=2)
    print(f"[export] index: {out_dir / 'index.json'}")


if __name__ == "__main__":
    main()
