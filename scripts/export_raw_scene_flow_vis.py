#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path

import numpy as np


FLOW_COLORS = np.array(
    [
        [255, 230, 40],
        [255, 150, 30],
        [255, 55, 35],
    ],
    dtype=np.uint8,
)


def to_u8_rgb(rgb):
    rgb = np.asarray(rgb)
    if rgb.size == 0:
        return rgb.astype(np.uint8)
    if float(np.nanmax(rgb)) <= 1.5:
        rgb = rgb * 255.0
    return np.clip(rgb, 0, 255).astype(np.uint8)


def load_meta(cache_root, split, idx):
    meta_path = os.path.join(cache_root, "metadata.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)[split]
    if idx < 0 or idx >= len(metadata):
        raise IndexError(f"idx={idx} out of range for split={split}, n={len(metadata)}")
    return metadata[idx]


def resolve_raw_dir(raw_root, meta):
    if "source" not in meta or "source_id" not in meta:
        raise KeyError(f"metadata lacks source/source_id: {meta}")
    return os.path.join(raw_root, meta["source"], "data", str(meta["source_id"]))


def load_raw_scene_and_flow(raw_dir):
    pcd_path = os.path.join(raw_dir, "pcd.npy")
    traj_path = os.path.join(raw_dir, "kpst_traj.npy")
    if not os.path.exists(pcd_path):
        raise FileNotFoundError(pcd_path)
    if not os.path.exists(traj_path):
        raise FileNotFoundError(traj_path)

    pcd = np.load(pcd_path).astype(np.float32)
    traj = np.load(traj_path).astype(np.float32)
    if pcd.ndim != 2 or pcd.shape[1] < 6:
        raise ValueError(f"pcd.npy must be (N, >=6), got {pcd.shape}")
    if traj.ndim != 3 or traj.shape[-1] != 3:
        raise ValueError(f"kpst_traj.npy must be (Q, T, 3), got {traj.shape}")
    return pcd, traj, pcd_path, traj_path


def choose_scene_points(xyz, rgb, max_points):
    if max_points is None or max_points <= 0 or len(xyz) <= max_points:
        return xyz, rgb
    idx = np.linspace(0, len(xyz) - 1, max_points, dtype=np.int64)
    return xyz[idx], rgb[idx]


def choose_flow_trajs(traj, max_flow):
    if max_flow is None or max_flow <= 0 or traj.shape[0] <= max_flow:
        return traj
    displacement = np.linalg.norm(traj[:, -1] - traj[:, 0], axis=-1)
    idx = np.argsort(displacement)[-max_flow:]
    return traj[idx]


def segment_frame(p0, p1):
    axis = p1 - p0
    length = float(np.linalg.norm(axis))
    if length < 1e-8:
        return None
    axis = axis / length
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    if abs(float(np.dot(axis, ref))) > 0.92:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    u = np.cross(axis, ref)
    u = u / max(float(np.linalg.norm(u)), 1e-8)
    v = np.cross(axis, u)
    return u.astype(np.float32), v.astype(np.float32)


def add_tube(vertices, colors, faces, p0, p1, c0, c1, radius, sides):
    frame = segment_frame(p0, p1)
    if frame is None:
        return
    u, v = frame
    base = len(vertices)
    for end_idx, (p, color) in enumerate(((p0, c0), (p1, c1))):
        for i in range(sides):
            theta = 2.0 * np.pi * i / sides
            offset = radius * (np.cos(theta) * u + np.sin(theta) * v)
            vertices.append(p + offset)
            colors.append(color)
    for i in range(sides):
        j = (i + 1) % sides
        faces.append((base + i, base + j, base + sides + j))
        faces.append((base + i, base + sides + j, base + sides + i))


def make_flow_tubes(traj, radius, sides):
    vertices = []
    colors = []
    faces = []
    traj = np.asarray(traj, dtype=np.float32)
    t_count = traj.shape[1]
    for one in traj:
        for t in range(t_count - 1):
            alpha0 = t / max(t_count - 1, 1)
            alpha1 = (t + 1) / max(t_count - 1, 1)
            c0 = FLOW_COLORS[min(int(alpha0 * (len(FLOW_COLORS) - 1)), len(FLOW_COLORS) - 1)]
            c1 = FLOW_COLORS[min(int(alpha1 * (len(FLOW_COLORS) - 1)), len(FLOW_COLORS) - 1)]
            add_tube(vertices, colors, faces, one[t], one[t + 1], c0, c1, radius, sides)
    if not vertices:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.uint8),
            np.zeros((0, 3), dtype=np.int64),
        )
    return (
        np.asarray(vertices, dtype=np.float32),
        np.asarray(colors, dtype=np.uint8),
        np.asarray(faces, dtype=np.int64),
    )


def write_scene_flow_ply(path, scene_xyz, scene_rgb, flow_xyz, flow_rgb, flow_faces):
    scene_xyz = np.asarray(scene_xyz, dtype=np.float32)
    scene_rgb = to_u8_rgb(scene_rgb)
    flow_xyz = np.asarray(flow_xyz, dtype=np.float32)
    flow_rgb = to_u8_rgb(flow_rgb)
    flow_faces = np.asarray(flow_faces, dtype=np.int64)

    xyz = np.concatenate([scene_xyz, flow_xyz], axis=0)
    rgb = np.concatenate([scene_rgb, flow_rgb], axis=0)
    faces = flow_faces + len(scene_xyz)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(xyz)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write(f"element face {len(faces)}\n")
        f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")
        for p, c in zip(xyz, rgb):
            f.write(
                f"{p[0]:.7f} {p[1]:.7f} {p[2]:.7f} "
                f"{int(c[0])} {int(c[1])} {int(c[2])}\n"
            )
        for face in faces:
            f.write(f"3 {int(face[0])} {int(face[1])} {int(face[2])}\n")
    os.replace(tmp_path, path)


def main():
    parser = argparse.ArgumentParser(
        "Export one readable raw scene point cloud + GT point-flow PLY."
    )
    parser.add_argument("--cache_root", default="/mnt/luye/postprocess_GT")
    parser.add_argument("--raw_root", default="/mnt/process_data_GT")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--idx", type=int, default=0)
    parser.add_argument("--raw_dir", default=None,
                        help="Direct raw sample dir containing pcd.npy and kpst_traj.npy.")
    parser.add_argument("--out", default=None,
                        help="Output .ply path. Defaults to results/raw_scene_flow_vis/<split>_<idx>.ply")
    parser.add_argument("--max_scene_points", type=int, default=0,
                        help="0 keeps all raw scene points.")
    parser.add_argument("--max_flow", type=int, default=256,
                        help="Keep top-K moving trajectories. 0 keeps all trajectories.")
    parser.add_argument("--flow_radius", type=float, default=0.006)
    parser.add_argument("--tube_sides", type=int, default=8)
    args = parser.parse_args()

    meta = None
    if args.raw_dir:
        raw_dir = args.raw_dir
    else:
        meta = load_meta(args.cache_root, args.split, args.idx)
        raw_dir = resolve_raw_dir(args.raw_root, meta)

    pcd, traj, pcd_path, traj_path = load_raw_scene_and_flow(raw_dir)
    scene_xyz, scene_rgb = choose_scene_points(pcd[:, :3], pcd[:, 3:6], args.max_scene_points)
    kept_traj = choose_flow_trajs(traj, args.max_flow)
    flow_xyz, flow_rgb, flow_faces = make_flow_tubes(
        kept_traj, radius=args.flow_radius, sides=args.tube_sides
    )

    if args.out:
        out_path = Path(args.out)
    else:
        out_path = Path("results/raw_scene_flow_vis") / f"{args.split}_{args.idx:06d}_scene_flow.ply"
    write_scene_flow_ply(out_path, scene_xyz, scene_rgb, flow_xyz, flow_rgb, flow_faces)

    print(f"saved: {out_path}")
    print(f"raw scene: {pcd_path} shape={pcd.shape}")
    print(f"raw flow : {traj_path} shape={traj.shape}, exported={kept_traj.shape}")
    if meta is not None:
        print(f"sample: split={args.split} idx={args.idx} source={meta['source']} source_id={meta['source_id']}")


if __name__ == "__main__":
    main()
