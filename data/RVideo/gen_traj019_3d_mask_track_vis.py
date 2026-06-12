#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from PIL import Image

# Reuse the same pipeline components as label_gen_demo_dino_modified.py
_THIS = Path(__file__).resolve()
_ROOT = _THIS.parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "data" / "RVideo") not in sys.path:
    sys.path.insert(0, str(_ROOT / "data" / "RVideo"))

from label_gen_demo_dino_modified import (
    EgoHOIAnalysts,
    get_intrinsic_parameter,
    get_camera,
    sample_kps_two_masks,
)


def make_traj_spheres_from_points(points_xyz: np.ndarray, radius=0.001, color=(1.0, 0.60, 0.10)):
    if points_xyz is None or len(points_xyz) == 0:
        return None
    pts = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
    mesh_all = o3d.geometry.TriangleMesh()
    col = np.asarray(color, dtype=np.float64)
    for p in pts:
        s = o3d.geometry.TriangleMesh.create_sphere(radius=float(radius))
        s.translate(p)
        s.paint_uniform_color(col)
        mesh_all += s
    mesh_all.compute_vertex_normals()
    return mesh_all


def make_lineset_last_segment_gradient_with_filtered_starts(
    trajs: np.ndarray,
    eps: float = 1e-12,
    max_step: float = 0.08,
    filter_reverse: bool = True,
    reverse_cos_thr: float = 0.96,
    c0=(1.0, 0.92, 0.18),
    c1=(1.0, 0.60, 0.10),
    filtered_start_radius: float = 0.001,
    filtered_start_color=(1.0, 0.60, 0.10),
):
    if trajs is None or len(trajs) == 0:
        return None, None
    trajs = np.asarray(trajs, dtype=np.float64)
    k_n, t_n, c_n = trajs.shape
    if t_n < 2 or c_n != 3:
        return None, None

    points = trajs.reshape(-1, 3)
    lines, colors = [], []
    filtered_pts = []
    c0 = np.asarray(c0, dtype=np.float64)
    c1 = np.asarray(c1, dtype=np.float64)
    denom = max(1, t_n - 2)

    for k in range(k_n):
        v_main = trajs[k, -1] - trajs[k, 0]
        n_main = float(np.linalg.norm(v_main))
        v_main_valid = (n_main >= eps)
        base = k * t_n

        for t in range(t_n - 1):
            p0 = trajs[k, t]
            p1 = trajs[k, t + 1]
            v_step = p1 - p0
            n_step = float(np.linalg.norm(v_step))

            drop = False
            if n_step < eps:
                drop = True
            elif (max_step is not None) and (n_step > float(max_step)):
                drop = True
            elif filter_reverse and v_main_valid:
                cos = float(np.dot(v_step, v_main) / (n_step * n_main + eps))
                if cos < float(reverse_cos_thr):
                    drop = True
            if drop:
                filtered_pts.append(trajs[k, 0].copy())
                continue

            lines.append([base + t, base + t + 1])
            a = t / denom
            colors.append((1.0 - a) * c0 + a * c1)

    ls = None
    if len(lines) > 0:
        ls = o3d.geometry.LineSet(
            points=o3d.utility.Vector3dVector(points.astype(np.float64)),
            lines=o3d.utility.Vector2iVector(np.asarray(lines, dtype=np.int32)),
        )
        ls.colors = o3d.utility.Vector3dVector(np.asarray(colors, dtype=np.float64))

    sp_filtered = None
    if len(filtered_pts) > 0:
        sp_filtered = make_traj_spheres_from_points(
            np.asarray(filtered_pts, dtype=np.float64),
            radius=filtered_start_radius,
            color=filtered_start_color,
        )
    return ls, sp_filtered


def erode_mask(mask_u8: np.ndarray, px: int = 1):
    m = (mask_u8 > 0).astype(np.uint8)
    if px <= 0:
        return m
    k = np.ones((3, 3), np.uint8)
    return cv2.erode(m, k, iterations=int(px))


def scene_pcd_with_mask_highlight(
    rgb_u8: np.ndarray,
    depth_u16: np.ndarray,
    camera_in: np.ndarray,
    mask_tool: np.ndarray,
    mask_other: np.ndarray,
    depth_trunc: float = 1.6,
    mask_alpha: float = 0.28,
    border_px: int = 2,
):
    """
    Build ONE scene cloud from current RGB/depth, then highlight tool/object masks
    by replacing color on corresponding 3D points.
    Returns:
      pcd_npy: (N,7)=xyz+rgb+label, label 0/1/2
      xyz,rgb,label for direct visualization
    """
    cx, cy, fx, fy = get_intrinsic_parameter(camera_in)
    h, w = depth_u16.shape[:2]

    depth_m = depth_u16.astype(np.float32) / 1000.0
    valid_depth = (depth_m > 0.0) & (depth_m < float(depth_trunc))
    ys, xs = np.where(valid_depth)
    if ys.size == 0:
        return np.zeros((0, 7), np.float32), np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32), np.zeros((0, 1), np.float32)

    z = depth_m[ys, xs].astype(np.float32)
    x = (xs.astype(np.float32) - float(cx)) * z / float(fx)
    y = (ys.astype(np.float32) - float(cy)) * z / float(fy)
    xyz = np.stack([x, y, z], axis=-1).astype(np.float32)

    rgb = rgb_u8[ys, xs, :].astype(np.float32) / 255.0
    label = np.zeros((xyz.shape[0], 1), dtype=np.float32)

    mask_tool_bin = (mask_tool > 0).astype(np.uint8)
    mask_other_bin = (mask_other > 0).astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    border_px = int(max(1, border_px))
    border_tool = cv2.dilate(mask_tool_bin, k, iterations=border_px) - mask_tool_bin
    border_other = cv2.dilate(mask_other_bin, k, iterations=border_px) - mask_other_bin

    tool_hit = mask_tool_bin[ys, xs] > 0
    other_hit = mask_other_bin[ys, xs] > 0
    tool_border_hit = border_tool[ys, xs] > 0
    other_border_hit = border_other[ys, xs] > 0
    # object priority over tool if overlap after erosion
    tool_only = tool_hit & (~other_hit)
    other_only = other_hit

    tool_col = np.array([1.0, 0.15, 0.10], dtype=np.float32).reshape(1, 3)
    other_col = np.array([0.10, 0.95, 1.00], dtype=np.float32).reshape(1, 3)
    tool_border_col = np.clip(tool_col * 0.70, 0.0, 1.0)
    other_border_col = np.clip(other_col * 0.70, 0.0, 1.0)

    # Interior: semi-transparent overlay
    if np.any(tool_only):
        rgb[tool_only] = (1.0 - float(mask_alpha)) * rgb[tool_only] + float(mask_alpha) * tool_col
    if np.any(other_only):
        rgb[other_only] = (1.0 - float(mask_alpha)) * rgb[other_only] + float(mask_alpha) * other_col

    # Outer border: stronger/thicker visual
    if np.any(tool_border_hit):
        rgb[tool_border_hit] = tool_border_col
    if np.any(other_border_hit):
        rgb[other_border_hit] = other_border_col

    overlap = tool_hit & other_hit
    if np.any(overlap):
        rgb[overlap] = np.array([[0.60, 0.44, 0.98]], dtype=np.float32)
    label[tool_only, 0] = 1.0
    label[other_only, 0] = 2.0

    pcd_npy = np.concatenate([xyz, rgb, label], axis=1).astype(np.float32)
    return pcd_npy, xyz, rgb, label


def make_traj_lineset_gradient(kpst: np.ndarray, c0=(1.0, 0.92, 0.18), c1=(1.0, 0.60, 0.10)):
    if kpst is None or kpst.shape[0] == 0:
        return None
    k_n, t_n, _ = kpst.shape
    if t_n < 2:
        return None
    points = kpst.reshape(-1, 3).astype(np.float64)
    lines = []
    colors = []
    c0 = np.asarray(c0, dtype=np.float64)
    c1 = np.asarray(c1, dtype=np.float64)
    denom = max(1, t_n - 2)
    for k in range(k_n):
        base = k * t_n
        for t in range(t_n - 1):
            lines.append([base + t, base + t + 1])
            a = t / denom
            colors.append((1.0 - a) * c0 + a * c1)
    ls = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(points),
        lines=o3d.utility.Vector2iVector(np.asarray(lines, dtype=np.int32)),
    )
    ls.colors = o3d.utility.Vector3dVector(np.asarray(colors, dtype=np.float64))
    return ls


def scan_frame_ids(base_fp: str, prefix: str):
    ids = []
    for fn in os.listdir(base_fp):
        if not (fn.startswith(prefix + "_") and fn.endswith(".png")):
            continue
        stem = fn[len(prefix) + 1 : -4]
        if stem.isdigit():
            ids.append(int(stem))
    return sorted(set(ids))


def build_clip_ranges(n_frame: int, clip_duration: int, clip_interval: int):
    """
    Match kpst_label_gen_demo_2d clip sampling logic.
    Returns (st_pos, ed_pos); ed_pos is used as exclusive bound in slicing.
    """
    traj_st, traj_ed = 0, n_frame - 1
    ranges = []
    if traj_ed - traj_st < clip_duration:
        ranges.append((traj_st, traj_ed))
    else:
        current = traj_st
        while current + clip_duration <= traj_ed:
            ranges.append((current, current + clip_duration))
            current = current + clip_interval
    if ranges and (ranges[-1][0] + clip_duration != traj_ed):
        last_st = traj_ed - clip_duration
        ranges.append((last_st, traj_ed))
    return ranges


def main():
    ap = argparse.ArgumentParser("Single traj pipeline: 2D mask+track -> 3D mask+track -> Open3D vis")
    ap.add_argument("--traj_dir", type=Path, default=Path("/media/ljx/UBU/data/Record/cut_knife_to_fruit/traj_019"))
    ap.add_argument("--save_root", type=Path, default=Path("/home/ljx/文档/work/general_flow/process_data/traj019_vis"))
    ap.add_argument("--tool_name", type=str, default="knife")
    ap.add_argument("--object_name", type=str, default="fruit")
    ap.add_argument("--start", type=int, default=None, help="optional preferred start frame id")
    ap.add_argument("--clip_pick", type=int, default=0, help="clip index after demo-style clip sampling")
    ap.add_argument("--clip_duration", type=float, default=1.5, help="seconds, same meaning as demo script")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--aft_clip_interval", type=float, default=0.15, help="same as demo script")
    ap.add_argument("--traj_len", type=int, default=3, help="sample traj_len+1 points over clip")
    ap.add_argument("--n_sample_max", type=int, default=1024)
    ap.add_argument("--tool_point_ratio", type=float, default=0.7)
    ap.add_argument("--voxel_size", type=float, default=0.01)
    ap.add_argument("--depth_trunc", type=float, default=1.6)
    ap.add_argument("--mask_alpha", type=float, default=0.28)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    save_dir = args.save_root
    save_dir.mkdir(parents=True, exist_ok=True)

    analysts = EgoHOIAnalysts(device=args.device)

    base_fp = str(args.traj_dir)
    rgb_ids = scan_frame_ids(base_fp, "rgb")
    dep_ids = scan_frame_ids(base_fp, "depth")
    frame_ids = sorted(set(rgb_ids).intersection(dep_ids))
    if len(frame_ids) == 0:
        raise RuntimeError(f"no usable rgb/depth frame pairs in {base_fp}")

    clip_len = int(args.clip_duration * args.fps)
    clip_int = int(args.aft_clip_interval * args.fps)
    clip_ranges = build_clip_ranges(len(frame_ids), clip_len, clip_int)
    if len(clip_ranges) == 0:
        raise RuntimeError("no clip ranges generated")

    print("len(clip_ranges): ", len(clip_ranges))
    pick = int(np.clip(int(args.clip_pick), 0, len(clip_ranges) - 1))
    if args.start is not None and int(args.start) in set(frame_ids):
        start_pos = frame_ids.index(int(args.start))
        containing = [i for i, (s, e) in enumerate(clip_ranges) if s <= start_pos < e]
        if len(containing) > 0:
            # choose the latest-start clip containing target start
            pick = max(containing, key=lambda i: clip_ranges[i][0])
        else:
            # fallback: nearest start
            pick = min(range(len(clip_ranges)), key=lambda i: abs(clip_ranges[i][0] - start_pos))
    st_pos, ed_pos = clip_ranges[pick]
    if ed_pos - st_pos < args.traj_len:
        raise ValueError(f"picked clip too short: st_pos={st_pos}, ed_pos={ed_pos}, traj_len={args.traj_len}")

    seq_pos_list = np.linspace(st_pos, ed_pos - 1, args.traj_len + 1).astype(np.int32).tolist()
    seq_idx_list = [int(frame_ids[p]) for p in seq_pos_list]

    rgb_video_clip = []
    for p in range(st_pos, ed_pos):
        fid = int(frame_ids[p])
        rgb_video_clip.append(np.asarray(Image.open(os.path.join(base_fp, f"rgb_{fid}.png"))))
    rgb_video_clip = np.stack(rgb_video_clip, axis=0)

    st = int(frame_ids[st_pos])
    rgb0 = rgb_video_clip[0]
    rgb0_path = os.path.join(base_fp, f"rgb_{st}.png")

    # 1) 2D mask (tool/object)
    mask_tool, mask_other = analysts.segment_hoi_pair(
        rgb0,
        tool_name=args.tool_name,
        object_name=args.object_name,
        image_path=rgb0_path,
        vis_dir=str(save_dir),
    )
    if mask_tool is None or mask_other is None:
        raise RuntimeError("segment_hoi_pair failed")
    # total erosion = 2 pixels as requested
    m_tool = erode_mask(mask_tool[0].astype(np.uint8), px=2)
    m_other = erode_mask(mask_other[0].astype(np.uint8), px=2)
    np.save(save_dir / "mask_tool.npy", m_tool)
    np.save(save_dir / "mask_other.npy", m_other)

    # 2) sample 2D queries + CoTracker
    kps = sample_kps_two_masks(m_tool, m_other, n_total=args.n_sample_max, tool_ratio=float(args.tool_point_ratio))
    if kps.shape[0] == 0:
        raise RuntimeError("no query points sampled from masks")
    pred_tracks, pred_visibility = analysts.get_kpst_track(rgb_video_clip, kps, vis_dir=str(save_dir))
    np.save(save_dir / "kps_tracks.npy", pred_tracks)
    np.save(save_dir / "kps_visibility.npy", pred_visibility)

    # 3) choose seq frames from tracked clip and backproject to 3D trajectory
    kps_pos = []
    kps_vis = []
    for sidx in seq_idx_list:
        local = frame_ids.index(int(sidx)) - st_pos
        kps_pos.append(pred_tracks[local])       # (N,2) x,y
        kps_vis.append(pred_visibility[local])   # (N,)
    kps_pos = np.stack(kps_pos, axis=1)  # (N,T,2)
    kps_vis = np.stack(kps_vis, axis=1)  # (N,T)

    keep_vis = (kps_vis.sum(axis=1) == kps_vis.shape[1])
    if np.sum(keep_vis) == 0:
        raise RuntimeError("no fully-visible tracks over selected timesteps")
    kps_pos = kps_pos[keep_vis]

    camera_in = np.load(os.path.join(base_fp, "camera_in.npy"))
    cx, cy, fx, fy = get_intrinsic_parameter(camera_in)

    point_3d_list = []
    for img_idx, t in zip(seq_idx_list, range(kps_pos.shape[1])):
        dep = np.asarray(Image.open(os.path.join(base_fp, f"depth_{img_idx}.png")))
        pos = kps_pos[:, t]
        pos_ij = np.round(pos).astype(np.int32)
        pos_ij[:, 0] = np.clip(pos_ij[:, 0], 0, dep.shape[1] - 1)
        pos_ij[:, 1] = np.clip(pos_ij[:, 1], 0, dep.shape[0] - 1)
        z = dep[pos_ij[:, 1], pos_ij[:, 0]].astype(np.float32) / 1000.0
        x = (pos_ij[:, 0].astype(np.float32) - float(cx)) * z / float(fx)
        y = (pos_ij[:, 1].astype(np.float32) - float(cy)) * z / float(fy)
        point_3d_list.append(np.stack([x, y, z], axis=-1))
    kpst_3d = np.stack(point_3d_list, axis=1).astype(np.float32)  # (N,T,3)

    keep_z = (kpst_3d[:, :, 2] > 0).all(axis=1)
    kpst_3d = kpst_3d[keep_z]
    if kpst_3d.shape[0] == 0:
        raise RuntimeError("all 3D tracks invalid (depth==0)")

    # 4) build ONE 3D scene cloud and highlight projected masks in-place
    dep0 = np.asarray(Image.open(os.path.join(base_fp, f"depth_{st}.png")))
    rgb0_u8 = np.asarray(Image.open(os.path.join(base_fp, f"rgb_{st}.png"))).astype(np.uint8)
    pcd_npy, xyz, rgb, label = scene_pcd_with_mask_highlight(
        rgb_u8=rgb0_u8,
        depth_u16=dep0,
        camera_in=camera_in,
        mask_tool=m_tool,
        mask_other=m_other,
        depth_trunc=float(args.depth_trunc),
        mask_alpha=float(args.mask_alpha),
        border_px=2,
    )
    if pcd_npy.shape[0] == 0:
        raise RuntimeError("failed to build scene point cloud from depth")
    np.save(save_dir / "pcd.npy", pcd_npy)
    np.save(save_dir / "kpst_traj.npy", kpst_3d)
    np.save(save_dir / "kpst_part_id.npy", np.ones((kpst_3d.shape[0], 1), dtype=np.float32))

    # 5) Open3D visualization (vis_exec_p_4 style trajectory color)
    scene = o3d.geometry.PointCloud()
    scene.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
    scene.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64))
    geoms = [scene]

    ls = make_traj_lineset_gradient(kpst_3d, c0=(1.0, 0.92, 0.18), c1=(1.0, 0.60, 0.10))
    if ls is not None:
        geoms.append(ls)

    sp_start = make_traj_spheres_from_points(kpst_3d[:, 0, :], radius=0.001, color=(1.0, 0.60, 0.10))
    if sp_start is not None:
        geoms.append(sp_start)

    print(f"[OK] clip_pick={pick}, st={st}, ed={int(frame_ids[max(st_pos, ed_pos - 1)])}, n_valid_frames={len(frame_ids)}")
    print(f"[OK] saved: {save_dir / 'pcd.npy'}")
    print(f"[OK] saved: {save_dir / 'kpst_traj.npy'}")
    o3d.visualization.draw_geometries(geoms, window_name="traj_019 3D mask+track vis")


if __name__ == "__main__":
    main()
