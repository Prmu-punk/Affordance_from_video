#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

try:
    import torch
except Exception:
    torch = None

_THIS = Path(__file__).resolve()
_REPO_ROOT = _THIS.parents[3]
_COTRACKER_REPO = _REPO_ROOT / "tool_repos" / "co-tracker"
if str(_COTRACKER_REPO) not in sys.path:
    sys.path.insert(0, str(_COTRACKER_REPO))


def num2d(x: int) -> str:
    return f"{int(x):05d}"


def load_all_clips(metadata_fp: Path):
    with open(metadata_fp, "r") as f:
        meta = json.load(f)
    clips = []
    if isinstance(meta, dict):
        for split in ("train", "val", "test"):
            if split in meta and isinstance(meta[split], list):
                clips.extend(meta[split])
    elif isinstance(meta, list):
        clips = meta
    return clips


def select_target_clips(clips, max_scenes: int, unique_scene: bool):
    clips = sorted(clips, key=lambda x: int(x.get("id", 1 << 30)))
    selected = []
    seen_scene = set()
    for c in clips:
        scene = str(c.get("index", ""))
        if unique_scene and scene in seen_scene:
            continue
        selected.append(c)
        seen_scene.add(scene)
        if len(selected) >= int(max_scenes):
            break
    return selected


def make_color_table(n: int):
    n = max(1, int(n))
    cols = []
    for i in range(n):
        hue = int(179 * i / max(1, n - 1))
        hsv = np.uint8([[[hue, 230, 255]]])
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
        cols.append((int(bgr[0]), int(bgr[1]), int(bgr[2])))
    return cols


def project_xyz_to_uv(xyz: np.ndarray, K: np.ndarray):
    z = xyz[:, 2]
    valid = z > 1e-6
    uv = np.zeros((xyz.shape[0], 2), dtype=np.float32)
    if np.any(valid):
        p = (K @ xyz[valid].T).T
        uv[valid, 0] = p[:, 0] / p[:, 2]
        uv[valid, 1] = p[:, 1] / p[:, 2]
    return uv, valid


def transform_points_base_to_frame(xyz_base: np.ndarray, ex_base: np.ndarray, ex_t: np.ndarray):
    """
    xyz_base: (N,3) in base camera(img0) coordinates
    ex_*: world->camera extrinsic
    return xyz_t: (N,3) in camera_t coordinates
    """
    if xyz_base.shape[0] == 0:
        return xyz_base
    ones = np.ones((xyz_base.shape[0], 1), dtype=np.float32)
    p_base_h = np.concatenate([xyz_base.astype(np.float32), ones], axis=1)  # (N,4)
    T = ex_t @ np.linalg.inv(ex_base)  # base_cam -> cam_t
    p_t = (T @ p_base_h.T).T
    return p_t[:, :3].astype(np.float32)


def draw_trails_2d(frame, tracks_tn2, vis_tn, t, colors, trail_len=10):
    h, w = frame.shape[:2]
    n = tracks_tn2.shape[1]
    t0 = max(0, t - int(trail_len))
    for q in range(n):
        col = colors[q]
        for i in range(t0, t):
            if not (vis_tn[i, q] > 0 and vis_tn[i + 1, q] > 0):
                continue
            u0, v0 = tracks_tn2[i, q]
            u1, v1 = tracks_tn2[i + 1, q]
            if (0 <= u0 < w and 0 <= v0 < h) and (0 <= u1 < w and 0 <= v1 < h):
                cv2.line(frame, (int(u0), int(v0)), (int(u1), int(v1)), col, 1, cv2.LINE_AA)
        if vis_tn[t, q] > 0:
            u, v = tracks_tn2[t, q]
            if 0 <= u < w and 0 <= v < h:
                cv2.circle(frame, (int(u), int(v)), 2, col, -1, cv2.LINE_AA)
    return frame


def _cool_time_color_bgr(t: int, t_total: int):
    """
    Approximate CoTracker 'cool' colormap: cyan -> magenta over time.
    Returned as BGR for cv2.
    """
    if t_total <= 1:
        a = 1.0
    else:
        a = float(t) / float(t_total - 1)
    # RGB: (0,255,255) -> (255,0,255)
    r = int(round(255.0 * a))
    g = int(round(255.0 * (1.0 - a)))
    b = 255
    return (b, g, r)  # BGR


def draw_trails_2d_cotracker_style(frame, tracks_tn2, vis_tn, t, tracks_leave_trace=-1, line_w=2):
    """
    Mimic CoTracker visualizer style:
      - color depends on time step (same for all queries at frame t)
      - long trace (tracks_leave_trace=-1 for full history)
      - filled points when visible
    """
    h, w = frame.shape[:2]
    n = tracks_tn2.shape[1]
    t_total = tracks_tn2.shape[0]
    first = max(0, t - int(tracks_leave_trace)) if int(tracks_leave_trace) >= 0 else 0

    # Draw trace lines with historical per-time colors.
    for i in range(first, t):
        col = _cool_time_color_bgr(i, t_total)
        for q in range(n):
            if not (vis_tn[i, q] > 0 and vis_tn[i + 1, q] > 0):
                continue
            u0, v0 = tracks_tn2[i, q]
            u1, v1 = tracks_tn2[i + 1, q]
            if (0 <= u0 < w and 0 <= v0 < h) and (0 <= u1 < w and 0 <= v1 < h):
                cv2.line(frame, (int(u0), int(v0)), (int(u1), int(v1)), col, int(line_w), cv2.LINE_AA)

    # Draw current points.
    col_t = _cool_time_color_bgr(t, t_total)
    rad = max(2, int(line_w * 2))
    for q in range(n):
        u, v = tracks_tn2[t, q]
        if 0 <= u < w and 0 <= v < h:
            cv2.circle(frame, (int(u), int(v)), rad, col_t, -1 if (vis_tn[t, q] > 0) else 2, cv2.LINE_AA)
    return frame


def export_with_cotracker_visualizer(
    frames_bgr,
    tracks_tn2: np.ndarray,
    vis_tn: np.ndarray,
    tmp_dir: Path,
    out_fp: Path,
    fps: int,
    tmp_name: str,
    linewidth: int = 2,
    mode: str = "cool",
    tracks_leave_trace: int = -1,
):
    if torch is None:
        raise RuntimeError("torch is not available")

    from cotracker.utils.visualizer import Visualizer

    video_rgb = np.stack([fr[:, :, ::-1] for fr in frames_bgr], axis=0)
    video_t = torch.from_numpy(video_rgb).permute(0, 3, 1, 2)[None].to(torch.uint8)
    tracks_t = torch.from_numpy(tracks_tn2.astype(np.float32))[None]
    vis_t = torch.from_numpy(vis_tn.astype(np.float32))[None]

    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_fp = tmp_dir / f"{tmp_name}_pred_track.mp4"
    if tmp_fp.exists():
        tmp_fp.unlink()

    visz = Visualizer(
        save_dir=str(tmp_dir),
        linewidth=int(linewidth),
        mode=mode,
        tracks_leave_trace=int(tracks_leave_trace),
        fps=int(fps),
    )
    visz.visualize(video=video_t, tracks=tracks_t, visibility=vis_t, filename=tmp_name, save_video=True)

    if not tmp_fp.exists():
        raise RuntimeError(f"expected output not found: {tmp_fp}")

    out_fp.parent.mkdir(parents=True, exist_ok=True)
    if out_fp.exists():
        out_fp.unlink()
    shutil.move(str(tmp_fp), str(out_fp))


def visualize_one_clip(
    clip: dict,
    process_root: Path,
    hoi4d_root: Path,
    anno_root: Path,
    out_name: str,
    out_dir: Path,
    max_queries: int,
    fps: int,
    trail_len: int,
    seed: int,
    overwrite: bool,
    vis_backend: str,
    cotracker_mode: str,
    num_frames: int,
    frame_sampling: str,
    frame_span: int,
    use_extrinsics: bool,
):
    clip_id = int(clip["id"])
    scene_idx = str(clip["index"])
    img0 = int(clip.get("img", clip.get("st", 0)))

    clip_dir = process_root / "data" / str(clip_id)
    kpst_fp = clip_dir / "kpst_traj.npy"
    if not kpst_fp.exists():
        print(f"[SKIP] missing {kpst_fp}")
        return False

    scene_tag = scene_idx.replace("/", "_")
    out_file = f"id{clip_id:06d}_{scene_tag}_img{img0:05d}_{out_name}"
    out_fp = out_dir / out_file
    if out_fp.exists() and not overwrite:
        print(f"[SKIP] exists {out_fp}")
        return True

    kpst = np.load(kpst_fp).astype(np.float32)  # (N,T,3)
    if kpst.ndim != 3 or kpst.shape[2] != 3 or kpst.shape[0] == 0:
        print(f"[SKIP] invalid kpst shape in {kpst_fp}: {kpst.shape}")
        return False

    n_all, T_kpst, _ = kpst.shape
    rng = np.random.default_rng(int(seed) + clip_id)
    if n_all > int(max_queries):
        keep = rng.choice(n_all, size=int(max_queries), replace=False)
        kpst = kpst[keep]
    n_use = kpst.shape[0]

    K = np.array([
        [1066.778, 0.0, 960.0],
        [0.0, 1067.487, 540.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)

    rgb_dir = hoi4d_root / scene_idx / "align_rgb"
    rgb0 = rgb_dir / f"{num2d(img0)}.jpg"
    if not rgb0.exists():
        print(f"[SKIP] missing first rgb {rgb0}")
        return False

    first = cv2.imread(str(rgb0))
    if first is None:
        print(f"[SKIP] unreadable {rgb0}")
        return False
    h, w = first.shape[:2]

    out_cam = None
    ex_base = None
    if use_extrinsics:
        # HOI4D mode: project kpst from base-camera frame to each frame with extrinsics.
        camera_fp = anno_root / scene_idx / "3Dseg" / "output.log"
        if not camera_fp.exists():
            print(f"[SKIP] missing camera trajectory: {camera_fp}")
            return False
        out_cam = o3d.io.read_pinhole_camera_trajectory(str(camera_fp)).parameters
        if img0 < 0 or img0 >= len(out_cam):
            print(f"[SKIP] img0 out of range for camera trajectory: img0={img0}, len={len(out_cam)}")
            return False
        ex_base = np.asarray(out_cam[img0].extrinsic, dtype=np.float32)

    frames = []
    tracks_list = []
    vis_list = []

    # Build frame ids for visualization timeline.
    n_vis = max(1, int(num_frames))
    if frame_sampling == "uniform":
        span = max(0, int(frame_span))
        if n_vis == 1:
            frame_ids = np.array([img0], dtype=np.int32)
        else:
            frame_ids = np.round(np.linspace(img0, img0 + span, n_vis)).astype(np.int32)
    else:
        frame_ids = np.arange(img0, img0 + n_vis, dtype=np.int32)

    for t_vis, fr_id in enumerate(frame_ids.tolist()):
        if use_extrinsics and (fr_id < 0 or fr_id >= len(out_cam)):
            break
        rgb_fp = rgb_dir / f"{num2d(fr_id)}.jpg"
        if not rgb_fp.exists():
            break
        frame = cv2.imread(str(rgb_fp))
        if frame is None:
            break

        # Time-align kpst to visualization frame index using normalized timeline.
        if len(frame_ids) <= 1:
            tk = 0.0
        else:
            tk = (float(t_vis) / float(len(frame_ids) - 1)) * float(T_kpst - 1)
        t0 = int(np.floor(tk))
        t1 = int(np.ceil(tk))
        a = float(tk - t0)
        p0 = kpst[:, t0, :]
        p1 = kpst[:, t1, :]
        p_base = (1.0 - a) * p0 + a * p1

        if use_extrinsics:
            ex_t = np.asarray(out_cam[fr_id].extrinsic, dtype=np.float32)
            xyz_t = transform_points_base_to_frame(p_base, ex_base, ex_t)
        else:
            # RVideo-like mode: kpst already interpreted per-frame, project directly by intrinsics.
            xyz_t = p_base
        uv_t, valid_t = project_xyz_to_uv(xyz_t, K)

        frames.append(frame)
        tracks_list.append(uv_t)
        vis_list.append(valid_t.astype(np.float32))

    actual_T = len(frames)
    if actual_T == 0:
        print(f"[SKIP] no frames written for id={clip_id}")
        return False

    tracks_tn2 = np.stack(tracks_list, axis=0)
    vis_tn = np.stack(vis_list, axis=0)
    colors = make_color_table(n_use)

    if vis_backend == "cotracker":
        try:
            export_with_cotracker_visualizer(
                frames_bgr=frames,
                tracks_tn2=tracks_tn2,
                vis_tn=vis_tn,
                tmp_dir=out_dir,
                out_fp=out_fp,
                fps=fps,
                tmp_name=f"__tmp_sparse_vis_{clip_id}",
                linewidth=2,
                mode=cotracker_mode,
                tracks_leave_trace=-1,
            )
        except Exception as e:
            print(f"[WARN] cotracker visualizer failed for id={clip_id}: {e}")
            print("[WARN] fallback to cv2 drawing")
            vis_backend = "cv2"

    if vis_backend == "cv2":
        writer = cv2.VideoWriter(
            str(out_fp),
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(fps),
            (w, h),
        )
        if not writer.isOpened():
            print(f"[SKIP] failed to open writer {out_fp}")
            return False

        for t in range(actual_T):
            frame = frames[t].copy()
            frame = draw_trails_2d_cotracker_style(
                frame,
                tracks_tn2,
                vis_tn,
                t,
                tracks_leave_trace=int(trail_len) if int(trail_len) >= 0 else -1,
                line_w=2,
            )
            writer.write(frame)
        writer.release()

    print(f"[OK] id={clip_id} scene={scene_idx} n={n_use} frames={actual_T} -> {out_fp}")
    return True


def main():
    ap = argparse.ArgumentParser("Sparse 2D trajectory visualization from kpst_traj.npy")
    ap.add_argument(
        "--process_root",
        type=Path,
        default=Path("/home/ljx/文档/work/general_flow/process_data/full_bg"),
        help="Folder containing metadata.json and data/{id}/kpst_traj.npy",
    )
    ap.add_argument(
        "--hoi4d_root",
        type=Path,
        default=Path("/media/ljx/UBU/data/HOI4D/HOI4D_release"),
        help="HOI4D release root containing {index}/align_rgb",
    )
    ap.add_argument(
        "--anno_root",
        type=Path,
        default=Path("/media/ljx/UBU/data/HOI4D/HOI4D_annotations"),
        help="HOI4D annotation root containing {index}/3Dseg/output.log",
    )
    ap.add_argument(
        "--use_extrinsics",
        action="store_true",
        help="if set, use HOI4D camera extrinsics (output.log) for base->frame transform",
    )
    ap.add_argument("--metadata", type=Path, default=None, help="optional metadata json path")
    ap.add_argument("--max_scenes", type=int, default=200, help="number of scenes to render")
    ap.add_argument("--max_queries", type=int, default=200, help="max sparse query points per scene")
    ap.add_argument("--fps", type=int, default=2, help="output video fps")
    ap.add_argument("--num_frames", type=int, default=4, help="read fixed number of RGB frames forward from clip img")
    ap.add_argument("--trail_len", type=int, default=-1, help="trace history for cv2 backend; -1 means full history")
    ap.add_argument(
        "--frame_sampling",
        type=str,
        default="uniform",
        choices=["uniform", "consecutive"],
        help="how to sample RGB frames for visualization timeline",
    )
    ap.add_argument(
        "--frame_span",
        type=int,
        default=22,
        help="when frame_sampling=uniform, sample from img to img+frame_span",
    )
    ap.add_argument("--seed", type=int, default=0, help="random seed")
    ap.add_argument("--allow_multi_clip_per_scene", action="store_true", help="do not enforce one clip per scene")
    ap.add_argument("--overwrite", action="store_true", help="overwrite existing output videos")
    ap.add_argument(
        "--vis_backend",
        type=str,
        default="cotracker",
        choices=["cotracker", "cv2"],
        help="visualization backend; cotracker uses original CoTracker Visualizer",
    )
    ap.add_argument(
        "--cotracker_mode",
        type=str,
        default="cool",
        choices=["cool", "rainbow", "optical_flow"],
        help="color mode in CoTracker Visualizer",
    )
    ap.add_argument(
        "--out_name",
        type=str,
        default="queries_pred_track_sparse50.mp4",
        help="output video suffix name",
    )
    ap.add_argument(
        "--out_dir",
        type=Path,
        default=Path("/home/ljx/文档/work/general_flow/z_video"),
        help="unified output directory for all videos",
    )
    args = ap.parse_args()

    metadata_fp = args.metadata if args.metadata else (args.process_root / "metadata.json")
    if not metadata_fp.exists():
        raise FileNotFoundError(f"metadata not found: {metadata_fp}")

    clips = load_all_clips(metadata_fp)
    if len(clips) == 0:
        raise RuntimeError(f"no clips in metadata: {metadata_fp}")

    selected = select_target_clips(
        clips=clips,
        max_scenes=int(args.max_scenes),
        unique_scene=not bool(args.allow_multi_clip_per_scene),
    )
    print(f"[INFO] selected {len(selected)} clips for visualization")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ok = 0
    for c in selected:
        ok += int(
            visualize_one_clip(
                clip=c,
                process_root=args.process_root,
                hoi4d_root=args.hoi4d_root,
                anno_root=args.anno_root,
                out_name=args.out_name,
                out_dir=args.out_dir,
                max_queries=int(args.max_queries),
                fps=int(args.fps),
                trail_len=int(args.trail_len),
                seed=int(args.seed),
                overwrite=bool(args.overwrite),
                vis_backend=str(args.vis_backend),
                cotracker_mode=str(args.cotracker_mode),
                num_frames=int(args.num_frames),
                frame_sampling=str(args.frame_sampling),
                frame_span=int(args.frame_span),
                use_extrinsics=bool(args.use_extrinsics),
            )
        )
    print(f"[DONE] success {ok}/{len(selected)}")


if __name__ == "__main__":
    main()
