#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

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


def export_with_cotracker_visualizer(
    frames_bgr,
    tracks_tn2: np.ndarray,
    vis_tn: np.ndarray,
    clip_dir: Path,
    out_fp: Path,
    fps: int,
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

    tmp_name = "__tmp_sparse_vis"
    tmp_fp = clip_dir / f"{tmp_name}_pred_track.mp4"
    if tmp_fp.exists():
        tmp_fp.unlink()

    visz = Visualizer(
        save_dir=str(clip_dir),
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
    out_name: str,
    max_queries: int,
    fps: int,
    trail_len: int,
    seed: int,
    overwrite: bool,
    vis_backend: str,
    cotracker_mode: str,
    num_frames: int,
):
    clip_id = int(clip["id"])
    scene_idx = str(clip["index"])
    img0 = int(clip["img"])

    clip_dir = process_root / "data" / str(clip_id)
    kpst_fp = clip_dir / "kpst_traj.npy"
    if not kpst_fp.exists():
        print(f"[SKIP] missing {kpst_fp}")
        return False

    out_fp = clip_dir / out_name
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

    frames = []
    tracks_list = []
    vis_list = []

    for t_vis in range(int(num_frames)):
        fr_id = img0 + t_vis
        rgb_fp = rgb_dir / f"{num2d(fr_id)}.jpg"
        if not rgb_fp.exists():
            break
        frame = cv2.imread(str(rgb_fp))
        if frame is None:
            break

        t_kpst = min(t_vis, T_kpst - 1)
        uv_t, valid_t = project_xyz_to_uv(kpst[:, t_kpst, :], K)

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
                clip_dir=clip_dir,
                out_fp=out_fp,
                fps=fps,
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
            frame = draw_trails_2d(frame, tracks_tn2, vis_tn, t, colors, trail_len=trail_len)
            cv2.putText(
                frame,
                f"id={clip_id} f={t}/{actual_T-1} n={n_use}",
                (24, 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (50, 255, 255),
                2,
                cv2.LINE_AA,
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
    ap.add_argument("--metadata", type=Path, default=None, help="optional metadata json path")
    ap.add_argument("--max_scenes", type=int, default=50, help="number of scenes to render")
    ap.add_argument("--max_queries", type=int, default=50, help="max sparse query points per scene")
    ap.add_argument("--fps", type=int, default=2, help="output video fps")
    ap.add_argument("--num_frames", type=int, default=4, help="read fixed number of RGB frames forward from clip img")
    ap.add_argument("--trail_len", type=int, default=12, help="history length to draw")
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
        help="output video file name under each data/{id}/",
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

    ok = 0
    for c in selected:
        ok += int(
            visualize_one_clip(
                clip=c,
                process_root=args.process_root,
                hoi4d_root=args.hoi4d_root,
                out_name=args.out_name,
                max_queries=int(args.max_queries),
                fps=int(args.fps),
                trail_len=int(args.trail_len),
                seed=int(args.seed),
                overwrite=bool(args.overwrite),
                vis_backend=str(args.vis_backend),
                cotracker_mode=str(args.cotracker_mode),
                num_frames=int(args.num_frames),
            )
        )
    print(f"[DONE] success {ok}/{len(selected)}")


if __name__ == "__main__":
    main()
