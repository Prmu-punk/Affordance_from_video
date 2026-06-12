#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

_THIS = Path(__file__).resolve()
_REPO_ROOT = _THIS.parents[3]
_COTRACKER_REPO = _REPO_ROOT / "tool_repos" / "co-tracker"
if str(_COTRACKER_REPO) not in sys.path:
    sys.path.insert(0, str(_COTRACKER_REPO))

from cotracker.predictor import CoTrackerPredictor
from cotracker.utils.visualizer import Visualizer


def load_clips(metadata_fp: Path):
    with open(metadata_fp, "r") as f:
        meta = json.load(f)
    if isinstance(meta, list):
        return meta
    if isinstance(meta, dict):
        clips = []
        for k in ("train", "val", "test"):
            if k in meta and isinstance(meta[k], list):
                clips.extend(meta[k])
        return clips
    return []


def select_clips(clips, max_scenes: int, unique_scene: bool):
    clips = sorted(clips, key=lambda x: int(x.get("id", 1 << 30)))
    out = []
    seen = set()
    for c in clips:
        scene = str(c.get("index", ""))
        if unique_scene and scene in seen:
            continue
        out.append(c)
        seen.add(scene)
        if len(out) >= int(max_scenes):
            break
    return out


def try_read_frame(scene_dir: Path, fid: int):
    cands = [
        scene_dir / f"rgb_{fid}.png",
        scene_dir / f"rgb_{fid:06d}.png",
        scene_dir / f"rgb_{fid:05d}.png",
        scene_dir / f"rgb_{fid}.jpg",
        scene_dir / f"rgb_{fid:06d}.jpg",
        scene_dir / f"rgb_{fid:05d}.jpg",
    ]
    for p in cands:
        if p.exists():
            im = cv2.imread(str(p))
            if im is not None:
                return im, p
    return None, None


def project_xyz_to_uv(xyz: np.ndarray, K: np.ndarray):
    z = xyz[:, 2]
    valid = z > 1e-6
    uv = np.zeros((xyz.shape[0], 2), dtype=np.float32)
    if np.any(valid):
        p = (K @ xyz[valid].T).T
        uv[valid, 0] = p[:, 0] / p[:, 2]
        uv[valid, 1] = p[:, 1] / p[:, 2]
    return uv, valid


@torch.no_grad()
def track_with_cotracker(model, frames_bgr, uv0, device: str):
    video_rgb = np.stack([fr[:, :, ::-1] for fr in frames_bgr], axis=0)  # (T,H,W,3)
    v = torch.from_numpy(video_rgb).permute(0, 3, 1, 2)[None].float().to(device)  # (1,T,3,H,W)
    t0 = np.zeros((uv0.shape[0], 1), dtype=np.float32)
    query = np.concatenate([t0, uv0[:, :1].astype(np.float32), uv0[:, 1:2].astype(np.float32)], axis=1)
    q = torch.from_numpy(query)[None].float().to(device)  # (1,N,3)
    pred_tracks, pred_vis = model(v, queries=q)
    return pred_tracks, pred_vis


def visualize_one(
    clip,
    process_root: Path,
    task_tag: str,
    out_dir: Path,
    out_name: str,
    max_queries: int,
    num_frames: int,
    fps: int,
    seed: int,
    vis_mode: str,
    overwrite: bool,
    model,
    device: str,
):
    clip_id = int(clip["id"])
    scene_dir = Path(str(clip["index"]))
    start_f = int(clip.get("st", clip.get("img", 0)))

    clip_dir = process_root / "data" / str(clip_id)
    kpst_fp = clip_dir / "kpst_traj.npy"
    scene_tag = scene_dir.name
    out_file = f"{task_tag}_id{clip_id:06d}_{scene_tag}_{out_name}"
    out_fp = out_dir / out_file

    if not kpst_fp.exists():
        print(f"[SKIP] id={clip_id} missing {kpst_fp}")
        return False
    if out_fp.exists() and not overwrite:
        print(f"[SKIP] id={clip_id} exists {out_fp}")
        return True

    kpst = np.load(kpst_fp).astype(np.float32)  # (N,T,3)
    if kpst.ndim != 3 or kpst.shape[0] == 0 or kpst.shape[2] != 3:
        print(f"[SKIP] id={clip_id} invalid kpst shape: {kpst.shape}")
        return False

    # Intrinsics from your RVideo generation path
    cam_in_fp = scene_dir / "camera_in.npy"
    if cam_in_fp.exists():
        K = np.load(cam_in_fp).astype(np.float32)
    else:
        # fallback to Kinect2-like intrinsics used in HOI4D scripts
        K = np.array([[1066.778, 0.0, 960.0], [0.0, 1067.487, 540.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    # kpst t0 as queries
    uv0_all, valid0 = project_xyz_to_uv(kpst[:, 0, :], K)
    uv0_all = uv0_all[valid0]
    if uv0_all.shape[0] == 0:
        print(f"[SKIP] id={clip_id} no valid t0 projected points")
        return False

    # collect 20 frames forward
    frames = []
    frame_paths = []
    for i in range(int(num_frames)):
        fid = start_f + i
        fr, fp = try_read_frame(scene_dir, fid)
        if fr is None:
            break
        frames.append(fr)
        frame_paths.append(fp)
    if len(frames) == 0:
        print(f"[SKIP] id={clip_id} no rgb frames from {scene_dir} start={start_f}")
        return False

    h, w = frames[0].shape[:2]
    inb = (
        (uv0_all[:, 0] >= 0)
        & (uv0_all[:, 0] < w)
        & (uv0_all[:, 1] >= 0)
        & (uv0_all[:, 1] < h)
    )
    uv0_all = uv0_all[inb]
    if uv0_all.shape[0] == 0:
        print(f"[SKIP] id={clip_id} no t0 query falls inside frame")
        return False

    rng = np.random.default_rng(int(seed) + clip_id)
    if uv0_all.shape[0] > int(max_queries):
        keep = rng.choice(uv0_all.shape[0], size=int(max_queries), replace=False)
        uv0 = uv0_all[keep]
    else:
        uv0 = uv0_all

    pred_tracks, pred_vis = track_with_cotracker(model, frames, uv0.astype(np.int32), device=device)

    # Original CoTracker visualizer
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_name = f"__tmp_rv_sparse_{task_tag}_{clip_id:06d}"
    tmp_fp = out_dir / f"{tmp_name}_pred_track.mp4"
    if tmp_fp.exists():
        tmp_fp.unlink()

    video_rgb = np.stack([fr[:, :, ::-1] for fr in frames], axis=0)
    video_t = torch.from_numpy(video_rgb).permute(0, 3, 1, 2)[None].to(torch.uint8)
    visz = Visualizer(
        save_dir=str(out_dir),
        linewidth=2,
        mode=vis_mode,
        tracks_leave_trace=-1,
        fps=int(fps),
    )
    visz.visualize(
        video=video_t,
        tracks=pred_tracks,
        visibility=pred_vis,
        filename=tmp_name,
        save_video=True,
    )

    if not tmp_fp.exists():
        print(f"[SKIP] id={clip_id} visualizer output missing")
        return False
    if out_fp.exists():
        out_fp.unlink()
    shutil.move(str(tmp_fp), str(out_fp))
    print(f"[OK] id={clip_id} scene={scene_dir} n={uv0.shape[0]} frames={len(frames)} -> {out_fp}")
    return True


def main():
    ap = argparse.ArgumentParser("RVideo sparse 2D query vis: kpst@t0 as query + CoTracker over next 20 frames")
    ap.add_argument(
        "--process_root",
        type=Path,
        default=Path("/home/ljx/文档/work/general_flow/process_data/full_bg_RV_2/close_oven"),
        help="folder containing metadata_egosoft_demo.json and data/{id}/kpst_traj.npy",
    )
    ap.add_argument(
        "--process_roots",
        type=Path,
        nargs="*",
        default=None,
        help="optional list of process roots; if set, overrides --process_root",
    )
    ap.add_argument(
        "--metadata",
        type=Path,
        default=None,
        help="metadata json path; default {process_root}/metadata_egosoft_demo.json",
    )
    ap.add_argument("--max_scenes", type=int, default=-1, help="per-root max scenes; <=0 means all")
    ap.add_argument("--max_queries", type=int, default=75)
    ap.add_argument("--num_frames", type=int, default=20)
    ap.add_argument("--fps", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument(
        "--allow_multi_clip_per_scene",
        action="store_true",
        default=True,
        help="export multiple clips from same scene (default: enabled)",
    )
    ap.add_argument("--vis_mode", type=str, default="cool", choices=["cool", "rainbow", "optical_flow"])
    ap.add_argument("--out_name", type=str, default="queries_pred_track_sparse50.mp4")
    ap.add_argument("--out_dir", type=Path, default=Path("/home/ljx/文档/work/general_flow/r_video"))
    ap.add_argument(
        "--cotracker_ckpt",
        type=Path,
        default=Path("/home/ljx/文档/work/general_flow/tool_repos/co-tracker/checkpoints/cotracker_stride_8_wind_16.pth"),
    )
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    roots = args.process_roots if args.process_roots else [args.process_root]
    roots = [Path(r) for r in roots]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    model = CoTrackerPredictor(checkpoint=str(args.cotracker_ckpt)).to(args.device).eval()

    ok = 0
    total = 0
    for root in roots:
        metadata_fp = args.metadata if (args.metadata and len(roots) == 1) else (root / "metadata_egosoft_demo.json")
        if not metadata_fp.exists():
            print(f"[SKIP] metadata not found: {metadata_fp}")
            continue
        clips = load_clips(metadata_fp)
        if len(clips) == 0:
            print(f"[SKIP] no clips in metadata: {metadata_fp}")
            continue

        if int(args.max_scenes) > 0:
            selected = select_clips(
                clips,
                max_scenes=int(args.max_scenes),
                unique_scene=not bool(args.allow_multi_clip_per_scene),
            )
        else:
            selected = sorted(clips, key=lambda x: int(x.get("id", 1 << 30)))

        task_tag = root.name
        print(f"[INFO] root={root} selected={len(selected)}")
        total += len(selected)
        for clip in selected:
            ok += int(
                visualize_one(
                    clip=clip,
                    process_root=root,
                    task_tag=task_tag,
                    out_dir=args.out_dir,
                    out_name=args.out_name,
                    max_queries=int(args.max_queries),
                    num_frames=int(args.num_frames),
                    fps=int(args.fps),
                    seed=int(args.seed),
                    vis_mode=args.vis_mode,
                    overwrite=bool(args.overwrite),
                    model=model,
                    device=str(args.device),
                )
            )
    print(f"[DONE] success {ok}/{total}")


if __name__ == "__main__":
    main()


# python /home/ljx/文档/work/general_flow/data/HOI4D/vis/vis_queries_2d_sparse_rvideo.py \
#   --process_root /home/ljx/文档/work/general_flow/process_data/full_bg_RV_2/close_oven \
#   --max_scenes 10 \
#   --max_queries 100 \
#   --num_frames 20 \
#   --fps 5 \
#   --overwrite
