#!/usr/bin/env python3
"""
Convert /mnt/process_data_GT style folders into a standalone HOI4D-KPST/full_bg
style dataset directory.

The output is intentionally separate from an existing full_bg directory:

  out_dir/
  |-- metadata.json
  |-- metadata_all.json
  |-- metadata_stat.json
  `-- data/
      `-- 0/
          |-- pcd.npy
          |-- kpst_traj.npy
          `-- kpst_part_id.npy

With --build_cache, the script also invokes KPST_HOI4D_Unit once per split to
materialize the usual cached files:

  kpst_hoi4d_{split}_traj.pkl
  kpst_hoi4d_{split}_traj_balance_4_1.0.pkl
  kpst_hoi4d_{split}_data_unit_0.8_0.02_4096.pkl
  kpst_hoi4d_{split}_data_unit_0.8_0.02_4096_normal_k30.pkl
  kpst_hoi4d_{split}_text.npy
  kpst_hoi4d_{split}_TLN_ScaleTraj.pkl
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

REQUIRED_DATA_FILES = ("pcd.npy", "kpst_traj.npy", "kpst_part_id.npy")


def stable_split(key, train_ratio=0.8, val_ratio=0.1):
    h = hashlib.md5(key.encode("utf-8")).hexdigest()
    r = (int(h[:8], 16) % 1_000_000) / 1_000_000.0
    if r < train_ratio:
        return "train"
    if r < train_ratio + val_ratio:
        return "val"
    return "test"


def load_json(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def source_roots(process_root):
    process_root = Path(process_root)
    for meta_path in sorted(process_root.rglob("metadata_egosoft_demo.json")):
        root = meta_path.parent
        data_dir = root / "data"
        if data_dir.is_dir():
            yield root


def traj_group_key(clip):
    index = str(clip.get("index", "")).rstrip("/")
    action = str(clip.get("action", ""))
    obj = str(clip.get("object", ""))
    return f"{index}|{action}|{obj}"


def clip_part_names(clip):
    if clip.get("kpst_part"):
        return clip["kpst_part"]
    tool = clip.get("tool")
    other = clip.get("other")
    if tool and other:
        return [str(tool), str(other)]
    obj = clip.get("object")
    if obj:
        return [str(obj)]
    return ["body"]


def validate_sample(sample_dir):
    paths = {name: sample_dir / name for name in REQUIRED_DATA_FILES}
    for name, path in paths.items():
        if not path.exists():
            return False, f"missing {name}"
    try:
        pcd = np.load(paths["pcd.npy"], mmap_mode="r")
        traj = np.load(paths["kpst_traj.npy"], mmap_mode="r")
        part = np.load(paths["kpst_part_id.npy"], mmap_mode="r")
    except Exception as exc:
        return False, f"load error: {exc}"

    if pcd.ndim != 2 or pcd.shape[1] < 7 or pcd.shape[0] == 0:
        return False, f"bad pcd shape {pcd.shape}"
    if traj.ndim != 3 or traj.shape[-1] != 3 or traj.shape[0] == 0:
        return False, f"bad traj shape {traj.shape}"
    if part.reshape(-1).shape[0] != traj.shape[0]:
        return False, f"part/traj mismatch {part.shape} vs {traj.shape}"
    return True, ""


def copy_sample(src_dir, dst_dir, mode):
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in sorted(src_dir.iterdir()):
        dst = dst_dir / item.name
        if item.is_dir():
            if mode == "symlink":
                os.symlink(item, dst, target_is_directory=True)
            else:
                shutil.copytree(item, dst, dirs_exist_ok=True)
            continue
        if mode == "symlink":
            os.symlink(item, dst)
        else:
            shutil.copy2(item, dst)


def convert(args):
    in_root = Path(args.input_root)
    out_dir = Path(args.out_dir)
    data_out = out_dir / "data"

    if out_dir.exists() and any(out_dir.iterdir()) and not args.force:
        raise FileExistsError(f"{out_dir} is not empty. Use --force to write into it.")
    if out_dir.exists() and any(out_dir.iterdir()) and args.force and not args.dry_run:
        shutil.rmtree(out_dir)
    if args.dry_run:
        print(f"[dry-run] input: {in_root}")
        print(f"[dry-run] output: {out_dir}")

    metadata = {"train": [], "val": [], "test": []}
    metadata_all = []
    stat = {
        "input_root": str(in_root),
        "output_dir": str(out_dir),
        "copy_mode": args.copy_mode,
        "split": {
            "train_ratio": args.train_ratio,
            "val_ratio": args.val_ratio,
            "test_ratio": 1.0 - args.train_ratio - args.val_ratio,
        },
        "per_split": {"train": 0, "val": 0, "test": 0},
        "per_source": {},
        "skipped": [],
    }

    if not args.dry_run:
        data_out.mkdir(parents=True, exist_ok=True)

    next_id = 0
    roots = list(source_roots(in_root))
    if not roots:
        raise FileNotFoundError(f"No metadata_egosoft_demo.json + data/ roots found under {in_root}")

    for src_root in roots:
        src_key = str(src_root.relative_to(in_root))
        src_meta = load_json(src_root / "metadata_egosoft_demo.json")
        stat["per_source"][src_key] = {"total": len(src_meta), "added": 0, "skipped": 0}

        for clip in src_meta:
            src_id = int(clip["id"])
            sample_dir = src_root / "data" / str(src_id)
            ok, reason = validate_sample(sample_dir)
            if not ok:
                stat["per_source"][src_key]["skipped"] += 1
                stat["skipped"].append({
                    "source": src_key,
                    "source_id": src_id,
                    "reason": reason,
                })
                continue

            split_key = traj_group_key(clip)
            split = stable_split(split_key, args.train_ratio, args.val_ratio)
            new_id = next_id
            next_id += 1

            entry = {
                "id": new_id,
                "index": clip.get("index", ""),
                "action": clip.get("action", ""),
                "object": clip.get("object", ""),
                "img": clip.get("st", clip.get("img", 0)),
                "kpst_part": clip_part_names(clip),
                "source": src_key,
                "source_id": src_id,
                "task_description": clip.get("task_description", ""),
                "st": clip.get("st", None),
                "ed": clip.get("ed", None),
                "seq_index": clip.get("seq_index", None),
            }

            metadata[split].append(entry)
            metadata_all.append(dict(entry, split=split))
            stat["per_split"][split] += 1
            stat["per_source"][src_key]["added"] += 1

            if not args.dry_run:
                copy_sample(sample_dir, data_out / str(new_id), args.copy_mode)

    stat["total_added"] = len(metadata_all)
    stat["total_skipped"] = len(stat["skipped"])

    if not args.dry_run:
        save_json(metadata, out_dir / "metadata.json")
        save_json(metadata_all, out_dir / "metadata_all.json")
        save_json(stat, out_dir / "metadata_stat.json")

    print("[convert] done")
    print("  input :", in_root)
    print("  output:", out_dir)
    print("  added :", stat["total_added"], stat["per_split"])
    print("  skipped:", stat["total_skipped"])
    for src, src_stat in stat["per_source"].items():
        print(f"  source {src}: added={src_stat['added']} skipped={src_stat['skipped']} total={src_stat['total']}")

    return stat


def build_cache(args):
    from openpoints.dataset.kpst_hoi4d.kpst_hoi4d_unit import KPST_HOI4D_Unit

    for split, n_query in (("train", args.train_n_query), ("val", args.eval_n_query), ("test", args.eval_n_query)):
        print(f"[cache] building {split} cache")
        KPST_HOI4D_Unit(
            data_root=args.out_dir,
            processed_root=args.out_dir,
            split=split,
            choose_class=None,
            n_query=n_query,
            voxel_size=args.voxel_size,
            voxel_max=args.voxel_max,
            transform=None,
            variable=False,
            scale_method=args.scale_method,
            unit_r=args.unit_r,
            aug_cluster=[0.7, 0.3, 0.0],
            aug_hand_mask_probe=[0.5, 0.2, 0.3] if split == "train" else [1.0, 0.0, 0.0],
            aug_hand_mask_radius=0.12,
            eval_with_hand=False,
            balance_n_cluster=args.balance_n_cluster,
            balance_temperature=args.balance_temperature,
        )


def parse_args():
    parser = argparse.ArgumentParser("Convert process_data_GT to standalone full_bg-style dataset")
    parser.add_argument("--input_root", type=str, default="/mnt/process_data_GT")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--copy_mode", choices=["copy", "symlink"], default="copy")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument(
        "--cache_only",
        action="store_true",
        help="Skip conversion and only build caches in an existing output directory.",
    )

    parser.add_argument("--build_cache", action="store_true")
    parser.add_argument("--voxel_size", type=float, default=0.02)
    parser.add_argument("--voxel_max", type=int, default=4096)
    parser.add_argument("--unit_r", type=float, default=0.8)
    parser.add_argument("--balance_n_cluster", type=int, default=4)
    parser.add_argument("--balance_temperature", type=float, default=1.0)
    parser.add_argument("--scale_method", choices=["TLN", "TDN", "SDN"], default="TLN")
    parser.add_argument("--train_n_query", type=int, default=128)
    parser.add_argument("--eval_n_query", type=int, default=512)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.train_ratio < 0 or args.val_ratio < 0 or args.train_ratio + args.val_ratio > 1:
        raise ValueError("Need train_ratio >= 0, val_ratio >= 0, train_ratio + val_ratio <= 1.")
    if args.cache_only:
        metadata_path = Path(args.out_dir) / "metadata.json"
        if args.dry_run:
            print(f"[convert] cache_only dry-run: would read {metadata_path}")
        elif not metadata_path.exists():
            raise FileNotFoundError(f"cache_only needs an existing converted dataset: {metadata_path}")
    else:
        convert(args)
    if (args.build_cache or args.cache_only) and not args.dry_run:
        build_cache(args)


if __name__ == "__main__":
    main()
