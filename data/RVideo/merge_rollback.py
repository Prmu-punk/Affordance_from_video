#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
python /home/ljx/文档/work/general_flow/data/RVideo/merge_rollback.py \
  --hoi4d_dir /home/ljx/文档/work/general_flow/process_data/full_bg \
  --dry_run

"""



import json
import shutil
from pathlib import Path
from datetime import datetime

def load_json(p: Path):
    with p.open("rb") as f:
        return json.load(f)

def save_json(obj, p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def collect_ids(meta: dict):
    ids = set()
    for sp in ["train", "val", "test"]:
        for c in meta.get(sp, []):
            if isinstance(c, dict) and "id" in c:
                try:
                    ids.add(int(c["id"]))
                except Exception:
                    pass
    return ids

def main():
    import argparse
    parser = argparse.ArgumentParser("Rollback egosoft merge in HOI4D dir using *_hoi4d_org backups")
    parser.add_argument("--hoi4d_dir", type=str, required=True)
    parser.add_argument("--dry_run", action="store_true", help="Only print what would be moved/restored")
    args = parser.parse_args()

    hoi4d_dir = Path(args.hoi4d_dir)
    data_dir = hoi4d_dir / "data"

    org_meta_fp = hoi4d_dir / "metadata_hoi4d_org.json"
    org_stat_fp = hoi4d_dir / "metadata_stat_hoi4d_org.json"
    cur_meta_fp = hoi4d_dir / "metadata.json"
    cur_stat_fp = hoi4d_dir / "metadata_stat.json"

    if not org_meta_fp.exists():
        raise FileNotFoundError(f"Backup not found: {org_meta_fp}")
    if not cur_meta_fp.exists():
        raise FileNotFoundError(f"Current metadata not found: {cur_meta_fp}")

    org_meta = load_json(org_meta_fp)
    cur_meta = load_json(cur_meta_fp)

    org_ids = collect_ids(org_meta)
    cur_ids = collect_ids(cur_meta)

    added_ids = sorted(list(cur_ids - org_ids))
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    rollback_dir = hoi4d_dir / f"rollback_removed_data_{ts}"
    rollback_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Info] HOI4D dir: {hoi4d_dir}")
    print(f"[Info] Found added clip ids (to remove): {len(added_ids)}")
    if len(added_ids) > 0:
        print(f"       example ids: {added_ids[:10]}{' ...' if len(added_ids) > 10 else ''}")

    # Move data folders
    moved = 0
    missing = 0
    for cid in added_ids:
        src = data_dir / str(cid)
        if src.exists():
            dst = rollback_dir / str(cid)
            if args.dry_run:
                print(f"[DryRun] move {src} -> {dst}")
            else:
                shutil.move(str(src), str(dst))
            moved += 1
        else:
            missing += 1

    print(f"[Info] data/ folders moved: {moved}, missing folders: {missing}")
    print(f"[Info] rollback dir: {rollback_dir}")

    # Restore metadata files from backups
    if args.dry_run:
        print(f"[DryRun] restore {cur_meta_fp} <- {org_meta_fp}")
        if org_stat_fp.exists():
            print(f"[DryRun] restore {cur_stat_fp} <- {org_stat_fp}")
        else:
            print(f"[Warn] backup stat not found: {org_stat_fp} (metadata_stat.json will be left as-is)")
    else:
        shutil.copy2(str(org_meta_fp), str(cur_meta_fp))
        if org_stat_fp.exists():
            shutil.copy2(str(org_stat_fp), str(cur_stat_fp))

    print("[Done] Rollback finished.")
    print("      If you want to undo the rollback, move folders back from rollback_dir and restore metadata.json accordingly.")

if __name__ == "__main__":
    main()
