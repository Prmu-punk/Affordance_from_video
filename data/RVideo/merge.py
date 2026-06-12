import argparse
import json
import copy
import os
import pdb
import numpy as np


def get_traj_name(index: str) -> str:
    """
    从 index 里取最后一级目录名，比如 '.../traj_032' -> 'traj_032'
    """
    return index.rstrip('/').split('/')[-1]


if __name__ == "__main__":

    parser = argparse.ArgumentParser('TAP-KPST Label Extraction (Merge Soft into HOI4D)')
    parser.add_argument('--hoi4d_dir', type=str, default='/home/ycb/HOI4D_KPST')
    parser.add_argument('--egosoft_dir', type=str, default='./Soft_KPST')
    parser.add_argument('--val_ratio', type=float, default=0.1, help='ratio of traj instances used for val')
    parser.add_argument('--test_ratio', type=float, default=0.1, help='ratio of traj instances used for test')
    parser.add_argument('--print_every', type=int, default=200, help='print progress every N clips')
    parser.add_argument('--debug', action='store_true', help='enter pdb when a clip is matched (debug)')
    args = parser.parse_args()

    # -------------------------
    # Load HOI4D metadata (+ backup logic)
    # -------------------------
    if os.path.exists(os.path.join(args.hoi4d_dir, 'metadata_hoi4d_org.json')):
        hoi4d_metadata = json.load(open(os.path.join(args.hoi4d_dir, 'metadata_hoi4d_org.json'), "rb"))
        hoi4d_metadata_stat = json.load(open(os.path.join(args.hoi4d_dir, 'metadata_stat_hoi4d_org.json'), "rb"))
        print("[INFO] Using HOI4D original backups: metadata_hoi4d_org.json / metadata_stat_hoi4d_org.json")
    else:
        hoi4d_metadata = json.load(open(os.path.join(args.hoi4d_dir, 'metadata.json'), "rb"))
        hoi4d_metadata_stat = json.load(open(os.path.join(args.hoi4d_dir, 'metadata_stat.json'), "rb"))
        print("[INFO] Using HOI4D current: metadata.json / metadata_stat.json (no *_org backups found)")

    # -------------------------
    # Determine max HOI4D id (for offset)
    # -------------------------
    max_idx_fp = os.path.join(args.hoi4d_dir, 'max_idx_hoi4d_org.npy')
    if os.path.exists(max_idx_fp):
        hoi4d_fold_idx_max = int(np.load(max_idx_fp)[0])
        print(f"[INFO] Loaded max HOI4D id from {max_idx_fp}: {hoi4d_fold_idx_max}")
    else:
        hoi4d_fold_idx = os.listdir(os.path.join(args.hoi4d_dir, 'data'))
        hoi4d_fold_idx = [int(x) for x in hoi4d_fold_idx if str(x).isdigit()]
        hoi4d_fold_idx_max = max(hoi4d_fold_idx) if len(hoi4d_fold_idx) > 0 else -1
        np.save(max_idx_fp, np.array([hoi4d_fold_idx_max]))
        print(f"[INFO] Computed max HOI4D id from data/: {hoi4d_fold_idx_max} (saved to {max_idx_fp})")

    st_soft_idx = hoi4d_fold_idx_max + 1
    print(f"[INFO] Soft id offset st_soft_idx = {st_soft_idx} (new_id = soft_id + offset)")

    # -------------------------
    # Load Soft metadata
    # -------------------------
    soft_meta_fp = os.path.join(args.egosoft_dir, 'metadata_egosoft_demo.json')
    soft_metadata = json.load(open(soft_meta_fp, "rb"))
    print(f"[INFO] Loaded Soft metadata: {soft_meta_fp}, num_clips={len(soft_metadata)}")

    # -------------------------
    # Split by traj instance name (traj_032, traj_033, ...)
    # deterministically: sort + tail for val/test
    # -------------------------
    all_traj = sorted({get_traj_name(s['index']) for s in soft_metadata})
    n = len(all_traj)
    if n == 0:
        raise RuntimeError("No traj instances found in soft_metadata. Check sclip['index'] format.")

    n_test = int(round(n * args.test_ratio))
    n_val = int(round(n * args.val_ratio))

    # ensure at least 1 in val/test if ratios > 0 and data allows
    if args.test_ratio > 0:
        n_test = max(1, n_test)
    if args.val_ratio > 0:
        n_val = max(1, n_val)

    # avoid overflow: keep at least 1 for train if possible
    if n_test + n_val >= n:
        # shrink to something reasonable
        n_test = 1 if args.test_ratio > 0 else 0
        n_val = 1 if args.val_ratio > 0 else 0
        if n_test + n_val >= n:
            # if still too small dataset, put everything into train
            n_test, n_val = 0, 0

    test_traj = set(all_traj[-n_test:]) if n_test > 0 else set()
    val_traj = set(all_traj[-(n_test + n_val):-n_test]) if n_val > 0 else set()
    train_traj = set(all_traj[:-(n_test + n_val)]) if (n_test + n_val) > 0 else set(all_traj)

    print(f"[SPLIT] total traj={n}, train={len(train_traj)}, val={len(val_traj)}, test={len(test_traj)}")
    if len(val_traj) > 0:
        print(f"[SPLIT] val traj (first 10): {sorted(list(val_traj))[:10]}")
    if len(test_traj) > 0:
        print(f"[SPLIT] test traj (first 10): {sorted(list(test_traj))[:10]}")

    def decide_split(index: str) -> str:
        tname = get_traj_name(index)
        if tname in test_traj:
            return 'test'
        if tname in val_traj:
            return 'val'
        return 'train'

    # -------------------------
    # Merge
    # -------------------------
    metadata = copy.deepcopy(hoi4d_metadata)
    metadata_stat = copy.deepcopy(hoi4d_metadata_stat)

    stat_soft_data = {'train': 0, 'val': 0, 'test': 0}
    n_total = 0
    n_matched = 0
    n_missing_src_dir = 0

    for sclip in soft_metadata:
        n_total += 1
        if args.print_every > 0 and (n_total % args.print_every == 0):
            print(f"[PROGRESS] processed={n_total}, merged={n_matched}, per_split={stat_soft_data}")

        split = decide_split(sclip['index'])

        clip = {
            'id': sclip['id'] + st_soft_idx,
            'index': sclip['index'],
            'action': sclip.get('action', ''),
            'object': sclip.get('object', ''),
            'img': sclip.get('st', ''),
            'kpst_part': ['body']
        }

        if args.debug:
            print(f"[DEBUG] merge: soft_id={sclip['id']} -> new_id={clip['id']} split={split} index={sclip['index']}")
            pdb.set_trace()

        # append metadata
        metadata[split].append(clip)

        # copy files
        source_fp = os.path.join(args.egosoft_dir, 'data', str(sclip['id']))
        target_fp = os.path.join(args.hoi4d_dir, 'data', str(clip['id']))
        os.makedirs(target_fp, exist_ok=True)

        if not os.path.isdir(source_fp):
            n_missing_src_dir += 1
            print(f"[WARN] source folder missing: {source_fp} (skip copy, but metadata appended)")
        else:
            # safer than cp {src}/* (works even if empty)
            os.system(f'cp -a "{source_fp}/." "{target_fp}/"')

        stat_soft_data[split] += 1
        n_matched += 1

    # -------------------------
    # Final report
    # -------------------------
    print("\n========== MERGE REPORT ==========")
    print(f"[REPORT] Soft clips total:        {n_total}")
    print(f"[REPORT] Soft clips merged:       {n_matched}")
    print(f"[REPORT] Added train/val/test:    {stat_soft_data}")
    print(f"[REPORT] Missing source folders:  {n_missing_src_dir}")
    print("==================================\n")

    pdb.set_trace()
    # -------------------------
    # Write stat + backup originals (only once)
    # -------------------------
    metadata_stat['soft_data_stat'] = stat_soft_data

    if not os.path.exists(os.path.join(args.hoi4d_dir, 'metadata_hoi4d_org.json')):
        os.system(
            f'mv "{os.path.join(args.hoi4d_dir, "metadata.json")}" '
            f'"{os.path.join(args.hoi4d_dir, "metadata_hoi4d_org.json")}"'
        )
        print("[INFO] Backed up metadata.json -> metadata_hoi4d_org.json")

    if not os.path.exists(os.path.join(args.hoi4d_dir, 'metadata_stat_hoi4d_org.json')):
        os.system(
            f'mv "{os.path.join(args.hoi4d_dir, "metadata_stat.json")}" '
            f'"{os.path.join(args.hoi4d_dir, "metadata_stat_hoi4d_org.json")}"'
        )
        print("[INFO] Backed up metadata_stat.json -> metadata_stat_hoi4d_org.json")

    # write new metadata
    fp = os.path.join(args.hoi4d_dir, 'metadata.json')
    json.dump(metadata, open(fp, 'w'), indent=4)
    print(f"[INFO] Wrote merged metadata: {fp}")

    fp = os.path.join(args.hoi4d_dir, 'metadata_stat.json')
    json.dump(metadata_stat, open(fp, 'w'), indent=4)
    print(f"[INFO] Wrote merged metadata_stat: {fp}")
