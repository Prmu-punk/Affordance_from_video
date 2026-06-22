import argparse
from contextlib import nullcontext
import os
import pickle
import sys

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from openpoints.dataset import build_dataset_from_cfg
from openpoints.models import build_model_from_cfg
from openpoints.utils import EasyConfig
from openpoints.transforms import build_transforms_from_cfg
from util import enable_fast_fp32


DEFAULT_CKPT = (
    "log/kpst_hoi4d/train-EarlyRegPNX-b-20260521232229--KF8tJBHTECjfSjEbq45dJp/"
    "checkpoint/ckpt_best_train-EarlyRegPNX-b-20260521232229--KF8tJBHTECjfSjEbq45dJp.pth"
)


def _load_state_dict(path):
    ckpt = torch.load(path, map_location="cpu")
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    elif isinstance(ckpt, dict) and "model" in ckpt:
        state = ckpt["model"]
    else:
        state = ckpt
    if all(k.startswith("module.") for k in state.keys()):
        state = {k[len("module."):]: v for k, v in state.items()}
    return state


def _to_device(batch, device):
    out = {}
    for key, value in batch.items():
        if key == "pack":
            out[key] = {
                k: v.to(device, non_blocking=True).float() if torch.is_tensor(v) else v
                for k, v in value.items()
            }
        elif torch.is_tensor(value):
            out[key] = value.to(device, non_blocking=True).float()
        else:
            out[key] = value
    return out


def _build_dataset(cfg, split):
    if split not in cfg.datatransforms and split in ["val", "test"]:
        trans_split = "val"
    else:
        trans_split = split

    transform = build_transforms_from_cfg(trans_split, cfg.datatransforms)

    if split not in cfg.dataset and split in ["val", "test"]:
        dataset_split = "test" if split == "val" else "val"
    else:
        dataset_split = split

    split_cfg = cfg.dataset.get(dataset_split, EasyConfig())
    if split_cfg.get("split", None) is None:
        split_cfg.split = split
    split_cfg.transform = transform
    return build_dataset_from_cfg(cfg.dataset.common, split_cfg)


def _autocast(enabled, device):
    if not enabled or device.type != "cuda":
        return nullcontext()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def _restore_rgb(x, cfg):
    rgb = x[:, :3].detach().cpu().numpy()
    kwargs = cfg.datatransforms.get("kwargs", {})
    mean = np.asarray(kwargs.get("color_mean", [0.0, 0.0, 0.0]), dtype=np.float32)
    std = np.asarray(kwargs.get("color_std", [1.0, 1.0, 1.0]), dtype=np.float32)
    rgb = rgb * std + mean
    return np.clip(rgb, 0.0, 1.0)


def _best_sample_idx(pred, target):
    # pred: (M, Q, L, 3), target: (Q, L, 3)
    dist = np.linalg.norm(pred - target[None], axis=-1).mean(axis=(1, 2))
    return int(np.argmin(dist)), dist


def main():
    enable_fast_fp32()
    parser = argparse.ArgumentParser("Run KPST inference on one cached dataset sample")
    parser.add_argument("--cfg", default="cfg/kpst_hoi4d/EarlyRegPNX-b.yaml")
    parser.add_argument("--ckpt", default=DEFAULT_CKPT)
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--idx", type=int, default=0)
    parser.add_argument("--num_sample", type=int, default=5, help="M: number of stochastic trajectory samples")
    parser.add_argument("--inference_steps", type=int, default=None, help="DDIM steps; defaults to checkpoint config")
    parser.add_argument("--amp", action="store_true", help="Run inference under CUDA autocast")
    parser.add_argument("--out_dir", default="results/vis_kpst_sample")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    cfg = EasyConfig()
    cfg.load(args.cfg, recursive=True)
    cfg.inference_num = args.num_sample

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Run this on a GPU node or pass --device cpu if your ops support it.")

    dataset = _build_dataset(cfg, args.split)

    if args.idx < 0 or args.idx >= len(dataset):
        raise IndexError(f"--idx must be in [0, {len(dataset) - 1}], got {args.idx}")

    sample = dataset[args.idx]
    batch = torch.utils.data.default_collate([sample])
    batch = _to_device(batch, device)

    model = build_model_from_cfg(cfg.model)
    missing, unexpected = model.load_state_dict(_load_state_dict(args.ckpt), strict=False)
    print(f"loaded ckpt: {args.ckpt}")
    print(f"missing keys: {len(missing)}, unexpected keys: {len(unexpected)}")
    model = model.to(device).eval()

    pos = batch["pos"]
    feat = torch.cat([batch["x"], batch["normal"]], dim=-1)
    text_feat = batch["text_feat"]
    dtraj = batch["dtraj"]
    query = dtraj[:, :, 0, :].contiguous()

    with torch.inference_mode(), _autocast(args.amp, device):
        pred_future = model.inference(
            pos,
            feat,
            text_feat,
            query,
            num_sample=args.num_sample,
            num_inference_steps=args.inference_steps,
        )

    # model.inference returns (B, Q, M, L, 3). vis_exec expects (M, Q, T, 3)
    pred_future = pred_future[0].permute(1, 0, 2, 3).detach().cpu().numpy()
    query_np = query[0].detach().cpu().numpy()
    query_first = np.repeat(query_np[None, :, None, :], pred_future.shape[0], axis=0)
    traj_prediction = np.concatenate([query_first, pred_future], axis=2)

    target_future = dtraj[0, :, 1:, :].detach().cpu().numpy()
    min_ade_idx, ade_per_sample = _best_sample_idx(pred_future, target_future)

    xyz = pos[0].detach().cpu().numpy()
    rgb = _restore_rgb(batch["x"][0], cfg)
    pcd = np.concatenate([xyz, rgb], axis=1).astype(np.float32)

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, "robot_exec.pkl")
    result = {
        "pcd": pcd,
        "traj_prediction": traj_prediction.astype(np.float32),
        "traj_target": dtraj[0].detach().cpu().numpy().astype(np.float32),
        "gripper_3d_pos": query_np.mean(axis=0).astype(np.float32),
        "motion_plan": [],
        "model": args.ckpt,
        "description": f"{args.split} sample {args.idx}",
        "inference_num": args.num_sample,
        "min_ade_idx": min_ade_idx,
        "ade_per_sample": ade_per_sample.astype(np.float32),
        "split": args.split,
        "idx": args.idx,
        "metadata": dataset.metadata[args.idx],
    }
    with open(out_path, "wb") as f:
        pickle.dump(result, f)

    print(f"saved: {out_path}")
    print(f"traj_prediction shape: {traj_prediction.shape} = (M, Q, T, 3)")
    print(f"pcd shape: {pcd.shape} = (N, 6)")
    print(f"best visualized sample idx: {min_ade_idx}")


if __name__ == "__main__":
    main()
