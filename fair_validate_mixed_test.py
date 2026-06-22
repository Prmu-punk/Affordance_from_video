import argparse
import os
from collections import OrderedDict

import torch

from openpoints.dataset import build_dataloader_from_cfg
from openpoints.models import build_model_from_cfg
from openpoints.utils import cal_model_parm_nums, set_random_seed
from util import load_easyconfig_from_yaml
from engine import _autocast, _prepare_batch, stochastic_eval, validate
from tqdm import tqdm


def _resolve_cfg_path(args):
    if args.cfg:
        return args.cfg
    if not args.ckpt:
        raise ValueError("--cfg is required when --ckpt is not provided")
    run_dir = os.path.dirname(os.path.dirname(args.ckpt))
    cfg_path = os.path.join(run_dir, "cfg.yaml")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"Could not infer cfg.yaml from ckpt: {cfg_path}")
    return cfg_path


def _pick_state_dict(ckpt, use_ema):
    if not isinstance(ckpt, dict):
        return ckpt, "raw"
    has_ema = isinstance(ckpt.get("ema"), dict)
    if use_ema == "true" and not has_ema:
        raise KeyError("--use_ema true was requested, but the checkpoint has no 'ema' state")
    if has_ema and use_ema in ("auto", "true"):
        return ckpt["ema"], "ema"
    if "model" in ckpt:
        return ckpt["model"], "model"
    if "state_dict" in ckpt:
        return ckpt["state_dict"], "state_dict"
    return ckpt, "raw"


def _normalize_state_prefix(state_dict, model):
    model_keys = list(model.state_dict().keys())
    state_keys = list(state_dict.keys())
    if not model_keys or not state_keys:
        return state_dict

    model_has_module = model_keys[0].startswith("module.")
    state_has_module = state_keys[0].startswith("module.")
    if model_has_module == state_has_module:
        return state_dict

    fixed = OrderedDict()
    if state_has_module:
        for key, value in state_dict.items():
            fixed[key[7:] if key.startswith("module.") else key] = value
    else:
        for key, value in state_dict.items():
            fixed[f"module.{key}"] = value
    return fixed


def load_model(cfg, ckpt_path, device, use_ema):
    if not cfg.model.get("criterion_args", False):
        cfg.model.criterion_args = cfg.criterion_args
    if cfg.model.get("in_channels", None) is None:
        if cfg.model.get("encoder_args", None) is not None:
            cfg.model.in_channels = cfg.model.encoder_args.in_channels

    model = build_model_from_cfg(cfg.model)
    model_size = cal_model_parm_nums(model) / 1e6

    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict, state_name = _pick_state_dict(ckpt, use_ema)
    state_dict = _normalize_state_prefix(state_dict, model)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    model = model.to(device).eval()

    epoch = ckpt.get("epoch", None) if isinstance(ckpt, dict) else None
    best_val_ade = ckpt.get("best_val_ade", None) if isinstance(ckpt, dict) else None
    print(f"loaded ckpt: {ckpt_path}")
    print(f"loaded state: {state_name}, epoch={epoch}, best_val_ade={best_val_ade}")
    print(f"model size: {model_size:.4f} M")
    print(f"missing keys: {len(missing)}, unexpected keys: {len(unexpected)}")
    if missing:
        print("first missing keys:", missing[:5])
    if unexpected:
        print("first unexpected keys:", unexpected[:5])
    return model


def prepare_cfg(args):
    cfg = load_easyconfig_from_yaml(_resolve_cfg_path(args))
    cfg.distributed = False
    cfg.world_size = 1
    cfg.rank = 0
    cfg.mp = False
    cfg.sync_bn = False
    cfg.inference_num = args.inference_num
    cfg.val_batch_size = args.batch_size
    if cfg.get("seed", None) is None:
        cfg.seed = 42

    if cfg.model.get("cvae_args", None) is not None:
        if cfg.model.cvae_args.get("scale_method", None) is not None:
            cfg.dataset.common.scale_method = cfg.model.cvae_args.scale_method
        if cfg.model.cvae_args.get("vae_args", None) is not None:
            scale_cls_range = cfg.model.cvae_args.vae_args.get("scale_cls_range", None)
            if scale_cls_range is not None:
                cfg.dataset.common.scale_cls_range = scale_cls_range
    return cfg



def validate_with_inference_steps(model, val_loader, cfg, device, num_inference_steps):
    m = model.module if hasattr(model, "module") else model
    m.eval()
    ade_sum = None
    fde_sum = None
    metric_count = 0

    iterator = tqdm(enumerate(val_loader), total=len(val_loader))
    for _, data in iterator:
        batch = _prepare_batch(data, device)
        query = batch["dtraj"][:, :, 0, :].contiguous()
        target = batch["dtraj"][:, :, 1:, :].contiguous()
        with torch.inference_mode():
            with _autocast(cfg, device):
                traj_prediction = m.inference(
                    batch["pos"],
                    batch["feat"],
                    batch["text_feat"],
                    query,
                    num_sample=cfg.inference_num,
                    num_inference_steps=num_inference_steps,
                )
            ade_stochastic, fde_stochastic = stochastic_eval(traj_prediction, target, method="mean")
            if ade_sum is None:
                ade_sum = ade_stochastic.detach().clone()
                fde_sum = fde_stochastic.detach().clone()
            else:
                ade_sum.add_(ade_stochastic.detach())
                fde_sum.add_(fde_stochastic.detach())
        metric_count += 1

    if metric_count == 0:
        return 0.0, 0.0
    return (ade_sum / metric_count).item(), (fde_sum / metric_count).item()

def main():
    parser = argparse.ArgumentParser("Fair full-split KPST ADE/FDE evaluation")
    parser.add_argument("--cfg", default=None, help="Config yaml. If omitted, inferred from --ckpt run directory.")
    parser.add_argument("--ckpt", required=True, help="Checkpoint path to evaluate.")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--inference_num", type=int, default=10)
    parser.add_argument("--num_inference_steps", type=int, default=None, help="DDIM denoising steps for diffusion models; default uses the model default")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--use_ema", default="auto", choices=["auto", "true", "false"])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this evaluation path, but torch.cuda.is_available() is false")

    cfg = prepare_cfg(args)
    set_random_seed(cfg.seed, deterministic=cfg.get("deterministic", False))
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else 0)
    model = load_model(cfg, args.ckpt, device, args.use_ema)

    loader = build_dataloader_from_cfg(
        cfg.val_batch_size,
        cfg.dataset,
        cfg.dataloader,
        datatransforms_cfg=cfg.datatransforms,
        split=args.split,
        distributed=False,
    )

    print(f"split: {args.split}")
    print(f"dataset length: {len(loader.dataset)}")
    print(f"batch_size: {cfg.val_batch_size}")
    print(f"inference_num: {cfg.inference_num}")
    print(f"num_inference_steps: {args.num_inference_steps if args.num_inference_steps is not None else 'model_default'}")
    if args.num_inference_steps is None:
        ade, fde = validate(model, loader, cfg, ema=None, method="mean", device=device, rank=0)
    else:
        ade, fde = validate_with_inference_steps(model, loader, cfg, device, args.num_inference_steps)
    print(f"FAIR_{args.split.upper()}_ADE={ade:.6f}")
    print(f"FAIR_{args.split.upper()}_FDE={fde:.6f}")


if __name__ == "__main__":
    main()
