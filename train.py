import argparse
import yaml
import os
import pdb
import logging

import numpy as np


import torch, torch.nn as nn
from torch import distributed as dist
from torch import multiprocessing as mp
from torch.utils.tensorboard import SummaryWriter

from openpoints.utils import set_random_seed, save_checkpoint, load_checkpoint, load_checkpoint_inv, resume_checkpoint, setup_logger_dist, \
    cal_model_parm_nums, Wandb
from openpoints.utils import EasyConfig, dist_utils, find_free_port, generate_exp_directory, resume_exp_directory, Wandb

from openpoints.models import build_model_from_cfg
from openpoints.dataset import build_dataloader_from_cfg
from openpoints.optim import build_optimizer_from_cfg
from openpoints.scheduler import build_scheduler_from_cfg
from engine import train_one_epoch, validate, get_train_loss, ModelEMA
from util import enable_fast_fp32

from torch.utils.data import Subset, DataLoader
from torch.utils.data.distributed import DistributedSampler


import os
import torch
import logging



# torch.backends.cuda.enable_flash_sdp(True)
# torch.backends.cuda.enable_mem_efficient_sdp(True)
# torch.backends.cuda.enable_math_sdp(False)


# torch.backends.cuda.enable_flash_sdp(True)
# torch.backends.cuda.enable_mem_efficient_sdp(True)
# torch.backends.cuda.enable_math_sdp(False)  # math 最慢
# torch.backends.cuda.matmul.allow_tf32 = True
# torch.set_float32_matmul_precision("high")

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"     # 如果你不需要自动下载模型，强烈建议
# 每个 rank 用独立 cache，避免文件锁互相等
os.environ["HF_HOME"] = f"/tmp/hf_cache_uid{os.getuid()}_rank{os.environ.get('RANK','0')}"



import  datetime


# def dlog(msg, rank=None, flush=True):
#     """统一格式的 debug log"""
#     ts = datetime.datetime.now().strftime("%m/%d %H:%M:%S")
#     r = rank
#     if r is None:
#         try:
#             r = dist.get_rank()
#         except Exception:
#             r = 0
#     pid = os.getpid()
#     try:
#         dev = torch.cuda.current_device() if torch.cuda.is_available() else -1
#     except Exception:
#         dev = -1
#     print(f"[{ts}][rank {r}][pid {pid}][cuda {dev}] {msg}", flush=flush)

# def dbarrier(tag):
#     """barrier 前后打点，定位卡在哪个 collective"""
#     if not dist.is_available() or not dist.is_initialized():
#         return
#     dlog(f"--> barrier enter: {tag}")
#     dist.barrier()
#     dlog(f"<-- barrier exit : {tag}")


def _strip_prefix_if_present(state_dict, prefix="module."):
    """把 checkpoint 里的 'module.' 前缀去掉（当模型还没包 DDP 时很常见）"""
    if not isinstance(state_dict, dict) or len(state_dict) == 0:
        return state_dict
    keys = list(state_dict.keys())
    if all(k.startswith(prefix) for k in keys):
        return {k[len(prefix):]: v for k, v in state_dict.items()}
    return state_dict

def load_checkpoint_to_model(model, ckpt_path, strict=False, map_location="cpu"):
    print("ckpt_path", ckpt_path)
    assert os.path.isfile(ckpt_path), f"Checkpoint not found: {ckpt_path}"
    ckpt = torch.load(ckpt_path, map_location=map_location)

    # 兼容不同保存字段
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    elif isinstance(ckpt, dict) and "model" in ckpt:
        state = ckpt["model"]
    else:
        state = ckpt  # 有些人直接 torch.save(model.state_dict())

    # 先尝试去掉 module. 前缀再 load
    state_no_module = _strip_prefix_if_present(state, "module.")

    missing, unexpected = model.load_state_dict(state_no_module, strict=strict)
    logging.info(f"[resume] loaded model from: {ckpt_path}")
    logging.info(f"[resume] strict={strict}, missing={len(missing)}, unexpected={len(unexpected)}")
    if len(missing) < 20:
        logging.info(f"[resume] missing keys: {missing}")
    if len(unexpected) < 20:
        logging.info(f"[resume] unexpected keys: {unexpected}")

    return ckpt  # 后面要用来恢复 epoch/optimizer 等


@torch.no_grad()
def load_ema_state(ema, ckpt):
    if ema is None:
        return
    if not isinstance(ckpt, dict) or ckpt.get("ema", None) is None:
        for _, param, shadow in ema._entries:
            shadow.copy_(param.detach())
        logging.info("[resume] EMA state not found; reset EMA from resumed model")
        return

    ema_state = ckpt["ema"]
    loaded = 0
    missing = []
    for key, param, shadow in ema._entries:
        value = ema_state.get(key, None)
        if value is None:
            missing.append(key)
            shadow.copy_(param.detach())
            continue
        shadow.copy_(value.to(device=shadow.device, dtype=shadow.dtype))
        loaded += 1

    logging.info(f"[resume] loaded EMA state: {loaded}/{len(ema.shadow)} tensors")
    if missing and len(missing) < 20:
        logging.info(f"[resume] EMA missing keys: {missing}")


@torch.inference_mode()
def compute_val_loss(model, loader, device, max_batches=10):
    model.eval()

    sums = None
    counts = None

    for idx, data in enumerate(loader):
        if max_batches is not None and idx >= max_batches:
            break

        for key in list(data.keys()):
            if key == "pack":
                continue
            data[key] = data[key].to(device, non_blocking=True).float()

        if "pack" in data:
            for k in data["pack"].keys():
                data["pack"][k] = data["pack"][k].to(device, non_blocking=True).float()

        pos = data["pos"]
        feat = data["x"]
        feat = torch.concat([feat, pos], dim=-1)

        text_feat = data["text_feat"]
        dtraj = data["dtraj"]

        loss_pack = model(pos, feat, text_feat, dtraj, pack=data.get("pack", None))

        for k, v in loss_pack.items():
            if torch.is_tensor(v):
                v = v.detach()
                if v.ndim != 0:
                    v = v.mean()
            else:
                v = torch.tensor(float(v), device=device)
            if sums is None:
                sums, counts = {}, {}
            if k in sums:
                sums[k].add_(v)
            else:
                sums[k] = v.clone()
            counts[k] = counts.get(k, 0) + 1

    if sums is None:
        return {}
    return {k: (v / max(counts.get(k, 0), 1)).item() for k, v in sums.items()}



def main_train(gpu, cfg, profile=False):
    enable_fast_fp32()

    ######################################### Init #########################################

    if cfg.distributed:
        if cfg.mp:
            cfg.rank = gpu
        dist.init_process_group(backend=cfg.dist_backend,
                                init_method=cfg.dist_url,
                                world_size=cfg.world_size,
                                rank=cfg.rank)
        dist.barrier()


        # dlog("init_process_group done", cfg.rank)
        # dbarrier("after_init")


    # logger
    setup_logger_dist(cfg.log_path, cfg.rank, name=cfg.dataset.common.NAME)
    if cfg.rank == 0 :
        Wandb.launch(cfg, cfg.wandb.use_wandb)
        writer = SummaryWriter(log_dir=cfg.run_dir)
    else:
        writer = None
    set_random_seed(cfg.seed + cfg.rank, deterministic=cfg.deterministic)
    torch.backends.cudnn.enabled = True
    # logging.info(cfg)

    # if not cfg.model.get('criterion_args', False):
    #     cfg.model.criterion_args = cfg.criterion_args
    
    # if cfg.resume is None:
    #     model = build_model_from_cfg(cfg.model).to(cfg.rank)
    #     model_size = cal_model_parm_nums(model)
    # else:
    #     model = 
    resume_ckpt = None
    start_epoch = 0

    model = build_model_from_cfg(cfg.model)  # 先不要 .to(cfg.rank)，先在 CPU 上 load 更稳
    model_size = cal_model_parm_nums(model)




    ckpt_path = cfg.get("load_path", None) or cfg.get("pretrained_path", None)
    if ckpt_path and cfg.mode != "resume":
        resume_ckpt = load_checkpoint_to_model(
            model,
            ckpt_path,
            strict=False,          # 训练中途/改了一点结构时更稳；你确认结构完全一致可改 True
            map_location="cpu"
        )
        # 常见保存字段：epoch / iter / best_metric 等（不一定有）
        if isinstance(resume_ckpt, dict):
            if "epoch" in resume_ckpt:
                start_epoch = int(resume_ckpt["epoch"]) + 1
            elif "start_epoch" in resume_ckpt:
                start_epoch = int(resume_ckpt["start_epoch"])

    # cfg.start_epoch = start_epoch
    # model = model.to("cuda")
    # net = model.module if hasattr(model, "module") else model
    # ema = ModelEMA(net, decay=getattr(cfg, "ema_decay", 0.9999)) if getattr(cfg, "use_ema", True) else None
    # # ema = ema.to("cuda")

    # # ema = ModelEMA(model, decay=cfg.ema_decay)   # ✅ 此时 model 已在 GPU

    # # logging.info(model)
    # logging.info('Number of params: %.4f M' % (model_size / 1e6))
    # # criterion = build_criterion_from_cfg(cfg.criterion_args).cuda()
    # if cfg.model.get('in_channels', None) is None:
    #     if cfg.model.get('encoder_args', None) is not None:
    #         cfg.model.in_channels = cfg.model.encoder_args.in_channels

    # if cfg.sync_bn:
    #     model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    #     logging.info('Using Synchronized BatchNorm ...')
    # if cfg.distributed:
    #     torch.cuda.set_device(gpu)
    #     model = model.to(gpu)
    #     model = nn.parallel.DistributedDataParallel(
    #         model.cuda(), device_ids=[cfg.rank], output_device=cfg.rank)
    #     logging.info('Using Distributed Data parallel ...')
    
    
    # # optimizer & scheduler
    # optimizer = build_optimizer_from_cfg(model, lr=cfg.lr, **cfg.optimizer)
    # scheduler = build_scheduler_from_cfg(cfg, optimizer)


    cfg.start_epoch = start_epoch

    # ---- 1) 先设置 device（distributed 下每个进程绑定自己的 gpu）----
    if cfg.distributed:
        torch.cuda.set_device(gpu)
        device = torch.device(f"cuda:{gpu}")
    else:
        device = torch.device("cuda:0")

    # ---- 2) model 放到正确 device（不要 model.to("cuda")）----
    model = model.to(device)
    
    # dlog(f"device set to {device}", cfg.rank)
    # ---- 3) SyncBN 必须在 DDP 之前做 ----
    if cfg.sync_bn and cfg.distributed:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        logging.info('Using Synchronized BatchNorm ...')

    # ---- 4) DDP 包装：device_ids/output_device 用 gpu，不要用 cfg.rank ----
    if cfg.distributed:
        model = nn.parallel.DistributedDataParallel(
            model,
            device_ids=[gpu],
            output_device=gpu,
            broadcast_buffers=True,
            find_unused_parameters=False,
        )
        logging.info('Using Distributed Data parallel ...')

        # dlog("DDP wrapped", cfg.rank)
        # dbarrier("after_ddp")

    # ---- 5) EMA：建议 DDP 之后创建，并用 model.module ----
    net = model.module if hasattr(model, "module") else model
    ema = ModelEMA(net, decay=getattr(cfg, "ema_decay", 0.9999)) if getattr(cfg, "use_ema", True) else None

    logging.info('Number of params: %.4f M' % (model_size / 1e6))

    # optimizer & scheduler
    optimizer = build_optimizer_from_cfg(model, lr=cfg.lr, **cfg.optimizer)
    scheduler = build_scheduler_from_cfg(cfg, optimizer)

    if cfg.mode == "resume":
        assert ckpt_path is not None, "mode=resume requires load_path or pretrained_path"
        resume_checkpoint(cfg, model, optimizer, scheduler, pretrained_path=ckpt_path)
        resume_ckpt = torch.load(ckpt_path, map_location="cpu")
        load_ema_state(ema, resume_ckpt)
    elif ckpt_path:
        logging.info(f"[resume] initialized model weights only from: {ckpt_path}")
    else:
        logging.info("Training from scratch")



    # scheduler = None

    # cfg pass 
    if cfg.model.get('cvae_args', None) is not None:
        if cfg.model.cvae_args.get('scale_method', None) is not None:
            cfg.dataset.common.scale_method = cfg.model.cvae_args.scale_method
        if cfg.model.cvae_args.get('vae_args', None) is not None:
            if cfg.model.cvae_args.vae_args.get('scale_cls_range', None) is not None:
                cfg.dataset.common.scale_cls_range = cfg.model.cvae_args.vae_args.scale_cls_range
    
    if cfg.get('datatrainsforms', None) is None:
        cfg.datastransforms = None

    # build dataset
    val_loader = build_dataloader_from_cfg(cfg.get('val_batch_size', cfg.batch_size),
                                           cfg.dataset,
                                           cfg.dataloader,
                                           datatransforms_cfg=cfg.datatransforms,
                                           split='val',
                                           distributed=cfg.distributed,
                                           )
    logging.info(f"length of validation dataset: {len(val_loader.dataset)}")
    train_loader = build_dataloader_from_cfg(cfg.batch_size,
                                             cfg.dataset,
                                             cfg.dataloader,
                                             datatransforms_cfg=cfg.datatransforms,
                                             split='train',
                                             distributed=cfg.distributed,
                                             )
    logging.info(f"length of training dataset: {len(train_loader.dataset)}")
    
    # dlog(f"train_loader built: len={len(train_loader)} num_workers={getattr(train_loader,'num_workers','?')}", cfg.rank)
    # dlog(f"val_loader built:   len={len(val_loader)}", cfg.rank)
    # dbarrier("after_dataloaders")


    traj_length = train_loader.dataset.traj_len if hasattr(
        val_loader.dataset, 'traj_len') else None
    n_query = train_loader.dataset.n_query if hasattr(
        val_loader.dataset, 'n_query') else None
    num_points = train_loader.dataset.num_points if hasattr(
        val_loader.dataset, 'num_points') else None
    logging.info(f"length of trajectory as training affordance: {traj_length}, "
                 f"number of query points for each training sampling: {n_query}, "
                 f"number of points sampled from trainingdataset as model input: {num_points}."
                 )
    cfg.traj_length = traj_length
    cfg.num_points = num_points
    
    ######################################### Train #########################################
    
    # pdb.set_trace()
    # print_scale_traj_pack_stats(train_loader, max_batches=200, name="train")
    # print_scale_traj_pack_stats(val_loader,   max_batches=200, name="val")

    # val_ade, val_fde = validate(model, val_loader, cfg)
    val_ade, val_fde = 10000., 10000.

    logging.info(f'[INIT]: Valid_ADE={val_ade:.4f}, Valid_FDE={val_fde:.4f}')
    best_val_ade = val_ade
    best_corr_val_fde = val_fde
    best_epoch = -1
    
    if cfg.distributed:
        dist.barrier()


    model.zero_grad()


    for epoch in range(cfg.start_epoch, cfg.epochs + 1):
        if cfg.distributed:
            train_loader.sampler.set_epoch(epoch)
        if hasattr(train_loader.dataset, 'epoch'):
            train_loader.dataset.epoch = epoch - 1
        # train_loss_record = train_one_epoch(model, train_loader, optimizer, scheduler, epoch, cfg, ema=ema)
        # dlog(f"epoch {epoch}: calling train_one_epoch", cfg.rank)
        train_loss_record = train_one_epoch(model, train_loader, optimizer, scheduler, epoch, cfg, ema=ema, device=device, rank=cfg.rank)
        # train_loss_record = {"none":1 }
        
        # dlog(f"epoch {epoch}: train_one_epoch returned", cfg.rank)

        # train_loss_record = 0
        lr = optimizer.param_groups[0]['lr']

        is_best = False
        has_val = False
        if epoch < 200: cfg.val_freq = 20
        else: cfg.val_freq = 10


        if epoch % cfg.val_freq == 0 and epoch >0 :

            # if epoch < 
        # if epoch % cfg.val_freq == 0:

            # if epoch < 50:
            #     val_ade, val_fde = validate(model, val_loader, cfg, ema=ema, subset=True)
            # else:
            
            
            
            # val_ade, val_fde = validate(model, val_loader, cfg, ema=ema)

            # if (not cfg.distributed) or (cfg.rank == 0):
            #     val_loss_pack = compute_val_loss(model, val_loader, max_batches=10)
            #     logging.info(
            #         f"[Epoch {epoch}] val_loss={val_loss_pack.get('loss', 0):.4f}, "
            #         f"val_step={val_loss_pack.get('step_loss', 0):.4f}, "
            #         f"val_scale={val_loss_pack.get('scale_loss', 0):.4f}, "
            #         f"val_diff={val_loss_pack.get('diff_loss', 0):.4f}, "
            #         f"val_acc={val_loss_pack.get('acc_loss', 0):.4f}"
            #     )

            # model.train()

            val_ade, val_fde = validate(model, val_loader, cfg, ema=ema, device=device, rank=cfg.rank)

            if cfg.distributed:
                dist.barrier()
            model.train()

            # if (not cfg.distributed) or (cfg.rank == 0):
            #     val_loss_pack = compute_val_loss(model, val_loader, device=device, max_batches=10)
            #     logging.info(
            #         f"[Epoch {epoch}] val_loss={val_loss_pack.get('loss', 0):.4f}, "
            #         f"val_step={val_loss_pack.get('step_loss', 0):.4f}, "
            #         f"val_scale={val_loss_pack.get('scale_loss', 0):.4f}, "
            #         f"val_diff={val_loss_pack.get('diff_loss', 0):.4f}, "
            #         f"val_acc={val_loss_pack.get('acc_loss', 0):.4f}"
            #     )

            # if cfg.distributed:
            #     dist.barrier()

            # model.train()


            # print(model.device())
            # model = model.cpu()
            # val_loader = val_loader.cuda()
            # val_loss_pack = get_train_loss(model, val_loader)  # 这就是你要的 “val_loss”
            # print("val_loss_pack: ", val_loss_pack)
            # 记得如果后面还要训练，确保回到 train 模式
            # model.train()
            is_best = val_ade < best_val_ade
            if is_best:
                best_val_ade = val_ade
                best_corr_val_fde = val_fde
                best_epoch = epoch
                logging.info(f'Find a better ckpt @E{epoch}')
            has_val = True

        train_log = f'[Epoch {epoch}] LR {lr:.6f} '
        for key, value in train_loss_record.items():
            train_log += f'train_{key}={value:.4f}, '
        logging.info(train_log)
        if has_val:
            logging.info(f'[Epoch {epoch}] LR {lr:.6f} '
                        f'valid_ADE={val_ade:.4f}, valid_FDE={val_fde:.4f}, best_ADE={best_val_ade:.4f}, save_FDE={best_corr_val_fde:.4f}, best_Epoch={best_epoch}')
        
        if writer is not None:
            for key, value in train_loss_record.items():
                writer.add_scalar(f'train_{key}', value, epoch)
            writer.add_scalar('lr', lr, epoch)
            writer.add_scalar('best_epoch', best_epoch, epoch)
            writer.add_scalar('best_valid_ade', best_val_ade, epoch)
            writer.add_scalar('save_valid_fde', best_corr_val_fde, epoch)
            if has_val:
                writer.add_scalar('valid_ade', val_ade, epoch)
                writer.add_scalar('valid_fde', val_fde, epoch)
            # writer.add_scalar('epoch', epoch, epoch)

        if cfg.sched_on_epoch:
            scheduler.step(epoch)
        if (cfg.rank == 0) and (has_val is True):
            save_extra = {'best_val_ade': best_val_ade}
            if ema is not None:
                save_extra['ema'] = {k: v.detach().cpu() for k, v in ema.shadow.items()}
            save_checkpoint(cfg, model, epoch, optimizer, scheduler,
                            additioanl_dict=save_extra,
                            is_best=is_best
                            )

    if cfg.distributed:
        dist.barrier()

    ######################################### Test #########################################

    # test the best validataion model
    best_epoch, _ = load_checkpoint(model, pretrained_path=os.path.join(
        cfg.ckpt_dir, f'ckpt_best_{cfg.run_name}.pth'))
    # test_ade, test_fde = validate(model, test_loader, cfg, ema=ema)
    val_ade, val_fde = validate(model, val_loader, cfg, ema=ema, device=device, rank=cfg.rank)
    # train_ade, train_fde = validate(model, train_loader, cfg, ema=ema)
    # if writer is not None:
    #     writer.add_scalar('test_ade', test_ade, best_epoch)
    #     writer.add_scalar('test_fde', test_fde, best_epoch)
    #     writer.add_scalar('train_ade', train_ade, best_epoch)
    #     writer.add_scalar('train_fde', train_fde, best_epoch)

    logging.info(f'[FINAL RESULT] [EPOCH]: BEST_EPOCH={best_epoch}, TOTAL_EPOCH={cfg.epochs}')
    # logging.info(f'[FINAL RESULT] [TRAIN]: TRAIN_ADE={train_ade:.4f}, TRAIN_FDE={train_fde:.4f}')
    logging.info(f'[FINAL RESULT] [VAL]: VAL_ADE={best_val_ade:.4f}, VAL_FDE={best_corr_val_fde:.4f}')
    # logging.info(f'[FINAL RESULT] [TEST]: TEST_ADE={test_ade:.4f}, TEST_FDE={test_fde:.4f}')

    if writer is not None:
        writer.close()
    
    if cfg.distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    import torch.multiprocessing as mp

    import faulthandler, signal
    faulthandler.enable()
    faulthandler.register(signal.SIGUSR1)
    enable_fast_fp32()



    parser = argparse.ArgumentParser('KPST training')
    parser.add_argument('--cfg', type=str, default='cfg/kpst_hoi4d/EarlyRegPNX-b.yaml', help='config file')
    parser.add_argument('--profile', action='store_true', default=False, help='set to True to profile speed')
    parser.add_argument('--commit', type=str, default='', help='commit content for logging directory name')
    args, opts = parser.parse_known_args()
    cfg = EasyConfig()
    cfg.load(args.cfg, recursive=True)
    cfg.update(opts)
    cfg.commit = args.commit
    if cfg.seed is None: cfg.seed = 42

    # pdb.set_trace()
    cfg.rank, cfg.world_size, cfg.distributed, cfg.mp = dist_utils.get_dist_info(cfg)
    cfg.sync_bn = cfg.world_size > 1
    cfg.task_name = args.cfg.split('.')[-2].split('/')[-2]
    cfg.exp_name = args.cfg.split('.')[-2].split('/')[-1]
    tags = [
        # cfg.task_name,  # task name (the folder of name under ./cfgs
        cfg.mode,
        cfg.exp_name,  # cfg file name
        # f'ngpus{cfg.world_size}',
        # f'seed{cfg.seed}',
    ]
    opt_list = [] # for checking experiment configs from logging file
    for i, opt in enumerate(opts):
        if 'rank' not in opt and 'dir' not in opt and 'root' not in opt and 'pretrain' not in opt and 'path' not in opt and 'wandb' not in opt and '/' not in opt:
            opt_list.append(opt)
    cfg.root_dir = os.path.join(cfg.root_dir, cfg.task_name)
    cfg.opts = '-'.join(opt_list)

    if cfg.mode in ['resume', 'val', 'test']:
        resume_exp_directory(cfg, pretrained_path=cfg.pretrained_path)
        cfg.wandb.tags = [cfg.mode]
    else:  # resume from the existing ckpt and reuse the folder.
        generate_exp_directory(cfg, tags, commit=args.commit)
        cfg.wandb.tags = tags

    os.environ["JOB_LOG_DIR"] = cfg.log_dir
    cfg_path = os.path.join(cfg.run_dir, "cfg.yaml")
    with open(cfg_path, 'w') as f:
        yaml.dump(cfg, f, indent=2)
        os.system('cp %s %s' % (args.cfg, cfg.run_dir))
    cfg.cfg_path = cfg_path
    cfg.wandb.name = cfg.run_name
    cfg.profile = bool(args.profile)
    cfg.profile_dir = os.path.join(cfg.run_dir, "profile")
    cfg.profile_wait = cfg.get("profile_wait", 1)
    cfg.profile_warmup = cfg.get("profile_warmup", 1)
    cfg.profile_active = cfg.get("profile_active", 5)
    cfg.profile_repeat = cfg.get("profile_repeat", 1)
    cfg.profile_record_shapes = cfg.get("profile_record_shapes", True)
    cfg.profile_memory = cfg.get("profile_memory", True)
    cfg.profile_with_stack = cfg.get("profile_with_stack", False)
    cfg.mp = True
    
    # multi processing.
    if cfg.mp:
        port = find_free_port()
        cfg.dist_url = f"tcp://localhost:{port}"
        print('using mp spawn for distributed training')
        mp.spawn(main_train, nprocs=cfg.world_size, args=(cfg, args.profile))
    else:
        main_train(0, cfg, profile=args.profile)        


# CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --lr 0.001 --commit lr1e3 > nul 2>&1 &
# CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --lr 0.005 --commit lr5e3 > nul 2>&1 &      
