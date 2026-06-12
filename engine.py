from tqdm import tqdm
import numpy as np 
import torch
import pdb
from openpoints.utils import AverageMeter
from torch.utils.data import DataLoader
from torch.utils.data.sampler import SubsetRandomSampler
from torch.profiler import ProfilerActivity, profile, record_function, schedule, tensorboard_trace_handler


class _ProfileRange:
    def __init__(self, name, enabled=False, sync_cuda=False):
        self.name = name
        self.enabled = enabled
        self.sync_cuda = sync_cuda
        self.ctx = None

    def __enter__(self):
        if not self.enabled:
            return None
        if self.sync_cuda:
            torch.cuda.synchronize()
        self.ctx = record_function(self.name)
        return self.ctx.__enter__()

    def __exit__(self, exc_type, exc, tb):
        if not self.enabled:
            return False
        if self.sync_cuda:
            torch.cuda.synchronize()
        return self.ctx.__exit__(exc_type, exc, tb)


def build_val_subset_loader(val_loader, subset_ratio=1.0, subset_size=None, seed=None):
    """
    每次调用都会随机从 val_loader.dataset 中抽一个子集，返回新的 DataLoader。
    - subset_ratio: 抽样比例 (0,1]
    - subset_size : 抽样样本数（优先生效），None 表示用 ratio
    - seed        : None 表示每次随机；给 int 则可复现
    """
    dataset = val_loader.dataset
    n = len(dataset)

    if subset_size is None:
        k = int(max(1, round(n * float(subset_ratio))))
    else:
        k = int(subset_size)

    k = max(1, min(n, k))

    g = torch.Generator()
    if seed is None:
        # 每次都随机
        seed = torch.seed()
    g.manual_seed(int(seed))

    # 无放回采样
    perm = torch.randperm(n, generator=g).tolist()
    indices = perm[:k]

    sampler = SubsetRandomSampler(indices)

    # 尽量复用原 loader 的参数
    kwargs = dict(
        batch_size=val_loader.batch_size,
        sampler=sampler,
        num_workers=val_loader.num_workers,
        collate_fn=val_loader.collate_fn,
        pin_memory=getattr(val_loader, "pin_memory", False),
        drop_last=False,
        persistent_workers=getattr(val_loader, "persistent_workers", False),
    )

    # 有些版本 DataLoader 没有 persistent_workers 参数也没事；你如果报错就删掉那一行
    try:
        new_loader = DataLoader(dataset, **kwargs)
    except TypeError:
        kwargs.pop("persistent_workers", None)
        new_loader = DataLoader(dataset, **kwargs)

    return new_loader




class ModelEMA:
    def __init__(self, model, decay=0.9999):
        self.decay = float(decay)
        self.model = model.module if hasattr(model, "module") else model

        msd = self.model.state_dict()
        self.shadow = {k: v.detach().clone() for k, v in msd.items()}

        dev = next(self.model.parameters()).device
        for k in self.shadow:
            self.shadow[k] = self.shadow[k].to(dev)

        tensors = dict(self.model.named_parameters())
        tensors.update(dict(self.model.named_buffers()))
        self._entries = [(k, tensors[k], self.shadow[k]) for k in self.shadow.keys() if k in tensors]
        self.backup = None

    @torch.no_grad()
    def update(self):
        d = self.decay
        for _, p, s in self._entries:
            p = p.detach()
            if s.dtype.is_floating_point:
                s.mul_(d).add_(p, alpha=1.0 - d)
            else:
                s.copy_(p)

    @torch.no_grad()
    def store(self):
        self.backup = {k: p.detach().clone() for k, p, _ in self._entries}

    @torch.no_grad()
    def copy_to(self):
        for _, p, s in self._entries:
            p.copy_(s)

    @torch.no_grad()
    def restore(self):
        if self.backup is None:
            return
        for k, p, _ in self._entries:
            p.copy_(self.backup[k])
        self.backup = None


def _accumulate_scalar_dict(sums, counts, values):
    if sums is None:
        sums, counts = {}, {}
    for k, v in values.items():
        if torch.is_tensor(v):
            v = v.detach()
            if v.ndim != 0:
                v = v.mean()
            if k in sums:
                sums[k].add_(v)
            else:
                sums[k] = v.clone()
        else:
            sums[k] = sums.get(k, 0.0) + float(v)
        counts[k] = counts.get(k, 0) + 1
    return sums, counts


def _finalize_scalar_dict(sums, counts):
    if sums is None:
        return {}
    out = {}
    for k, v in sums.items():
        avg = v / max(counts.get(k, 0), 1)
        out[k] = avg.item() if torch.is_tensor(avg) else float(avg)
    return out

def train_one_epoch(model, train_loader, optimizer, scheduler, epoch, cfg, ema=None, device=None, rank=0):

    loss_sums = None
    loss_counts = None
    model.train()
    profile_enabled = bool(getattr(cfg, "profile", False)) and rank == 0 and epoch == cfg.start_epoch
    profile_sync_cuda = profile_enabled and torch.cuda.is_available()
    prof = None
    if profile_enabled:
        activities = [ProfilerActivity.CPU]
        if torch.cuda.is_available():
            activities.append(ProfilerActivity.CUDA)
        prof = profile(
            activities=activities,
            schedule=schedule(
                wait=int(getattr(cfg, "profile_wait", 1)),
                warmup=int(getattr(cfg, "profile_warmup", 1)),
                active=int(getattr(cfg, "profile_active", 5)),
                repeat=int(getattr(cfg, "profile_repeat", 1)),
            ),
            on_trace_ready=tensorboard_trace_handler(cfg.profile_dir),
            record_shapes=bool(getattr(cfg, "profile_record_shapes", True)),
            profile_memory=bool(getattr(cfg, "profile_memory", True)),
            with_stack=bool(getattr(cfg, "profile_with_stack", False)),
        )
        prof.__enter__()
        print(f"[profile] writing trace to {cfg.profile_dir}")

    # 只有 rank0 开进度条
    iterator = enumerate(train_loader)
    if rank == 0:
        iterator = tqdm(iterator, total=len(train_loader))

    num_iter = 0
    try:
        for idx, data in iterator:
            with _ProfileRange("train/data_to_device", profile_enabled, profile_sync_cuda):
                # 搬到本进程对应 GPU
                for key in list(data.keys()):
                    if key == 'pack': 
                        continue
                    data[key] = data[key].to(device, non_blocking=True).float()
                    

                if 'pack' in data:
                    for k in data['pack'].keys():
                        data['pack'][k] = data['pack'][k].to(device, non_blocking=True).float()

            num_iter += 1

            with _ProfileRange("train/prepare_inputs", profile_enabled, profile_sync_cuda):
                pos = data['pos']
                feat = data['x']
                normal = data['normal']
                # feat = torch.concat([feat, pos], dim=-1)
                feat = torch.concat([feat, normal], dim=-1)

                text_feat = data['text_feat']
                dtraj = data['dtraj']

            with _ProfileRange("train/forward", profile_enabled, profile_sync_cuda):
                loss_pack = model(pos, feat, text_feat, dtraj, pack=data.get('pack', None))

            loss_grad = loss_pack['loss']
            with _ProfileRange("train/backward", profile_enabled, profile_sync_cuda):
                loss_grad.backward()

            if num_iter == cfg.step_per_update:
                with _ProfileRange("train/optimizer_step", profile_enabled, profile_sync_cuda):
                    if cfg.get('grad_norm_clip') is not None and cfg.grad_norm_clip > 0.:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_norm_clip, norm_type=2)
                    num_iter = 0
                    optimizer.step()
                    if ema is not None:
                        ema.update()
                    model.zero_grad(set_to_none=True)
                    if not cfg.sched_on_epoch:
                        scheduler.step(epoch)

            loss_sums, loss_counts = _accumulate_scalar_dict(loss_sums, loss_counts, loss_pack)

            if prof is not None:
                prof.step()
    finally:
        if prof is not None:
            prof.__exit__(None, None, None)
            print(f"[profile] trace complete: {cfg.profile_dir}")

    return _finalize_scalar_dict(loss_sums, loss_counts)


@torch.no_grad()
def get_train_loss(model, train_loader, device=None, rank=0):

    loss_sums = None
    loss_counts = None
    model.eval()

    iterator = enumerate(train_loader)
    if rank == 0:
        # iterator = tqdm(iterator, total=len(train_loader))
        iterator = enumerate(train_loader)  


    for idx, data in iterator:
        for key in list(data.keys()):
            if key == 'pack': 
                continue
            data[key] = data[key].to(device, non_blocking=True).float()

        if 'pack' in data:
            for k in data['pack'].keys():
                data['pack'][k] = data['pack'][k].to(device, non_blocking=True).float()

        pos = data['pos']
        feat = data['x']
        feat = torch.concat([feat, pos], dim=-1)
        text_feat = data['text_feat']
        dtraj = data['dtraj']

        loss_pack = model(pos, feat, text_feat, dtraj, pack=data.get('pack', None))

        loss_sums, loss_counts = _accumulate_scalar_dict(loss_sums, loss_counts, loss_pack)

    return _finalize_scalar_dict(loss_sums, loss_counts)


# @torch.no_grad()
# def validate(model, val_loader, cfg, ema=None, method='min', subset=False, device=None, rank=0):

#     if ema is not None:
#         ema.store()
#         ema.copy_to()

#     ade_loss = AverageMeter()
#     fde_loss = AverageMeter()

#     if subset:
#         subset_ratio = getattr(cfg, "val_subset_ratio", 0.1)
#         subset_size  = getattr(cfg, "val_subset_size", None)
#         subset_seed  = getattr(cfg, "val_subset_seed", 42)
#         val_loader = build_val_subset_loader(
#             val_loader, subset_ratio=subset_ratio, subset_size=subset_size, seed=subset_seed
#         )

#     model.eval()

#     iterator = enumerate(val_loader)
#     if rank == 0:
#         iterator = tqdm(iterator, total=len(val_loader))

#     for idx, data in iterator:
#         for key in list(data.keys()):
#             if key == 'pack': 
#                 continue
#             data[key] = data[key].to(device, non_blocking=True).float()

#         if 'pack' in data:
#             for k in data['pack'].keys():
#                 data['pack'][k] = data['pack'][k].to(device, non_blocking=True).float()

#         pos = data['pos']
#         feat = data['x']
#         feat = torch.concat([feat, pos], dim=-1)
#         text_feat = data['text_feat']
#         text_feat = data['text_feat'].to(device, non_blocking=True)

#         dtraj = data['dtraj']
#         query = dtraj[:, :, 0, :]
#         target = dtraj[:, :, 1:, :]

#         # inference
#         if hasattr(model, 'inference'):
#             traj_prediction = model.inference(pos, feat, text_feat, query, num_sample=cfg.inference_num)
#         else:
#             # DDP 下 model.inference 可能挂在 module 上
#             m = model.module if hasattr(model, "module") else model
#             traj_prediction = m.inference(pos, feat, text_feat, query, num_sample=cfg.inference_num)

#         ade_stochastic, fde_stochastic = stochastic_eval(traj_prediction, target, method=method)

#         ade_loss.update(ade_stochastic)
#         fde_loss.update(fde_stochastic)

#     if ema is not None:
#         ema.restore()

#     return ade_loss.avg, fde_loss.avg

@torch.no_grad()
def validate(model, val_loader, cfg, ema=None, method='min', subset=False, device=None, rank=0):
    # 1) 统一拿到真正的 model（DDP 下）
    m = model.module if hasattr(model, "module") else model

    # 2) 如果外面没传 device，就用模型所在 device（关键！）
    if device is None:
        device = next(m.parameters()).device

    if ema is not None:
        ema.store()
        ema.copy_to()

    ade_sum = None
    fde_sum = None
    metric_count = 0

    if subset:
        subset_ratio = getattr(cfg, "val_subset_ratio", 0.1)
        subset_size  = getattr(cfg, "val_subset_size", None)
        subset_seed  = getattr(cfg, "val_subset_seed", 42)
        val_loader = build_val_subset_loader(
            val_loader, subset_ratio=subset_ratio, subset_size=subset_size, seed=subset_seed
        )

    m.eval()

    iterator = enumerate(val_loader)
    if rank == 0:
        iterator = tqdm(iterator, total=len(val_loader))

    for idx, data in iterator:
        # ---- 3) 明确搬运关键张量（不要只靠循环）----
        # 注意：如果某些 key 不是 Tensor，下面这种写法不会误伤
        pos = data['pos'].to(device, non_blocking=True).float()
        feat = data['x'].to(device, non_blocking=True).float()

        normal = data['normal'].to(device, non_blocking=True).float()

        text_feat = data['text_feat'].to(device, non_blocking=True).float()
        dtraj = data['dtraj'].to(device, non_blocking=True).float()

        feat = torch.cat([feat, normal], dim=-1)

        query = dtraj[:, :, 0, :].contiguous()
        target = dtraj[:, :, 1:, :].contiguous()

        with torch.inference_mode():
            traj_prediction = m.inference(pos, feat, text_feat, query, num_sample=cfg.inference_num)
            ade_stochastic, fde_stochastic = stochastic_eval(traj_prediction, target, method=method)

            if ade_sum is None:
                ade_sum = ade_stochastic.detach().clone()
                fde_sum = fde_stochastic.detach().clone()
            else:
                ade_sum.add_(ade_stochastic.detach())
                fde_sum.add_(fde_stochastic.detach())
        metric_count += 1

    if ema is not None:
        ema.restore()

    if metric_count == 0:
        return 0.0, 0.0
    return (ade_sum / metric_count).item(), (fde_sum / metric_count).item()





def stochastic_eval(proposal, label, return_idx=False, method='min'):       # (B, Q, M, T-1=4, 3), (B, Q, T-1=4, 3)
    method = 'mean'                                                         # We fixed mean evaluation here.
    label = label.unsqueeze(2)                                              # (B, Q, 1, T-1=4, 3)

    distance = torch.mean(torch.norm(proposal - label, dim=-1, p=2), dim=-1)    # (B, Q, M)
    distance = torch.mean(distance, dim=-2)                                     # (B, M)
    if method == 'mean':
        ade = distance.mean()
        ade_idx = torch.argmin(distance, dim=-1) if return_idx else None
    else:
        min_distance, ade_idx = torch.min(distance, dim=-1)                     # (B)
        ade = torch.mean(min_distance)

    label_acc = label[:, :, :, -1]             # (B, Q, 1, 3)
    proposal_acc = proposal[:, :, :, -1]       # (B, Q, M, 3)
    distance = torch.norm(label_acc - proposal_acc, dim=-1, p=2)  # (B, Q, M)
    distance = torch.mean(distance, dim=-2)                       # (B, M)
    if method == 'mean':
        fde = distance.mean()
        fde_idx = torch.argmin(distance, dim=-1) if return_idx else None
    else:
        min_distance, fde_idx = torch.min(distance, dim=-1)       # (B, )
        fde = torch.mean(min_distance)

    if return_idx is True:
        return ade, fde, ade_idx, fde_idx
    else:
        return ade, fde 
