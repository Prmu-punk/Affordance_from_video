import copy
import pdb
import math
from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F
from ..build import MODELS, build_model_from_cfg
from openpoints.models.layers.activation import create_act
import numpy as np


def huber_sum(x, delta=0.05):
    """
    x: (..., D)
    返回: (...)  每个样本在 D 维上的 Huber 损失求和（sum）
    """
    per_dim = F.huber_loss(
        x, torch.zeros_like(x),
        delta=delta,
        reduction="none"
    )  # (..., D)
    return per_dim.sum(dim=-1)  # (...,)


def _stat(name: str, x: torch.Tensor, max_print: int = 3):
    """
    打印 tensor 的 finite 比例、min/max（只在 finite 元素上算）。
    """
    with torch.no_grad():
        x_ = x.detach()
        finite = torch.isfinite(x_)
        finite_ratio = finite.float().mean().item()
        if finite.any():
            xmin = x_[finite].min().item()
            xmax = x_[finite].max().item()
        else:
            xmin, xmax = float("nan"), float("nan")

        print(f"[STAT] {name}: shape={tuple(x_.shape)} dtype={x_.dtype} device={x_.device} "
              f"finite={finite_ratio:.6f} min={xmin:.6g} max={xmax:.6g}")

        # 如果不全是 finite，额外打印一点坏点索引（扁平索引）
        if finite_ratio < 1.0:
            bad = (~finite).nonzero(as_tuple=False).reshape(-1, x_.dim())  # 可能很大
            # 上面那行对高维 tensor 会产生 (K, dim) 的坐标索引
            # 简化：用 flatten 的 bad index 更方便
            bad_flat = (~finite).view(-1).nonzero(as_tuple=False).view(-1)
            k = min(max_print, bad_flat.numel())
            print(f"[STAT] {name}: found {bad_flat.numel()} non-finite entries. First {k} flat idx: {bad_flat[:k].tolist()}")
# class DecHead(nn.Module):
#     def __init__(self, in_channels: int, hidden: int = 64, out_channels: int = 12):
#         super().__init__()
#         self.net = nn.Sequential(
#             nn.Conv1d(in_channels, hidden, 1, bias=False),
#             nn.BatchNorm1d(hidden),
#             nn.ReLU(inplace=True),
#             nn.Conv1d(hidden, out_channels, 1, bias=True),
#         )

#     def forward(self, x):
#         return self.net(x)


class BaseKPST(nn.Module):

    def __init__(self,
                 loss_args=None,
                 clip_align_args=None,
                 encoder_args=None,
                 query_encoder_args=None,
                 decoder_args=None,
                 query_decoder_args=None,
                 cvae_args=None,
                 **kwargs):
        super().__init__()

        if clip_align_args.get('fusion', None) is None:
            raise ValueError("clip_align_args must has 'fusion' attribute.")
        if clip_align_args.fusion not in ['late', 'early', 'both']:
            raise ValueError(f"clip_align_args.fusion must in ['late', 'early', 'both'], but get '{clip_align_args.fusion}'")
        self.clip_fusion = clip_align_args.fusion

        scene_encoder_args = copy.deepcopy(encoder_args)
        if self.clip_fusion in ['early', 'both']:
            scene_encoder_args.in_channels = scene_encoder_args.in_channels + clip_align_args.aligned_width

        if query_encoder_args is None:
            print("query_encoder_args is None ")
            query_encoder_args = copy.deepcopy(scene_encoder_args)
            raise RuntimeError("query_encoder_args not loaded")
        
        else:
            print("query_encoder_args: ", query_encoder_args)
            query_encoder_args = copy.deepcopy(query_encoder_args)
            if self.clip_fusion in ['early', 'both']:
                query_encoder_args.in_channels = query_encoder_args.in_channels + clip_align_args.aligned_width

        self.encoder = build_model_from_cfg(scene_encoder_args)
        self.query_encoder = build_model_from_cfg(query_encoder_args)

        # self.dec_head = DecHead(in_channels= 64, out_channels=32)

        if decoder_args is not None:
            decoder_args_merged_with_encoder = copy.deepcopy(scene_encoder_args)
            decoder_args_merged_with_encoder.update(decoder_args)
            decoder_args_merged_with_encoder.encoder_channel_list = self.encoder.channel_list if hasattr(self.encoder,
                                                                                                         'channel_list') else None
            self.decoder = build_model_from_cfg(decoder_args_merged_with_encoder)
            query_decoder_cfg = query_decoder_args if query_decoder_args is not None else decoder_args


            # query_decoder_args_merged_with_encoder = copy.deepcopy(query_encoder_args)
            # query_decoder_args_merged_with_encoder.update(query_decoder_cfg)
            # query_decoder_args_merged_with_encoder.encoder_channel_list = self.query_encoder.channel_list if hasattr(self.query_encoder,
            #                                                                                                           'channel_list') else None

            query_decoder_args_merged_with_encoder = copy.deepcopy(query_encoder_args if query_encoder_args is not None else scene_encoder_args)
            query_decoder_args_merged_with_encoder.update(query_decoder_args if query_decoder_args is not None else decoder_args)
            query_decoder_args_merged_with_encoder.encoder_channel_list = self.query_encoder.channel_list
            
            self.query_decoder = build_model_from_cfg(query_decoder_args_merged_with_encoder)
        else:
            self.decoder = None
            self.query_decoder = None

        # RGBXYZ for PointNeXt
        self.query_embedding = torch.nn.Parameter(torch.randn(1, 1, 6), requires_grad=True)
        clip_dim = [512] + clip_align_args.hidden_dim + [clip_align_args.aligned_width]
        clip_module = nn.Sequential()
        for i in range(len(clip_dim)-1):
            clip_module.add_module(f'clip_align_linear_{i}', nn.Linear(clip_dim[i], clip_dim[i+1]))
            if i == len(clip_dim)-2: continue
            clip_module.add_module(f'clip_align_act_{i}', create_act(clip_align_args.act))
        if clip_align_args.norm is not None:
            clip_module.add_module('clip_align_bn', nn.BatchNorm1d(clip_dim[-1]))
        if clip_align_args.dropout > 0:
            clip_module.add_module('clip_align_dropout', nn.Dropout(clip_align_args.dropout))
        self.clip_alignment = clip_module

        if hasattr(self.decoder, 'out_channels'):
            in_channels = self.decoder.out_channels
        elif hasattr(self.encoder, 'out_channels'):
            in_channels = self.encoder.out_channels
        else:
            in_channels = cvae_args.get('in_channels', None)

        if cvae_args is not None:
            if clip_align_args.fusion == 'late':
                cvae_args.condition_dim = in_channels + clip_align_args.aligned_width
            elif clip_align_args.fusion == 'both':
                cvae_args.condition_dim = in_channels + clip_align_args.aligned_width_1
            else:
                cvae_args.condition_dim = in_channels 
            self.cvae = build_model_from_cfg(cvae_args)

        self.query_proj = nn.Sequential(
            nn.LayerNorm(in_channels),
            nn.Linear(in_channels, in_channels),
            nn.SiLU(),
            nn.Linear(in_channels, in_channels),
        )


    def get_context(self, pos, feat, query, n_b, n_q, text_emb=None, return_all=False):
        scene_pos = pos.contiguous()
        scene_feat = feat.contiguous()
        query_pos = query.contiguous()

        # print("query_pos.shape: ", query_pos.shape)
        query_feat = self.query_embedding.repeat(n_b, n_q, 1)  # (B, Q, 6)
        if self.clip_fusion in ['early', 'both']:
            scene_feat = torch.concat([scene_feat, text_emb.unsqueeze(-2).repeat(1, scene_feat.shape[1], 1)], axis=-1)
            query_feat = torch.concat([query_feat, text_emb.unsqueeze(-2).repeat(1, query_feat.shape[1], 1)], axis=-1)


        # def _stat(name, x, max_levels=10):
        #     import torch
        #     def _stat_tensor(nm, t: torch.Tensor):
        #         with torch.no_grad():
        #             fin = torch.isfinite(t)
        #             r = fin.float().mean().item()
        #             mn = t[fin].min().item() if fin.any() else float("nan")
        #             mx = t[fin].max().item() if fin.any() else float("nan")
        #             print(f"[CTX] {nm}: shape={tuple(t.shape)} dtype={t.dtype} device={t.device} "
        #                 f"finite={r:.6f} min={mn:.6g} max={mx:.6g}")

        #     if torch.is_tensor(x):
        #         _stat_tensor(name, x)
        #         return

        #     if isinstance(x, (list, tuple)):
        #         print(f"[CTX] {name}: type={type(x).__name__} len={len(x)}")
        #         for i, xi in enumerate(x[:max_levels]):
        #             if torch.is_tensor(xi):
        #                 _stat_tensor(f"{name}[{i}]", xi)
        #             else:
        #                 print(f"[CTX] {name}[{i}] is {type(xi)} (not tensor)")
        #         return

        #     print(f"[CTX] {name}: unsupported type {type(x)}")


        # --- 入口就先看输入是否正常 ---
        # _stat("scene_pos_in", scene_pos)
        # _stat("scene_feat_in", scene_feat)
        # _stat("query_pos_in", query_pos)
        # _stat("query_feat_in", query_feat)

        p_scene, f_scene = self.encoder({'pos': scene_pos, 'x': scene_feat.transpose(1, 2).contiguous()})
        p_query, f_query = self.query_encoder({'pos': query_pos, 'x': query_feat.transpose(1, 2).contiguous()})
        # _stat("f_query_after_encoder", f_query)

        # import pdb
        # pdb.set_trace()
        f_query = f_query[1]
        f_scene = f_scene[1]

        for i, pi in enumerate(p_query):
            if pi.shape[1] <= 0:
                # if pi.shape[1] <= 0: raise RuntimeError
                raise RuntimeError(f"query branch empty points at level {i}, shape={pi.shape}")

        # if self.decoder is not None:
        #     f_scene = self.decoder(p_scene, f_scene).squeeze(-1)   # (B, F, N)


        # if self.query_decoder is not None:
        #     f_query = self.query_decoder(p_query, f_query).squeeze(-1)   # (B, F, Q)
        #     _stat("f_query_after_decoder", f_query)

        # import pdb
        # pdb.set_trace()
        if return_all is True:
            return torch.cat([f_scene, f_query], dim=-1).transpose(1, 2)  # (B, N+Q, F)
        else: 
            return f_query.transpose(1, 2)    # (B, Q, F)

    def _build_ft_context(self, text_feat, ft_query, n_q):
        ft_query = ft_query + self.query_proj(ft_query)

        if self.clip_fusion == 'late':
            ft_context = torch.cat([text_feat.unsqueeze(1).repeat(1, n_q, 1), ft_query], dim=-1)
        elif self.clip_fusion == 'both':
            ft_query_global = self.clip_alignment_1(text_feat)
            ft_context = torch.cat([ft_query_global.unsqueeze(1).repeat(1, n_q, 1), ft_query], dim=-1)
        else:
            ft_context = torch.cat([ft_query], dim=-1)
        return ft_context


    def forward(self, pos, feat, text_feat, dtraj, pack=None):
        pass


    @torch.no_grad()
    def inference(self, pos, feat, text_feat, query, num_sample=10,
                pack=None, teacher_forcing: bool = False, tf_t: None = None,
                deterministic: bool = True):
        if self.training:
            raise RuntimeError("model needs to be in eval mode for inference")

        n_b = query.shape[0]
        n_q = query.shape[1]
        query = query.reshape(n_b, n_q, -1)

        ft_text = self.clip_alignment(text_feat)
        ft_query = self.get_context(pos, feat, query, n_b, n_q, text_emb=ft_text)
        ft_context = self._build_ft_context(ft_text, ft_query, n_q)

        if teacher_forcing:
            if pack is None:
                raise ValueError("teacher_forcing=True requires pack (batch['pack']) with ScaleTraj_sstep/scale (or log_scale).")

        sample_traj = []
        # num_sample = 3
        for i in range(num_sample):
            if not teacher_forcing:
                # free-running: 从纯噪声开始反推
                # 你的 diffusion inference 最好支持 deterministic=True/False
                pred_delta = self.cvae.inference(ft_context)  # (B,Q,L,3)
            else:
                # teacher-forcing: 用GT x0合成x_t，做一次反推
                pred_delta = self.cvae.inference_teacher_forcing(ft_context, pack=pack, t=tf_t)  # (B,Q,L,3)

            pred_traj = pred_delta.reshape(n_b, n_q, -1, 3)
            pred_traj = torch.cumsum(pred_traj, dim=-2)      # delta -> pos[t]-pos[0]
            pred_traj = pred_traj + query.unsqueeze(-2)      # + pos[0] -> pos[t]
            sample_traj.append(pred_traj)

        sample_traj = torch.stack(sample_traj, dim=2)  # (B,Q,num_sample,L,3)
        return sample_traj



@MODELS.register_module()
class ScaleKPST(BaseKPST):
    def __init__(self,
                 loss_args=None,
                 clip_align_args=None,
                 encoder_args=None,
                 decoder_args=None,
                 query_encoder_args=None,
                 query_decoder_args=None,
                 cvae_args=None,
                 **kwargs):
        super().__init__(loss_args=None, 
                         clip_align_args=clip_align_args,
                         encoder_args=encoder_args, decoder_args=decoder_args,
                         query_encoder_args=query_encoder_args, query_decoder_args=query_decoder_args,
                         cvae_args=cvae_args)

        if loss_args is not None:
            self.a_weight = loss_args.a_weight
            self.k_weight = 15
            self.s_weight = loss_args.s_weight
            self.stp_weight = 2.0


    def forward(self, pos, feat, text_feat, dtraj, pack=None, huber_loss=True,):
        if not self.training:
            raise RuntimeError("model needs to be in train mode for training")


        pos = pos.contiguous().float()
        feat = feat.contiguous().float()
        dtraj = dtraj.contiguous().float()
        text_feat = text_feat.contiguous().float()

        # pos = data['pos']                             # (B, N, 3)    # pos
        # feat = data['x']                              # (B, N, 6)     rgb + pos
        # text_feat = data['text_feat']                 # (B, F1)
        # dtraj = data['dtraj']                         # (B, Q, T, 3)

        n_b = dtraj.shape[0]
        n_q = dtraj.shape[1]
        query = dtraj[:, :, 0, :]                                # (B, Q, 3)
        ft_text = self.clip_alignment(text_feat)                 # (B, F1)
        
        ft_query = self.get_context(pos, feat, query, n_b, n_q, text_emb=ft_text)  # (B, Q, F2)
        ft_context = self._build_ft_context(ft_text, ft_query, n_q)

        # we must use relative prediction for ScaleKPST
        delta_label = (dtraj[:, :, 1:] - dtraj[:, :, :-1])                         # (B, Q, T-1, 3)
        target_label = (dtraj[:, :, 1:] - dtraj[:, :, 0:1]).reshape(n_b, n_q, -1)  # (B, Q, (T-1)*3)
        # pred, sstep_loss, scale_loss, diff_loss = \
        #     self.cvae(context=ft_context, target=delta_label, pack=pack, return_pred=True)
        pred, sstep_loss, scale_loss, diff_loss, step_loss_bq, diff_loss_per= \
            self.cvae(context=ft_context, target=delta_label, pack=pack, return_pred=True)


        
        pred = torch.cumsum(pred, dim=-2)     # (B, Q, T-1=4, 3), pos[t] - pos[0]
        pred = pred.reshape(n_b, n_q, -1)     # pos[t] - pos[0]
        # acc_loss = torch.mean(torch.sum((pred - target_label) ** 2, dim=-1))   # recovered accumulative shift  
        
        # # loss = self.stp_weight * sstep_loss + self.s_weight * scale_loss + self.k_weight * diff_loss + self.a_weight * acc_loss 
        # loss = self.stp_weight * sstep_loss + self.k_weight * diff_loss  + self.a_weight * acc_loss 

        # loss_pack = {
        #     "loss": loss,
        #     "step_loss": sstep_loss,
        #     "scale_loss": scale_loss,
        #     "diff_loss": diff_loss,
        #     "acc_loss": acc_loss,
        # }
        # return loss_pack

        if huber_loss:
            # --- 1) 计算每个 query 的运动幅度 mag: (B,Q)
            gt_delta = dtraj[:, :, 1:] - dtraj[:, :, :-1]      # (B,Q,T-1,3)
            mag = torch.norm(gt_delta, dim=-1).mean(dim=-1)    # (B,Q)

            # --- 2) soft movement gate m: (B,Q) ∈ (0,1)
            tau = 0.002
            kappa = 50.0
            m = torch.sigmoid(kappa * (mag - tau))             # (B,Q)

            # --- 3) 计算 acc 的每个 query 残差 per_q: (B,Q)


            # _stat("dtraj", dtraj)
            # _stat("pred", pred)
            # _stat("target_label", target_label)

            res = (pred - target_label).reshape(n_b, n_q, -1)
            # _stat("res", res)


            if not torch.isfinite(res).all():
                with torch.no_grad():
                    bad = ~torch.isfinite(res)
                    # 找到第一个坏点 (b, q, d)
                    bqd = bad.nonzero(as_tuple=False)[0].tolist()
                    b, q, d = bqd
                    print(f"[NaN STOP] first non-finite at res[b={b}, q={q}, d={d}] = {res[b,q,d].item()}")
                    print(f"[NaN STOP] pred[b,q,d] = {pred.reshape(n_b, n_q, -1)[b,q,d].item()}")
                    print(f"[NaN STOP] target[b,q,d] = {target_label.reshape(n_b, n_q, -1)[b,q,d].item()}")
                    # 额外：看一下这一整个 query 的幅度
                    print(f"[NaN STOP] query index q={q}: pred finite ratio = {torch.isfinite(pred.reshape(n_b,n_q,-1)[b,q]).float().mean().item():.6f}, "
                        f"target finite ratio = {torch.isfinite(target_label.reshape(n_b,n_q,-1)[b,q]).float().mean().item():.6f}")
                raise RuntimeError("Non-finite detected before huber_sum. See logs above.")


            # res = (pred - target_label).reshape(n_b, n_q, -1)  # (B,Q,D)
            per_q = huber_sum(res, delta=0.05)                 # (B,Q)

            # --- 4) 只在“运动 query”上做平均（不做 sum=1 的归一化）
            # 解释：分子是“运动权重下的误差总和”，分母是“运动权重总量”
            acc_loss = (per_q * m).sum(dim=1) / (m.sum(dim=1) + 1e-6)  # (B,)
            acc_loss = acc_loss.mean()                                  # scalar

            # --- 5) 你原有的 step/diff 加权方式保持不变（或你也可以用同样的 m 来加权 step）
            # 这里我保持你原有 step_loss_w / diff_loss_w 的写法（你可按需调整）

            # 如果你希望 step 也强调运动 query，可以这样：
            step_loss_w = (step_loss_bq * m).sum(dim=1) / (m.sum(dim=1) + 1e-6)
            step_loss_w = step_loss_w.mean()

            # diff_loss_per 如果是 (B*Q,) 那就用 m 展平后同样只在运动 query 上平均
            mN = m.reshape(-1)                       # (B*Q,)
            diff_loss_w = (diff_loss_per * mN).sum() / (mN.sum() + 1e-6)

            loss = self.stp_weight * step_loss_w + self.k_weight * diff_loss_w + self.a_weight * acc_loss
            

            # print("***********************************")
            # print("self.stp_weight: ", self.stp_weight)
            # print("self.k_weight: ", self.k_weight)
            # print("self.a_weight: ", self.a_weight)

            # print("step_loss_w:", step_loss_w)
            # print("diff_loss_w:", diff_loss_w)
            # print("acc_loss: ", acc_loss)

            # print("loss: ", loss)
            # import pdb
            # pdb.set_trace()

            # # print("loss:", loss)
            # print("***********************************")

            loss_pack = {
                "loss": loss,
                "step_loss": step_loss_w,
                "diff_loss": diff_loss_w,
                "acc_loss": acc_loss,
            }
        else:
            # 你原来的非 huber 分支保持不变
            acc_loss = torch.mean(torch.sum((pred - target_label) ** 2, dim=-1))
            loss = self.stp_weight * sstep_loss + self.k_weight * diff_loss + self.a_weight * acc_loss
            loss_pack = {
                "loss": loss,
                "step_loss": sstep_loss,
                "diff_loss": diff_loss,
                "acc_loss": acc_loss,
            }


        return loss_pack


    
@MODELS.register_module()
class ScaleTrajDiffusion(nn.Module):
    """
    Conditional DDPM/DDIM directly on gt_next = (gt_scale * gt_sstep).
    No explicit scale head, no sstep head.

    Returns (keep compatibility with old engine):
      if return_pred=False: (step_loss, scale_loss_dummy, diff_loss)
      if return_pred=True : (pred_traj, step_loss, scale_loss_dummy, diff_loss)

    pred_traj is delta trajectory: (B, Q, traj_length, 3)
    """

    def __init__(self,
                 scale_method='TLN',
                 traj_length=4,
                 timesteps=50,
                 beta_start=1e-4,
                 beta_end=2e-2,
                 hidden=512,
                 depth=4,
                 t_dim=128,
                 dropout=0.0,
                 condition_dim=None,
                 eps=1e-6,
                 # ---- knobs ----
                 clip_sstep_tanh=True,
                 # keep unused args for backward-compatibility
                 scale_use_sstep=False,
                 scale_head_hidden=256,
                 scale_dropout=0.1,
                 scale_max=None,
                 ):
        super().__init__()
        if scale_method != 'TLN':
            raise ValueError(f"ScaleTrajDiffusion currently implemented for TLN only, but got {scale_method}")
        if condition_dim is None:
            raise ValueError("ScaleTrajDiffusion needs condition_dim")

        self.min_snr_gamma = 5.0

        self.scale_method = scale_method
        self.traj_length = int(traj_length)
        self.timesteps = int(timesteps)
        self.eps = float(eps)

        self.clip_sstep_tanh = bool(clip_sstep_tanh)

        # We diffuse directly on gt_next (traj_length*3)
        self.x_dim = self.traj_length * 3




        # --- Denoiser ---
        self.eps_model = _CondEpsTransformerSStep(
            traj_length=self.traj_length,
            cond_dim=condition_dim,
            d_model=256,
            nhead=8,
            depth=6,
            dropout=dropout,
            t_dim=t_dim,
        )

        # --- DDPM schedule (cosine w/ cap) ---
        def cosine_beta_schedule(T, s=0.008, max_beta=0.5):
            steps = T + 1
            x = torch.linspace(0, T, steps, dtype=torch.float32)
            alphas_cumprod = torch.cos(((x / T) + s) / (1 + s) * math.pi * 0.5) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            return torch.clamp(betas, min=1e-8, max=max_beta)

        betas = cosine_beta_schedule(self.timesteps)

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat(
            [torch.ones(1, dtype=torch.float32), alphas_cumprod[:-1]],
            dim=0
        )

        print("alpha_bar_T:", alphas_cumprod[-1].item())

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

    def _snr(self, t: torch.LongTensor):
        abar = self.alphas_cumprod.to(t.device)[t]  # (N,)
        return abar / torch.clamp(1.0 - abar, min=1e-8)

    def _diff_loss_eps(self, eps_pred, noise, t, return_per: bool = False):
        per = (eps_pred - noise).pow(2).mean(dim=-1)  # (N,)

        if self.min_snr_gamma is None:
            return per if return_per else per.mean()

        snr = self._snr(t)  # (N,)
        gamma = self.min_snr_gamma
        wt = torch.minimum(snr, gamma * torch.ones_like(snr))
        wt = wt / torch.clamp(snr, min=1e-8)          # (N,)

        per_w = wt * per                               # (N,)
        return per_w if return_per else per_w.mean()


    def _extract(self, a: torch.Tensor, t: torch.Tensor, x_shape):
        out = a.gather(0, t).float()
        return out.view(-1, *([1] * (len(x_shape) - 1)))

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor):
        return (self._extract(self.sqrt_alphas_cumprod, t, x0.shape) * x0 +
                self._extract(self.sqrt_one_minus_alphas_cumprod, t, x0.shape) * noise)

    def predict_x0_from_eps(self, x_t: torch.Tensor, t: torch.Tensor, eps: torch.Tensor):
        sqrt_ab = self._extract(self.sqrt_alphas_cumprod, t, x_t.shape)
        sqrt_1mab = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
        return (x_t - sqrt_1mab * eps) / sqrt_ab.clamp(min=1e-8)

    def _clip_x0(self, x0: torch.Tensor):
        return torch.tanh(x0) if self.clip_sstep_tanh else x0



    # def _stat(name: str, x: torch.Tensor):
    #     with torch.no_grad():
    #         x_ = x.detach()
    #         fin = torch.isfinite(x_)
    #         r = fin.float().mean().item()
    #         if fin.any():
    #             mn = x_[fin].min().item()
    #             mx = x_[fin].max().item()
    #         else:
    #             mn = mx = float("nan")
    #         print(f"[CVAE] {name}: shape={tuple(x_.shape)} dtype={x_.dtype} device={x_.device} "
    #             f"finite={r:.6f} min={mn:.6g} max={mx:.6g}")

    def forward(self, context, target, pack=None, return_pred=False):
        """
        context: (B,Q,C)
        pack needs:
          - ScaleTraj_sstep: (B,Q,traj_length*3)
          - ScaleTraj_scale: (B,Q,1)
        We build gt_next = scale * sstep as diffusion GT.
        """
        if pack is None or ('ScaleTraj_sstep' not in pack) or ('ScaleTraj_scale' not in pack):
            raise ValueError("ScaleTrajDiffusion requires pack['ScaleTraj_sstep'] and pack['ScaleTraj_scale'].")

        gt_sstep = pack['ScaleTraj_sstep']  # (B,Q,D)
        gt_scale = pack['ScaleTraj_scale']  # (B,Q,1)

        B, Q = gt_sstep.shape[:2]
        N = B * Q
        cond = context.reshape(N, -1)

        # ---- diffusion GT: gt_next = scale * sstep ----
        gt_next = (gt_scale * gt_sstep).reshape(N, -1)  # (N,D), D=traj_length*3

        t = torch.randint(0, self.timesteps, (N,), device=gt_next.device, dtype=torch.long)
        noise = torch.randn_like(gt_next)
        x_t = self.q_sample(gt_next, t, noise)

        eps_pred = self.eps_model(x_t, t, cond)
        # diff_loss = self._diff_loss_eps(eps_pred, noise, t)
        diff_loss_per = self._diff_loss_eps(eps_pred, noise, t, return_per=True)  # (N,)
        diff_loss = diff_loss_per.mean()

        x0_pred = self.predict_x0_from_eps(x_t, t, eps_pred)
        x0_pred = self._clip_x0(x0_pred)  # keep stability


        # 进入 forward 立刻检查 context（这一步很重要）
#         _stat("context", context)

#         gt_sstep = pack["ScaleTraj_sstep"]
#         gt_scale = pack["ScaleTraj_scale"]
#         _stat("gt_sstep", gt_sstep)
#         _stat("gt_scale", gt_scale)

#         B, Q = gt_sstep.shape[:2]
#         N = B * Q
#         cond = context.reshape(N, -1)
#         # _stat("cond", cond)

#         gt_next = (gt_scale * gt_sstep).reshape(N, -1)
#         # _stat("gt_next", gt_next)

#         t = torch.randint(0, self.timesteps, (N,), device=gt_next.device, dtype=torch.long)
#         noise = torch.randn_like(gt_next)
#         x_t = self.q_sample(gt_next, t, noise)
#         # _stat("x_t", x_t)

#         eps_pred = self.eps_model(x_t, t, cond)
#         # _stat("eps_pred", eps_pred)

#         diff_loss_per = self._diff_loss_eps(eps_pred, noise, t, return_per=True)  # (N,)
#         diff_loss = diff_loss_per.mean()

#         # 如果 eps_pred 已经 NaN，后面必炸
#         x0_pred = self.predict_x0_from_eps(x_t, t, eps_pred)
#         # _stat("x0_pred_preclip", x0_pred)
# # 
#         x0_pred = self._clip_x0(x0_pred)
#         # _stat("x0_pred", x0_pred)





        x0_pred_bq = x0_pred.view(B, Q, -1)
        gt_next_bq = gt_next.view(B, Q, -1)

        # step_loss: reconstruction on gt_next (your desired GT)
        # step_loss = torch.mean(torch.sum((x0_pred_bq - gt_next_bq) ** 2, dim=-1))

        step_loss_bq = torch.sum((x0_pred_bq - gt_next_bq) ** 2, dim=-1)  # (B,Q)
        step_loss = step_loss_bq.mean()  # 保持旧日志不变（可选）

        # keep placeholder for old logs (scale_loss)
        scale_loss = torch.zeros((), device=step_loss.device, dtype=step_loss.dtype)

        pred_traj = x0_pred_bq.view(B, Q, self.traj_length, 3)

        if not return_pred:
            return step_loss, scale_loss, diff_loss
        
        # pred_traj是轨迹
        # step_loss是gt_next_bq，也即预测值
        # diff_loss是diffusion的噪声loss
        return pred_traj, step_loss, scale_loss, diff_loss, step_loss_bq, diff_loss_per

    @torch.no_grad()
    def ddim_step(self, x_t: torch.Tensor, t: torch.Tensor, t_next: torch.Tensor,
                  cond: torch.Tensor, eta: float = 0.0):
        eps = self.eps_model(x_t, t, cond)
        alpha_bar_t = self._extract(self.alphas_cumprod, t, x_t.shape)
        alpha_bar_next = self._extract(self.alphas_cumprod, t_next, x_t.shape)

        x0 = (x_t - torch.sqrt(1.0 - alpha_bar_t) * eps) / torch.sqrt(alpha_bar_t).clamp(min=1e-8)
        x0 = self._clip_x0(x0)

        sigma = eta * torch.sqrt((1.0 - alpha_bar_next) / (1.0 - alpha_bar_t).clamp(min=1e-8)) \
                    * torch.sqrt(1.0 - alpha_bar_t / alpha_bar_next.clamp(min=1e-8))

        dir_xt = torch.sqrt(torch.clamp(1.0 - alpha_bar_next - sigma**2, min=0.0)) * eps
        noise = torch.randn_like(x_t) if eta > 0 else 0.0
        x_next = torch.sqrt(alpha_bar_next) * x0 + dir_xt + sigma * noise
        return x_next, x0, eps

    @torch.no_grad()
    def inference(self, context: torch.Tensor, num_inference_steps: int = 50, eta: float = 0.0):
        """
        return: pred_traj (B,Q,traj_length,3) which is directly the delta vectors (scale*step)
        """
        B, Q = context.shape[:2]
        N = B * Q
        cond = context.reshape(N, -1)

        x = torch.randn((N, self.x_dim), device=context.device, dtype=context.dtype)

        t_seq = torch.linspace(self.timesteps - 1, 0, steps=num_inference_steps, device=context.device)
        t_list = t_seq.round().long().clamp(0, self.timesteps - 1)
        t_list = torch.unique_consecutive(t_list)
        if t_list[-1].item() != 0:
            t_list = torch.cat([t_list, torch.zeros(1, device=context.device, dtype=t_list.dtype)], dim=0)

        for i in range(len(t_list) - 1):
            t = t_list[i].repeat(N)
            t_next = t_list[i + 1].repeat(N)
            x, _, _ = self.ddim_step(x, t, t_next, cond, eta=eta)

        # recompute x0 at t=0
        t0 = torch.zeros((N,), device=context.device, dtype=torch.long)
        eps = self.eps_model(x, t0, cond)
        x0 = self.predict_x0_from_eps(x, t0, eps)
        x0 = self._clip_x0(x0)

        pred_traj = x0.view(B, Q, self.traj_length, 3)
        return pred_traj

    @torch.no_grad()
    def inference_teacher_forcing(self, context: torch.Tensor, pack: dict, t: int = None):
        """
        teacher forcing on gt_next = scale*sstep (not full chain)
        """
        assert pack is not None and "ScaleTraj_sstep" in pack and "ScaleTraj_scale" in pack
        gt_sstep = pack["ScaleTraj_sstep"]
        gt_scale = pack["ScaleTraj_scale"]

        B, Q = gt_sstep.shape[:2]
        N = B * Q
        cond = context.reshape(N, -1)

        gt_next = (gt_scale * gt_sstep).reshape(N, -1)

        if t is None:
            tt = torch.randint(0, self.timesteps, (N,), device=gt_next.device, dtype=torch.long)
        else:
            tt = torch.full((N,), int(t), device=gt_next.device, dtype=torch.long)

        noise = torch.randn_like(gt_next)
        x_t = self.q_sample(gt_next, tt, noise)

        eps_pred = self.eps_model(x_t, tt, cond)
        x0_pred = self.predict_x0_from_eps(x_t, tt, eps_pred)
        x0_pred = self._clip_x0(x0_pred)

        pred_traj = x0_pred.view(B, Q, self.traj_length, 3)
        return pred_traj



class _SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor):
        # t: (N,)
        half = self.dim // 2
        device = t.device
        freqs = torch.exp(-math.log(10000) * torch.arange(0, half, device=device, dtype=torch.float32) / (half - 1))
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb



class _CondEpsTransformerSStep(nn.Module):
    def __init__(
        self,
        traj_length: int,
        cond_dim: int,
        d_model: int = 256,
        nhead: int = 8,
        depth: int = 6,
        dropout: float = 0.0,
        t_dim: int = 128,
        # 新增：给 attention kernel 留安全余量（65535 的保守版）
        max_blocks: int = 60000,
    ):
        super().__init__()
        self.L = traj_length
        self.d_model = d_model
        self.nhead = nhead
        self.max_blocks = max_blocks

        self.step_in = nn.Linear(3, d_model)
        self.cond_in = nn.Sequential(
            nn.Linear(cond_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        self.t_emb = _SinusoidalTimeEmb(t_dim)
        self.t_proj = nn.Sequential(
            nn.Linear(t_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        self.pos_emb = nn.Parameter(torch.zeros(1, 1 + traj_length, d_model))
        nn.init.normal_(self.pos_emb, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=depth)
        self.step_out = nn.Linear(d_model, 3)

    def _encode_chunked(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        tokens: (N, S, D)
        """
        N = tokens.size(0)
        # 避免 N*nhead 触发 kernel grid 上限
        max_N = max(1, self.max_blocks // self.nhead)

        if N <= max_N:
            return self.encoder(tokens)

        outs = []
        # 可以把 max_N 调成 256/512 的倍数更利于吞吐
        for chunk in tokens.split(max_N, dim=0):
            outs.append(self.encoder(chunk))
        return torch.cat(outs, dim=0)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        N = x_t.shape[0]
        step_t = x_t.view(N, self.L, 3)                 # (N, L, 3)

        step_tok = self.step_in(step_t)                 # (N, L, d_model)
        cond_tok = self.cond_in(cond).unsqueeze(1)      # (N, 1, d_model)

        tokens = torch.cat([cond_tok, step_tok], dim=1) # (N, 1+L, d_model)

        time = self.t_proj(self.t_emb(t)).unsqueeze(1)  # (N, 1, d_model)
        tokens = tokens + self.pos_emb[:, :tokens.size(1), :] + time

        #  用 chunked encoder 替换原来的 self.encoder(tokens)
        h = self._encode_chunked(tokens)                # (N, 1+L, d_model)

        h_steps = h[:, 1:, :]                           # (N, L, d_model)
        eps_steps = self.step_out(h_steps).reshape(N, self.L * 3)  # (N, L*3)
        return eps_steps
