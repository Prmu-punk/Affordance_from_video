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



class BaseKPST(nn.Module):
    def __init__(self,
                 loss_args=None,
                 clip_align_args=None,
                 encoder_args=None,
                 decoder_args=None,
                 cvae_args=None,
                 **kwargs):
        super().__init__()

        if clip_align_args.get('fusion', None) is None:
            raise ValueError("clip_align_args must has 'fusion' attribute.")
        if clip_align_args.fusion not in ['late', 'early', 'both']:
            raise ValueError(f"clip_align_args.fusion must in ['late', 'early', 'both'], but get '{clip_align_args.fusion}'")
        self.clip_fusion = clip_align_args.fusion

        if self.clip_fusion in ['early', 'both']: 
            encoder_args.in_channels = encoder_args.in_channels + clip_align_args.aligned_width

        self.encoder = build_model_from_cfg(encoder_args)

        

        if decoder_args is not None:
            decoder_args_merged_with_encoder = copy.deepcopy(encoder_args)
            decoder_args_merged_with_encoder.update(decoder_args)
            decoder_args_merged_with_encoder.encoder_channel_list = self.encoder.channel_list if hasattr(self.encoder,
                                                                                                         'channel_list') else None
            self.decoder = build_model_from_cfg(decoder_args_merged_with_encoder)
        else:
            self.decoder = None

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
            # if clip_align_args.fusion == 'late':
            #     cvae_args.condition_dim = in_channels + clip_align_args.aligned_width + 3
            # elif clip_align_args.fusion == 'both':
            #     cvae_args.condition_dim = in_channels + clip_align_args.aligned_width_1 + 3
            # else:
            #     cvae_args.condition_dim = in_channels + 3
            if clip_align_args.fusion == 'late':
                cvae_args.condition_dim = in_channels + clip_align_args.aligned_width
            elif clip_align_args.fusion == 'both':
                cvae_args.condition_dim = in_channels + clip_align_args.aligned_width_1
            else:
                cvae_args.condition_dim = in_channels


            self.cvae = build_model_from_cfg(cvae_args)






    @staticmethod
    def _interpolate_query_features(pos, point_feat, query, k=3, eps=1e-8):
        if pos.dim() != 3 or point_feat.dim() != 3 or query.dim() != 3:
            raise ValueError(
                f"Expected pos/point_feat/query to be 3D tensors, got "
                f"{pos.shape}, {point_feat.shape}, {query.shape}"
            )
        if pos.shape[:2] != point_feat.shape[:2]:
            raise ValueError(
                f"Point features must align with scene points, got pos={pos.shape}, "
                f"point_feat={point_feat.shape}"
            )
        if pos.shape[0] != query.shape[0] or pos.shape[-1] != query.shape[-1]:
            raise ValueError(f"Query coordinates do not align with pos, got pos={pos.shape}, query={query.shape}")

        k = min(int(k), pos.shape[1])
        if k <= 0:
            raise ValueError(f"Cannot interpolate query features from empty point cloud: pos={pos.shape}")

        dist = torch.cdist(query.float(), pos.float(), p=2)
        nn_dist, nn_idx = torch.topk(dist, k=k, dim=-1, largest=False, sorted=False)
        weight = 1.0 / nn_dist.clamp_min(eps)
        weight = weight / weight.sum(dim=-1, keepdim=True)

        b, q, _ = nn_idx.shape
        c = point_feat.shape[-1]
        gather_idx = nn_idx.unsqueeze(-1).expand(b, q, k, c)
        neighbor_feat = point_feat.unsqueeze(1).expand(-1, q, -1, -1).gather(2, gather_idx)
        return (neighbor_feat * weight.to(point_feat.dtype).unsqueeze(-1)).sum(dim=2)

    def get_context(self, pos, feat, query, n_b, n_q, text_emb=None, return_all=False):
        # query: [B, Q, 3], T = 0
        query_pos = pos
        query_feat = feat
        if self.clip_fusion in ['early', 'both']:
            text_context = text_emb.unsqueeze(1).expand(-1, query_feat.shape[1], -1)
            query_feat = torch.concat([query_feat, text_context], axis=-1)          # (B, N+Q, 6+F_aligned_dim)

        p, f = self.encoder({'pos': query_pos, 'x': query_feat.transpose(1, 2)})
        if self.decoder is not None:
            f = self.decoder(p, f).squeeze(-1)   # (B, F, N)
        if f.shape[-1] != pos.shape[1]:
            raise ValueError(
                f"Decoded point features must have one feature per scene point, got "
                f"features={f.shape}, pos={pos.shape}. Use a decoder that restores original point resolution."
            )

        point_feat = f.transpose(1, 2)            # (B, N, F)
        query_feat = self._interpolate_query_features(pos, point_feat, query, k=3)

        if return_all is True:
            return point_feat                        # (B, N, F)
        else: 
            return query_feat                        # (B, Q, F)


    def forward(self, pos, feat, text_feat, dtraj, pack=None):
        pass


    @torch.inference_mode()
    def inference(self, pos, feat, text_feat, query, num_sample=10,
                pack=None, teacher_forcing: bool = False, tf_t: None = None,
                deterministic: bool = True, num_inference_steps=None):
        if self.training:
            raise RuntimeError("model needs to be in eval mode for inference")

        n_b = query.shape[0]
        n_q = query.shape[1]
        query = query.reshape(n_b, n_q, -1)

        ft_text = self.clip_alignment(text_feat)
        ft_query = self.get_context(pos, feat, query, n_b, n_q, text_emb=ft_text)

        # if self.clip_fusion == 'late':
        #     ft_context = torch.cat([query, ft_text.unsqueeze(1).repeat(1, n_q, 1), ft_query], dim=-1)
        # elif self.clip_fusion == 'both':
        #     ft_query_global = self.clip_alignment_1(text_feat)
        #     ft_context = torch.cat([query, ft_query_global.unsqueeze(1).repeat(1, n_q, 1), ft_query], dim=-1)
        # else:
        #     ft_context = torch.cat([query, ft_query], dim=-1)

        if self.clip_fusion == 'late':
            ft_context = torch.cat([ft_text.unsqueeze(1).expand(-1, n_q, -1), ft_query], dim=-1)
        elif self.clip_fusion == 'both':
            ft_query_global = self.clip_alignment_1(text_feat)
            ft_context = torch.cat([ft_query_global.unsqueeze(1).expand(-1, n_q, -1), ft_query], dim=-1)
        else:
            ft_context = torch.cat([ft_query], dim=-1)




        if teacher_forcing:
            if pack is None:
                raise ValueError("teacher_forcing=True requires pack (batch['pack']) with ScaleTraj_sstep/scale (or log_scale).")

        if num_sample < 1:
            raise ValueError(f"num_sample must be >= 1, got {num_sample}")

        context_m = ft_context.unsqueeze(0).expand(num_sample, -1, -1, -1)
        context_m = context_m.reshape(num_sample * n_b, n_q, -1)

        if not teacher_forcing:
            pred_delta = self.cvae.inference(
                context_m,
                num_inference_steps=num_inference_steps or self.cvae.timesteps,
            )  # (M*B,Q,L,3)
        else:
            pack_m = {}
            for k, v in pack.items():
                if torch.is_tensor(v) and v.shape[0] == n_b:
                    pack_m[k] = v.unsqueeze(0).expand(num_sample, *([-1] * v.dim()))
                    pack_m[k] = pack_m[k].reshape(num_sample * n_b, *v.shape[1:])
                else:
                    pack_m[k] = v
            pred_delta = self.cvae.inference_teacher_forcing(context_m, pack=pack_m, t=tf_t)

        pred_traj = pred_delta.reshape(num_sample, n_b, n_q, -1, 3)
        pred_traj = torch.cumsum(pred_traj, dim=-2)
        pred_traj = pred_traj + query.unsqueeze(0).unsqueeze(-2)
        return pred_traj.permute(1, 2, 0, 3, 4).contiguous()


# def huber(x, delta=0.01):
#     # x: (..., D)
#     # 返回 (...,) 每个样本的 huber
#     return F.huber_loss(x, torch.zeros_like(x), delta=delta, reduction="none").mean(dim=-1)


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




@MODELS.register_module()
class ScaleKPST(BaseKPST):
    def __init__(self,
                 loss_args=None,
                 clip_align_args=None,
                 encoder_args=None,
                 decoder_args=None,
                 cvae_args=None,
                 **kwargs):
        super().__init__(loss_args=None, 
                         clip_align_args=clip_align_args,
                         encoder_args=encoder_args, decoder_args=decoder_args,
                         cvae_args=cvae_args)

        if loss_args is not None:
            self.a_weight = loss_args.a_weight
            self.k_weight = 15
            self.s_weight = loss_args.s_weight
            self.stp_weight = 2.0


    def forward(self, pos, feat, text_feat, dtraj, pack=None, huber_loss= False):
        if not self.training:
            raise RuntimeError("model needs to be in train mode for training")

        # pos = data['pos']                             # (B, N, 3)    # pos
        # feat = data['x']                              # (B, N, 6)     rgb + pos
        # text_feat = data['text_feat']                 # (B, F1)
        # dtraj = data['dtraj']                         # (B, Q, T, 3)

        n_b = dtraj.shape[0]
        n_q = dtraj.shape[1]
        query = dtraj[:, :, 0, :]                                # (B, Q, 3)
        ft_text = self.clip_alignment(text_feat)                 # (B, F1)
        


        ft_query = self.get_context(pos, feat, query, n_b, n_q, text_emb=ft_text)  # (B, Q, F2)


        # if self.clip_fusion == 'late':
        #     ft_context = torch.cat([query, ft_text.unsqueeze(1).repeat(1, n_q, 1), ft_query], dim=-1)  # (B, Q, 3+F1+F2)
        # elif self.clip_fusion == 'both':
        #     ft_query_global = self.clip_alignment_1(text_feat)   # (B, F1)
        #     ft_context = torch.cat([query, ft_query_global.unsqueeze(1).repeat(1, n_q, 1), ft_query], dim=-1)  # (B, Q, 3+F1+F2)
        # else:
        #     ft_context = torch.cat([query, ft_query], dim=-1)  # (B, Q, 3+F1)

        if self.clip_fusion == 'late':
            ft_context = torch.cat([ft_text.unsqueeze(1).expand(-1, n_q, -1), ft_query], dim=-1)  # (B, Q, 3+F1+F2)
        elif self.clip_fusion == 'both':
            ft_query_global = self.clip_alignment_1(text_feat)   # (B, F1)
            ft_context = torch.cat([ft_query_global.unsqueeze(1).expand(-1, n_q, -1), ft_query], dim=-1)  # (B, Q, 3+F1+F2)
        else:
            ft_context = torch.cat([ft_query], dim=-1)  # (B, Q, 3+F1)



        # we must use relative prediction for ScaleKPST
        delta_label = (dtraj[:, :, 1:] - dtraj[:, :, :-1])                         # (B, Q, T-1, 3)
        target_label = (dtraj[:, :, 1:] - dtraj[:, :, 0:1]).reshape(n_b, n_q, -1)  # (B, Q, (T-1)*3)
        pred, sstep_loss, scale_loss, diff_loss, step_loss_bq, diff_loss_per= \
            self.cvae(context=ft_context, target=delta_label, pack=pack, return_pred=True)
        pred = torch.cumsum(pred, dim=-2)     # (B, Q, T-1=4, 3), pos[t] - pos[0]
        pred = pred.reshape(n_b, n_q, -1)     # pos[t] - pos[0]

        if huber_loss:
            gt_delta = dtraj[:, :, 1:] - dtraj[:, :, :-1]
            mag = torch.norm(gt_delta, dim=-1).mean(dim=-1)

            tau = 0.002
            kappa = 10.0

            m = torch.sigmoid(kappa * (mag - tau))
            m = m.clamp(min=0.3, max=1.0)

            res = (pred - target_label).reshape(n_b, n_q, -1)
            per_q = huber_sum(res, delta=0.05)

            acc_loss_plain = per_q.mean()

            acc_loss_weighted = (per_q * m).sum(dim=1) / (m.sum(dim=1) + 1e-6)
            acc_loss_weighted = acc_loss_weighted.mean()

            lam = 1
            acc_loss = (1 - lam) * acc_loss_plain + lam * acc_loss_weighted

            step_loss_w = sstep_loss
            diff_loss_w = diff_loss

            loss = self.stp_weight * step_loss_w + self.k_weight * diff_loss_w + self.a_weight * acc_loss

            loss_pack = {
                "loss": loss,
                "step_loss": step_loss_w,
                "diff_loss": diff_loss_w,
                "acc_loss": acc_loss,
            }

        # 版本2

        # if huber_loss:
        #     # --- 1) 计算每个 query 的运动幅度 mag: (B,Q)
        #     gt_delta = dtraj[:, :, 1:] - dtraj[:, :, :-1]      # (B,Q,T-1,3)
        #     mag = torch.norm(gt_delta, dim=-1).mean(dim=-1)    # (B,Q)

        #     # --- 2) soft movement gate m: (B,Q) ∈ (0,1)
        #     tau = 0.002
        #     kappa = 50.0
        #     m = torch.sigmoid(kappa * (mag - tau))             # (B,Q)

        #     # --- 3) 计算 acc 的每个 query 残差 per_q: (B,Q)
        #     res = (pred - target_label).reshape(n_b, n_q, -1)  # (B,Q,D)
        #     per_q = huber_sum(res, delta=0.05)                 # (B,Q)

        #     # --- 4) 只在“运动 query”上做平均（不做 sum=1 的归一化）
        #     # 解释：分子是“运动权重下的误差总和”，分母是“运动权重总量”
        #     acc_loss = (per_q * m).sum(dim=1) / (m.sum(dim=1) + 1e-6)  # (B,)
        #     acc_loss = acc_loss.mean()                                  # scalar

        #     # --- 5) 你原有的 step/diff 加权方式保持不变（或你也可以用同样的 m 来加权 step）
        #     # 这里我保持你原有 step_loss_w / diff_loss_w 的写法（你可按需调整）

        #     # 如果你希望 step 也强调运动 query，可以这样：
        #     step_loss_w = (step_loss_bq * m).sum(dim=1) / (m.sum(dim=1) + 1e-6)
        #     step_loss_w = step_loss_w.mean()

        #     # diff_loss_per 如果是 (B*Q,) 那就用 m 展平后同样只在运动 query 上平均
        #     mN = m.reshape(-1)                       # (B*Q,)
        #     diff_loss_w = (diff_loss_per * mN).sum() / (mN.sum() + 1e-6)

        #     loss = self.stp_weight * step_loss_w + self.k_weight * diff_loss_w + self.a_weight * acc_loss

        #     loss_pack = {
        #         "loss": loss,
        #         "step_loss": step_loss_w,
        #         "diff_loss": diff_loss_w,
        #         "acc_loss": acc_loss,
        #     }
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
                 clip_sstep_tanh=False,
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
        self._ddim_t_cache = {}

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

    def predict_x0_from_eps_uniform(self, x_t: torch.Tensor, t: torch.Tensor, eps: torch.Tensor):
        sqrt_ab = self.sqrt_alphas_cumprod[t].to(device=x_t.device, dtype=x_t.dtype)
        sqrt_1mab = self.sqrt_one_minus_alphas_cumprod[t].to(device=x_t.device, dtype=x_t.dtype)
        return (x_t - sqrt_1mab * eps) / sqrt_ab.clamp(min=1e-8)

    def _clip_x0(self, x0: torch.Tensor):
        return torch.tanh(x0) if self.clip_sstep_tanh else x0

    def _get_ddim_t_list(self, num_inference_steps: int, device: torch.device):
        key = (int(num_inference_steps), str(device))
        t_list = self._ddim_t_cache.get(key)
        if t_list is not None and t_list.device == device:
            return t_list

        t_seq = torch.linspace(self.timesteps - 1, 0, steps=num_inference_steps, device=device)
        t_list = t_seq.round().long().clamp(0, self.timesteps - 1)
        t_list = torch.unique_consecutive(t_list)
        self._ddim_t_cache[key] = t_list
        return t_list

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

    @torch.inference_mode()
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

    @torch.inference_mode()
    def ddim_step_uniform(self, x_t: torch.Tensor, t: torch.Tensor, t_next: torch.Tensor,
                          cond: torch.Tensor, eta: float = 0.0):
        eps = self.eps_model.forward_uniform_t(x_t, t, cond)
        alpha_bar_t = self.alphas_cumprod[t].to(device=x_t.device, dtype=x_t.dtype)
        alpha_bar_next = self.alphas_cumprod[t_next].to(device=x_t.device, dtype=x_t.dtype)

        x0 = (x_t - torch.sqrt(1.0 - alpha_bar_t) * eps) / torch.sqrt(alpha_bar_t).clamp(min=1e-8)
        x0 = self._clip_x0(x0)

        sigma = eta * torch.sqrt((1.0 - alpha_bar_next) / (1.0 - alpha_bar_t).clamp(min=1e-8)) \
                    * torch.sqrt(1.0 - alpha_bar_t / alpha_bar_next.clamp(min=1e-8))

        dir_xt = torch.sqrt(torch.clamp(1.0 - alpha_bar_next - sigma**2, min=0.0)) * eps
        noise = torch.randn_like(x_t) if eta > 0 else 0.0
        x_next = torch.sqrt(alpha_bar_next) * x0 + dir_xt + sigma * noise
        return x_next, x0, eps

    @torch.inference_mode()
    def inference(self, context: torch.Tensor, num_inference_steps: int = 50, eta: float = 0.0):
        """
        return: pred_traj (B,Q,traj_length,3) which is directly the delta vectors (scale*step)
        """
        if num_inference_steps is None:
            num_inference_steps = self.timesteps
        if num_inference_steps < 2:
            raise ValueError(f"num_inference_steps must be >= 2, got {num_inference_steps}")

        B, Q = context.shape[:2]
        N = B * Q
        cond = context.reshape(N, -1)

        x = torch.randn((N, self.x_dim), device=context.device, dtype=context.dtype)

        t_list = self._get_ddim_t_list(num_inference_steps, context.device)

        for i in range(len(t_list) - 1):
            x, _, _ = self.ddim_step_uniform(x, t_list[i], t_list[i + 1], cond, eta=eta)

        # recompute x0 at t=0
        t0 = torch.zeros((), device=context.device, dtype=torch.long)
        eps = self.eps_model.forward_uniform_t(x, t0, cond)
        x0 = self.predict_x0_from_eps_uniform(x, t0, eps)
        x0 = self._clip_x0(x0)

        pred_traj = x0.view(B, Q, self.traj_length, 3)
        return pred_traj

    @torch.inference_mode()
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
        half = dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(0, half, dtype=torch.float32) / (half - 1))
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, t: torch.Tensor):
        # t: (N,)
        args = t.float().unsqueeze(1) * self.freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


def _modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class _AdaLNTransformerBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 6 * d_model),
        )
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
            self.adaLN_modulation(cond).chunk(6, dim=-1)

        attn_in = _modulate(self.norm1(x), shift_msa, scale_msa)
        attn_out = self.attn(attn_in, attn_in, attn_in, need_weights=False)[0]
        x = x + gate_msa.unsqueeze(1) * attn_out

        mlp_in = _modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(mlp_in)
        return x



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

        self.pos_emb = nn.Parameter(torch.zeros(1, traj_length, d_model))
        nn.init.normal_(self.pos_emb, std=0.02)

        self.blocks = nn.ModuleList([
            _AdaLNTransformerBlock(d_model=d_model, nhead=nhead, dropout=dropout)
            for _ in range(depth)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.step_out = nn.Linear(d_model, 3)

    def _encode_chunked(self, tokens: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        tokens: (N, S, D)
        cond: (N, D)
        """
        N = tokens.size(0)
        # 避免 N*nhead 触发 kernel grid 上限
        max_N = max(1, self.max_blocks // self.nhead)

        if N <= max_N:
            for block in self.blocks:
                tokens = block(tokens, cond)
            return tokens

        outs = []
        # 可以把 max_N 调成 256/512 的倍数更利于吞吐
        for token_chunk, cond_chunk in zip(tokens.split(max_N, dim=0), cond.split(max_N, dim=0)):
            for block in self.blocks:
                token_chunk = block(token_chunk, cond_chunk)
            outs.append(token_chunk)
        return torch.cat(outs, dim=0)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        N = x_t.shape[0]
        step_t = x_t.view(N, self.L, 3)                 # (N, L, 3)

        step_tok = self.step_in(step_t)                 # (N, L, d_model)
        tokens = step_tok + self.pos_emb[:, :step_tok.size(1), :]

        cond_emb = self.cond_in(cond) + self.t_proj(self.t_emb(t))  # (N, d_model)
        h = self._encode_chunked(tokens, cond_emb)                  # (N, L, d_model)
        h = self.final_norm(h)

        eps_steps = self.step_out(h).reshape(N, self.L * 3)         # (N, L*3)
        return eps_steps

    def forward_uniform_t(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        N = x_t.shape[0]
        step_t = x_t.view(N, self.L, 3)

        step_tok = self.step_in(step_t)
        tokens = step_tok + self.pos_emb[:, :step_tok.size(1), :]

        time = self.t_proj(self.t_emb(t.reshape(1)))
        cond_emb = self.cond_in(cond) + time

        h = self._encode_chunked(tokens, cond_emb)
        h = self.final_norm(h)
        return self.step_out(h).reshape(N, self.L * 3)



# 0：原版
# 1：初版
# 2：增大了acc_loss参数和 w作为和的形式
# 3：GPT润色
