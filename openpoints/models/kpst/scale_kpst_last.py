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
                cvae_args.condition_dim = in_channels + clip_align_args.aligned_width + 3
            elif clip_align_args.fusion == 'both':
                cvae_args.condition_dim = in_channels + clip_align_args.aligned_width_1 + 3
            else:
                cvae_args.condition_dim = in_channels + 3
            self.cvae = build_model_from_cfg(cvae_args)






    def get_context(self, pos, feat, query, n_b, n_q, text_emb=None, return_all=False):
        query_pos = torch.concat([pos, query], axis=-2)                                       # (B, N+Q, 3)
        query_feat = torch.concat([feat, self.query_embedding.repeat(n_b, n_q, 1)], axis=-2)  # (B, N+Q, 6)
        if self.clip_fusion in ['early', 'both']:
            query_feat = torch.concat([query_feat, text_emb.unsqueeze(-2).repeat(1, query_feat.shape[1], 1)], axis=-1)          # (B, N+Q, 6+F_aligned_dim)

        p, f = self.encoder({'pos': query_pos, 'x': query_feat.transpose(1, 2)})
        if self.decoder is not None:
            f = self.decoder(p, f).squeeze(-1)   # (B, F, N+Q)

        if return_all is True:
            return f.transpose(1, 2)                 # (B, N+Q, F)
        else: 
            return f[:, :, -n_q:].transpose(1, 2)    # (B, Q, F)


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

        if self.clip_fusion == 'late':
            ft_context = torch.cat([query, ft_text.unsqueeze(1).repeat(1, n_q, 1), ft_query], dim=-1)
        elif self.clip_fusion == 'both':
            ft_query_global = self.clip_alignment_1(text_feat)
            ft_context = torch.cat([query, ft_query_global.unsqueeze(1).repeat(1, n_q, 1), ft_query], dim=-1)
        else:
            ft_context = torch.cat([query, ft_query], dim=-1)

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
                 cvae_args=None,
                 **kwargs):
        super().__init__(loss_args=None, 
                         clip_align_args=clip_align_args,
                         encoder_args=encoder_args, decoder_args=decoder_args,
                         cvae_args=cvae_args)

        if loss_args is not None:
            self.a_weight = loss_args.a_weight
            self.k_weight = loss_args.k_weight
            self.s_weight = loss_args.s_weight
            self.stp_weight = 1.0


    def forward(self, pos, feat, text_feat, dtraj, pack=None):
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
        if self.clip_fusion == 'late':
            ft_context = torch.cat([query, ft_text.unsqueeze(1).repeat(1, n_q, 1), ft_query], dim=-1)  # (B, Q, 3+F1+F2)
        elif self.clip_fusion == 'both':
            ft_query_global = self.clip_alignment_1(text_feat)   # (B, F1)
            ft_context = torch.cat([query, ft_query_global.unsqueeze(1).repeat(1, n_q, 1), ft_query], dim=-1)  # (B, Q, 3+F1+F2)
        else:
            ft_context = torch.cat([query, ft_query], dim=-1)  # (B, Q, 3+F1)

        # we must use relative prediction for ScaleKPST
        delta_label = (dtraj[:, :, 1:] - dtraj[:, :, :-1])                         # (B, Q, T-1, 3)
        target_label = (dtraj[:, :, 1:] - dtraj[:, :, 0:1]).reshape(n_b, n_q, -1)  # (B, Q, (T-1)*3)
        pred, sstep_loss, scale_loss, diff_loss = \
            self.cvae(context=ft_context, target=delta_label, pack=pack, return_pred=True)
        pred = torch.cumsum(pred, dim=-2)     # (B, Q, T-1=4, 3), pos[t] - pos[0]
        pred = pred.reshape(n_b, n_q, -1)     # pos[t] - pos[0]
        acc_loss = torch.mean(torch.sum((pred - target_label) ** 2, dim=-1))   # recovered accumulative shift  
        
        # loss = self.stp_weight * sstep_loss + self.s_weight * scale_loss + self.k_weight * diff_loss + self.a_weight * acc_loss 
        loss = self.stp_weight * sstep_loss + self.s_weight * scale_loss + self.k_weight * diff_loss + 1 * acc_loss 

        loss_pack = {
            "loss": loss,
            "step_loss": sstep_loss,
            "scale_loss": scale_loss,
            "diff_loss": diff_loss,
            "acc_loss": acc_loss,
        }
        return loss_pack

    

@MODELS.register_module()
class ScaleTrajDiffusion(nn.Module):
    """
    Conditional DDPM/DDIM on sstep only, and regress scale by a deterministic head (square).

    Returns:
      if return_pred=False: (sstep_loss, scale_loss, diff_loss)
      if return_pred=True : (pred_traj,  sstep_loss, scale_loss, diff_loss)
    """
    def __init__(self,
                 scale_method='TLN',
                 traj_length=4,
                 timesteps=100,
                 beta_start=1e-4,
                 beta_end=2e-2,
                 hidden=512,
                 depth=4,
                 t_dim=128,
                 dropout=0.0,
                 condition_dim=None,
                 eps=1e-6,
                 # ---- knobs ----
                 clip_sstep_tanh=True,          # clip x0_pred(sstep) by tanh for stability
                 scale_use_sstep=False,          # scale_head input = [cond, sstep] (recommended)
                 scale_head_hidden=256,
                 scale_dropout=0.1,
                 scale_max=None,                # e.g. 2.0/5.0 to hard-cap scale in inference; None=disable
                 ):
        super().__init__()
        if scale_method != 'TLN':
            raise ValueError(f"ScaleTrajDiffusion (sstep diffusion + scale regression) currently implemented for TLN only, but got {scale_method}")
        if condition_dim is None:
            raise ValueError("ScaleTrajDiffusion needs condition_dim")
        
        self.min_snr_gamma = 5.0

        self.scale_method = scale_method
        self.traj_length = traj_length 
        self.timesteps = int(timesteps)
        self.eps = float(eps)

        self.clip_sstep_tanh = bool(clip_sstep_tanh)
        self.scale_use_sstep = bool(scale_use_sstep)
        self.scale_max = scale_max

        self.sstep_dim = traj_length * 3
        self.x_dim = self.sstep_dim  # ✅ diffusion only on sstep

        # --- Denoiser on sstep only ---
        self.eps_model = _CondEpsTransformerSStep(
            traj_length=self.traj_length,
            cond_dim=condition_dim,
            d_model=256,
            nhead=8,
            depth=6,
            dropout=dropout,
            t_dim=t_dim,
        )

        # --- scale regression head (square) ---
        scale_in_dim = condition_dim + (self.sstep_dim if self.scale_use_sstep else 0)
        self.scale_head = nn.Sequential(
            nn.LayerNorm(scale_in_dim),
            nn.Linear(scale_in_dim, scale_head_hidden),
            nn.SiLU(),
            nn.Dropout(scale_dropout),
            nn.Linear(scale_head_hidden, 1),
        )

        # --- DDPM schedule (keep your cosine if you want; here keep cosine with cap) ---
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
        alphas_cumprod_prev = torch.cat([torch.ones(1, dtype=torch.float32), alphas_cumprod[:-1]], dim=0)

        print("alpha_bar_T:", alphas_cumprod[-1].item())


        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        posterior_variance = posterior_variance.clamp(min=1e-20)
        self.register_buffer("posterior_variance", posterior_variance)
        self.register_buffer("posterior_log_variance_clipped", torch.log(posterior_variance))

        self.register_buffer(
            "posterior_mean_coef1",
            betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod),
        )
        self.register_buffer(
            "posterior_mean_coef2",
            (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod),
        )

    # ScaleTrajDiffusion.__init__ 里加两个超参（从 cfg 传进来）
        # self.min_snr_gamma = getattr(vae_args, "min_snr_gamma", None)  # e.g. 5.0 or None

    def _snr(self, t: torch.LongTensor):
        # t: (N,)
        # self.alphas_cumprod: (T,)
        abar = self.alphas_cumprod.to(t.device)[t]                 # (N,)
        snr = abar / torch.clamp(1.0 - abar, min=1e-8)             # (N,)
        return snr

    def _diff_loss_eps(self, eps_pred, noise, t):
        # eps_pred/noise: (N, D)
        per = (eps_pred - noise).pow(2).mean(dim=-1)               # (N,)
        if self.min_snr_gamma is None:
            return per.mean()

        snr = self._snr(t)                                         # (N,)
        gamma = self.min_snr_gamma
        w = torch.minimum(snr, gamma * torch.ones_like(snr))        # min(snr, gamma)
        w = w / torch.clamp(snr, min=1e-8)                          # epsilon预测：除以snr
        return (w * per).mean()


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

    def _clip_sstep(self, sstep: torch.Tensor):
        return torch.tanh(sstep) if self.clip_sstep_tanh else sstep

    def _pred_scale_from(self, cond_flat: torch.Tensor, sstep_flat: torch.Tensor):
        if self.scale_use_sstep:
            inp = torch.cat([cond_flat, sstep_flat], dim=-1)
        else:
            inp = cond_flat
        u = self.scale_head(inp)                       # (N,1)
        scale = u * u + self.eps                       # ✅ square => positive
        return scale

    def forward(self, context, target, pack=None, return_pred=False):
        if pack is None or ('ScaleTraj_sstep' not in pack) or ('ScaleTraj_scale' not in pack):
            raise ValueError("ScaleTrajDiffusion requires pack['ScaleTraj_sstep'] and pack['ScaleTraj_scale'].")

        gt_sstep = pack['ScaleTraj_sstep']  # (B,Q,sstep_dim)
        gt_scale = pack['ScaleTraj_scale']  # (B,Q,1)


        B, Q = gt_sstep.shape[0], gt_sstep.shape[1]
        N = B * Q
        cond = context.reshape(N, -1)

        # --- diffusion on sstep ---
        x0 = gt_sstep.reshape(N, -1)                  # (N, sstep_dim)
        t = torch.randint(0, self.timesteps, (N,), device=x0.device, dtype=torch.long)

        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)

        eps_pred = self.eps_model(x_t, t, cond)
        # diff_loss = F.mse_loss(eps_pred, noise)
        diff_loss = self._diff_loss_eps(eps_pred, noise, t)


        sstep_pred = self.predict_x0_from_eps(x_t, t, eps_pred)
        sstep_pred = self._clip_sstep(sstep_pred)
        sstep_pred_bq = sstep_pred.view(B, Q, -1)

        # supervised sstep loss (keep same style as CVAE)
        sstep_loss = torch.mean(torch.sum((sstep_pred_bq - gt_sstep) ** 2, dim=-1))

        # --- scale regression (deterministic) ---
        # IMPORTANT: detach sstep for scale head so scale loss doesn't backprop through diffusion
        scale_pred_flat = self._pred_scale_from(cond, sstep_pred.detach())  # (N,1)
        scale_pred = scale_pred_flat.view(B, Q, 1)

        scale_loss = F.smooth_l1_loss(scale_pred, gt_scale)

        # reconstruct delta traj
        pred_step = sstep_pred_bq.view(B, Q, self.traj_length, 3)
        pred_traj = pred_step * scale_pred.view(B, Q, 1, 1)

        if not return_pred:
            return sstep_loss, scale_loss, diff_loss
        return pred_traj, sstep_loss, scale_loss, diff_loss

    @torch.no_grad()
    def ddim_step(self, x_t: torch.Tensor, t: torch.Tensor, t_next: torch.Tensor,
                  cond: torch.Tensor, eta: float = 0.0):
        eps = self.eps_model(x_t, t, cond)
        alpha_bar_t = self._extract(self.alphas_cumprod, t, x_t.shape)
        alpha_bar_next = self._extract(self.alphas_cumprod, t_next, x_t.shape)

        x0 = (x_t - torch.sqrt(1.0 - alpha_bar_t) * eps) / torch.sqrt(alpha_bar_t).clamp(min=1e-8)
        x0 = self._clip_sstep(x0)

        sigma = eta * torch.sqrt((1.0 - alpha_bar_next) / (1.0 - alpha_bar_t).clamp(min=1e-8)) \
                    * torch.sqrt(1.0 - alpha_bar_t / alpha_bar_next.clamp(min=1e-8))

        dir_xt = torch.sqrt(torch.clamp(1.0 - alpha_bar_next - sigma**2, min=0.0)) * eps
        noise = torch.randn_like(x_t) if eta > 0 else 0.0
        x_next = torch.sqrt(alpha_bar_next) * x0 + dir_xt + sigma * noise
        return x_next, x0, eps
# cd "/home/ljx/文档/work/general_flow" && \
# tar -czf /home/ljx/文档/work/general_flow/gf.tgz \
#   --exclude='./process_data' \
#   --exclude='./log' \
#   . && \
# scp /home/ljx/文档/work/general_flow/gf.tgz ljx@gpu8:/tmp/ && \
# ssh ljx@gpu8 'mkdir -p "/home/ljx/jx_data/general_flow" && tar -xzf /home/ljx/文档/work/general_flow/gf.tgz -C "/home/ljx/jx_data/general_flow"'

    @torch.no_grad()
    def inference(self, context: torch.Tensor, num_inference_steps: int = 20, eta: float = 0.0):
        B, Q = context.shape[:2]
        N = B * Q
        cond = context.reshape(N, -1)

        x = torch.randn((N, self.x_dim), device=context.device, dtype=context.dtype)

        # --- build time list, make sure it ends with 0 ---
        t_seq = torch.linspace(self.timesteps - 1, 0, steps=num_inference_steps, device=context.device)
        t_list = t_seq.round().long().clamp(0, self.timesteps - 1)
        t_list = torch.unique_consecutive(t_list)
        if t_list[-1].item() != 0:
            t_list = torch.cat([t_list, torch.zeros(1, device=context.device, dtype=t_list.dtype)], dim=0)

        # --- DDIM sampling ---
        for i in range(len(t_list) - 1):
            t = t_list[i].repeat(N)
            t_next = t_list[i + 1].repeat(N)
            x, _, _ = self.ddim_step(x, t, t_next, cond, eta=eta)

        # ✅ IMPORTANT: recompute x0 at t=0 using the final x
        t0 = torch.zeros((N,), device=context.device, dtype=torch.long)
        eps = self.eps_model(x, t0, cond)
        x0 = self.predict_x0_from_eps(x, t0, eps)
        x0 = self._clip_sstep(x0)

        sstep = x0.view(B, Q, -1)
        scale = self._pred_scale_from(cond, x0).view(B, Q, 1)

        if self.scale_max is not None:
            scale = scale.clamp(max=float(self.scale_max))

        pred_step = sstep.view(B, Q, self.traj_length, 3)
        pred_traj = pred_step * scale.view(B, Q, 1, 1)
        return pred_traj


    @torch.no_grad()
    def inference_teacher_forcing(self, context: torch.Tensor, pack: dict, t: None = None):
        """
        用 GT sstep 合成 x_t，然后做一次 eps_pred->x0_pred（不走完整采样链）；
        scale 仍用回归头。
        """
        assert pack is not None and "ScaleTraj_sstep" in pack and "ScaleTraj_scale" in pack
        gt_sstep = pack["ScaleTraj_sstep"]
        B, Q = gt_sstep.shape[:2]
        N = B * Q

        cond = context.reshape(N, -1)
        x0 = gt_sstep.reshape(N, -1)

        if t is None:
            tt = torch.randint(0, self.timesteps, (N,), device=x0.device, dtype=torch.long)
        else:
            tt = torch.full((N,), int(t), device=x0.device, dtype=torch.long)

        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, tt, noise)

        eps_pred = self.eps_model(x_t, tt, cond)
        x0_pred = self.predict_x0_from_eps(x_t, tt, eps_pred)
        x0_pred = self._clip_sstep(x0_pred)

        scale = self._pred_scale_from(cond, x0_pred).view(B, Q, 1)

        pred_step = x0_pred.view(B, Q, self.traj_length, 3)
        pred_traj = pred_step * scale.view(B, Q, 1, 1)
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
    """
    Denoiser for x_t = sstep_t only.

    Input:
      x_t: (N, L*3)
      t:   (N,)
      cond:(N, C)
    Output:
      eps_pred: (N, L*3)
    """
    def __init__(
        self,
        traj_length: int,
        cond_dim: int,
        d_model: int = 256,
        nhead: int = 8,
        depth: int = 6,
        dropout: float = 0.0,
        t_dim: int = 128,
    ):
        super().__init__()
        self.L = traj_length
        self.d_model = d_model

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

        # pos embedding: 1(cond)+L(steps)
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

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        N = x_t.shape[0]
        step_t = x_t.view(N, self.L, 3)                 # (N, L, 3)

        step_tok = self.step_in(step_t)                 # (N, L, d_model)
        cond_tok = self.cond_in(cond).unsqueeze(1)      # (N, 1, d_model)

        tokens = torch.cat([cond_tok, step_tok], dim=1) # (N, 1+L, d_model)

        time = self.t_proj(self.t_emb(t)).unsqueeze(1)  # (N, 1, d_model)
        tokens = tokens + self.pos_emb[:, :tokens.size(1), :] + time

        h = self.encoder(tokens)                        # (N, 1+L, d_model)
        h_steps = h[:, 1:, :]                           # (N, L, d_model)

        eps_steps = self.step_out(h_steps).reshape(N, self.L * 3)  # (N, L*3)
        return eps_steps
