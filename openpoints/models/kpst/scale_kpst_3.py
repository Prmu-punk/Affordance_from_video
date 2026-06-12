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

from diffusers import DDIMScheduler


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
        for i in range(num_sample):
            if not teacher_forcing:
                # free-running: 从纯噪声开始反推
                # 你的 diffusion inference 最好支持 deterministic=True/False
                # pred_delta = self.cvae.inference(ft_context)  # (B,Q,L,3)
                pred_delta = self.cvae.inference(ft_context, num_inference_steps=10, eta=0.0)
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
            self.stp_weight = 2.0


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
        
        loss = self.stp_weight * sstep_loss + self.s_weight * scale_loss + self.k_weight * diff_loss + self.a_weight * acc_loss 

        loss_pack = {
            "loss": loss,
            "step_loss": sstep_loss,
            "scale_loss": scale_loss,
            "diff_loss": diff_loss,
            "acc_loss": acc_loss,
        }
        return loss_pack


# @MODELS.register_module()
class ScaleTrajDiffusion(nn.Module):
    """
    Joint diffusion on x = [sstep (L*3), log_scale (1)] for TLN/TDN.
    Uses diffusers.DDIMScheduler for both training(add_noise) and inference(DDIM sampling).
    """

    def __init__(
        self,
        scale_method: str = "TLN",
        traj_length: int = 4,
        timesteps: int = 100,
        hidden: int = 512,
        depth: int = 4,
        dropout: float = 0.0,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        beta_schedule: str = "linear",   # "linear" or "squaredcos_cap_v2" (cosine)
        condition_dim: int = None,

        # loss weights (keep your style)
        a_weight: float = 1.0,     # accumulative/acc loss (outside this module typically)
        s_weight: float = 25.0,    # scale loss weight (outside)
        k_weight: float = 1.0,     # here used as diffusion loss weight (you现在叫 k_weight 也行)

        # balance eps loss between sstep and log_scale
        u_weight: float = None,    # if None, default = sstep_dim / 1

        # numeric stability
        eps: float = 1e-6,
        clip_sstep: float = 5.0,   # clip x0_pred sstep part in inference
        clip_u_min: float = -6.0,  # log_scale clamp range in inference
        clip_u_max: float = 3.0,
        scale_loss_in_log: bool = True,  # recommend True
    ):
        super().__init__()
        if scale_method not in ["TLN", "TDN", "SDN"]:
            raise ValueError(f"scale_method must be TLN/TDN/SDN, got {scale_method}")
        if scale_method == "SDN":
            raise ValueError("This joint [sstep, log_scale] design assumes TLN/TDN (global scale). "
                             "For SDN you need per-step scales -> x_dim changes.")

        if condition_dim is None:
            raise ValueError("ScaleTrajDiffusion requires condition_dim (context dim).")

        self.scale_method = scale_method
        self.traj_length = traj_length
        self.timesteps = int(timesteps)

        self.sstep_dim = traj_length * 3
        self.x_dim = self.sstep_dim + 1

        self.eps = float(eps)
        self.clip_sstep = float(clip_sstep)
        self.clip_u_min = float(clip_u_min)
        self.clip_u_max = float(clip_u_max)
        self.scale_loss_in_log = bool(scale_loss_in_log)

        # loss weights (you can keep using cfg.model.criterion_args outside)
        self.a_weight = float(a_weight)
        self.s_weight = float(s_weight)
        self.k_weight = float(k_weight)

        # balance u channel in diffusion loss
        if u_weight is None:
            # make per-channel contribution similar (12 dims vs 1 dim)
            u_weight = float(self.sstep_dim)
        self.u_weight = float(u_weight)

        # ----- denoiser (your transformer already has 2 heads) -----
        self.eps_model = _CondEpsTransformer(
            traj_length=traj_length,
            cond_dim=condition_dim,
            d_model=hidden,
            depth=depth,
            dropout=dropout,
        )

        # ----- diffusers scheduler -----
        # NOTE: import here to make the failure obvious at init time
        from diffusers import DDIMScheduler

        # beta_schedule:
        # - "linear" matches your old code
        # - "squaredcos_cap_v2" is cosine, much friendlier when timesteps is small
        self.scheduler = DDIMScheduler(
            num_train_timesteps=self.timesteps,
            beta_start=float(beta_start),
            beta_end=float(beta_end),
            beta_schedule=beta_schedule,
            clip_sample=False,
            prediction_type="epsilon",
        )
        # keep a buffer copy for fast alpha_bar extraction (and move with model.to(device))
        self.register_buffer("alphas_cumprod", self.scheduler.alphas_cumprod.clone(), persistent=False)

    # ---------------- packing / unpacking ----------------
    def _pack_x0(self, sstep: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """
        sstep: (B,Q,sstep_dim)
        scale: (B,Q,1) > 0
        return x0: (B,Q,x_dim) = [sstep, log(scale+eps)]
        """
        u = torch.log(scale.clamp(min=0.0) + self.eps)
        return torch.cat([sstep, u], dim=-1)

    def _unpack_x0(self, x0: torch.Tensor, clip_u: bool = False):
        """
        x0: (B,Q,x_dim) or (N,x_dim)
        return:
          sstep: same leading dims, sstep_dim
          scale: same leading dims, 1
          u:     same leading dims, 1
        """
        s = x0[..., : self.sstep_dim]
        u = x0[..., self.sstep_dim : self.sstep_dim + 1]
        if clip_u:
            u = u.clamp(min=self.clip_u_min, max=self.clip_u_max)
        scale = torch.exp(u) - self.eps
        # keep positive
        scale = scale.clamp(min=0.0)
        return s, scale, u

    def _clip_x0_pred(self, x0_pred: torch.Tensor) -> torch.Tensor:
        """
        Only used in inference to prevent explosion.
        """
        s = x0_pred[..., : self.sstep_dim].clamp(-self.clip_sstep, self.clip_sstep)
        u = x0_pred[..., self.sstep_dim : self.sstep_dim + 1].clamp(self.clip_u_min, self.clip_u_max)
        return torch.cat([s, u], dim=-1)

    # ---------------- trajectory reconstruction (keep same as CVAE style) ----------------
    def _generate_trajectory(self, pred_step: torch.Tensor, pred_scale: torch.Tensor) -> torch.Tensor:
        """
        pred_step: (B,Q,L*3)
        pred_scale:(B,Q,1)
        return pred_traj: (B,Q,L,3)
        """
        B, Q = pred_step.shape[0], pred_step.shape[1]
        traj = (pred_step * pred_scale).view(B, Q, self.traj_length, 3)
        return traj

    # ---------------- core math helpers ----------------
    def _extract_alpha_bar(self, t: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        """
        t: (N,) long, values in [0, T-1]
        return alpha_bar_t shaped (N,1) broadcastable to like
        """
        # alphas_cumprod on same device as model
        a = self.alphas_cumprod.gather(0, t).to(device=like.device, dtype=like.dtype)  # (N,)
        while a.ndim < like.ndim:
            a = a.unsqueeze(-1)
        return a

    def predict_x0_from_eps(self, x_t: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        alpha_bar = self._extract_alpha_bar(t, x_t)
        return (x_t - torch.sqrt(1.0 - alpha_bar) * eps) / torch.sqrt(alpha_bar)

    # ---------------- training forward ----------------
    def forward(self, context, target, pack=None, return_pred=False):
        """
        context: (B,Q,C)
        pack must contain:
          ScaleTraj_sstep: (B,Q,sstep_dim)
          ScaleTraj_scale: (B,Q,1)
        """
        if pack is None or ("ScaleTraj_sstep" not in pack) or ("ScaleTraj_scale" not in pack):
            raise ValueError("ScaleTrajDiffusion requires pack['ScaleTraj_sstep'] and pack['ScaleTraj_scale'].")

        gt_sstep = pack["ScaleTraj_sstep"]  # (B,Q,12)
        gt_scale = pack["ScaleTraj_scale"]  # (B,Q,1)

        B, Q = gt_sstep.shape[:2]
        N = B * Q
        cond = context.reshape(N, -1)

        x0 = self._pack_x0(gt_sstep, gt_scale).reshape(N, self.x_dim)  # (N,13)

        t = torch.randint(0, self.timesteps, (N,), device=x0.device, dtype=torch.long)
        noise = torch.randn_like(x0)

        # diffusers: q(x_t | x0)
        x_t = self.scheduler.add_noise(x0, noise, t)

        eps_pred = self.eps_model(x_t, t, cond)

        # ---- balanced diffusion loss on channels ----
        noise_s = noise[:, : self.sstep_dim]
        noise_u = noise[:, self.sstep_dim : self.sstep_dim + 1]
        eps_s = eps_pred[:, : self.sstep_dim]
        eps_u = eps_pred[:, self.sstep_dim : self.sstep_dim + 1]

        diff_s = F.mse_loss(eps_s, noise_s)  # mean
        diff_u = F.mse_loss(eps_u, noise_u)  # mean
        diff_loss = diff_s + self.u_weight * diff_u
        # --------------------------------------------

        # auxiliary reconstruction losses (like CVAE style)
        x0_pred = self.predict_x0_from_eps(x_t, t, eps_pred).reshape(B, Q, self.x_dim)
        pred_sstep, pred_scale, pred_u = self._unpack_x0(x0_pred, clip_u=False)

        sstep_loss = torch.mean(torch.sum((pred_sstep - gt_sstep) ** 2, dim=-1))

        if self.scale_loss_in_log:
            gt_u = torch.log(gt_scale.clamp(min=0.0) + self.eps)
            scale_loss = torch.mean(torch.sum((pred_u - gt_u) ** 2, dim=-1))
        else:
            scale_loss = torch.mean(torch.sum((pred_scale - gt_scale) ** 2, dim=-1))

        pred_traj = self._generate_trajectory(pred_sstep, pred_scale)  # (B,Q,L,3)

        if not return_pred:
            return sstep_loss, scale_loss, diff_loss
        return pred_traj, sstep_loss, scale_loss, diff_loss

    # ---------------- inference: DDIM sampling via diffusers ----------------
    @torch.no_grad()
    def inference(self, context, num_inference_steps: int = 10, eta: float = 0.0, clip_x0: bool = True):
        """
        context: (B,Q,C)
        num_inference_steps: K steps (e.g. 10/20/50)
        eta: 0 => deterministic DDIM (recommended for robot)
        """
        B, Q = context.shape[:2]
        N = B * Q
        cond = context.reshape(N, -1)

        # init from N(0,1)
        x = torch.randn((N, self.x_dim), device=context.device, dtype=context.dtype)

        # build inference timetable
        self.scheduler.set_timesteps(num_inference_steps)
        timesteps = self.scheduler.timesteps.to(device=context.device)

        for ti in timesteps:
            # ti is a scalar tensor
            t_batch = ti.repeat(N).long()
            eps = self.eps_model(x, t_batch, cond)
            out = self.scheduler.step(
                model_output=eps,
                timestep=ti,
                sample=x,
                eta=eta,
            )
            x = out.prev_sample

        # x is approx x0
        if clip_x0:
            x = self._clip_x0_pred(x)

        x = x.reshape(B, Q, self.x_dim)
        pred_sstep, pred_scale, _ = self._unpack_x0(x, clip_u=True)

        pred_traj = self._generate_trajectory(pred_sstep, pred_scale)  # (B,Q,L,3)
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


class _CondEpsTransformer(nn.Module):
    """
    Joint denoiser for x_t = [sstep_t (L*3), log_scale_t (1)].

    Input:
      x_t: (N, L*3 + 1)
      t:   (N,)
      cond:(N, C)
    Output:
      eps_pred: (N, L*3 + 1)  # noise for both sstep and log_scale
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

        # step tokens: 3 -> d_model
        self.step_in = nn.Linear(3, d_model)

        # scale token: 1 -> d_model
        self.scale_in = nn.Linear(1, d_model)

        # cond token: C -> d_model
        self.cond_in = nn.Sequential(
            nn.Linear(cond_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        # time embedding -> d_model
        self.t_emb = _SinusoidalTimeEmb(t_dim)
        self.t_proj = nn.Sequential(
            nn.Linear(t_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        # pos embedding: 1(cond)+1(scale)+L(steps)
        self.pos_emb = nn.Parameter(torch.zeros(1, 2 + traj_length, d_model))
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

        # output heads
        self.step_out = nn.Linear(d_model, 3)   # per step token
        self.scale_out = nn.Linear(d_model, 1)  # scale token

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        N = x_t.shape[0]
        # split x_t
        step_t = x_t[:, : self.L * 3].view(N, self.L, 3)       # (N, L, 3)
        log_scale_t = x_t[:, self.L * 3 : self.L * 3 + 1]      # (N, 1)

        step_tok = self.step_in(step_t)                        # (N, L, d_model)
        scale_tok = self.scale_in(log_scale_t).unsqueeze(1)    # (N, 1, d_model)
        cond_tok = self.cond_in(cond).unsqueeze(1)             # (N, 1, d_model)

        tokens = torch.cat([cond_tok, scale_tok, step_tok], dim=1)  # (N, 2+L, d_model)

        time = self.t_proj(self.t_emb(t)).unsqueeze(1)              # (N, 1, d_model)
        tokens = tokens + self.pos_emb[:, : tokens.size(1), :] + time

        h = self.encoder(tokens)                      # (N, 2+L, d_model)

        # token 0 is cond, token 1 is scale, tokens 2.. are steps
        h_scale = h[:, 1:2, :]                        # (N,1,d_model)
        h_steps = h[:, 2:, :]                         # (N,L,d_model)

        eps_scale = self.scale_out(h_scale).squeeze(1)             # (N,1)
        eps_steps = self.step_out(h_steps).reshape(N, self.L * 3)  # (N,L*3)

        return torch.cat([eps_steps, eps_scale], dim=-1)           # (N, L*3+1)
