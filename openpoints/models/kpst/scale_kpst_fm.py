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
        
        # loss = self.stp_weight * sstep_loss + self.s_weight * scale_loss + self.k_weight * diff_loss + self.a_weight * acc_loss 
        # loss = self.stp_weight * sstep_loss + self.s_weight * scale_loss + self.k_weight * diff_loss + 0 * acc_loss 
        loss = self.k_weight * diff_loss + 0 * acc_loss 


        loss_pack = {
            "loss": loss,
            "step_loss": sstep_loss,
            "scale_loss": scale_loss,
            "diff_loss": diff_loss,
            "acc_loss": acc_loss,
        }
        return loss_pack

    
@MODELS.register_module()
class ScaleTrajFlowMatchSquare(nn.Module):
    """
    Rectified Flow / Flow Matching (linear path) on x0 = [sstep, u], where scale = u^2 + eps
    No log/exp.

    forward(return_pred=True) returns:
      pred_traj (B,Q,L,3)  # delta trajectory
      sstep_loss, scale_loss, fm_loss
    """
    def __init__(self,
                 scale_method='TLN',
                 traj_length=4,
                 timesteps=100,          # only used to embed t as an integer token
                 hidden=512,
                 depth=4,
                 t_dim=128,
                 dropout=0.0,
                 condition_dim=6,
                 u_weight=1.0,
                 eps=1e-6,
                 clip_u=(-8.0, 8.0),      # optional safety clamp on u (NOT log)
                 clip_sstep_tanh=False,   # if True, apply tanh to sstep at decode time
                 ):
        super().__init__()
        self.scale_method = scale_method
        self.traj_length = traj_length
        self.timesteps = timesteps
        self.u_weight = float(u_weight)
        self.eps = float(eps)
        self.clip_u = clip_u
        self.clip_sstep_tanh = bool(clip_sstep_tanh)

        self.sstep_dim = traj_length * 3
        self.x_dim = self.sstep_dim + 1  # + u

        # reuse your existing conditional transformer
        self.eps_model = _CondEpsTransformer(
            traj_length=self.traj_length,
            cond_dim=condition_dim,
            d_model=256,
            nhead=8,
            depth=6,
            dropout=dropout,
            t_dim=t_dim,
        )

    def _t_float_to_int(self, t_float: torch.Tensor):
        # t_float in [0,1], map to integer token for existing time embedding
        return (t_float * (self.timesteps - 1)).long().clamp(0, self.timesteps - 1)

    def _pack_x0(self, gt_sstep: torch.Tensor, gt_scale: torch.Tensor):
        # x0 = [sstep, u], u = sqrt(scale + eps)
        u = torch.sqrt(gt_scale.clamp_min(0.0) + self.eps)
        return torch.cat([gt_sstep, u], dim=-1)

    def _unpack_x0(self, x0: torch.Tensor):
        pred_sstep = x0[..., :self.sstep_dim]
        u = x0[..., self.sstep_dim:self.sstep_dim + 1]
        if self.clip_u is not None:
            lo, hi = self.clip_u
            u = u.clamp(lo, hi)
        pred_scale = u * u + self.eps
        if self.clip_sstep_tanh:
            pred_sstep = pred_sstep.tanh()
        return pred_sstep, pred_scale

    def forward(self, context, target, pack=None, return_pred=False):
        if pack is None or ('ScaleTraj_sstep' not in pack) or ('ScaleTraj_scale' not in pack):
            raise ValueError("ScaleTrajFlowMatchSquare requires pack['ScaleTraj_sstep'] and pack['ScaleTraj_scale'].")

        gt_sstep = pack['ScaleTraj_sstep']  # (B,Q,L*3)
        gt_scale = pack['ScaleTraj_scale']  # (B,Q,1)

        B, Q = gt_sstep.shape[0], gt_sstep.shape[1]
        N = B * Q
        cond = context.reshape(N, -1)

        x0 = self._pack_x0(gt_sstep, gt_scale).reshape(N, -1)   # (N, D)
        z = torch.randn_like(x0)                                # (N, D)
        t = torch.rand((N,), device=x0.device, dtype=torch.float32)  # (N,)
        t_int = self._t_float_to_int(t)

        # linear path: x_t = (1-t) z + t x0
        tt = t.view(N, 1)
        x_t = (1.0 - tt) * z + tt * x0

        # v_target = x0 - z (constant along the path)
        v_tgt = x0 - z
        v_pred = self.eps_model(x_t, t_int, cond)

        # balanced FM loss: sstep part + u part
        v_s_pred, v_u_pred = v_pred[:, :self.sstep_dim], v_pred[:, self.sstep_dim:self.sstep_dim+1]
        v_s_tgt,  v_u_tgt  = v_tgt[:,  :self.sstep_dim], v_tgt[:,  self.sstep_dim:self.sstep_dim+1]
        fm_loss = F.mse_loss(v_s_pred, v_s_tgt) + self.u_weight * F.mse_loss(v_u_pred, v_u_tgt)

        # x0 estimate from v: x0 ≈ z + v_pred
        x0_pred = (z + v_pred).view(B, Q, -1)
        pred_sstep, pred_scale = self._unpack_x0(x0_pred)

        sstep_loss = torch.mean(torch.sum((pred_sstep - gt_sstep) ** 2, dim=-1))
        scale_loss = torch.mean(torch.sum((pred_scale - gt_scale) ** 2, dim=-1))

        pred_step = pred_sstep.reshape(B, Q, self.traj_length, 3)
        pred_traj = pred_step * pred_scale.view(B, Q, 1, 1)     # delta traj

        if not return_pred:
            return sstep_loss, scale_loss, fm_loss
        return pred_traj, sstep_loss, scale_loss, fm_loss

    @torch.no_grad()
    def inference(self, context: torch.Tensor, num_inference_steps: int = 20):
        """
        Heun (RK2) integration of dx/dt = v_theta(x,t,cond), from t=0 -> 1.
        return: (B,Q,L,3) delta traj
        """
        B, Q = context.shape[:2]
        N = B * Q
        device, dtype = context.device, context.dtype
        cond = context.reshape(N, -1)

        x = torch.randn((N, self.x_dim), device=device, dtype=dtype)  # start from z
        K = int(num_inference_steps)
        dt = 1.0 / K

        for i in range(K):
            t1 = torch.full((N,), i * dt, device=device, dtype=torch.float32)
            t2 = torch.full((N,), (i + 1) * dt, device=device, dtype=torch.float32)
            t1_int = self._t_float_to_int(t1)
            t2_int = self._t_float_to_int(t2)

            k1 = self.eps_model(x, t1_int, cond)                 # v(x,t)
            x_euler = x + dt * k1
            k2 = self.eps_model(x_euler, t2_int, cond)

            x = x + dt * 0.5 * (k1 + k2)

        # final decode-time safety (ONE time only)
        x0 = x.view(B, Q, -1)
        pred_sstep, pred_scale = self._unpack_x0(x0)
        pred_step = pred_sstep.reshape(B, Q, self.traj_length, 3)
        pred_traj = pred_step * pred_scale.view(B, Q, 1, 1)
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
