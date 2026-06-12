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
        loss = self.stp_weight * sstep_loss + self.s_weight * scale_loss + self.k_weight * diff_loss + 0 * acc_loss 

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
    Joint conditional DDPM on x0 = [sstep, log(scale+eps)] for TLN.
    Returns: pred_traj, sstep_loss, scale_loss, diff_loss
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
                 # ---- new knobs ----
                 u_weight=0.3,               # weight for log_scale noise loss
                 clip_sstep_tanh=True,       # clip sstep x0_pred by tanh during sampling
                 log_scale_clip=(-6.0, 3.0), # clip log_scale x0_pred during sampling
                 deterministic_train=True,   # training forward uses deterministic x0_pred path anyway
                 ):
        super().__init__()
        if scale_method != 'TLN':
            raise ValueError(f"ScaleTrajDiffusion (joint step+scale) currently implemented for TLN only, but got {scale_method}")
        if condition_dim is None:
            raise ValueError("ScaleTrajDiffusion needs condition_dim")

        self.scale_method = scale_method
        self.traj_length = traj_length
        self.timesteps = int(timesteps)
        self.eps = float(eps)

        self.u_weight = float(u_weight)
        self.clip_sstep_tanh = bool(clip_sstep_tanh)
        self.log_scale_clip = log_scale_clip
        self.deterministic_train = bool(deterministic_train)

        self.sstep_dim = traj_length * 3
        self.scale_dim = 1
        self.x_dim = self.sstep_dim + self.scale_dim  # 13

        # --- Denoiser: you already use a joint Transformer with two heads ---
        self.eps_model = _CondEpsTransformer_Cross(
            traj_length=self.traj_length,
            cond_dim=condition_dim,
            d_model=256,
            nhead=8,
            depth=6,
            dropout=dropout,
            t_dim=t_dim,
        )



        def cosine_beta_schedule(T, s=0.008, max_beta=0.2):
            # Improved DDPM cosine schedule
            steps = T + 1
            x = torch.linspace(0, T, steps, dtype=torch.float32)
            alphas_cumprod = torch.cos(((x / T) + s) / (1 + s) * math.pi * 0.5) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            return torch.clamp(betas, min=1e-8, max=max_beta)

        betas = cosine_beta_schedule(self.timesteps)   # ✅ 改成 cosine


        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1, dtype=torch.float32), alphas_cumprod[:-1]], dim=0)

         
        print("alpha_bar_last =", float(alphas_cumprod[-1]))
        print("alpha_bar[0] =", alphas_cumprod[0].item())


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

    def _extract(self, a: torch.Tensor, t: torch.Tensor, x_shape):
        out = a.gather(0, t).float()
        return out.view(-1, *([1] * (len(x_shape) - 1)))

    # def _pack_x0(self, gt_sstep: torch.Tensor, gt_scale: torch.Tensor):
    #     # x0 = [sstep, log(scale+eps)]
    #     log_scale = torch.log(gt_scale.clamp(min=0.0) + self.eps)
    #     return torch.cat([gt_sstep, log_scale], dim=-1)

    def _inv_softplus(self, y: torch.Tensor):
        # y must be > 0
        # inv_softplus(y) = log(exp(y) - 1)
        # stable: log(expm1(y))
        return torch.log(torch.expm1(y).clamp_min(1e-12))


    def _pack_x0(self, gt_sstep: torch.Tensor, gt_scale: torch.Tensor):
        # x0 = [sstep, log(scale+eps)]
        log_scale = torch.log(gt_scale.clamp(min=0.0) + self.eps)
        return torch.cat([gt_sstep, log_scale], dim=-1)

    def _unpack_x0(self, x0: torch.Tensor):
        pred_sstep = x0[..., :self.sstep_dim]
        pred_log_scale = x0[..., self.sstep_dim:self.sstep_dim + 1]
        pred_scale = torch.exp(pred_log_scale) - self.eps
        pred_scale = pred_scale.clamp(min=0.0)
        return pred_sstep, pred_scale

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor):
        return (self._extract(self.sqrt_alphas_cumprod, t, x0.shape) * x0 +
                self._extract(self.sqrt_one_minus_alphas_cumprod, t, x0.shape) * noise)

    def predict_x0_from_eps(self, x_t: torch.Tensor, t: torch.Tensor, eps: torch.Tensor):
        sqrt_ab = self._extract(self.sqrt_alphas_cumprod, t, x_t.shape)
        sqrt_1mab = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
        return (x_t - sqrt_1mab * eps) / sqrt_ab.clamp(min=1e-8)

    def _clip_x0_pred(self, x0_pred: torch.Tensor):
        # sampling stabilizer (works for both deterministic and stochastic sampling)
        s = x0_pred[..., :self.sstep_dim]
        u = x0_pred[..., self.sstep_dim:self.sstep_dim + 1]

        if self.clip_sstep_tanh:
            s = torch.tanh(s)

        if self.log_scale_clip is not None:
            lo, hi = float(self.log_scale_clip[0]), float(self.log_scale_clip[1])
            u = u.clamp(min=lo, max=hi)

        return torch.cat([s, u], dim=-1)

    def p_mean_variance(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor):
        eps_pred = self.eps_model(x_t, t, cond)
        x0_pred = self.predict_x0_from_eps(x_t, t, eps_pred)

        # clip x0_pred ONLY during sampling/inference (or you can also enable in train if you want extra stability)
        if not self.training:
            
            x0_pred = self._clip_x0_pred(x0_pred)

        mean = (self._extract(self.posterior_mean_coef1, t, x_t.shape) * x0_pred +
                self._extract(self.posterior_mean_coef2, t, x_t.shape) * x_t)
        logvar = self._extract(self.posterior_log_variance_clipped, t, x_t.shape)
        return mean, logvar, x0_pred, eps_pred

    @torch.no_grad()
    def p_sample(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor, deterministic: bool = True):
        # print("traing mode:", self.training)
        mean, logvar, x0_pred, eps_pred = self.p_mean_variance(x_t, t, cond)

        if deterministic or (t == 0).all():
            return mean, x0_pred, eps_pred

        noise = torch.randn_like(x_t)
        x_prev = mean + torch.exp(0.5 * logvar) * noise
        return x_prev, x0_pred, eps_pred

    def forward(self, context, target, pack=None, return_pred=False):
        if pack is None or ('ScaleTraj_sstep' not in pack) or ('ScaleTraj_scale' not in pack):
            raise ValueError("ScaleTrajDiffusion requires pack['ScaleTraj_sstep'] and pack['ScaleTraj_scale'].")

        gt_sstep = pack['ScaleTraj_sstep']  # (B,Q,12)
        gt_scale = pack['ScaleTraj_scale']  # (B,Q,1)

        B, Q = gt_sstep.shape[0], gt_sstep.shape[1]
        cond = context.reshape(B * Q, -1)

        x0 = self._pack_x0(gt_sstep, gt_scale).reshape(B * Q, -1)  # (N,13)
        t = torch.randint(0, self.timesteps, (B * Q,), device=x0.device, dtype=torch.long)

        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)

        eps_pred = self.eps_model(x_t, t, cond)

        # ---- split noise loss (joint but balanced) ----
        noise_s = noise[:, :self.sstep_dim]
        noise_u = noise[:, self.sstep_dim:self.sstep_dim + 1]
        eps_s = eps_pred[:, :self.sstep_dim]
        eps_u = eps_pred[:, self.sstep_dim:self.sstep_dim + 1]

        diff_s = F.mse_loss(eps_s, noise_s)
        diff_u = F.mse_loss(eps_u, noise_u)
        diff_loss = diff_s + self.u_weight * diff_u
        # ---------------------------------------------

        x0_pred = self.predict_x0_from_eps(x_t, t, eps_pred).reshape(B, Q, -1)


        # x0_pred = self.predict_x0_from_eps(x_t, t, eps_pred).reshape(B * Q, -1)
        x0_pred = self._clip_x0_pred(x0_pred)          # ✅ 训练也做同样的稳定裁剪

        
        x0_pred = x0_pred.reshape(B, Q, -1)
        pred_sstep, pred_scale = self._unpack_x0(x0_pred)


        sstep_loss = torch.mean(torch.sum((pred_sstep - gt_sstep) ** 2, dim=-1))
        scale_loss = torch.mean(torch.sum((pred_scale - gt_scale) ** 2, dim=-1))

        pred_step = pred_sstep.reshape(B, Q, self.traj_length, 3)
        pred_traj = pred_step * pred_scale.view(B, Q, 1, 1)

        if not return_pred:
            return sstep_loss, scale_loss, diff_loss
        return pred_traj, sstep_loss, scale_loss, diff_loss

    @torch.no_grad()
    def inference_teacher_forcing(
        self,
        context: torch.Tensor,   # (B,Q,C)
        pack: dict,
        t: None = None,    # None=随机t；也可以指定某个t做对照
        clip_in_eval: bool = True,
    ):
        """
        Teacher-forcing “伪推理”：
        用 GT 的 x0 合成 x_t，然后做一次 eps_pred -> x0_pred，
        看 x0_pred 还原出来的轨迹质量（不走完整采样链）。

        返回：
          pred_traj: (B,Q,L,3)  (delta traj)
        """
        assert pack is not None, "teacher forcing requires pack"
        assert "ScaleTraj_sstep" in pack, "pack must have ScaleTraj_sstep"
        assert ("ScaleTraj_log_scale" in pack) or ("ScaleTraj_scale" in pack), \
            "pack must have ScaleTraj_log_scale or ScaleTraj_scale"

        gt_sstep = pack["ScaleTraj_sstep"]  # (B,Q,sstep_dim)  e.g. 12
        if "ScaleTraj_log_scale" in pack:
            gt_u = pack["ScaleTraj_log_scale"]  # (B,Q,1)
        else:
            # TLN: scale is positive, so log is safe with eps
            gt_scale = pack["ScaleTraj_scale"]   # (B,Q,1)
            gt_u = torch.log(gt_scale + 1e-6)

        B, Q = gt_sstep.shape[0], gt_sstep.shape[1]
        cond = context.reshape(B * Q, -1)

        # x0 = [sstep, log_scale]
        x0 = torch.cat([gt_sstep, gt_u], dim=-1).reshape(B * Q, -1)  # (B*Q, x_dim)

        # choose t
        if t is None:
            tt = torch.randint(0, self.timesteps, (B * Q,), device=x0.device, dtype=torch.long)
        else:
            tt = torch.full((B * Q,), int(t), device=x0.device, dtype=torch.long)

        # forward noising
        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, tt, noise)

        # predict eps, then x0
        eps_pred = self.eps_model(x_t, tt, cond)
        x0_pred = self.predict_x0_from_eps(x_t, tt, eps_pred)

        # IMPORTANT: eval时建议clip（和你现在 p_mean_variance 的逻辑一致）
        if clip_in_eval:
            x0_pred = self._clip_x0_pred(x0_pred)

        x0_pred = x0_pred.reshape(B, Q, -1)

        # unpack
        sstep_dim = self.sstep_dim  # 你类里应该有这个（= traj_length*3）
        pred_sstep = x0_pred[..., :sstep_dim]                 # (B,Q,12)
        pred_u     = x0_pred[..., sstep_dim:sstep_dim + 1]    # (B,Q,1)

        # log_scale -> scale
        # 这里按你之前说的做 clamp 再 exp（避免 exp 爆）
        pred_u = pred_u.clamp(min=-6.0, max=3.0)
        pred_scale = torch.exp(pred_u) - 1e-6                 # (B,Q,1)

        # reconstruct delta traj
        pred_step = pred_sstep.reshape(B, Q, self.traj_length, 3)
        pred_traj = pred_step * pred_scale.view(B, Q, 1, 1)
        return pred_traj



    @torch.no_grad()
    def ddim_step(self, x_t: torch.Tensor, t: torch.Tensor, t_next: torch.Tensor,
                cond: torch.Tensor, eta: float = 0.0):
        """
        DDIM step from t -> t_next (can skip many steps).
        eta=0 => deterministic DDIM
        """
        # predict eps and x0
        eps = self.eps_model(x_t, t, cond)
        alpha_bar_t = self._extract(self.alphas_cumprod, t, x_t.shape)
        alpha_bar_next = self._extract(self.alphas_cumprod, t_next, x_t.shape)

        # x0_pred = (x_t - sqrt(1-a)*eps) / sqrt(a)
        x0 = (x_t - torch.sqrt(1.0 - alpha_bar_t) * eps) / torch.sqrt(alpha_bar_t)

        # (optional) clip ONLY in inference
        x0 = self._clip_x0_pred(x0)

        # DDIM sigma (eta controls stochasticity)
        # sigma_t = eta * sqrt((1-a_next)/(1-a_t)) * sqrt(1 - a_t/a_next)
        sigma = eta * torch.sqrt((1.0 - alpha_bar_next) / (1.0 - alpha_bar_t)) \
                    * torch.sqrt(1.0 - alpha_bar_t / alpha_bar_next)

        # direction pointing to x_t
        # after clipping x0, recompute eps to keep consistency
        eps = (x_t - torch.sqrt(alpha_bar_t) * x0) / torch.sqrt(torch.clamp(1.0 - alpha_bar_t, min=1e-8))

        dir_xt = torch.sqrt(torch.clamp(1.0 - alpha_bar_next - sigma**2, min=0.0)) * eps

        noise = torch.randn_like(x_t) if eta > 0 else 0.0
        x_next = torch.sqrt(alpha_bar_next) * x0 + dir_xt + sigma * noise
        return x_next, x0, eps


    @torch.no_grad()
    def inference(self, context: torch.Tensor, num_inference_steps: int = 10, eta: float = 0):
        """
        context: (B, Q, C)
        return:  (B, Q, traj_length, 3)
        """
        B, Q = context.shape[:2]
        N = B * Q
        device = context.device
        dtype = context.dtype

        cond = context.reshape(N, -1)

        # start from noise
        x = torch.randn((N, self.x_dim), device=device, dtype=dtype)

        # timestep schedule: [T-1 ... 0], remove duplicates after long()
        t_seq = torch.linspace(self.timesteps - 1, 0, steps=num_inference_steps, device=device)
        t_list = t_seq.long().clamp(0, self.timesteps - 1)
        t_list = torch.unique_consecutive(t_list)

        # run only len(t_list)-1 transitions so the last transition lands on t=0
        x0 = None
        for i in range(len(t_list) - 1):
            t = t_list[i].repeat(N)
            t_next = t_list[i + 1].repeat(N)
            x, _, _ = self.ddim_step(x, t, t_next, cond, eta=eta)

        # IMPORTANT: decode from x0_pred, not from x_t
        # if x0 is None:
        #     # happens if len(t_list)==1; fall back to one-step x0 prediction at t=0
        #     t0 = t_list[-1].repeat(N)
        #     eps = self.eps_model(x, t0, cond)zsddddddddddddb
        #     x0 = self.predict_x0_from_eps(x, t0, eps)
        #     x0 = self._clip_x0_pred(x0)
        t_final = t_list[-1].repeat(N)
        eps = self.eps_model(x, t_final, cond)
        x0 = self.predict_x0_from_eps(x, t_final, eps)
        x0 = self._clip_x0_pred(x0)


        x0 = x0.reshape(B, Q, -1)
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


class _AdaLN(nn.Module):
    """
    AdaLN: given conditioning vector c -> produce (scale, shift) for LayerNorm modulation
    """
    def __init__(self, d_model: int, cond_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(cond_dim, 4 * d_model),
            nn.SiLU(),
            nn.Linear(4 * d_model, 2 * d_model),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor):
        # x: (N, S, D), c: (N, cond_dim)
        # return modulated x
        scale_shift = self.mlp(c)                      # (N, 2D)
        scale, shift = scale_shift.chunk(2, dim=-1)    # (N, D), (N, D)
        scale = scale.unsqueeze(1)
        shift = shift.unsqueeze(1)
        return x * (1.0 + scale) + shift


class _CrossAttnBlock(nn.Module):
    """
    One transformer block:
      - self-attn among traj tokens (scale+steps)
      - cross-attn: traj tokens attend to cond token(s)
      - FFN
    All three sublayers use AdaLN(t+cond) to strongly inject conditioning each layer.
    """
    def __init__(self, d_model=256, nhead=8, dropout=0.0, cond_dim=256):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.adaln1 = _AdaLN(d_model, cond_dim)
        self.adaln2 = _AdaLN(d_model, cond_dim)
        self.adaln3 = _AdaLN(d_model, cond_dim)

        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, cond_kv: torch.Tensor, c: torch.Tensor):
        """
        x: (N, S, D)        traj tokens (S=1+L, scale+steps)
        cond_kv: (N, K, D)  conditioning tokens for cross-attn (K can be 1)
        c: (N, cond_dim)    conditioning vector for AdaLN (t+cond)
        """
        # self-attn
        h = self.norm1(x)
        h = self.adaln1(h, c)
        attn_out, _ = self.self_attn(h, h, h, need_weights=False)
        x = x + self.drop(attn_out)

        # cross-attn (query=x, key/value=cond_kv)
        h = self.norm2(x)
        h = self.adaln2(h, c)
        cross_out, _ = self.cross_attn(h, cond_kv, cond_kv, need_weights=False)
        x = x + self.drop(cross_out)

        # ffn
        h = self.norm3(x)
        h = self.adaln3(h, c)
        x = x + self.drop(self.ffn(h))
        return x


class _CondEpsTransformer_Cross(nn.Module):
    """
    Denoiser with strong conditioning:
      - traj tokens: [scale_token, step_tokens...]
      - cond token(s) used ONLY as cross-attn KV
      - each layer uses AdaLN(t+cond) for strong injection

    Input:
      x_t: (N, L*3 + 1)
      t:   (N,)
      cond:(N, C)
    Output:
      eps_pred: (N, L*3 + 1)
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

        # input projections
        self.step_in = nn.Linear(3, d_model)
        self.scale_in = nn.Linear(1, d_model)

        # cond projection -> d_model (as KV token)
        self.cond_token = nn.Sequential(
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

        # conditioning vector for AdaLN: use (cond + time) fused to d_model
        # (You can also make this bigger if you want)
        self.cond_fuse = nn.Sequential(
            nn.Linear(d_model + d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        # positional embedding for traj tokens only (scale + L steps)
        self.pos_emb = nn.Parameter(torch.zeros(1, 1 + traj_length, d_model))
        nn.init.normal_(self.pos_emb, std=0.02)

        self.blocks = nn.ModuleList([
            _CrossAttnBlock(d_model=d_model, nhead=nhead, dropout=dropout, cond_dim=d_model)
            for _ in range(depth)
        ])

        self.final_norm = nn.LayerNorm(d_model)

        # output heads
        self.step_out = nn.Linear(d_model, 3)
        self.scale_out = nn.Linear(d_model, 1)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        N = x_t.shape[0]

        # split x_t
        step_t = x_t[:, : self.L * 3].view(N, self.L, 3)        # (N, L, 3)
        log_scale_t = x_t[:, self.L * 3 : self.L * 3 + 1]       # (N, 1)

        # traj tokens: [scale, steps...]
        step_tok = self.step_in(step_t)                         # (N, L, D)
        scale_tok = self.scale_in(log_scale_t).unsqueeze(1)     # (N, 1, D)
        x = torch.cat([scale_tok, step_tok], dim=1)             # (N, 1+L, D)
        x = x + self.pos_emb[:, : x.size(1), :]

        # cond as KV tokens
        cond_kv = self.cond_token(cond).unsqueeze(1)            # (N, 1, D)

        # fused conditioning vector for AdaLN in each layer
        time = self.t_proj(self.t_emb(t))                       # (N, D)
        cond_d = self.cond_token(cond)                          # (N, D)
        c = self.cond_fuse(torch.cat([cond_d, time], dim=-1))   # (N, D)

        # transformer blocks
        for blk in self.blocks:
            x = blk(x, cond_kv=cond_kv, c=c)

        x = self.final_norm(x)

        # outputs
        h_scale = x[:, 0:1, :]                                  # (N,1,D)
        h_steps = x[:, 1:, :]                                   # (N,L,D)

        eps_scale = self.scale_out(h_scale).squeeze(1)          # (N,1)
        eps_steps = self.step_out(h_steps).reshape(N, self.L * 3)

        return torch.cat([eps_steps, eps_scale], dim=-1)




# 为什么要用log呢？跨度不一定大吧
