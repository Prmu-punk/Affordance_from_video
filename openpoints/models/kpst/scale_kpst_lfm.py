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
                 lfm_args=None,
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
            in_channels = lfm_args.get('in_channels', None)

        if lfm_args is not None:
            if clip_align_args.fusion == 'late':
                lfm_args.condition_dim = in_channels + clip_align_args.aligned_width + 3
            elif clip_align_args.fusion == 'both':
                lfm_args.condition_dim = in_channels + clip_align_args.aligned_width_1 + 3
            else:
                lfm_args.condition_dim = in_channels + 3
            self.lfm = build_model_from_cfg(lfm_args)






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
    def inference(self, pos, feat, text_feat, query, num_sample=20,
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
                pred_delta = self.lfm.inference(ft_context)  # (B,Q,L,3)
            else:
                # teacher-forcing: 用GT x0合成x_t，做一次反推
                pred_delta = self.lfm.inference_teacher_forcing(ft_context, pack=pack, t=tf_t)  # (B,Q,L,3)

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
                 lfm_args=None,
                 **kwargs):
        super().__init__(loss_args=None, 
                         clip_align_args=clip_align_args,
                         encoder_args=encoder_args, decoder_args=decoder_args,
                         lfm_args=lfm_args)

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
            self.lfm(context=ft_context, target=delta_label, pack=pack, return_pred=True)
        pred = torch.cumsum(pred, dim=-2)     # (B, Q, T-1=4, 3), pos[t] - pos[0]
        pred = pred.reshape(n_b, n_q, -1)     # pos[t] - pos[0]
        acc_loss = torch.mean(torch.sum((pred - target_label) ** 2, dim=-1))   # recovered accumulative shift  
        
        # loss = self.stp_weight * sstep_loss + self.s_weight * scale_loss + self.k_weight * diff_loss + self.a_weight * acc_loss 
        loss = self.stp_weight * sstep_loss + self.s_weight * scale_loss + self.k_weight * diff_loss + self.a_weight * acc_loss 

        loss_pack = {
            "loss": loss,
            "step_loss": sstep_loss,
            "scale_loss": scale_loss,
            "diff_loss": diff_loss,
            "acc_loss": acc_loss,
        }
        return loss_pack
    





from LFM.models import get_flow_model
from LFM.EMA import EMA
from accelerate import Accelerator
from accelerate.utils import set_seed

# if config.layout:
#     model = UNetModelAttn(
#         image_size=config.image_size // 8,
#         in_channels=config.num_in_channels,
#         model_channels=config.nf,
#         out_channels=config.num_out_channels,
#         num_res_blocks=config.num_res_blocks,
#         attention_resolutions=config.attn_resolutions,
#         dropout=config.dropout,
#         channel_mult=config.ch_mult,
#         conv_resample=config.resamp_with_conv,
#         dims=2,
#         num_classes=config.num_classes,
#         use_checkpoint=False,
#         use_fp16=False,
#         num_heads=config.num_heads,
#         num_head_channels=config.num_head_channels,
#         num_heads_upsample=config.num_head_upsample,
#         use_scale_shift_norm=config.use_scale_shift_norm,
#         resblock_updown=config.resblock_updown,
#         use_new_attention_order=config.use_new_attention_order,
#         use_spatial_transformer=True,  # custom transformer support
#         transformer_depth=3,  # custom transformer support
#         context_dim=512,  # custom transformer support
#         legacy=True,
#     )
from diffusers.models import AutoencoderKL
import os
def get_weight(model):
    size_all_mb = sum(p.numel() for p in model.parameters()) / 1024**2
    return size_all_mb

class LFMWrapper:
    def __init__(self, lfm_config):
        
        self.model = get_flow_model(lfm_config)

        if lfm_config.use_grad_checkpointing and "DiT" in lfm_config.model_type:
            self.model.set_gradient_checkpointing()
        dtype = torch.float32

        set_seed(42)
        accelerator = Accelerator()
        device = accelerator.device
        first_stage_model = AutoencoderKL.from_pretrained(lfm_config.pretrained_autoencoder_ckpt).to(device, dtype=dtype)
        first_stage_model = first_stage_model.eval()
        first_stage_model.train = False
        for param in first_stage_model.parameters():
            param.requires_grad = False


        accelerator.print("AutoKL size: {:.3f}MB".format(get_weight(first_stage_model)))
        accelerator.print("FM size: {:.3f}MB".format(get_weight(self.model)))

        # optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)  ? LFM的optimizer

        if lfm_config.use_ema:
            optimizer = EMA(optimizer, ema_decay=lfm_config.ema_decay)

        # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, lfm_config.num_epoch, eta_min=1e-5)

        # data_loader, model, optimizer, scheduler = accelerator.prepare(data_loader, model, optimizer, scheduler)
        self.model = accelerator.prepare(self.model)

        if lfm_config.model_ckpt and os.path.exists(lfm_config.model_ckpt):
            checkpoint_file = lfm_config.model_ckpt
            checkpoint = torch.load(checkpoint_file, map_location=device)
            epoch = int(lfm_config.model_ckpt.split("_")[-1][:-4])
            # init_epoch = epoch
            self.model.load_state_dict(checkpoint)
            global_step = 0

            accelerator.print("=> loaded checkpoint (epoch {})".format(epoch))
            del checkpoint
        else:
            global_step = 0


        self.use_label = True
        self.is_latent_data = True

    
# pred, sstep_loss, scale_loss, diff_loss = \
#     self.lfm(context=ft_context, target=delta_label, pack=pack, return_pred=True)
    def forward(self, context, target, pack, return_pred):

        if pack is None or ('ScaleTraj_sstep' not in pack) or ('ScaleTraj_scale' not in pack):
            raise ValueError("ScaleTrajDiffusion requires pack['ScaleTraj_sstep'] and pack['ScaleTraj_scale'].")

        gt_sstep = pack['ScaleTraj_sstep']  # (B,Q,sstep_dim)
        gt_scale = pack['ScaleTraj_scale']  # (B,Q,1)
        

        