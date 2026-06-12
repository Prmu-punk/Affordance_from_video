"""Official implementation of PointNext
PointNeXt: Revisiting PointNet++ with Improved Training and Scaling Strategies
https://arxiv.org/abs/2206.04670
Guocheng Qian, Yuchen Li, Houwen Peng, Jinjie Mai, Hasan Abed Al Kader Hammoud, Mohamed Elhoseiny, Bernard Ghanem
"""
from typing import List, Type
import logging
import torch
import pdb
import torch.nn as nn
from ..build import MODELS
from openpoints.pointcept.models.point_transformer_v3.point_transformer_v3m1_base import PointTransformerV3



# =========================
# PTv3 drop-in replacement
# =========================
# This adapter keeps the SAME call signature as PointNextEncoder:
#   p_list, f_list = encoder({"pos": (B,N,3), "x": (B,C,N)})
# so BaseKPST.get_context() does NOT need to change.
# import inspect
# print(inspect.signature(PointTransformerV3.__init__))


@MODELS.register_module()
class PTv3Encoder(nn.Module):
    """
    Drop-in encoder replacement for BaseKPST:
      input:  {"pos": (B,N,3), "x": (B,C,N)}
      output: (p_list, f_list) where:
              p_list = [pos]  (list, for compatibility)
              f_list = [feat] (B, F, N)

    Internally wraps Pointcept's PointTransformerV3 implementation
    (pointcept/models/point_transformer_v3/point_transformer_v3m1_base.py).
    """

    def __init__(
        self,
        in_channels: int = 6,

        # IMPORTANT:
        # PTv3 uses grid_coord for sparse conv; if multiple points fall into the same voxel,
        # it will reduce point count and break KPST's (N+Q) alignment.
        # Set grid_size small enough to keep points unique (e.g. 1e-4 ~ 1e-3 depending on your unit).
        grid_size: float = 1e-3,

        # ---- PTv3 backbone params (you can copy from Pointcept configs) ----
        order=('z', 'z-trans', 'hilbert', 'hilbert-trans'),
        stride=(2, 2, 2, 2),

        enc_depths=(2, 2, 2, 6, 2),
        enc_channels=(32, 64, 128, 256, 512),
        enc_num_head=(2, 4, 8, 16, 32),
        # enc_patch_size=(1024, 1024, 1024, 1024, 1024),
        enc_patch_size=(48,48,48,48,48),

        dec_depths=(2, 2, 2, 2),
        dec_channels=(64, 64, 128, 256),
        dec_num_head=(4, 4, 8, 16),
        # dec_patch_size=(1024, 1024, 1024, 1024),
        dec_patch_size=(48,48,48,48),

        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.3,
        shuffle_orders=True,
        pre_norm=True,
        enable_rpe=False,
        enable_flash=False,  # set True only if flash-attn is installed & compatible
        upcast_attention=False,
        upcast_softmax=False,
        cls_mode=False,

        # pdnorm options (safe to keep defaults)
        pdnorm_bn=False,
        pdnorm_ln=False,
        pdnorm_decouple=True,
        pdnorm_adaptive=False,
        pdnorm_affine=True,
        pdnorm_conditions=('ScanNet', 'S3DIS', 'Structured3D'),

        # allow future args without breaking
        **kwargs
    ):
        super().__init__()
        self.grid_size = float(grid_size)

        # Import PTv3 from Pointcept.
        # You asked to use Pointcept's implementation:
        # https://github.com/Pointcept/Pointcept/blob/main/pointcept/models/point_transformer_v3/point_transformer_v3m1_base.py
        # try:
        # except Exception as e:
        #     raise ImportError(
        #         "Failed to import Pointcept PTv3. Make sure Pointcept is in PYTHONPATH "
        #         "and that 'pointcept/models/point_transformer_v3/point_transformer_v3m1_base.py' exists.\n"
        #         f"Original error: {repr(e)}"
        #     )

        self.backbone = PointTransformerV3(
            in_channels=in_channels,
            order=list(order),
            stride=tuple(stride),

            enc_depths=tuple(enc_depths),
            enc_channels=tuple(enc_channels),
            enc_num_head=tuple(enc_num_head),
            enc_patch_size=tuple(enc_patch_size),

            dec_depths=tuple(dec_depths),
            dec_channels=tuple(dec_channels),
            dec_num_head=tuple(dec_num_head),
            dec_patch_size=tuple(dec_patch_size),

            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            drop_path=drop_path,
            shuffle_orders=shuffle_orders,
            pre_norm=pre_norm,
            enable_rpe=enable_rpe,
            enable_flash=enable_flash,
            upcast_attention=upcast_attention,
            upcast_softmax=upcast_softmax,
            enc_mode=cls_mode,

            pdnorm_bn=pdnorm_bn,
            pdnorm_ln=pdnorm_ln,
            pdnorm_decouple=pdnorm_decouple,
            pdnorm_adaptive=pdnorm_adaptive,
            pdnorm_affine=pdnorm_affine,
            pdnorm_conditions=tuple(pdnorm_conditions),

            **kwargs
        )

        # For your BaseKPST decoder merge logic
        # (some decoders look for encoder_channel_list)
        # Here we expose a minimal compatible interface.
        self.out_channels = int(dec_channels[0]) if dec_channels and len(dec_channels) > 0 else int(enc_channels[0])
        self.channel_list = [self.out_channels]

    @staticmethod
    def _make_offset(B: int, N: int, device):
        # Pointcept convention: offset is cumulative point count per batch
        # e.g. [N, 2N, 3N, ...]
        return (torch.arange(1, B + 1, device=device, dtype=torch.int32) * N).contiguous()

    def _to_pointcept_dict(self, pos_bnc, feat_bcn):
        B, N, _ = pos_bnc.shape
        C = feat_bcn.shape[1]

        # Flatten to Pointcept convention
        coord = pos_bnc.reshape(B * N, 3).contiguous()
        feat  = feat_bcn.transpose(1, 2).reshape(B * N, C).contiguous()
        offset = self._make_offset(B, N, coord.device)

        # ✅ Fix1: do NOT manually build grid_coord.
        # Let Pointcept compute `grid_coord` from (`coord`, `grid_size`) inside Point.serialization().
        # This avoids silent mismatch with Pointcept's internal assumptions.
        return {
            "coord": coord,
            "grid_size": float(self.grid_size),
            "feat": feat,
            "offset": offset,
        }, B, N
    def forward(self, inputs, x_unused=None):
        if isinstance(inputs, dict):
            pos = inputs["pos"]
            x   = inputs["x"]
        else:
            pos, x = inputs, x_unused

        data_dict, B, N = self._to_pointcept_dict(pos, x)
        out = self.backbone(data_dict)  # out 是 Point
        import pdb
        # pdb.set_trace()
        feat_flat = out.feat  # (M, F)  M 可能 != B*N

        # ✅ 如果你要求严格对齐（M 必须 == B*N），那就只能把 grid_size 设得足够小
        if feat_flat.shape[0] != B * N:
            raise RuntimeError(
                f"PTv3 output point count {feat_flat.shape[0]} != input {B*N}. "
                f"PTv3 may merge points during sparsify/pooling. "
                f"To keep 1-1 alignment, you must use very small grid_size AND avoid pooling, "
                f"or change downstream to accept varying point counts."
            )

        F = feat_flat.shape[1]
        feat_bfn = feat_flat.view(B, N, F).transpose(1, 2).contiguous()
        return [pos], [feat_bfn]



@MODELS.register_module()
class PTv3IdentityDecoder(nn.Module):
    """
    Keep BaseKPST.get_context() unchanged:
        p, f = encoder(...)
        f = decoder(p, f).squeeze(-1)
    Here we just return the last feature tensor.
    """
    def __init__(self, **kwargs):
        super().__init__()

    def forward(self, p_list, f_list):
        if isinstance(f_list, (list, tuple)):
            import pdb
            pdb.set_trace()
            return f_list[-1]
        return f_list