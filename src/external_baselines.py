# -*- coding: utf-8 -*-
"""
Fair, reproducible external baseline implementations for wide-angle CME Earth-arrival
prediction and 1 AU transit-time estimation (src/external_baselines.py).

Design principles for strict scientific fairness:
  1. Task fidelity: Each external method is evaluated strictly on the task(s) for which it
     was originally designed—arrival classification methods are never forced to output
     transit times via ad-hoc heads, and transit-time regression methods are never forced
     onto open-catalog front/backside classification.
  2. Valid-frame protection: Missing observation steps (mask == 0) are excluded (or
     replaced only by valid frames of the same event when a fixed clip length is required)
     so zero-filled padding frames never contaminate BatchNorm or spatial pooling layers.
  3. Equal validation tuning & calibration: Every external baseline uses the exact same
     296-cluster 5-fold splits (3 train / 1 validation / 1 test) and 2010–2021 -> 2022–2026
     chronological forward split, with hyperparameter selection, early stopping, prior-shift
     correction, temperature scaling, and TSS threshold selection performed strictly on the
     validation fold (ValCalibrator).

Implemented external baselines:
  [Task 1: Earth-Arrival Prediction]
    - DeepGeoCME (Yan et al. 2026; Alobaid et al. 2024, Solar Physics; official repo
      https://github.com/ccsc-tools/DeepGeoCME): Dual-backbone ResNet50 + EfficientNet-B0
      (ImageNet pretrained) + ModalityEM ChannelAttention + 7x7 CrossModalFusion + 2-block
      ViT + MLP classifier over aligned SOHO/LASCO C2 and SDO/AIA 193 Å valid frames.
    - Tang2026-TimeSformer (Tang et al. 2026, FrASS): Divided space-time self-attention
      video transformer over 8 valid SOHO/LASCO C2 frames.
    - Chierichini2024 / CAT-PUMA Classifiers (Chierichini et al. 2024; Liu et al. 2018, ApJ;
      official repo https://github.com/PyDL/cat-puma): Random Forest, RBF-SVM, and XGBoost
      evaluated under both pure-image automatic descriptors (same zero-catalog-input premise)
      and manual CDAW catalog parameters (reference benchmark).

  [Task 2: Transit-Time Estimation]
    - CMETNet-CNN (Alobaid et al. 2022, FrASS; official repo https://github.com/ccsc-tools/CMETNet):
      Official 6-layer 11x11 Conv2D + BatchNorm(momentum=0.5) + LeakyReLU(0.2) + Dense(1024)
      coronagraph regression branch trained with L1 (MAE) loss on valid LASCO C2 frames and
      event-averaged across valid frames at inference.
    - Zhou2026a-3DCNN (MultiSeq3D; Zhou et al. 2026a, ApJ): 4-layer 3D spatiotemporal CNN
      with multi-subsequence sampling across valid LASCO C2 frames (plus Wang et al. 2019,
      ApJ single-frame 2D-CNN coronagraph regressor).
    - 1D DBM & CAT-PUMA SVR (Vršnak et al. 2013, SoPh; Liu et al. 2018, ApJ): Analytic 1D
      aerodynamic drag model and RBF Support Vector Regression (pure-image descriptors and
      manual catalog-V0 reference).
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


# =============================================================================
# 1. Official DeepGeoCME Architecture (Yan et al. 2026 / Alobaid et al. 2024)
#    Exact PyTorch modules from https://github.com/ccsc-tools/DeepGeoCME/blob/main/model.py
#    adapted solely from 4 modalities to the 2 aligned streams available in this benchmark
#    (SOHO/LASCO C2 + SDO/AIA 193 Å).
# =============================================================================
class DeepGeoChannelAttention(nn.Module):
    def __init__(self, c: int, r: int = 16) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(c, c // r),
            nn.ReLU(inplace=True),
            nn.Linear(c // r, c),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x).unsqueeze(-1).unsqueeze(-1)


class DeepGeoModalityEM(nn.Module):
    def __init__(self, in_c: int = 2048 + 1280, out_c: int = 512) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, 1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )
        self.attn = DeepGeoChannelAttention(out_c)

    def forward(self, rn: torch.Tensor, en: torch.Tensor) -> torch.Tensor:
        return self.attn(self.conv(torch.cat([rn, en], dim=1)))


class DeepGeoCrossModalFusion(nn.Module):
    def __init__(self, n_modalities: int = 2, grid: int = 7) -> None:
        super().__init__()
        self.grid = grid
        self.n_modalities = n_modalities
        self.weights = nn.Parameter(torch.ones(n_modalities))
        self.proj = nn.Conv2d(512, 768, 1)

    def forward(self, maps: list[torch.Tensor], present_mask: torch.Tensor | None = None) -> torch.Tensor:
        # maps: list of length n_modalities, each (B, 512, 7, 7)
        w = F.softmax(self.weights, dim=0)
        if present_mask is not None:
            # Gracefully zero out missing stream if an event has 0 valid frames in one instrument
            pm = present_mask.float()  # (B, M)
            w_bm = pm * w.unsqueeze(0)
            w_bm = w_bm / w_bm.sum(dim=1, keepdim=True).clamp(min=1e-6)
            x = sum(w_bm[:, i].view(-1, 1, 1, 1) * maps[i] for i in range(self.n_modalities))
        else:
            x = sum(w[i] * maps[i] for i in range(self.n_modalities))
        if x.shape[-2:] != (self.grid, self.grid):
            x = F.interpolate(x, size=(self.grid, self.grid), mode="bilinear", align_corners=False)
        return self.proj(x).flatten(2).transpose(1, 2)  # (B, 49, 768)


class DeepGeoViTBlock(nn.Module):
    def __init__(self, d: int = 768, heads: int = 12, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.heads, self.head_dim = heads, d // heads
        self.norm1 = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, int(d * mlp_ratio))
        self.fc2 = nn.Linear(int(d * mlp_ratio), d)

    def _attn(self, x: torch.Tensor) -> torch.Tensor:
        bsz, n_tok, dim = x.shape
        h, hd = self.heads, self.head_dim
        q = self.q(x).reshape(bsz, n_tok, h, hd).transpose(1, 2)
        k = self.k(x).reshape(bsz, n_tok, h, hd).transpose(1, 2)
        v = self.v(x).reshape(bsz, n_tok, h, hd).transpose(1, 2)
        a = (q @ k.transpose(-2, -1)) / math.sqrt(hd)
        return self.o((a.softmax(-1) @ v).transpose(1, 2).reshape(bsz, n_tok, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self._attn(self.norm1(x))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))


_CACHED_VIT2_BLOCKS: list[dict[str, torch.Tensor]] | None = None


def _get_pretrained_vit2_block_weights() -> list[dict[str, torch.Tensor]]:
    """Load and cache the first two ViT-Base/16 blocks once (torchvision primary, timm fallback)."""
    global _CACHED_VIT2_BLOCKS
    if _CACHED_VIT2_BLOCKS is not None:
        return _CACHED_VIT2_BLOCKS

    extracted: list[dict[str, torch.Tensor]] = []
    try:
        vit_tv = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        for i in range(2):
            s = vit_tv.encoder.layers[i]
            qw, kw, vw = s.self_attention.in_proj_weight.detach().chunk(3, 0)
            qb, kb, vb = s.self_attention.in_proj_bias.detach().chunk(3, 0)
            lin_layers = [m for m in s.mlp if isinstance(m, nn.Linear)]
            extracted.append({
                "qw": qw.clone(), "qb": qb.clone(),
                "kw": kw.clone(), "kb": kb.clone(),
                "vw": vw.clone(), "vb": vb.clone(),
                "ow": s.self_attention.out_proj.weight.detach().clone(),
                "ob": s.self_attention.out_proj.bias.detach().clone(),
                "fc1w": lin_layers[0].weight.detach().clone(),
                "fc1b": lin_layers[0].bias.detach().clone(),
                "fc2w": lin_layers[1].weight.detach().clone(),
                "fc2b": lin_layers[1].bias.detach().clone(),
                "n1w": s.ln_1.weight.detach().clone(),
                "n1b": s.ln_1.bias.detach().clone(),
                "n2w": s.ln_2.weight.detach().clone(),
                "n2b": s.ln_2.bias.detach().clone(),
            })
        del vit_tv
        _CACHED_VIT2_BLOCKS = extracted
        return _CACHED_VIT2_BLOCKS
    except Exception:
        pass

    try:
        import timm
        src = timm.create_model("vit_base_patch16_224", pretrained=True)
        for i in range(2):
            s = src.blocks[i]
            qw, kw, vw = s.attn.qkv.weight.detach().chunk(3, 0)
            qb, kb, vb = s.attn.qkv.bias.detach().chunk(3, 0)
            extracted.append({
                "qw": qw.clone(), "qb": qb.clone(),
                "kw": kw.clone(), "kb": kb.clone(),
                "vw": vw.clone(), "vb": vb.clone(),
                "ow": s.attn.proj.weight.detach().clone(),
                "ob": s.attn.proj.bias.detach().clone(),
                "fc1w": s.mlp.fc1.weight.detach().clone(),
                "fc1b": s.mlp.fc1.bias.detach().clone(),
                "fc2w": s.mlp.fc2.weight.detach().clone(),
                "fc2b": s.mlp.fc2.bias.detach().clone(),
                "n1w": s.norm1.weight.detach().clone(),
                "n1b": s.norm1.bias.detach().clone(),
                "n2w": s.norm2.weight.detach().clone(),
                "n2b": s.norm2.bias.detach().clone(),
            })
        del src
        _CACHED_VIT2_BLOCKS = extracted
    except Exception:
        _CACHED_VIT2_BLOCKS = []
    return _CACHED_VIT2_BLOCKS


class DeepGeoPredictionHead(nn.Module):
    """Trainable ModalityEM + CrossModalFusion + 2-Block ViT + MLP head of DeepGeoCME."""

    def __init__(self, modalities: tuple[str, ...] = ("lasco", "aia193"), dropout: float = 0.3, pretrained_vit: bool = True) -> None:
        super().__init__()
        self.modalities = modalities
        self.em = nn.ModuleDict({m: DeepGeoModalityEM() for m in modalities})
        self.fuse = DeepGeoCrossModalFusion(n_modalities=len(modalities), grid=7)
        self.pos_emb = nn.Parameter(torch.zeros(1, 49, 768))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        self.blocks = nn.ModuleList([DeepGeoViTBlock() for _ in range(2)])
        self.norm = nn.LayerNorm(768)
        self.head_proj = nn.Linear(768, 512)
        self.mlp = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )
        if pretrained_vit:
            self._try_load_pretrained_vit()

    def _try_load_pretrained_vit(self) -> None:
        cached = _get_pretrained_vit2_block_weights()
        if len(cached) != 2:
            return
        with torch.no_grad():
            for i, blk in enumerate(self.blocks):
                w = cached[i]
                blk.q.weight.copy_(w["qw"]); blk.q.bias.copy_(w["qb"])
                blk.k.weight.copy_(w["kw"]); blk.k.bias.copy_(w["kb"])
                blk.v.weight.copy_(w["vw"]); blk.v.bias.copy_(w["vb"])
                blk.o.weight.copy_(w["ow"]); blk.o.bias.copy_(w["ob"])
                blk.fc1.weight.copy_(w["fc1w"]); blk.fc1.bias.copy_(w["fc1b"])
                blk.fc2.weight.copy_(w["fc2w"]); blk.fc2.bias.copy_(w["fc2b"])
                blk.norm1.weight.copy_(w["n1w"]); blk.norm1.bias.copy_(w["n1b"])
                blk.norm2.weight.copy_(w["n2w"]); blk.norm2.bias.copy_(w["n2b"])

    def forward_from_backbone_averages(
        self,
        rn_lasco: torch.Tensor,
        en_lasco: torch.Tensor,
        rn_aia: torch.Tensor,
        en_aia: torch.Tensor,
        present_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        m_lasco = self.em["lasco"](rn_lasco, en_lasco)
        m_aia = self.em["aia193"](rn_aia, en_aia)
        x = self.fuse([m_lasco, m_aia], present_mask=present_mask) + self.pos_emb
        for blk in self.blocks:
            x = blk(x)
        return self.mlp(self.head_proj(self.norm(x).mean(1))).squeeze(-1)


@torch.no_grad()
def precompute_deepgeocme_backbone_features(
    c2_pool: torch.Tensor,
    c2_mask: torch.Tensor,
    aia_pool: torch.Tensor,
    aia_mask: torch.Tensor,
    device: torch.device,
    event_batch_size: int = 8,
) -> dict[str, torch.Tensor]:
    """
    Precompute frozen ImageNet ResNet50 + EfficientNet-B0 7x7 spatial feature averages across
    strictly valid frames (mask > 0.5) upsampled to 224x224, matching DeepGeoCME's
    `FusionModel(freeze_backbones=True)` feature pipeline with zero zero-padding leakage.
    """
    rn_m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    resnet = nn.Sequential(*list(rn_m.children())[:-2]).to(device).eval()
    effnet = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1).features.to(device).eval()

    n_ev = c2_pool.size(0)
    rn_c2_out = torch.zeros((n_ev, 2048, 7, 7), dtype=torch.float16)
    en_c2_out = torch.zeros((n_ev, 1280, 7, 7), dtype=torch.float16)
    rn_aia_out = torch.zeros((n_ev, 2048, 7, 7), dtype=torch.float16)
    en_aia_out = torch.zeros((n_ev, 1280, 7, 7), dtype=torch.float16)
    present_out = torch.zeros((n_ev, 2), dtype=torch.float32)

    def _encode_stream_batch(seq_b: torch.Tensor, msk_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # seq_b: (B, T, 3, 128, 128), msk_b: (B, T)
        bsz, t_steps, c, h, w = seq_b.shape
        rn_res = torch.zeros((bsz, 2048, 7, 7), device=device, dtype=torch.float32)
        en_res = torch.zeros((bsz, 1280, 7, 7), device=device, dtype=torch.float32)
        has_v = (msk_b > 0.5).any(dim=1)
        flat_m = msk_b.reshape(bsz * t_steps) > 0.5
        if torch.any(flat_m):
            ev_idx = torch.arange(bsz, device=device).unsqueeze(1).expand(bsz, t_steps).reshape(-1)[flat_m]
            valid_imgs = seq_b.reshape(bsz * t_steps, c, h, w)[flat_m].float()
            # Map standardized solar channels smoothly into finite 3-channel inputs at 224x224
            valid_224 = F.interpolate(valid_imgs, size=(224, 224), mode="bilinear", align_corners=False)
            rn_f = resnet(valid_224)
            en_f = effnet(valid_224)
            cnt = torch.zeros((bsz, 1, 1, 1), device=device, dtype=torch.float32)
            ones = torch.ones((valid_224.size(0), 1, 1, 1), device=device, dtype=torch.float32)
            rn_res.index_add_(0, ev_idx, rn_f)
            en_res.index_add_(0, ev_idx, en_f)
            cnt.index_add_(0, ev_idx, ones)
            denom = cnt.clamp(min=1.0)
            rn_res = rn_res / denom
            en_res = en_res / denom
        return rn_res.cpu().half(), en_res.cpu().half(), has_v.float().cpu()

    for b0 in range(0, n_ev, event_batch_size):
        b1 = min(n_ev, b0 + event_batch_size)
        rc, ec, hc = _encode_stream_batch(c2_pool[b0:b1].to(device), c2_mask[b0:b1].to(device))
        ra, ea, ha = _encode_stream_batch(aia_pool[b0:b1].to(device), aia_mask[b0:b1].to(device))
        rn_c2_out[b0:b1], en_c2_out[b0:b1] = rc, ec
        rn_aia_out[b0:b1], en_aia_out[b0:b1] = ra, ea
        present_out[b0:b1, 0], present_out[b0:b1, 1] = hc, ha

    del resnet, effnet
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "rn_c2": rn_c2_out,
        "en_c2": en_c2_out,
        "rn_aia": rn_aia_out,
        "en_aia": en_aia_out,
        "present": present_out,
    }


# =============================================================================
# 2. Tang et al. (2026, FrASS) Divided Space-Time Self-Attention (TimeSformer)
#    Single-source SOHO/LASCO C2 8-frame sequence classifier.
# =============================================================================
def sample_valid_clip(seq: torch.Tensor, mask: torch.Tensor, clip_len: int = 8) -> torch.Tensor:
    """
    Sample `clip_len` chronologically ordered valid frames (mask > 0.5) per event.
    If an event has fewer than `clip_len` valid frames, replicate nearest valid frames
    so zero-filled missing steps are never fed into BatchNorm/Self-Attention.
    """
    bsz, t_tot, c, h, w = seq.shape
    out = seq.new_zeros((bsz, clip_len, c, h, w), dtype=torch.float32)
    for bi in range(bsz):
        v_idx = torch.nonzero(mask[bi] > 0.5, as_tuple=False).squeeze(-1)
        if v_idx.numel() == 0:
            continue
        pick_pos = torch.linspace(0, v_idx.numel() - 1, steps=clip_len, device=seq.device).round().long()
        chosen = v_idx[pick_pos]
        out[bi] = seq[bi, chosen].float()
    return out


class Tang2026TimeSformerClassifier(nn.Module):
    """Divided Space-Time Attention classifier over 8 valid LASCO C2 frames (Tang et al. 2026)."""

    def __init__(self, in_channels: int = 3, clip_len: int = 8, d_model: int = 64, n_heads: int = 4, n_layers: int = 2, dropout: float = 0.25) -> None:
        super().__init__()
        self.clip_len = clip_len
        self.d_model = d_model
        # Patchify 128x128 -> 8x8 = 64 spatial tokens
        self.patch_embed = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=4, bias=False),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv2d(32, d_model, kernel_size=4, stride=4, bias=False),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
        )
        self.pos_spatial = nn.Parameter(torch.randn(1, 1, 64, d_model) * 0.02)
        self.pos_temporal = nn.Parameter(torch.randn(1, clip_len, 1, d_model) * 0.02)
        self.time_attns = nn.ModuleList([nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True) for _ in range(n_layers)])
        self.time_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.space_attns = nn.ModuleList([nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True) for _ in range(n_layers)])
        self.space_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.ffns = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 2, d_model),
            )
            for _ in range(n_layers)
        ])
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, c2_seq: torch.Tensor, c2_mask: torch.Tensor) -> torch.Tensor:
        clip = sample_valid_clip(c2_seq, c2_mask, clip_len=self.clip_len)  # (B, T, C, H, W)
        bsz, t_l, c, h, w = clip.shape
        tok = self.patch_embed(clip.reshape(bsz * t_l, c, h, w)).flatten(2).transpose(1, 2)  # (B*T, 64, D)
        n_s = tok.size(1)
        x = tok.reshape(bsz, t_l, n_s, self.d_model) + self.pos_spatial[:, :, :n_s, :] + self.pos_temporal[:, :t_l, :, :]

        for t_attn, t_norm, s_attn, s_norm, ffn in zip(self.time_attns, self.time_norms, self.space_attns, self.space_norms, self.ffns):
            # Temporal self-attention per spatial patch
            xt = x.permute(0, 2, 1, 3).reshape(bsz * n_s, t_l, self.d_model)
            xt_n = t_norm(xt)
            xt = xt + t_attn(xt_n, xt_n, xt_n, need_weights=False)[0]
            x = xt.reshape(bsz, n_s, t_l, self.d_model).permute(0, 2, 1, 3)
            # Spatial self-attention per frame
            xs = x.reshape(bsz * t_l, n_s, self.d_model)
            xs_n = s_norm(xs)
            xs = xs + s_attn(xs_n, xs_n, xs_n, need_weights=False)[0]
            x = xs.reshape(bsz, t_l, n_s, self.d_model)
            x = x + ffn(x)

        pooled = x.mean(dim=(1, 2))
        return self.head(pooled).squeeze(-1)


# =============================================================================
# 3. Official CMETNet Pure-Image CNN Branch (Alobaid et al. 2022, FrASS)
#    Exact PyTorch translation of CMETNet_Package/CMETNet_CNN_model.py:
#      Conv2D(64, 11, s=1) + LeakyReLU(0.2)
#      + 5 x [Conv2D(F, 11, s=S, same) + BatchNorm(momentum=0.5) + LeakyReLU(0.2)]
#        with (F, S) = [(64,2), (128,1), (128,2), (256,1), (256,2)]
#      + Spatial pool -> Flatten -> Dense(1024) -> Dense(1)
#    Trained with L1 (MAE) loss + Adam on valid LASCO C2 frames and averaged per event.
# =============================================================================
def _cmetnet_block(in_c: int, out_c: int, stride: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, kernel_size=11, stride=stride, padding=5, bias=True),
        nn.BatchNorm2d(out_c, momentum=0.5),
        nn.LeakyReLU(negative_slope=0.2, inplace=True),
    )


class CMETNetImageCNN(nn.Module):
    """Official CMETNet 11x11 6-conv pure-image coronagraph transit-time regression branch."""

    def __init__(self, in_channels: int = 3, pool_grid: int = 2, dropout: float = 0.20) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=11, stride=1, padding=5, bias=True),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
        )
        self.blocks = nn.Sequential(
            _cmetnet_block(64, 64, 2),
            _cmetnet_block(64, 128, 1),
            _cmetnet_block(128, 128, 2),
            _cmetnet_block(128, 256, 1),
            _cmetnet_block(256, 256, 2),
        )
        self.pool = nn.AdaptiveAvgPool2d((pool_grid, pool_grid))
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * pool_grid * pool_grid, 1024),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Dropout(dropout),
            nn.Linear(1024, 1),
        )

    def forward_frames(self, frames: torch.Tensor) -> torch.Tensor:
        return self.fc(self.pool(self.blocks(self.stem(frames)))).squeeze(-1)

    def predict_events(self, c2_seq: torch.Tensor, c2_mask: torch.Tensor, fallback_hours: float = 67.5) -> torch.Tensor:
        """Predict event transit time as arithmetic mean over all valid LASCO C2 frames (CMETNet protocol)."""
        bsz, t_steps, c, h, w = c2_seq.shape
        valid = c2_mask > 0.5
        flat_v = valid.reshape(bsz * t_steps)
        preds = c2_seq.new_zeros((bsz * t_steps,), dtype=torch.float32)
        if torch.any(flat_v):
            v_frames = c2_seq.reshape(bsz * t_steps, c, h, w)[flat_v].float()
            preds[flat_v] = self.forward_frames(v_frames)
        preds = preds.reshape(bsz, t_steps)
        cnt = valid.float().sum(dim=1)
        ev_mean = (preds * valid.float()).sum(dim=1) / cnt.clamp(min=1.0)
        return torch.where(cnt > 0.5, ev_mean, torch.full_like(ev_mean, fallback_hours))


# =============================================================================
# 4. Zhou et al. (2026a, ApJ) Multi-Subsequence 3D-CNN (MultiSeq3D)
#    & Wang et al. (2019, ApJ) Single-Frame 2D-CNN Coronagraph Transit-Time Regressors
# =============================================================================
class Zhou2026MultiSeq3DCNN(nn.Module):
    """4-layer 3D spatiotemporal CNN with multi-subsequence sampling & fusion (Zhou et al. 2026a, ApJ)."""

    SUBSEQ_WINDOWS: tuple[tuple[int, ...], ...] = (
        (2, 3, 4, 5, 6),
        (4, 5, 6, 7, 8),
        (6, 7, 8, 9, 10),
        (8, 9, 10, 11, 12),
    )

    def __init__(self, in_channels: int = 3, dropout: float = 0.25) -> None:
        super().__init__()
        self.backbone3d = nn.Sequential(
            nn.Conv3d(in_channels, 16, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),
            nn.Conv3d(16, 32, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),
            nn.Conv3d(32, 64, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2)),
            nn.Conv3d(64, 64, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d((1, 1, 1)),
        )
        self.attn_fuse = nn.Linear(64, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(64),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
        )

    def _extract_valid_subseq(self, c2_seq: torch.Tensor, c2_mask: torch.Tensor, indices: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, t_tot, c, h, w = c2_seq.shape
        k_len = len(indices)
        idx_t = torch.tensor([min(i, t_tot - 1) for i in indices], device=c2_seq.device, dtype=torch.long)
        sub_s = c2_seq[:, idx_t].float()
        sub_m = c2_mask[:, idx_t] > 0.5
        out = torch.zeros((bsz, k_len, c, h, w), device=c2_seq.device, dtype=torch.float32)
        sub_valid = torch.zeros((bsz,), device=c2_seq.device, dtype=torch.float32)
        for bi in range(bsz):
            vi = torch.nonzero(sub_m[bi], as_tuple=False).squeeze(-1)
            if vi.numel() >= 2:
                pos = torch.linspace(0, vi.numel() - 1, steps=k_len, device=c2_seq.device).round().long()
                out[bi] = sub_s[bi, vi[pos]]
                sub_valid[bi] = 1.0
            else:
                # Fall back to global valid clip of the event
                all_v = torch.nonzero(c2_mask[bi] > 0.5, as_tuple=False).squeeze(-1)
                if all_v.numel() > 0:
                    pos = torch.linspace(0, all_v.numel() - 1, steps=k_len, device=c2_seq.device).round().long()
                    out[bi] = c2_seq[bi, all_v[pos]].float()
                    sub_valid[bi] = 0.25
        return out, sub_valid

    def forward(self, c2_seq: torch.Tensor, c2_mask: torch.Tensor) -> torch.Tensor:
        feats, weights = [], []
        for win in self.SUBSEQ_WINDOWS:
            clip, w_v = self._extract_valid_subseq(c2_seq, c2_mask, win)  # (B, K, C, H, W)
            f = self.backbone3d(clip.permute(0, 2, 1, 3, 4).contiguous()).flatten(1)  # (B, 64)
            feats.append(f)
            weights.append(w_v)
        f_stack = torch.stack(feats, dim=1)  # (B, M, 64)
        w_stack = torch.stack(weights, dim=1).clamp(min=1e-3)  # (B, M)
        scores = self.attn_fuse(f_stack).squeeze(-1) + torch.log(w_stack)
        alpha = torch.softmax(scores, dim=1).unsqueeze(-1)
        fused = (f_stack * alpha).sum(dim=1)
        return self.head(fused).squeeze(-1)


class Wang2019SingleFrame2DCNN(nn.Module):
    """4-layer 2D-CNN single-frame coronagraph transit-time regressor (Wang et al. 2019, ApJ)."""

    def __init__(self, in_channels: int = 3, dropout: float = 0.25) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16, 256),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(64, 1),
        )

    def forward_frames(self, frames: torch.Tensor) -> torch.Tensor:
        return self.fc(self.cnn(frames)).squeeze(-1)

    def predict_events(self, c2_seq: torch.Tensor, c2_mask: torch.Tensor, fallback_hours: float = 67.5) -> torch.Tensor:
        bsz, t_steps, c, h, w = c2_seq.shape
        valid = c2_mask > 0.5
        flat_v = valid.reshape(bsz * t_steps)
        preds = c2_seq.new_zeros((bsz * t_steps,), dtype=torch.float32)
        if torch.any(flat_v):
            preds[flat_v] = self.forward_frames(c2_seq.reshape(bsz * t_steps, c, h, w)[flat_v].float())
        preds = preds.reshape(bsz, t_steps)
        cnt = valid.float().sum(dim=1)
        ev_mean = (preds * valid.float()).sum(dim=1) / cnt.clamp(min=1.0)
        return torch.where(cnt > 0.5, ev_mean, torch.full_like(ev_mean, fallback_hours))
