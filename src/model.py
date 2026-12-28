# -*- coding: utf-8 -*-
"""
Lightweight symmetric dual-stream spatiotemporal model (src/model.py) for evaluating
and physically attributing time-aligned SDO/AIA 193 Å and SOHO/LASCO C2 sequences:
  1. FrameEncoder2D + CausalTemporalNet (or MaskedMeanTemporalPool for Time-Averaged):
     extracts 64-D stream representations z_AIA and z_C2 under strict left-padded causality;
  2. GatedLateFusion + low-corona anchored arrival classification head (Eq. 2);
  3. OnlineTransitHead:
     1D aerodynamic drag-constrained log-transit-time regression (Eq. 3-4) with zero
     manual catalog parameters at test inference.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.solar_descriptors import (
    SolarImageSummaryExtractor,
    build_solar_fov_geometry,
    extract_coronagraph_brightness_proxy,
    extract_coronagraph_ring_kinematics,
    extract_euv_disk_geometry,
)

STAGE_SLICES_23: tuple[slice, slice, slice] = (slice(0, 7), slice(7, 15), slice(15, 23))


def _make_group_norm(num_channels: int) -> nn.GroupNorm:
    num_groups = 8 if num_channels % 8 == 0 else 4
    return nn.GroupNorm(num_groups=num_groups, num_channels=num_channels)


class FrameEncoder2D(nn.Module):
    """Lightweight 4-block 2D spatial encoder with normalized field-of-view coordinates (x, y, r)."""

    def __init__(self, in_channels: int = 3, embed_dim: int = 40) -> None:
        super().__init__()
        eff_in = in_channels + 3
        chs = [16, 24, 36, embed_dim]
        layers: list[nn.Module] = []
        c_prev = eff_in
        for idx_l, c_out in enumerate(chs):
            if idx_l == 0:
                layers.extend([
                    nn.Conv2d(c_prev, c_out, kernel_size=3, stride=2, padding=1, bias=False),
                    _make_group_norm(c_out),
                    nn.GELU(),
                ])
            else:
                layers.extend([
                    nn.Conv2d(c_prev, c_out, kernel_size=3, padding=1, bias=False),
                    _make_group_norm(c_out),
                    nn.GELU(),
                    nn.MaxPool2d(kernel_size=2, stride=2),
                ])
            c_prev = c_out
        self.conv_blocks = nn.Sequential(*layers)
        self.quadrant_pool = nn.AdaptiveAvgPool2d((2, 2))
        self.proj = nn.Sequential(
            nn.Linear(embed_dim * 4, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self._cached_coords: dict[tuple[int, int, torch.device, torch.dtype], torch.Tensor] = {}

    def _get_solar_coords(self, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (h, w, device, dtype)
        if key not in self._cached_coords:
            ys = torch.linspace(-1.0, 1.0, steps=h, device=device, dtype=dtype)
            xs = torch.linspace(-1.0, 1.0, steps=w, device=device, dtype=dtype)
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            rr = torch.sqrt(xx * xx + yy * yy)
            self._cached_coords[key] = torch.stack([xx, yy, rr], dim=0).unsqueeze(0)
        return self._cached_coords[key]

    def forward(self, seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = seq.shape
        out_dim = self.proj[0].out_features
        emb = seq.new_zeros((b, t, out_dim))

        flat_mask = mask.reshape(b * t) > 0.5
        if not torch.any(flat_mask):
            return emb

        valid_frames = seq.reshape(b * t, c, h, w)[flat_mask]
        coords = self._get_solar_coords(h, w, valid_frames.device, valid_frames.dtype)
        valid_frames = torch.cat([valid_frames, coords.expand(valid_frames.size(0), -1, -1, -1)], dim=1)

        feat = self.conv_blocks(valid_frames)
        pooled = self.quadrant_pool(feat).flatten(start_dim=1)
        valid_emb = self.proj(pooled)

        emb_flat = emb.reshape(b * t, out_dim)
        emb_flat[flat_mask] = valid_emb.to(emb_flat.dtype)
        return emb


class _CausalConv1DBlock(nn.Module):
    """Left-padded 1D causal dilated convolutional residual block."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.25) -> None:
        super().__init__()
        self.pad_left = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(channels, channels, kernel_size=kernel_size, dilation=dilation, bias=True)
        self.norm = nn.LayerNorm(channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.conv(F.pad(x.transpose(1, 2), (self.pad_left, 0)))
        h = self.drop(self.act(self.norm(h.transpose(1, 2))))
        return (residual + h) * mask.unsqueeze(-1)


class CausalTemporalNet(nn.Module):
    """Mean-anchored three-layer causal dilated 1D temporal network (dilations 1, 2, 4)."""

    def __init__(self, embed_dim: int = 40, tcn_dim: int = 48, out_dim: int = 64, dropout: float = 0.25) -> None:
        super().__init__()
        self.mean_anchor = nn.Sequential(
            nn.Linear(embed_dim, tcn_dim),
            nn.LayerNorm(tcn_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(tcn_dim, out_dim),
        )
        self.in_proj = nn.Sequential(
            nn.Linear(embed_dim * 2 + 1, tcn_dim),
            nn.LayerNorm(tcn_dim),
            nn.GELU(),
        )
        self.block1 = _CausalConv1DBlock(tcn_dim, kernel_size=3, dilation=1, dropout=dropout)
        self.block2 = _CausalConv1DBlock(tcn_dim, kernel_size=3, dilation=2, dropout=dropout)
        self.block3 = _CausalConv1DBlock(tcn_dim, kernel_size=3, dilation=4, dropout=dropout)
        self.attn_scorer = nn.Linear(tcn_dim, 1)
        self.out_proj = nn.Sequential(
            nn.Linear(tcn_dim * 4, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, out_dim),
        )
        nn.init.normal_(self.out_proj[-1].weight, mean=0.0, std=0.04)
        nn.init.zeros_(self.out_proj[-1].bias)
        self.evo_scale = nn.Parameter(torch.tensor(0.50))
        self.post_norm = nn.LayerNorm(out_dim)

    @staticmethod
    def _compute_causal_valid_delta(emb: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, t, d = emb.shape
        delta = emb.new_zeros((b, t, d))
        prev_e = emb.new_zeros((b, d))
        has_prev = emb.new_zeros((b, 1))
        for ti in range(t):
            m_t = (mask[:, ti : ti + 1] > 0.5).to(emb.dtype)
            cur_e = emb[:, ti, :]
            delta[:, ti, :] = (cur_e - prev_e) * m_t * has_prev
            prev_e = torch.where(m_t > 0.5, cur_e, prev_e)
            has_prev = torch.clamp(has_prev + m_t, max=1.0)
        return delta

    @staticmethod
    def _masked_mean(h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        w = m.unsqueeze(-1)
        return (h * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)

    @staticmethod
    def _masked_trend_slope(h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        _, t, _ = h.shape
        tau = torch.linspace(0.0, 1.0, steps=t, device=h.device, dtype=h.dtype).view(1, t, 1)
        w = m.unsqueeze(-1)
        denom = w.sum(dim=1, keepdim=True).clamp(min=1.0)
        tau_mean = (tau * w).sum(dim=1, keepdim=True) / denom
        h_mean = (h * w).sum(dim=1, keepdim=True) / denom
        dtau = (tau - tau_mean) * w
        cov = (dtau * (h - h_mean)).sum(dim=1)
        var = (dtau * dtau).sum(dim=1).clamp(min=0.25)
        valid_three = (w.sum(dim=1) >= 3.0).to(h.dtype)
        return 0.55 * (cov / var) * valid_three

    def _masked_attn_pool(self, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        scores = self.attn_scorer(h).squeeze(-1)
        masked_scores = torch.where(m > 0.5, scores, torch.full_like(scores, -1e4))
        weights = torch.softmax(masked_scores, dim=1) * m
        weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=1e-6)
        return (h * weights.unsqueeze(-1)).sum(dim=1)

    def forward(self, emb: torch.Tensor, mask: torch.Tensor, return_step_features: bool = False):
        m_bin = (mask > 0.5).to(emb.dtype)
        z_base = self.mean_anchor(self._masked_mean(emb, m_bin))
        delta = self._compute_causal_valid_delta(emb, m_bin)
        h = self.in_proj(torch.cat([emb, delta, m_bin.unsqueeze(-1)], dim=-1)) * m_bin.unsqueeze(-1)
        h = self.block3(self.block2(self.block1(h, m_bin), m_bin), m_bin)

        h_mean = self._masked_mean(h, m_bin)
        s_early, s_mid, s_late = STAGE_SLICES_23
        h_early = self._masked_mean(h[:, s_early], m_bin[:, s_early])
        h_mid = self._masked_mean(h[:, s_mid], m_bin[:, s_mid])
        h_late = self._masked_mean(h[:, s_late], m_bin[:, s_late])
        summary = torch.cat([h_late - h_early, h_mid - h_early, self._masked_trend_slope(h, m_bin), self._masked_attn_pool(h, m_bin) - h_mean], dim=-1)
        z = self.post_norm(z_base + self.evo_scale * self.out_proj(summary))
        return (z, h) if return_step_features else z


class MaskedMeanTemporalPool(nn.Module):
    """Permutation-invariant masked mean pooling across valid frames (Time-Averaged ablation)."""

    def __init__(self, embed_dim: int = 40, tcn_dim: int = 48, out_dim: int = 64, dropout: float = 0.25) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, tcn_dim),
            nn.LayerNorm(tcn_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(tcn_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, emb: torch.Tensor, mask: torch.Tensor, return_step_features: bool = False):
        m_bin = (mask > 0.5).to(emb.dtype).unsqueeze(-1)
        z = self.proj((emb * m_bin).sum(dim=1) / m_bin.sum(dim=1).clamp(min=1.0))
        return (z, emb * m_bin) if return_step_features else z


class GatedLateFusion(nn.Module):
    """Low-corona gated outer-corona modulation (Eq. 2): z_fused = LN(z_C2 * sigma(W_a z_AIA + b_a))."""

    def __init__(self, z_dim: int = 64) -> None:
        super().__init__()
        self.aia_gate_proj = nn.Linear(z_dim, z_dim)
        self.post_norm = nn.LayerNorm(z_dim)

    def forward(self, z_c2: torch.Tensor, z_aia: torch.Tensor, r_aia: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        has_aia = (r_aia.unsqueeze(-1) > 1e-6).to(z_c2.dtype)
        g_vec = torch.sigmoid(self.aia_gate_proj(z_aia)) * has_aia
        return self.post_norm(z_c2 * g_vec), g_vec.mean(dim=-1)


class OnlineTransitHead(nn.Module):
    """1D drag-constrained log-transit-time regression head (Eq. 3-4)."""

    def __init__(self, modality: str = "dual", z_dim: int = 64, no_temporal: bool = False) -> None:
        super().__init__()
        self.modality = modality
        self.z_dim = int(z_dim)
        self.no_temporal = bool(no_temporal)
        self._summary_helper = SolarImageSummaryExtractor()
        self._cached_geom: dict[tuple[int, int, torch.device], dict[str, torch.Tensor]] = {}

        self.register_buffer("speed_log_mean", torch.tensor(6.25))
        self.register_buffer("speed_log_std", torch.tensor(0.55))

        self.register_buffer("c2_invdbm_w", torch.zeros(self.z_dim + 8, dtype=torch.float32))
        self.register_buffer("c2_invdbm_b", torch.tensor(-math.log(67.5), dtype=torch.float32))
        self.register_buffer("has_c2_proj", torch.tensor(0, dtype=torch.uint8))

        self.register_buffer("aia_invdbm_w", torch.zeros(self.z_dim + 13, dtype=torch.float32))
        self.register_buffer("aia_invdbm_b", torch.tensor(-math.log(67.5), dtype=torch.float32))
        self.register_buffer("has_aia_proj", torch.tensor(0, dtype=torch.uint8))

        self.in_dim = 7 if modality == "dual" else (4 if modality == "c2_only" else 6)
        self.register_buffer("feat_mean", torch.zeros(self.in_dim))
        self.register_buffer("feat_std", torch.ones(self.in_dim))
        self.register_buffer("base_log_hours", torch.tensor(math.log(67.5)))
        self.reg_linear = nn.Linear(self.in_dim, 1)
        nn.init.zeros_(self.reg_linear.weight)
        nn.init.zeros_(self.reg_linear.bias)

        lat_dim = self.z_dim * 2 if modality == "dual" else self.z_dim
        self.register_buffer("use_direct_latent_ridge", torch.tensor(0, dtype=torch.uint8))
        self.register_buffer("direct_latent_w", torch.zeros(lat_dim, dtype=torch.float32))
        self.register_buffer("direct_latent_b", torch.tensor(math.log(67.5), dtype=torch.float32))

    def _get_geom_cache(self, h: int, w: int, device: torch.device) -> dict[str, torch.Tensor]:
        key = (h, w, device)
        if key not in self._cached_geom:
            self._cached_geom[key] = build_solar_fov_geometry(h, w, device)
        return self._cached_geom[key]

    @staticmethod
    def solve_dbm_hours(v0_kms: torch.Tensor, gamma_1e7: float = 0.20, w_sw: float = 400.0) -> torch.Tensor:
        dist_km = 1.461e8
        g = gamma_1e7 * 1e-7
        dv = v0_kms - w_sw
        abs_dv = dv.abs()
        sgn = torch.where(dv >= 0.0, torch.ones_like(dv), -torch.ones_like(dv))
        lo, hi = torch.full_like(v0_kms, 14.0), torch.full_like(v0_kms, 140.0)
        for _ in range(14):
            mid_h = 0.5 * (lo + hi)
            t_sec = mid_h * 3600.0
            drag_term = torch.where(abs_dv > 1.0, sgn * torch.log1p((g * abs_dv * t_sec).clamp(min=0.0)) / g, dv * t_sec)
            s_km = w_sw * t_sec + drag_term
            lo = torch.where(s_km < dist_km, mid_h, lo)
            hi = torch.where(s_km >= dist_km, mid_h, hi)
        return 0.5 * (lo + hi)

    def extract_raw_kin_inputs(
        self,
        c2_seq: torch.Tensor,
        c2_mask: torch.Tensor,
        aia_seq: torch.Tensor,
        aia_mask: torch.Tensor,
        z_c2: torch.Tensor | None,
        z_aia: torch.Tensor | None,
        detach_latents: bool = True,
    ) -> dict[str, torch.Tensor | dict[str, torch.Tensor] | None]:
        has_c2 = (c2_mask.sum(dim=1) > 0.5).float()
        has_aia = (aia_mask.sum(dim=1) > 0.5).float()

        f_c2_kin = v_img_kms = x_c2 = c2_ms = None
        if self.modality in ("dual", "c2_only"):
            geom = self._get_geom_cache(c2_seq.size(-2), c2_seq.size(-1), c2_seq.device)
            f_c2_kin, v_img_kms = extract_coronagraph_ring_kinematics(c2_seq, c2_mask, geom, unordered=self.no_temporal)
            c2_ms = extract_coronagraph_brightness_proxy(c2_seq, c2_mask, geom)
            if z_c2 is not None:
                f_c2_inv = torch.stack([f_c2_kin[:, 1], f_c2_kin[:, 2], f_c2_kin[:, 4], f_c2_kin[:, 5], f_c2_kin[:, 6], f_c2_kin[:, 9]], dim=-1).float()
                zc_in = z_c2.detach().float() if detach_latents else z_c2.float()
                x_c2 = torch.cat([zc_in, f_c2_inv, c2_ms.float()], dim=-1)

        f_aia_base = aia_g = x_aia = None
        if self.modality in ("dual", "aia_only"):
            geom_a = self._get_geom_cache(aia_seq.size(-2), aia_seq.size(-1), aia_seq.device)
            f_aia_base = self._summary_helper.extract_aia_feats(aia_seq, aia_mask, unordered=self.no_temporal)
            aia_g = extract_euv_disk_geometry(aia_seq, aia_mask, geom_a, unordered=self.no_temporal)
            if z_aia is not None:
                ag_6d = torch.stack([aia_g["x_src"], aia_g["cos_theta"], aia_g["early_wave"], aia_g["rd_abs_p95"], aia_g["dim_p05"], aia_g["dim_area"]], dim=-1).float()
                za_in = z_aia.detach().float() if detach_latents else z_aia.float()
                x_aia = torch.cat([za_in, ag_6d, f_aia_base[:, 1:].float()], dim=-1)

        return {"has_c2": has_c2, "has_aia": has_aia, "f_c2_kin": f_c2_kin, "c2_ms": c2_ms, "v_img_kms": v_img_kms, "f_aia_base": f_aia_base, "aia_g": aia_g, "x_c2": x_c2, "x_aia": x_aia}

    def build_feature_vector(
        self,
        c2_seq: torch.Tensor,
        c2_mask: torch.Tensor,
        aia_seq: torch.Tensor,
        aia_mask: torch.Tensor,
        z_c2: torch.Tensor | None,
        z_aia: torch.Tensor | None,
        override_proj: dict[str, torch.Tensor] | None = None,
        detach_latents: bool = True,
        precomputed_pack: dict | None = None,
    ) -> torch.Tensor:
        pack = precomputed_pack if precomputed_pack is not None else self.extract_raw_kin_inputs(c2_seq, c2_mask, aia_seq, aia_mask, z_c2, z_aia, detach_latents=detach_latents)
        has_aia = pack["has_aia"]
        assert isinstance(has_aia, torch.Tensor)

        if self.modality == "aia_only":
            f_aia_base, aia_g, x_aia = pack["f_aia_base"], pack["aia_g"], pack["x_aia"]
            assert isinstance(f_aia_base, torch.Tensor) and isinstance(aia_g, dict)
            if override_proj is not None and "invdbm_aia" in override_proj:
                u_aia = override_proj["invdbm_aia"].to(f_aia_base.device, dtype=torch.float32)
            elif bool(self.has_aia_proj.item()) and isinstance(x_aia, torch.Tensor):
                u_aia = (x_aia @ self.aia_invdbm_w.float() + self.aia_invdbm_b.float()).clamp(-5.0, -2.5)
            else:
                u_aia = aia_g["early_wave"]
            return torch.stack([u_aia, aia_g["early_wave"], aia_g["rd_abs_p95"], torch.tanh(f_aia_base[:, 1] / 0.8), f_aia_base[:, 7], aia_g["cos_theta"]], dim=-1)

        f_c2_kin, v_img_kms, x_c2 = pack["f_c2_kin"], pack["v_img_kms"], pack["x_c2"]
        assert isinstance(f_c2_kin, torch.Tensor) and isinstance(v_img_kms, torch.Tensor)
        u_img = -torch.log(self.solve_dbm_hours(v_img_kms.clamp(220.0, 2900.0), gamma_1e7=0.20, w_sw=450.0).clamp(min=12.0))
        if override_proj is not None and "invdbm_c2" in override_proj:
            u_c2 = override_proj["invdbm_c2"].to(f_c2_kin.device, dtype=torch.float32)
        elif bool(self.has_c2_proj.item()) and isinstance(x_c2, torch.Tensor):
            u_c2 = (x_c2 @ self.c2_invdbm_w.float() + self.c2_invdbm_b.float()).clamp(-5.0, -2.5)
        else:
            u_c2 = u_img

        if self.modality == "c2_only":
            return torch.stack([u_c2, 1.0 - f_c2_kin[:, 1], 1.0 - f_c2_kin[:, 2], f_c2_kin[:, 6]], dim=-1)

        f_aia_base, aia_g, x_aia = pack["f_aia_base"], pack["aia_g"], pack["x_aia"]
        assert isinstance(f_aia_base, torch.Tensor) and isinstance(aia_g, dict)
        if override_proj is not None and "invdbm_aia" in override_proj:
            u_aia_raw = override_proj["invdbm_aia"].to(f_c2_kin.device, dtype=torch.float32)
        elif bool(self.has_aia_proj.item()) and isinstance(x_aia, torch.Tensor):
            u_aia_raw = (x_aia @ self.aia_invdbm_w.float() + self.aia_invdbm_b.float()).clamp(-5.0, -2.5)
        else:
            u_aia_raw = aia_g["early_wave"]

        u_aia = torch.where(has_aia > 0.5, u_aia_raw, u_c2)
        return torch.stack([u_c2, u_aia, 1.0 - f_c2_kin[:, 1], aia_g["early_wave"] * has_aia, torch.tanh(f_aia_base[:, 1] / 0.8) * has_aia, f_aia_base[:, 7] * has_aia, aia_g["cos_theta"]], dim=-1)

    def predict_log_transit_from_latents_only(
        self,
        z_c2: torch.Tensor | None,
        z_aia: torch.Tensor | None,
        has_aia: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Differentiable neural encoder pathway mapping (z_C2, z_AIA) -> ln T for IG attribution."""
        if bool(self.use_direct_latent_ridge.item()):
            if self.modality == "dual":
                assert z_c2 is not None and z_aia is not None
                ha = has_aia.unsqueeze(-1).float() if has_aia is not None else torch.ones_like(z_aia[:, :1]).float()
                lat = torch.cat([z_c2.float(), z_aia.float() * ha], dim=-1)
            elif self.modality == "c2_only":
                assert z_c2 is not None
                lat = z_c2.float()
            else:
                assert z_aia is not None
                lat = z_aia.float()
            return lat @ self.direct_latent_w.float() + self.direct_latent_b.float()

        reg_w = self.reg_linear.weight.squeeze(0).float()
        f_std = self.feat_std.float().clamp(min=1e-4)
        out = self.base_log_hours.float() + self.reg_linear.bias.squeeze(0).float()
        if self.modality == "dual":
            assert z_c2 is not None and z_aia is not None
            c2_eff = self.c2_invdbm_w[: self.z_dim].float() * (reg_w[0] / f_std[0])
            aia_eff = self.aia_invdbm_w[: self.z_dim].float() * (reg_w[1] / f_std[1])
            ha = has_aia.float() if has_aia is not None else torch.ones(z_c2.size(0), device=z_c2.device)
            c2_missing_eff = self.c2_invdbm_w[: self.z_dim].float() * (reg_w[1] / f_std[1])
            return out + (z_c2.float() * c2_eff.unsqueeze(0)).sum(-1) + ha * (z_aia.float() * aia_eff.unsqueeze(0)).sum(-1) + (1.0 - ha) * (z_c2.float() * c2_missing_eff.unsqueeze(0)).sum(-1)
        if self.modality == "c2_only":
            assert z_c2 is not None
            return out + (z_c2.float() * (self.c2_invdbm_w[: self.z_dim].float() * (reg_w[0] / f_std[0])).unsqueeze(0)).sum(-1)
        assert z_aia is not None
        return out + (z_aia.float() * (self.aia_invdbm_w[: self.z_dim].float() * (reg_w[0] / f_std[0])).unsqueeze(0)).sum(-1)

    def forward(
        self,
        c2_seq: torch.Tensor,
        c2_mask: torch.Tensor,
        aia_seq: torch.Tensor,
        aia_mask: torch.Tensor,
        z_c2: torch.Tensor | None,
        z_aia: torch.Tensor | None,
    ) -> torch.Tensor:
        if bool(self.use_direct_latent_ridge.item()):
            log_t = self.predict_log_transit_from_latents_only(z_c2, z_aia, has_aia=(aia_mask.sum(dim=1) > 0.5).float())
            return torch.exp(log_t.clamp(2.4, 5.2)).clamp(15.0, 130.0)
        raw_f = self.build_feature_vector(c2_seq, c2_mask, aia_seq, aia_mask, z_c2, z_aia)
        norm_f = ((raw_f - self.feat_mean.float()) / self.feat_std.float().clamp(min=1e-4)).clamp(-8.0, 8.0)
        log_t = self.base_log_hours.float() + self.reg_linear(norm_f.to(self.reg_linear.weight.dtype)).squeeze(-1).float()
        return torch.exp(log_t.clamp(2.4, 5.2)).clamp(15.0, 130.0)


class CoroEvoCast(nn.Module):
    """Lightweight dual-stream SDO/AIA 193 Å + SOHO/LASCO C2 forecasting and attribution model."""

    def __init__(
        self,
        modality: str = "dual",
        embed_dim: int = 40,
        tcn_dim: int = 48,
        z_dim: int = 64,
        dropout: float = 0.25,
        temporal_arch: str = "causal_tcn",
        enable_transit_forecast: bool = True,
        aia_aux_mode: str = "unordered_disk_amp",
        use_stage1_handcrafted_8d: bool = True,
    ) -> None:
        super().__init__()
        self.modality = modality
        self.z_dim = z_dim
        self.temporal_arch = temporal_arch
        self.enable_transit_forecast = bool(enable_transit_forecast)
        self.aia_aux_mode = aia_aux_mode
        self.use_stage1_handcrafted_8d = bool(use_stage1_handcrafted_8d)

        if modality in ("dual", "c2_only"):
            self.c2_spatial: FrameEncoder2D | None = FrameEncoder2D(in_channels=3, embed_dim=embed_dim)
            self.c2_temporal: nn.Module | None = (
                MaskedMeanTemporalPool(embed_dim=embed_dim, tcn_dim=tcn_dim, out_dim=z_dim, dropout=dropout)
                if temporal_arch == "mean_pool"
                else CausalTemporalNet(embed_dim=embed_dim, tcn_dim=tcn_dim, out_dim=z_dim, dropout=dropout)
            )
            self.c2_aux_head: nn.Module | None = nn.Sequential(nn.Linear(z_dim, 32), nn.GELU(), nn.Linear(32, 2))
        else:
            self.c2_spatial = self.c2_temporal = self.c2_aux_head = None

        if modality in ("dual", "aia_only"):
            self.aia_spatial: FrameEncoder2D | None = FrameEncoder2D(in_channels=3, embed_dim=embed_dim)
            self.aia_temporal: nn.Module | None = (
                MaskedMeanTemporalPool(embed_dim=embed_dim, tcn_dim=tcn_dim, out_dim=z_dim, dropout=dropout)
                if temporal_arch == "mean_pool"
                else CausalTemporalNet(embed_dim=embed_dim, tcn_dim=tcn_dim, out_dim=z_dim, dropout=dropout)
            )
            self.aia_order_head: nn.Module | None = (
                nn.Sequential(nn.Linear(z_dim, 32), nn.GELU(), nn.Linear(32, 1))
                if (aia_aux_mode == "legacy_order" and temporal_arch != "mean_pool")
                else None
            )
        else:
            self.aia_spatial = self.aia_temporal = self.aia_order_head = None

        self.fusion: GatedLateFusion | None = GatedLateFusion(z_dim=z_dim) if modality == "dual" else None
        self.cls_head = nn.Sequential(nn.Linear(z_dim, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(dropout), nn.Linear(32, 1))
        self.register_buffer("missing_aia_logit_scale", torch.tensor(1.0))
        self.register_buffer("missing_aia_logit_shift", torch.tensor(0.0))
        self.register_buffer("has_trained_c2_aux", torch.tensor(0, dtype=torch.uint8))

        if modality == "dual":
            self._missing_aia_phys: SolarImageSummaryExtractor | None = SolarImageSummaryExtractor()
            self.c2_missing_aia_head: nn.Module | None = nn.Sequential(nn.LayerNorm(z_dim + 10), nn.Linear(z_dim + 10, 24), nn.GELU(), nn.Linear(24, 1))
            self.aia_disk_head: nn.Module | None = nn.Sequential(nn.Dropout(dropout), nn.Linear(z_dim, 1))
        else:
            self._missing_aia_phys = self.c2_missing_aia_head = self.aia_disk_head = None

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            self.c2_dbm_aux_head: nn.Module | None = nn.Sequential(nn.Linear(z_dim, 24), nn.GELU(), nn.Linear(24, 1)) if modality in ("dual", "c2_only") else None
            self.aia_phys_aux_head: nn.Module | None = nn.Sequential(nn.Linear(z_dim, 24), nn.GELU(), nn.Linear(24, 7)) if (modality in ("dual", "aia_only") and aia_aux_mode != "none") else None
            self.transit_head: OnlineTransitHead | None = OnlineTransitHead(modality=modality, z_dim=z_dim, no_temporal=(temporal_arch == "mean_pool")) if self.enable_transit_forecast else None

    def encode_c2(self, c2_seq: torch.Tensor, c2_mask: torch.Tensor) -> torch.Tensor:
        assert self.c2_spatial is not None and self.c2_temporal is not None
        return self.c2_temporal(self.c2_spatial(c2_seq, c2_mask), c2_mask)

    def encode_aia(self, aia_seq: torch.Tensor, aia_mask: torch.Tensor) -> torch.Tensor:
        assert self.aia_spatial is not None and self.aia_temporal is not None
        return self.aia_temporal(self.aia_spatial(aia_seq, aia_mask), aia_mask)

    def predict_c2_kinematics(self, z_c2: torch.Tensor) -> torch.Tensor:
        assert self.c2_aux_head is not None
        return self.c2_aux_head(z_c2)

    def remove_auxiliary_heads_for_inference(self) -> None:
        self.aia_order_head = self.c2_dbm_aux_head = self.aia_phys_aux_head = None

    def classify_from_latents(
        self,
        z_c2: torch.Tensor | None,
        z_aia: torch.Tensor | None,
        c2_mask: torch.Tensor,
        aia_mask: torch.Tensor,
        c2_seq: torch.Tensor | None = None,
        return_details: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Unified differentiable arrival-logit pathway shared by inference and Integrated Gradients."""
        dtype_ref = z_c2.dtype if z_c2 is not None else (z_aia.dtype if z_aia is not None else torch.float32)
        r_c2 = (c2_mask > 0.5).to(dtype_ref).mean(dim=1)
        r_aia = (aia_mask > 0.5).to(dtype_ref).mean(dim=1)

        if self.modality == "dual":
            assert z_c2 is not None and z_aia is not None and self.fusion is not None
            z_fused, gate = self.fusion(z_c2, z_aia, r_aia)
        elif self.modality == "c2_only":
            assert z_c2 is not None
            z_fused, gate = z_c2, torch.zeros_like(r_c2)
        else:
            assert z_aia is not None
            z_fused, gate = z_aia, torch.ones_like(r_aia)

        cor_logits = self.cls_head(z_fused).squeeze(-1)
        disk_logits: torch.Tensor | None = None
        if self.modality == "dual" and self.aia_disk_head is not None and z_aia is not None:
            disk_logits = self.aia_disk_head(z_aia).squeeze(-1)
            main_logits = cor_logits if self.training else torch.where((r_aia > 1e-6), 0.50 * cor_logits + 0.50 * disk_logits, cor_logits)
        else:
            main_logits = cor_logits

        if not self.training and self.modality == "dual" and z_c2 is not None and self.c2_missing_aia_head is not None and self._missing_aia_phys is not None and bool(torch.any(r_aia <= 1e-6)):
            c2_kin_2d = self.predict_c2_kinematics(z_c2).to(z_c2.dtype) if (bool(self.has_trained_c2_aux.item()) and self.c2_aux_head is not None) else z_c2.new_zeros((z_c2.size(0), 2))
            f_c2_8d = self._missing_aia_phys.extract_c2_feats(c2_seq, c2_mask, fast_pool=True, unordered=(self.temporal_arch == "mean_pool")).to(z_c2.dtype) if (c2_seq is not None and self.use_stage1_handcrafted_8d) else z_c2.new_zeros((z_c2.size(0), 8))
            fb_raw = self.c2_missing_aia_head(torch.cat([z_c2, f_c2_8d, c2_kin_2d], dim=-1)).squeeze(-1)
            fb_aligned = fb_raw * self.missing_aia_logit_scale.to(fb_raw.dtype) + self.missing_aia_logit_shift.to(fb_raw.dtype)
            has_aia_1d = (r_aia > 1e-6).to(main_logits.dtype)
            logits = has_aia_1d * main_logits + (1.0 - has_aia_1d) * fb_aligned
        else:
            logits = main_logits

        return (logits, gate, z_fused, disk_logits) if return_details else logits

    def forward(
        self,
        c2_seq: torch.Tensor,
        c2_mask: torch.Tensor,
        aia_seq: torch.Tensor,
        aia_mask: torch.Tensor,
        compute_aux: bool = False,
        compute_transit: bool = False,
        aia_order_label: torch.Tensor | None = None,
        aia_order_valid: torch.Tensor | None = None,
        aia_rev_seq: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        z_c2 = self.encode_c2(c2_seq, c2_mask) if self.modality in ("dual", "c2_only") else None
        z_aia = self.encode_aia(aia_seq, aia_mask) if self.modality in ("dual", "aia_only") else None
        logits, gate, z_fused, disk_logits = self.classify_from_latents(z_c2, z_aia, c2_mask, aia_mask, c2_seq=c2_seq, return_details=True)

        out: dict[str, torch.Tensor] = {"logits": logits, "gate": gate, "z_fused": z_fused}
        if disk_logits is not None:
            out["disk_logits"] = disk_logits
        if compute_transit and self.transit_head is not None:
            out["transit_hours"] = self.transit_head(c2_seq, c2_mask, aia_seq, aia_mask, z_c2, z_aia)

        if compute_aux:
            if z_c2 is not None and self.c2_aux_head is not None:
                out["c2_aux_pred"] = self.predict_c2_kinematics(z_c2)
            if z_c2 is not None and self.c2_dbm_aux_head is not None:
                out["c2_dbm_aux_pred"] = self.c2_dbm_aux_head(z_c2).squeeze(-1)
            if z_aia is not None and self.aia_phys_aux_head is not None and self.transit_head is not None:
                out["aia_phys_aux_pred"] = self.aia_phys_aux_head(z_aia)
                with torch.no_grad():
                    is_unord_aux = (self.aia_aux_mode == "unordered_disk_amp") or (self.temporal_arch == "mean_pool")
                    fa = self.transit_head._summary_helper.extract_aia_feats(aia_seq, aia_mask, unordered=is_unord_aux)
                    out["aia_phys_aux_target"] = torch.stack([torch.tanh(fa[:, 1] / 0.35), torch.tanh(fa[:, 2] / 0.45), fa[:, 3], torch.tanh(fa[:, 4] / 0.15), fa[:, 5], fa[:, 6], fa[:, 7]], dim=-1).to(z_aia.dtype)
            if self.aia_order_head is not None and z_aia is not None:
                z_ord = z_aia.clone()
                if aia_order_label is not None and aia_rev_seq is not None:
                    rev_mask = (aia_order_label < 0.5) & (aia_order_valid > 0.5 if aia_order_valid is not None else True)
                    if torch.any(rev_mask):
                        z_ord[rev_mask] = self.encode_aia(aia_rev_seq[rev_mask], aia_mask[rev_mask]).to(z_ord.dtype)
                out["aia_order_logit"] = self.aia_order_head(z_ord).squeeze(-1)

        return out
