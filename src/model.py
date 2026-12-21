# -*- coding: utf-8 -*-
"""
双源早期日冕演化预报模型 (src/model.py) —— 公平对照、模块化可开关与 IG 归因完备版。

相对旧版的核心修复：
  1. 彻底删除破坏 Time-Averaged 输入的 _to_unordered_bag_frames()：
     Time-Averaged 与有序组接收完全相同的 3 通道图像序列 [logI, 有符号 BDI/BaseRatio, RDI/RunningDiff]，
     仅将因果 TCN 替换为严格排列不变的跨有效帧算术平均池化 MaskedMeanTemporalPool；
  2. 补齐与 forward()["logits"] 在正常输入、局部缺帧、AIA 完全缺失三场景下数值严格一致 (<1e-6)
     的 classify_from_latents(z_c2, z_aia, c2_mask, aia_mask, c2_seq=None)；
  3. 仅移除推理态 (not self.training) 缺 AIA 备用分类分支中的 3 处 .detach()，
     完整保留训练态必要梯度隔离，确保 AIA 完全缺失时分类输出数值零改变且 C2 输入梯度正常反传；
  4. 支持第一阶段辅助预训练模式切换 ('none' / 'unordered_disk_amp' 排列不变对等辅助 / 'legacy_order')
     与第二阶段 A-F 多方案特征提取（兼容既有服务器 v11 权重的无缝加载验证，以及 Simple-Ridge / Lean-DBM 等精简模式）。
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

STAGE_SLICES_23: tuple[slice, slice, slice] = (slice(0, 7), slice(7, 15), slice(15, 23))


def _make_group_norm(num_channels: int) -> nn.GroupNorm:
    num_groups = 8 if num_channels % 8 == 0 else 4
    return nn.GroupNorm(num_groups=num_groups, num_channels=num_channels)


class FrameEncoder2D(nn.Module):
    """轻量单帧空间卷积编码器（附带归一化日面/视场坐标 x, y, r）。"""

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
    """严格左侧填充的一维因果膨胀卷积块。"""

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
    """均值锚定三层一维因果膨胀时序网络 (d = 1, 2, 4)。"""

    def __init__(
        self,
        embed_dim: int = 40,
        tcn_dim: int = 48,
        out_dim: int = 64,
        dropout: float = 0.25,
    ) -> None:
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
        x = torch.cat([emb, delta, m_bin.unsqueeze(-1)], dim=-1)
        h = self.in_proj(x) * m_bin.unsqueeze(-1)
        h = self.block1(h, m_bin)
        h = self.block2(h, m_bin)
        h = self.block3(h, m_bin)

        h_mean = self._masked_mean(h, m_bin)
        s_early, s_mid, s_late = STAGE_SLICES_23
        h_early = self._masked_mean(h[:, s_early], m_bin[:, s_early])
        h_mid = self._masked_mean(h[:, s_mid], m_bin[:, s_mid])
        h_late = self._masked_mean(h[:, s_late], m_bin[:, s_late])
        z_slope = self._masked_trend_slope(h, m_bin)
        z_attn = self._masked_attn_pool(h, m_bin) - h_mean

        summary = torch.cat([h_late - h_early, h_mid - h_early, z_slope, z_attn], dim=-1)
        z = self.post_norm(z_base + self.evo_scale * self.out_proj(summary))
        if return_step_features:
            return z, h
        return z


class MaskedMeanTemporalPool(nn.Module):
    """严格排列不变的跨有效帧算术平均汇总（供公平版 Time-Averaged 对照使用）。"""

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
        mean_emb = (emb * m_bin).sum(dim=1) / m_bin.sum(dim=1).clamp(min=1.0)
        z = self.proj(mean_emb)
        if return_step_features:
            return z, emb * m_bin
        return z


class GatedLateFusion(nn.Module):
    """低日冕门控调制融合 (Eq. 2): z_fused = LN(z_C2 * sigma(W_a z_AIA))。"""

    def __init__(self, z_dim: int = 64) -> None:
        super().__init__()
        self.aia_gate_proj = nn.Linear(z_dim, z_dim)
        self.post_norm = nn.LayerNorm(z_dim)

    def forward(self, z_c2: torch.Tensor, z_aia: torch.Tensor, r_aia: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        has_aia = (r_aia.unsqueeze(-1) > 1e-6).to(z_c2.dtype)
        g_vec = torch.sigmoid(self.aia_gate_proj(z_aia)) * has_aia
        fused = self.post_norm(z_c2 * g_vec)
        return fused, g_vec.mean(dim=-1)


class SolarImageSummaryExtractor(nn.Module):
    """从双源图像张量直接提取无泄漏摘要统计量（支持 unordered=True 屏蔽顺序敏感项）。"""

    @staticmethod
    def _masked_stage_diff(val_bt: torch.Tensor, mask: torch.Tensor, unordered: bool = False) -> torch.Tensor:
        if unordered:
            return torch.zeros(val_bt.size(0), device=val_bt.device, dtype=val_bt.dtype)
        t = val_bt.size(1)
        k = max(1, t // 3)
        m_e, m_l = mask[:, :k], mask[:, -k:]
        early = (val_bt[:, :k] * m_e).sum(dim=1) / m_e.sum(dim=1).clamp(min=1.0)
        late = (val_bt[:, -k:] * m_l).sum(dim=1) / m_l.sum(dim=1).clamp(min=1.0)
        has_both = ((m_e.sum(dim=1) > 0.5) & (m_l.sum(dim=1) > 0.5)).to(val_bt.dtype)
        return (late - early) * has_both

    def extract_c2_feats(
        self,
        c2_seq: torch.Tensor,
        c2_mask: torch.Tensor,
        fast_pool: bool = False,
        unordered: bool = False,
    ) -> torch.Tensor:
        b, t, c, h, w = c2_seq.shape
        if fast_pool and h >= 64:
            seq_f = F.avg_pool2d(c2_seq.reshape(b * t, c, h, w).float(), kernel_size=4, stride=4).reshape(
                b, t, c, h // 4, w // 4
            )
            h, w = h // 4, w // 4
        else:
            seq_f = c2_seq.float()
        m = (c2_mask > 0.5).to(seq_f.dtype)
        r_c2 = m.mean(dim=1)
        has_c2 = (r_c2 > 1e-6).to(seq_f.dtype)
        denom_t = m.sum(dim=1).clamp(min=1.0)

        sig = seq_f[:, :, 1]
        pos_sig = F.relu(sig)
        frame_pos_mean = pos_sig.mean(dim=(-2, -1))
        mean_pos = (frame_pos_mean * m).sum(dim=1) / denom_t
        max_peak = torch.tanh(((pos_sig.amax(dim=(-2, -1)) * m).amax(dim=1)) / 4.0)
        late_minus_early = torch.tanh(self._masked_stage_diff(frame_pos_mean, m, unordered=unordered) / 1.5)

        half_w, hh = max(1, w // 2), max(1, h // 2)
        west_m = (pos_sig[:, :, :, half_w:].mean(dim=(-2, -1)) * m).sum(dim=1) / denom_t
        east_m = (pos_sig[:, :, :, :half_w].mean(dim=(-2, -1)) * m).sum(dim=1) / denom_t
        west_east_asym = torch.tanh((west_m - east_m) / 1.0)

        q1 = (pos_sig[:, :, :hh, :half_w].mean(dim=(-2, -1)) * m).sum(dim=1) / denom_t
        q2 = (pos_sig[:, :, :hh, half_w:].mean(dim=(-2, -1)) * m).sum(dim=1) / denom_t
        q3 = (pos_sig[:, :, hh:, :half_w].mean(dim=(-2, -1)) * m).sum(dim=1) / denom_t
        q4 = (pos_sig[:, :, hh:, half_w:].mean(dim=(-2, -1)) * m).sum(dim=1) / denom_t
        q_stack = torch.stack([q1, q2, q3, q4], dim=-1)
        halo_sym = q_stack.amin(dim=-1) / (q_stack.mean(dim=-1) + 0.10)

        q_h1, q_h2, q_w1, q_w2 = h // 4, (3 * h) // 4, w // 4, (3 * w) // 4
        inner_e = pos_sig[:, :, q_h1:q_h2, q_w1:q_w2].mean(dim=(-2, -1))
        radial_grad = torch.tanh(self._masked_stage_diff(frame_pos_mean - inner_e * 0.5, m, unordered=unordered) / 1.0)
        rd_act = torch.tanh(((seq_f[:, :, 2].abs().mean(dim=(-2, -1)) * m).sum(dim=1) / denom_t) / 1.5)

        feats = torch.stack(
            [r_c2, mean_pos, max_peak, late_minus_early, west_east_asym, halo_sym, radial_grad, rd_act],
            dim=-1,
        )
        return feats * has_c2.unsqueeze(-1)

    def extract_aia_feats(
        self,
        aia_seq: torch.Tensor,
        aia_mask: torch.Tensor,
        unordered: bool = False,
    ) -> torch.Tensor:
        aia_seq = aia_seq.float()
        _, _, _, h, w = aia_seq.shape
        m = (aia_mask > 0.5).to(aia_seq.dtype)
        r_aia = m.mean(dim=1)
        has_aia = (r_aia > 1e-6).to(aia_seq.dtype)
        denom_t = m.sum(dim=1).clamp(min=1.0)

        bdi = aia_seq[:, :, 1]
        dim_mag = F.relu(-bdi)
        full_dim_bt = dim_mag.mean(dim=(-2, -1))
        full_dim_mean = (full_dim_bt * m).sum(dim=1) / denom_t

        h1, h2, w1, w2 = h // 4, (3 * h) // 4, w // 4, (3 * w) // 4
        center_dim_mean = (dim_mag[:, :, h1:h2, w1:w2].mean(dim=(-2, -1)) * m).sum(dim=1) / denom_t

        half_w = max(1, w // 2)
        west_dim = (dim_mag[:, :, :, half_w:].mean(dim=(-2, -1)) * m).sum(dim=1) / denom_t
        east_dim = (dim_mag[:, :, :, :half_w].mean(dim=(-2, -1)) * m).sum(dim=1) / denom_t
        west_east_dim = torch.tanh((west_dim - east_dim) / 0.5)

        dim_area_max = (((bdi < -0.6).to(aia_seq.dtype).mean(dim=(-2, -1))) * m).amax(dim=1)
        flare_peak = torch.tanh(((F.relu(bdi[:, :, h1:h2, w1:w2]).amax(dim=(-2, -1)) * m).amax(dim=1)) / 5.0)
        dim_late_minus_early = torch.tanh(self._masked_stage_diff(full_dim_bt, m, unordered=unordered) / 0.5)
        rd_act = torch.tanh(((aia_seq[:, :, 2].abs().mean(dim=(-2, -1)) * m).sum(dim=1) / denom_t) / 1.5)

        feats = torch.stack(
            [r_aia, full_dim_mean, center_dim_mean, west_east_dim, dim_area_max, flare_peak, dim_late_minus_early, rd_act],
            dim=-1,
        )
        return feats * has_aia.unsqueeze(-1)


class OnlineTransitHead(nn.Module):
    """
    第二阶段传播时间预测头：
      - 完全向后兼容 v11 7/6/4 维 DBM 单调对数时间回归头 (mode='F_legacy_dbm_monotonic' / 'E_lean_dbm_ridge')；
      - 同时支持直接挂载纯冻结编码特征 Simple-Ridge (mode='C_simple_ridge')：
        当 use_direct_latent_ridge == 1 时，直接由 [z_C2, z_AIA] (或单源 z) 线性映射预测 ln T，
        零手工运动学拼接，且梯度天然 100% 直通双源编码器。
    """

    def __init__(self, modality: str = "dual", z_dim: int = 64, no_temporal: bool = False) -> None:
        super().__init__()
        self.modality = modality
        self.z_dim = int(z_dim)
        self.no_temporal = bool(no_temporal)
        self._summary_helper = SolarImageSummaryExtractor()
        self._cached_geom: dict[tuple[int, int, torch.device], dict[str, torch.Tensor]] = {}

        self.register_buffer("speed_log_mean", torch.tensor(6.25))
        self.register_buffer("speed_log_std", torch.tensor(0.55))

        c2_proj_dim = self.z_dim + 8
        aia_proj_dim = self.z_dim + 13
        self.register_buffer("c2_invdbm_w", torch.zeros(c2_proj_dim, dtype=torch.float32))
        self.register_buffer("c2_invdbm_b", torch.tensor(-math.log(67.5), dtype=torch.float32))
        self.register_buffer("has_c2_proj", torch.tensor(0, dtype=torch.uint8))

        self.register_buffer("aia_invdbm_w", torch.zeros(aia_proj_dim, dtype=torch.float32))
        self.register_buffer("aia_invdbm_b", torch.tensor(-math.log(67.5), dtype=torch.float32))
        self.register_buffer("has_aia_proj", torch.tensor(0, dtype=torch.uint8))

        self.in_dim = 7 if modality == "dual" else (4 if modality == "c2_only" else 6)
        self.register_buffer("feat_mean", torch.zeros(self.in_dim))
        self.register_buffer("feat_std", torch.ones(self.in_dim))
        self.register_buffer("base_log_hours", torch.tensor(math.log(67.5)))
        self.reg_linear = nn.Linear(self.in_dim, 1)
        nn.init.zeros_(self.reg_linear.weight)
        nn.init.zeros_(self.reg_linear.bias)

        # 可选直接冻结编码向量 Simple-Ridge 缓冲区（默认 0 以保持与 v11 state_dict 严格兼容）
        lat_dim = self.z_dim * 2 if modality == "dual" else self.z_dim
        self.register_buffer("use_direct_latent_ridge", torch.tensor(0, dtype=torch.uint8))
        self.register_buffer("direct_latent_w", torch.zeros(lat_dim, dtype=torch.float32))
        self.register_buffer("direct_latent_b", torch.tensor(math.log(67.5), dtype=torch.float32))

    def _get_geom_cache(self, h: int, w: int, device: torch.device) -> dict[str, torch.Tensor]:
        key = (h, w, device)
        if key not in self._cached_geom:
            yy = torch.linspace(-0.5, 0.5, steps=h, device=device, dtype=torch.float32)
            xx = torch.linspace(-0.5, 0.5, steps=w, device=device, dtype=torch.float32)
            gy, gx = torch.meshgrid(yy, xx, indexing="ij")
            rr = torch.sqrt(gx * gx + gy * gy)
            ang = (torch.rad2deg(torch.atan2(gy, gx)) + 360.0) % 360.0

            ann = (rr >= 0.195) & (rr <= 0.485)
            r_rsun = (2.1 + (rr - 0.195) / (0.485 - 0.195) * 3.9).clamp(2.0, 6.2)
            sector_masks, sector_r = [], []
            for s in range(12):
                sm = ann & (ang >= s * 30.0) & (ang < (s + 1) * 30.0)
                sector_masks.append(sm)
                sector_r.append(r_rsun[sm])

            x_disk = (gx / 0.385).clamp(-1.2, 1.2)
            y_disk = (gy / 0.385).clamp(-1.2, 1.2)
            on_disk = (x_disk * x_disk + y_disk * y_disk) <= 1.02

            self._cached_geom[key] = {
                "in_m": (rr >= 0.195) & (rr < 0.290),
                "mid_m": (rr >= 0.290) & (rr < 0.385),
                "out_m": (rr >= 0.385) & (rr <= 0.485),
                "sector_masks": sector_masks,
                "sector_r": sector_r,
                "x_disk": x_disk,
                "y_disk": y_disk,
                "on_disk": on_disk.float(),
            }
        return self._cached_geom[key]

    @staticmethod
    def solve_dbm_hours(v0_kms: torch.Tensor, gamma_1e7: float = 0.20, w_sw: float = 400.0) -> torch.Tensor:
        dist_km = 1.461e8
        g = gamma_1e7 * 1e-7
        dv = v0_kms - w_sw
        abs_dv = dv.abs()
        sgn = torch.where(dv >= 0.0, torch.ones_like(dv), -torch.ones_like(dv))
        lo = torch.full_like(v0_kms, 14.0)
        hi = torch.full_like(v0_kms, 140.0)
        for _ in range(14):
            mid_h = 0.5 * (lo + hi)
            t_sec = mid_h * 3600.0
            drag_term = torch.where(
                abs_dv > 1.0,
                sgn * torch.log1p((g * abs_dv * t_sec).clamp(min=0.0)) / g,
                dv * t_sec,
            )
            s_km = w_sw * t_sec + drag_term
            lo = torch.where(s_km < dist_km, mid_h, lo)
            hi = torch.where(s_km >= dist_km, mid_h, hi)
        return 0.5 * (lo + hi)

    @staticmethod
    def _masked_1d_slope(y_bt: torch.Tensor, m_bt: torch.Tensor) -> torch.Tensor:
        t = y_bt.size(1)
        tau = torch.linspace(0.0, 4.0, steps=t, device=y_bt.device, dtype=y_bt.dtype).unsqueeze(0)
        denom = m_bt.sum(dim=1, keepdim=True).clamp(min=1.0)
        t_bar = (tau * m_bt).sum(dim=1, keepdim=True) / denom
        y_bar = (y_bt * m_bt).sum(dim=1, keepdim=True) / denom
        dt = (tau - t_bar) * m_bt
        slope = (dt * (y_bt - y_bar)).sum(dim=1) / (dt * dt).sum(dim=1).clamp(min=0.15)
        return slope * (m_bt.sum(dim=1) >= 3.0).to(y_bt.dtype)

    def _extract_c2_outer_kinematics(
        self,
        c2_seq: torch.Tensor,
        c2_mask: torch.Tensor,
        unordered: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, _, h, w = c2_seq.shape
        seq_f = c2_seq.float()
        m = (c2_mask > 0.5).to(seq_f.dtype)
        denom = m.sum(dim=1).clamp(min=1.0)
        has_c2 = (m.sum(dim=1) > 0.5).to(seq_f.dtype)
        bdi_raw = seq_f[:, :, 1]
        sig = F.relu(bdi_raw)
        rdi_signed = seq_f[:, :, 2]

        geom = self._get_geom_cache(h, w, seq_f.device)
        ann = geom["in_m"] | geom["mid_m"] | geom["out_m"]
        p95_in = torch.quantile(sig[:, :, geom["in_m"]], 0.95, dim=-1) * m
        p90_out = torch.quantile(sig[:, :, geom["out_m"]], 0.90, dim=-1) * m
        p95_out = torch.quantile(sig[:, :, geom["out_m"]], 0.95, dim=-1) * m
        rdi_out_abs = torch.quantile(rdi_signed[:, :, geom["out_m"]].abs(), 0.90, dim=-1) * m

        tau_hr = torch.linspace(-0.4, 4.0, steps=t, device=seq_f.device, dtype=seq_f.dtype).unsqueeze(0)
        rdi_p95_mean = (torch.quantile(rdi_signed[:, :, ann], 0.95, dim=-1) * m).sum(dim=1) / denom
        bdi_p95_mean = (torch.quantile(bdi_raw[:, :, ann], 0.95, dim=-1) * m).sum(dim=1) / denom

        if unordered:
            j_t_outer = torch.full((b,), 2.5, device=seq_f.device, dtype=seq_f.dtype)
            j_t_peak = torch.full((b,), 2.0, device=seq_f.device, dtype=seq_f.dtype)
            j_rdi_rate = torch.zeros((b,), device=seq_f.device, dtype=seq_f.dtype)
        else:
            hit_out = (p90_out > 0.78) & (m > 0.5) & (tau_hr >= -0.05)
            j_t_outer = torch.where(hit_out, tau_hr, torch.full_like(tau_hr, 4.5)).amin(dim=1).clamp(0.0, 4.5)
            tau_valid = torch.where(m > 0.5, tau_hr.expand(b, t), torch.full((b, t), -10.0, device=seq_f.device, dtype=seq_f.dtype))
            prev_tau_all = torch.cat([torch.full((b, 1), -10.0, device=seq_f.device, dtype=seq_f.dtype), tau_valid[:, :-1]], dim=1)
            last_tau_before = torch.cummax(prev_tau_all, dim=1).values
            dt_prev = (tau_hr - last_tau_before).clamp(0.15, 2.0)
            valid_rate_m = ((m > 0.5) & (last_tau_before > -5.0)).to(seq_f.dtype)
            j_rdi_rate = ((rdi_out_abs / dt_prev) * valid_rate_m).sum(dim=1) / valid_rate_m.sum(dim=1).clamp(min=1.0)

        sec_energies, sec_bt_list, sec_r_fronts = [], [], []
        t_rise = t if unordered else min(t, 10)
        for sm, sr in zip(geom["sector_masks"], geom["sector_r"]):
            vals = sig[:, :, sm]
            sec_bt = vals.mean(dim=-1) * m
            sec_bt_list.append(sec_bt)
            sec_energies.append(sec_bt.sum(dim=1) / denom)
            wt = F.relu(vals[:, :t_rise] - 0.35).pow(2)
            wt_sum = wt.sum(dim=-1)
            r_front_s = torch.where(
                wt_sum > 1e-3,
                (wt * sr.view(1, 1, -1)).sum(dim=-1) / wt_sum.clamp(min=1e-4),
                torch.full((b, t_rise), 2.15, device=seq_f.device, dtype=seq_f.dtype),
            )
            sec_r_fronts.append(r_front_s)

        sec_e_mat = torch.stack(sec_energies, dim=-1)
        sec_bt_mat = torch.stack(sec_bt_list, dim=-1)
        sec_r_mat = torch.stack(sec_r_fronts, dim=-1)
        dom_idx = torch.argmax(sec_e_mat, dim=-1)
        b_idx = torch.arange(b, device=seq_f.device)
        active_sec_frac = (sec_e_mat > 0.22).to(seq_f.dtype).mean(dim=-1)

        if not unordered:
            dom_bt = sec_bt_mat[b_idx, :, dom_idx]
            peak_step = torch.argmax(torch.where(m > 0.5, dom_bt, torch.full_like(dom_bt, -1e4)), dim=1)
            j_t_peak = tau_hr[0, peak_step].clamp(0.0, 4.0)
            m_rise = m[:, :t_rise]
            slope_early_dom = self._masked_1d_slope(sec_r_mat[b_idx, :, dom_idx], m_rise).clamp(0.0, 14.0)
            slope_early_halo = self._masked_1d_slope(torch.quantile(sec_r_mat, 0.85, dim=-1), m_rise).clamp(0.0, 14.0)
        else:
            slope_early_dom = torch.zeros((b,), device=seq_f.device, dtype=seq_f.dtype)
            slope_early_halo = torch.zeros((b,), device=seq_f.device, dtype=seq_f.dtype)

        def _win_mean(arr: torch.Tensor, s0: int, s1: int) -> torch.Tensor:
            if unordered:
                return (arr * m).sum(dim=1) / denom
            s0c, s1c = min(s0, t - 1), min(max(s0 + 1, s1), t)
            mw = m[:, s0c:s1c]
            return (arr[:, s0c:s1c] * mw).sum(dim=1) / mw.sum(dim=1).clamp(min=1.0)

        out_early = torch.tanh(_win_mean(p95_out, 2, 8) / 1.8)
        early_out_in_ratio = torch.tanh(_win_mean(p95_out, 2, 7) / (_win_mean(p95_in, 2, 7) + 0.25))
        j_t_outer_norm = (j_t_outer / 4.5).clamp(0.0, 1.0)
        j_t_peak_norm = (j_t_peak / 4.0).clamp(0.0, 1.0)

        v_img_kms = (
            200.0
            + 330.0 * F.relu(rdi_p95_mean)
            + 120.0 * slope_early_dom
            + 260.0 * (1.0 - j_t_outer_norm)
            + 180.0 * active_sec_frac
            + 75.0 * torch.tanh(j_rdi_rate / 2.5)
        ).clamp(220.0, 2600.0)

        feats = torch.stack(
            [
                torch.tanh(rdi_p95_mean / 2.0),
                j_t_outer_norm,
                j_t_peak_norm,
                torch.tanh(j_rdi_rate / 3.0),
                active_sec_frac,
                torch.tanh(bdi_p95_mean / 2.5),
                torch.tanh(slope_early_dom / 3.5),
                torch.tanh(slope_early_halo / 3.5),
                out_early,
                early_out_in_ratio,
            ],
            dim=-1,
        )
        return feats * has_c2.unsqueeze(-1), v_img_kms * has_c2 + 450.0 * (1.0 - has_c2)

    def _extract_aia_source_geom(
        self,
        aia_seq: torch.Tensor,
        aia_mask: torch.Tensor,
        unordered: bool = False,
    ) -> dict[str, torch.Tensor]:
        b, t, _, h, w = aia_seq.shape
        seq_f = aia_seq.float()
        m = (aia_mask > 0.5).to(seq_f.dtype)
        denom = m.sum(dim=1).clamp(min=1.0)
        has_aia = (m.sum(dim=1) > 0.5).to(seq_f.dtype)
        bdi = seq_f[:, :, 1]
        rdi_abs = seq_f[:, :, 2].abs()

        geom = self._get_geom_cache(h, w, seq_f.device)
        on_d = geom["on_disk"].view(1, 1, h, w)
        on_d_bool = geom["on_disk"] > 0.5

        act_map = (rdi_abs + 0.45 * F.relu(-bdi - 0.35) + 0.35 * F.relu(bdi - 0.80)) * on_d
        spatial_w = (act_map * m.view(b, t, 1, 1)).sum(dim=1) / denom.view(b, 1, 1)
        p98_sp = torch.quantile(spatial_w[:, on_d_bool], 0.98, dim=-1).view(b, 1, 1)
        hot_w = F.relu(spatial_w - p98_sp) * geom["on_disk"].unsqueeze(0)
        w_tot = hot_w.sum(dim=(-2, -1))
        has_sig = (w_tot > 1e-4).to(seq_f.dtype)
        w_tot_safe = w_tot.clamp(min=1e-4)

        x_src = ((hot_w * geom["x_disk"].unsqueeze(0)).sum(dim=(-2, -1)) / w_tot_safe).clamp(-1.0, 1.0)
        y_src = ((hot_w * geom["y_disk"].unsqueeze(0)).sum(dim=(-2, -1)) / w_tot_safe).clamp(-1.0, 1.0)
        rho2 = (x_src * x_src + y_src * y_src).clamp(0.0, 0.95)
        cos_theta = has_aia * (has_sig * torch.sqrt(1.0 - rho2) + (1.0 - has_sig) * 0.70) + (1.0 - has_aia) * 0.70
        x_src = x_src * has_sig * has_aia

        rdi_disk = rdi_abs[:, :, on_d_bool]
        bdi_disk = bdi[:, :, on_d_bool]
        rd_abs_p95 = ((torch.quantile(rdi_disk, 0.95, dim=-1) * m).sum(dim=1) / denom) * has_aia
        dim_p05 = ((torch.quantile(bdi_disk, 0.05, dim=-1) * m).sum(dim=1) / denom) * has_aia
        dim_area_mean = (((bdi_disk < -0.60).to(seq_f.dtype).mean(dim=-1) * m).sum(dim=1) / denom) * has_aia

        if unordered:
            rd_p98_bt = torch.quantile(rdi_disk, 0.98, dim=-1)
            early_wave_p98 = ((rd_p98_bt * m).sum(dim=1) / denom) * has_aia
        else:
            tau_hr = torch.linspace(-0.4, 4.0, steps=t, device=seq_f.device, dtype=seq_f.dtype).unsqueeze(0)
            m_early = m * ((tau_hr >= -0.25) & (tau_hr <= 1.55)).to(seq_f.dtype)
            rd_p98_bt = torch.quantile(rdi_disk, 0.98, dim=-1)
            early_val = (rd_p98_bt * m_early).sum(dim=1) / m_early.sum(dim=1).clamp(min=1.0)
            full_val = (rd_p98_bt * m).sum(dim=1) / denom
            early_wave_p98 = torch.where(m_early.sum(dim=1) > 0.5, early_val, full_val) * has_aia

        return {
            "x_src": x_src,
            "cos_theta": cos_theta,
            "early_wave": torch.tanh(early_wave_p98 / 1.8),
            "rd_abs_p95": torch.tanh(rd_abs_p95 / 1.2),
            "dim_p05": torch.tanh(dim_p05 / 1.2),
            "dim_area": torch.tanh(dim_area_mean / 0.05),
        }

    def _extract_c2_mass_proxy(self, c2_seq: torch.Tensor, c2_mask: torch.Tensor) -> torch.Tensor:
        seq_f = c2_seq.float()
        _, _, _, h, w = seq_f.shape
        m = (c2_mask > 0.5).to(seq_f.dtype)
        denom = m.sum(dim=1).clamp(min=1.0)
        has_c2 = (m.sum(dim=1) > 0.5).to(seq_f.dtype)
        bdi_pos = F.relu(seq_f[:, :, 1])
        geom = self._get_geom_cache(h, w, seq_f.device)
        ann = geom["in_m"] | geom["mid_m"] | geom["out_m"]
        m_ann = (bdi_pos[:, :, ann].mean(dim=-1) * m).sum(dim=1) / denom
        m_out = (bdi_pos[:, :, geom["out_m"]].mean(dim=-1) * m).sum(dim=1) / denom
        return torch.stack(
            [torch.log1p(m_ann.clamp(min=0.0) * 10.0), torch.log1p(m_out.clamp(min=0.0) * 10.0)], dim=-1
        ) * has_c2.unsqueeze(-1)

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
            f_c2_kin, v_img_kms = self._extract_c2_outer_kinematics(c2_seq, c2_mask, unordered=self.no_temporal)
            c2_ms = self._extract_c2_mass_proxy(c2_seq, c2_mask)
            if z_c2 is not None:
                f_c2_inv = torch.stack(
                    [f_c2_kin[:, 1], f_c2_kin[:, 2], f_c2_kin[:, 4], f_c2_kin[:, 5], f_c2_kin[:, 6], f_c2_kin[:, 9]],
                    dim=-1,
                ).float()
                zc_in = z_c2.detach().float() if detach_latents else z_c2.float()
                x_c2 = torch.cat([zc_in, f_c2_inv, c2_ms.float()], dim=-1)  # 72-d

        f_aia_base = aia_g = x_aia = None
        if self.modality in ("dual", "aia_only"):
            f_aia_base = self._summary_helper.extract_aia_feats(aia_seq, aia_mask, unordered=self.no_temporal)
            aia_g = self._extract_aia_source_geom(aia_seq, aia_mask, unordered=self.no_temporal)
            if z_aia is not None:
                ag_6d = torch.stack(
                    [
                        aia_g["x_src"],
                        aia_g["cos_theta"],
                        aia_g["early_wave"],
                        aia_g["rd_abs_p95"],
                        aia_g["dim_p05"],
                        aia_g["dim_area"],
                    ],
                    dim=-1,
                ).float()
                za_in = z_aia.detach().float() if detach_latents else z_aia.float()
                x_aia = torch.cat([za_in, ag_6d, f_aia_base[:, 1:].float()], dim=-1)  # 77-d

        return {
            "has_c2": has_c2,
            "has_aia": has_aia,
            "f_c2_kin": f_c2_kin,
            "c2_ms": c2_ms,
            "v_img_kms": v_img_kms,
            "f_aia_base": f_aia_base,
            "aia_g": aia_g,
            "x_c2": x_c2,
            "x_aia": x_aia,
        }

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
        pack = (
            precomputed_pack
            if precomputed_pack is not None
            else self.extract_raw_kin_inputs(
                c2_seq, c2_mask, aia_seq, aia_mask, z_c2, z_aia, detach_latents=detach_latents
            )
        )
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
            return torch.stack(
                [u_aia, aia_g["early_wave"], aia_g["rd_abs_p95"], torch.tanh(f_aia_base[:, 1] / 0.8), f_aia_base[:, 7], aia_g["cos_theta"]],
                dim=-1,
            )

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
        return torch.stack(
            [
                u_c2,
                u_aia,
                1.0 - f_c2_kin[:, 1],
                aia_g["early_wave"] * has_aia,
                torch.tanh(f_aia_base[:, 1] / 0.8) * has_aia,
                f_aia_base[:, 7] * has_aia,
                aia_g["cos_theta"],
            ],
            dim=-1,
        )

    def predict_log_transit_from_latents_only(
        self,
        z_c2: torch.Tensor | None,
        z_aia: torch.Tensor | None,
        has_aia: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        提取最终锁定第二阶段回归器中“双源冻结编码器 -> ln T”的可微线性有效通路，
        供时间 IG（图 5b）与空间 IG（图 6）统一计算：
          - 若锁定 Simple-Ridge (use_direct_latent_ridge == 1)：即为完整线性回归输出；
          - 若锁定 DBM/物理回归：即为 (z_C2 -> u_C2 -> ln T) + (z_AIA -> u_AIA -> ln T) 正式回归器路径。
        """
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
            out = (
                out
                + (z_c2.float() * c2_eff.unsqueeze(0)).sum(dim=-1)
                + ha * (z_aia.float() * aia_eff.unsqueeze(0)).sum(dim=-1)
                + (1.0 - ha) * (z_c2.float() * c2_missing_eff.unsqueeze(0)).sum(dim=-1)
            )
            return out
        if self.modality == "c2_only":
            assert z_c2 is not None
            c2_eff = self.c2_invdbm_w[: self.z_dim].float() * (reg_w[0] / f_std[0])
            return out + (z_c2.float() * c2_eff.unsqueeze(0)).sum(dim=-1)
        assert z_aia is not None
        aia_eff = self.aia_invdbm_w[: self.z_dim].float() * (reg_w[0] / f_std[0])
        return out + (z_aia.float() * aia_eff.unsqueeze(0)).sum(dim=-1)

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
            has_aia = (aia_mask.sum(dim=1) > 0.5).float()
            log_t = self.predict_log_transit_from_latents_only(z_c2, z_aia, has_aia=has_aia)
            return torch.exp(log_t.clamp(2.4, 5.2)).clamp(15.0, 130.0)

        raw_f = self.build_feature_vector(c2_seq, c2_mask, aia_seq, aia_mask, z_c2, z_aia)
        norm_f = ((raw_f - self.feat_mean.float()) / self.feat_std.float().clamp(min=1e-4)).clamp(-8.0, 8.0)
        log_t = self.base_log_hours.float() + self.reg_linear(norm_f.to(self.reg_linear.weight.dtype)).squeeze(-1).float()
        return torch.exp(log_t.clamp(2.4, 5.2)).clamp(15.0, 130.0)


class CoroEvoCast(nn.Module):
    """SDO/AIA 193 Å + SOHO/LASCO C2 轻量双源预报模型。"""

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
            self.c2_aux_head: nn.Module | None = nn.Sequential(
                nn.Linear(z_dim, 32),
                nn.GELU(),
                nn.Linear(32, 2),
            )
        else:
            self.c2_spatial = None
            self.c2_temporal = None
            self.c2_aux_head = None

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
            self.aia_spatial = None
            self.aia_temporal = None
            self.aia_order_head = None

        self.fusion: GatedLateFusion | None = GatedLateFusion(z_dim=z_dim) if modality == "dual" else None
        self.cls_head = nn.Sequential(
            nn.Linear(z_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )
        self.register_buffer("missing_aia_logit_scale", torch.tensor(1.0))
        self.register_buffer("missing_aia_logit_shift", torch.tensor(0.0))
        self.register_buffer("has_trained_c2_aux", torch.tensor(0, dtype=torch.uint8))

        if modality == "dual":
            self._missing_aia_phys: SolarImageSummaryExtractor | None = SolarImageSummaryExtractor()
            self.c2_missing_aia_head: nn.Module | None = nn.Sequential(
                nn.LayerNorm(z_dim + 10),
                nn.Linear(z_dim + 10, 24),
                nn.GELU(),
                nn.Linear(24, 1),
            )
            self.aia_disk_head: nn.Module | None = nn.Sequential(nn.Dropout(dropout), nn.Linear(z_dim, 1))
        else:
            self._missing_aia_phys = None
            self.c2_missing_aia_head = None
            self.aia_disk_head = None

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            self.c2_dbm_aux_head: nn.Module | None = (
                nn.Sequential(nn.Linear(z_dim, 24), nn.GELU(), nn.Linear(24, 1))
                if modality in ("dual", "c2_only")
                else None
            )
            self.aia_phys_aux_head: nn.Module | None = (
                nn.Sequential(nn.Linear(z_dim, 24), nn.GELU(), nn.Linear(24, 7))
                if (modality in ("dual", "aia_only") and aia_aux_mode != "none")
                else None
            )
            self.transit_head: OnlineTransitHead | None = (
                OnlineTransitHead(modality=modality, z_dim=z_dim, no_temporal=(temporal_arch == "mean_pool"))
                if self.enable_transit_forecast
                else None
            )

    def encode_c2(self, c2_seq: torch.Tensor, c2_mask: torch.Tensor) -> torch.Tensor:
        """编码 23 步 LASCO C2 序列（公平保留完整 3 通道，绝不抹零 RDI）。"""
        assert self.c2_spatial is not None and self.c2_temporal is not None
        return self.c2_temporal(self.c2_spatial(c2_seq, c2_mask), c2_mask)

    def encode_aia(self, aia_seq: torch.Tensor, aia_mask: torch.Tensor) -> torch.Tensor:
        """编码 23 步 AIA 193 Å 序列（公平保留完整 3 通道，绝不抹零 RDI）。"""
        assert self.aia_spatial is not None and self.aia_temporal is not None
        return self.aia_temporal(self.aia_spatial(aia_seq, aia_mask), aia_mask)

    def predict_c2_kinematics(self, z_c2: torch.Tensor) -> torch.Tensor:
        assert self.c2_aux_head is not None
        return self.c2_aux_head(z_c2)

    def remove_auxiliary_heads_for_inference(self) -> None:
        self.aia_order_head = None
        self.c2_dbm_aux_head = None
        self.aia_phys_aux_head = None

    def classify_from_latents(
        self,
        z_c2: torch.Tensor | None,
        z_aia: torch.Tensor | None,
        c2_mask: torch.Tensor,
        aia_mask: torch.Tensor,
        c2_seq: torch.Tensor | None = None,
        return_details: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """
        统一的分类推理与 IG 归因路径（与 forward()['logits'] 共享 100% 相同的代码实现）：
          - 正常输入与局部缺帧时走门控融合 + aia_disk_head；
          - 当 AIA 整源缺失 (r_aia <= 1e-6) 且处于推理态时走 c2_missing_aia_head 备用分支；
          - 推理态备用分支已移除旧版的 3 处 .detach()，因此分类数值保持 0.0 变化，
            同时 C2 输入梯度完整保留、可微反传！
        """
        dtype_ref = (
            z_c2.dtype
            if z_c2 is not None
            else (z_aia.dtype if z_aia is not None else torch.float32)
        )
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
            if self.training:
                main_logits = cor_logits
            else:
                has_aia_1d_m = (r_aia > 1e-6).to(cor_logits.dtype)
                main_logits = torch.where(has_aia_1d_m > 0.5, 0.50 * cor_logits + 0.50 * disk_logits, cor_logits)
        else:
            main_logits = cor_logits

        need_fallback = (
            not self.training
            and self.modality == "dual"
            and z_c2 is not None
            and self.c2_missing_aia_head is not None
            and self._missing_aia_phys is not None
            and bool(torch.any(r_aia <= 1e-6))
        )
        if need_fallback:
            assert z_c2 is not None and self.c2_missing_aia_head is not None and self._missing_aia_phys is not None
            has_trained_kin = bool(self.has_trained_c2_aux.item()) and (self.c2_aux_head is not None)
            c2_kin_2d = (
                self.predict_c2_kinematics(z_c2).to(z_c2.dtype)
                if has_trained_kin
                else z_c2.new_zeros((z_c2.size(0), 2))
            )
            if c2_seq is not None and self.use_stage1_handcrafted_8d:
                # 关键修复：推理态不在此处 .detach()，保留 C2 图像 -> f_c2_8d / z_c2 的完整梯度通路
                f_c2_8d = self._missing_aia_phys.extract_c2_feats(
                    c2_seq,
                    c2_mask,
                    fast_pool=True,
                    unordered=(self.temporal_arch == "mean_pool"),
                ).to(z_c2.dtype)
            else:
                f_c2_8d = z_c2.new_zeros((z_c2.size(0), 8))
            fb_in = torch.cat([z_c2, f_c2_8d, c2_kin_2d], dim=-1)
            fb_raw = self.c2_missing_aia_head(fb_in).squeeze(-1)
            fb_aligned = fb_raw * self.missing_aia_logit_scale.to(fb_raw.dtype) + self.missing_aia_logit_shift.to(
                fb_raw.dtype
            )
            has_aia_1d = (r_aia > 1e-6).to(main_logits.dtype)
            logits = has_aia_1d * main_logits + (1.0 - has_aia_1d) * fb_aligned
        else:
            logits = main_logits

        if return_details:
            return logits, gate, z_fused, disk_logits
        return logits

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

        logits, gate, z_fused, disk_logits = self.classify_from_latents(
            z_c2, z_aia, c2_mask, aia_mask, c2_seq=c2_seq, return_details=True
        )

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
                    # 对等排列不变日面活动幅度监督：对 unordered=True 屏蔽 dim_late_minus_early，保证 4 组完全对等且排列不变
                    is_unord_aux = (self.aia_aux_mode == "unordered_disk_amp") or (self.temporal_arch == "mean_pool")
                    fa = self.transit_head._summary_helper.extract_aia_feats(
                        aia_seq, aia_mask, unordered=is_unord_aux
                    )
                    out["aia_phys_aux_target"] = torch.stack(
                        [
                            torch.tanh(fa[:, 1] / 0.35),
                            torch.tanh(fa[:, 2] / 0.45),
                            fa[:, 3],
                            torch.tanh(fa[:, 4] / 0.15),
                            fa[:, 5],
                            fa[:, 6],
                            fa[:, 7],
                        ],
                        dim=-1,
                    ).to(z_aia.dtype)
            if self.aia_order_head is not None and z_aia is not None:
                z_ord = z_aia.clone()
                if aia_order_label is not None and aia_rev_seq is not None:
                    rev_mask = aia_order_label < 0.5
                    if aia_order_valid is not None:
                        rev_mask = rev_mask & (aia_order_valid > 0.5)
                    if torch.any(rev_mask):
                        z_ord[rev_mask] = self.encode_aia(aia_rev_seq[rev_mask], aia_mask[rev_mask]).to(z_ord.dtype)
                out["aia_order_logit"] = self.aia_order_head(z_ord).squeeze(-1)

        return out
