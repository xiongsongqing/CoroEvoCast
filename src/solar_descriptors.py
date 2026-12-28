# -*- coding: utf-8 -*-
"""
Causally masked solar-disk EUV and white-light coronagraph geometric descriptors
(src/solar_descriptors.py).

All descriptors operate strictly over currently unmasked frames (mask > 0.5),
guaranteeing zero future-frame leakage under arbitrary post-eruption cutoff windows
and exact permutation invariance when `unordered=True`.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_solar_fov_geometry(h: int, w: int, device: torch.device) -> dict[str, torch.Tensor]:
    """Precompute normalized coronagraph annulus sectors (2.2-6.0 R_sun) and on-disk masks."""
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

    return {
        "in_m": (rr >= 0.195) & (rr < 0.290),
        "mid_m": (rr >= 0.290) & (rr < 0.385),
        "out_m": (rr >= 0.385) & (rr <= 0.485),
        "sector_masks": sector_masks,
        "sector_r": sector_r,
        "x_disk": x_disk,
        "y_disk": y_disk,
        "on_disk": on_disk.float(),
    }


def masked_temporal_slope(y_bt: torch.Tensor, m_bt: torch.Tensor) -> torch.Tensor:
    """Compute masked linear temporal slope across valid steps."""
    t = y_bt.size(1)
    tau = torch.linspace(0.0, 4.0, steps=t, device=y_bt.device, dtype=y_bt.dtype).unsqueeze(0)
    denom = m_bt.sum(dim=1, keepdim=True).clamp(min=1.0)
    t_bar = (tau * m_bt).sum(dim=1, keepdim=True) / denom
    y_bar = (y_bt * m_bt).sum(dim=1, keepdim=True) / denom
    dt = (tau - t_bar) * m_bt
    slope = (dt * (y_bt - y_bar)).sum(dim=1) / (dt * dt).sum(dim=1).clamp(min=0.15)
    return slope * (m_bt.sum(dim=1) >= 3.0).to(y_bt.dtype)


class SolarImageSummaryExtractor(nn.Module):
    """Extract low-dimensional summary descriptors from masked C2 and AIA tensors."""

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


def extract_coronagraph_ring_kinematics(
    c2_seq: torch.Tensor,
    c2_mask: torch.Tensor,
    geom: dict[str, torch.Tensor],
    unordered: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute outer-ring crossing and radial progression summary descriptors from LASCO C2."""
    b, t, _, _, _ = c2_seq.shape
    seq_f = c2_seq.float()
    m = (c2_mask > 0.5).to(seq_f.dtype)
    denom = m.sum(dim=1).clamp(min=1.0)
    has_c2 = (m.sum(dim=1) > 0.5).to(seq_f.dtype)
    bdi_raw = seq_f[:, :, 1]
    sig = F.relu(bdi_raw)
    rdi_signed = seq_f[:, :, 2]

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
        slope_early_dom = masked_temporal_slope(sec_r_mat[b_idx, :, dom_idx], m_rise).clamp(0.0, 14.0)
        slope_early_halo = masked_temporal_slope(torch.quantile(sec_r_mat, 0.85, dim=-1), m_rise).clamp(0.0, 14.0)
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


def extract_coronagraph_brightness_proxy(
    c2_seq: torch.Tensor,
    c2_mask: torch.Tensor,
    geom: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Compute integrated positive base-difference brightness across inner/outer C2 annuli."""
    seq_f = c2_seq.float()
    m = (c2_mask > 0.5).to(seq_f.dtype)
    denom = m.sum(dim=1).clamp(min=1.0)
    has_c2 = (m.sum(dim=1) > 0.5).to(seq_f.dtype)
    bdi_pos = F.relu(seq_f[:, :, 1])
    ann = geom["in_m"] | geom["mid_m"] | geom["out_m"]
    m_ann = (bdi_pos[:, :, ann].mean(dim=-1) * m).sum(dim=1) / denom
    m_out = (bdi_pos[:, :, geom["out_m"]].mean(dim=-1) * m).sum(dim=1) / denom
    return torch.stack(
        [torch.log1p(m_ann.clamp(min=0.0) * 10.0), torch.log1p(m_out.clamp(min=0.0) * 10.0)], dim=-1
    ) * has_c2.unsqueeze(-1)


def extract_euv_disk_geometry(
    aia_seq: torch.Tensor,
    aia_mask: torch.Tensor,
    geom: dict[str, torch.Tensor],
    unordered: bool = False,
) -> dict[str, torch.Tensor]:
    """Compute on-disk flare/dimming activity centroid (cos theta) and early disturbance amplitude."""
    b, t, _, h, w = aia_seq.shape
    seq_f = aia_seq.float()
    m = (aia_mask > 0.5).to(seq_f.dtype)
    denom = m.sum(dim=1).clamp(min=1.0)
    has_aia = (m.sum(dim=1) > 0.5).to(seq_f.dtype)
    bdi = seq_f[:, :, 1]
    rdi_abs = seq_f[:, :, 2].abs()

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
