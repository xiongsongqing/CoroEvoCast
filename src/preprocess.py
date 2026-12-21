# -*- coding: utf-8 -*-
"""
太阳物理图像预处理与无泄漏统计特征提取 (preprocess.py)
核心物理处理：
  1. LASCO C2（统一 NRL Level 0.5 DN/s，已在落盘阶段完成 EXPTIME 归一化与 -CROTA2 北极扶正）：
     - 3×3 中值滤波消除高能质子雪花噪点 + 有效日冕环带掩码（屏蔽中心遮挡盘与四角文字盲区）
     - 以爆发前 [-48m, -24m) 安静底图统一锁定该事件全局对数定标基准，防止安静帧底噪被逐帧放大
     - 统一输出 3 通道：[ch0: 标准化 logI, ch1: 对数背景差分 BDI, ch2: 时间步归一化相邻运行差分 RDI]
  2. AIA 193 Å（JSOC 定标产品：57,155 有效步 [99.74%] 来自 aia.synoptic，149 有效步 [0.26%] 来自 aia.lev1_euv_12s 补缺；QUALITY == 0，DN/s 曝光归一化）：
     - 基于真实视半径 r_sun_px 与日心纬度 B0 执行 Snodgrass (1983) 太阳差动自转反投影回 t0
     - 以 t0 - 60m 安静日面图统一锁定该事件全局定标基准
     - 统一输出 3 通道：[ch0: 标准化 logI, ch1: 对数基比暗化图 BaseRatio, ch2: 时间步归一化相邻对数差分 RunningDiff]
  3. 自动图像物理统计特征提取：
     - 纯粹从 23 步图像张量提取外冕膨胀速率、方位对称度、日面中心/西侧暗化面积与耀斑增亮，绝不读取事后人工目录参数
     - 自动生成自监督活跃日面判据 aia_is_active_disk（排除宁静背面爆发，供训练期 AIA 正/倒放辅助任务使用）
"""

from __future__ import annotations

from functools import lru_cache
import numpy as np
from scipy.ndimage import map_coordinates, median_filter, zoom


@lru_cache(maxsize=8)
def _cached_coord_grids(size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """缓存指定尺寸的像素网格、归一化半径与方位角（度）。"""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    c = (size - 1) / 2.0
    rr = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / float(size)
    ang = (np.degrees(np.arctan2(yy - c, xx - c)) + 360.0) % 360.0
    return yy, xx, rr, ang


@lru_cache(maxsize=8)
def make_c2_annulus_mask(size: int = 128, r_inner_frac: float = 0.19, r_outer_frac: float = 0.485) -> np.ndarray:
    """生成 LASCO C2 有效日冕环带掩码（屏蔽中心内遮挡盘及外围边角时间戳盲区）。"""
    _, _, rr, _ = _cached_coord_grids(size)
    return ((rr >= r_inner_frac) & (rr <= r_outer_frac)).astype(np.float32)


@lru_cache(maxsize=8)
def _cached_c2_radial_rings(size: int = 128, n_bins: int = 24) -> list[np.ndarray]:
    """预计算 LASCO C2 有效环带内的同心圆环布尔掩码列表，加速径向背景剖面提取。"""
    _, _, rr, _ = _cached_coord_grids(size)
    valid_px = make_c2_annulus_mask(size) > 0.5
    r_edges = np.linspace(0.185, 0.490, n_bins + 1)
    return [valid_px & (rr >= r_edges[i]) & (rr < r_edges[i + 1]) for i in range(n_bins)]


def _compute_radial_median_profile(ref_img: np.ndarray, size: int = 128) -> np.ndarray:
    """仅基于爆发前安静参考帧计算同心圆环中位数径向背景图（消除日冕内亮外暗梯度，绝不逐帧自缩放）。"""
    valid_px = make_c2_annulus_mask(size) > 0.5
    prof = np.zeros_like(ref_img, dtype=np.float32)
    global_med = float(np.median(ref_img[valid_px])) if np.any(valid_px) else 1.0
    for ring in _cached_c2_radial_rings(size):
        prof[ring] = float(np.median(ref_img[ring])) if np.any(ring) else global_med
    return prof


def resize_2d(arr: np.ndarray, out_size: int = 128) -> np.ndarray:
    """双线性重采样至目标正方形分辨率（若为 256->128 整数倍，优先用 2×2 块均值抗混叠降采样，速度提升 8 倍且更平滑）。"""
    h, w = arr.shape
    if h == out_size and w == out_size:
        return arr.astype(np.float32, copy=False)
    if h % out_size == 0 and w % out_size == 0:
        fh, fw = h // out_size, w // out_size
        return arr.astype(np.float32).reshape(out_size, fh, out_size, fw).mean(axis=(1, 3))
    return zoom(arr.astype(np.float32), (out_size / float(h), out_size / float(w)), order=1).astype(np.float32)


def derotate_solar_disk_to_t0(
    img: np.ndarray,
    dt_hours: float,
    r_sun_px: float | None = None,
    b0_deg: float = 0.0,
) -> np.ndarray:
    """
    按 Snodgrass (1983) 太阳差动自转经验公式，将偏离 t0 时刻 dt_hours 小时的 AIA 全日面图
    反投影对齐回 t0 时刻的日面坐标系（消除 4 小时太阳自转造成的边缘伪暗化/伪亮边）。
    """
    if abs(dt_hours) < 1e-3:
        return img.astype(np.float32, copy=False)

    h, w = img.shape
    yy, xx, _, _ = _cached_coord_grids(h)
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    if r_sun_px is None or not np.isfinite(r_sun_px) or r_sun_px <= 10.0:
        r_sun_px = 0.385 * min(h, w)

    x_norm = (xx - cx) / np.float32(r_sun_px)
    y_norm = (yy - cy) / np.float32(r_sun_px)
    rho2 = x_norm * x_norm + y_norm * y_norm
    on_disk = rho2 < 0.995

    src_x = xx.astype(np.float32, copy=True)
    src_y = yy.astype(np.float32, copy=True)

    if np.any(on_disk):
        x_d = x_norm[on_disk]
        y_d = y_norm[on_disk]
        z_d = np.sqrt(np.clip(1.0 - x_d * x_d - y_d * y_d, 1e-7, 1.0))

        b0 = np.float32(np.deg2rad(float(b0_deg)))
        cos_b0, sin_b0 = np.cos(b0), np.sin(b0)
        sin_lat = y_d * cos_b0 + z_d * sin_b0
        lat = np.arcsin(np.clip(sin_lat, -1.0, 1.0))
        cos_lat = np.clip(np.cos(lat), 1e-5, 1.0)
        lon = np.arctan2(x_d, z_d * cos_b0 - y_d * sin_b0)

        # Snodgrass (1983) 会合角速度 (deg/day): 13.38 - 2.30 sin^2(lat) - 1.62 sin^4(lat)
        s2 = np.sin(lat) ** 2
        omega_deg_per_day = 13.38 - 2.30 * s2 - 1.62 * (s2 * s2)
        dlon_rad = np.deg2rad(omega_deg_per_day * np.float32(dt_hours / 24.0))

        lon_t = lon + dlon_rad
        sin_lat_v = np.sin(lat)
        cos_lon_t, sin_lon_t = np.cos(lon_t), np.sin(lon_t)

        x_src_n = cos_lat * sin_lon_t
        y_src_n = sin_lat_v * cos_b0 - cos_lat * cos_lon_t * sin_b0
        z_src_n = sin_lat_v * sin_b0 + cos_lat * cos_lon_t * cos_b0

        vis = z_src_n > 0.0
        sx_d = np.where(vis, cx + x_src_n * r_sun_px, xx[on_disk])
        sy_d = np.where(vis, cy + y_src_n * r_sun_px, yy[on_disk])
        src_x[on_disk] = sx_d.astype(np.float32)
        src_y[on_disk] = sy_d.astype(np.float32)

    out = map_coordinates(img.astype(np.float32), [src_y, src_x], order=1, mode="nearest")
    return out.astype(np.float32)


def build_lasco_23step_tensor(
    frames_256: list[np.ndarray | None],
    rel_mins: list[float | None],
    base_frame_256: np.ndarray | None,
    base_rel_min: float | None,
    img_size: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    构建 23 步 LASCO C2 物理三通道序列（基于爆发前安静帧径向背景剖面定标，彻底释放微弱晕状前缘信号）：
      ch0: 径向去趋势标准化对数强度 (log10(I+1) - B_log_rad(r)) / sigma_detrend（消除日冕陡峭径向梯度且与 ch2 线性同源）
      ch1: 相对于爆发前安静帧的径向归一化相对增亮 BDI（软对数压缩 + 99.7% 孤立质子亮斑截断，绝不逐帧自缩放放大安静底噪）
      ch2: 时间步长归一化的相邻径向相对运行差分 RDI
    返回: (seq [T, 3, H, W] float32, mask [T] uint8, dt_min [T] float32)
    """
    T = len(frames_256)
    seq = np.zeros((T, 3, img_size, img_size), dtype=np.float32)
    mask = np.zeros((T,), dtype=np.uint8)
    dt_arr = np.full((T,), np.nan, dtype=np.float32)
    ann_mask = make_c2_annulus_mask(img_size)
    valid_px = ann_mask > 0.5

    def _clean_lin(raw256: np.ndarray) -> np.ndarray:
        clean256 = np.nan_to_num(raw256.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        # 降采样至目标尺寸后做 3×3 中值滤波消除高能质子雪花孤立亮斑
        arr = resize_2d(clean256, img_size)
        arr = median_filter(arr, size=3)
        return np.clip(arr, 0.0, None) * ann_mask

    lin_frames: list[np.ndarray | None] = [_clean_lin(f) if f is not None else None for f in frames_256]
    log_frames: list[np.ndarray | None] = [
        (np.log10(lf + 1.0) * ann_mask) if lf is not None else None for lf in lin_frames
    ]

    if base_frame_256 is not None:
        ref_lin = _clean_lin(base_frame_256)
        ref_log = np.log10(ref_lin + 1.0) * ann_mask
        ref_t = float(base_rel_min) if (base_rel_min is not None and np.isfinite(base_rel_min)) else -36.0
    else:
        first_idx = next((i for i, lf in enumerate(lin_frames) if lf is not None), None)
        ref_lin = lin_frames[first_idx] if first_idx is not None else None
        ref_log = log_frames[first_idx] if first_idx is not None else None
        ref_t = float(rel_mins[first_idx]) if (first_idx is not None and rel_mins[first_idx] is not None) else -24.0

    # 用爆发前安静参考帧统一锁定该事件的径向背景剖面 B_rad(r)，绝不逐帧自缩放放大安静帧底噪
    if ref_lin is not None and ref_log is not None:
        b_rad_lin = _compute_radial_median_profile(ref_lin, size=img_size)
        floor_lin = max(float(np.percentile(ref_lin[valid_px], 15)), 1.0)
        denom_lin = np.maximum(b_rad_lin, floor_lin)

        b_rad_log = _compute_radial_median_profile(ref_log, size=img_size)
        det_vals = (ref_log - b_rad_log)[valid_px]
        det_med = float(np.median(det_vals))
        sigma_det = max(float(np.median(np.abs(det_vals - det_med))) * 1.4826, 0.035)
    else:
        denom_lin = np.ones((img_size, img_size), dtype=np.float32)
        b_rad_log = np.zeros((img_size, img_size), dtype=np.float32)
        sigma_det = 0.05

    prev_lin = ref_lin
    prev_t = ref_t

    for t in range(T):
        cur_lin = lin_frames[t]
        cur_log = log_frames[t]
        if cur_lin is None or cur_log is None:
            continue
        cur_t = float(rel_mins[t]) if (rel_mins[t] is not None and np.isfinite(rel_mins[t])) else float(-24 + 12 * t)
        mask[t] = 1
        dt_arr[t] = cur_t

        ch0 = np.clip((cur_log - b_rad_log) / sigma_det, -5.0, 5.0) * ann_mask

        if ref_lin is not None:
            rel_ex = (cur_lin - ref_lin) / denom_lin
            # 仅对 >99.7% 残余孤立亮斑做上界保护截断（最小保护上界 0.25，确保安静帧零放大）
            hi_cap = max(float(np.percentile(rel_ex[valid_px], 99.7)) * 1.20, 0.25)
            rel_ex = np.clip(rel_ex, -0.50, hi_cap)
            ch1 = np.sign(rel_ex) * np.log1p(np.abs(rel_ex) / 0.035) * 1.35
            ch1 = np.clip(ch1, -6.0, 6.0) * ann_mask
        else:
            ch1 = np.zeros_like(cur_lin)

        if prev_lin is not None:
            step_factor = max(abs(cur_t - prev_t) / 12.0, 0.5)
            rel_rd = (cur_lin - prev_lin) / (denom_lin * step_factor)
            ch2 = np.sign(rel_rd) * np.log1p(np.abs(rel_rd) / 0.025) * 1.35
            ch2 = np.clip(ch2, -6.0, 6.0) * ann_mask
        else:
            ch2 = np.zeros_like(cur_lin)

        seq[t, 0] = ch0
        seq[t, 1] = ch1
        seq[t, 2] = ch2
        prev_lin = cur_lin
        prev_t = cur_t

    return seq, mask, dt_arr


def build_aia_23step_tensor(
    frames_256: list[np.ndarray | None],
    rel_mins: list[float | None],
    r_sun_256_list: list[float | None],
    b0_deg_list: list[float | None],
    base_frame_256: np.ndarray | None,
    base_rel_min: float | None,
    base_r_sun_256: float | None,
    base_b0_deg: float | None,
    img_size: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    构建 23 步 AIA 193 Å 经太阳差动自转校准后的三通道序列:
      ch0: 事件统一基线定标的对数原始强度 logI
      ch1: 对数基比暗化图 BaseRatio = clip((log10(I+1) - log10(I_{t0-60m}+1)) / 0.15, -6, 6)
      ch2: 时间步长归一化的相邻对数差分 RunningDiff
    返回: (seq [T, 3, H, W] float32, mask [T] uint8, dt_min [T] float32)
    """
    T = len(frames_256)
    seq = np.zeros((T, 3, img_size, img_size), dtype=np.float32)
    mask = np.zeros((T,), dtype=np.uint8)
    dt_arr = np.full((T,), np.nan, dtype=np.float32)
    scale_r = float(img_size) / 256.0
    _, _, rr, _ = _cached_coord_grids(img_size)
    disk_roi = rr <= 0.46

    def _prep_derot_log(raw256: np.ndarray, dt_m: float, r256: float | None, b0: float | None) -> np.ndarray:
        clean = np.clip(np.nan_to_num(raw256.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
        arr = resize_2d(clean, img_size)
        r_px = (float(r256) * scale_r) if (r256 is not None and np.isfinite(r256) and r256 > 20.0) else None
        b0_v = float(b0) if (b0 is not None and np.isfinite(b0)) else 0.0
        derot = derotate_solar_disk_to_t0(arr, dt_hours=dt_m / 60.0, r_sun_px=r_px, b0_deg=b0_v)
        return np.log10(np.clip(derot, 0.0, None) + 1.0)

    log_frames: list[np.ndarray | None] = []
    for t in range(T):
        if frames_256[t] is None:
            log_frames.append(None)
        else:
            dm = float(rel_mins[t]) if (rel_mins[t] is not None and np.isfinite(rel_mins[t])) else float(-24 + 12 * t)
            log_frames.append(_prep_derot_log(frames_256[t], dm, r_sun_256_list[t], b0_deg_list[t]))

    if base_frame_256 is not None:
        b_dm = float(base_rel_min) if (base_rel_min is not None and np.isfinite(base_rel_min)) else -60.0
        ref_log = _prep_derot_log(base_frame_256, b_dm, base_r_sun_256, base_b0_deg)
        ref_t = b_dm
    else:
        first_idx = next((i for i, lf in enumerate(log_frames) if lf is not None), None)
        ref_log = log_frames[first_idx] if first_idx is not None else None
        ref_t = float(rel_mins[first_idx]) if (first_idx is not None and rel_mins[first_idx] is not None) else -24.0

    if ref_log is not None:
        vals = ref_log[disk_roi]
        mu0 = float(np.median(vals))
        sigma0 = max(float(np.std(vals)), 0.10)
    else:
        mu0, sigma0 = 0.0, 1.0

    prev_log = ref_log
    prev_t = ref_t

    for t in range(T):
        cur_log = log_frames[t]
        if cur_log is None:
            continue
        cur_t = float(rel_mins[t]) if (rel_mins[t] is not None and np.isfinite(rel_mins[t])) else float(-24 + 12 * t)
        mask[t] = 1
        dt_arr[t] = cur_t

        ch0 = np.clip((cur_log - mu0) / sigma0, -5.0, 5.0)
        ch1 = np.clip((cur_log - ref_log) / 0.15, -6.0, 6.0) if ref_log is not None else np.zeros_like(cur_log)
        if prev_log is not None:
            step_factor = max(abs(cur_t - prev_t) / 12.0, 0.5)
            ch2 = np.clip((cur_log - prev_log) / (step_factor * 0.10), -6.0, 6.0)
        else:
            ch2 = np.zeros_like(cur_log)

        seq[t, 0] = ch0
        seq[t, 1] = ch1
        seq[t, 2] = ch2
        prev_log = cur_log
        prev_t = cur_t

    return seq, mask, dt_arr


def extract_solar_image_features(
    c2_seq: np.ndarray,
    c2_mask: np.ndarray,
    c2_dt_min: np.ndarray,
    aia_seq: np.ndarray,
    aia_mask: np.ndarray,
) -> dict[str, float | int]:
    """
    完全基于 23 步双源图像张量自动提取零泄漏统计量（供活跃日面筛选与物理亚组质控使用）。
    通道约定: ch0=logI, ch1=BDI/BaseRatio, ch2=RDI/RunningDiff。
    """
    _, _, H, _ = c2_seq.shape
    _, xx, rr, ang = _cached_coord_grids(H)
    c = (H - 1) / 2.0
    feats: dict[str, float | int] = {}

    c2_idx = np.where(c2_mask > 0)[0]
    aia_idx = np.where(aia_mask > 0)[0]
    feats["c2_valid_ratio"] = float(c2_mask.mean())
    feats["aia_valid_ratio"] = float(aia_mask.mean())

    # ── 1. LASCO C2 外日冕膨胀、对称晕度与主扇区径向速度特征 ──
    ann = (rr >= 0.19) & (rr <= 0.485)
    front_thr = 0.85
    if len(c2_idx) > 0:
        bdi = c2_seq[c2_idx, 1]  # [N, H, W]
        rdi = c2_seq[c2_idx, 2]
        bdi_ann = bdi[:, ann]
        rdi_ann = rdi[:, ann]

        feats["c2_bdi_p90"] = float(np.percentile(bdi_ann, 90))
        feats["c2_bdi_p98"] = float(np.percentile(bdi_ann, 98))
        feats["c2_bdi_pos_area"] = float((bdi_ann > front_thr).mean())
        feats["c2_rdi_p95_mean"] = float(np.mean(np.percentile(rdi_ann, 95, axis=1)))

        # 8 扇区方位对称性与自动主喷发位置角扇区 (Principal Sector) 识别
        sec_vals = []
        sec_masks = []
        for s in range(8):
            sm = (ang >= s * 45.0) & (ang < (s + 1) * 45.0) & ann
            sec_masks.append(sm)
            sec_vals.append(float(np.percentile(bdi[:, sm], 92)))
        sec_arr = np.asarray(sec_vals, dtype=np.float32)
        feats["c2_sector_mean"] = float(sec_arr.mean())
        feats["c2_sector_min"] = float(sec_arr.min())
        feats["c2_sector_std"] = float(sec_arr.std())
        feats["c2_sector_active_frac"] = float((sec_arr > front_thr).mean())

        # 外冕东西不对称与早期/后期膨胀变化
        west_ann = ann & (xx >= c)
        east_ann = ann & (xx < c)
        feats["c2_bdi_west_p95"] = float(np.percentile(bdi[:, west_ann], 95))
        feats["c2_bdi_east_p95"] = float(np.percentile(bdi[:, east_ann], 95))

        def _fit_nonsat_front_speed(mask_roi: np.ndarray, min_px: int) -> tuple[float, float, float]:
            f_r, f_h = [], []
            for ti in c2_idx:
                act_m = ((c2_seq[ti, 1] > front_thr) | (c2_seq[ti, 2] > front_thr * 0.9)) & mask_roi
                act_r = rr[act_m]
                if act_r.size >= min_px and np.isfinite(c2_dt_min[ti]):
                    f_r.append(float(np.percentile(act_r, 92)))
                    f_h.append(float(c2_dt_min[ti]) / 60.0)
            if len(f_r) >= 2:
                r_a = np.asarray(f_r, dtype=np.float64)
                h_a = np.asarray(f_h, dtype=np.float64)
                sat_r = max(0.445, 0.96 * float(r_a.max()))
                sat_hits = np.where(r_a >= sat_r)[0]
                if len(sat_hits) > 0 and sat_hits[0] >= 1:
                    r_fit, h_fit = r_a[: int(sat_hits[0]) + 1], h_a[: int(sat_hits[0]) + 1]
                else:
                    r_fit, h_fit = r_a, h_a
                if len(r_fit) >= 2 and (h_fit[-1] - h_fit[0]) > 0.12:
                    slp = float(np.polyfit(h_fit, r_fit, 1)[0])
                else:
                    slp = float((r_a.max() - r_a[0]) / max(h_a[-1] - h_a[0], 0.20))
                return max(0.0, slp), float(r_a.max()), float(r_a.max() - r_a.min())
            return 0.0, (float(f_r[0]) if f_r else 0.19), 0.0

        # 全环与主喷发扇区 (PA) 非饱和上升段径向推进速度代理
        spd_all, r_max_all, r_span_all = _fit_nonsat_front_speed(ann, min_px=16)
        pa_sec_mask = sec_masks[int(np.argmax(sec_arr))]
        spd_pa, _, _ = _fit_nonsat_front_speed(pa_sec_mask, min_px=5)
        feats["c2_radial_speed_proxy"] = spd_all
        feats["c2_pa_front_speed"] = spd_pa if spd_pa > 0.0 else spd_all
        feats["c2_radial_max"] = r_max_all
        feats["c2_radial_span"] = r_span_all

        # 外环 (r >= 0.385) 早期 1h 增亮强度与半峰渡越时间（正比于 1/V 与日地传播时间）
        r_outer = ann & (rr >= 0.385)
        e_out = np.maximum(bdi, 0.0)[:, r_outer].mean(axis=1)
        valid_hrs = np.where(np.isfinite(c2_dt_min[c2_idx]), c2_dt_min[c2_idx] / 60.0, (-24 + 12 * c2_idx) / 60.0)
        post_t0 = valid_hrs >= -0.05
        if np.any(post_t0):
            hp = np.maximum(valid_hrs[post_t0], 0.05)
            eop = e_out[post_t0]
            pk = float(eop.max())
            if pk > 0.08:
                t_half = float(hp[int(np.where(eop >= 0.50 * pk)[0][0])])
            else:
                t_half = 4.0
            feats["c2_outer_transit_hr"] = t_half
            feats["c2_early_1h_outer_e"] = float(eop[hp <= 1.1].mean()) if np.any(hp <= 1.1) else float(eop[0])
        else:
            feats["c2_outer_transit_hr"] = 4.0
            feats["c2_early_1h_outer_e"] = 0.0
    else:
        for k in (
            "c2_bdi_p90", "c2_bdi_p98", "c2_bdi_pos_area", "c2_rdi_p95_mean",
            "c2_sector_mean", "c2_sector_min", "c2_sector_std", "c2_sector_active_frac",
            "c2_bdi_west_p95", "c2_bdi_east_p95",
            "c2_radial_speed_proxy", "c2_pa_front_speed", "c2_radial_max", "c2_radial_span",
            "c2_outer_transit_hr", "c2_early_1h_outer_e",
        ):
            feats[k] = 0.0

    # ── 2. AIA 193 Å 低日冕源区暗化、耀斑增亮与东西象限不对称特征 ──
    inner_disk = rr <= 0.22               # 日心中心区 (~0.57 R_sun 以内)
    full_disk = rr <= 0.39                # 完整可见日盘
    west_disk = full_disk & (xx >= c)     # 日面西半球（帕克螺旋有利连接侧）
    east_disk = full_disk & (xx < c)     # 日面东半球
    north_disk = full_disk & (rr <= 0.39) & ((np.mgrid[0:H, 0:H][0] < c))
    _ = north_disk  # 保持南北对称先验不在表格里诱导过拟合

    if len(aia_idx) > 0:
        br = aia_seq[aia_idx, 1]          # 对数基比：负值=日冕暗化，正值=耀斑/后随冕环增亮
        rd = aia_seq[aia_idx, 2]          # 相邻对数差分
        br_full = br[:, full_disk]
        br_inner = br[:, inner_disk]
        br_west = br[:, west_disk]
        br_east = br[:, east_disk]

        feats["aia_dim_p05_full"] = float(np.percentile(br_full, 5))
        feats["aia_dim_p05_center"] = float(np.percentile(br_inner, 5))
        feats["aia_dim_p05_west"] = float(np.percentile(br_west, 5))
        feats["aia_dim_p05_east"] = float(np.percentile(br_east, 5))
        feats["aia_west_minus_east_dim"] = float(feats["aia_dim_p05_east"] - feats["aia_dim_p05_west"])

        # 峰值时刻最大暗化面积（比全时段平均更能捕捉正面瞬态排空）
        frame_dim_full = (br_full < -1.2).mean(axis=1)
        frame_dim_center = (br_inner < -1.2).mean(axis=1)
        feats["aia_dim_area_full_mean"] = float(frame_dim_full.mean())
        feats["aia_dim_area_full_max"] = float(frame_dim_full.max())
        feats["aia_dim_area_center_max"] = float(frame_dim_center.max())

        feats["aia_flare_p99_full"] = float(np.percentile(br_full, 99))
        feats["aia_flare_p99_center"] = float(np.percentile(br_inner, 99))
        feats["aia_rd_abs_p95"] = float(np.percentile(np.abs(rd[:, full_disk]), 95))

        # 三阶段暗化扩展趋势（后期减早期暗化覆盖）
        early_m = (aia_idx <= 6)
        late_m = (aia_idx >= 15)
        early_dim = float(frame_dim_full[early_m].mean()) if np.any(early_m) else float(frame_dim_full[0])
        late_dim = float(frame_dim_full[late_m].mean()) if np.any(late_m) else float(frame_dim_full[-1])
        feats["aia_dim_late_minus_early"] = late_dim - early_dim

        # 自监督活跃日面判据（零标签泄漏：仅当正面日盘有实质性暗化或耀斑演化时才参与正/倒放辅助任务，覆盖约 ~48% 正面事件）
        is_active = (
            len(aia_idx) >= 6
            and (
                feats["aia_dim_area_full_max"] >= 0.0080
                or feats["aia_dim_area_center_max"] >= 0.0100
                or feats["aia_flare_p99_full"] >= 1.00
                or feats["aia_rd_abs_p95"] >= 0.250
            )
        )
        feats["aia_is_active_disk"] = 1 if is_active else 0
    else:
        for k in (
            "aia_dim_p05_full", "aia_dim_p05_center", "aia_dim_p05_west", "aia_dim_p05_east",
            "aia_west_minus_east_dim", "aia_dim_area_full_mean", "aia_dim_area_full_max",
            "aia_dim_area_center_max", "aia_flare_p99_full", "aia_flare_p99_center",
            "aia_rd_abs_p95", "aia_dim_late_minus_early",
        ):
            feats[k] = 0.0
        feats["aia_is_active_disk"] = 0

    return feats
