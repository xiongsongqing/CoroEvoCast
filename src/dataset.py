# -*- coding: utf-8 -*-
"""
双源 23 步 (12 min 步长) 太阳图像序列加载器、分区物理隔离门禁与严格曝光时间截断模块 (src/dataset.py)。

核心职责：
  1. 分区物理隔离门禁 (enforce_historical_only)：
     在历史期训练、多轮内部验证调优及本地冒烟测试阶段，硬断言拒绝任何 sc_split != 'trainval_sc24'
     样本进入内存或显存缓存池；
  2. 加载端缓存完整性校验：读取每个 .npz 时调用 validate_event_npz_payload() 检查形状、掩膜、
     有限曝光时间戳与非异常全零帧；
  3. 物理保持数据增强：仅允许南北翻转 (N-S flip)，禁止破坏帕克螺旋几何的东西翻转（除非显式运行对照）；
  4. 严格真实曝光时间因果截断 (apply_strict_exposure_cutoff_batch)：
     废除按名义网格索引切片，双通道独立按 c2_dt_min <= T_cut 与 aia_dt_min <= T_cut 过滤，
     带缺爆发前参考帧回退保护，支持 'zero_mask' 与严格因果 'causal_zoh' 两种表征供历史期内部实测择优。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler
from tqdm import tqdm

from src.build_dataset import validate_event_npz_payload
from src.config import BATCH_NEG, BATCH_POS, EVENTS_NPZ_DIR

_GLOBAL_RAM_POOL: dict[tuple[str, int, str], dict[str, tuple]] = {}
_GLOBAL_PACKED_POOL: dict[tuple[str, int, str], dict] = {}


def clear_dataset_caches() -> None:
    """清空全局 RAM/VRAM 序列缓存池（供单元测试隔离验证使用）。"""
    _GLOBAL_RAM_POOL.clear()
    _GLOBAL_PACKED_POOL.clear()


def _downsample_spatial_np(seq: np.ndarray, target_size: int) -> np.ndarray:
    t, c, h, w = seq.shape
    if h == target_size and w == target_size:
        return seq
    if h % target_size == 0 and w % target_size == 0:
        fh, fw = h // target_size, w // target_size
        return seq.reshape(t, c, target_size, fh, target_size, fw).mean(axis=(3, 5))
    out = torch.nn.functional.interpolate(
        torch.from_numpy(seq), size=(target_size, target_size), mode="bilinear", align_corners=False
    )
    return out.numpy()


def _recompute_running_diff_inplace(seq: np.ndarray, mask: np.ndarray, scale: float) -> None:
    prev_idx = None
    for t in range(seq.shape[0]):
        if mask[t] < 0.5:
            seq[t, 2] = 0.0
            continue
        seq[t, 2] = 0.0 if prev_idx is None else np.clip((seq[t, 0] - seq[prev_idx, 0]) / scale, -6.0, 6.0)
        prev_idx = t


def gpu_recompute_running_diff_(seq: torch.Tensor, mask: torch.Tensor, scale: float) -> None:
    b, t_steps, _, h, w = seq.shape
    prev_ch0 = torch.zeros((b, h, w), dtype=torch.float32, device=seq.device)
    has_prev = torch.zeros((b,), dtype=torch.bool, device=seq.device)
    for t in range(t_steps):
        m_t = mask[:, t] > 0.5
        cur_ch0 = seq[:, t, 0].float()
        diff = ((cur_ch0 - prev_ch0) / scale).clamp(-6.0, 6.0)
        seq[:, t, 2] = (diff * (m_t & has_prev).to(torch.float32).view(b, 1, 1)).to(seq.dtype)
        prev_ch0 = torch.where(m_t.view(b, 1, 1), cur_ch0, prev_ch0)
        has_prev = has_prev | m_t


def gpu_recompute_base_and_running_diff_(seq: torch.Tensor, mask: torch.Tensor, scale: float) -> None:
    b, t_steps, _, _, _ = seq.shape
    valid = mask > 0.5
    has_any = valid.any(dim=1)
    first_idx = valid.to(torch.int64).argmax(dim=1)
    b_idx = torch.arange(b, device=seq.device)
    ref_ch1 = seq[b_idx, first_idx, 1].float().unsqueeze(1)
    re_ch1 = (seq[:, :, 1].float() - ref_ch1).clamp(-6.0, 6.0)
    seq[:, :, 1] = (re_ch1 * (valid & has_any.unsqueeze(1)).to(torch.float32).view(b, t_steps, 1, 1)).to(seq.dtype)
    gpu_recompute_running_diff_(seq, mask, scale=scale)


def apply_strict_exposure_cutoff_batch(
    c2_seq: torch.Tensor,
    c2_mask: torch.Tensor,
    c2_dt_min: torch.Tensor,
    aia_seq: torch.Tensor,
    aia_mask: torch.Tensor,
    aia_dt_min: torch.Tensor,
    has_base: torch.Tensor | None,
    cutoff_min: float,
    pad_mode: str = "causal_zoh",
    base_dt_min: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """
    按真实观测曝光时间戳对双通道独立执行严格因果截断：
      1. 仅保留 mask > 0.5 且 isfinite(dt_min) 且 dt_min <= cutoff_min 的帧；
      2. 参考背景帧回退保护：
         - 若提供了显式 base_dt_min 且某通道参考帧晚于 cutoff_min，则该参考帧视为尚不可用；
         - 若某通道无可用爆发前参考帧且在 cutoff_min 之前无任何有效帧，则整条通道序列与掩膜严格置零；
      3. pad_mode == 'zero_mask'：超窗帧保持全零与零掩膜；
         pad_mode == 'causal_zoh'：仅当截止前已存在至少 1 帧有效观测时，用截止前最晚一帧已知图像的
         [ch0, ch1, 0.0] 因果保持填充该最晚有效步之后的网格步（绝不使用任何 > cutoff_min 的信息）。
    返回: (c2_cut, cm_cut, aia_cut, am_cut, meta_dict)
    """
    if pad_mode not in ("zero_mask", "causal_zoh"):
        raise ValueError(f"未知的窗口截断表征模式: {pad_mode}")

    t_cut = float(cutoff_min)
    c2_keep = (c2_mask > 0.5) & torch.isfinite(c2_dt_min) & (c2_dt_min <= t_cut)
    aia_keep = (aia_mask > 0.5) & torch.isfinite(aia_dt_min) & (aia_dt_min <= t_cut)

    # 若显式传入了参考帧时间戳且某事件参考帧居然晚于 cutoff_min（用于对抗性因果单测），
    # 由于 ch0/ch1 依赖该超窗参考帧，必须将该通道在当前窗口整体视为无有效定标观测
    if base_dt_min is not None:
        bad_c2_base = torch.isfinite(base_dt_min[:, 0]) & (base_dt_min[:, 0] > t_cut)
        bad_aia_base = torch.isfinite(base_dt_min[:, 1]) & (base_dt_min[:, 1] > t_cut)
        c2_keep = c2_keep & (~bad_c2_base.unsqueeze(1))
        aia_keep = aia_keep & (~bad_aia_base.unsqueeze(1))

    # 若无爆发前参考帧 (has_base == 0)，则预处理回退使用的是全序列第 1 个有效帧作为参考帧；
    # 必须确认该第 1 个有效帧本身 <= t_cut（事实上若第 1 个有效帧 > t_cut，keep 已全 False，此处双重硬锁定）
    if has_base is not None:
        orig_c2_v = (c2_mask > 0.5) & torch.isfinite(c2_dt_min)
        orig_aia_v = (aia_mask > 0.5) & torch.isfinite(aia_dt_min)
        first_c2_dt = torch.where(orig_c2_v, c2_dt_min, torch.full_like(c2_dt_min, 1e9)).amin(dim=1)
        first_aia_dt = torch.where(orig_aia_v, aia_dt_min, torch.full_like(aia_dt_min, 1e9)).amin(dim=1)
        no_c2_ref = (has_base[:, 0] < 0.5) & (first_c2_dt > t_cut)
        no_aia_ref = (has_base[:, 1] < 0.5) & (first_aia_dt > t_cut)
        c2_keep = c2_keep & (~no_c2_ref.unsqueeze(1))
        aia_keep = aia_keep & (~no_aia_ref.unsqueeze(1))

    cm_out = c2_keep.to(c2_mask.dtype)
    am_out = aia_keep.to(aia_mask.dtype)
    c2_out = c2_seq * c2_keep.to(c2_seq.dtype).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
    aia_out = aia_seq * aia_keep.to(aia_seq.dtype).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)

    has_c2_obs = c2_keep.any(dim=1)
    has_aia_obs = aia_keep.any(dim=1)

    if pad_mode == "causal_zoh":
        for seq_x, msk_x, keep_x in ((c2_out, cm_out, c2_keep), (aia_out, am_out, aia_keep)):
            b, t_steps = keep_x.shape
            dev = seq_x.device
            step_idx = torch.arange(t_steps, device=dev).view(1, t_steps)
            last_idx = (keep_x.long() * (step_idx + 1)).amax(dim=1) - 1  # 无有效帧时为 -1
            has_v = last_idx >= 0
            safe_last = last_idx.clamp(min=0)
            held = seq_x[torch.arange(b, device=dev), safe_last].unsqueeze(1).clone()
            if held.size(2) >= 3:
                held[:, :, 2] = 0.0  # 保持填充步无新运行差分

            after_last = has_v.unsqueeze(1) & (step_idx > safe_last.unsqueeze(1))
            after_5d = after_last.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
            seq_x.copy_(torch.where(after_5d, held.expand_as(seq_x), seq_x))
            msk_x.copy_(torch.where(after_last, torch.ones_like(msk_x), msk_x))

    meta = {
        "has_c2_before_cutoff": has_c2_obs,
        "has_aia_before_cutoff": has_aia_obs,
        "n_c2_valid_raw": c2_keep.sum(dim=1),
        "n_aia_valid_raw": aia_keep.sum(dim=1),
    }
    return c2_out, cm_out, aia_out, am_out, meta


def get_or_build_packed_pool(
    shared_pool: dict[str, tuple],
    cdaw_ids: list[str],
    events_dir: Path,
    img_size: int,
    scope_tag: str,
) -> dict:
    pool_key = (str(Path(events_dir).resolve()), int(img_size), scope_tag)
    existing = _GLOBAL_PACKED_POOL.get(pool_key)
    if existing is not None and all(cid in existing["id_to_row"] for cid in cdaw_ids):
        return existing

    all_keys = sorted(shared_pool.keys())
    n = len(all_keys)
    sample_c2 = shared_pool[all_keys[0]][0]
    t_steps, n_ch, h, w = sample_c2.shape

    c2_packed = torch.empty((n, t_steps, n_ch, h, w), dtype=torch.float16)
    aia_packed = torch.empty((n, t_steps, n_ch, h, w), dtype=torch.float16)
    c2_mask_packed = torch.empty((n, t_steps), dtype=torch.float32)
    aia_mask_packed = torch.empty((n, t_steps), dtype=torch.float32)
    c2_dt_packed = torch.empty((n, t_steps), dtype=torch.float32)
    aia_dt_packed = torch.empty((n, t_steps), dtype=torch.float32)
    has_base_packed = torch.empty((n, 2), dtype=torch.float32)
    id_to_row: dict[str, int] = {}

    for row_i, cid in enumerate(all_keys):
        c2_np, cm_np, c2_dt, aia_np, am_np, aia_dt, hb_np = shared_pool[cid]
        c2_packed[row_i].copy_(torch.from_numpy(c2_np))
        aia_packed[row_i].copy_(torch.from_numpy(aia_np))
        c2_mask_packed[row_i].copy_(torch.from_numpy(cm_np))
        aia_mask_packed[row_i].copy_(torch.from_numpy(am_np))
        c2_dt_packed[row_i].copy_(torch.from_numpy(c2_dt))
        aia_dt_packed[row_i].copy_(torch.from_numpy(aia_dt))
        has_base_packed[row_i].copy_(torch.from_numpy(hb_np))
        id_to_row[cid] = row_i

    packed = {
        "id_to_row": id_to_row,
        "c2_seq": c2_packed,
        "c2_mask": c2_mask_packed,
        "c2_dt_min": c2_dt_packed,
        "aia_seq": aia_packed,
        "aia_mask": aia_mask_packed,
        "aia_dt_min": aia_dt_packed,
        "has_base": has_base_packed,
        "gpu_device": None,
    }
    _GLOBAL_PACKED_POOL[pool_key] = packed
    return packed


def ensure_packed_pool_on_device(packed: dict, device: torch.device) -> dict:
    if device.type != "cuda":
        return packed
    dev_str = str(device)
    if packed.get("gpu_device") == dev_str:
        return packed
    need_bytes = (
        packed["c2_seq"].nbytes
        + packed["aia_seq"].nbytes
        + packed["c2_mask"].nbytes
        + packed["aia_mask"].nbytes
    )
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    free_mem, _ = torch.cuda.mem_get_info(dev_idx)
    if need_bytes + int(6.0 * (1024**3)) < free_mem:
        packed["c2_seq"] = packed["c2_seq"].to(device=device, dtype=torch.float16, non_blocking=False)
        packed["aia_seq"] = packed["aia_seq"].to(device=device, dtype=torch.float16, non_blocking=False)
        packed["c2_mask"] = packed["c2_mask"].to(device=device, dtype=torch.float32, non_blocking=False)
        packed["aia_mask"] = packed["aia_mask"].to(device=device, dtype=torch.float32, non_blocking=False)
        packed["gpu_device"] = dev_str
        print(
            f"[VRAM Pool] 已驻留 {packed['c2_seq'].size(0)} 条双源序列 ({need_bytes / (1024**3):.2f} GiB)",
            flush=True,
        )
    return packed


class CMESequenceDataset(Dataset):
    """带严格历史期隔离门禁与时间戳完整保留的双源 23 步数据集。"""

    def __init__(
        self,
        df: pd.DataFrame,
        events_dir: Path = EVENTS_NPZ_DIR,
        is_train: bool = False,
        img_size: int = 128,
        aug_mode: str = "ns_flip",
        frame_drop_range: tuple[float, float] = (0.10, 0.20),
        aia_modality_drop_prob: float = 0.08,
        mask_out_aia: bool = False,
        speed_mean_std: tuple[float, float] = (6.3, 0.6),
        width_mean_std: tuple[float, float] = (210.0, 90.0),
        preload_in_ram: bool = False,
        enforce_historical_only: bool = False,
        validate_on_load: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.df = df.reset_index(drop=True).copy()
        self.enforce_historical_only = bool(enforce_historical_only)
        if self.enforce_historical_only:
            if "sc_split" not in self.df.columns:
                raise PermissionError("历史期物理隔离门禁要求输入表必须包含 'sc_split' 列。")
            bad_splits = set(self.df["sc_split"].astype(str).unique()) - {"trainval_sc24"}
            if bad_splits:
                raise PermissionError(
                    f"数据隔离违规：历史期训练/调优阶段检测到非历史期样本分区 {bad_splits}！"
                )

        self.events_dir = Path(events_dir)
        self.is_train = bool(is_train)
        self.img_size = int(img_size)
        self.aug_mode = aug_mode
        self.frame_drop_range = frame_drop_range
        self.aia_modality_drop_prob = float(aia_modality_drop_prob)
        self.mask_out_aia = bool(mask_out_aia)
        self.validate_on_load = bool(validate_on_load)
        self.speed_mean, self.speed_std = speed_mean_std
        self.width_mean, self.width_std = width_mean_std
        self.rng = np.random.default_rng(seed)

        self.cdaw_ids = self.df["cdaw_id"].astype(str).tolist()
        self.labels = self.df["is_hit_all_members"].astype(np.float32).to_numpy()
        self.active_disk_flags = (
            self.df["aia_is_active_disk"].fillna(0).astype(np.int32).to_numpy()
            if "aia_is_active_disk" in self.df.columns
            else np.ones(len(self.df), dtype=np.int32)
        )
        self.full_halo_flags = (
            self.df["is_full_halo"].fillna(0).astype(np.float32).to_numpy()
            if "is_full_halo" in self.df.columns
            else (self.df["width_deg"].fillna(0).to_numpy(dtype=np.float32) >= 359.0).astype(np.float32)
        )

        raw_speed = self.df["cdaw_linear_speed_kms"].fillna(np.nan).to_numpy(dtype=np.float32)
        raw_width = self.df["width_deg"].fillna(np.nan).to_numpy(dtype=np.float32)
        self.c2_aux_valid = (np.isfinite(raw_speed) & (raw_speed > 0) & np.isfinite(raw_width)).astype(np.float32)
        log_speed = np.log1p(np.where(np.isfinite(raw_speed) & (raw_speed > 0), raw_speed, 400.0))
        norm_speed = (log_speed - self.speed_mean) / max(self.speed_std, 1e-4)
        norm_width = (np.where(np.isfinite(raw_width), raw_width, 180.0) - self.width_mean) / max(self.width_std, 1e-4)
        self.c2_aux_targets = np.stack([norm_speed, norm_width], axis=1).astype(np.float32)

        self._labels_t = torch.from_numpy(np.array(self.labels, copy=True))
        self._active_disk_t = torch.from_numpy(np.array(self.active_disk_flags, copy=True))
        self._halo_t = torch.from_numpy(np.array(self.full_halo_flags, copy=True))
        self._c2_aux_targets_t = torch.from_numpy(np.array(self.c2_aux_targets, copy=True))
        self._c2_aux_valid_t = torch.from_numpy(np.array(self.c2_aux_valid, copy=True))

        self._ram_cache: dict[str, tuple] | None = None
        self._packed_pool: dict | None = None
        self._pool_row_indices: torch.Tensor | None = None
        scope_tag = "hist_sc24_only" if self.enforce_historical_only else "all_allowed"
        pool_key = (str(self.events_dir.resolve()), self.img_size, scope_tag)
        existing_packed = _GLOBAL_PACKED_POOL.get(pool_key)
        if existing_packed is not None and all(cid in existing_packed["id_to_row"] for cid in self.cdaw_ids):
            self._packed_pool = existing_packed
            self._pool_row_indices = torch.tensor(
                [self._packed_pool["id_to_row"][cid] for cid in self.cdaw_ids],
                dtype=torch.long,
            )
        elif preload_in_ram:
            shared_pool = _GLOBAL_RAM_POOL.setdefault(pool_key, {})
            missing_ids = [cid for cid in self.cdaw_ids if cid not in shared_pool]
            if missing_ids:
                with ThreadPoolExecutor(max_workers=8) as ex:
                    for cid_k, item in tqdm(
                        zip(missing_ids, ex.map(self._read_from_disk, missing_ids)),
                        total=len(missing_ids),
                        desc=f"[Preloading sequences ({scope_tag})]",
                        unit="event",
                        leave=False,
                        dynamic_ncols=True,
                    ):
                        shared_pool[cid_k] = item
            self._packed_pool = get_or_build_packed_pool(
                shared_pool, self.cdaw_ids, self.events_dir, self.img_size, scope_tag=scope_tag
            )
            # 构建紧凑 FP16 张量池后立即释放散装 NumPy 副本，避免双倍内存占用
            shared_pool.clear()
            self._ram_cache = None
            self._pool_row_indices = torch.tensor(
                [self._packed_pool["id_to_row"][cid] for cid in self.cdaw_ids],
                dtype=torch.long,
            )

    def _read_from_disk(self, cid: str) -> tuple:
        p = self.events_dir / f"{cid}.npz"
        if not p.exists():
            raise FileNotFoundError(f"缺少事件 NPZ 缓存: {p}")
        with np.load(p) as z:
            c2_seq = z["c2_seq"]
            c2_mask = z["c2_mask"]
            c2_dt = z["c2_dt_min"].astype(np.float32)
            aia_seq = z["aia_seq"]
            aia_mask = z["aia_mask"]
            aia_dt = z["aia_dt_min"].astype(np.float32)
            has_base = z["has_base"].astype(np.float32) if "has_base" in z else np.ones((2,), dtype=np.float32)

        if self.img_size != c2_seq.shape[-1]:
            c2_seq = _downsample_spatial_np(c2_seq.astype(np.float32), self.img_size).astype(np.float16)
            aia_seq = _downsample_spatial_np(aia_seq.astype(np.float32), self.img_size).astype(np.float16)

        if self.validate_on_load:
            validate_event_npz_payload(
                cid,
                c2_seq,
                c2_mask,
                c2_dt,
                aia_seq,
                aia_mask,
                aia_dt,
                has_base,
                expected_size=self.img_size,
            )
        return c2_seq, c2_mask, c2_dt, aia_seq, aia_mask, aia_dt, has_base

    def __len__(self) -> int:
        return len(self.cdaw_ids)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        cid = self.cdaw_ids[idx]
        if self._packed_pool is not None and cid in self._packed_pool["id_to_row"]:
            r_i = self._packed_pool["id_to_row"][cid]
            c2_raw = self._packed_pool["c2_seq"][r_i].numpy()
            c2_m_raw = self._packed_pool["c2_mask"][r_i].numpy()
            c2_dt_raw = self._packed_pool["c2_dt_min"][r_i].numpy()
            aia_raw = self._packed_pool["aia_seq"][r_i].numpy()
            aia_m_raw = self._packed_pool["aia_mask"][r_i].numpy()
            aia_dt_raw = self._packed_pool["aia_dt_min"][r_i].numpy()
            hb_raw = self._packed_pool["has_base"][r_i].numpy()
        elif self._ram_cache is not None and cid in self._ram_cache:
            c2_raw, c2_m_raw, c2_dt_raw, aia_raw, aia_m_raw, aia_dt_raw, hb_raw = self._ram_cache[cid]
        else:
            c2_raw, c2_m_raw, c2_dt_raw, aia_raw, aia_m_raw, aia_dt_raw, hb_raw = self._read_from_disk(cid)

        c2_seq = c2_raw.astype(np.float32, copy=True)
        c2_mask = c2_m_raw.astype(np.float32, copy=True)
        c2_dt = c2_dt_raw.astype(np.float32, copy=True)
        aia_seq = aia_raw.astype(np.float32, copy=True)
        aia_mask = aia_m_raw.astype(np.float32, copy=True)
        aia_dt = aia_dt_raw.astype(np.float32, copy=True)
        has_base = hb_raw.astype(np.float32, copy=True)

        if self.is_train and self.aug_mode != "none":
            if self.rng.random() < 0.5:
                c2_seq = np.flip(c2_seq, axis=-2).copy()
                aia_seq = np.flip(aia_seq, axis=-2).copy()

            if self.aug_mode == "ew_flip_control" and self.rng.random() < 0.5:
                c2_seq = np.flip(c2_seq, axis=-1).copy()
                aia_seq = np.flip(aia_seq, axis=-1).copy()

            lo, hi = self.frame_drop_range
            if hi > 0:
                drop_p = float(self.rng.uniform(lo, hi))
                for s_arr, m_arr in ((c2_seq, c2_mask), (aia_seq, aia_mask)):
                    v_idx = np.where(m_arr > 0.5)[0]
                    n_drop = min(int(round(len(v_idx) * drop_p)), max(0, len(v_idx) - 3))
                    if n_drop > 0:
                        d_idx = self.rng.choice(v_idx, size=n_drop, replace=False)
                        m_arr[d_idx] = 0.0
                        s_arr[d_idx] = 0.0

            c2_seq *= float(self.rng.uniform(0.90, 1.10))
            aia_seq *= float(self.rng.uniform(0.90, 1.10))

            if self.aia_modality_drop_prob > 0 and self.rng.random() < self.aia_modality_drop_prob:
                aia_seq[:] = 0.0
                aia_mask[:] = 0.0

        if not self.is_train and self.mask_out_aia:
            aia_seq[:] = 0.0
            aia_mask[:] = 0.0

        aia_order_valid = 0.0
        aia_order_label = 1.0
        aia_rev_seq = aia_seq
        if self.is_train and self.active_disk_flags[idx] == 1:
            v_aia = np.where(aia_mask > 0.5)[0]
            if len(v_aia) >= 5:
                aia_order_valid = 1.0
                if self.rng.random() < 0.5:
                    aia_order_label = 0.0
                    aia_rev_seq = np.zeros_like(aia_seq)
                    aia_rev_seq[v_aia] = aia_seq[v_aia[::-1]]
                    ref_a1 = aia_rev_seq[v_aia[0], 1].copy()
                    aia_rev_seq[v_aia, 1] = np.clip(aia_rev_seq[v_aia, 1] - ref_a1, -6.0, 6.0)
                    _recompute_running_diff_inplace(aia_rev_seq, aia_mask, scale=0.75)

        return {
            "cdaw_id": cid,
            "c2_seq": torch.from_numpy(c2_seq),
            "c2_mask": torch.from_numpy(c2_mask),
            "c2_dt_min": torch.from_numpy(c2_dt),
            "aia_seq": torch.from_numpy(aia_seq),
            "aia_mask": torch.from_numpy(aia_mask),
            "aia_dt_min": torch.from_numpy(aia_dt),
            "has_base": torch.from_numpy(has_base),
            "label": torch.tensor(self.labels[idx], dtype=torch.float32),
            "c2_aux_target": torch.from_numpy(self.c2_aux_targets[idx]),
            "c2_aux_valid": torch.tensor(self.c2_aux_valid[idx], dtype=torch.float32),
            "is_full_halo": torch.tensor(self.full_halo_flags[idx], dtype=torch.float32),
            "active_disk": torch.tensor(float(self.active_disk_flags[idx]), dtype=torch.float32),
            "aia_order_label": torch.tensor(aia_order_label, dtype=torch.float32),
            "aia_order_valid": torch.tensor(aia_order_valid, dtype=torch.float32),
            "aia_rev_seq": torch.from_numpy(aia_rev_seq),
        }


class BalancedBatchSampler(Sampler[list[int]]):
    """固定 1:3 正负比例小批量采样器（当小样本冒烟正例较少时自适应批大小以防越界）。"""

    def __init__(
        self,
        labels: np.ndarray,
        batch_pos: int = BATCH_POS,
        batch_neg: int = BATCH_NEG,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.pos_indices = np.where(labels > 0.5)[0]
        self.neg_indices = np.where(labels <= 0.5)[0]
        if len(self.pos_indices) == 0 or len(self.neg_indices) == 0:
            raise ValueError("训练折必须同时包含正样本与负样本。")
        self.batch_pos = min(int(batch_pos), max(2, len(self.pos_indices)))
        self.batch_neg = min(int(batch_neg), len(self.neg_indices))
        self.num_batches = int(np.ceil(len(self.neg_indices) / float(self.batch_neg)))
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self) -> Iterator[list[int]]:
        neg_perm = self.rng.permutation(self.neg_indices)
        total_pos = self.num_batches * self.batch_pos
        pos_repeats = int(np.ceil(total_pos / float(len(self.pos_indices)))) + 1
        pos_pool = np.concatenate([self.rng.permutation(self.pos_indices) for _ in range(pos_repeats)])

        for b in range(self.num_batches):
            neg_chunk = neg_perm[b * self.batch_neg : (b + 1) * self.batch_neg]
            if len(neg_chunk) < self.batch_neg:
                pad = self.rng.choice(self.neg_indices, size=self.batch_neg - len(neg_chunk), replace=False)
                neg_chunk = np.concatenate([neg_chunk, pad])
            pos_chunk = pos_pool[b * self.batch_pos : (b + 1) * self.batch_pos]
            batch = np.concatenate([pos_chunk, neg_chunk])
            self.rng.shuffle(batch)
            yield batch.tolist()


class FastGPUBatchLoader:
    """与 CMESequenceDataset 语义严格一致的向量化批加载器。"""

    def __init__(
        self,
        dataset: CMESequenceDataset,
        device: torch.device,
        batch_size: int = 32,
        shuffle: bool = False,
        batch_sampler: Sampler[list[int]] | None = None,
        need_aia_order: bool = False,
        seed: int = 42,
    ) -> None:
        assert dataset._packed_pool is not None and dataset._pool_row_indices is not None
        self.dataset = dataset
        self.device = device
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.batch_sampler = batch_sampler
        self.need_aia_order = bool(need_aia_order)
        self.rng_np = np.random.default_rng(seed)

    def __len__(self) -> int:
        if self.batch_sampler is not None:
            return len(self.batch_sampler)
        return int(np.ceil(len(self.dataset) / float(self.batch_size)))

    @staticmethod
    def _gpu_random_frame_drop_(seq: torch.Tensor, mask: torch.Tensor, lo: float, hi: float) -> None:
        b, t_steps = mask.shape
        device = seq.device
        drop_p = lo + (hi - lo) * torch.rand((b,), device=device)
        valid_bool = mask > 0.5
        n_valid = valid_bool.sum(dim=1)
        n_drop = torch.minimum(torch.round(n_valid.float() * drop_p).long(), (n_valid - 3).clamp(min=0))
        if not torch.any(n_drop > 0):
            return
        scores = torch.rand((b, t_steps), device=device).masked_fill(~valid_bool, 2.0)
        rank = torch.argsort(torch.argsort(scores, dim=1), dim=1)
        to_drop = (rank < n_drop.unsqueeze(1)) & valid_bool
        mask.masked_fill_(to_drop, 0.0)
        seq.masked_fill_(to_drop.view(b, t_steps, 1, 1, 1), 0.0)

    def _iter_index_batches(self) -> Iterator[list[int]]:
        if self.batch_sampler is not None:
            yield from self.batch_sampler
            return
        n = len(self.dataset)
        indices = self.rng_np.permutation(n) if self.shuffle else np.arange(n)
        for start in range(0, n, self.batch_size):
            yield indices[start : start + self.batch_size].tolist()

    def __iter__(self) -> Iterator[dict[str, torch.Tensor | list[str]]]:
        ds = self.dataset
        pool = ds._packed_pool
        assert pool is not None and ds._pool_row_indices is not None
        device = self.device
        ensure_packed_pool_on_device(pool, device)
        on_gpu = pool.get("gpu_device") == str(device)

        for idx_list in self._iter_index_batches():
            idx_t = torch.tensor(idx_list, dtype=torch.long)
            rows = ds._pool_row_indices[idx_t]
            b = len(idx_list)

            if on_gpu:
                rows_dev = rows.to(device=device, non_blocking=True)
                c2_seq = pool["c2_seq"][rows_dev].clone()
                aia_seq = pool["aia_seq"][rows_dev].clone()
                c2_mask = pool["c2_mask"][rows_dev].clone()
                aia_mask = pool["aia_mask"][rows_dev].clone()
            else:
                seq_dtype = torch.float16 if device.type == "cuda" else torch.float32
                c2_seq = pool["c2_seq"][rows].to(device=device, dtype=seq_dtype, non_blocking=True)
                aia_seq = pool["aia_seq"][rows].to(device=device, dtype=seq_dtype, non_blocking=True)
                c2_mask = pool["c2_mask"][rows].to(device=device, dtype=torch.float32, non_blocking=True)
                aia_mask = pool["aia_mask"][rows].to(device=device, dtype=torch.float32, non_blocking=True)

            c2_dt_min = pool["c2_dt_min"][rows].to(device=device, dtype=torch.float32, non_blocking=True)
            aia_dt_min = pool["aia_dt_min"][rows].to(device=device, dtype=torch.float32, non_blocking=True)
            has_base = pool["has_base"][rows].to(device=device, dtype=torch.float32, non_blocking=True)

            if ds.is_train and ds.aug_mode != "none":
                flip_ns = torch.rand((b,), device=device) < 0.5
                if torch.any(flip_ns):
                    c2_seq[flip_ns] = torch.flip(c2_seq[flip_ns], dims=[-2])
                    aia_seq[flip_ns] = torch.flip(aia_seq[flip_ns], dims=[-2])

                if ds.aug_mode == "ew_flip_control":
                    flip_ew = torch.rand((b,), device=device) < 0.5
                    if torch.any(flip_ew):
                        c2_seq[flip_ew] = torch.flip(c2_seq[flip_ew], dims=[-1])
                        aia_seq[flip_ew] = torch.flip(aia_seq[flip_ew], dims=[-1])

                lo, hi = ds.frame_drop_range
                if hi > 0.0:
                    self._gpu_random_frame_drop_(c2_seq, c2_mask, lo, hi)
                    self._gpu_random_frame_drop_(aia_seq, aia_mask, lo, hi)

                c2_seq.mul_((0.90 + 0.20 * torch.rand((b, 1, 1, 1, 1), device=device)).to(c2_seq.dtype))
                aia_seq.mul_((0.90 + 0.20 * torch.rand((b, 1, 1, 1, 1), device=device)).to(aia_seq.dtype))

                if ds.aia_modality_drop_prob > 0.0:
                    drop_aia = torch.rand((b,), device=device) < ds.aia_modality_drop_prob
                    if torch.any(drop_aia):
                        aia_seq[drop_aia] = 0.0
                        aia_mask[drop_aia] = 0.0

            if not ds.is_train and ds.mask_out_aia:
                aia_seq.zero_()
                aia_mask.zero_()

            aia_order_valid = torch.zeros((b,), dtype=torch.float32, device=device)
            aia_order_label = torch.ones((b,), dtype=torch.float32, device=device)
            aia_rev_seq = aia_seq
            if self.need_aia_order and ds.is_train:
                active_b = ds._active_disk_t[idx_t].to(device=device, non_blocking=True)
                ord_valid_bool = (active_b == 1) & ((aia_mask > 0.5).sum(dim=1) >= 5)
                aia_order_valid = ord_valid_bool.float()
                rev_bool = ord_valid_bool & (torch.rand((b,), device=device) < 0.5)
                aia_order_label = (~rev_bool).float()
                if torch.any(rev_bool):
                    aia_rev_seq = aia_seq.clone()
                    rev_indices = torch.nonzero(rev_bool, as_tuple=False).squeeze(-1)
                    rev_sub = torch.zeros_like(aia_seq[rev_indices])
                    rev_m_sub = aia_mask[rev_indices]
                    for loc_j in range(rev_indices.numel()):
                        v_a = torch.nonzero(rev_m_sub[loc_j] > 0.5, as_tuple=False).squeeze(-1)
                        if v_a.numel() > 0:
                            rev_sub[loc_j, v_a] = aia_seq[rev_indices[loc_j], torch.flip(v_a, dims=[0])]
                    gpu_recompute_base_and_running_diff_(rev_sub, rev_m_sub, scale=0.75)
                    aia_rev_seq[rev_indices] = rev_sub

            yield {
                "cdaw_id": [ds.cdaw_ids[i] for i in idx_list],
                "c2_seq": c2_seq,
                "c2_mask": c2_mask,
                "c2_dt_min": c2_dt_min,
                "aia_seq": aia_seq,
                "aia_mask": aia_mask,
                "aia_dt_min": aia_dt_min,
                "has_base": has_base,
                "label": ds._labels_t[idx_t].to(device=device, non_blocking=True),
                "c2_aux_target": ds._c2_aux_targets_t[idx_t].to(device=device, non_blocking=True),
                "c2_aux_valid": ds._c2_aux_valid_t[idx_t].to(device=device, non_blocking=True),
                "is_full_halo": ds._halo_t[idx_t].to(device=device, non_blocking=True),
                "active_disk": ds._active_disk_t[idx_t].to(device=device, dtype=torch.float32, non_blocking=True),
                "aia_order_label": aia_order_label,
                "aia_order_valid": aia_order_valid,
                "aia_rev_seq": aia_rev_seq,
            }
