# -*- coding: utf-8 -*-
"""
PyTorch dual-source sequence dataset, physics-preserving augmentation, and
1:3 balanced mini-batch sampler (dataset.py).

Implements:
  - 12-min (23-step) 3-channel dual-source sequence loading with optional RAM/VRAM FP16 cache;
  - Physics-preserving augmentation: synchronized North-South flip only (East-West flip forbidden
    except when running the explicit Parker-spiral control `aug_mode="ew_flip_control"`),
    random 10%-20% frame masking, +/-10% brightness perturbation, and 8% random single-source
    AIA masking;
  - Active-disk AIA forward/reverse order self-supervision pairs for in-fold pretraining;
  - BalancedBatchSampler (8 positives + 24 negatives per batch, 100% negative coverage per epoch).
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

from src.config import BATCH_NEG, BATCH_POS, EVENTS_NPZ_DIR

_GLOBAL_RAM_POOL: dict[tuple[str, int], dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
_GLOBAL_PACKED_POOL: dict[tuple[str, int], dict] = {}


def get_or_build_packed_pool(
    shared_pool: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    cdaw_ids: list[str],
    events_dir: Path,
    img_size: int,
) -> dict:
    """Pack per-event arrays into contiguous FP16 tensors for zero-overhead batching."""
    pool_key = (str(Path(events_dir).resolve()), int(img_size))
    existing = _GLOBAL_PACKED_POOL.get(pool_key)
    if existing is not None and all(cid in existing["id_to_row"] for cid in cdaw_ids):
        return existing

    all_keys = sorted(shared_pool.keys())
    n = len(all_keys)
    sample_c2, _, _, _ = shared_pool[all_keys[0]]
    t_steps, n_ch, h, w = sample_c2.shape

    c2_packed = torch.empty((n, t_steps, n_ch, h, w), dtype=torch.float16)
    aia_packed = torch.empty((n, t_steps, n_ch, h, w), dtype=torch.float16)
    c2_mask_packed = torch.empty((n, t_steps), dtype=torch.float32)
    aia_mask_packed = torch.empty((n, t_steps), dtype=torch.float32)
    id_to_row: dict[str, int] = {}

    for row_i, cid in enumerate(all_keys):
        c2_np, cm_np, aia_np, am_np = shared_pool[cid]
        c2_packed[row_i].copy_(torch.from_numpy(c2_np))
        aia_packed[row_i].copy_(torch.from_numpy(aia_np))
        c2_mask_packed[row_i].copy_(torch.from_numpy(cm_np))
        aia_mask_packed[row_i].copy_(torch.from_numpy(am_np))
        id_to_row[cid] = row_i

    packed = {
        "id_to_row": id_to_row,
        "c2_seq": c2_packed,
        "c2_mask": c2_mask_packed,
        "aia_seq": aia_packed,
        "aia_mask": aia_mask_packed,
        "gpu_device": None,
    }
    _GLOBAL_PACKED_POOL[pool_key] = packed
    return packed


def ensure_packed_pool_on_device(packed: dict, device: torch.device) -> dict:
    """Pin the contiguous FP16 pool in GPU VRAM when free memory permits."""
    if device.type != "cuda":
        return packed
    dev_str = str(device)
    if packed.get("gpu_device") == dev_str:
        return packed
    need_bytes = (
        packed["c2_seq"].nbytes + packed["aia_seq"].nbytes
        + packed["c2_mask"].nbytes + packed["aia_mask"].nbytes
    )
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    free_mem, _ = torch.cuda.mem_get_info(dev_idx)
    if need_bytes + int(7.5 * (1024 ** 3)) < free_mem:
        packed["c2_seq"] = packed["c2_seq"].to(device=device, dtype=torch.float16, non_blocking=False)
        packed["aia_seq"] = packed["aia_seq"].to(device=device, dtype=torch.float16, non_blocking=False)
        packed["c2_mask"] = packed["c2_mask"].to(device=device, dtype=torch.float32, non_blocking=False)
        packed["aia_mask"] = packed["aia_mask"].to(device=device, dtype=torch.float32, non_blocking=False)
        packed["gpu_device"] = dev_str
        print(f"[VRAM Pool] Resident {packed['c2_seq'].size(0)} FP16 sequences ({need_bytes / (1024 ** 3):.2f} GiB)", flush=True)
    return packed


def gpu_recompute_running_diff_(seq: torch.Tensor, mask: torch.Tensor, scale: float) -> None:
    """Vectorized causal running-difference recomputation for reversed AIA sequences."""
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
    """Re-baseline ch1 and recompute ch2 after reversing valid frames for AIA order pretraining."""
    b, t_steps, _, _, _ = seq.shape
    valid = mask > 0.5
    has_any = valid.any(dim=1)
    first_idx = valid.to(torch.int64).argmax(dim=1)
    b_idx = torch.arange(b, device=seq.device)
    ref_ch1 = seq[b_idx, first_idx, 1].float().unsqueeze(1)
    re_ch1 = (seq[:, :, 1].float() - ref_ch1).clamp(-6.0, 6.0)
    seq[:, :, 1] = (re_ch1 * (valid & has_any.unsqueeze(1)).to(torch.float32).view(b, t_steps, 1, 1)).to(seq.dtype)
    gpu_recompute_running_diff_(seq, mask, scale=scale)


def _downsample_spatial_np(seq: np.ndarray, target_size: int) -> np.ndarray:
    t, c, h, w = seq.shape
    if h == target_size and w == target_size:
        return seq
    if h % target_size == 0 and w % target_size == 0:
        fh, fw = h // target_size, w // target_size
        return seq.reshape(t, c, target_size, fh, target_size, fw).mean(axis=(3, 5))
    out = torch.nn.functional.interpolate(torch.from_numpy(seq), size=(target_size, target_size), mode="bilinear", align_corners=False)
    return out.numpy()


def _recompute_running_diff_inplace(seq: np.ndarray, mask: np.ndarray, scale: float) -> None:
    prev_idx = None
    for t in range(seq.shape[0]):
        if mask[t] < 0.5:
            seq[t, 2] = 0.0
            continue
        seq[t, 2] = 0.0 if prev_idx is None else np.clip((seq[t, 0] - seq[prev_idx, 0]) / scale, -6.0, 6.0)
        prev_idx = t


class CMESequenceDataset(Dataset):
    """23-step dual-source SDO/AIA 193 A + SOHO/LASCO C2 sequence dataset."""

    def __init__(
        self,
        df: pd.DataFrame,
        events_dir: Path = EVENTS_NPZ_DIR,
        is_train: bool = False,
        img_size: int = 128,
        aug_mode: str = "physics_valid",
        frame_drop_range: tuple[float, float] = (0.10, 0.20),
        aia_modality_drop_prob: float = 0.08,
        mask_out_aia: bool = False,
        speed_mean_std: tuple[float, float] = (6.3, 0.6),
        width_mean_std: tuple[float, float] = (210.0, 90.0),
        preload_in_ram: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.df = df.reset_index(drop=True).copy()
        self.events_dir = Path(events_dir)
        self.is_train = bool(is_train)
        self.img_size = int(img_size)
        self.aug_mode = aug_mode
        self.frame_drop_range = frame_drop_range
        self.aia_modality_drop_prob = float(aia_modality_drop_prob)
        self.mask_out_aia = bool(mask_out_aia)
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

        # Training-fold auxiliary kinematics targets (never used as model input at validation/test)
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

        self._ram_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None
        self._packed_pool: dict | None = None
        self._pool_row_indices: torch.Tensor | None = None
        if preload_in_ram:
            pool_key = (str(self.events_dir.resolve()), self.img_size)
            shared_pool = _GLOBAL_RAM_POOL.setdefault(pool_key, {})
            missing_ids = [cid for cid in self.cdaw_ids if cid not in shared_pool]
            if missing_ids:
                with ThreadPoolExecutor(max_workers=8) as ex:
                    for cid_k, item in tqdm(
                        zip(missing_ids, ex.map(self._read_from_disk, missing_ids)),
                        total=len(missing_ids),
                        desc=f"[Loading sequences ({self.img_size}x{self.img_size})]",
                        unit="event",
                        leave=False,
                        dynamic_ncols=True,
                    ):
                        shared_pool[cid_k] = item
            self._ram_cache = shared_pool
            self._packed_pool = get_or_build_packed_pool(shared_pool, self.cdaw_ids, self.events_dir, self.img_size)
            self._pool_row_indices = torch.tensor(
                [self._packed_pool["id_to_row"][cid] for cid in self.cdaw_ids],
                dtype=torch.long,
            )

    def _read_from_disk(self, cid: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        with np.load(self.events_dir / f"{cid}.npz") as z:
            c2_seq, c2_mask, aia_seq, aia_mask = z["c2_seq"], z["c2_mask"], z["aia_seq"], z["aia_mask"]
        if self.img_size != c2_seq.shape[-1]:
            c2_seq = _downsample_spatial_np(c2_seq.astype(np.float32), self.img_size).astype(np.float16)
            aia_seq = _downsample_spatial_np(aia_seq.astype(np.float32), self.img_size).astype(np.float16)
        return c2_seq, c2_mask, aia_seq, aia_mask

    def __len__(self) -> int:
        return len(self.cdaw_ids)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        cid = self.cdaw_ids[idx]
        if self._ram_cache is not None and cid in self._ram_cache:
            c2_raw, c2_m_raw, aia_raw, aia_m_raw = self._ram_cache[cid]
        else:
            c2_raw, c2_m_raw, aia_raw, aia_m_raw = self._read_from_disk(cid)

        c2_seq = c2_raw.astype(np.float32, copy=True)
        c2_mask = c2_m_raw.astype(np.float32, copy=True)
        aia_seq = aia_raw.astype(np.float32, copy=True)
        aia_mask = aia_m_raw.astype(np.float32, copy=True)

        # Physics-preserving training augmentation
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

        # Used internally when calibrating c2_missing_aia_head on the validation fold
        if not self.is_train and self.mask_out_aia:
            aia_seq[:] = 0.0
            aia_mask[:] = 0.0

        # Active-disk AIA forward/reverse order pair for Stage-1 pretraining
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
            "aia_seq": torch.from_numpy(aia_seq),
            "aia_mask": torch.from_numpy(aia_mask),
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
    """Fixed 1:3 mini-batch sampler (8 positives + 24 negatives per batch, 100% negative coverage/epoch)."""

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
            raise ValueError("Training split must contain both positive and negative events.")
        self.batch_pos = int(batch_pos)
        self.batch_neg = int(batch_neg)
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
    """Vectorized GPU batch loader semantically equivalent to CMESequenceDataset."""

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
                "aia_seq": aia_seq,
                "aia_mask": aia_mask,
                "label": ds._labels_t[idx_t].to(device=device, non_blocking=True),
                "c2_aux_target": ds._c2_aux_targets_t[idx_t].to(device=device, non_blocking=True),
                "c2_aux_valid": ds._c2_aux_valid_t[idx_t].to(device=device, non_blocking=True),
                "is_full_halo": ds._halo_t[idx_t].to(device=device, non_blocking=True),
                "active_disk": ds._active_disk_t[idx_t].to(device=device, dtype=torch.float32, non_blocking=True),
                "aia_order_label": aia_order_label,
                "aia_order_valid": aia_order_valid,
                "aia_rev_seq": aia_rev_seq,
            }
