# -*- coding: utf-8 -*-
"""
带严格完整性防呆校验的数据集构建与缓存校验模块 (src/build_dataset.py)。

修复并强化的安全检查：
  1. 严禁空目录或缺失原始文件静默产出全零 .npz：若 raw_cache_dir 不存在、为空，
     或对齐清单声明 valid==1 的原始帧缺失/损坏，立即抛出异常；
  2. 构建写盘前与训练加载时共用 validate_event_npz_payload() 统一校验：
     - 张量形状与尺寸 (23, 3, H, W)；
     - 完整 23 步窗口内有效 C2 帧数 >= 2；
     - 有效掩膜步必须具有有限时间戳 (np.isfinite) 且图像非异常全零；
     - 无效掩膜步图像张量必须严格为零，数值全部有限无 NaN/Inf；
     - 合法声明的仪器缺测（含 8 例全窗口 AIA 整源缺测）保持明确零掩膜与备用分支兼容。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config import (
    ALIGNMENT_PATH,
    CATALOG_PATH,
    EVENTS_NPZ_DIR,
    FEATURES_PATH,
    IMG_SIZE,
    NUM_TIME_STEPS,
)
from src.preprocess import (
    build_aia_23step_tensor,
    build_lasco_23step_tensor,
    extract_solar_image_features,
)


def validate_event_npz_payload(
    cid: str,
    c2_seq: np.ndarray,
    c2_mask: np.ndarray,
    c2_dt_min: np.ndarray,
    aia_seq: np.ndarray,
    aia_mask: np.ndarray,
    aia_dt_min: np.ndarray,
    has_base: np.ndarray | None = None,
    expected_size: int = IMG_SIZE,
    min_valid_c2_frames: int = 2,
) -> None:
    """严格校验单个事件 23 步双源缓存张量的形状、掩膜、时间戳、有限值与非全零完整性。"""
    exp_seq_shape = (NUM_TIME_STEPS, 3, expected_size, expected_size)
    if c2_seq.shape != exp_seq_shape or aia_seq.shape != exp_seq_shape:
        raise ValueError(
            f"[{cid}] 张量形状非法: c2={c2_seq.shape}, aia={aia_seq.shape}, 期望={exp_seq_shape}"
        )
    for name, arr in (
        ("c2_mask", c2_mask),
        ("aia_mask", aia_mask),
        ("c2_dt_min", c2_dt_min),
        ("aia_dt_min", aia_dt_min),
    ):
        if arr.shape != (NUM_TIME_STEPS,):
            raise ValueError(f"[{cid}] {name} 形状非法: {arr.shape}")
    if has_base is not None and has_base.shape != (2,):
        raise ValueError(f"[{cid}] has_base 形状非法: {has_base.shape}")

    if not np.all(np.isfinite(c2_seq)) or not np.all(np.isfinite(aia_seq)):
        raise ValueError(f"[{cid}] 图像序列包含 NaN 或 Inf 非有限值。")

    c2_valid_idx = np.where(c2_mask > 0)[0]
    aia_valid_idx = np.where(aia_mask > 0)[0]
    if len(c2_valid_idx) < int(min_valid_c2_frames):
        raise ValueError(
            f"[{cid}] 有效 LASCO C2 帧数不足: {len(c2_valid_idx)} < {min_valid_c2_frames}"
        )

    if not np.all(np.isfinite(c2_dt_min[c2_valid_idx])):
        raise ValueError(f"[{cid}] 有效 C2 帧存在非有限曝光时间戳。")
    if len(aia_valid_idx) > 0 and not np.all(np.isfinite(aia_dt_min[aia_valid_idx])):
        raise ValueError(f"[{cid}] 有效 AIA 帧存在非有限曝光时间戳。")

    # 检查有效帧不得为异常全零张量
    c2_frame_max = np.abs(c2_seq[c2_valid_idx].astype(np.float32)).max(axis=(1, 2, 3))
    if np.any(c2_frame_max <= 1e-6):
        raise ValueError(f"[{cid}] 检测到有效掩膜下的异常全零 C2 图像帧。")

    if len(aia_valid_idx) > 0:
        aia_frame_max = np.abs(aia_seq[aia_valid_idx].astype(np.float32)).max(axis=(1, 2, 3))
        if np.any(aia_frame_max <= 1e-6):
            raise ValueError(f"[{cid}] 检测到有效掩膜下的异常全零 AIA 图像帧。")


def _load_raw_npz_strict(
    raw_cache_dir: Path,
    relpath: str | float | None,
    is_aia: bool,
    must_exist: bool,
    cid: str,
) -> tuple[np.ndarray | None, float | None, float]:
    """读取单帧原始 256×256 定标缓存；当清单声明存在但文件缺失或损坏时硬报错。"""
    if not isinstance(relpath, str) or not relpath.strip() or relpath.strip().lower() == "nan":
        if must_exist:
            raise FileNotFoundError(f"[{cid}] 清单声明有效帧但路径为空。")
        return None, None, 0.0

    p = raw_cache_dir / relpath.strip()
    if not p.exists():
        if must_exist:
            raise FileNotFoundError(f"[{cid}] 原始帧文件缺失: {p}")
        return None, None, 0.0

    with np.load(p) as z:
        if "values" not in z:
            raise ValueError(f"[{cid}] 原始缓存缺少 'values' 键: {p}")
        arr = z["values"].astype(np.float32)

    if arr.ndim != 2 or arr.shape[0] < 64 or arr.shape[1] < 64:
        raise ValueError(f"[{cid}] 原始帧尺寸异常 {arr.shape}: {p}")
    if not np.any(np.isfinite(arr)) or float(np.nanmax(np.abs(arr))) <= 0.0:
        raise ValueError(f"[{cid}] 原始帧全零或无有限像素: {p}")

    r_sun_256, b0_deg = None, 0.0
    if is_aia:
        jp = p.with_suffix(".json")
        if jp.exists():
            meta = json.loads(jp.read_text(encoding="utf-8", errors="ignore"))
            r_sun_256 = meta.get("r_sun_px_256")
            b0_deg = float(meta.get("hglt_obs") or 0.0)
    return arr, r_sun_256, b0_deg


def build_single_event_from_raw(task: dict) -> dict:
    """从原始单帧定标缓存构建单个事件 23 步双源 NPZ，并执行严格完整性校验。"""
    cid: str = task["cdaw_id"]
    rows: list[dict] = sorted(task["rows"], key=lambda r: int(r["grid_step_idx"]))
    raw_cache_dir = Path(task["raw_cache_dir"])
    out_npz = Path(task["out_npz"])
    img_size: int = int(task.get("img_size", IMG_SIZE))
    overwrite: bool = bool(task.get("overwrite", False))

    if len(rows) != NUM_TIME_STEPS:
        raise ValueError(f"[{cid}] 对齐清单步数异常: {len(rows)} != {NUM_TIME_STEPS}")

    if out_npz.exists() and not overwrite:
        with np.load(out_npz) as z:
            c2_seq = z["c2_seq"].astype(np.float32)
            c2_mask = z["c2_mask"]
            c2_dt = z["c2_dt_min"]
            aia_seq = z["aia_seq"].astype(np.float32)
            aia_mask = z["aia_mask"]
            aia_dt = z["aia_dt_min"]
            has_base = z["has_base"] if "has_base" in z else None
        validate_event_npz_payload(
            cid, c2_seq, c2_mask, c2_dt, aia_seq, aia_mask, aia_dt, has_base, expected_size=img_size
        )
        feats = extract_solar_image_features(c2_seq, c2_mask, c2_dt, aia_seq, aia_mask)
        feats["cdaw_id"] = cid
        return {"ok": True, "skipped": True, "cdaw_id": cid, "feats": feats}

    if not raw_cache_dir.exists():
        raise FileNotFoundError(f"原始图像目录不存在: {raw_cache_dir}")

    r0 = rows[0]
    has_c2_b_decl = isinstance(r0.get("c2_base_npz_relpath"), str) and bool(str(r0.get("c2_base_npz_relpath")).strip())
    has_aia_b_decl = isinstance(r0.get("aia_base_npz_relpath"), str) and bool(str(r0.get("aia_base_npz_relpath")).strip())

    c2_base_arr, _, _ = _load_raw_npz_strict(
        raw_cache_dir, r0.get("c2_base_npz_relpath"), is_aia=False, must_exist=has_c2_b_decl, cid=cid
    )
    aia_base_arr, aia_base_r, aia_base_b0 = _load_raw_npz_strict(
        raw_cache_dir, r0.get("aia_base_npz_relpath"), is_aia=True, must_exist=has_aia_b_decl, cid=cid
    )

    c2_frames, c2_rels = [], []
    aia_frames, aia_rels, aia_rs, aia_b0s = [], [], [], []
    for r in rows:
        if int(r["c2_valid"]) == 1:
            arr_c, _, _ = _load_raw_npz_strict(
                raw_cache_dir, r.get("c2_npz_relpath"), is_aia=False, must_exist=True, cid=cid
            )
            c2_frames.append(arr_c)
            c2_rels.append(float(r["c2_rel_min"]))
        else:
            c2_frames.append(None)
            c2_rels.append(None)

        if int(r["aia_valid"]) == 1:
            arr_a, r_a, b0_a = _load_raw_npz_strict(
                raw_cache_dir, r.get("aia_npz_relpath"), is_aia=True, must_exist=True, cid=cid
            )
            aia_frames.append(arr_a)
            aia_rels.append(float(r["aia_rel_min"]))
            aia_rs.append(r_a)
            aia_b0s.append(b0_a)
        else:
            aia_frames.append(None)
            aia_rels.append(None)
            aia_rs.append(None)
            aia_b0s.append(0.0)

    c2_seq, c2_mask, c2_dt = build_lasco_23step_tensor(
        c2_frames, c2_rels, c2_base_arr, r0.get("c2_base_rel_min"), img_size=img_size
    )
    aia_seq, aia_mask, aia_dt = build_aia_23step_tensor(
        aia_frames, aia_rels, aia_rs, aia_b0s,
        aia_base_arr, r0.get("aia_base_rel_min"), aia_base_r, aia_base_b0, img_size=img_size
    )
    has_base = np.array([1 if c2_base_arr is not None else 0, 1 if aia_base_arr is not None else 0], dtype=np.uint8)

    # 校验掩膜与清单 100% 一致
    decl_c2 = np.array([int(r["c2_valid"]) for r in rows], dtype=np.uint8)
    decl_aia = np.array([int(r["aia_valid"]) for r in rows], dtype=np.uint8)
    if not np.array_equal(c2_mask, decl_c2) or not np.array_equal(aia_mask, decl_aia):
        raise ValueError(f"[{cid}] 构建后掩膜与对齐清单不一致！")

    validate_event_npz_payload(
        cid, c2_seq, c2_mask, c2_dt, aia_seq, aia_mask, aia_dt, has_base, expected_size=img_size
    )

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_npz.parent / f".{cid}.{os.getpid()}.tmp.npz"
    np.savez_compressed(
        tmp_npz,
        c2_seq=c2_seq.astype(np.float16),
        c2_mask=c2_mask.astype(np.uint8),
        c2_dt_min=c2_dt.astype(np.float32),
        aia_seq=aia_seq.astype(np.float16),
        aia_mask=aia_mask.astype(np.uint8),
        aia_dt_min=aia_dt.astype(np.float32),
        has_base=has_base,
    )
    tmp_npz.replace(out_npz)

    feats = extract_solar_image_features(c2_seq, c2_mask, c2_dt, aia_seq, aia_mask)
    feats["cdaw_id"] = cid
    return {"ok": True, "skipped": False, "cdaw_id": cid, "feats": feats}


def build_all_events(
    raw_root: Path,
    out_npz_dir: Path = EVENTS_NPZ_DIR,
    alignment_path: Path = ALIGNMENT_PATH,
    catalog_path: Path = CATALOG_PATH,
    features_out: Path = FEATURES_PATH,
    workers: int = 4,
    overwrite: bool = False,
) -> None:
    """批量构建并严格校验全部事件缓存；若 raw_root 为空或缺失直接报错拒绝。"""
    if not raw_root.exists() or not any(raw_root.iterdir()):
        raise FileNotFoundError(f"原始图像目录不存在或为空，拒绝构建: {raw_root}")

    cat = pd.read_csv(catalog_path)
    al = pd.read_csv(alignment_path)
    grouped = {cid: grp.to_dict(orient="records") for cid, grp in al.groupby("cdaw_id", sort=False)}

    tasks = []
    for cid in cat["cdaw_id"].astype(str):
        if cid not in grouped:
            raise KeyError(f"事件 {cid} 在对齐清单中缺失。")
        tasks.append({
            "cdaw_id": cid,
            "rows": grouped[cid],
            "raw_cache_dir": str(raw_root),
            "out_npz": str(out_npz_dir / f"{cid}.npz"),
            "img_size": IMG_SIZE,
            "overwrite": overwrite,
        })

    feats_list = []
    if workers <= 1:
        for t in tqdm(tasks, desc="Building & validating NPZ"):
            res = build_single_event_from_raw(t)
            feats_list.append(res["feats"])
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(build_single_event_from_raw, t) for t in tasks]
            for fut in tqdm(as_completed(futs), total=len(futs), desc="Building & validating NPZ"):
                res = fut.result()
                feats_list.append(res["feats"])

    feat_df = pd.DataFrame(feats_list)
    feat_df.to_csv(features_out, index=False, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or verify 23-step dual-source NPZ cache with strict guards.")
    parser.add_argument("--raw-root", type=str, default="", help="Path to raw 256x256 calibrated frame directory.")
    parser.add_argument("--verify-existing", action="store_true", help="Verify all 2,542 existing events_npz files.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.verify_existing:
        cat = pd.read_csv(CATALOG_PATH)
        for cid in tqdm(cat["cdaw_id"].astype(str), desc="Verifying existing NPZ cache"):
            p = EVENTS_NPZ_DIR / f"{cid}.npz"
            if not p.exists():
                raise FileNotFoundError(f"缺少缓存文件: {p}")
            with np.load(p) as z:
                validate_event_npz_payload(
                    cid,
                    z["c2_seq"],
                    z["c2_mask"],
                    z["c2_dt_min"],
                    z["aia_seq"],
                    z["aia_mask"],
                    z["aia_dt_min"],
                    z["has_base"] if "has_base" in z else None,
                )
        print(f"[OK] 全部 {len(cat)} 个 NPZ 缓存通过严格完整性核验。")
        return

    if not args.raw_root:
        raise ValueError("必须指定 --raw-root 构建新数据，或使用 --verify-existing 核验现有缓存。")
    build_all_events(Path(args.raw_root), workers=args.workers, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
