# -*- coding: utf-8 -*-
"""
多核并行数据集构建脚本 (build_dataset.py)
功能：
  1. 扫描本地已定标的 256×256 单帧图像库与 data/alignment_23step.csv.gz 23 步配对清单；
  2. 过滤通过最低质检的全部 2,542 例晕状 CME（含 186/186 到地正样本），生成：
     - data/catalog.csv
     - data/alignment_23step.csv.gz
     - data/events_npz/<cdaw_id>.npz（仅 12 分钟 23 步主集，128×128 float16 压缩）
     - data/image_features.csv（自动图像物理统计特征 + 活跃日面标记）
  3. 自动抽检绘制 8 例代表性事件（4 正面命中 + 4 背面未到地）预处理核验图至 output/qc_images/。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import tarfile
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config import (
    ALIGNMENT_PATH,
    CATALOG_PATH,
    DATA_DIR,
    EVENTS_NPZ_DIR,
    FEATURES_PATH,
    PROJECT_ROOT,
    QC_IMAGES_DIR,
    RAW_SOURCE_ROOT,
    ensure_output_dirs,
)
from src.preprocess import (
    build_aia_23step_tensor,
    build_lasco_23step_tensor,
    extract_solar_image_features,
)


def _load_raw_npz_and_geom(raw_cache_dir: Path, relpath: str | float | None, is_aia: bool) -> tuple[np.ndarray | None, float | None, float]:
    """读取单张 256×256 原始 NPZ（及 AIA 的 JSON 视半径与 B0 角）。"""
    if not isinstance(relpath, str) or not relpath.strip():
        return None, None, 0.0
    p = raw_cache_dir / relpath.strip()
    if not p.exists():
        return None, None, 0.0
    try:
        with np.load(p) as z:
            arr = z["values"].astype(np.float32)
        r_sun_256, b0_deg = None, 0.0
        if is_aia:
            jp = p.with_suffix(".json")
            if jp.exists():
                meta = json.loads(jp.read_text(encoding="utf-8", errors="ignore"))
                r_sun_256 = meta.get("r_sun_px_256")
                b0_deg = float(meta.get("hglt_obs") or 0.0)
        return arr, r_sun_256, b0_deg
    except Exception:
        return None, None, 0.0


def _process_single_event_worker(task: dict) -> dict:
    """子进程工作函数：完成单个事件的 23 步双源去自转/差分预处理、float16 压缩写盘与统计特征提取。"""
    cid: str = task["cdaw_id"]
    rows: list[dict] = task["rows"]
    raw_cache_dir = Path(task["raw_cache_dir"])
    out_npz = Path(task["out_npz"])
    img_size: int = int(task["img_size"])
    overwrite: bool = bool(task["overwrite"])

    # 断点续传：若目标文件已完整存在且不强制覆盖，直接读取已落盘数组提取统计特征
    if out_npz.exists() and not overwrite:
        try:
            with np.load(out_npz) as z:
                c2_seq = z["c2_seq"].astype(np.float32)
                c2_mask = z["c2_mask"]
                c2_dt = z["c2_dt_min"]
                aia_seq = z["aia_seq"].astype(np.float32)
                aia_mask = z["aia_mask"]
            feats = extract_solar_image_features(c2_seq, c2_mask, c2_dt, aia_seq, aia_mask)
            feats["cdaw_id"] = cid
            return {
                "ok": True,
                "skipped": True,
                "cdaw_id": cid,
                "bytes": out_npz.stat().st_size,
                "c2_valid": int(c2_mask.sum()),
                "aia_valid": int(aia_mask.sum()),
                "feats": feats,
            }
        except Exception:
            pass

    rows_sorted = sorted(rows, key=lambda r: int(r["grid_step_idx"]))
    r0 = rows_sorted[0]

    # 1. 读取爆发前安静参考图
    c2_base_arr, _, _ = _load_raw_npz_and_geom(raw_cache_dir, r0.get("c2_base_npz_relpath"), is_aia=False)
    c2_base_rel = r0.get("c2_base_rel_min")
    aia_base_arr, aia_base_r, aia_base_b0 = _load_raw_npz_and_geom(raw_cache_dir, r0.get("aia_base_npz_relpath"), is_aia=True)
    aia_base_rel = r0.get("aia_base_rel_min")

    # 2. 读取 23 个时间步双源帧
    c2_frames, c2_rels = [], []
    aia_frames, aia_rels, aia_rs, aia_b0s = [], [], [], []
    for r in rows_sorted:
        if int(r["c2_valid"]) == 1:
            arr_c, _, _ = _load_raw_npz_and_geom(raw_cache_dir, r.get("c2_npz_relpath"), is_aia=False)
            c2_frames.append(arr_c)
            c2_rels.append(r.get("c2_rel_min"))
        else:
            c2_frames.append(None)
            c2_rels.append(None)

        if int(r["aia_valid"]) == 1:
            arr_a, r_a, b0_a = _load_raw_npz_and_geom(raw_cache_dir, r.get("aia_npz_relpath"), is_aia=True)
            aia_frames.append(arr_a)
            aia_rels.append(r.get("aia_rel_min"))
            aia_rs.append(r_a)
            aia_b0s.append(b0_a)
        else:
            aia_frames.append(None)
            aia_rels.append(None)
            aia_rs.append(None)
            aia_b0s.append(0.0)

    c2_seq, c2_mask, c2_dt = build_lasco_23step_tensor(
        c2_frames, c2_rels, c2_base_arr, c2_base_rel, img_size=img_size
    )
    aia_seq, aia_mask, aia_dt = build_aia_23step_tensor(
        aia_frames, aia_rels, aia_rs, aia_b0s,
        aia_base_arr, aia_base_rel, aia_base_r, aia_base_b0, img_size=img_size
    )
    has_base = np.array([1 if c2_base_arr is not None else 0, 1 if aia_base_arr is not None else 0], dtype=np.uint8)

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
    return {
        "ok": True,
        "skipped": False,
        "cdaw_id": cid,
        "bytes": out_npz.stat().st_size,
        "c2_valid": int(c2_mask.sum()),
        "aia_valid": int(aia_mask.sum()),
        "feats": feats,
    }


def save_qc_preview_figures(catalog: pd.DataFrame, feat_df: pd.DataFrame) -> None:
    """自动抽样 4 例正面强到地正样本 + 4 例背面全晕负样本，绘制双源 23 步演化预览图存入 output/qc_images/。"""
    QC_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    merged = catalog.merge(feat_df, on="cdaw_id", how="inner")

    pos_samples = merged[(merged["is_hit_all_members"] == 1) & (merged["c2_valid_ratio"] >= 0.85)].sort_values(
        "dst_nt", ascending=True
    ).head(4)
    neg_samples = merged[
        (merged["is_hit_all_members"] == 0)
        & (merged["is_full_halo"] == 1)
        & (merged["aia_is_active_disk"] == 0)
        & (merged["c2_valid_ratio"] >= 0.85)
    ].sort_values("cdaw_linear_speed_kms", ascending=False).head(4)

    sample_df = pd.concat([pos_samples, neg_samples], ignore_index=True)
    snap_steps = [0, 2, 5, 8, 12, 17, 22]  # -24, 0, +36, +72, +120, +180, +240 min

    for _, row in sample_df.iterrows():
        cid = row["cdaw_id"]
        npz_path = EVENTS_NPZ_DIR / f"{cid}.npz"
        if not npz_path.exists():
            continue
        with np.load(npz_path) as z:
            c2_seq = z["c2_seq"].astype(np.float32)
            c2_mask = z["c2_mask"]
            aia_seq = z["aia_seq"].astype(np.float32)
            aia_mask = z["aia_mask"]

        fig, axes = plt.subplots(4, len(snap_steps), figsize=(15.5, 8.8), constrained_layout=True)
        tag = "Earth-Hit Positive" if int(row["is_hit_all_members"]) == 1 else "Backside Halo Negative"
        fig.suptitle(
            f"{cid} | {row['t0_utc']} | {tag} | Width={row['width_deg']:.0f} deg, V={row['cdaw_linear_speed_kms']:.0f} km/s, "
            f"ActiveDisk={int(row['aia_is_active_disk'])}",
            fontsize=11,
            fontweight="bold",
        )
        row_titles = ["LASCO C2 logI", "LASCO C2 BDI", "AIA 193 logI", "AIA BaseRatio"]
        for col_i, si in enumerate(snap_steps):
            t_min = -24 + 12 * si
            axes[0, col_i].imshow(c2_seq[si, 0], cmap="gray", vmin=-2.5, vmax=3.5)
            axes[1, col_i].imshow(c2_seq[si, 1], cmap="RdBu_r", vmin=-3.5, vmax=3.5)
            axes[2, col_i].imshow(aia_seq[si, 0], cmap="afmhot", vmin=-2.5, vmax=3.5)
            axes[3, col_i].imshow(aia_seq[si, 1], cmap="PuOr_r", vmin=-3.0, vmax=3.0)
            axes[0, col_i].set_title(f"{t_min:+d}m (C2:{c2_mask[si]} AIA:{aia_mask[si]})", fontsize=9)
            for r_i in range(4):
                axes[r_i, col_i].set_xticks([])
                axes[r_i, col_i].set_yticks([])
                if col_i == 0:
                    axes[r_i, col_i].set_ylabel(row_titles[r_i], fontsize=9, fontweight="bold")

        out_png = QC_IMAGES_DIR / f"qc_{'pos' if int(row['is_hit_all_members']) == 1 else 'neg'}_{cid}.png"
        fig.savefig(out_png, dpi=160)
        plt.close(fig)


def pack_data_tar_for_upload(tar_path: Path) -> None:
    """将 data/ 完整目录以零重复压缩 (USTAR/PAX 无损直存) 打包为单一 .tar 归档文件，便于跨服务器高速传输与解压。"""
    files_to_pack = sorted([p for p in DATA_DIR.rglob("*") if p.is_file() and not p.name.startswith(".")])
    total_bytes = sum(p.stat().st_size for p in files_to_pack)
    tmp_tar = tar_path.with_suffix(".tar.tmp")
    with tarfile.open(tmp_tar, mode="w") as tf, tqdm(
        total=total_bytes,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        desc="[打包上传单文件 CoroEvoCast_data_128_fp16.tar]",
        dynamic_ncols=True,
    ) as pbar:
        for p in files_to_pack:
            arcname = p.relative_to(PROJECT_ROOT).as_posix()  # data/...
            tf.add(p, arcname=arcname)
            pbar.update(p.stat().st_size)
    tmp_tar.replace(tar_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 CoroEvoCast 23 步 128×128 float16 压缩主数据集")
    parser.add_argument("--raw-root", type=str, default=str(RAW_SOURCE_ROOT), help="只读原始 256×256 数据工程根目录")
    parser.add_argument("--img-size", type=int, default=128, help="保存的空间分辨率（默认 128）")
    parser.add_argument("--workers", type=int, default=min(4, max(1, os.cpu_count() or 4)), help="多进程并发核数")
    parser.add_argument("--overwrite", action="store_true", help="强制重新生成已有事件 NPZ")
    parser.add_argument("--pack-tar", action="store_true", help="生成后可选打包单文件 .tar 便于跨机传输")
    parser.add_argument("--limit", type=int, default=0, help="调试用：仅处理前 N 个事件")
    args = parser.parse_args()

    ensure_output_dirs()
    EVENTS_NPZ_DIR.mkdir(parents=True, exist_ok=True)

    raw_root = Path(args.raw_root)
    raw_cache_dir = raw_root / "data" / "raw_npz_256" if (raw_root / "data" / "raw_npz_256").exists() else raw_root
    if CATALOG_PATH.exists() and ALIGNMENT_PATH.exists():
        cat_valid = pd.read_csv(CATALOG_PATH)
        manifest_all = pd.read_csv(ALIGNMENT_PATH, low_memory=False)
    else:
        src_catalog_p = raw_root / "tables" / "master_catalog_2010_2026.csv"
        src_manifest_p = raw_root / "tables" / "aligned_grid_23step_manifest.csv.gz"
        src_qc_p = raw_root / "audit" / "final_event_completeness_2543.csv"
        if not src_manifest_p.exists():
            raise FileNotFoundError(f"未找到原始 23 步对齐清单: {src_manifest_p}")
        cat_all = pd.read_csv(src_catalog_p)
        qc_df = pd.read_csv(src_qc_p)[["cdaw_id", "passes_min_qc", "n_c2_23", "c2_span_min_23", "n_aia_23", "has_c2_base_48_24", "has_aia_base_60m"]]
        cat_merged = cat_all.merge(qc_df, on="cdaw_id", how="inner")
        cat_valid = cat_merged[cat_merged["passes_min_qc"] == True].copy().reset_index(drop=True)  # noqa: E712
        cat_valid = cat_valid.rename(columns={"protocol_a_split": "sc_split", "protocol_a_inner_fold": "sc24_inner_fold", "protocol_b_fold": "cv5_fold"})
        manifest_all = pd.read_csv(src_manifest_p, low_memory=False)

    print("[1/4] 读取主目录与 23 步双源对齐总表...", flush=True)
    if args.limit > 0:
        cat_valid = cat_valid.head(args.limit).copy()

    valid_ids = set(cat_valid["cdaw_id"].tolist())
    manifest_valid = manifest_all[manifest_all["cdaw_id"].isin(valid_ids)].copy()

    if args.limit == 0 and (not CATALOG_PATH.exists() or not ALIGNMENT_PATH.exists()):
        cat_valid.to_csv(CATALOG_PATH, index=False, encoding="utf-8")
        manifest_valid.to_csv(ALIGNMENT_PATH, index=False, compression="gzip")
        print(
            f"  -> 已保存总表: {CATALOG_PATH.name} ({len(cat_valid):,} 例, 命中正例={int(cat_valid['is_hit_all_members'].sum())}) | "
            f"{ALIGNMENT_PATH.name} ({len(manifest_valid):,} 行)",
            flush=True,
        )

    # 按事件打包任务
    grouped = {cid: grp.to_dict("records") for cid, grp in manifest_valid.groupby("cdaw_id", sort=False)}
    tasks = [
        {
            "cdaw_id": cid,
            "rows": grouped[cid],
            "raw_cache_dir": str(raw_cache_dir),
            "out_npz": str(EVENTS_NPZ_DIR / f"{cid}.npz"),
            "img_size": args.img_size,
            "overwrite": args.overwrite,
        }
        for cid in cat_valid["cdaw_id"].tolist()
        if cid in grouped
    ]

    print(f"[2/4] 启动 {args.workers} 核并行构建 23 步 {args.img_size}×{args.img_size} float16 压缩序列 (共 {len(tasks):,} 例)...", flush=True)
    t0 = time.time()
    total_bytes = 0
    sum_c2_valid, sum_aia_valid = 0, 0
    feat_rows: list[dict] = []

    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        with tqdm(total=len(tasks), desc="[构建 23步 128x128 fp16 主集]", unit="例", dynamic_ncols=True, mininterval=2.0) as pbar:
            for idx, res in enumerate(pool.map(_process_single_event_worker, tasks, chunksize=8), 1):
                total_bytes += int(res["bytes"])
                sum_c2_valid += int(res["c2_valid"])
                sum_aia_valid += int(res["aia_valid"])
                feat_rows.append(res["feats"])
                pbar.update(1)
                if idx % 25 == 0 or idx == len(tasks):
                    c2_pct = sum_c2_valid / float(idx * 23) * 100.0
                    aia_pct = sum_aia_valid / float(idx * 23) * 100.0
                    gb_now = total_bytes / (1024**3)
                    pbar.set_postfix_str(f"C2={c2_pct:.1f}% AIA={aia_pct:.1f}% 体积={gb_now:.2f}GB")

    # 按 catalog 顺序对齐保存图像统计特征表
    feat_df = pd.DataFrame(feat_rows)
    order_map = {cid: i for i, cid in enumerate(cat_valid["cdaw_id"].tolist())}
    feat_df["_ord"] = feat_df["cdaw_id"].map(order_map)
    feat_df = feat_df.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
    if args.limit == 0:
        feat_df.to_csv(FEATURES_PATH, index=False, encoding="utf-8")

    elapsed_m = (time.time() - t0) / 60.0
    active_cnt = int(feat_df["aia_is_active_disk"].sum())
    print(
        f"[3/4] 数据集与特征表落盘完成！耗时={elapsed_m:.2f} min | 总压缩体积={total_bytes/(1024**3):.2f} GB | "
        f"AIA 活跃日面子集={active_cnt}/{len(feat_df)} ({active_cnt/max(1,len(feat_df))*100:.1f}%)",
        flush=True,
    )

    print("[4/4] 生成正/背面典型事件预处理质量核验图 -> output/qc_images/ ...", flush=True)
    save_qc_preview_figures(cat_valid, feat_df)

    if args.pack_tar and args.limit == 0:
        tar_out = PROJECT_ROOT.parent / "CoroEvoCast_data_128_fp16.tar"
        pack_data_tar_for_upload(tar_out)
        print(f"单文件高速上传包已就绪: {tar_out} ({tar_out.stat().st_size/(1024**3):.2f} GB)", flush=True)


if __name__ == "__main__":
    main()
