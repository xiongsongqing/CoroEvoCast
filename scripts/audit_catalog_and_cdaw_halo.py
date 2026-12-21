# -*- coding: utf-8 -*-
"""
独立全库目录、时间对齐、外部 NASA CDAW 官方全晕源区与分区隔离审计脚本
(scripts/audit_catalog_and_cdaw_halo.py)

注意：本脚本属于独立的阶段 1 数据与标签审计工具，与模型训练/多轮选型入口物理分离。
功能：
  1. 解析 NASA CDAW Halo CME 官方目录 (raw_cdaw_halo.html)，按首现时间匹配全库 610 例全晕 CME，
     严格划分 strict_backside (Backside/Backside?/|lon|>90°)、limb_90b (*90b)、exact_90 (|lon|==90°)、
     frontside (|lon|<90°) 与 unknown，并标记跨目录冲突记录（如 CDAW_TXT_021946），
     生成 data/cdaw_halo_external_sources.csv；
  2. 对账 2,542 例宽角目录、186 例阳性成员、151 例代表源、115 例严格孤立单源、36 例非严格单源
     （核查单候选不确定关联如 RC_20190516T2300 及平局候选）、18 例 >30 min 匹配偏差阳性、
     264 例模糊太阳端负样本与 109 个未匹配 RC 编号构成；
  3. 核查 alignment_23step.csv.gz 中 AIA 数据源构成 (aia.synoptic vs aia.lev1_euv_12s)、
     23 步曝光时间戳与掩膜完整性，以及六个窗口截止时刻附近的网格配对边界；
  4. 严格核验分区物理隔离（burst_group_id、rc_event_ids、图像文件与参考背景帧是否跨分区）；
  5. 输出物理分离的训练开发清单 data/splits/catalog_historical_sc24.csv (N=1,439)
     与后期外推清单 data/splits/catalog_chronological_sc25.csv (N=1,103)，供训练入口严格物理隔离使用。
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import urllib.request

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SPLITS_DIR = DATA_DIR / "splits"
REPORTS_DIR = ROOT / "reports"


def parse_heliographic_source(loc_raw: str) -> tuple[str, float | None, float | None]:
    """
    将 NASA CDAW Halo 目录中的 Source Location 字段分类为：
      - strict_backside : 'Backside', 'Backside?', 或经度 |lon| > 90°
      - limb_90b        : 形如 'SE90b', 'NW90b', 'N90b', 'W90b', 'S20E90b' 等边缘偏后标记
      - exact_90        : 经度恰好 |lon| == 90° 且不带 'b'
      - frontside       : 明确日面经纬度且 |lon| < 90°
      - unknown         : '---'、空值或无法解析
    返回: (category, lat_deg, lon_deg)
    """
    s = str(loc_raw or "").strip()
    s_clean = re.sub(r"\s+", "", s)
    low = s_clean.lower()

    if not s_clean or s_clean in ("---", "--", "-", "????", "??", "al"):
        return "unknown", None, None

    if "back" in low:
        return "strict_backside", None, None

    if low.endswith("90b"):
        m_lat = re.match(r"^([NS])(\d{1,2})([EW])90b$", s_clean, flags=re.I)
        if m_lat:
            lat = float(m_lat.group(2)) * (1.0 if m_lat.group(1).upper() == "N" else -1.0)
            lon = 90.0 * (1.0 if m_lat.group(3).upper() == "W" else -1.0)
            return "limb_90b", lat, lon
        return "limb_90b", None, None

    m = re.match(r"^([NS])(\d{1,2})([EW])(\d{1,3})([bB?]*)$", s_clean)
    if m:
        ns, lat_s, ew, lon_s, suffix = m.groups()
        lat = float(lat_s) * (1.0 if ns.upper() == "N" else -1.0)
        lon_abs = float(lon_s)
        lon = lon_abs * (1.0 if ew.upper() == "W" else -1.0)
        if "b" in suffix.lower():
            return ("strict_backside" if lon_abs > 90.0 else "limb_90b"), lat, lon
        if lon_abs > 90.0:
            return "strict_backside", lat, lon
        if lon_abs == 90.0:
            return "exact_90", lat, lon
        return "frontside", lat, lon

    return "unknown", None, None


def load_or_fetch_cdaw_halo_table(html_cache: Path) -> pd.DataFrame:
    """读取本地缓存或从 NASA CDAW 官网抓取 Halo CME 目录表格。"""
    if not html_cache.exists() or html_cache.stat().st_size < 100_000:
        url = "https://cdaw.gsfc.nasa.gov/CME_list/halo/halo.html"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        data = urllib.request.urlopen(req, timeout=45).read()
        html_cache.parent.mkdir(parents=True, exist_ok=True)
        html_cache.write_bytes(data)

    txt = html_cache.read_text(encoding="utf-8", errors="ignore")
    trs = re.findall(r"<tr[^>]*>(.*?)</tr>", txt, flags=re.S | re.I)

    rows = []
    for tr in trs:
        tds = re.findall(r"<td[^>]*>(.*?)</td>", tr, flags=re.S | re.I)
        if len(tds) < 7:
            continue
        cells = [re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", c)).strip() for c in tds]
        date_s, time_s = cells[0], cells[1]
        if not re.match(r"^\d{4}/\d{2}/\d{2}$", date_s) or not re.match(r"^\d{2}:\d{2}:\d{2}$", time_s):
            continue
        dt_utc = pd.to_datetime(f"{date_s.replace('/', '-')}T{time_s}Z", utc=True, errors="coerce")
        if pd.isna(dt_utc):
            continue
        src_loc = cells[6]
        cat_loc, lat_v, lon_v = parse_heliographic_source(src_loc)
        rows.append({
            "halo_t0_utc": dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "halo_t0_epoch_s": int(dt_utc.value // 10**9),
            "apparent_speed_raw": cells[2],
            "space_speed_raw": cells[3],
            "accel_raw": cells[4],
            "mpa_raw": cells[5],
            "cdaw_source_location": src_loc,
            "source_category": cat_loc,
            "source_lat_deg": lat_v,
            "source_lon_deg": lon_v,
            "xray_importance": cells[7] if len(cells) > 7 else "",
            "flare_onset": cells[8] if len(cells) > 8 else "",
        })
    return pd.DataFrame(rows).sort_values("halo_t0_epoch_s").reset_index(drop=True)


def match_full_halos(cat_df: pd.DataFrame, halo_df: pd.DataFrame, max_tol_min: float = 15.0) -> pd.DataFrame:
    """将 catalog.csv 中全部 610 例全晕 CME 与官方 NASA CDAW Halo 目录按首现时间精确配对。"""
    fh = cat_df[cat_df["is_full_halo"].astype(int) == 1].copy().reset_index(drop=True)
    fh_dt = pd.to_datetime(fh["t0_utc"], utc=True)
    fh_ts = (fh_dt.astype("int64") // 10**9).to_numpy()
    halo_ts = halo_df["halo_t0_epoch_s"].to_numpy()

    matched_rows = []
    for i, row in fh.iterrows():
        t_s = int(fh_ts[i])
        pos = int(np.searchsorted(halo_ts, t_s))
        best_j, best_diff_s = -1, 10**9
        for cand_j in (pos - 1, pos, pos + 1):
            if 0 <= cand_j < len(halo_ts):
                ds = abs(int(halo_ts[cand_j]) - t_s)
                if ds < best_diff_s:
                    best_diff_s = ds
                    best_j = cand_j

        diff_min = best_diff_s / 60.0
        if best_j >= 0 and diff_min <= max_tol_min:
            hrow = halo_df.iloc[best_j]
            src_loc = hrow["cdaw_source_location"]
            src_cat = hrow["source_category"]
            lat_v = hrow["source_lat_deg"]
            lon_v = hrow["source_lon_deg"]
            xray_v = hrow["xray_importance"]
            halo_utc = hrow["halo_t0_utc"]
            matched_flag = 1
        else:
            src_loc = ""
            src_cat = "unmatched_in_halo_table"
            lat_v, lon_v = None, None
            xray_v = ""
            halo_utc = ""
            matched_flag = 0

        is_hit = int(row["is_hit_all_members"])
        conflict_flag = int(is_hit == 1 and src_cat in ("strict_backside", "limb_90b"))
        matched_rows.append({
            "cdaw_id": row["cdaw_id"],
            "t0_utc": row["t0_utc"],
            "sc_split": row["sc_split"],
            "is_hit_all_members": is_hit,
            "is_hit_primary_any": int(row["is_hit_primary_any"]),
            "is_hit_strict_single": int(row["is_hit_strict_single"]),
            "rc_event_ids": str(row.get("rc_event_ids", "") or ""),
            "halo_catalog_matched": matched_flag,
            "halo_catalog_t0_utc": halo_utc,
            "halo_match_diff_sec": round(float(best_diff_s), 1) if matched_flag else np.nan,
            "cdaw_source_location": src_loc,
            "external_source_category": src_cat,
            "is_strict_backside_ext": int(src_cat == "strict_backside"),
            "is_backside_or_90b_ext": int(src_cat in ("strict_backside", "limb_90b")),
            "source_lat_deg": lat_v,
            "source_lon_deg": lon_v,
            "xray_importance": xray_v,
            "cross_catalog_conflict": conflict_flag,
        })
    return pd.DataFrame(matched_rows)


def main() -> None:
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    cat = pd.read_csv(DATA_DIR / "catalog.csv")
    feats = pd.read_csv(DATA_DIR / "image_features.csv")
    align = pd.read_csv(DATA_DIR / "alignment_23step.csv.gz")
    rc_audit_path = DATA_DIR / "rc_matching_audit.csv"
    rc_audit = pd.read_csv(rc_audit_path) if rc_audit_path.exists() else pd.DataFrame()

    # 1. 构建外部 NASA CDAW Halo CME 官方源区验证表
    halo_raw_df = load_or_fetch_cdaw_halo_table(DATA_DIR / "raw_cdaw_halo.html")
    ext_halo_df = match_full_halos(cat, halo_raw_df)
    ext_out_path = DATA_DIR / "cdaw_halo_external_sources.csv"
    ext_halo_df.to_csv(ext_out_path, index=False, encoding="utf-8")

    # 2. 生成物理分离的历史期与后期清单（供训练开发严格隔离）
    sc24_df = cat[cat["sc_split"] == "trainval_sc24"].copy().reset_index(drop=True)
    sc25_df = cat[cat["sc_split"] == "test_sc25"].copy().reset_index(drop=True)
    sc24_df.to_csv(SPLITS_DIR / "catalog_historical_sc24.csv", index=False, encoding="utf-8")
    sc25_df.to_csv(SPLITS_DIR / "catalog_chronological_sc25.csv", index=False, encoding="utf-8")

    # 3. 核验分区物理隔离（爆发簇、RC 事件编号、图像文件、参考背景帧）
    sc24_clusters = set(sc24_df["burst_group_id"].astype(int))
    sc25_clusters = set(sc25_df["burst_group_id"].astype(int))
    cluster_overlap_sc = len(sc24_clusters & sc25_clusters)

    cv_cluster_overlaps = 0
    for f1 in range(5):
        for f2 in range(f1 + 1, 5):
            g1 = set(cat.loc[cat["cv5_fold"] == f1, "burst_group_id"].astype(int))
            g2 = set(cat.loc[cat["cv5_fold"] == f2, "burst_group_id"].astype(int))
            cv_cluster_overlaps += len(g1 & g2)

    def _extract_rc_set(sub_df: pd.DataFrame) -> set[str]:
        out_s: set[str] = set()
        for val in sub_df["rc_event_ids"].dropna().astype(str):
            for part in val.split(";"):
                p = part.strip()
                if p:
                    out_s.add(p)
        return out_s

    rc_overlap_sc = len(_extract_rc_set(sc24_df) & _extract_rc_set(sc25_df))
    rc_overlap_cv = 0
    for f1 in range(5):
        for f2 in range(f1 + 1, 5):
            rc_overlap_cv += len(
                _extract_rc_set(cat[cat["cv5_fold"] == f1]) & _extract_rc_set(cat[cat["cv5_fold"] == f2])
            )

    # 图像文件与参考帧跨分区核查
    al_with_split = align.merge(cat[["cdaw_id", "sc_split", "cv5_fold"]], on="cdaw_id", how="left")
    img_overlaps = {}
    for col in ("c2_npz_relpath", "aia_npz_relpath", "c2_base_npz_relpath", "aia_base_npz_relpath"):
        s24_imgs = set(al_with_split.loc[al_with_split["sc_split"] == "trainval_sc24", col].dropna().astype(str))
        s25_imgs = set(al_with_split.loc[al_with_split["sc_split"] == "test_sc25", col].dropna().astype(str))
        cv_img_ov = 0
        for f1 in range(5):
            s1 = set(al_with_split.loc[al_with_split["cv5_fold"] == f1, col].dropna().astype(str))
            for f2 in range(f1 + 1, 5):
                s2 = set(al_with_split.loc[al_with_split["cv5_fold"] == f2, col].dropna().astype(str))
                cv_img_ov += len(s1 & s2)
        img_overlaps[col] = {
            "sc24_vs_sc25_shared_files": len(s24_imgs & s25_imgs),
            "cv5_cross_fold_shared_files": cv_img_ov,
        }

    # 4. 核查 AIA 数据源比例与曝光时间越界历史情况
    aia_valid_rows = align[align["aia_valid"] == 1]
    aia_rec_str = aia_valid_rows["aia_record_id"].fillna("").astype(str)
    n_synoptic = int(aia_rec_str.str.startswith("aia.synoptic").sum())
    n_lev1_12s = int(aia_rec_str.str.startswith("aia.lev1_euv_12s").sum())
    n_aia_total = int(len(aia_valid_rows))

    # 核查旧版按网格步 idx<=5 (+36 min) 在 SC25 30 min 窗口中的越界事件数
    al_sc25_idx5 = al_with_split[(al_with_split["sc_split"] == "test_sc25") & (al_with_split["grid_step_idx"] <= 5)]
    over_30_c2 = set(al_sc25_idx5.loc[(al_sc25_idx5["c2_valid"] == 1) & (al_sc25_idx5["c2_rel_min"] > 30.0), "cdaw_id"])
    over_30_aia = set(al_sc25_idx5.loc[(al_sc25_idx5["aia_valid"] == 1) & (al_sc25_idx5["aia_rel_min"] > 30.0), "cdaw_id"])
    legacy_30min_overtime_events = len(over_30_c2 | over_30_aia)

    # 核查严格 4.0h (<=240 min) 与全 23 步窗口的微小容差差异帧数（最后一步 grid_center=240, 容差可至 ~246 min）
    c2_gt_240 = int(((align["c2_valid"] == 1) & (align["c2_rel_min"] > 240.0)).sum())
    aia_gt_240 = int(((align["aia_valid"] == 1) & (align["aia_rel_min"] > 240.0)).sum())

    # 5. 标签细节核查（18 例 >30min 阳性、36 组非严格单源、264 例模糊负样本、冲突案例）
    pos_all = cat[cat["is_hit_all_members"] == 1]
    pos_gt30 = pos_all[pos_all["rc_match_diff_min"] > 30.0]
    prim_gt30 = pos_gt30[pos_gt30["is_hit_primary_any"] == 1]
    non_strict_prim = cat[(cat["is_hit_primary_any"] == 1) & (cat["is_hit_strict_single"] == 0)]

    amb_rows = cat[cat["ambiguous_neg"] == 1]
    amb_rc_unique: set[str] = set()
    for s in amb_rows["ambiguous_rc_ids"].dropna().astype(str):
        for p in s.split(";"):
            if p.strip():
                amb_rc_unique.add(p.strip())

    amb_rc_status_counts = {}
    rc_20190516_info = {}
    if not rc_audit.empty:
        sub_amb_rc = rc_audit[rc_audit["rc_event_id"].isin(amb_rc_unique)]
        amb_rc_status_counts = sub_amb_rc["association_status"].value_counts(dropna=False).to_dict()
        r_sp = rc_audit[rc_audit["rc_event_id"].astype(str).str.contains("20190516", na=False)]
        if not r_sp.empty:
            rc_20190516_info = r_sp.iloc[0].to_dict()

    conflicts = ext_halo_df[ext_halo_df["cross_catalog_conflict"] == 1][
        ["cdaw_id", "t0_utc", "sc_split", "rc_event_ids", "cdaw_source_location", "external_source_category"]
    ].to_dict(orient="records")

    ext_neg = ext_halo_df[ext_halo_df["is_hit_all_members"] == 0]
    report = {
        "catalog_counts": {
            "total_wide_angle_cmes": int(len(cat)),
            "full_halos_360": int((cat["is_full_halo"] == 1).sum()),
            "partial_halos_120_359": int((cat["is_full_halo"] == 0).sum()),
            "positive_all_members": int(len(pos_all)),
            "representative_primary_sources": int((cat["is_hit_primary_any"] == 1).sum()),
            "strict_isolated_single_sources": int((cat["is_hit_strict_single"] == 1).sum()),
            "non_strict_representative_sources": int(len(non_strict_prim)),
            "burst_clusters_4day_gap": int(cat["burst_group_id"].nunique()),
            "historical_sc24_count": int(len(sc24_df)),
            "chronological_sc25_count": int(len(sc25_df)),
            "ambiguous_negative_cmes": int(len(amb_rows)),
            "distinct_unmatched_rc_ids_causing_ambiguous_neg": int(len(amb_rc_unique)),
            "unmatched_rc_status_breakdown": amb_rc_status_counts,
        },
        "matching_tolerance_audit": {
            "positives_with_match_diff_gt_30min": int(len(pos_gt30)),
            "representative_positives_with_match_diff_gt_30min": int(len(prim_gt30)),
            "special_record_RC_20190516": rc_20190516_info,
        },
        "aia_data_provenance": {
            "total_valid_aia_steps": n_aia_total,
            "aia_synoptic_steps": n_synoptic,
            "aia_synoptic_pct": round(100.0 * n_synoptic / max(n_aia_total, 1), 4),
            "aia_lev1_euv_12s_steps": n_lev1_12s,
            "aia_lev1_euv_12s_pct": round(100.0 * n_lev1_12s / max(n_aia_total, 1), 4),
        },
        "window_timestamp_audit": {
            "legacy_grid_idx5_sc25_events_exceeding_30min": legacy_30min_overtime_events,
            "step22_c2_frames_slightly_above_240min": c2_gt_240,
            "step22_aia_frames_slightly_above_240min": aia_gt_240,
        },
        "partition_isolation_audit": {
            "sc24_vs_sc25_cluster_overlap": cluster_overlap_sc,
            "cv5_cross_fold_cluster_overlap": cv_cluster_overlaps,
            "sc24_vs_sc25_rc_event_overlap": rc_overlap_sc,
            "cv5_cross_fold_rc_event_overlap": rc_overlap_cv,
            "image_and_base_frame_sharing": img_overlaps,
        },
        "external_nasa_cdaw_halo_verification": {
            "total_full_halos_in_catalog": int(len(ext_halo_df)),
            "matched_in_official_halo_html": int(ext_halo_df["halo_catalog_matched"].sum()),
            "all_610_category_counts": ext_halo_df["external_source_category"].value_counts().to_dict(),
            "negative_full_halos_category_counts": ext_neg["external_source_category"].value_counts().to_dict(),
            "sc25_negative_full_halos_category_counts": ext_neg[ext_neg["sc_split"] == "test_sc25"][
                "external_source_category"
            ].value_counts().to_dict(),
            "cross_catalog_conflicts_hit_but_backside": conflicts,
        },
    }

    (REPORTS_DIR / "data_and_label_audit_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("=== DATA, LABEL & EXTERNAL NASA HALO AUDIT COMPLETE ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
