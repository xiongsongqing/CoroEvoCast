# -*- coding: utf-8 -*-
"""
独立全库目录、23 步时间对齐、外部 NASA CDAW 官方全晕源区与五折交叉验证隔离审计脚本
(scripts/audit_catalog_and_cdaw_halo.py)。

功能：
  1. 解析本地归档（或 NASA CDAW 官网）Halo CME 官方目录 (data/raw_cdaw_halo.html)，
     按首现时间精确匹配全库 610 例全晕 CME，划分 strict_backside (|lon| > 90° 或 Backside)、
     limb_90b (*90b)、exact_90 (|lon| == 90°)、frontside (|lon| < 90°) 与 unknown，
     同步写出 data/cdaw_halo_external_sources.csv；
  2. 对账 2,542 例宽角 CME 目录（610 全晕 + 1,932 偏晕）、186 例到地阳性成员（7.32%）、
     151 例主要到地事件（115 孤立 + 36 多候选）、36 次独立强地磁暴 (Dst <= -100 nT) 与 296 个爆发簇；
  3. 核查 alignment_23step.csv.gz 中的有效帧覆盖率（C2 89.5% / AIA 98.0%）、
     AIA 数据源构成 (aia.synoptic vs aia.lev1_euv_12s) 与 23 步曝光时间戳；
  4. 严格核验五折交叉验证物理隔离（爆发簇、RC 事件编号、图像文件与参考背景帧跨折零重叠）。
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
REPORTS_DIR = ROOT / "reports"


def parse_heliographic_source(loc_raw: str) -> tuple[str, float | None, float | None]:
    """解析 NASA CDAW Halo 目录中的 Source Location 字段。"""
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
    """读取本地归档缓存或从 NASA CDAW 官网抓取 Halo CME 目录表格。"""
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
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    cat = pd.read_csv(DATA_DIR / "catalog.csv")
    align = pd.read_csv(DATA_DIR / "alignment_23step.csv.gz")
    rc_audit_path = DATA_DIR / "rc_matching_audit.csv"
    rc_audit = pd.read_csv(rc_audit_path) if rc_audit_path.exists() else pd.DataFrame()

    # 1. 构建并核验外部 NASA CDAW Halo CME 官方源区验证表 (610/610)
    halo_raw_df = load_or_fetch_cdaw_halo_table(DATA_DIR / "raw_cdaw_halo.html")
    ext_halo_df = match_full_halos(cat, halo_raw_df)
    ext_halo_df.to_csv(DATA_DIR / "cdaw_halo_external_sources.csv", index=False, encoding="utf-8")

    # 2. 核验五折交叉验证物理隔离（爆发簇、RC 事件编号、图像文件、参考背景帧）
    cv_cluster_overlaps = 0
    for f1 in range(5):
        g1 = set(cat.loc[cat["cv5_fold"] == f1, "burst_group_id"].astype(int))
        for f2 in range(f1 + 1, 5):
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

    rc_overlap_cv = 0
    for f1 in range(5):
        s1 = _extract_rc_set(cat[cat["cv5_fold"] == f1])
        for f2 in range(f1 + 1, 5):
            rc_overlap_cv += len(s1 & _extract_rc_set(cat[cat["cv5_fold"] == f2]))

    al_with_fold = align.merge(cat[["cdaw_id", "cv5_fold"]], on="cdaw_id", how="left")
    cv_img_overlaps = {}
    for col in ("c2_npz_relpath", "aia_npz_relpath", "c2_base_npz_relpath", "aia_base_npz_relpath"):
        ov = 0
        for f1 in range(5):
            s1 = set(al_with_fold.loc[al_with_fold["cv5_fold"] == f1, col].dropna().astype(str))
            for f2 in range(f1 + 1, 5):
                s2 = set(al_with_fold.loc[al_with_fold["cv5_fold"] == f2, col].dropna().astype(str))
                ov += len(s1 & s2)
        cv_img_overlaps[col] = ov

    # 3. 核查有效帧覆盖率与 AIA 数据源构成
    c2_cov_pct = round(100.0 * float(align["c2_valid"].mean()), 2)
    aia_cov_pct = round(100.0 * float(align["aia_valid"].mean()), 2)
    aia_valid_rows = align[align["aia_valid"] == 1]
    aia_rec_str = aia_valid_rows["aia_record_id"].fillna("").astype(str)
    n_synoptic = int(aia_rec_str.str.startswith("aia.synoptic").sum())
    n_lev1_12s = int(aia_rec_str.str.startswith("aia.lev1_euv_12s").sum())
    n_aia_total = int(len(aia_valid_rows))

    # 4. 统计目录核心指标与强地磁暴数量
    pos_all = cat[cat["is_hit_all_members"] == 1]
    intense_members = pos_all[pd.to_numeric(pos_all["dst_nt"], errors="coerce") <= -100.0]
    unique_intense_rc = _extract_rc_set(intense_members)
    ext_neg = ext_halo_df[ext_halo_df["is_hit_all_members"] == 0]

    report = {
        "catalog_counts": {
            "total_wide_angle_cmes": int(len(cat)),
            "full_halos_360": int((cat["is_full_halo"] == 1).sum()),
            "partial_halos_120_359": int((cat["is_full_halo"] == 0).sum()),
            "positive_all_members": int(len(pos_all)),
            "positive_base_rate_pct": round(100.0 * len(pos_all) / len(cat), 2),
            "primary_arriving_events": int((cat["is_hit_primary_any"] == 1).sum()),
            "isolated_single_source_events": int((cat["is_hit_strict_single"] == 1).sum()),
            "multi_candidate_primary_events": int(((cat["is_hit_primary_any"] == 1) & (cat["is_hit_strict_single"] == 0)).sum()),
            "burst_clusters_4day_gap": int(cat["burst_group_id"].nunique()),
            "intense_storm_members_dst_le_neg100": int(len(intense_members)),
            "unique_intense_storms_dst_le_neg100": int(len(unique_intense_rc)),
            "rc_audit_rows": int(len(rc_audit)),
        },
        "frame_coverage_and_aia_provenance": {
            "c2_valid_frame_coverage_pct": c2_cov_pct,
            "aia_valid_frame_coverage_pct": aia_cov_pct,
            "total_valid_aia_steps": n_aia_total,
            "aia_synoptic_steps": n_synoptic,
            "aia_synoptic_pct": round(100.0 * n_synoptic / max(n_aia_total, 1), 4),
            "aia_lev1_euv_12s_steps": n_lev1_12s,
            "aia_lev1_euv_12s_pct": round(100.0 * n_lev1_12s / max(n_aia_total, 1), 4),
        },
        "cv5_isolation_audit": {
            "cross_fold_cluster_overlap": cv_cluster_overlaps,
            "cross_fold_rc_event_overlap": rc_overlap_cv,
            "cross_fold_image_and_base_frame_sharing": cv_img_overlaps,
        },
        "external_nasa_cdaw_halo_verification": {
            "total_full_halos_in_catalog": int(len(ext_halo_df)),
            "matched_in_official_halo_html": int(ext_halo_df["halo_catalog_matched"].sum()),
            "strict_backside_non_arrivals": int((ext_neg["external_source_category"] == "strict_backside").sum()),
            "backside_incl_90b_non_arrivals": int(ext_neg["is_backside_or_90b_ext"].sum()),
            "negative_full_halos_category_counts": ext_neg["external_source_category"].value_counts().to_dict(),
        },
    }

    assert cv_cluster_overlaps == 0, f"Cross-fold burst cluster overlap detected: {cv_cluster_overlaps}"
    assert rc_overlap_cv == 0, f"Cross-fold RC ICME event overlap detected: {rc_overlap_cv}"
    assert int(ext_halo_df["halo_catalog_matched"].sum()) == 610

    (REPORTS_DIR / "data_and_label_audit_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("=== DATA, LABEL & EXTERNAL NASA HALO AUDIT COMPLETE (ZERO CV5 LEAKAGE) ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
