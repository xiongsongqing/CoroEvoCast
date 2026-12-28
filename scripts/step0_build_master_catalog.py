# -*- coding: utf-8 -*-
"""
Step 0: Build the 2010-08 to 2026-06 wide-angle CME master catalog and Richardson-Cane matching audit.
"""

import hashlib
import json
import re
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd


EXP_ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = EXP_ROOT / "configs" / "catalog_matching_config.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_cdaw_source_text(txt: str):
    """解析 CDAW univ_all.txt 行文本中的中心位置角、角宽与线性速度。"""
    if not isinstance(txt, str):
        return (None, np.nan, np.nan, np.nan, False)
    parts = txt.split()
    if len(parts) < 5:
        return (None, np.nan, np.nan, np.nan, "Only C3" in txt)

    pa_raw = parts[2]
    w_raw = parts[3]
    spd_raw = parts[4]
    acc_raw = parts[8] if len(parts) > 8 else ""

    if w_raw.lower() == "halo":
        width_deg = 360.0
    else:
        m_w = re.match(r"^[><]?(\d+(?:\.\d+)?)", w_raw)
        width_deg = float(m_w.group(1)) if m_w else np.nan

    m_s = re.match(r"^(\d+(?:\.\d+)?)", spd_raw)
    speed_kms = float(m_s.group(1)) if m_s else np.nan

    m_a = re.match(r"^([+-]?\d+(?:\.\d+)?)", acc_raw)
    accel_ms2 = float(m_a.group(1)) if m_a else np.nan

    only_c3_txt = "Only C3" in txt
    return (pa_raw, width_deg, speed_kms, accel_ms2, only_c3_txt)


def parse_rc_solar_text(txt: str, arr_dt: pd.Timestamp):
    """
    带日期继承的状态解析器，完整提取 RC solar_text 中的全部候选 LASCO 时刻。
    兼容：
      - 2011/02/15 0236 HDW
      - 2011 03/24, 1900 W
      - 2024/05/08 0536 HD, 1224 HD, 1912 D, 2224 HD（同日继承日期）
      - 2011/12/26?（仅日期，无分钟）
    """
    if not isinstance(txt, str) or txt.strip() in ("", "...", "nan"):
        return [], [], "empty"

    tokens = re.split(r"[,;]+", txt.strip())
    cur_date = None
    times = []
    date_only = []

    for tok in tokens:
        t = tok.strip()
        if not t:
            continue
        m_dt = re.search(r"(\d{4})[/\s](\d{2})/(\d{2})(?:[\s,]+[~]?(\d{2}):?(\d{2}))?", t)
        if m_dt:
            y, mo, d, hh, mm = m_dt.groups()
            cur_date = f"{y}-{mo}-{d}"
            if hh is not None and mm is not None and int(hh) < 24 and int(mm) < 60:
                times.append(pd.Timestamp(f"{cur_date} {hh}:{mm}:00", tz="UTC"))
                rest = t[m_dt.end():]
                for hh2, mm2 in re.findall(r"(?<!\d)(\d{2}):?(\d{2})(?!\d)", rest):
                    if int(hh2) < 24 and int(mm2) < 60:
                        times.append(pd.Timestamp(f"{cur_date} {hh2}:{mm2}:00", tz="UTC"))
            else:
                date_only.append(cur_date)
        else:
            m_md = re.search(r"(\d{2})/(\d{2})[\s,]+[~]?(\d{2}):?(\d{2})", t)
            if m_md:
                mo, d, hh, mm = m_md.groups()
                if int(hh) < 24 and int(mm) < 60:
                    for cy in [arr_dt.year, arr_dt.year - 1]:
                        try:
                            cand = pd.Timestamp(f"{cy}-{mo}-{d} {hh}:{mm}:00", tz="UTC")
                            if 0.3 <= (arr_dt - cand).total_seconds() / 86400.0 <= 8.0:
                                cur_date = f"{cy}-{mo}-{d}"
                                times.append(cand)
                                break
                        except Exception:
                            pass
            elif cur_date is not None:
                for hh, mm in re.findall(r"(?<!\d)(\d{2}):?(\d{2})(?!\d)", t):
                    if int(hh) < 24 and int(mm) < 60:
                        times.append(pd.Timestamp(f"{cur_date} {hh}:{mm}:00", tz="UTC"))

    uniq_times = []
    for x in times:
        if x not in uniq_times:
            uniq_times.append(x)
    status = "ok" if uniq_times else ("date_only" if date_only else "unparsed")
    return uniq_times, date_only, status


def assign_balanced_group_folds(df: pd.DataFrame, group_col: str, label_col: str, n_splits: int = 5) -> np.ndarray:
    """
    联合均衡分组折分：以完整爆发簇为单位分配，同时最小化各折在总样本数与正例数上的
    归一化方差，确保跨折严格隔离且每折总样本与正例比例高度均衡。
    """
    grp_stats = (
        df.groupby(group_col)
        .agg(n_pos=(label_col, "sum"), n_tot=(label_col, "size"))
        .reset_index()
        .sort_values(["n_tot", "n_pos", group_col], ascending=[False, False, True])
    )
    target_tot = len(df) / float(n_splits)
    target_pos = max(1.0, float(df[label_col].sum()) / float(n_splits))
    fold_pos = np.zeros(n_splits, dtype=float)
    fold_tot = np.zeros(n_splits, dtype=float)
    grp_to_fold = {}

    for _, row in grp_stats.iterrows():
        np_g = float(row["n_pos"])
        nt_g = float(row["n_tot"])

        def cost(f):
            # 计算放入第 f 折后，总样本与正例偏离目标均值的联合平方代价
            t_new = fold_tot.copy()
            p_new = fold_pos.copy()
            t_new[f] += nt_g
            p_new[f] += np_g
            c_tot = np.sum(((t_new - target_tot) / target_tot) ** 2)
            c_pos = np.sum(((p_new - target_pos) / target_pos) ** 2)
            return c_tot + 2.0 * c_pos

        best_f = min(range(n_splits), key=cost)
        grp_to_fold[int(row[group_col])] = best_f
        fold_pos[best_f] += np_g
        fold_tot[best_f] += nt_g

    return df[group_col].map(grp_to_fold).values


def main():
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    src_root = Path(cfg["source_dataset_root_readonly"])
    cdaw_path = src_root / "tables" / "cdaw_catalog.csv"
    rc_path = src_root / "tables" / "rc_events.csv"
    stage3_path = src_root / "production_audit_20261110" / "all_verified_C2_anchors_stage3.csv"

    out_tables = EXP_ROOT / "tables"
    out_audit = EXP_ROOT / "audit"
    out_tables.mkdir(parents=True, exist_ok=True)
    out_audit.mkdir(parents=True, exist_ok=True)

    # 1. 读取并解析 CDAW 全目录
    cdaw = pd.read_csv(cdaw_path)
    parsed = cdaw["source_text"].apply(parse_cdaw_source_text)
    cdaw["cpa_raw"] = [x[0] for x in parsed]
    cdaw["width_deg"] = [x[1] for x in parsed]
    cdaw["cdaw_linear_speed_kms"] = [x[2] for x in parsed]
    cdaw["cdaw_accel_ms2"] = [x[3] for x in parsed]
    cdaw["only_c3_flag"] = cdaw["only_c3"].astype(bool) | pd.Series([x[4] for x in parsed])
    cdaw["t0_dt"] = pd.to_datetime(cdaw["t0_utc"], utc=True, errors="coerce")

    # 2. 筛选主窗口开放全晕/部分晕目录 (2010-08-01 ~ 2026-06-27, 非 Only C3, width >= 120°)
    start_dt = pd.Timestamp(cfg["catalog_window"]["start_utc"])
    end_dt = pd.Timestamp(cfg["catalog_window"]["end_utc"])
    min_w = float(cfg["catalog_window"]["min_angular_width_deg"])

    # 保留所有非 Only C3 的全宽 CDAW（2010-07-20 ~ 2026-07-05）用于精确核查 RC 匹配是否落在 <120° 窄 CME 上
    cdaw_all_c2 = cdaw[
        (cdaw["t0_dt"] >= start_dt - pd.Timedelta(days=10))
        & (cdaw["t0_dt"] <= end_dt + pd.Timedelta(days=10))
        & (~cdaw["only_c3_flag"])
    ].sort_values("t0_dt").reset_index(drop=True)
    all_c2_ts = cdaw_all_c2["t0_dt"].values.astype("datetime64[s]").astype(np.int64)

    open_cat = cdaw[
        (cdaw["t0_dt"] >= start_dt)
        & (cdaw["t0_dt"] <= end_dt)
        & (~cdaw["only_c3_flag"])
        & (cdaw["width_deg"] >= min_w)
    ].sort_values("t0_dt").reset_index(drop=True)

    open_ids = set(open_cat["cdaw_id"].tolist())
    open_cat["year"] = open_cat["t0_dt"].dt.year
    open_cat["is_full_halo"] = (open_cat["width_deg"] >= 360.0).astype(int)

    # 3. 读取并解析 RC 到地目录（范围覆盖到 RC 最后到达日，确保主窗口内所有 CME 都能完整归因）
    rc = pd.read_csv(rc_path)
    rc["arr_dt"] = pd.to_datetime(rc["arrival_utc"], utc=True, errors="coerce")
    rc["icme_dt"] = pd.to_datetime(rc["icme_start_utc"], utc=True, errors="coerce")
    rc["rc_t0_dt"] = pd.to_datetime(rc["t0_utc"], utc=True, errors="coerce")
    rc["dst_num"] = pd.to_numeric(rc["dst_nt"], errors="coerce")

    # 仅保留到达时间在 [start_dt, end_dt + 7 days] 范围内的 RC 事件
    rc_scope = rc[
        (rc["arr_dt"] >= start_dt)
        & (rc["arr_dt"] <= end_dt + pd.Timedelta(days=7))
    ].sort_values("arr_dt").reset_index(drop=True)

    max_diff_m = float(cfg["rc_matching"]["max_time_diff_minutes"])
    rc_audit_rows = []
    # 记录每个 open_cat cdaw_id 被哪些 RC 命中
    cdaw_hits = defaultdict(list)
    # 收集所有无法归因到开放目录(>=120°)的 RC 到达时间，用于标记负例污染窗口 ambiguous_neg
    unattributed_rc_events = []

    for _, r in rc_scope.iterrows():
        cand_times, date_only, parse_status = parse_rc_solar_text(r["solar_text"], r["arr_dt"])
        # 若 rc_events.csv 已有核准 t0_utc 但文本没解析出分钟，则补入
        if not cand_times and pd.notna(r["rc_t0_dt"]):
            cand_times = [r["rc_t0_dt"]]
            parse_status = "fallback_rc_t0"

        n_cands = len(cand_times)
        matched_cands_all = []
        matched_cands_open120 = []

        for idx_c, ts in enumerate(cand_times):
            t_s = int(ts.value // 10**9)
            pos = np.searchsorted(all_c2_ts, t_s)
            best_dm, best_row = 9999.0, None
            for j in (pos - 1, pos):
                if 0 <= j < len(all_c2_ts):
                    dm = abs(all_c2_ts[j] - t_s) / 60.0
                    if dm < best_dm:
                        best_dm = dm
                        best_row = cdaw_all_c2.iloc[j]
            if best_row is not None and best_dm <= max_diff_m:
                rec = {
                    "cand_idx": idx_c,
                    "rc_cand_utc": ts.isoformat(),
                    "cdaw_id": best_row["cdaw_id"],
                    "cdaw_t0_utc": best_row["t0_utc"],
                    "cdaw_t0_dt": best_row["t0_dt"],
                    "width_deg": float(best_row["width_deg"]),
                    "diff_min": round(best_dm, 2),
                    "in_open120": best_row["cdaw_id"] in open_ids,
                }
                matched_cands_all.append(rec)
                if rec["in_open120"]:
                    matched_cands_open120.append(rec)

        # 按匹配到的开放目录(>=120°)记录写入命中映射
        is_single_rc = (r["association_status"] == "published_probable_single") and (n_cands == 1)
        if matched_cands_open120:
            # 找最接近的作为多源主代表（若多个候选均在开放目录内，全部保留标记）
            matched_cands_open120_sorted = sorted(matched_cands_open120, key=lambda x: x["diff_min"])
            primary_cid = matched_cands_open120_sorted[0]["cdaw_id"]
            seen_cids = set()
            for mc in matched_cands_open120_sorted:
                cid = mc["cdaw_id"]
                if cid in seen_cids:
                    continue
                seen_cids.add(cid)
                tt_arr_h = (r["arr_dt"] - mc["cdaw_t0_dt"]).total_seconds() / 3600.0
                tt_icme_h = (r["icme_dt"] - mc["cdaw_t0_dt"]).total_seconds() / 3600.0 if pd.notna(r["icme_dt"]) else np.nan
                role = "single_source" if is_single_rc else ("multi_source_primary" if cid == primary_cid else "multi_source_member")
                cdaw_hits[cid].append({
                    "rc_event_id": r["event_id"],
                    "association_status": r["association_status"],
                    "n_rc_candidates": n_cands,
                    "role": role,
                    "match_diff_min": mc["diff_min"],
                    "arrival_utc": r["arrival_utc"],
                    "icme_start_utc": r["icme_start_utc"],
                    "transit_hours_arrival": round(tt_arr_h, 3),
                    "transit_hours_icme": round(tt_icme_h, 3) if pd.notna(tt_icme_h) else np.nan,
                    "dst_nt": float(r["dst_num"]) if pd.notna(r["dst_num"]) else np.nan,
                })
        else:
            # 该 RC 到地事件未能匹配到任何开放目录(>=120°) CME：
            # 若它是 none / date_only / 未匹配到窄CME，则其到达前 1~5 天窗口内可能隐藏未归因正例
            matched_narrow = len(matched_cands_all) > 0
            if not matched_narrow:
                unattributed_rc_events.append({
                    "rc_event_id": r["event_id"],
                    "arr_dt": r["arr_dt"],
                    "association_status": r["association_status"],
                    "dst_nt": r["dst_num"],
                })

        rc_audit_rows.append({
            "rc_event_id": r["event_id"],
            "arrival_utc": r["arrival_utc"],
            "association_status": r["association_status"],
            "parse_status": parse_status,
            "n_rc_candidates": n_cands,
            "n_matched_all_c2": len(matched_cands_all),
            "n_matched_open120": len(matched_cands_open120),
            "matched_open120_ids": ";".join(sorted(set(x["cdaw_id"] for x in matched_cands_open120))),
            "dst_nt": r["dst_num"],
            "solar_text": r["solar_text"],
        })

    rc_audit_df = pd.DataFrame(rc_audit_rows)

    # 4. 将命中信息与未归因污染窗口写回开放目录主表
    amb_min_d = float(cfg["rc_matching"]["ambiguous_neg_window_days_min"])
    amb_max_d = float(cfg["rc_matching"]["ambiguous_neg_window_days_max"])

    hit_strict_single = []
    hit_primary_any = []
    hit_all_members = []
    hit_role_col = []
    rc_ids_col = []
    arr_utc_col = []
    icme_utc_col = []
    tt_arr_col = []
    tt_icme_col = []
    dst_col = []
    diff_min_col = []
    amb_neg_col = []
    amb_rc_ids_col = []

    for _, row in open_cat.iterrows():
        cid = row["cdaw_id"]
        t0 = row["t0_dt"]
        hits = cdaw_hits.get(cid, [])

        if hits:
            # 优先选 single_source，其次 multi_source_primary，再次最早到达的记录
            prio = {"single_source": 0, "multi_source_primary": 1, "multi_source_member": 2}
            hits_sorted = sorted(hits, key=lambda h: (prio[h["role"]], h["match_diff_min"]))
            best = hits_sorted[0]
            is_ss = int(any(h["role"] == "single_source" for h in hits))
            is_prim = int(any(h["role"] in ("single_source", "multi_source_primary") for h in hits))
            hit_strict_single.append(is_ss)
            hit_primary_any.append(is_prim)
            hit_all_members.append(1)
            hit_role_col.append(best["role"])
            rc_ids_col.append(";".join(h["rc_event_id"] for h in hits_sorted))
            arr_utc_col.append(best["arrival_utc"])
            icme_utc_col.append(best["icme_start_utc"])
            tt_arr_col.append(best["transit_hours_arrival"])
            tt_icme_col.append(best["transit_hours_icme"])
            # 若同一 CME 关联多个 RC，取最小（最强负值）Dst
            dst_vals = [h["dst_nt"] for h in hits_sorted if pd.notna(h["dst_nt"])]
            dst_col.append(min(dst_vals) if dst_vals else np.nan)
            diff_min_col.append(best["match_diff_min"])
            amb_neg_col.append(0)
            amb_rc_ids_col.append("")
        else:
            hit_strict_single.append(0)
            hit_primary_any.append(0)
            hit_all_members.append(0)
            hit_role_col.append("negative")
            rc_ids_col.append("")
            arr_utc_col.append("")
            icme_utc_col.append("")
            tt_arr_col.append(np.nan)
            tt_icme_col.append(np.nan)
            dst_col.append(np.nan)
            diff_min_col.append(np.nan)

            # 检查是否落在任何未归因 RC 事件到达前 [1, 5] 天窗口内
            amb_hits = []
            for u in unattributed_rc_events:
                dt_days = (u["arr_dt"] - t0).total_seconds() / 86400.0
                if amb_min_d <= dt_days <= amb_max_d:
                    amb_hits.append(u["rc_event_id"])
            amb_neg_col.append(1 if amb_hits else 0)
            amb_rc_ids_col.append(";".join(amb_hits))

    open_cat["is_hit_strict_single"] = hit_strict_single
    open_cat["is_hit_primary_any"] = hit_primary_any
    open_cat["is_hit_all_members"] = hit_all_members
    open_cat["hit_role"] = hit_role_col
    open_cat["rc_event_ids"] = rc_ids_col
    open_cat["rc_match_diff_min"] = diff_min_col
    open_cat["arrival_utc"] = arr_utc_col
    open_cat["icme_start_utc"] = icme_utc_col
    open_cat["transit_hours_arrival"] = tt_arr_col
    open_cat["transit_hours_icme"] = tt_icme_col
    open_cat["dst_nt"] = dst_col
    open_cat["is_storm_dst30"] = ((open_cat["is_hit_all_members"] == 1) & (open_cat["dst_nt"] <= -30.0)).astype(int)
    open_cat["is_storm_dst50"] = ((open_cat["is_hit_all_members"] == 1) & (open_cat["dst_nt"] <= -50.0)).astype(int)
    open_cat["is_storm_dst100"] = ((open_cat["is_hit_all_members"] == 1) & (open_cat["dst_nt"] <= -100.0)).astype(int)
    open_cat["ambiguous_neg"] = amb_neg_col
    open_cat["ambiguous_rc_ids"] = amb_rc_ids_col

    # 5. 构建协议 A（SC24->SC25 严格跨周期外推）与协议 B（>=5天自然静默间隔切簇 + 分层分组 5 折交叉验证）
    sc25_start = pd.Timestamp(cfg["splitting"]["sc25_test_start_utc"])
    open_cat["protocol_a_split"] = np.where(open_cat["t0_dt"] >= sc25_start, "test_sc25", "trainval_sc24")

    quiet_gap_days = float(cfg["splitting"]["burst_quiet_gap_days"])
    gaps_days = open_cat["t0_dt"].diff().dt.total_seconds().fillna(999999.0) / 86400.0
    open_cat["burst_group_id"] = (gaps_days >= quiet_gap_days).cumsum().astype(int)

    # 协议 B 全集 5 折（按 is_hit_all_members 分层，按 burst_group_id 严格分组）
    n_folds = int(cfg["splitting"]["n_cv_folds"])
    open_cat["protocol_b_fold"] = assign_balanced_group_folds(open_cat, "burst_group_id", "is_hit_all_members", n_folds)

    # 协议 A 内部验证 5 折（仅在 trainval_sc24 内部按爆发簇分组，供超参选择与 OOF 温度缩放）
    sc24_mask = open_cat["protocol_a_split"] == "trainval_sc24"
    open_cat["protocol_a_inner_fold"] = -1
    open_cat.loc[sc24_mask, "protocol_a_inner_fold"] = assign_balanced_group_folds(
        open_cat.loc[sc24_mask], "burst_group_id", "is_hit_all_members", n_folds
    )

    # 6. 交叉核对旧目录 production_audit_20261110/all_verified_C2_anchors_stage3.csv
    stage3_check = {}
    if stage3_path.exists():
        s3 = pd.read_csv(stage3_path)
        s3["t0_dt"] = pd.to_datetime(s3["t0_utc"], utc=True, errors="coerce")
        s3_in = s3[(s3["t0_dt"] >= start_dt) & (s3["t0_dt"] <= end_dt)]
        s3_ts = s3_in["t0_dt"].dropna().values.astype("datetime64[s]").astype(np.int64)
        open_ts = open_cat["t0_dt"].values.astype("datetime64[s]").astype(np.int64)
        matched_s3_in_open = 0
        matched_s3_pos = 0
        for t_s in s3_ts:
            pos = np.searchsorted(open_ts, t_s)
            best_dm, best_idx = 9999.0, -1
            for j in (pos - 1, pos):
                if 0 <= j < len(open_ts):
                    dm = abs(open_ts[j] - t_s) / 60.0
                    if dm < best_dm:
                        best_dm, best_idx = dm, j
            if best_dm <= 10.0:
                matched_s3_in_open += 1
                if open_cat.iloc[best_idx]["is_hit_all_members"] == 1:
                    matched_s3_pos += 1
        stage3_check = {
            "stage3_anchors_in_window": int(len(s3_in)),
            "matched_in_open120_within_10m": int(matched_s3_in_open),
            "labeled_positive_in_master": int(matched_s3_pos),
        }

    # 7. 输出规范 CSV 与完整 JSON 审计报告
    keep_cols = [
        "cdaw_id", "t0_utc", "year", "cpa_raw", "width_deg", "is_full_halo",
        "cdaw_linear_speed_kms", "cdaw_accel_ms2",
        "is_hit_strict_single", "is_hit_primary_any", "is_hit_all_members", "hit_role",
        "rc_event_ids", "rc_match_diff_min", "arrival_utc", "icme_start_utc",
        "transit_hours_arrival", "transit_hours_icme", "dst_nt",
        "is_storm_dst30", "is_storm_dst50", "is_storm_dst100",
        "ambiguous_neg", "ambiguous_rc_ids",
        "burst_group_id", "protocol_a_split", "protocol_a_inner_fold", "protocol_b_fold",
        "source_text",
    ]
    master_out = out_tables / "master_catalog_2010_2026.csv"
    rc_audit_out = out_audit / "rc_matching_audit.csv"
    open_cat[keep_cols].to_csv(master_out, index=False, encoding="utf-8-sig")
    rc_audit_df.to_csv(rc_audit_out, index=False, encoding="utf-8-sig")

    # 校验：任意两个不同折之间的最小时间间隔（确认 >= 5 天！）
    min_cross_fold_gap_d = float("inf")
    t_vals = open_cat["t0_dt"].values.astype("datetime64[s]").astype(np.int64)
    f_vals = open_cat["protocol_b_fold"].values
    for i in range(1, len(open_cat)):
        if f_vals[i] != f_vals[i - 1]:
            g_d = (t_vals[i] - t_vals[i - 1]) / 86400.0
            if g_d < min_cross_fold_gap_d:
                min_cross_fold_gap_d = g_d

    # 汇总统计
    fold_summary = {}
    for f in range(n_folds):
        sub = open_cat[open_cat["protocol_b_fold"] == f]
        fold_summary[f"fold_{f}"] = {
            "total": int(len(sub)),
            "hit_all_members": int(sub["is_hit_all_members"].sum()),
            "hit_strict_single": int(sub["is_hit_strict_single"].sum()),
            "ambiguous_neg": int(sub["ambiguous_neg"].sum()),
            "n_groups": int(sub["burst_group_id"].nunique()),
        }

    split_a_summary = {}
    for sp in ["trainval_sc24", "test_sc25"]:
        sub = open_cat[open_cat["protocol_a_split"] == sp]
        split_a_summary[sp] = {
            "total": int(len(sub)),
            "full_halo": int(sub["is_full_halo"].sum()),
            "hit_all_members": int(sub["is_hit_all_members"].sum()),
            "hit_primary_any": int(sub["is_hit_primary_any"].sum()),
            "hit_strict_single": int(sub["is_hit_strict_single"].sum()),
            "storm_dst30": int(sub["is_storm_dst30"].sum()),
            "storm_dst50": int(sub["is_storm_dst50"].sum()),
            "storm_dst100": int(sub["is_storm_dst100"].sum()),
            "ambiguous_neg": int(sub["ambiguous_neg"].sum()),
            "clean_neg": int(((sub["is_hit_all_members"] == 0) & (sub["ambiguous_neg"] == 0)).sum()),
        }

    ss_tt = open_cat.loc[open_cat["is_hit_strict_single"] == 1, "transit_hours_arrival"].dropna()
    summary = {
        "inputs": {
            "cdaw_csv": str(cdaw_path),
            "cdaw_sha256": sha256_file(cdaw_path),
            "rc_csv": str(rc_path),
            "rc_sha256": sha256_file(rc_path),
        },
        "master_counts": {
            "total_open_events_w120": int(len(open_cat)),
            "date_min_utc": str(open_cat["t0_dt"].min()),
            "date_max_utc": str(open_cat["t0_dt"].max()),
            "full_halo_360": int(open_cat["is_full_halo"].sum()),
            "partial_halo_120_359": int((open_cat["is_full_halo"] == 0).sum()),
            "hit_all_members_cme_rows": int(open_cat["is_hit_all_members"].sum()),
            "hit_primary_any_cme_rows": int(open_cat["is_hit_primary_any"].sum()),
            "hit_strict_single_cme_rows": int(open_cat["is_hit_strict_single"].sum()),
            "rc_events_in_scope": int(len(rc_scope)),
            "rc_events_matched_open120": int((rc_audit_df["n_matched_open120"] > 0).sum()),
            "rc_unattributed_events_for_amb_window": int(len(unattributed_rc_events)),
            "ambiguous_neg_cme_rows": int(open_cat["ambiguous_neg"].sum()),
            "clean_neg_cme_rows": int(((open_cat["is_hit_all_members"] == 0) & (open_cat["ambiguous_neg"] == 0)).sum()),
            "storm_dst30_cme_rows": int(open_cat["is_storm_dst30"].sum()),
            "storm_dst50_cme_rows": int(open_cat["is_storm_dst50"].sum()),
            "storm_dst100_cme_rows": int(open_cat["is_storm_dst100"].sum()),
        },
        "strict_single_transit_hours": {
            "n": int(len(ss_tt)),
            "min": round(float(ss_tt.min()), 2),
            "q10": round(float(ss_tt.quantile(0.10)), 2),
            "median": round(float(ss_tt.median()), 2),
            "mean": round(float(ss_tt.mean()), 2),
            "q90": round(float(ss_tt.quantile(0.90)), 2),
            "max": round(float(ss_tt.max()), 2),
        },
        "protocol_a_sc24_to_sc25": split_a_summary,
        "protocol_b_grouped_5fold": {
            "quiet_gap_threshold_days": quiet_gap_days,
            "total_burst_groups": int(open_cat["burst_group_id"].nunique()),
            "verified_min_cross_fold_gap_days": round(float(min_cross_fold_gap_d), 3),
            "folds": fold_summary,
        },
        "stage3_anchor_crosscheck": stage3_check,
    }

    summary_out = out_audit / "step0_master_catalog_summary.json"
    summary_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== Step 0 构建完成！核心核验摘要 ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print(f"\n主表已保存: {master_out}", flush=True)
    print(f"RC审计已保存: {rc_audit_out}", flush=True)
    print(f"摘要已保存: {summary_out}", flush=True)


if __name__ == "__main__":
    main()
