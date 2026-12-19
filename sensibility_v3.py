# -*- coding: utf-8 -*-
"""
run_ev_penetration_sensitivity_v3.py
====================================
EV 渗透率 × 充电桩倍数 × 配变容量缩放 的三维敏感性扫描。

v3 相比 v2：
  1. 去掉 bldg_mult（线性缩放对 dI 是数学恒等式，无信息量）
  2. 新增 dist_tx_scale：把 S0 锁定的配变容量整体乘以 scale
     - 1.0：基准（网络有余量，trafo_max ≈ 79%）
     - 0.8：收紧 20%（trafo_max ≈ 98%，接近瓶颈）
     - 0.6：收紧 40%（trafo_max > 100%，强制过载）
  3. 负荷层面只扫 2D（ev_pen × charger_mult），grid 层面在 Top-K 上叠乘 scale

用法：
  # 1) 负荷层面 2D 扫描（快，1–2 分钟）
  python run_ev_penetration_sensitivity_v3.py --mode load

  # 2) 对 Top-K 组合跑 3 个 dist_tx_scale（约 3 × K × 10 分钟）
  python run_ev_penetration_sensitivity_v3.py --mode grid --topk 3

  # 3) 指定组合（格式 ev,ch,scale）
  python run_ev_penetration_sensitivity_v3.py --mode grid \
      --combos "0.10,10,0.6;0.50,10,0.6;0.50,1,0.6"
"""

from __future__ import annotations
import os, sys, json, time, argparse, itertools
import numpy as np
import pandas as pd

import ev_generation as evg
from scenario_generator import (
    BUILDING_META_CSV, BUILDING_HVAC_CSV, EV_TOTAL_CSV,
    CFG, DR_EVENT_HOURS,
    apply_hvac_dr, cap_rebound_at_aggregate,
    aggregate_to_nodes, _load_assignment, _load_gfa_series,
    DEFAULT_HVAC_CURTAIL_ALPHA, DEFAULT_PRECOOL_EFFICIENCY,
    EV_PEAK_POWER_FRACTION,
)
from tariff_hk2026 import (
    compute_building_cost_hkd, ev_price_vector_2026,
    compute_building_demand_cost_hkd,   # ★ 新增
)
from run_scenarios import GRID_DIR, run_one_scenario
from coordinated_optimizer import (
    prepare_joint_context, optimize_joint,
)
from tariff_hk2026 import (
    compute_building_cost_hkd, ev_price_vector_2026,
    compute_building_demand_cost_hkd,
    compute_zone_demand_cost_hkd,        # ★ 新增
)
# ============================================================
# 路径
# ============================================================
BASE = r"C:\DATAD\download_by\两周任务-冲！\project2.0\data\processed"
EV_META_CSV = os.path.join(BASE, "EV", "ev_station_meta.csv")
HOURLY_XLSX = evg.HOURLY_XLSX
OUT_DIR = os.path.join(BASE, "sensitivity_v4")
os.makedirs(OUT_DIR, exist_ok=True)
FIXED_DIST_TX_JSON = os.path.join(
    BASE, "scenario_results", "fixed_dist_tx_kva_s0.json"
)

# ============================================================
# 扫描网格
# ============================================================
EV_PEN_GRID       = [0.05, 0.10, 0.20, 0.30, 0.50]
CHARGER_MULT_GRID = [1.0, 5.0, 10.0]
DIST_TX_SCALE_GRID = [1.0, 0.8, 0.6]   # 1.0 基准；0.8 收紧20%；0.6 收紧40%
FLEX_SHARE_GRID     = [0.0,0.25,0.5,0.75,1.0]      # ★ Todo 5
# EV_PEN_GRID       = [0.05]
# CHARGER_MULT_GRID = [1.0]
# DIST_TX_SCALE_GRID = [1.0]   # 1.0 基准；0.8 收紧20%；0.6 收紧40%
# FLEX_SHARE_GRID     = [0.0]      # ★ Todo 5
# ZONE_CAPACITY_FACTOR = 0.90                  # ★ 节点约束（默认不用，--zone-cap 才启用）
SEED = 42
DT_H = 0.25
VALLEY_HOURS = set(range(22, 24)) | set(range(0, 6))   # 22:00–06:00


def log(msg):
    print(f"[v3] {msg}", flush=True)


# ============================================================
# 1. 基础数据
# ============================================================
def load_base():
    log("载入基础数据 ...")
    bldg_total, ev_raw, bldg_flat, ev_flat, n_node = _load_assignment()

    hvac = pd.read_csv(BUILDING_HVAC_CSV, index_col=0)
    hvac.columns = hvac.columns.astype(str)
    hvac = hvac.reindex(columns=bldg_total.columns).fillna(0.0)

    n_ts = min(len(bldg_total), len(hvac))
    timestamps = pd.date_range("2024-01-01", periods=n_ts, freq="15min")
    bldg_total = bldg_total.iloc[:n_ts].copy(); bldg_total.index = timestamps
    hvac = hvac.iloc[:n_ts].copy(); hvac.index = timestamps

    meta_ev = pd.read_csv(EV_META_CSV, dtype={"station_id": str})
    meta_ev = meta_ev[meta_ev["station_id"].isin(ev_raw.columns)].reset_index(drop=True)
    meta_bldg = pd.read_csv(BUILDING_META_CSV, dtype={"building_id": str})
    gfa_series = _load_gfa_series(hvac.columns)
    hourly_var = evg.load_hourly_variation(HOURLY_XLSX)

    log(f"  n_node={n_node}, n_ts={n_ts}, "
        f"建筑={bldg_total.shape[1]}, EV站点={len(meta_ev)}")
    return {
        "bldg_total": bldg_total, "hvac": hvac, "ev_raw": ev_raw,
        "bldg_flat": bldg_flat, "ev_flat": ev_flat, "n_node": n_node,
        "timestamps": timestamps, "meta_ev": meta_ev,
        "meta_bldg": meta_bldg, "gfa_series": gfa_series,
        "hourly_var": hourly_var,
    }


# ============================================================
# 2. EV 曲线：解除 max_service，重新蒙特卡洛
# ============================================================
def build_ev_curve(meta_ev, hourly_var, ev_pen, charger_mult,
                   columns, timestamps, seed=SEED):
    evg.rng = np.random.default_rng(seed)
    data = {}
    for _, r in meta_ev.iterrows():
        sid = str(r["station_id"])
        if sid not in columns:
            continue
        qc = max(int(round(float(r["quick_count"]) * charger_mult)), 0)
        sc = max(int(round(float(r["semi_count"]) * charger_mult)), 0)
        daily_ev = float(r["total_daily_traffic"]) * float(ev_pen) * evg.DAILY_CHARGE_PROB
        q, m = evg.simulate_station(daily_ev, qc, sc, hourly_var, "All")
        data[sid] = q + m
    return pd.DataFrame(data, index=timestamps).reindex(columns=columns, fill_value=0.0)


# ============================================================
# 3. EV V1G 协调 / 简单
# ============================================================
def apply_ev_v1g_coordinated(ev_wide, timestamps,
                             peak_hours=DR_EVENT_HOURS,
                             valley_hours=VALLEY_HOURS,
                             peak_power_fraction=0.2,
                             conservation_tol=0.02):
    ev = ev_wide.copy()
    peak_mask = np.array([t.hour in peak_hours for t in timestamps])
    valley_mask = np.array([t.hour in valley_hours for t in timestamps])
    if not valley_mask.any():
        valley_mask = ~peak_mask

    for col in ev.columns:
        series = ev[col].values.astype(float)
        e_orig = series.sum() * DT_H
        if e_orig <= 0:
            continue
        shifted_kwh = series[peak_mask].sum() * DT_H * (1.0 - peak_power_fraction)
        series[peak_mask] = series[peak_mask] * peak_power_fraction
        v_vals = series[valley_mask]
        v_sum_kwh = v_vals.sum() * DT_H
        if shifted_kwh <= 0:
            ev[col] = series; continue
        if v_sum_kwh > 0:
            series[valley_mask] = v_vals * (1.0 + shifted_kwh / v_sum_kwh)
        else:
            n_val = int(valley_mask.sum())
            series[valley_mask] += shifted_kwh / (n_val * DT_H)
        e_new = series.sum() * DT_H
        if abs(e_new - e_orig) / max(e_orig, 1e-9) > conservation_tol:
            series = ev_wide[col].values.astype(float)
        ev[col] = series
    return ev


def _apply_ev_v1g_naive(ev_wide, timestamps, peak_hours=DR_EVENT_HOURS,
                        peak_power_fraction=0.2, conservation_tol=0.02):
    ev = ev_wide.copy()
    peak_mask = np.array([t.hour in peak_hours for t in timestamps])
    non_peak = ~peak_mask
    for col in ev.columns:
        s = ev[col].values.astype(float)
        e0 = s.sum() * DT_H
        if e0 <= 0:
            continue
        shifted = s[peak_mask].sum() * DT_H * (1.0 - peak_power_fraction)
        s[peak_mask] *= peak_power_fraction
        np_sum = s[non_peak].sum() * DT_H
        if np_sum > 0 and shifted > 0:
            s[non_peak] *= (1.0 + shifted / np_sum)
        e1 = s.sum() * DT_H
        if abs(e1 - e0) / max(e0, 1e-9) > conservation_tol:
            s = ev_wide[col].values.astype(float)
        ev[col] = s
    return ev

import hashlib

def _ev_signature(ev_wide):
    """轻量 EV 曲线签名，用于缓存键。"""
    arr = np.ascontiguousarray(ev_wide.values.astype(np.float32))
    return hashlib.md5(arr.tobytes()).hexdigest()[:12]


def _compute_s2(base, ev_wide, mode="zone_lp"):
    """
    返回 (b_S2, h_S2, info)。
    ★ ev_wide 显式传入（不再用 base["ev_raw"]），确保 S2 的刚性 EV 与当前组合一致。
    """
    ts = base["timestamps"]
    b = base["bldg_total"]
    h = base["hvac"]

    if mode == "zone_lp":
        from building_optimizer import optimize_hvac_zone_lp

        ctx = _get_joint_ctx_cached(base)
        hvac_zone  = ctx["hvac_zone"]
        other_zone = ctx["other_zone"]
        price_zone = ctx["price_zone"]
        n_zones    = ctx["n_zones"]
        bldg_zone  = ctx["bldg_zone"]

        # ★ 用 ev_wide，不是 base["ev_raw"]
        ev_rigid_zone = np.zeros_like(hvac_zone)
        for sid, z in ctx.get("ev_zone_of_station", {}).items():
            if sid in ev_wide.columns and 0 <= z < n_zones:
                ev_rigid_zone[:, z] += ev_wide[sid].values.astype(float)

        gfa_zone = np.zeros(n_zones)
        for j, bid in enumerate(h.columns):
            z = bldg_zone.get(str(bid), 0)
            gfa_zone[z] += float(base["gfa_series"].get(str(bid), 1000.0))

        p_zone, z_peaks, dT_zone, info = optimize_hvac_zone_lp(
            hvac_zone, other_zone, price_zone, gfa_zone,
            ev_rigid_zone=ev_rigid_zone,
            pf=CFG["power_factor"],
        )
        log(f"  [S2 zone_lp] status={info.get('status')} | "
            f"E={info.get('energy_orig_kwh', 0):.0f} → "
            f"{info.get('energy_opt_kwh', 0):.0f} kWh | "
            f"ΔT∈[{info.get('dT_min_c', 0):+.2f},"
            f"{info.get('dT_max_c', 0):+.2f}]°C")

        h_S2 = h.copy()
        for j, bid in enumerate(h.columns):
            z = bldg_zone.get(str(bid), 0)
            hz_t = hvac_zone[:, z]
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(hz_t > 1e-9, p_zone[:, z] / hz_t, 1.0)
            h_S2.iloc[:, j] = h.iloc[:, j].values * ratio
        b_S2 = b - (h - h_S2)
        return b_S2, h_S2, info

    if mode == "bldg_lp":
        from building_optimizer import (
            optimize_hvac_fleet, build_building_price_matrix,
        )
        price_mat = build_building_price_matrix(b, base["meta_bldg"])
        h_S2, _rep = optimize_hvac_fleet(
            h, b, price_mat, base["gfa_series"],
            pf=CFG["power_factor"], verbose=False,
        )
        b_S2 = b - (h - h_S2)
        return b_S2, h_S2, {"status": "optimal"}

    # rule
    h_S2 = apply_hvac_dr(h, ts, alpha=DEFAULT_HVAC_CURTAIL_ALPHA,
                         pre_cool_efficiency=DEFAULT_PRECOOL_EFFICIENCY,
                         gfa_m2_series=base["gfa_series"])
    b_S2 = b - (h - h_S2)
    return b_S2, h_S2, {"status": "rule"}


def _get_s2_cached(base, ev_wide, mode="zone_lp"):
    """★ 缓存键含 EV 曲线签名，避免不同组合共用同一 S2。"""
    if "_s2_cache" not in base:
        base["_s2_cache"] = {}
    key = (mode, _ev_signature(ev_wide))
    if key not in base["_s2_cache"]:
        log(f"  [S2] 正在解 HVAC LP（mode={mode}, ev_sig={key[1]}）...")
        base["_s2_cache"][key] = _compute_s2(base, ev_wide, mode=mode)
        log(f"  [S2] 完成")
    return base["_s2_cache"][key]
def _compute_ev_dispatch(base, ev_wide, mode="lp",
                         ev_peak_fraction=EV_PEAK_POWER_FRACTION,
                         charger_mult=1.0,
                         flex_share=1.0,
                         demand_penalty_kw=0.0):        # ★ 新增
    ts = base["timestamps"]
    e0 = ev_wide
    e_naive = _apply_ev_v1g_naive(e0, ts, peak_power_fraction=ev_peak_fraction)

    if mode == "lp":
        from ev_optimizer import optimize_ev_fleet
        # 兼容旧版 optimize_ev_fleet（可能不支持 demand_penalty_kw）
        try:
            e_lp, _rep = optimize_ev_fleet(
                e0, base["meta_ev"], ts,
                charger_mult=charger_mult, verbose=False,
                flex_share=flex_share,
                demand_penalty_kw=demand_penalty_kw,
            )
        except TypeError:
            e_lp, _rep = optimize_ev_fleet(
                e0, base["meta_ev"], ts,
                charger_mult=charger_mult, verbose=False,
                flex_share=flex_share,
            )
        return e_lp, e_naive

    e_rule = apply_ev_v1g_coordinated(
        e0, ts, peak_power_fraction=ev_peak_fraction,
    )
    return e_rule, e_naive
def _get_joint_ctx_cached(base, use_zone_capacity=False):
    if "_joint_ctx" not in base:
        ba = pd.read_csv(os.path.join(GRID_DIR, "grid_bldg_assignment.csv"))
        ba["building_id"] = ba["building_id"].astype(str)
        if "weight" not in ba.columns:
            ba["weight"] = 1.0
        ea = pd.read_csv(os.path.join(GRID_DIR, "grid_ev_assignment.csv"))
        ea["station_id"] = ea["station_id"].astype(str)
        log("  [joint_ctx] 正在准备 zone 聚合 ...")
        base["_joint_ctx"] = prepare_joint_context(
            base["hvac"], base["bldg_total"], ba,
            base["meta_bldg"], base["n_node"], CFG,
            ev_flat_df=ea,        # ★ 新增
        )
        log(f"  [joint_ctx] 完成：n_zones={base['_joint_ctx']['n_zones']}")
    return base["_joint_ctx"]

def _compute_zone_capacity_kw(base, ctx, factor=0.90):
    """
    用 S0（原始建筑 + 原始 EV）的 zone 峰值 × factor 作为 zone 容量。
    factor=0.9 表示允许 10% 余量，相当于轻微收紧。
    """
    hvac_zone = ctx["hvac_zone"]      # MW
    other_zone = ctx["other_zone"]    # MW
    n_ts, n_zones = hvac_zone.shape
    ev_zone_mw = np.zeros((n_ts, n_zones))
    ev_raw = base["ev_raw"]
    for sid, z in ctx.get("ev_zone_of_station", {}).items():
        if sid in ev_raw.columns:
            ev_zone_mw[:, z] += ev_raw[sid].values / 1000.0
    total_zone_mw = hvac_zone + other_zone + ev_zone_mw
    zone_peak_mw = total_zone_mw.max(axis=0)
    return (zone_peak_mw * 1000.0 * factor).astype(float)

def _get_zone_demand_ctx_cached(base):
    """缓存 zone 计费所需的 bldg_flat / ev_flat / zone_of_node。"""
    if "_zone_demand_ctx" not in base:
        ba = pd.read_csv(os.path.join(GRID_DIR, "grid_bldg_assignment.csv"))
        ba["building_id"] = ba["building_id"].astype(str)
        if "weight" not in ba.columns:
            ba["weight"] = 1.0
        ea = pd.read_csv(os.path.join(GRID_DIR, "grid_ev_assignment.csv"))
        ea["station_id"] = ea["station_id"].astype(str)
        if "weight" not in ea.columns:
            ea["weight"] = 1.0
        ctx = _get_joint_ctx_cached(base)
        base["_zone_demand_ctx"] = {
            "bldg_flat": ba,
            "ev_flat": ea,
            "zone_of_node": ctx["zone_of_node"],
        }
    return base["_zone_demand_ctx"]
# ============================================================
# 4. 总成本
# ============================================================
def total_cost(bldg_wide, ev_wide, base, timestamps,
               month=8, pf=0.95, mode="zone"):
    """
    建筑 + EV 日成本。
    mode="bldg": 需量费逐建筑算（客户视角，旧行为）
    mode="zone": 需量费按 zone 聚合算（与 S3 LP 目标一致）
    """
    bldg_energy_cost = compute_building_cost_hkd(
        bldg_wide, base["meta_bldg"], month=month)

    if mode == "bldg":
        bldg_demand_cost = compute_building_demand_cost_hkd(
            bldg_wide, base["meta_bldg"], pf=pf)
    else:  # mode == "zone"
        zctx = _get_zone_demand_ctx_cached(base)
        bldg_demand_cost = compute_zone_demand_cost_hkd(
            bldg_wide, ev_wide, base["meta_bldg"],
            zctx["bldg_flat"], zctx["ev_flat"],
            zctx["zone_of_node"], pf=pf)

    bldg_cost = float(bldg_energy_cost) + float(bldg_demand_cost)

    ev_kw = ev_wide.sum(axis=1).values.astype(float)
    ev_daily_kwh = float(ev_kw.sum() * DT_H)
    if ev_daily_kwh <= 0:
        return bldg_cost, 0.0, bldg_cost
    price = ev_price_vector_2026(timestamps, ev_daily_kwh,
                                 month=month, residential_tou=True)
    ev_cost = float(np.sum(ev_kw * DT_H * price))
    return bldg_cost, float(ev_cost), float(bldg_cost + ev_cost)
# ============================================================
# 5. 生成 S0–S3（固定 bldg_mult=1.0）
# ============================================================
def build_scenarios_v3(base, ev_wide,
                       hvac_alpha=DEFAULT_HVAC_CURTAIL_ALPHA,
                       ev_peak_fraction=EV_PEAK_POWER_FRACTION,
                       pre_cool_efficiency=DEFAULT_PRECOOL_EFFICIENCY,
                       bldg_optimizer_mode="zone_lp",
                       ev_optimizer_mode="lp",
                       charger_mult=1.0,
                       flex_share=1.0,
                       joint_optimizer=True,
                       use_zone_capacity=False,
                       zone_capacity_factor=0.90,
                       ev_demand_penalty_kw=0.0):      # ★ 新增参数
    ts = base["timestamps"]
    b = base["bldg_total"]
    h = base["hvac"]

    # ★ Bug A 修复：传 ev_wide
    b_S2, h_S2, _s2_info = _get_s2_cached(base, ev_wide, mode=bldg_optimizer_mode)

    # S1（EV 单主体）
    e0 = ev_wide.copy()
    e_lp, e_naive = _compute_ev_dispatch(
        base, e0, mode=ev_optimizer_mode,
        ev_peak_fraction=ev_peak_fraction,
        charger_mult=charger_mult,
        flex_share=flex_share,
        demand_penalty_kw=ev_demand_penalty_kw,        # ★ 传下去
    )

    # S3（联合）—— 完全不动
    b_S3, e_S3, info = None, None, {
        "status": "skipped", "flex_share": flex_share,
    }
    if joint_optimizer:
        ctx = _get_joint_ctx_cached(base)
        zone_cap = None
        if use_zone_capacity:
            zone_cap = _compute_zone_capacity_kw(
                base, ctx, factor=zone_capacity_factor)
        b_S3, e_S3, info = optimize_joint(
            ctx, h, b, e0, base["meta_ev"], ts,
            base["gfa_series"],
            charger_mult=charger_mult,
            pf=CFG["power_factor"],
            flex_share=flex_share,
            zone_capacity_kw=zone_cap,
            s2_hvac_wide=h_S2,
            s1_ev_wide=e_lp,
        )
        if info["status"] != "optimal" or b_S3 is None:
            log(f"  ⚠️ 联合 LP 失败（flex={flex_share}, zone_cap={use_zone_capacity}），S3 回退到拼接")
            b_S3, e_S3 = b_S2, e_lp
    else:
        b_S3, e_S3 = b_S2, e_lp

    scen = {
        "S0_baseline":    (b,    e0),
        "S1_ev_only":     (b,    e_lp),
        "S2_bldg_only":   (b_S2, e0),
        "S3_coordinated": (b_S3, e_S3),
        "S_naive":        (b_S2, e_naive),
    }

    pf = CFG["power_factor"]
    out = {}
    for name, (bb, ee) in scen.items():
        p, q = aggregate_to_nodes(
            bb, h, ee, base["bldg_flat"], base["ev_flat"],
            base["n_node"], pf=pf, max_node_mw=None)
        p_b, _ = aggregate_to_nodes(
            bb, h, ee * 0, base["bldg_flat"], base["ev_flat"],
            base["n_node"], pf=pf, max_node_mw=None)
        p_e, _ = aggregate_to_nodes(
            bb * 0, h, ee, base["bldg_flat"], base["ev_flat"],
            base["n_node"], pf=pf, max_node_mw=None)
        out[name] = {"node_p_mw": p, "node_q_mvar": q,
                     "bldg_p_mw": p_b, "ev_p_mw": p_e}

    return out, scen, info
# ============================================================
# 6. 指标
# ============================================================
def _scen_metrics(out, name):
    p = out[name]["node_p_mw"]
    return {
        "peak_system_mw": float(p.sum(axis=1).max()),
        "peak_node_mw":   float(p.max()),
        "peak_time":      int(p.sum(axis=1).argmax()),
        "mean_mw":        float(p.sum(axis=1).mean()),
    }


def _dI(metrics, key):
    return (metrics["S3_coordinated"][key]
            - metrics["S1_ev_only"][key]
            - metrics["S2_bldg_only"][key]
            + metrics["S0_baseline"][key])
def evaluate_combo_v3(base, ev_pen, charger_mult,
                      bldg_optimizer_mode="zone_lp",
                      ev_optimizer_mode="lp",
                      flex_share=1.0,
                      use_zone_capacity=False,
                      zone_capacity_factor=0.90,
                      ev_demand_penalty_kw=None):    # ★ 新增
    if ev_demand_penalty_kw is None:
        from tariff_hk2026 import DEMAND_RATE_FIRST_BLOCK_HKD_PER_KVA
        ev_demand_penalty_kw = (
            DEMAND_RATE_FIRST_BLOCK_HKD_PER_KVA
            / 30.0 / CFG["power_factor"]
        )
    ev_wide = build_ev_curve(
            base["meta_ev"], base["hourly_var"], ev_pen, charger_mult,
            columns=base["ev_raw"].columns, timestamps=base["timestamps"],
        )
    out, scen, joint_info = build_scenarios_v3(
        base, ev_wide,
        bldg_optimizer_mode=bldg_optimizer_mode,
        ev_optimizer_mode=ev_optimizer_mode,
        charger_mult=charger_mult,
        flex_share=flex_share,
        use_zone_capacity=use_zone_capacity,
        zone_capacity_factor=zone_capacity_factor,
        ev_demand_penalty_kw=ev_demand_penalty_kw,   # ★ 传递
    )


    met = {n: _scen_metrics(out, n) for n in
           ["S0_baseline", "S1_ev_only", "S2_bldg_only",
            "S3_coordinated", "S_naive"]}

    p = out
    d_node = (p["S3_coordinated"]["node_p_mw"]
              - p["S1_ev_only"]["node_p_mw"]
              - p["S2_bldg_only"]["node_p_mw"]
              + p["S0_baseline"]["node_p_mw"])
    dI_L2 = float(np.sqrt(np.mean(d_node ** 2)))
    dI_node_max = float(np.max(np.abs(d_node)))

    d_naive = p["S3_coordinated"]["node_p_mw"] - p["S_naive"]["node_p_mw"]
    d_naive_L2 = float(np.sqrt(np.mean(d_naive ** 2)))
    d_naive_max = float(np.max(np.abs(d_naive)))

    # ============================================================
    # ★ 双口径成本评估
    # ============================================================
    ts = base["timestamps"]
    costs_bldg, costs_zone = {}, {}
    for nm, (bb, ee) in scen.items():
        bc, ec, tc = total_cost(bb, ee, base, ts, mode="bldg")
        costs_bldg[nm] = {"bldg": bc, "ev": ec, "total": tc}
        bc, ec, tc = total_cost(bb, ee, base, ts, mode="zone")
        # 拆能量 / 需量
        bldg_energy = compute_building_cost_hkd(
            bb, base["meta_bldg"], month=8)
        zctx = _get_zone_demand_ctx_cached(base)
        bldg_demand = compute_zone_demand_cost_hkd(
            bb, ee, base["meta_bldg"],
            zctx["bldg_flat"], zctx["ev_flat"],
            zctx["zone_of_node"], pf=CFG["power_factor"])
        ev_kw = ee.sum(axis=1).values.astype(float)
        ev_kwh = float(ev_kw.sum() * DT_H)
        ev_energy = 0.0
        if ev_kwh > 0:
            price = ev_price_vector_2026(
                ts, ev_kwh, month=8, residential_tou=True)
            ev_energy = float(np.sum(ev_kw * DT_H * price))
        costs_zone[nm] = {
            "bldg": bc, "ev": ec, "total": tc,
            "energy": float(bldg_energy) + float(ev_energy),   # ★
            "demand": float(bldg_demand),                      # ★
        }

    dI_cost_hkd = (costs_zone["S3_coordinated"]["total"]
                   - costs_zone["S1_ev_only"]["total"]
                   - costs_zone["S2_bldg_only"]["total"]
                   + costs_zone["S0_baseline"]["total"])
    # ★ 能量 / 需量分解
    dI_cost_energy_hkd = (costs_zone["S3_coordinated"]["energy"]
                          - costs_zone["S1_ev_only"]["energy"]
                          - costs_zone["S2_bldg_only"]["energy"]
                          + costs_zone["S0_baseline"]["energy"])
    dI_cost_demand_hkd = (costs_zone["S3_coordinated"]["demand"]
                          - costs_zone["S1_ev_only"]["demand"]
                          - costs_zone["S2_bldg_only"]["demand"]
                          + costs_zone["S0_baseline"]["demand"])
    # ★ 对照：逐建筑口径（旧行为）
    dI_cost_bldg_view_hkd = (costs_bldg["S3_coordinated"]["total"]
                             - costs_bldg["S1_ev_only"]["total"]
                             - costs_bldg["S2_bldg_only"]["total"]
                             + costs_bldg["S0_baseline"]["total"])
    dI_naive_cost_hkd = (costs_zone["S3_coordinated"]["total"]
                         - costs_zone["S_naive"]["total"])

    ev_kw = ev_wide.sum(axis=1).values
    bldg_peak = met["S0_baseline"]["peak_system_mw"]
    ev_peak = float(ev_kw.max() / 1000.0)
    rec = {
        "ev_pen": ev_pen, "charger_mult": charger_mult,
        "flex_share": float(flex_share),
        "use_zone_capacity": int(use_zone_capacity),
        "ev_peak_mw": ev_peak,
        "ev_energy_MWh": float(ev_kw.sum() * DT_H / 1000.0),
        "ev_bldg_ratio": ev_peak / max(bldg_peak, 1e-6),
        "grid_loading_proxy": bldg_peak / max(
            base["n_node"] * CFG["dist_tx_mva"] * CFG["power_factor"], 1e-6),
        "dI_peak_system_mw": _dI(met, "peak_system_mw"),
        "dI_node_L2_mw": dI_L2,
        "dI_node_max_mw": dI_node_max,
        "dS3_vs_naive_L2_mw": d_naive_L2,
        "dS3_vs_naive_max_mw": d_naive_max,
        # ★ 主指标（zone 口径）+ 对照（逐建筑口径）
        "dI_cost_hkd": float(dI_cost_hkd),
        "dI_cost_bldg_view_hkd": float(dI_cost_bldg_view_hkd),
        "dI_naive_cost_hkd": float(dI_naive_cost_hkd),
        # 峰值/时刻
        "S0_peak_mw": met["S0_baseline"]["peak_system_mw"],
        "S0_peak_time": met["S0_baseline"]["peak_time"],
        "S1_peak_mw": met["S1_ev_only"]["peak_system_mw"],
        "S2_peak_mw": met["S2_bldg_only"]["peak_system_mw"],
        "S3_peak_mw": met["S3_coordinated"]["peak_system_mw"],
        "S_naive_peak_mw": met["S_naive"]["peak_system_mw"],
        "S3_minus_naive_peak": (met["S3_coordinated"]["peak_system_mw"]
                                - met["S_naive"]["peak_system_mw"]),
        # ★ LP 状态 + 诊断（新版 optimize_joint 字段）
        "joint_lp_status": joint_info.get("status", "unknown"),
        "joint_z_peaks_sum_kw": joint_info.get("diag", {}).get(
            "z_peaks_sum_kw", np.nan),
        "joint_z_peak_max_kw": joint_info.get("diag", {}).get(
            "z_peak_max_kw", np.nan),
        "joint_n_dt_violated": joint_info.get("n_dt_violated", 0),
        "joint_n_zone_constraints": joint_info.get("n_zone_constraints", 0),
        "joint_diag_diff_hvac_kwh": joint_info.get("diag", {}).get(
            "diff_hvac_S3_vs_S2_kwh", np.nan),
        "joint_diag_diff_ev_kwh": joint_info.get("diag", {}).get(
            "diff_ev_S3_vs_S1_kwh", np.nan),
        "dI_cost_energy_hkd": float(dI_cost_energy_hkd),
        "dI_cost_demand_hkd": float(dI_cost_demand_hkd),
        "ev_demand_penalty_kw": float(ev_demand_penalty_kw),
    }
    rec["joint_diag_dT_min_c"] = joint_info.get("diag", {}).get("dT_min_c", np.nan)
    rec["joint_diag_dT_max_c"] = joint_info.get("diag", {}).get("dT_max_c", np.nan)
    rec["joint_diag_hvac_E_opt_kwh"] = joint_info.get("diag", {}).get("hvac_E_opt_kwh", np.nan)
    rec["joint_diag_hvac_E_orig_kwh"] = joint_info.get("diag", {}).get("hvac_E_orig_kwh", np.nan)

    # ★ 双口径逐场景成本
    for nm in ["S0_baseline", "S1_ev_only", "S2_bldg_only",
               "S3_coordinated", "S_naive"]:
        rec[f"{nm}_cost_bldg_view_hkd"] = costs_bldg[nm]["total"]
        rec[f"{nm}_cost_zone_view_hkd"] = costs_zone[nm]["total"]
        rec[f"{nm}_energy_bldg_hkd"] = costs_zone[nm]["bldg"] - (
            costs_zone[nm]["bldg"] - costs_bldg[nm]["bldg"])  # 保留占位
        rec[f"{nm}_ev_cost_hkd"] = costs_zone[nm]["ev"]

    return rec, out, ev_wide
# ============================================================
# 7. OpenDSS 模式（带 dist_tx_scale）
# ============================================================
def evaluate_combo_grid_v3(base, ev_pen, charger_mult, dist_tx_scale,
                           fixed_dist_tx_kva,
                           flex_share=1.0,              # ★ 新增
                           use_zone_capacity=False,      # ★ 新增
                           zone_capacity_factor=0.90):
    rec, out, _ = evaluate_combo_v3(
        base, ev_pen, charger_mult,
        flex_share=flex_share,                # ★ 传下去
        use_zone_capacity=use_zone_capacity,
        zone_capacity_factor=zone_capacity_factor,
    )

    # ★ 关键：对配变容量整体缩放
    fixed_scaled = {k: float(v) * float(dist_tx_scale)
                    for k, v in fixed_dist_tx_kva.items()}

    tag = f"ev{ev_pen}_ch{charger_mult}_tx{dist_tx_scale}"
    sub_dir = os.path.join(OUT_DIR, "grid_runs", tag)
    os.makedirs(sub_dir, exist_ok=True)

    gr = {}
    for name in ["S0_baseline", "S1_ev_only", "S2_bldg_only", "S3_coordinated"]:
        d = out[name]
        res = run_one_scenario(
            name, d["node_p_mw"], d["node_q_mvar"],
            d["bldg_p_mw"], d["ev_p_mw"], base["timestamps"],
            fixed_dist_tx_kva=fixed_scaled, out_dir=sub_dir,
        )
        conv = res["converged"]
        vm = res["vm"][conv]; line = res["line_load"][conv]
        trafo = res["trafo_load"][conv]
        with np.errstate(all="ignore"):
            gr[name] = {
                "vm_min": float(np.nanmin(vm)) if vm.size else np.nan,
                "line_max_%": float(np.nanmax(line)) if line.size else np.nan,
                "trafo_max_%": float(np.nanmax(trafo)) if trafo.size else np.nan,
                "loss_peak_MW": float(np.nanmax(res["p_loss"][:, 0])) if conv.any() else np.nan,
                "line_overload_steps": int(np.sum(np.any(
                    (line > 100.0) & np.isfinite(line), axis=1))) if line.size else 0,
                "trafo_overload_steps": int(np.sum(np.any(
                    (trafo > 100.0) & np.isfinite(trafo), axis=1))) if trafo.size else 0,
            }
    out_rec = dict(rec)
    out_rec["dist_tx_scale"] = float(dist_tx_scale)
    for name in ["S0_baseline", "S1_ev_only", "S2_bldg_only", "S3_coordinated"]:
        for k, v in gr[name].items():
            out_rec[f"{name}_{k}"] = v
    for k in ["line_max_%", "trafo_max_%", "loss_peak_MW",
              "line_overload_steps", "trafo_overload_steps", "vm_min"]:
        out_rec[f"dI_{k}"] = (
            gr["S3_coordinated"][k] - gr["S1_ev_only"][k]
            - gr["S2_bldg_only"][k] + gr["S0_baseline"][k])
    return out_rec


# ============================================================
# 8. 画图
# ============================================================
def make_plots(load_df, grid_df=None):
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        log(f"跳过画图：{e}"); return

    # 负荷层面：ev_pen × charger_mult 热图
    for col, title, fname, fmt in [
        ("dI_peak_system_mw", "ΔI peak (system, MW)", "dI_system", "{:.3f}"),
        ("dI_node_L2_mw",     "ΔI node L2 (MW)",      "dI_L2",     "{:.4f}"),
        ("dI_cost_hkd",       "ΔI cost (HKD/day)",    "dI_cost",   "{:.0f}"),
    ]:
        pivot = load_df.pivot_table(index="charger_mult", columns="ev_pen",
                                    values=col, aggfunc="mean")
        vmax = max(abs(np.nanmin(pivot.values)), abs(np.nanmax(pivot.values)), 1e-9)
        fig, ax = plt.subplots(figsize=(7, 4))
        im = ax.imshow(pivot.values, aspect="auto", cmap="RdBu_r",
                       vmin=-vmax, vmax=vmax)
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([f"{v:.2f}" for v in pivot.columns])
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([f"×{v:.0f}" for v in pivot.index])
        ax.set_xlabel("EV penetration"); ax.set_ylabel("Charger multiplier")
        ax.set_title(title)
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                v = pivot.values[i, j]
                if np.isfinite(v):
                    ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8)
        fig.colorbar(im, ax=ax)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"sens_{fname}.png"), dpi=150)
        plt.close()

    # 网格层面：dI_trafo_max_% vs dist_tx_scale
    if grid_df is not None and len(grid_df):
        fig, ax = plt.subplots(figsize=(7, 4))
        for (ev, ch), grp in grid_df.groupby(["ev_pen", "charger_mult"]):
            grp = grp.sort_values("dist_tx_scale")
            ax.plot(grp["dist_tx_scale"], grp["dI_trafo_max_%"],
                    marker="o", label=f"ev={ev:.2f}, ch=×{ch:.0f}")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel("dist_tx_scale (1.0 = baseline)")
        ax.set_ylabel("ΔI trafo_max (%)")
        ax.set_title("Interaction vs transformer capacity tightening")
        ax.legend(fontsize=7, ncol=2)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "sens_dI_trafo_vs_scale.png"), dpi=150)
        plt.close()

        fig, ax = plt.subplots(figsize=(7, 4))
        for (ev, ch), grp in grid_df.groupby(["ev_pen", "charger_mult"]):
            grp = grp.sort_values("dist_tx_scale")
            ax.plot(grp["dist_tx_scale"], grp["S3_coordinated_trafo_overload_steps"],
                    marker="o", label=f"ev={ev:.2f}, ch=×{ch:.0f}")
        ax.set_xlabel("dist_tx_scale")
        ax.set_ylabel("S3 trafo overload steps")
        ax.set_title("Overload steps vs transformer capacity tightening")
        ax.legend(fontsize=7, ncol=2)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "sens_overload_vs_scale.png"), dpi=150)
        plt.close()
    log("图已保存")


# ============================================================
# 9. 主流程
# ============================================================
def parse_combos(s):
    out = []
    for part in s.split(";"):
        part = part.strip()
        if not part:
            continue
        vals = [v.strip() for v in part.split(",")]
        if len(vals) == 3:
            # ev,ch,scale → 默认 flex=1.0, uzc=0
            ev, ch, sc = vals
            out.append((float(ev), float(ch), 1.0, 0, float(sc)))
        elif len(vals) == 5:
            ev, ch, fs, uzc, sc = vals
            out.append((float(ev), float(ch), float(fs), int(uzc), float(sc)))
        else:
            raise ValueError(f"combos 格式错误: {part}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["load", "grid", "all"], default="all")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--combos", type=str, default=None)
    ap.add_argument("--zone-cap", action="store_true",
                    help="启用 zone 容量约束（默认关闭）")
    ap.add_argument("--zone-factor", type=float, default=0.90,
                    help="zone 容量系数（默认 0.90 = 用 S0 峰值的 90%%）")
    args = ap.parse_args()

    t0 = time.time()
    log("=" * 60)
    log(f"EV 渗透率 × 桩数 × flex_share 敏感性 v4  mode={args.mode}")
    log(f"  flex_share 扫描: {FLEX_SHARE_GRID}")
    log(f"  zone_capacity: {args.zone_cap} (factor={args.zone_factor})")
    log("=" * 60)

    base = load_base()

    load_csv = os.path.join(OUT_DIR, "sensitivity_v3_load_flex.csv")
    if args.mode in ("load", "all"):
        if os.path.exists(load_csv) and not args.combos:
            log(f"发现 {load_csv}，跳过（删除可重跑）")
            load_df = pd.read_csv(load_csv)
        else:
            # ★ 3D 网格 (ev_pen × charger_mult × flex_share)
            grid_full = list(itertools.product(
                EV_PEN_GRID, CHARGER_MULT_GRID, FLEX_SHARE_GRID))
            rows = []
            for i, (ev, ch, fs) in enumerate(grid_full):
                try:
                    rec, _, _ = evaluate_combo_v3(
                        base, ev, ch,
                        flex_share=fs,
                        use_zone_capacity=args.zone_cap,
                        zone_capacity_factor=args.zone_factor,
                    )
                    rows.append(rec)
                    log(f"  [{i+1}/{len(grid_full)}] ev={ev} ch={ch} flex={fs} "
                        f"| dI_sys={rec['dI_peak_system_mw']:+.3f} "
                        f"| dI_L2={rec['dI_node_L2_mw']:.4f} "
                        f"| dI_cost={rec['dI_cost_hkd']:+.1f} "
                        f"| Δhvac={rec['joint_diag_diff_hvac_kwh']:.1f}kWh "
                        f"| Δev={rec['joint_diag_diff_ev_kwh']:.1f}kWh")
                except Exception as e:
                    log(f"  [{i+1}/{len(grid_full)}] 失败 {ev},{ch},{fs}: {e}")
            load_df = pd.DataFrame(rows)
            load_df.to_csv(load_csv, index=False)
            log(f"负荷结果 → {load_csv}")
        make_plots(load_df, None)
    else:
        load_df = pd.read_csv(load_csv) if os.path.exists(load_csv) else None

        # ---------- OpenDSS（3D） ----------
    grid_csv = os.path.join(OUT_DIR, "sensitivity_v3_grid.csv")
    if args.mode in ("grid", "all"):
        if load_df is None:
            raise RuntimeError("请先跑 --mode load")
        if not os.path.exists(FIXED_DIST_TX_JSON):
            raise FileNotFoundError(f"缺少 {FIXED_DIST_TX_JSON}")
        with open(FIXED_DIST_TX_JSON, encoding="utf-8") as f:
            fixed = json.load(f)

        # ★ 选组合：5 元组 (ev, ch, flex, uzc, scale)
        if args.combos:
            combos_3d = parse_combos(args.combos)
            log(f"指定 combos → {len(combos_3d)} 个 grid 运行")
        else:
            s = load_df.copy()
            s["score"] = (s["dI_node_L2_mw"].abs()
                          + s["dS3_vs_naive_L2_mw"].abs()
                          + s["dI_cost_hkd"].abs() / 1e6)
            top = s.sort_values("score", ascending=False).head(args.topk)
            combos_3d = [
                (float(r["ev_pen"]), float(r["charger_mult"]),
                float(r["flex_share"]), int(r["use_zone_capacity"]),
                float(sc))
                for _, r in top.iterrows()              # ← 改成 iterrows
                for sc in DIST_TX_SCALE_GRID
            ]
            log(f"选中 Top-{args.topk}，叠乘 {len(DIST_TX_SCALE_GRID)} 个 scale "
                f"→ {len(combos_3d)} 个 grid 运行")

        # ★ 检查已完成的（兼容旧 CSV：缺 flex_share/uzc 时按默认值 1.0/0 读）
        existing = pd.read_csv(grid_csv) if os.path.exists(grid_csv) else pd.DataFrame()
        done = set()
        if len(existing):
            for _, r in existing.iterrows():
                done.add((
                    float(r["ev_pen"]), float(r["charger_mult"]),
                    float(r.get("flex_share", 1.0)),
                    int(r.get("use_zone_capacity", 0)),
                    float(r["dist_tx_scale"]),
                ))
        rows = [] if not len(existing) else existing.to_dict("records")

        # ★ 统一循环（5 元组解包）
        for i, (ev, ch, fs, uzc, sc) in enumerate(combos_3d):
            key = (float(ev), float(ch), float(fs), int(uzc), float(sc))
            if key in done:
                log(f"  [{i+1}/{len(combos_3d)}] 已存在，跳过 {key}")
                continue
            log(f"  [{i+1}/{len(combos_3d)}] OpenDSS: "
                f"ev={ev} ch={ch} flex={fs} uzc={uzc} tx={sc}")
            try:
                rec = evaluate_combo_grid_v3(
                    base, ev, ch, sc, fixed,
                    flex_share=fs,
                    use_zone_capacity=bool(uzc),
                    zone_capacity_factor=args.zone_factor,
                )
                rows.append(rec)
                pd.DataFrame(rows).to_csv(grid_csv, index=False)
                log(f"    → dI_line={rec['dI_line_max_%']:+.3f}%, "
                    f"dI_trafo={rec['dI_trafo_max_%']:+.3f}%, "
                    f"overload(steps) S0/S1/S2/S3 = "
                    f"{rec['S0_baseline_trafo_overload_steps']}/"
                    f"{rec['S1_ev_only_trafo_overload_steps']}/"
                    f"{rec['S2_bldg_only_trafo_overload_steps']}/"
                    f"{rec['S3_coordinated_trafo_overload_steps']}")
            except Exception as e:
                log(f"    ❌ {e}")
        pd.DataFrame(rows).to_csv(grid_csv, index=False)
        make_plots(load_df, pd.DataFrame(rows) if rows else None)
if __name__ == "__main__":
    main()