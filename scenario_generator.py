# -*- coding: utf-8 -*-
"""
scenario_generator.py
生成 S0–S3 四个场景的节点级 96×N_node 有功/无功负荷。
"""

from __future__ import annotations

import os
import json
import numpy as np
import pandas as pd

from grid_generation import (
    CFG,
    log,
    balance_node_loads,
)
from tariff_hk2026 import compute_building_cost_hkd

# ============================================================
# 路径
# ============================================================
BASE = r"C:\DATAD\download_by\两周任务-冲！\project2.0\data\processed"
BUILDING_META_CSV  = os.path.join(BASE, "building", "building_meta.csv")
BUILDING_TOTAL_CSV = os.path.join(BASE, "building", "building_total_15min_wide.csv")
BUILDING_HVAC_CSV  = os.path.join(BASE, "building", "building_hvac_15min_wide.csv")
EV_TOTAL_CSV       = os.path.join(BASE, "EV", "ev_loads_15min_wide.csv")
GRID_DIR           = os.path.join(BASE, "grid")
OUT_DIR            = os.path.join(BASE, "scenarios")
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
# 电价与 DR 参数
# ============================================================
TARIFF_BASE_HKD_PER_KWH = 1.195
EV_TOU_DELTA_HKD = 0.187
TOU_PEAK_HOURS  = list(range(16, 23))
DR_EVENT_HOURS = list(range(15, 19))

TEF_WH_PER_M2_PER_K = 8.35
TEF_RANGE = (4.7, 12.0)
NORMALIZED_TAU_H_PER_C = (3.0, 7.0)
ASHRAE_CAT_II_DT_LIMIT = 1.7
ASHRAE_CAT_III_DT_LIMIT = 2.2
DEFAULT_HVAC_CURTAIL_ALPHA = 0.20
DEFAULT_PRECOOL_EFFICIENCY = 0.85

EV_DAILY_ENERGY_CONSERVATION_TOL = 0.02
EV_PEAK_POWER_FRACTION = 0.20

HK_FUEL = {1: 0.354, 2: 0.354, 3: 0.340, 4: 0.304, 5: 0.260,
           6: 0.313, 7: 0.419, 8: 0.573, 9: 0.607, 10: 0.593}
RES_TIERS = [(150, 0.863), (150, 1.002), (200, 1.141), (200, 1.377),
             (300, 1.516), (500, 1.655), (float("inf"), 1.794)]
NONRES_TIERS = [(500, 1.246), (1000, 1.286), (18500, 1.397),
                (float("inf"), 1.424)]


def marginal_price_hkd_per_kwh(tiers, month, kwh_month):
    remaining = kwh_month
    last_tier_price = tiers[0][1]
    for width, price in tiers:
        last_tier_price = price
        take = min(remaining, width)
        remaining -= take
        if remaining <= 0:
            break
    fuel = HK_FUEL.get(month, 0.354)
    return last_tier_price + fuel


def _power_factor_q(p_mw: np.ndarray, pf: float = 0.95) -> np.ndarray:
    tan_phi = np.tan(np.arccos(pf))
    return p_mw * tan_phi

def _load_assignment():
    bldg = pd.read_csv(BUILDING_TOTAL_CSV, index_col=0)
    ev = pd.read_csv(EV_TOTAL_CSV, index_col=0)
    bldg.columns = bldg.columns.astype(str)
    ev.columns = ev.columns.astype(str)
    n_ts = min(len(bldg), len(ev))
    bldg = bldg.iloc[:n_ts].reset_index(drop=True)
    ev = ev.iloc[:n_ts].reset_index(drop=True)

    assign_path_b = os.path.join(GRID_DIR, "grid_bldg_assignment.csv")
    assign_path_e = os.path.join(GRID_DIR, "grid_ev_assignment.csv")
    if not (os.path.exists(assign_path_b) and os.path.exists(assign_path_e)):
        raise FileNotFoundError(
            f"缺少挂接关系文件：{assign_path_b} 或 {assign_path_e}。"
            f"请先运行 grid_generation.py"
        )

    ba = pd.read_csv(assign_path_b)
    ea = pd.read_csv(assign_path_e)
    ba["building_id"] = ba["building_id"].astype(str)
    ea["station_id"] = ea["station_id"].astype(str)
    if "weight" not in ba.columns:
        ba["weight"] = 1.0
    if "weight" not in ea.columns:
        ea["weight"] = 1.0

    keep_b_set = set(ba["building_id"]).intersection(bldg.columns)
    keep_e_set = set(ea["station_id"]).intersection(ev.columns)

    bldg = bldg[[c for c in bldg.columns if c in keep_b_set]]
    ev = ev[[c for c in ev.columns if c in keep_e_set]]

    ba = ba[ba["building_id"].isin(keep_b_set)].reset_index(drop=True)
    ea = ea[ea["station_id"].isin(keep_e_set)].reset_index(drop=True)

    n_node = CFG["n_zone_sub"] * CFG["n_feeders_per_zone"] * CFG["n_nodes_per_feeder"]
    log(f"读取已有挂接关系：n_node={n_node}, "
        f"bldg 行数（含拆分）={len(ba)} / 唯一 {len(keep_b_set)}, "
        f"ev={len(ea)}")

    bldg_flat = {
        "node": ba["node"].values.astype(int),
        "col_idx": bldg.columns.get_indexer(ba["building_id"]),
        "weight": ba["weight"].values.astype(float),
    }
    ev_flat = {
        "node": ea["node"].values.astype(int),
        "col_idx": ev.columns.get_indexer(ea["station_id"]),
        "weight": ea["weight"].values.astype(float),
    }
    return bldg, ev, bldg_flat, ev_flat, n_node

def build_price_vector_96(tiers, timestamps, daily_kwh_series, month=8):
    kwh_day = float(daily_kwh_series.sum() * 0.25)
    kwh_month = kwh_day * 30.0
    p_marginal = marginal_price_hkd_per_kwh(tiers, month, kwh_month)
    return np.full(len(timestamps), p_marginal)


def build_ev_price_vector_96(timestamps, daily_kwh_series, month=8):
    kwh_month = float(daily_kwh_series.sum() * 0.25) * 30.0
    p_base = marginal_price_hkd_per_kwh(NONRES_TIERS, month, kwh_month)
    prices = np.full(len(timestamps), p_base)
    for i, t in enumerate(timestamps):
        h = t.hour
        if 2 <= h < 6:
            prices[i] += -0.187
        elif (6 <= h < 8) or (23 <= h) or (h < 2):
            prices[i] += -0.093
        else:
            prices[i] += +0.187
    return prices


def _load_gfa_series(columns):
    """返回 building_id -> GFA_m2 的 Series，缺失用中位数并裁剪到 >=1。"""
    meta = pd.read_csv(BUILDING_META_CSV)
    meta["building_id"] = meta["building_id"].astype(str)
    meta = meta.drop_duplicates("building_id").set_index("building_id")
    cols = pd.Index([str(c) for c in columns])
    gfa = pd.to_numeric(meta["GFA_m2"], errors="coerce").reindex(cols)
    med = float(gfa.median()) if gfa.notna().any() else 1000.0
    return gfa.fillna(med).clip(lower=1.0)


def apply_hvac_dr(hvac_wide, timestamps, alpha=0.20,
                  peak_hours=DR_EVENT_HOURS,
                  pre_cool_hours=2.0,
                  pre_cool_efficiency=0.85,
                  gfa_m2_series=None,
                  dt_limit=ASHRAE_CAT_III_DT_LIMIT,
                  tef_wh_per_m2_per_k=TEF_WH_PER_M2_PER_K):
    """
    逐建筑 HVAC DR + 热惯性等效温度约束。
    ΔT_eq = E_curtailed_kWh * 1000 / (TEF * GFA_m2)
    限制 E_curtailed 使 ΔT_eq <= dt_limit。
    """
    hvac = hvac_wide.copy()
    peak_mask = np.array([t.hour in peak_hours for t in timestamps])

    for col in hvac.columns:
        series = hvac[col].values.astype(float)
        orig_global_peak = float(series.max())
        peak_energy_kwh = float(series[peak_mask].sum() * 0.25)
        if peak_energy_kwh <= 0:
            continue

        target_curtail_kwh = peak_energy_kwh * float(alpha)

        if gfa_m2_series is not None:
            gfa = float(gfa_m2_series.get(str(col), np.nan))
            if np.isfinite(gfa) and gfa > 0:
                max_curtail_kwh = dt_limit * tef_wh_per_m2_per_k * gfa / 1000.0
                target_curtail_kwh = min(target_curtail_kwh, max_curtail_kwh)

        if target_curtail_kwh <= 0:
            continue

        peak_vals = series[peak_mask]
        if peak_vals.sum() <= 0:
            continue
        curtail_frac = min(target_curtail_kwh / (peak_vals.sum() * 0.25), 0.95)
        series[peak_mask] = peak_vals * (1.0 - curtail_frac)

        rebound_energy_kwh = target_curtail_kwh / max(float(pre_cool_efficiency), 0.1)
        peak_indices = np.where(peak_mask)[0]
        if len(peak_indices) == 0:
            continue
        dr_start = int(peak_indices[0])
        pre_steps = int(round(float(pre_cool_hours) / 0.25))
        pre_start = max(0, dr_start - pre_steps)
        pre_mask = np.zeros(len(series), dtype=bool)
        pre_mask[pre_start:dr_start] = True

        if pre_mask.any() and series[pre_mask].sum() > 0:
            pre_vals = series[pre_mask]
            boost_energy_per_step = rebound_energy_kwh / pre_mask.sum()
            boosted = pre_vals + boost_energy_per_step / 0.25
            boosted = np.minimum(boosted, orig_global_peak)
            series[pre_mask] = boosted

        hvac[col] = series
    return hvac


def cap_rebound_at_aggregate(bldg_total, hvac_orig, hvac_dr, pre_mask,
                             cap_mw=None):
    """聚合层防新峰：预冷窗内若 DR 后建筑总负荷超过 S0 建筑峰值，按比例回缩。"""
    inc = (hvac_dr - hvac_orig).values.astype(float)
    b_dr = bldg_total.values.astype(float) + inc
    total_dr = b_dr.sum(axis=1)

    if cap_mw is None:
        cap_mw = float(bldg_total.values.astype(float).sum(axis=1).max())

    over = total_dr - float(cap_mw)
    for t in np.where(pre_mask & (over > 0))[0]:
        pos = np.maximum(inc[t], 0.0)
        pos_sum = float(pos.sum())
        if pos_sum <= 0:
            continue
        reduce_mw = min(float(over[t]), pos_sum)
        inc[t] -= pos * (reduce_mw / pos_sum)

    b_new = pd.DataFrame(bldg_total.values + inc,
                         index=bldg_total.index, columns=bldg_total.columns)
    h_new = pd.DataFrame(hvac_orig.values + inc,
                         index=hvac_orig.index, columns=hvac_orig.columns)
    return b_new, h_new


def apply_ev_v1g(ev_wide: pd.DataFrame, timestamps: pd.DatetimeIndex,
                 peak_hours=DR_EVENT_HOURS,
                 peak_power_fraction: float = EV_PEAK_POWER_FRACTION,
                 conservation_tol: float = EV_DAILY_ENERGY_CONSERVATION_TOL
                 ) -> pd.DataFrame:
    ev = ev_wide.copy()
    peak_mask = np.array([t.hour in peak_hours for t in timestamps])
    non_peak_mask = ~peak_mask

    for col in ev.columns:
        series = ev[col].values.astype(float)
        e_orig = series.sum() * 0.25
        if e_orig <= 0:
            continue

        shifted = series[peak_mask].sum() * 0.25 * (1.0 - peak_power_fraction)
        series[peak_mask] = series[peak_mask] * peak_power_fraction

        np_vals = series[non_peak_mask]
        np_sum = np_vals.sum() * 0.25
        if np_sum > 0 and shifted > 0:
            series[non_peak_mask] = np_vals * (1.0 + shifted / np_sum)

        e_new = series.sum() * 0.25
        rel_err = abs(e_new - e_orig) / max(e_orig, 1e-9)
        if rel_err > conservation_tol:
            log(f"⚠️ EV 站点 {col} V1G 能量误差 {rel_err:.2%} > "
                f"{conservation_tol:.0%}，回退原曲线")
            series = ev_wide[col].values.astype(float)
        ev[col] = series
    return ev

def aggregate_to_nodes(bldg_wide, bldg_hvac_wide, ev_wide,
                       bldg_flat, ev_flat, n_node, pf=0.95,
                       max_node_mw=None):
    n_ts = len(bldg_wide)
    b_arr = bldg_wide.values.astype(float)
    e_arr = ev_wide.values.astype(float)

    b_vals = b_arr[:, bldg_flat["col_idx"]] * bldg_flat["weight"][None, :]
    e_vals = e_arr[:, ev_flat["col_idx"]] * ev_flat["weight"][None, :]

    node_p_kw = np.zeros((n_ts, n_node))
    for t in range(n_ts):
        node_p_kw[t] += np.bincount(bldg_flat["node"], weights=b_vals[t],
                                    minlength=n_node)
        node_p_kw[t] += np.bincount(ev_flat["node"], weights=e_vals[t],
                                    minlength=n_node)

    node_p_mw = node_p_kw / 1000.0
    if max_node_mw is not None:
        node_p_mw = balance_node_loads(node_p_mw, max_node_mw=float(max_node_mw))

    tan_phi = np.tan(np.arccos(pf))
    node_q_mvar = node_p_mw * tan_phi
    return node_p_mw, node_q_mvar


def generate_scenarios(hvac_alpha=DEFAULT_HVAC_CURTAIL_ALPHA,
                       ev_peak_fraction=EV_PEAK_POWER_FRACTION,
                       pre_cool_efficiency=DEFAULT_PRECOOL_EFFICIENCY,
                       gfa_m2_total=None,
                       save=True,
                       max_node_mw=None,
                       ev_penetration_scale=1.0,
                       ev_cap_kw_by_station=None):
    bldg_total, ev_raw, bldg_flat, ev_flat, n_node = _load_assignment()
    timestamps = pd.date_range("2024-01-01", periods=len(bldg_total), freq="15min")

    hvac = pd.read_csv(BUILDING_HVAC_CSV, index_col=0)
    hvac.columns = hvac.columns.astype(str)
    hvac = hvac.reindex(columns=bldg_total.columns).fillna(0.0)
    hvac.index = timestamps
    bldg_total.index = timestamps
    ev_raw.index = timestamps

    if abs(float(ev_penetration_scale) - 1.0) > 1e-12:
        ev_raw = ev_raw * float(ev_penetration_scale)
    if ev_cap_kw_by_station is not None:
        cap = pd.Series(ev_cap_kw_by_station).reindex(ev_raw.columns).astype(float)
        ev_raw = ev_raw.clip(upper=cap, axis=1)

    gfa_series = _load_gfa_series(hvac.columns)

    # S0
    bldg_S0 = bldg_total.copy()
    ev_S0 = ev_raw.copy()

    # S1
    bldg_S1 = bldg_total.copy()
    ev_S1 = apply_ev_v1g(ev_raw, timestamps, peak_power_fraction=ev_peak_fraction)

    # S2
    hvac_S2 = apply_hvac_dr(
        hvac, timestamps, alpha=hvac_alpha,
        pre_cool_efficiency=pre_cool_efficiency,
        gfa_m2_series=gfa_series,
    )
    bldg_S2 = bldg_total - (hvac - hvac_S2)

    dr_start = min(DR_EVENT_HOURS)
    pre_hours = set(range(max(0, dr_start - 2), dr_start))
    pre_mask = np.array([t.hour in pre_hours for t in timestamps])
    bldg_S2, hvac_S2 = cap_rebound_at_aggregate(
        bldg_total, hvac, hvac_S2, pre_mask,
        cap_mw=float(bldg_total.sum(axis=1).max()),
    )
    ev_S2 = ev_raw.copy()

    # S3
    hvac_S3 = hvac_S2
    bldg_S3 = bldg_total - (hvac - hvac_S3)
    ev_S3 = ev_S1.copy()

    scenarios = {
        "S0_baseline": (bldg_S0, ev_S0),
        "S1_ev_only": (bldg_S1, ev_S1),
        "S2_bldg_only": (bldg_S2, ev_S2),
        "S3_coordinated": (bldg_S3, ev_S3),
    }

    out = {}
    building_costs = {}
    meta = pd.read_csv(BUILDING_META_CSV, dtype={"building_id": str})

    for name, (b, e) in scenarios.items():
        p_total, q_total = aggregate_to_nodes(
            b, hvac, e, bldg_flat, ev_flat, n_node,
            pf=CFG["power_factor"], max_node_mw=max_node_mw,
        )
        p_bldg, _ = aggregate_to_nodes(
            b, hvac, e * 0, bldg_flat, ev_flat, n_node,
            pf=CFG["power_factor"], max_node_mw=max_node_mw,
        )
        p_ev, _ = aggregate_to_nodes(
            b * 0, hvac, e, bldg_flat, ev_flat, n_node,
            pf=CFG["power_factor"], max_node_mw=max_node_mw,
        )

        out[name] = {
            "node_p_mw": p_total,
            "node_q_mvar": q_total,
            "bldg_p_mw": p_bldg,
            "ev_p_mw": p_ev,
        }
        building_costs[name] = compute_building_cost_hkd(b, meta, month=8)
        log(f"  建筑日成本 {name}: {building_costs[name]:.0f} HKD")

        if save:
            np.save(os.path.join(OUT_DIR, f"{name}_node_p_mw.npy"), p_total)
            np.save(os.path.join(OUT_DIR, f"{name}_node_q_mvar.npy"), q_total)
            np.save(os.path.join(OUT_DIR, f"{name}_bldg_p_mw.npy"), p_bldg)
            np.save(os.path.join(OUT_DIR, f"{name}_ev_p_mw.npy"), p_ev)

    if save:
        with open(os.path.join(OUT_DIR, "building_cost_hkd.json"), "w",
                  encoding="utf-8") as f:
            json.dump(building_costs, f, ensure_ascii=False, indent=2)

    return out, n_node, bldg_flat, ev_flat, timestamps


if __name__ == "__main__":
    generate_scenarios()