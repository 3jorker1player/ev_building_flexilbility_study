# -*- coding: utf-8 -*-
"""
coordinated_optimizer.py
========================
S3 联合最优 LP（Todo 4）。

与 building_optimizer.optimize_hvac_zone_lp 采用完全一致的 HVAC 约束（RC 热平衡），
差别只在 S3 额外含 EV flex 变量。

变量：
    p_b[z][t]   HVAC 功率（n_zones × 96）
    p_e[s][t]   EV flex 功率（n_stations × 96）
    z_z         系统/zone 峰值 (kW)
    dT[z][t]    温度偏移（°C，RC 状态变量）

约束：
    EV  : Σ p_e·dt = flex_share · E_daily
          0 ≤ p_e ≤ station_cap - ev_rigid
    HVAC: dT_{t+1} = ρ·dT_t + k·(hvac_orig(t) − p_b(t))       [RC 热平衡]
          dT_0 = 0, dT_end ≤ dt_end_max
          dT ∈ [dt_min_c, dt_max_c]
          0 ≤ p_b ≤ precool_ratio · hvac_orig
    z   : z_z ≥ other_z(t) + p_b[z,t] + Σ_{s∈z}(ev_rigid + p_e)
    zone：（可选）p_b[z,t] + Σ_{s∈z} p_e[s,t] ≤ cap[z] - other - Σ rigid
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from tariff_hk2026 import (
    DEMAND_RATE_FIRST_BLOCK_HKD_PER_KVA,
    ev_price_vector_2026,
)
from scenario_generator import (
    TEF_WH_PER_M2_PER_K, ASHRAE_CAT_III_DT_LIMIT,
    RES_TIERS, NONRES_TIERS, marginal_price_hkd_per_kwh,
)
from building_optimizer import (
    _build_thermal_coef,
    COP_HVAC_DEFAULT, TAU_H_DEFAULT,
    DT_MIN_C_DEFAULT, DT_MAX_C_DEFAULT, DT_END_MAX_C_DEFAULT,
    PRECOOL_RATIO_DEFAULT,
)


# ============================================================
# 固定量准备（与 EV 无关，可缓存）
# ============================================================
def _bldg_zone_map(bldg_flat_df, zone_of_node):
    bldg_zone = {}
    for bid, grp in bldg_flat_df.groupby("building_id"):
        best = grp.loc[grp["weight"].idxmax()]
        bldg_zone[str(bid)] = int(zone_of_node[int(best["node"])])
    return bldg_zone


def _aggregate_to_zone(hvac_wide, bldg_total_wide, bldg_zone, n_zones):
    n_ts = len(hvac_wide)
    hvac_zone = np.zeros((n_ts, n_zones))
    other_zone = np.zeros((n_ts, n_zones))
    for j, bid in enumerate(hvac_wide.columns):
        z = bldg_zone.get(str(bid), 0)
        h = hvac_wide.iloc[:, j].values
        b = (bldg_total_wide.iloc[:, j].values
             if bid in bldg_total_wide.columns else np.zeros(n_ts))
        hvac_zone[:, z] += h
        other_zone[:, z] += np.maximum(b - h, 0.0)
    return hvac_zone, other_zone


def _bldg_price_zone(hvac_wide, meta_bldg, bldg_zone, n_zones,
                     n_ts, bldg_total_wide, month=8, dt_h=0.25):
    meta = meta_bldg.copy()
    meta["building_id"] = meta["building_id"].astype(str)
    meta = meta.drop_duplicates("building_id").set_index("building_id")
    price_zone = np.full((n_ts, n_zones), 1.5)
    for z in range(n_zones):
        total_kwh, weighted = 0.0, 0.0
        for j, bid in enumerate(hvac_wide.columns):
            if bldg_zone.get(str(bid), 0) != z:
                continue
            daily_kwh = float(bldg_total_wide.iloc[:, j].sum() * dt_h)
            if daily_kwh <= 0:
                continue
            bid_s = str(bid)
            sector = (str(meta.loc[bid_s, "sector"])
                      if bid_s in meta.index else "Commercial_商业类别")
            tiers = RES_TIERS if sector.startswith("Residential") else NONRES_TIERS
            p = marginal_price_hkd_per_kwh(tiers, month, daily_kwh * 30.0)
            total_kwh += daily_kwh
            weighted += daily_kwh * p
        if total_kwh > 0:
            price_zone[:, z] = weighted / total_kwh
    return price_zone


def _station_cap_kw(meta_ev, sid, charger_mult=1.0):
    row = meta_ev.loc[meta_ev["station_id"] == str(sid)]
    if len(row) == 0:
        return 0.0
    r = row.iloc[0]
    qc = int(round(float(r.get("quick_count", 0)) * charger_mult))
    sc = int(round(float(r.get("semi_count", 0)) * charger_mult))
    return float(qc * 50.0 + sc * 7.0)


def prepare_joint_context(hvac_wide, bldg_total_wide, bldg_flat_df,
                          meta_bldg, n_node, cfg, month=8, dt_h=0.25,
                          ev_flat_df=None):
    n_nodes_per_zone = cfg["n_feeders_per_zone"] * cfg["n_nodes_per_feeder"]
    zone_of_node = np.arange(n_node) // n_nodes_per_zone
    n_zones = int(zone_of_node.max()) + 1
    n_ts = len(hvac_wide)

    bldg_zone = _bldg_zone_map(bldg_flat_df, zone_of_node)
    hvac_zone, other_zone = _aggregate_to_zone(
        hvac_wide, bldg_total_wide, bldg_zone, n_zones)
    price_zone = _bldg_price_zone(
        hvac_wide, meta_bldg, bldg_zone, n_zones, n_ts, bldg_total_wide,
        month=month, dt_h=dt_h)

    ev_zone_of_station = {}
    if ev_flat_df is not None:
        for _, r in ev_flat_df.iterrows():
            sid = str(r["station_id"])
            node = int(r["node"])
            ev_zone_of_station[sid] = int(zone_of_node[node])

    return {
        "zone_of_node": zone_of_node, "n_zones": n_zones,
        "bldg_zone": bldg_zone,
        "hvac_zone": hvac_zone, "other_zone": other_zone,
        "price_zone": price_zone,
        "ev_zone_of_station": ev_zone_of_station,
    }


# ============================================================
# 联合 LP
# ============================================================
def optimize_joint(
    ctx, hvac_wide, bldg_total_wide, ev_wide, meta_ev, timestamps,
    gfa_series, charger_mult=1.0, pf=0.95, dt_h=0.25,
    cop=COP_HVAC_DEFAULT, tau_h=TAU_H_DEFAULT,
    dt_min_c=DT_MIN_C_DEFAULT, dt_max_c=DT_MAX_C_DEFAULT,
    dt_end_max=DT_END_MAX_C_DEFAULT,
    precool_ratio=PRECOOL_RATIO_DEFAULT,
    tef=TEF_WH_PER_M2_PER_K, month=8,
    energy_floor_ratio=1.0,
    energy_upper_ratio=1.05,
    flex_share=1.0,
    zone_capacity_kw=None,
    s2_hvac_wide=None,
    s1_ev_wide=None,
    verbose=True,
):
    n_ts = len(timestamps)
    n_zones = ctx["n_zones"]
    hvac_zone = ctx["hvac_zone"]
    other_zone = ctx["other_zone"]
    price_zone = ctx["price_zone"]
    bldg_zone = ctx["bldg_zone"]
    ev_zone_of_station = ctx.get("ev_zone_of_station", {})

    n_stations = len(ev_wide.columns)
    station_cap = np.array([
        _station_cap_kw(meta_ev, str(sid), charger_mult)
        for sid in ev_wide.columns
    ])
    station_E = np.array([
        float(ev_wide.iloc[:, j].sum() * dt_h)
        for j in range(n_stations)
    ])

    flex_share = float(np.clip(flex_share, 0.0, 1.0))
    ev_orig_arr = ev_wide.values.astype(float)
    ev_rigid = (1.0 - flex_share) * ev_orig_arr
    e_flex = flex_share * station_E

    price_ev = np.zeros((n_ts, n_stations))
    for j in range(n_stations):
        price_ev[:, j] = ev_price_vector_2026(
            timestamps, station_E[j], month=month, residential_tou=True)

    n_b  = n_zones * n_ts
    n_e  = n_stations * n_ts
    n_z  = n_zones
    n_dt = n_zones * n_ts
    N = n_b + n_e + n_z + n_dt

    IDX_E  = n_b
    IDX_Z  = n_b + n_e
    IDX_DT = IDX_Z + n_z

    def ib(z, t):  return z * n_ts + t
    def ie(s, t):  return IDX_E + s * n_ts + t
    def iz(z):     return IDX_Z + z
    def idt(z, t): return IDX_DT + z * n_ts + t

    # ---------- 目标 ----------
    c = np.zeros(N)
    for z in range(n_zones):
        for t in range(n_ts):
            c[ib(z, t)] = price_zone[t, z] * dt_h
    for s in range(n_stations):
        for t in range(n_ts):
            c[ie(s, t)] = price_ev[t, s] * dt_h
    kva_rate_kw = DEMAND_RATE_FIRST_BLOCK_HKD_PER_KVA / 30.0 / pf
    for z in range(n_zones):
        c[iz(z)] = kva_rate_kw

    # ---------- 边界 ----------
    lb = np.zeros(N); ub = np.zeros(N)

    ks   = np.zeros(n_zones); rhos = np.zeros(n_zones)
    gfa_zone = np.zeros(n_zones)
    for j, bid in enumerate(hvac_wide.columns):
        z = bldg_zone.get(str(bid), 0)
        gfa_zone[z] += float(gfa_series.get(str(bid), 1000.0))
    for z in range(n_zones):
        ks[z], rhos[z] = _build_thermal_coef(
            gfa_zone[z], dt_h, cop, tau_h, tef)

    # HVAC 功率和温度边界
    for z in range(n_zones):
        for t in range(n_ts):
            lb[ib(z, t)] = 0.0
            ub[ib(z, t)] = float(hvac_zone[t, z]) * float(precool_ratio)
            lb[idt(z, t)] = float(dt_min_c)
            ub[idt(z, t)] = float(dt_max_c)
        lb[idt(z, 0)] = 0.0; ub[idt(z, 0)] = 0.0

    # EV 功率边界
    for s in range(n_stations):
        for t in range(n_ts):
            ub[ie(s, t)] = max(station_cap[s] - ev_rigid[t, s], 0.0)

    # flex_share=0 时强制 p_e=0
    for s in range(n_stations):
        if e_flex[s] <= 1e-9:
            for t in range(n_ts):
                ub[ie(s, t)] = 0.0

    # zone → station 映射（提前构建，z_ub 和 z 峰值约束都要用）
    zone_stations = [[] for _ in range(n_zones)]
    station_idx = {str(s): j for j, s in enumerate(ev_wide.columns)}
    for sid, z in ev_zone_of_station.items():
        if sid in station_idx and 0 <= z < n_zones:
            zone_stations[z].append(station_idx[sid])

    # z 上界：每个 zone 只含本 zone 的 EV 刚性 + 容量
    for z in range(n_zones):
        z_sts = zone_stations[z]
        rigid_z_max = (float(ev_rigid[:, z_sts].sum(axis=1).max())
                       if z_sts else 0.0)
        p_e_max = sum(float(station_cap[s]) for s in z_sts) if z_sts else 0.0
        z_ub = (float((other_zone[:, z] + hvac_zone[:, z] * precool_ratio).max())
                + rigid_z_max + p_e_max + 1.0)
        ub[iz(z)] = z_ub

    # ---------- 等式 1：EV flex 能量守恒 ----------
    A_eq_list, b_eq_list = [], []
    for s in range(n_stations):
        if e_flex[s] <= 1e-9:
            continue
        row = np.zeros(N)
        for t in range(n_ts):
            row[ie(s, t)] = dt_h
        A_eq_list.append(row); b_eq_list.append(e_flex[s])

    # ---------- 等式 2：RC 温度动态 ----------
    for z in range(n_zones):
        kz = ks[z]; rz = rhos[z]
        for t in range(n_ts - 1):
            row = np.zeros(N)
            row[idt(z, t + 1)] = 1.0
            row[idt(z, t)] = -rz
            row[ib(z, t)] = kz
            A_eq_list.append(row)
            b_eq_list.append(kz * float(hvac_zone[t, z]))

    # ---------- 不等式 ----------
    A_ub_list, b_ub_list = [], []

    # 末态温度上界 + 下界
    for z in range(n_zones):
        row = np.zeros(N); row[idt(z, n_ts - 1)] = 1.0
        A_ub_list.append(row); b_ub_list.append(float(dt_end_max))
        row_lo = np.zeros(N); row_lo[idt(z, n_ts - 1)] = -1.0
        A_ub_list.append(row_lo); b_ub_list.append(float(dt_end_max))

    # 能量下界 + 上界
    for z in range(n_zones):
        e_orig_z = float(hvac_zone[:, z].sum() * dt_h)
        row_elo = np.zeros(N)
        for t in range(n_ts): row_elo[ib(z, t)] = -dt_h
        A_ub_list.append(row_elo); b_ub_list.append(-energy_floor_ratio * e_orig_z)
        row_ehi = np.zeros(N)
        for t in range(n_ts): row_ehi[ib(z, t)] = dt_h
        A_ub_list.append(row_ehi); b_ub_list.append(energy_upper_ratio * e_orig_z)

    # ★★★ 补回的关键约束：z_z ≥ other_zone[t,z] + p_b[z,t] + Σ_{s∈z}(ev_rigid[t,s] + p_e[s,t]) ★★★
    for z in range(n_zones):
        z_sts = zone_stations[z]
        rigid_z_t = ev_rigid[:, z_sts].sum(axis=1) if z_sts else np.zeros(n_ts)
        for t in range(n_ts):
            row = np.zeros(N)
            row[ib(z, t)] = 1.0
            for s in z_sts:
                row[ie(s, t)] = 1.0
            row[iz(z)] = -1.0
            A_ub_list.append(row)
            b_ub_list.append(-(other_zone[t, z] + rigid_z_t[t]))

    # zone 容量约束（可选）
    n_zone_cons = 0
    if zone_capacity_kw is not None and len(ev_zone_of_station) > 0:
        for z in range(n_zones):
            z_cap = float(zone_capacity_kw[z])
            z_sts = zone_stations[z]
            rigid_z_t = ev_rigid[:, z_sts].sum(axis=1) if z_sts else np.zeros(n_ts)
            for t in range(n_ts):
                row = np.zeros(N)
                row[ib(z, t)] = 1.0
                for s in z_sts:
                    row[ie(s, t)] = 1.0
                A_ub_list.append(row)
                b_ub_list.append(z_cap - other_zone[t, z] - rigid_z_t[t])
                n_zone_cons += 1

    # ---------- 求解 ----------
    A_ub = csr_matrix(np.array(A_ub_list))
    b_ub = np.array(b_ub_list)
    A_eq = csr_matrix(np.array(A_eq_list)) if A_eq_list else None
    b_eq = np.array(b_eq_list) if b_eq_list else None

    res = linprog(c, A_ub=A_ub, b_ub=b_ub,
                  A_eq=A_eq, b_eq=b_eq,
                  bounds=list(zip(lb, ub)), method="highs")

    if not res.success:
        if verbose:
            print(f"  [coordinated_optimizer] LP 失败: {res.message}")
        return None, None, {
            "status": "failed", "message": res.message,
            "flex_share": flex_share,
            "n_zone_constraints": n_zone_cons, "n_dt_violated": 0,
        }

    # ---------- 后处理 ----------
    p_b_zone = res.x[:n_b].reshape(n_zones, n_ts).T
    p_e_flex_station = res.x[IDX_E:IDX_E + n_e].reshape(n_stations, n_ts).T
    z_peaks = np.array([float(res.x[iz(z)]) for z in range(n_zones)])
    dT_zone = np.zeros((n_ts, n_zones))
    for z in range(n_zones):
        for t in range(n_ts):
            dT_zone[t, z] = res.x[idt(z, t)]

    e_total_arr = ev_rigid + p_e_flex_station

    hvac_S3 = hvac_wide.copy()
    for j, bid in enumerate(hvac_wide.columns):
        z = bldg_zone.get(str(bid), 0)
        hz_t = hvac_zone[:, z]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(hz_t > 1e-9, p_b_zone[:, z] / hz_t, 1.0)
        hvac_S3.iloc[:, j] = hvac_wide.iloc[:, j].values * ratio

    b_S3 = bldg_total_wide - (hvac_wide - hvac_S3)
    e_S3 = pd.DataFrame(e_total_arr, index=ev_wide.index,
                        columns=ev_wide.columns)

    # ---------- 诊断 ----------
    diag = {
        "z_peaks_sum_kw": float(z_peaks.sum()),
        "z_peak_max_kw":   float(z_peaks.max()),
        "dT_min_c":        float(dT_zone.min()),
        "dT_max_c":        float(dT_zone.max()),
        "hvac_E_opt_kwh":  float(p_b_zone.sum() * dt_h),
        "hvac_E_orig_kwh": float(hvac_zone.sum() * dt_h),
    }
    if s2_hvac_wide is not None:
        hz_s2 = np.zeros_like(hvac_zone)
        for j, bid in enumerate(s2_hvac_wide.columns):
            z = bldg_zone.get(str(bid), 0)
            hz_s2[:, z] += s2_hvac_wide.iloc[:, j].values
        diag["diff_hvac_S3_vs_S2_kwh"] = float(
            np.abs(p_b_zone - hz_s2).sum() * dt_h)
    if s1_ev_wide is not None:
        diag["diff_ev_S3_vs_S1_kwh"] = float(
            np.abs(e_total_arr - s1_ev_wide.values).sum() * dt_h)

    info = {
        "status": "optimal", "objective": float(res.fun),
        "z_peaks_kw": z_peaks, "flex_share": flex_share,
        "n_zone_constraints": n_zone_cons, "n_dt_violated": 0,
        "dT_zone": dT_zone, "diag": diag,
    }
    if verbose:
        print(f"  [joint] flex={flex_share:.2f} | obj={res.fun:.1f} | "
              f"Σz_z={z_peaks.sum():.1f} kW | "
              f"ΔT∈[{dT_zone.min():+.2f},{dT_zone.max():+.2f}]°C | "
              f"E_hvac={p_b_zone.sum()*dt_h:.0f} "
              f"(orig {hvac_zone.sum()*dt_h:.0f}) kWh")
    return b_S3, e_S3, info