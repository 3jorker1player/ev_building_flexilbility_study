# -*- coding: utf-8 -*-
"""
building_optimizer.py
====================
HVAC 最优调度 LP，采用一阶 RC 热平衡状态方程。

变量（每栋楼 / 每 zone）：
    p_hvac(t)   HVAC 电功率（kW，决策）
    dT(t)       相对原设定温度的偏移（°C，决策，状态）
    z           建筑/zone 日峰值 (kW，决策)

动态：
    dT_{t+1} = rho·dT_t + k·(hvac_orig(t) − p_hvac(t))
    rho = 1 − dt/τ,  k = dt·COP/C_eff,  C_eff = TEF·GFA/1000
    dT_0 = 0

约束：
    0 ≤ p_hvac(t) ≤ precool_ratio · hvac_orig(t)
    dT_min ≤ dT(t) ≤ dT_max
    dT_end ≤ dT_end_max
    z ≥ other_load(t) + p_hvac(t) + z_ev_rigid(t)

不再需要 curtail_floor / dt_limit / energy_upper_ratio：
温度边界已经同时约束预冷量和削减量。
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from tariff_hk2026 import DEMAND_RATE_FIRST_BLOCK_HKD_PER_KVA
from scenario_generator import (
    TEF_WH_PER_M2_PER_K, ASHRAE_CAT_III_DT_LIMIT,
    RES_TIERS, NONRES_TIERS, marginal_price_hkd_per_kwh,
)


# ============================================================
# 热网络参数（集中定义，本文件 + coordinated_optimizer 共用）
# ============================================================
COP_HVAC_DEFAULT      = 3.0
TAU_H_DEFAULT         = 4.0
DT_MIN_C_DEFAULT      = -2.2
DT_MAX_C_DEFAULT      =  1.5
DT_END_MAX_C_DEFAULT  =  0.5
PRECOOL_RATIO_DEFAULT =  2.0


def _build_thermal_coef(gfa_m2, dt_h=0.25, cop=COP_HVAC_DEFAULT,
                        tau_h=TAU_H_DEFAULT,
                        tef_wh_per_m2_per_k=TEF_WH_PER_M2_PER_K):
    """返回 (k = dt·COP/C_eff, rho = 1 − dt/τ)。"""
    c_eff_kwh_per_k = max(tef_wh_per_m2_per_k * max(float(gfa_m2), 1.0) / 1000.0, 1e-6)
    k = dt_h * float(cop) / c_eff_kwh_per_k
    rho = float(np.clip(1.0 - dt_h / max(float(tau_h), 1e-6), 0.0, 1.0))
    return k, rho


# ============================================================
# 时间掩码（供外部诊断 / 可视化用，不再进入约束）
# ============================================================
def build_time_masks(timestamps, dr_hours, precool_hours=None):
    dr_mask = np.array([t.hour in dr_hours for t in timestamps], dtype=bool)
    if precool_hours is None:
        dr_start = min(dr_hours)
        precool_hours = range(max(0, dr_start - 2), dr_start)
    precool_mask = np.array([t.hour in precool_hours for t in timestamps], dtype=bool)
    return dr_mask, precool_mask


# ============================================================
# 建筑电价矩阵（不变）
# ============================================================
def build_building_price_matrix(bldg_wide, meta_bldg, month=8, dt_h=0.25):
    meta = meta_bldg.copy()
    meta["building_id"] = meta["building_id"].astype(str)
    meta = meta.drop_duplicates("building_id").set_index("building_id")
    n_ts = len(bldg_wide)
    price_mat = np.zeros((n_ts, len(bldg_wide.columns)))
    for j, bid in enumerate(bldg_wide.columns):
        bid_s = str(bid)
        daily_kwh = float(bldg_wide[bid].values.sum() * dt_h)
        if daily_kwh <= 0:
            price_mat[:, j] = 1.5
            continue
        sector = (str(meta.loc[bid_s, "sector"])
                  if bid_s in meta.index else "Commercial_商业类别")
        tiers = RES_TIERS if sector.startswith("Residential") else NONRES_TIERS
        price_mat[:, j] = marginal_price_hkd_per_kwh(tiers, month, daily_kwh * 30.0)
    return price_mat


# ============================================================
# 单栋 HVAC LP（RC 热平衡版）
# ============================================================
def optimize_hvac_single(
    hvac_orig, other_load, price, gfa_m2,
    pf=0.95, dt_h=0.25,
    cop=COP_HVAC_DEFAULT,
    tau_h=TAU_H_DEFAULT,
    dt_min_c=DT_MIN_C_DEFAULT,
    dt_max_c=DT_MAX_C_DEFAULT,
    dt_end_max=DT_END_MAX_C_DEFAULT,
    precool_ratio=PRECOOL_RATIO_DEFAULT,
    tef_wh_per_m2_per_k=TEF_WH_PER_M2_PER_K,
    energy_floor_ratio=1,      # ★ 0.75 → 0.95
    energy_upper_ratio=1.05,      # ★ 1.10 → 1.05
    z_ev_rigid=None,
):
    n = len(hvac_orig)
    if hvac_orig.sum() <= 1e-6:
        z = float((other_load + hvac_orig).max())
        return hvac_orig.copy(), z, np.zeros(n), "no_hvac"

    k, rho = _build_thermal_coef(gfa_m2, dt_h, cop, tau_h, tef_wh_per_m2_per_k)
    kva_rate_kw = DEMAND_RATE_FIRST_BLOCK_HKD_PER_KVA / 30.0 / pf

    N = n + 1 + n
    def ip(t): return t
    iz = n
    def idt(t): return n + 1 + t

    z_ub = float((other_load + hvac_orig).max()) * 3.0 + 10.0
    if z_ev_rigid is not None:
        z_ub += float(np.max(z_ev_rigid))

    lb = np.zeros(N)
    ub = np.zeros(N)
    for t in range(n):
        lb[ip(t)] = 0.0
        ub[ip(t)] = float(hvac_orig[t]) * float(precool_ratio)
        lb[idt(t)] = float(dt_min_c)
        ub[idt(t)] = float(dt_max_c)
    lb[idt(0)] = 0.0; ub[idt(0)] = 0.0
    ub[iz] = z_ub

    c = np.zeros(N)
    for t in range(n):
        c[ip(t)] = price[t] * dt_h
    c[iz] = kva_rate_kw

    # 等式：温度动态
    A_eq_rows, b_eq = [], []
    for t in range(n - 1):
        row = np.zeros(N)
        row[idt(t + 1)] = 1.0
        row[idt(t)] = -rho
        row[ip(t)] = k
        A_eq_rows.append(row)
        b_eq.append(k * float(hvac_orig[t]))

    # 不等式
    A_ub_rows, b_ub = [], []
    for t in range(n):
        row = np.zeros(N)
        row[ip(t)] = 1.0
        row[iz] = -1.0
        A_ub_rows.append(row)
        b = -float(other_load[t])
        if z_ev_rigid is not None:
            b -= float(z_ev_rigid[t])
        b_ub.append(b)

    # ★ 末态温度上界 + 下界
    row = np.zeros(N); row[idt(n - 1)] = 1.0
    A_ub_rows.append(row); b_ub.append(float(dt_end_max))
    row_lo = np.zeros(N); row_lo[idt(n - 1)] = -1.0
    A_ub_rows.append(row_lo); b_ub.append(float(dt_end_max))

    # ★ 能量下界 + 上界（关键修复）
    e_orig = float(hvac_orig.sum() * dt_h)
    row_e_lo = np.zeros(N); row_e_lo[:n] = -dt_h
    A_ub_rows.append(row_e_lo); b_ub.append(-energy_floor_ratio * e_orig)
    row_e_hi = np.zeros(N); row_e_hi[:n] = dt_h
    A_ub_rows.append(row_e_hi); b_ub.append(energy_upper_ratio * e_orig)

    try:
        res = linprog(
            c,
            A_ub=csr_matrix(np.array(A_ub_rows)), b_ub=np.array(b_ub),
            A_eq=csr_matrix(np.array(A_eq_rows)) if A_eq_rows else None,
            b_eq=np.array(b_eq) if b_eq else None,
            bounds=list(zip(lb, ub)), method="highs",
        )
    except Exception:
        return hvac_orig.copy(), float((other_load + hvac_orig).max()), np.zeros(n), "failed"
    if not res.success:
        return hvac_orig.copy(), float((other_load + hvac_orig).max()), np.zeros(n), "failed"

    p_opt = np.clip(res.x[:n], 0.0, ub[:n])
    return p_opt, float(res.x[iz]), np.array([res.x[idt(t)] for t in range(n)]), "optimal"
# ============================================================
# 单栋 fleet 封装（保留兼容签名）
# ============================================================
def optimize_hvac_fleet(
    hvac_wide, bldg_total_wide, price_matrix, gfa_series,
    pf=0.95, dt_h=0.25, verbose=True, progress_every=500,
    cop=COP_HVAC_DEFAULT, tau_h=TAU_H_DEFAULT,
    dt_min_c=DT_MIN_C_DEFAULT, dt_max_c=DT_MAX_C_DEFAULT,
    dt_end_max=DT_END_MAX_C_DEFAULT,
    precool_ratio=PRECOOL_RATIO_DEFAULT,
    tef_wh_per_m2_per_k=TEF_WH_PER_M2_PER_K,
    **_unused_kwargs,
):
    bldg_total_wide = bldg_total_wide.reindex(columns=hvac_wide.columns).fillna(0.0)
    hvac_orig = hvac_wide.values.astype(float)
    bldg_arr = bldg_total_wide.values.astype(float)
    other_arr = np.maximum(bldg_arr - hvac_orig, 0.0)

    if price_matrix.shape != hvac_orig.shape:
        raise ValueError(
            f"price_matrix shape {price_matrix.shape} != hvac {hvac_orig.shape}")

    n_ts, n_cols = hvac_orig.shape
    hvac_opt = hvac_orig.copy()
    records = []

    for j in range(n_cols):
        bid = str(hvac_wide.columns[j])
        gfa = float(gfa_series.get(bid, np.nan))
        if not np.isfinite(gfa) or gfa <= 0:
            gfa = 1000.0

        p_opt, z_opt, dT, status = optimize_hvac_single(
            hvac_orig[:, j], other_arr[:, j], price_matrix[:, j], gfa,
            pf=pf, dt_h=dt_h,
            cop=cop, tau_h=tau_h,
            dt_min_c=dt_min_c, dt_max_c=dt_max_c, dt_end_max=dt_end_max,
            precool_ratio=precool_ratio,
            tef_wh_per_m2_per_k=tef_wh_per_m2_per_k,
        )
        hvac_opt[:, j] = p_opt
        records.append({
            "building_id": bid, "gfa_m2": gfa,
            "hvac_E_orig_kwh": float(hvac_orig[:, j].sum() * dt_h),
            "hvac_E_opt_kwh": float(p_opt.sum() * dt_h),
            "bldg_peak_orig_kw": float((other_arr[:, j] + hvac_orig[:, j]).max()),
            "bldg_peak_opt_kw": float((other_arr[:, j] + p_opt).max()),
            "dT_min_c": float(dT.min()), "dT_max_c": float(dT.max()),
            "z_opt_kw": z_opt, "status": status,
        })
        if verbose and (j + 1) % progress_every == 0:
            print(f"  [building_optimizer] {j+1}/{n_cols}", flush=True)

    return (pd.DataFrame(hvac_opt, index=hvac_wide.index, columns=hvac_wide.columns),
            pd.DataFrame(records))


# ============================================================
# ★ zone 级 HVAC-only LP（S2 与 S3 的 HVAC 部分严格对齐）
# ============================================================
def optimize_hvac_zone_lp(
    hvac_zone, other_zone, price_zone, gfa_zone,
    ev_rigid_zone=None,
    pf=0.95, dt_h=0.25,
    cop=COP_HVAC_DEFAULT, tau_h=TAU_H_DEFAULT,
    dt_min_c=DT_MIN_C_DEFAULT, dt_max_c=DT_MAX_C_DEFAULT,
    dt_end_max=DT_END_MAX_C_DEFAULT,
    precool_ratio=PRECOOL_RATIO_DEFAULT,
    tef=TEF_WH_PER_M2_PER_K,
    energy_floor_ratio=1,      # ★ 新增
    energy_upper_ratio=1.05,      # ★ 新增
):
    """返回 (p_zone, z_peaks, dT_zone, info)。"""
    n_ts, n_zones = hvac_zone.shape

    IDX_P_END  = n_zones * n_ts
    IDX_Z_END  = IDX_P_END + n_zones
    IDX_DT_END = IDX_Z_END + n_zones * n_ts
    N = IDX_DT_END

    def ip(z, t): return z * n_ts + t
    def iz(z):    return IDX_P_END + z
    def idt(z, t): return IDX_Z_END + z * n_ts + t

    kva_rate_kw = DEMAND_RATE_FIRST_BLOCK_HKD_PER_KVA / 30.0 / pf

    c  = np.zeros(N)
    lb = np.zeros(N)
    ub = np.zeros(N)

    ks   = np.zeros(n_zones)
    rhos = np.zeros(n_zones)
    for z in range(n_zones):
        ks[z], rhos[z] = _build_thermal_coef(
            gfa_zone[z], dt_h, cop, tau_h, tef)

    for z in range(n_zones):
        for t in range(n_ts):
            c[ip(z, t)]  = price_zone[t, z] * dt_h
            lb[ip(z, t)] = 0.0
            ub[ip(z, t)] = float(hvac_zone[t, z]) * float(precool_ratio)
            lb[idt(z, t)] = float(dt_min_c)
            ub[idt(z, t)] = float(dt_max_c)
        lb[idt(z, 0)] = 0.0; ub[idt(z, 0)] = 0.0
        c[iz(z)] = kva_rate_kw
        z_ub = float((other_zone[:, z] + hvac_zone[:, z] * precool_ratio).max()) + 1.0
        if ev_rigid_zone is not None:
            z_ub += float(ev_rigid_zone[:, z].max())
        ub[iz(z)] = z_ub

    # 等式：温度动态
    A_eq, b_eq = [], []
    for z in range(n_zones):
        kz = ks[z]; rz = rhos[z]
        for t in range(n_ts - 1):
            row = np.zeros(N)
            row[idt(z, t + 1)] = 1.0
            row[idt(z, t)] = -rz
            row[ip(z, t)] = kz
            A_eq.append(row)
            b_eq.append(kz * float(hvac_zone[t, z]))

    # 不等式
    A_ub, b_ub = [], []
    for z in range(n_zones):
        # z 峰值
        for t in range(n_ts):
            row = np.zeros(N)
            row[ip(z, t)] = 1.0
            row[iz(z)] = -1.0
            A_ub.append(row)
            b = -float(other_zone[t, z])
            if ev_rigid_zone is not None:
                b -= float(ev_rigid_zone[t, z])
            b_ub.append(b)

        # ★ 末态温度上界 + 下界
        row = np.zeros(N); row[idt(z, n_ts - 1)] = 1.0
        A_ub.append(row); b_ub.append(float(dt_end_max))
        row_lo = np.zeros(N); row_lo[idt(z, n_ts - 1)] = -1.0
        A_ub.append(row_lo); b_ub.append(float(dt_end_max))

        # ★ 能量下界 + 上界（关键修复）
        e_orig_z = float(hvac_zone[:, z].sum() * dt_h)
        row_elo = np.zeros(N)
        for t in range(n_ts): row_elo[ip(z, t)] = -dt_h
        A_ub.append(row_elo); b_ub.append(-energy_floor_ratio * e_orig_z)
        row_ehi = np.zeros(N)
        for t in range(n_ts): row_ehi[ip(z, t)] = dt_h
        A_ub.append(row_ehi); b_ub.append(energy_upper_ratio * e_orig_z)

    try:
        res = linprog(
            c,
            A_ub=csr_matrix(np.array(A_ub)), b_ub=np.array(b_ub),
            A_eq=csr_matrix(np.array(A_eq)) if A_eq else None,
            b_eq=np.array(b_eq) if b_eq else None,
            bounds=list(zip(lb, ub)), method="highs",
        )
    except Exception as e:
        return hvac_zone.copy(), np.zeros(n_zones), np.zeros((n_ts, n_zones)), {
            "status": "failed", "message": str(e)}
    if not res.success:
        return hvac_zone.copy(), np.zeros(n_zones), np.zeros((n_ts, n_zones)), {
            "status": "failed", "message": res.message}

    p_zone  = np.zeros((n_ts, n_zones))
    dT_zone = np.zeros((n_ts, n_zones))
    z_peaks = np.zeros(n_zones)
    for z in range(n_zones):
        for t in range(n_ts):
            p_zone[t, z]  = res.x[ip(z, t)]
            dT_zone[t, z] = res.x[idt(z, t)]
        z_peaks[z] = res.x[iz(z)]

    return p_zone, z_peaks, dT_zone, {
        "status": "optimal", "objective": float(res.fun),
        "dT_min_c": float(dT_zone.min()), "dT_max_c": float(dT_zone.max()),
        "energy_orig_kwh": float(hvac_zone.sum() * dt_h),
        "energy_opt_kwh":  float(p_zone.sum() * dt_h),
    }