# -*- coding: utf-8 -*-
"""
ev_optimizer.py
===============
单站点 EV 充电最优调度 LP。

新增 demand_penalty_kw：站点峰值惩罚，把需量费引入 S1 的 EV 单主体目标。
这样 S1 与 S2（已含 zone 需量）在"是否感知需量费"上对称。
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from tariff_hk2026 import ev_price_vector_2026


def build_ev_price_matrix(ev_wide, timestamps, month=8, dt_h=0.25):
    n_ts = len(timestamps)
    n_st = len(ev_wide.columns)
    price_mat = np.zeros((n_ts, n_st))
    for j, sid in enumerate(ev_wide.columns):
        daily_kwh = float(ev_wide[sid].values.sum() * dt_h)
        price_mat[:, j] = ev_price_vector_2026(
            timestamps, daily_kwh, month=month, residential_tou=True,
        )
    return price_mat


def _station_power_cap(meta_ev, sid, charger_mult=1.0):
    row = meta_ev.loc[meta_ev["station_id"] == str(sid)]
    if len(row) == 0:
        return 0.0
    r = row.iloc[0]
    qc = int(round(float(r.get("quick_count", 0)) * charger_mult))
    sc = int(round(float(r.get("semi_count", 0)) * charger_mult))
    return float(qc * 50.0 + sc * 7.0)


def optimize_ev_single(ev_orig, price, power_cap_kw,
                       dt_h=0.25, arrival_window=None,
                       flex_share=1.0,
                       demand_penalty_kw=0.0):
    """
    返回 (ev_total_opt, status)。
    flex_share=0.0 → 返回 ev_rigid（= ev_orig）
    demand_penalty_kw > 0 → 目标里加 z_ev（站点峰值惩罚，HKD/kW/day）
    """
    n = len(ev_orig)
    e_daily = float(ev_orig.sum() * dt_h)
    if e_daily <= 1e-6 or power_cap_kw <= 1e-6:
        return ev_orig.copy(), "no_ev"

    flex_share = float(np.clip(flex_share, 0.0, 1.0))
    ev_rigid = (1.0 - flex_share) * ev_orig
    e_flex = flex_share * e_daily

    if e_flex <= 1e-9:
        return ev_rigid, "rigid"

    cap_base = np.full(n, float(power_cap_kw))
    if arrival_window is not None:
        cap_base = cap_base * arrival_window.astype(float)
    cap_flex = np.maximum(cap_base - ev_rigid, 0.0)

    max_energy = float((cap_flex * dt_h).sum())
    if max_energy < e_flex - 1e-6:
        scale = e_flex / max(max_energy, 1e-9) * 1.0001
        cap_flex = cap_flex * scale

    # 变量：p(0..n-1) + z_ev(n)
    N = n + 1
    c = np.zeros(N)
    c[:n] = price * dt_h
    c[n] = float(max(demand_penalty_kw, 0.0))

    # 等式：Σ p·dt = e_flex
    A_eq = np.zeros((1, N))
    A_eq[0, :n] = dt_h
    b_eq = np.array([e_flex])

    # 不等式：z_ev ≥ p_flex + ev_rigid  →  p_flex − z_ev ≤ −ev_rigid
    A_ub = np.zeros((n, N))
    for t in range(n):
        A_ub[t, t] = 1.0
        A_ub[t, n] = -1.0
    b_ub = -ev_rigid

    lb = np.zeros(N)
    ub = np.zeros(N)
    ub[:n] = cap_flex
    ub[n] = float(power_cap_kw) + 1.0

    try:
        res = linprog(c, A_ub=csr_matrix(A_ub), b_ub=b_ub,
                      A_eq=csr_matrix(A_eq), b_eq=b_eq,
                      bounds=list(zip(lb, ub)), method="highs")
    except Exception:
        return ev_orig.copy(), "failed"
    if not res.success:
        return ev_orig.copy(), "failed"

    p_flex = np.clip(np.asarray(res.x[:n], dtype=float), lb[:n], ub[:n])
    return ev_rigid + p_flex, "optimal"


def optimize_ev_fleet(ev_wide, meta_ev, timestamps, month=8, dt_h=0.25,
                      use_arrival_window=False, charger_mult=1.0,
                      flex_share=1.0, verbose=True,
                      demand_penalty_kw=0.0):
    """demand_penalty_kw：站点峰值惩罚（HKD/kW/day），默认 0 保持向后兼容。"""
    price_mat = build_ev_price_matrix(ev_wide, timestamps, month=month, dt_h=dt_h)
    ev_orig = ev_wide.values.astype(float)
    n_ts, n_st = ev_orig.shape
    ev_opt = ev_orig.copy()
    records = []

    for j, sid in enumerate(ev_wide.columns):
        sid_s = str(sid)
        cap_kw = _station_power_cap(meta_ev, sid_s, charger_mult)

        arrival = None
        if use_arrival_window:
            arrival = (ev_orig[:, j] > 1e-3).astype(float)
            if arrival.sum() == 0:
                arrival = None

        p_opt, status = optimize_ev_single(
            ev_orig[:, j], price_mat[:, j], cap_kw,
            dt_h=dt_h, arrival_window=arrival,
            flex_share=flex_share,
            demand_penalty_kw=demand_penalty_kw,
        )
        ev_opt[:, j] = p_opt

        records.append({
            "station_id": sid_s, "cap_kw": cap_kw,
            "E_orig_kwh": float(ev_orig[:, j].sum() * dt_h),
            "E_opt_kwh": float(p_opt.sum() * dt_h),
            "peak_orig_kw": float(ev_orig[:, j].max()),
            "peak_opt_kw": float(p_opt.max()),
            "status": status, "flex_share": float(flex_share),
            "demand_penalty_kw": float(demand_penalty_kw),
        })

    return (pd.DataFrame(ev_opt, index=ev_wide.index, columns=ev_wide.columns),
            pd.DataFrame(records))