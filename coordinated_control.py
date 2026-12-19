# -*- coding: utf-8 -*-
"""
coordinated_control.py
集中定义协调控制规则与成本参数，供 scenario_generator / evaluate_metrics 调用。

本文件不重复实现曲线变换（已在 scenario_generator 中），
而是提供：
  - 参数依据注释
  - 规则校验（能量守恒、温度约束）
  - 协调成本估算
"""

from __future__ import annotations
import numpy as np
import pandas as pd

# ============================================================
# 参数依据（与 scenario_generator 保持一致，此处集中说明）
# ============================================================
PARAMETER_SOURCES = {
    "hk_electric_2024_basic_tariff_hkd_per_kwh": {
        "value": 1.195,
        "source": "HK Electric 2024 Tariff Review: basic tariff 119.5 cents/kWh",
        "note": "燃料调整费另计；此处仅用基本电费做相对比较",
    },
    "hk_electric_residential_ev_tou_delta_hkd_per_kwh": {
        "value": 0.187,
        "source": "HK Electric residential EV TOU: peak +18.7 cents, off-peak -18.7 cents",
        "note": "仅适用于住宅 EV 充电；非工商业通用 TOU；港灯一般工商业未见公开 TOU",
    },
    "hvac_curtail_alpha": {
        "value": 0.20,
        "source": "MDPI Energy Flexibility: setpoint adjustment reduced ACS load ~40% in 2h",
        "note": "40% 是上限潜力；20% 为保守默认；做 10/20/30/40% 扫描",
    },
    "tef_wh_per_m2_per_k": {
        "value": 8.35,
        "range": (4.7, 12.0),
        "source": "Simões et al., Thermal inertia-based building electrical demand flexibility, ΔT=1.1°C",
        "note": "用于反算 ΔT；实际 ΔT 还受建筑质量、内衬等影响",
    },
    "normalized_tau_h_per_c": {
        "value": (3.0, 7.0),
        "source": "Building and Environment (2026), normalized time constant 3–7 h/°C",
        "note": "校验 DR 持续时间是否在热惯性允许范围内；2h 事件处于该区间下沿",
    },
    "ashrae_55_drift_limits": {
        "cat_ii_30min": 1.7,
        "cat_iii_60min": 2.2,
        "cat_iv_120min": 2.8,
        "source": "ASHRAE Standard 55-2017, as cited in Simões presentation",
        "note": "代码用 Cat III 2.2°C 作为 2h 事件的保守限值",
    },
    "ev_v1g_peak_fraction": {
        "value": 0.20,
        "source": "V1G definition: shift charging from peak to off-peak; peak shaving/valley filling",
        "note": "20% 是“峰时保留比例”，不是普适最优；做 0/0.1/0.2/0.3 扫描",
    },
    "dr_enabling_cost_usd_per_kw": {
        "value": 200,
        "range": (170, 300),
        "source": "OpenADR 1.0 first cost $170–$300/kW; median ADR ~$200/kW",
        "note": "一次性启用成本；用于计算协调成本",
    },
    "openadr_vtn_annual_usd": {
        "value": 25000,
        "range": (15000, 35000),
        "source": "Grid Fabric Canvas Server license $15k–$35k USD/year",
        "note": "固定软件许可；若忽略可只算 per-kW 成本",
    },
}


def check_energy_conservation(original_kwh: float,
                              after_kwh: float,
                              tol: float = 0.02,
                              label: str = "") -> bool:
    """校验 DR 前后日能量守恒。"""
    if original_kwh <= 0:
        return True
    rel = abs(after_kwh - original_kwh) / original_kwh
    ok = rel <= tol
    if not ok:
        print(f"[coordinated_control] ⚠️ {label}: 能量误差 {rel:.2%} > {tol:.0%}")
    return ok


def estimate_coordination_cost_mw(peak_reducible_mw: float,
                                  dr_cost_per_kw: float = 200.0,
                                  vtn_annual_usd: float = 25000.0,
                                  discount_rate: float = 0.06,
                                  lifetime_years: int = 10) -> float:
    """
    把一次性 $/kW 成本和年费折算为等年值成本（USD/year）。
    用于 evaluate_metrics 中的协调净价值。

    年金因子 CRF = i(1+i)^n / ((1+i)^n - 1)
    """
    capex = peak_reducible_mw * 1000.0 * dr_cost_per_kw  # USD
    crf = discount_rate * (1 + discount_rate) ** lifetime_years / (
        (1 + discount_rate) ** lifetime_years - 1
    )
    annual_capex = capex * crf
    return annual_capex + vtn_annual_usd


def tou_price_vector(timestamps: pd.DatetimeIndex,
                     base: float = 1.195,
                     delta: float = 0.187,
                     peak_hours=range(16, 23)) -> np.ndarray:
    """返回 96 点港灯居民 EV TOU 风格电价（HKD/kWh）。"""
    peak_set = set(peak_hours)
    return np.array([base + delta if t.hour in peak_set else base - delta
                     for t in timestamps], dtype=float)