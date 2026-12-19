# -*- coding: utf-8 -*-
"""
tariff_hk2026.py
港灯 2026 公开价目表（住宅/非住宅/EV/住宅EV TOU）。
单位：输入 kWh，输出 HKD。
说明：
- 只实现基本电价阶梯 + 燃料调整费 + 住宅EV分时收费/回扣。
- 最低收费、特别补助、节能95折、长者优惠未纳入；对大规模聚合影响很小。
- 公开价目表没有需量电费/容量费，因此默认 demand_charge=0，不虚构。
"""
from __future__ import annotations
import numpy as np
import pandas as pd

CENTS_TO_HKD = 0.01

# 2026 燃料调整费（仙/度）。11/12月未公布，沿用10月并标记。
FUEL_ADJ_CENTS = {
    1: 35.4, 2: 35.4, 3: 34.0, 4: 30.4, 5: 26.0,
    6: 31.3, 7: 41.9, 8: 57.3, 9: 60.7, 10: 59.3,
    11: 59.3, 12: 59.3,
}

# 住宅基本电价阶梯：(分段宽度 kWh, 价格 仙/度)
RES_TIERS_CENTS = [
    (150, 86.3), (150, 100.2), (200, 114.1), (200, 137.7),
    (300, 151.6), (500, 165.5), (float("inf"), 179.4),
]

# 非住宅 / EV 基本电价阶梯
NONRES_TIERS_CENTS = [
    (500, 124.6), (1000, 128.6), (18500, 139.7), (float("inf"), 142.4),
]

# 住宅 EV 分时段收费/回扣（仙/度）
EV_TOU_DELTA_CENTS = {
    "super_off": -18.7,  # 02:00-06:00
    "off": -9.3,         # 06:00-08:00, 23:00-02:00
    "peak": 18.7,        # 08:00-23:00
}


def fuel_hkd_per_kwh(month: int) -> float:
    return FUEL_ADJ_CENTS.get(int(month), FUEL_ADJ_CENTS[10]) * CENTS_TO_HKD


def marginal_basic_price_hkd(tiers_cents, kwh_month: float) -> float:
    """按阶梯返回月用电量 kwh_month 所在分段的边际基本电价 HKD/kWh。"""
    remaining = max(float(kwh_month), 0.0)
    last_price_cents = tiers_cents[0][1]
    for width, price_cents in tiers_cents:
        last_price_cents = price_cents
        if remaining <= width:
            break
        remaining -= width
    return last_price_cents * CENTS_TO_HKD


def marginal_price_hkd(tiers_cents, month: int, kwh_month: float) -> float:
    return marginal_basic_price_hkd(tiers_cents, kwh_month) + fuel_hkd_per_kwh(month)


def ev_tou_delta_hkd(t: pd.Timestamp) -> float:
    h = t.hour
    if 2 <= h < 6:
        return EV_TOU_DELTA_CENTS["super_off"] * CENTS_TO_HKD
    if (6 <= h < 8) or (h >= 23) or (h < 2):
        return EV_TOU_DELTA_CENTS["off"] * CENTS_TO_HKD
    return EV_TOU_DELTA_CENTS["peak"] * CENTS_TO_HKD


def building_price_vector_2026(timestamps, sector: str, daily_kwh: float, month: int = 8):
    """某建筑/某 sector 聚合体的 96 点边际电价向量。日电量×30 估算月电量。"""
    tiers = RES_TIERS_CENTS if str(sector).startswith("Residential") else NONRES_TIERS_CENTS
    p = marginal_price_hkd(tiers, month, max(float(daily_kwh), 0.0) * 30.0)
    return np.full(len(timestamps), p, dtype=float)


def ev_price_vector_2026(timestamps, daily_kwh: float, month: int = 8, residential_tou: bool = True):
    """EV 充电电价：非住宅/EV基本阶梯 + 燃料费；住宅EV可叠加TOU。"""
    p_base = marginal_price_hkd(NONRES_TIERS_CENTS, month, max(float(daily_kwh), 0.0) * 30.0)
    if not residential_tou:
        return np.full(len(timestamps), p_base, dtype=float)
    return np.array([p_base + ev_tou_delta_hkd(t) for t in timestamps], dtype=float)


def compute_building_cost_hkd(bldg_wide: pd.DataFrame,
                              meta_df: pd.DataFrame,
                              month: int = 8,
                              dt_h: float = 0.25) -> float:
    """
    逐建筑精确计算一天建筑电费（HKD）。
    bldg_wide: index=timestamps, columns=building_id, values=kW
    meta_df: 至少包含 building_id, sector, GFA_m2
    """
    meta = meta_df.copy()
    meta["building_id"] = meta["building_id"].astype(str)
    meta = meta.drop_duplicates("building_id").set_index("building_id")
    total = 0.0
    for bid in bldg_wide.columns:
        bid_s = str(bid)
        s = bldg_wide[bid].values.astype(float)
        daily_kwh = float(s.sum() * dt_h)
        if daily_kwh <= 0:
            continue
        if bid_s in meta.index:
            sector = str(meta.loc[bid_s, "sector"])
        else:
            sector = "Commercial_商业类别"
        tiers = RES_TIERS_CENTS if sector.startswith("Residential") else NONRES_TIERS_CENTS
        price = marginal_price_hkd(tiers, month, daily_kwh * 30.0)
        total += daily_kwh * price
    return float(total)
# ============================================================
# kVA 需量费（非住宅）
# ============================================================
# 港灯 2026 非住宅价目表：需量费（每月，按 kVA 计）
#   - 首 400 kVA：48.3 HKD/kVA/月
#   - 超出 400 kVA：47.3 HKD/kVA/月
#   - 最低计费需量：100 kVA
DEMAND_RATE_FIRST_BLOCK_HKD_PER_KVA = 48.3
DEMAND_RATE_EXCESS_HKD_PER_KVA     = 47.3
DEMAND_FIRST_BLOCK_KVA             = 400.0
DEMAND_MIN_BILLED_KVA              = 100.0


def demand_charge_hkd(peak_kw_day: float, pf: float = 0.95) -> float:
    """
    港灯非住宅 kVA 需量费，单日分摊。

    Args:
        peak_kw_day : 该建筑当日 96 点功率的最大值 (kW)
        pf          : 功率因数，默认 0.95

    Returns:
        当日分摊的需量费 (HKD/day)

    逻辑：
        1. peak_kw / pf → kVA，最低按 100 kVA 计
        2. 首 400 kVA × 48.3 + 超出 × 47.3 = 月费 (HKD)
        3. 月费 / 30 = 当日 (HKD/day)

    注：住宅不适用（住宅按阶梯能量费，不需量费）。
    """
    peak_kw_day = float(peak_kw_day)
    if peak_kw_day <= 0:
        return 0.0
    peak_kva = max(peak_kw_day / float(pf), DEMAND_MIN_BILLED_KVA)
    if peak_kva <= DEMAND_FIRST_BLOCK_KVA:
        monthly_hkd = peak_kva * DEMAND_RATE_FIRST_BLOCK_HKD_PER_KVA
    else:
        monthly_hkd = (
            DEMAND_FIRST_BLOCK_KVA * DEMAND_RATE_FIRST_BLOCK_HKD_PER_KVA
            + (peak_kva - DEMAND_FIRST_BLOCK_KVA) * DEMAND_RATE_EXCESS_HKD_PER_KVA
        )
    return monthly_hkd / 30.0


def compute_building_demand_cost_hkd(bldg_wide: pd.DataFrame,
                                     meta_df: pd.DataFrame,
                                     pf: float = 0.95) -> float:
    """
    逐建筑计算当日需量费（仅非住宅建筑计入）。

    Args:
        bldg_wide : index=timestamps, columns=building_id, values=kW
        meta_df   : 至少包含 building_id, sector 两列
        pf        : 功率因数

    Returns:
        当日总需量费 (HKD/day)
    """
    meta = meta_df.copy()
    meta["building_id"] = meta["building_id"].astype(str)
    meta = meta.drop_duplicates("building_id").set_index("building_id")

    total = 0.0
    for bid in bldg_wide.columns:
        bid_s = str(bid)
        # 默认按非住宅处理（与 compute_building_cost_hkd 一致）
        sector = (str(meta.loc[bid_s, "sector"])
                  if bid_s in meta.index else "Commercial_商业类别")
        # 住宅跳过需量费
        if sector.startswith("Residential"):
            continue
        peak_kw = float(bldg_wide[bid].values.max())
        total += demand_charge_hkd(peak_kw, pf=pf)
    return float(total)
def compute_zone_demand_cost_hkd(bldg_wide, ev_wide, meta_bldg,
                                 bldg_flat_df, ev_flat_df,
                                 zone_of_node, pf=0.95):
    """
    按 zone 计需量费：zone 内所有非住宅建筑 + EV 的合成峰值 → kVA 费。
    """
    n_zones = int(zone_of_node.max()) + 1
    n_ts = len(bldg_wide)
    meta = meta_bldg.copy()
    meta["building_id"] = meta["building_id"].astype(str)
    meta = meta.drop_duplicates("building_id").set_index("building_id")

    bldg_zone = {}
    for bid, grp in bldg_flat_df.groupby("building_id"):
        best = grp.loc[grp["weight"].idxmax()]
        bldg_zone[str(bid)] = int(zone_of_node[int(best["node"])])

    ev_zone = {}
    for sid, grp in ev_flat_df.groupby("station_id"):
        best = grp.loc[grp["weight"].idxmax()]
        ev_zone[str(sid)] = int(zone_of_node[int(best["node"])])

    zone_kw = np.zeros((n_ts, n_zones))
    zone_has_nonres = np.zeros(n_zones, dtype=bool)

    for j, bid in enumerate(bldg_wide.columns):
        bid_s = str(bid)
        z = bldg_zone.get(bid_s, 0)
        zone_kw[:, z] += bldg_wide.iloc[:, j].values
        sector = (str(meta.loc[bid_s, "sector"])
                  if bid_s in meta.index else "Commercial_商业类别")
        if not sector.startswith("Residential"):
            zone_has_nonres[z] = True

    if ev_wide is not None:
        for j, sid in enumerate(ev_wide.columns):
            z = ev_zone.get(str(sid), 0)
            zone_kw[:, z] += ev_wide.iloc[:, j].values
            zone_has_nonres[z] = True   # 充电站按非住宅计

    total = 0.0
    for z in range(n_zones):
        if not zone_has_nonres[z]:
            continue
        peak_kw = float(zone_kw[:, z].max())
        total += demand_charge_hkd(peak_kw, pf=pf)
    return float(total)