#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ev_station_load.py
==================
计算每个 EV 充电站点每 15 分钟的充电功率曲线（96 点）。

流程：
  1. 读取 1001 Hourly Variation.xlsx → 24h 逐时交通变化系数
  2. 解析 rawSpeedVol-all.xml → 每个检测器 30 秒车流量
  3. 读取 traffic_speed_volume_occ_info.csv → 检测器地理坐标
  4. 读取 EV.json → 25 个 EV 站点及快充/半快充数量
  5. 对每个 EV 站点做 IDW 空间匹配 → 得到附近的加权车流量
  6. 把 30 秒车流量用逐时系数扩展到全天 96 个 15 分钟时段
  7. 由全天车流量推算每日需要充电的 EV 数
  8. 对每个站点做蒙特卡洛模拟，生成 96 点充电功率曲线
  9. 输出 long / wide / meta 三张表

依赖：
  pip install numpy pandas geopandas openpyxl
"""

from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import geopandas as gpd


# ============================================================
# 用户配置（按需修改）
# ============================================================
EV_JSON          = r"C:\DATAD\download_by\两周任务-冲！\project2.0\data\raw\transport\EV.json"
XML_PATH         = r"C:\DATAD\download_by\两周任务-冲！\project2.0\data\raw\transport\rawSpeedVol-all.xml"
DETECTOR_CSV     = r"C:\DATAD\download_by\两周任务-冲！\project2.0\data\raw\transport\traffic_speed_volume_occ_info.csv"
HOURLY_XLSX      = r"C:\DATAD\download_by\两周任务-冲！\project2.0\data\raw\transport\1001 Hourly Variation.xlsx"
OUT_DIR          = r"C:\DATAD\download_by\两周任务-冲！\project2.0\data\processed\EV"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------- 时间参数 ----------
N_TIMESTEPS  = 96      # 15 分钟粒度，全天 96 个时段
TIMESTEP_MIN = 15
RANDOM_SEED  = 42
rng = np.random.default_rng(RANDOM_SEED)

# XML 中 30 秒流量对应的时刻（0-23 小时）。16:44 → 第 16 小时
XML_HOUR_INDEX = 16

# 使用的日类型：'Sat', 'Sun', 'M-F', 'All'
DAY_TYPE = "All"

# ---------- 交通 → EV 需求 ----------
# EV 渗透率：车流中 EV 占比（可调，例如 0.05, 0.10, 0.15）
EV_PENETRATION = 0.10

# 每辆 EV 平均多少天充一次电（Prof He 报告：约 4.18 天）
CHARGE_INTERVAL_DAYS = 4.18
DAILY_CHARGE_PROB = 1.0 / CHARGE_INTERVAL_DAYS

# ---------- 充电行为参数（来自 Prof He 报告） ----------
# 电池容量分布（kWh）：参考 Tesla Model 3 (55), Nissan Leaf (40) 等
BATTERY_KWH_CHOICES = [40.0, 55.0, 60.0, 75.0]
BATTERY_KWH_PROBS   = [0.30, 0.35, 0.20, 0.15]

# 开始充电时 SOC 分布（Figure 5）
# 0-19%: 5.9%, 20-39%: 67.5%, 40-59%: 21.9%, 60-79%: 3.0%, 80-99%: 1.7%
SOC_BINS   = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
SOC_PROBS  = np.array([0.059, 0.675, 0.219, 0.030, 0.017])

# 充电功率（kW）
POWER_QUICK    = 50.0   # 快充
POWER_MEDIUM   = 7.0    # 半快充（中速）

# 单个充电桩每日可服务的 EV 数（Prof He 报告 Table 2）
SERVICE_CAP_QUICK  = 16
SERVICE_CAP_MEDIUM = 3


# ============================================================
# 1. 读取逐时交通变化系数
# ============================================================
def load_hourly_variation(path: str) -> pd.DataFrame:
    """返回 DataFrame，index 0..23，列包含 Sat/Sun/M-F/All。"""
    df = pd.read_excel(path, sheet_name=0, header=None)

    rows = {}
    for i in range(len(df)):
        first = str(df.iloc[i, 0]).strip()
        if first in ("Sat", "Sun", "M-F", "All"):
            vals = df.iloc[i, 1:25].astype(float).values
            rows[first] = vals

    if not rows:
        raise ValueError("未在 xlsx 中识别到 Sat/Sun/M-F/All 行")

    result = pd.DataFrame(rows, index=range(24))
    result.index.name = "hour"
    print(f"[xlsx] 读取逐时变化系数，日类型: {list(result.columns)}")
    return result


# ============================================================
# 2. 解析 XML 车流量
# ============================================================
def parse_xml_volume(xml_path: str) -> pd.DataFrame:
    """
    解析第一个 <period> 下的所有检测器。
    返回列：detector_id, direction, n_lanes, volume_30s
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    first_period = root.find("periods/period")
    if first_period is None:
        raise ValueError("XML 中未找到 <periods><period> 结构")

    rows = []
    for det in first_period.iter("detector"):
        det_id    = det.findtext("detector_id", default="").strip()
        direction = det.findtext("direction", default="").strip()

        total = 0
        lanes = 0
        for lane in det.iter("lane"):
            lanes += 1
            v = lane.findtext("volume", default="0")
            try:
                total += int(v)
            except (TypeError, ValueError):
                pass

        if det_id:
            rows.append({
                "detector_id": det_id,
                "direction":   direction,
                "n_lanes":     lanes,
                "volume_30s":  total,
            })

    df = pd.DataFrame(rows).drop_duplicates("detector_id")
    print(f"[XML] 解析检测器 {len(df)} 个，30 秒流量总和 = {df['volume_30s'].sum()}")
    return df


# ============================================================
# 3. 读取检测器地理位置
# ============================================================
def load_detector_locations(csv_path: str) -> gpd.GeoDataFrame:
    df = pd.read_csv(csv_path, low_memory=False)
    print(f"[CSV] 列名预览: {list(df.columns)[:8]}...")

    id_col = next((c for c in df.columns
                   if "AID" in c.upper() or "detector" in c.lower()), None)
    e_col  = next((c for c in df.columns if "easting"  in c.lower()), None)
    n_col  = next((c for c in df.columns if "northing" in c.lower()), None)

    if not (id_col and e_col and n_col):
        raise ValueError(f"CSV 缺少必需列，现有列: {list(df.columns)}")

    gdf = gpd.GeoDataFrame(
        df.rename(columns={id_col: "detector_id",
                           e_col:  "easting",
                           n_col:  "northing"}),
        geometry=gpd.points_from_xy(df[e_col], df[n_col]),
        crs="EPSG:2326",
    )
    gdf["detector_id"] = gdf["detector_id"].astype(str).str.strip()
    gdf = gdf[["detector_id", "geometry"]].dropna(subset=["geometry"])
    print(f"[CSV] 检测器位置 {len(gdf)} 个")
    return gdf


# ============================================================
# 4. 读取 EV 站点
# ============================================================
def load_ev_stations(path: str) -> gpd.GeoDataFrame:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    for item in data["data"]["geoLocationResult"]:
        quick = semi = 0
        for cp in item.get("chargerList", []) or []:
            ct = (cp.get("chargerType") or "").lower()
            if ct == "quick":
                quick += 1
            elif ct == "semi-quick":
                semi += 1

        if quick + semi == 0:
            quick = int(item.get("totalNumberOfQuickCharger", 0) or 0)
            semi  = int(item.get("totalNumberOfSemiQuickCharger", 0) or 0)

        rows.append({
            "station_id":  str(item["itemId"]),
            "title":       item.get("title", ""),
            "longitude":   float(item["longitude"]),
            "latitude":    float(item["latitude"]),
            "quick_count": quick,
            "semi_count":  semi,
        })

    df = pd.DataFrame(rows)
    gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["longitude"], df["latitude"]),
        crs="EPSG:4326",
    ).to_crs("EPSG:2326")

    print(f"[EV] 站点 {len(gdf)} 个，"
          f"快充总数 {gdf['quick_count'].sum()}，"
          f"半快充总数 {gdf['semi_count'].sum()}")
    return gdf


# ============================================================
# 5. IDW 空间匹配 EV 站点 ↔ 检测器
# ============================================================
def match_ev_to_detector_idw(ev_gdf: gpd.GeoDataFrame,
                             det_gdf: gpd.GeoDataFrame,
                             vol_df: pd.DataFrame,
                             max_dist_m: float = 1500.0,
                             k_nearest: int = 5) -> pd.DataFrame:
    """
    对每个 EV 站点，取 max_dist_m 内最近的 k 个检测器，
    按 1/d² 加权得到加权 30 秒流量。
    """
    det = det_gdf[["detector_id", "geometry"]].copy()
    det["x"] = det.geometry.x
    det["y"] = det.geometry.y
    det = det.merge(vol_df[["detector_id", "volume_30s"]],
                    on="detector_id", how="left")

    median_v = float(det["volume_30s"].median(skipna=True) or 5.0)
    det["volume_30s"] = det["volume_30s"].fillna(median_v)

    results = []
    for _, ev in ev_gdf.iterrows():
        ex, ey = ev.geometry.x, ev.geometry.y
        d = np.sqrt((det["x"] - ex) ** 2 + (det["y"] - ey) ** 2)

        within = det.loc[d <= max_dist_m].copy()
        within["dist_m"] = d[d <= max_dist_m]

        if within.empty:
            results.append({
                "station_id":      ev["station_id"],
                "weighted_volume": np.nan,
                "n_det":           0,
                "nearest_dist_m":  np.nan,
            })
            continue

        within = within.nsmallest(k_nearest, "dist_m")
        dist = within["dist_m"].values
        vol  = within["volume_30s"].values
        w    = 1.0 / (dist ** 2 + 1e-3)
        weighted = float((w * vol).sum() / w.sum())

        results.append({
            "station_id":      ev["station_id"],
            "weighted_volume": weighted,
            "n_det":           int(len(within)),
            "nearest_dist_m":  float(within["dist_m"].min()),
        })

    return pd.DataFrame(results)


# ============================================================
# 6. 30 秒流量 → 全天 96 时段
# ============================================================
def expand_to_96(hourly_var: pd.DataFrame,
                 volume_30s: float,
                 xml_hour: int = XML_HOUR_INDEX,
                 day_type: str = DAY_TYPE) -> np.ndarray:
    """
    把 30 秒流量扩展到全天 96 个 15 分钟时段。

    原理：
      1. 30 秒流量 × 120 = 该小时流量
      2. 该小时流量 / (该小时系数 / 全天系数和) = 全天总流量
      3. 全天总流量 × 各小时系数 / 系数和 = 各小时流量
      4. 每小时平均分到 4 个 15 分钟时段
    """
    coeff = hourly_var[day_type].values.astype(float)
    coeff_sum = coeff.sum()
    if coeff_sum <= 0 or volume_30s <= 0:
        return np.zeros(N_TIMESTEPS)

    hour_volume = volume_30s * (3600.0 / 30.0)  # 30 秒 → 1 小时
    hour_share = coeff[xml_hour] / coeff_sum
    if hour_share <= 0:
        return np.zeros(N_TIMESTEPS)

    daily_total   = hour_volume / hour_share
    hourly_volume = daily_total * coeff / coeff_sum
    volume_15min  = np.repeat(hourly_volume, 4)  # 24 → 96

    return volume_15min


# ============================================================
# 7. 抽样函数（来自 Prof He 报告）
# ============================================================
def sample_battery_kwh(n: int) -> np.ndarray:
    return rng.choice(BATTERY_KWH_CHOICES, size=n, p=BATTERY_KWH_PROBS)


def sample_soc_start(n: int) -> np.ndarray:
    """开始充电时 SOC，落在 [bin_low, bin_high) 区间内均匀分布。"""
    idx = rng.choice(len(SOC_PROBS), size=n, p=SOC_PROBS)
    lows  = SOC_BINS[idx]
    highs = SOC_BINS[idx + 1]
    return rng.uniform(lows, highs)


# ============================================================
# 8. 单站点蒙特卡洛模拟
# ============================================================
def simulate_station(daily_ev: float,
                     quick_count: int,
                     semi_count: int,
                     hourly_var: pd.DataFrame,
                     day_type: str = DAY_TYPE):
    """
    返回 (quick_kw, medium_kw)，各长度 96。
    """
    q = np.zeros(N_TIMESTEPS)   # 快充功率
    m = np.zeros(N_TIMESTEPS)   # 半快充功率

    total_chargers = quick_count + semi_count
    if total_chargers == 0 or daily_ev <= 0:
        return q, m

    n_ev = int(round(daily_ev))
    if n_ev <= 0:
        return q, m

    # 抽样每辆车的属性
    battery = sample_battery_kwh(n_ev)
    soc     = sample_soc_start(n_ev)

    # 到达时间权重：用逐时交通量比例
    hour_w = hourly_var[day_type].values.astype(float)
    hour_w = hour_w / hour_w.sum()

    # 快充 / 半快充 分配概率（按充电桩数量比例）
    p_quick = quick_count / total_chargers

    for i in range(n_ev):
        energy = (1.0 - soc[i]) * battery[i]    # 需要充入的电量 kWh
        if energy <= 0:
            continue

        if rng.random() < p_quick and quick_count > 0:
            power = POWER_QUICK
            target = q
        elif semi_count > 0:
            power = POWER_MEDIUM
            target = m
        elif quick_count > 0:
            power = POWER_QUICK
            target = q
        else:
            continue

        duration_h = energy / power
        steps = max(1, int(np.ceil(duration_h * 60.0 / TIMESTEP_MIN)))

        start_hour = rng.choice(24, p=hour_w)
        start_min  = rng.integers(0, 60)
        start = int((start_hour * 60 + start_min) / TIMESTEP_MIN)
        end   = min(start + steps, N_TIMESTEPS)

        target[start:end] += power

    # 桩数量上限
    if quick_count > 0:
        q = np.minimum(q, quick_count * POWER_QUICK)
    if semi_count > 0:
        m = np.minimum(m, semi_count * POWER_MEDIUM)

    return q, m


# ============================================================
# 9. 主流程
# ============================================================
def main():
    print("=" * 60)
    print("EV 站点充电负荷模拟")
    print("=" * 60)

    print("\n[1/6] 读取逐时变化系数 ...")
    hourly_var = load_hourly_variation(HOURLY_XLSX)

    print("\n[2/6] 解析 XML 车流量 ...")
    vol_df = parse_xml_volume(XML_PATH)

    print("\n[3/6] 读取检测器地理位置 ...")
    det_gdf = load_detector_locations(DETECTOR_CSV)

    print("\n[4/6] 读取 EV 站点 ...")
    ev_gdf = load_ev_stations(EV_JSON)

    print("\n[5/6] IDW 空间匹配 ...")
    match_df = match_ev_to_detector_idw(ev_gdf, det_gdf, vol_df,
                                        max_dist_m=1500.0, k_nearest=5)
    matched = ev_gdf.merge(match_df, on="station_id", how="left")

    n_matched = int((matched["n_det"] > 0).sum())
    print(f"      成功匹配: {n_matched} / {len(matched)}")

    # 未匹配站点用中位数兜底
    global_median = float(match_df["weighted_volume"].median(skipna=True))
    if np.isnan(global_median) or global_median <= 0:
        global_median = 5.0
    matched["weighted_volume"] = matched["weighted_volume"].fillna(global_median)

    print("\n[6/6] 蒙特卡洛模拟 ...")
    timestamps = pd.date_range("2024-01-01", periods=N_TIMESTEPS,
                               freq=f"{TIMESTEP_MIN}min")

    long_rows = []
    wide_data = {}
    meta_rows = []

    for _, r in matched.iterrows():
        sid = r["station_id"]
        qc  = int(r["quick_count"])
        sc  = int(r["semi_count"])

        vol_30s = float(r["weighted_volume"])
        vol_96  = expand_to_96(hourly_var, vol_30s,
                               xml_hour=XML_HOUR_INDEX,
                               day_type=DAY_TYPE)
        total_daily_traffic = float(vol_96.sum())

        # 每日需要充电的 EV 数
        daily_ev = (total_daily_traffic
                    * EV_PENETRATION
                    * DAILY_CHARGE_PROB)

        # 服务能力上限
        max_service = (qc * SERVICE_CAP_QUICK
                       + sc * SERVICE_CAP_MEDIUM)
        daily_ev = min(daily_ev, max_service)

        # 模拟
        q, m = simulate_station(daily_ev, qc, sc, hourly_var, DAY_TYPE)
        total = q + m
        wide_data[sid] = total

        for t, qv, mv, tv in zip(timestamps, q, m, total):
            long_rows.append({
                "timestamp":  t,
                "station_id": sid,
                "quick_kw":   float(qv),
                "medium_kw":  float(mv),
                "total_kw":   float(tv),
            })

        meta_rows.append({
            "station_id":          sid,
            "title":               r.get("title", ""),
            "quick_count":         qc,
            "semi_count":          sc,
            "longitude":           float(r["longitude"]),  
            "latitude":            float(r["latitude"]),
            "n_det":               int(r["n_det"]) if r["n_det"] else 0,
            "nearest_dist_m":      r.get("nearest_dist_m"),
            "weighted_vol_30s":    vol_30s,
            "total_daily_traffic": total_daily_traffic,
            "daily_ev_charging":   daily_ev,
            "max_service":         max_service,
        })

    long_df = pd.DataFrame(long_rows)
    wide_df = pd.DataFrame(wide_data, index=timestamps)
    meta_df = pd.DataFrame(meta_rows)

    long_path = os.path.join(OUT_DIR, "ev_loads_15min_long.csv")
    wide_path = os.path.join(OUT_DIR, "ev_loads_15min_wide.csv")
    meta_path = os.path.join(OUT_DIR, "ev_station_meta.csv")

    long_df.to_csv(long_path, index=False)
    wide_df.to_csv(wide_path)
    meta_df.to_csv(meta_path, index=False)

    total_curve = wide_df.sum(axis=1)

    print("\n" + "=" * 60)
    print("完成")
    print("=" * 60)
    print(f"  长表: {long_df.shape}  → {long_path}")
    print(f"  宽表: {wide_df.shape}  → {wide_path}")
    print(f"  元数据: {meta_df.shape}  → {meta_path}")
    print(f"\n  全天总充电量: {total_curve.sum() * 0.25:.1f} kWh")
    print(f"  峰值总负荷:   {total_curve.max():.1f} kW")
    print(f"  平均总负荷:   {total_curve.mean():.1f} kW")
    print(f"  峰值时刻:     {total_curve.idxmax()}")

    print("\n  各站点峰值负荷 (kW):")
    peak = wide_df.max().sort_values(ascending=False)
    for sid, v in peak.head(10).items():
        title = meta_df.loc[meta_df["station_id"] == sid, "title"].iloc[0]
        print(f"    {sid:>8}  {str(title)[:30]:<32}  {v:8.1f}")


if __name__ == "__main__":
    main()