# -*- coding: utf-8 -*-
"""
fetch_profiles_by_type.py
=========================
从 NREL BuildStock（ResStock + ComStock）下载三种建筑类型的 15 分钟负荷曲线，
自动挑选空调（cooling）最重的一天，保存为 building_profile_{sector}.csv。

输出：
  building_profile_Residential.csv   (来自 ResStock)
  building_profile_Commercial.csv    (来自 ComStock)
  building_profile_Industrial.csv    (来自 ComStock)

用法：
  1. pip install buildstock-fetch pandas pyarrow
  2. 确认下方路径，然后 python fetch_profiles_by_type.py
"""

from pathlib import Path
import io
import re
import sys
import urllib.request
import numpy as np
import pandas as pd

# ============================================================
# 你只需要改这里的路径和州
# ============================================================
OUT_DIR = r"C:/DATAD/download_by/两周任务-冲！/project2.0/data/processed/building"
META_DIR = r"C:/DATAD/download_by/两周任务-冲！/project2.0/data/raw/buildstock_meta"
LOAD_DIR = r"C:/DATAD/download_by/两周任务-冲！/project2.0/data/raw/buildstock_load"

# 州选择：NC 是之前用的。
# 如果想更接近香港气候（Cfa 湿润亚热带），建议换成 FL（佛罗里达）或 LA（路易斯安那）。
# 香港属柯本 Cfa 气候，美国东南部（FL/LA/GA/SC 等）同属 Cfa[reference:2]。
STATE = "LA"

# 每种 sector 的 Release 配置
# 根据 NREL 发布记录：ResStock 2024 Release 2 用 tmy3，ComStock 2024 Release 2 用 amy2018[reference:3]
SECTOR_CONFIG = {
    "Residential": {
        "product": "resstock",
        "weather": "tmy3",
        "version": "2",
        "field": "in.geometry_building_type_recs",
        "preferred": "Single-Family Detached",
    },
    "Commercial": {
        "product": "comstock",
        "weather": "amy2018",
        "version": "2",
        "field": "in.comstock_building_type",
        "preferred": "MediumOffice",
    },
    "Industrial": {
        "product": "comstock",
        "weather": "amy2018",
        "version": "2",
        "field": "in.comstock_building_type",
        "preferred": "Warehouse",
    },
}

HVAC_KEYS = ("cooling", "heating", "fans", "pumps", "heat_rejection", "heat_recovery")
TOTAL_COL = "out.electricity.total.energy_consumption"

Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
Path(META_DIR).mkdir(parents=True, exist_ok=True)
Path(LOAD_DIR).mkdir(parents=True, exist_ok=True)


# ============================================================
# 工具
# ============================================================
def log(msg):
    print(f"[fetch_profiles] {msg}", flush=True)


def _load_buildstock():
    try:
        from buildstock_fetch.main import fetch_bldg_ids, fetch_bldg_data
        return fetch_bldg_ids, fetch_bldg_data
    except ImportError:
        log("❌ 没有安装 buildstock-fetch。请先运行：pip install buildstock-fetch")
        sys.exit(1)


# ============================================================
# 从 OEDI S3 直接下载整州 metadata（比逐栋下快）
# ============================================================
def fetch_state_metadata(product, weather, version, state):
    """
    从 NREL OEDI S3 公共桶下载整州 metadata parquet。
    不需要 AWS 凭证。
    """
    release_dir = f"{product}_{weather}_release_{version}"
    base_url = (
        f"https://oedi-data-lake.s3.amazonaws.com/"
        f"nrel-pds-building-stock/end-use-load-profiles-for-us-building-stock/"
        f"2024/{release_dir}/metadata_and_annual_results/state={state}/parquet/"
    )

    # 列出目录，找 .parquet
    try:
        with urllib.request.urlopen(base_url, timeout=60) as resp:
            listing = resp.read().decode("utf-8", errors="ignore")
    except Exception as e:
        log(f"    无法列出 metadata 目录：{e}")
        return None

    files = re.findall(r"<Key>([^<]+\.parquet)</Key>", listing)
    if not files:
        log(f"    目录里没有 parquet 文件：{base_url}")
        return None

    # 下第一个 parquet
    file_url = f"https://oedi-data-lake.s3.amazonaws.com/{files[0]}"
    fname = files[0].split("/")[-1]
    log(f"    下载 metadata：{fname}")

    try:
        with urllib.request.urlopen(file_url, timeout=300) as resp:
            data = resp.read()
    except Exception as e:
        log(f"    metadata 下载失败：{e}")
        return None

    return pd.read_parquet(io.BytesIO(data))


# ============================================================
# 第 1 步：找到一栋代表性建筑
# ============================================================
def find_building_id(fetch_bldg_ids, fetch_bldg_data, sector):
    """
    返回 (bldg_id, product, btype_label) 或 None。
    优先用 S3 直下 metadata；失败则退回逐栋下载。
    """
    cfg = SECTOR_CONFIG[sector]
    product = cfg["product"]
    weather = cfg["weather"]
    version = cfg["version"]
    field = cfg["field"]
    preferred = cfg["preferred"]

    log(f"  [{sector}] 正在获取 {product} / {STATE} 的建筑 ID 列表 ...")

    ids = fetch_bldg_ids(
        product=product,
        release_year="2024",
        weather_file=weather,
        release_version=version,
        state=STATE,
        upgrade_id="0",
    )

    if not ids:
        log(f"  [{sector}] ⚠️ 没有拿到 building ID，跳过。")
        return None

    log(f"  [{sector}] 拿到 {len(ids)} 个 building ID")

    # ---- 方案 1：S3 直下 metadata ----
    meta = fetch_state_metadata(product, weather, version, STATE)

    # ---- 方案 2：退回逐栋下载（只抽 3 栋）----
    if meta is None or meta.empty:
        log(f"  [{sector}] S3 直下失败，改用逐栋下载（只抽 50 栋）...")
        sample_ids = ids[:50]
        try:
            paths, failed = fetch_bldg_data(
                bldg_ids=sample_ids,
                file_type="metadata",
                output_dir=Path(META_DIR) / sector,
            )
        except Exception as e:
            log(f"  [{sector}] metadata 下载失败：{e}")
            return None

        if failed:
            log(f"  [{sector}] metadata 部分失败：{len(failed)} 个")

        meta_files = [
            p for p in (Path(META_DIR) / sector).rglob("*")
            if p.is_file() and p.suffix.lower() in (".csv", ".parquet")
        ]
        if not meta_files:
            log(f"  [{sector}] ⚠️ 没找到 metadata 文件。")
            return None

        meta = pd.concat([
            pd.read_parquet(p) if p.suffix.lower() == ".parquet"
            else pd.read_csv(p, low_memory=False)
            for p in meta_files
        ], ignore_index=True)

    log(f"  [{sector}] metadata 行数：{len(meta)}，列数：{len(meta.columns)}")

    # ---- 字段检查 ----
    if field not in meta.columns:
        candidates = [c for c in meta.columns
                      if "building_type" in c.lower() or "building" in c.lower()]
        log(f"  [{sector}] ⚠️ 字段 {field} 不存在。候选：{candidates[:10]}")
        if candidates:
            field = candidates[0]
            log(f"  [{sector}] 改用字段：{field}")
        else:
            log(f"  [{sector}] ❌ 找不到任何 building_type 字段。")
            return None

    meta["_btype"] = meta[field].astype(str).str.strip()
    match = meta[meta["_btype"].str.contains(preferred, case=False, na=False)]

    if match.empty:
        log(f"  [{sector}] ⚠️ 没有 '{preferred}'，取最常见类型。")
        log(f"  [{sector}] 可用类型：{meta['_btype'].value_counts().head(10).to_dict()}")
        match = meta.head(1)
        chosen_type = meta["_btype"].iloc[0]
    else:
        chosen_type = match["_btype"].iloc[0]

    # ---- 取 bldg_id ----
    id_col = next(
        (c for c in match.columns
         if c.lower() in ("bldg_id", "building_id", "building")),
        None
    )
    if id_col is None:
        log(f"  [{sector}] ❌ metadata 里没有 bldg_id 列。可用列：{match.columns.tolist()[:15]}")
        return None

    chosen_id = str(match[id_col].iloc[0])
    log(f"  [{sector}] ✅ 选中：bldg_id={chosen_id}，类型={chosen_type}")
    return chosen_id, product, chosen_type


# ============================================================
# 第 2 步：下载该建筑的 15 分钟曲线
# ============================================================
def download_load_curve(fetch_bldg_ids, fetch_bldg_data, bldg_id, product, sector):
    cfg = SECTOR_CONFIG[sector]
    weather = cfg["weather"]
    version = cfg["version"]

    ids = fetch_bldg_ids(
        product=product,
        release_year="2024",
        weather_file=weather,
        release_version=version,
        state=STATE,
        upgrade_id="0",
    )

    target = None
    for b in ids:
        bid = b.bldg_id if hasattr(b, "bldg_id") else b
        if str(bid) == str(bldg_id):
            target = b
            break

    if target is None:
        log(f"  [{sector}] ⚠️ 在 ID 列表里没找到 {bldg_id}，用第一个兜底。")
        target = ids[0]

    log(f"  [{sector}] 下载 15 分钟负荷曲线 ...")
    try:
        paths, failed = fetch_bldg_data(
            bldg_ids=[target],
            file_type="load_curve_15min",
            output_dir=Path(LOAD_DIR) / sector,
        )
    except Exception as e:
        log(f"  [{sector}] 曲线下载失败：{e}")
        return None

    if failed:
        log(f"  [{sector}] 曲线下载失败：{failed}")

    if not paths:
        return None

    return paths[0]


# ============================================================
# 第 3 步：抽空调最重的一天，保存 profile
# ============================================================
def save_profile(load_path, sector):
    log(f"  [{sector}] 读取曲线：{Path(load_path).name}")

    if str(load_path).endswith(".parquet"):
        df = pd.read_parquet(load_path)
    else:
        df = pd.read_csv(load_path, low_memory=False)

    # 关键：重置为 0..N-1 位置索引，避免 get_loc 返回切片/数组
    df = df.reset_index(drop=True)

    log(f"  [{sector}] 列数：{len(df.columns)}，行数：{len(df)}")

    # ---- 时间列 ----
    time_col = None
    for c in df.columns:
        if "timestamp" in c.lower() or "time" in c.lower():
            time_col = c
            break

    if time_col is None:
        log(f"  [{sector}] ⚠️ 没有时间列，用行号推断。")
        ts_index = pd.date_range("2020-01-01", periods=len(df), freq="15min")
    else:
        ts = pd.to_datetime(df[time_col])
        # 如果返回 DataFrame（极少见），取第一列
        if isinstance(ts, pd.DataFrame):
            ts = ts.iloc[:, 0]
        ts_index = pd.DatetimeIndex(ts)

    # ---- 总电耗列 ----
    if TOTAL_COL in df.columns:
        total_col = TOTAL_COL
    else:
        elec_cols = [c for c in df.columns
                     if "electric" in c.lower() and "total" in c.lower()]
        if elec_cols:
            total_col = elec_cols[0]
        else:
            elec_all = [c for c in df.columns
                        if c.startswith("out.electricity.") and "intensity" not in c]
            if elec_all:
                total_col = "__sum__"
                df[total_col] = df[elec_all].sum(axis=1)
            else:
                log(f"  [{sector}] ❌ 找不到电耗列，跳过。")
                return None

    # ---- HVAC 列 ----
    elec_cols = [c for c in df.columns
                 if c.startswith("out.electricity.") and "intensity" not in c]
    hvac_cols = [c for c in elec_cols
                 if any(k in c.lower() for k in HVAC_KEYS)]
    cooling_col = next(
        (c for c in elec_cols if "cooling" in c.lower()), None
    )

    log(f"  [{sector}] 电耗列 {len(elec_cols)} 个，"
        f"HVAC {len(hvac_cols)} 个，"
        f"cooling={'有' if cooling_col else '无'}")

    # energy(kWh per 15min) -> power(kW)
    total_kw = pd.to_numeric(df[total_col], errors="coerce").fillna(0.0) / 0.25

    if hvac_cols:
        hvac_kw = sum(
            pd.to_numeric(df[c], errors="coerce").fillna(0.0)
            for c in hvac_cols
        ) / 0.25
    else:
        hvac_kw = pd.Series(0.0, index=df.index)

    if cooling_col:
        cool_kw = pd.to_numeric(df[cooling_col], errors="coerce").fillna(0.0) / 0.25
    else:
        cool_kw = pd.Series(0.0, index=df.index)

    # ---- 找 cooling 最重的一天（用位置索引，避免标签问题）----
    cool_series = pd.Series(cool_kw.values, index=ts_index)
    day_cool = cool_series.resample("D").sum()

    if day_cool.max() <= 1e-6:
        log(f"  [{sector}] ⚠️ 全年电制冷几乎为 0，用总电耗最大的一天代替。")
        total_series = pd.Series(total_kw.values, index=ts_index)
        day_cool = total_series.resample("D").sum()

    best_day = day_cool.idxmax().date()
    log(f"  [{sector}] 最重的一天：{best_day}")

    # 用 numpy 布尔掩码拿位置，不再走 get_loc
    day_mask = (ts_index.date == best_day)
    day_positions = np.where(day_mask)[0][:96]

    if len(day_positions) < 96:
        log(f"  [{sector}] ⚠️ 这一天只有 {len(day_positions)} 个点，用前 96 个代替。")
        day_positions = np.arange(min(96, len(df)))

    rows = []
    for i, pos in enumerate(day_positions):
        rows.append({
            "step": i,
            "timestamp": pd.Timestamp(ts_index[pos]).strftime("%H:%M"),
            "total_kw": round(float(total_kw.iloc[pos]), 3),
            "hvac_kw": round(float(hvac_kw.iloc[pos]), 3),
            "cooling_kw": round(float(cool_kw.iloc[pos]), 3),
        })

    out = pd.DataFrame(rows)
    out_path = Path(OUT_DIR) / f"building_profile_{sector}.csv"
    out.to_csv(out_path, index=False)
    log(f"  [{sector}] ✅ 已写入：{out_path}")

    log(f"  [{sector}] 峰值总用电：{out['total_kw'].max():.1f} kW")
    log(f"  [{sector}] 峰值 HVAC：{out['hvac_kw'].max():.1f} kW")
    log(f"  [{sector}] 峰值制冷：{out['cooling_kw'].max():.1f} kW")

    return out_path
# ============================================================
# 主流程
# ============================================================
def main():
    log("=" * 60)
    log("从 BuildStock 下载三种建筑类型的日曲线")
    log("=" * 60)

    fetch_bldg_ids, fetch_bldg_data = _load_buildstock()
    results = {}

    for sector in ["Residential", "Commercial", "Industrial"]:
        log(f"\n{'='*40}")
        log(f"处理 sector: {sector}")
        log(f"{'='*40}")

        found = find_building_id(fetch_bldg_ids, fetch_bldg_data, sector)
        if found is None:
            log(f"  [{sector}] ❌ 找不到建筑，跳过。")
            continue

        bldg_id, product, btype = found

        load_path = download_load_curve(
            fetch_bldg_ids, fetch_bldg_data, bldg_id, product, sector
        )
        if load_path is None:
            log(f"  [{sector}] ❌ 曲线下载失败，跳过。")
            continue

        out_path = save_profile(load_path, sector)
        if out_path:
            results[sector] = out_path

    log("\n" + "=" * 60)
    log("完成汇总")
    log("=" * 60)
    for sec, p in results.items():
        log(f"  {sec:12s} -> {p}")

    if len(results) < 3:
        log("\n⚠️ 部分 sector 没有成功。常见原因：")
        log("  1. S3 直下和逐栋下载都失败（网络问题）")
        log("  2. 建筑类型字段不匹配（看上面日志打印的可用类型）")
        log("  3. 该州没有对应类型的建筑")
        log("  把日志发出来，我帮你定位。")


if __name__ == "__main__":
    main()