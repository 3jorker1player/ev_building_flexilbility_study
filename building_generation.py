# building_loads.py —— 按 sector 分曲线版
import pandas as pd
import numpy as np
import os
import time

t_start = time.time()

# ================= 路径 =================
BUILDING_CSV = r"C:\DATAD\download_by\两周任务-冲！\project2.0\data\raw\building\HK_UBEM_Buildings_Public_v1_1.csv"
PROFILE_DIR  = r"C:\DATAD\download_by\两周任务-冲！\project2.0\data\processed\building"
OUT_DIR      = r"C:\DATAD\download_by\两周任务-冲！\project2.0\data\processed\building"
os.makedirs(OUT_DIR, exist_ok=True)

# 三种类型对应的 profile 文件
PROFILE_MAP = {
    'Residential_住宅类别': os.path.join(PROFILE_DIR, 'building_profile_Residential.csv'),
    'Commercial_商业类别':  os.path.join(PROFILE_DIR, 'building_profile_Commercial.csv'),
    'Industrial_工业类别':  os.path.join(PROFILE_DIR, 'building_profile_Industrial.csv'),
}

def log(msg):
    print(f"[{time.time()-t_start:6.1f}s] {msg}", flush=True)

# ================= 读取建筑 =================
log("读取建筑 CSV ...")
df = pd.read_csv(BUILDING_CSV, low_memory=False)
log(f"  原始行数: {len(df):,}")

col_map = {
    'Building_ID_建筑ID':   'building_id',
    'Footprint_Area_sqm_占地面积': 'footprint_m2',
    'Floors_Count_地上层数': 'floors',
    'UBEM_Main_Class_主类别': 'main_class',
    'UBEM_Sub_Class_子类别':  'sub_class',
}
df = df.rename(columns=col_map)

for c in ['building_id', 'footprint_m2', 'floors', 'main_class']:
    if c not in df.columns:
        raise ValueError(f"缺少列: {c}")

df['footprint_m2'] = pd.to_numeric(df['footprint_m2'], errors='coerce')
df['floors']       = pd.to_numeric(df['floors'],       errors='coerce')
n_before = len(df)
df = df.dropna(subset=['footprint_m2', 'floors'])
log(f"  丢弃面积/层数缺失: {n_before - len(df):,} 行, 剩余 {len(df):,}")
df['GFA_m2'] = df['footprint_m2'] * df['floors']

# ================= 类别映射 =================
def map_sector(x):
    s = str(x)
    if 'Residential' in s or '住宅' in s:
        return 'Residential_住宅类别'
    if 'Commercial' in s or '商业' in s or '商業' in s:
        return 'Commercial_商业类别'
    if 'Industrial' in s or '工业' in s or '工業' in s:
        return 'Industrial_工业类别'
    return None

df['sector'] = df['main_class'].apply(map_sector)
n_before = len(df)
df = df.dropna(subset=['sector']).copy()
log(f"  丢弃未匹配类别: {n_before - len(df):,} 行, 剩余 {len(df):,}")

if len(df) == 0:
    raise RuntimeError("没有任何建筑匹配到 sector")

log("  各部门建筑数:")
for k, v in df['sector'].value_counts().items():
    log(f"    {k}: {v:,}")

# ================= 报告 2024 部门电力总量 =================
TJ_TO_KWH = 277777.7777778
report_electricity_tj = {
    'Residential_住宅类别': 45558,
    'Commercial_商业类别': 110546,
    'Industrial_工业类别':  6616,
}
report_kwh = {k: v * TJ_TO_KWH for k, v in report_electricity_tj.items()}

# ================= 初始 EUI + 校准 =================
EUI = {
    'Residential_住宅类别': 150.0,
    'Commercial_商业类别':  200.0,
    'Industrial_工业类别':  120.0,
}
df['annual_kwh_raw'] = df['GFA_m2'] * df['sector'].map(EUI)
if df['annual_kwh_raw'].isna().any():
    bad = df.loc[df['annual_kwh_raw'].isna(), 'sector'].unique()
    raise ValueError(f"以下 sector 未在 EUI 中定义: {bad}")

log("按报告总量校准 ...")
sector_sum = df.groupby('sector')['annual_kwh_raw'].transform('sum')
scale = df['sector'].map(report_kwh) / sector_sum
scale = scale.replace([np.inf, -np.inf], 0).fillna(0)
df['annual_kwh'] = df['annual_kwh_raw'] * scale

for sec in report_kwh:
    tot = df.loc[df['sector'] == sec, 'annual_kwh'].sum()
    log(f"  {sec}: {tot:,.0f} kWh (目标 {report_kwh[sec]:,.0f})")

# ================= 电力终端用途比例 =================
end_use_ratio = {
    'Residential_住宅类别': {'HVAC': 0.403},
    'Commercial_商业类别':  {'HVAC': 0.272},
    'Industrial_工业类别':  {'HVAC': 0.27},
}

# ================= 去重、准备 =================
df = df[df['annual_kwh'] > 0].copy()
log(f"  有效建筑数: {len(df):,}")

dup = df['building_id'].duplicated().sum()
if dup > 0:
    log(f"  ⚠️ 发现 {dup} 个重复 building_id，去重")
    df = df.drop_duplicates(subset=['building_id'], keep='first')

df['daily'] = df['annual_kwh'] / 365.0
hvac_ratio_map = {sec: r.get('HVAC', 0.3) for sec, r in end_use_ratio.items()}
df['hvac_ratio'] = df['sector'].map(hvac_ratio_map).fillna(0.3)

# ================= 按 sector 分别生成宽表 =================
log("按 sector 分别生成负荷宽表 ...")
timestamps = pd.date_range('2024-01-01', periods=96, freq='15min')

all_totals = []
all_hvacs  = []
sector_summary = []

for sec, prof_path in PROFILE_MAP.items():
    sub = df[df['sector'] == sec].copy()
    if len(sub) == 0:
        log(f"  ⚠️ {sec}: 无建筑，跳过")
        continue

    if not os.path.exists(prof_path):
        log(f"  ⚠️ {sec}: profile 文件不存在 {prof_path}，跳过")
        continue

    prof = pd.read_csv(prof_path)
    if 'total_kw' not in prof.columns or prof['total_kw'].sum() <= 0:
        log(f"  ⚠️ {sec}: profile 无有效 total_kw，跳过")
        continue

    # 归一化并 ×4（kWh/15min → kW）
    prof['total_norm'] = prof['total_kw'] / prof['total_kw'].sum() * 4
    if 'hvac_kw' in prof.columns and prof['hvac_kw'].sum() > 0:
        prof['hvac_norm'] = prof['hvac_kw'] / prof['hvac_kw'].sum() * 4
    else:
        prof['hvac_norm'] = prof['total_norm']

    npts = len(prof)
    if npts != 96:
        # 简单处理：重采样到 96 点
        idx_old = np.linspace(0, 1, npts)
        idx_new = np.linspace(0, 1, 96)
        prof = pd.DataFrame({
            'total_norm': np.interp(idx_new, idx_old, prof['total_norm'].values),
            'hvac_norm':  np.interp(idx_new, idx_old, prof['hvac_norm'].values),
        })

    daily      = sub['daily'].values
    hvac_daily = (sub['daily'] * sub['hvac_ratio']).values

    total_mat = np.outer(prof['total_norm'].values, daily)      # (96, nb)
    hvac_mat  = np.outer(prof['hvac_norm'].values,  hvac_daily) # (96, nb)

    total_wide = pd.DataFrame(total_mat, index=timestamps, columns=sub['building_id'].values)
    hvac_wide  = pd.DataFrame(hvac_mat,  index=timestamps, columns=sub['building_id'].values)

    all_totals.append(total_wide)
    all_hvacs.append(hvac_wide)

    daily_sum = total_wide.sum(axis=1)
    sec_peak = float(daily_sum.max())
    sec_peak_ts = daily_sum.idxmax()          # 直接就是 Timestamp
    log(f"  {sec}: {len(sub):,} 栋建筑, shape={total_wide.shape}, "
        f"sector 峰值={sec_peak:,.0f} kW @ {sec_peak_ts.strftime('%H:%M')}")
    sector_summary.append({
        'sector': sec,
        'n_buildings': len(sub),
        'peak_kw': sec_peak,
        'peak_time': sec_peak_ts.strftime('%H:%M'),
    })

# ================= 合并宽表 =================
if not all_totals:
    raise RuntimeError("没有任何 sector 生成成功")

total_wide = pd.concat(all_totals, axis=1)
hvac_wide  = pd.concat(all_hvacs,  axis=1)

log(f"  合并后 total_wide shape = {total_wide.shape}")
log(f"  合并后 hvac_wide  shape = {hvac_wide.shape}")

# ================= 写文件 =================
log("写 CSV ...")
total_wide.to_csv(os.path.join(OUT_DIR, 'building_total_15min_wide.csv'))
hvac_wide.to_csv( os.path.join(OUT_DIR, 'building_hvac_15min_wide.csv'))
df[['building_id', 'sector', 'GFA_m2', 'annual_kwh']].to_csv(
    os.path.join(OUT_DIR, 'building_meta.csv'), index=False
)

# 各 sector 汇总
pd.DataFrame(sector_summary).to_csv(
    os.path.join(OUT_DIR, 'building_sector_summary.csv'), index=False
)

log("各 sector 汇总：")
for row in sector_summary:
    log(f"  {row['sector']}: {row['n_buildings']:,} 栋, 峰值 {row['peak_kw']:,.0f} kW")

log(f"✅ 完成: {total_wide.shape}, 耗时 {time.time()-t_start:.1f}s")