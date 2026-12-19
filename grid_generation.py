# -*- coding: utf-8 -*-
"""
grid_generation.py
==================
用 OpenDSS 构建港灯简化配电网，执行 15 分钟时序潮流，
并把建筑负荷与 EV 充电负荷按最近邻挂到电网节点上。

v2 改动：
  - 用容量感知分配（allocate_loads_capacity_aware）替代“最近邻 + 水填”
  - 每个负荷点先算峰值，节点容量上限 = dist_tx_mva × pf
  - 按峰值降序、就近降级分配，保证节点峰值 ≤ 容量
"""

from __future__ import annotations
import os
import json
import time
import numpy as np
import pandas as pd
import shapely
import shapely.vectorized
import opendssdirect as dss
from scipy.spatial import cKDTree
from shapely.geometry import Polygon, MultiPolygon


# ============================================================
# 配置
# ============================================================
BASE = r"C:\DATAD\download_by\两周任务-冲！\project2.0\data\processed"
RAW  = r"C:\DATAD\download_by\两周任务-冲！\project2.0\data\raw"
BUILDING_GEOJSON   = os.path.join(RAW, "building", "HK_UBEM_Buildings_Public_v1_1.geojson")
BUILDING_TOTAL_CSV = os.path.join(BASE, "building", "building_total_15min_wide.csv")
EV_TOTAL_CSV       = os.path.join(BASE, "EV",       "ev_loads_15min_wide.csv")
EV_JSON            = os.path.join(RAW,  "transport", "EV.json")
OUT_DIR            = os.path.join(BASE, "grid")
os.makedirs(OUT_DIR, exist_ok=True)

CFG = {
    "n_zone_sub":          21,
    "n_zone_tx_per_sub":   4,
    "zone_tx_mva":         60.0,
    "zone_hv_kv":          22.0,
    "n_feeders_per_zone":  40,
    "n_nodes_per_feeder":  10,
    "dist_tx_mva":         2.5,
    "dist_lv_kv":          0.38,
    "cable_r_ohm_per_km":  0.075,
    "cable_x_ohm_per_km":  0.08,
    "span_km":             1.0,
    "cable_max_i_ka":      0.5,
    "power_factor":        0.95,
    "seed":                42,
    "save_plot":           True,
    "max_bldg_cols":       None,
    "ev_assign_mode":      "load_weighted_random",
    "node_capacity_mw":    None,  # None => dist_tx_mva * power_factor
}

HK_ISLAND_PTS = [
    (114.10, 22.26), (114.12, 22.29), (114.15, 22.30),
    (114.18, 22.30), (114.21, 22.29), (114.24, 22.28),
    (114.27, 22.26), (114.25, 22.22), (114.22, 22.20),
    (114.18, 22.22), (114.14, 22.23), (114.11, 22.25)
]
LAMMA_PTS = [
    (114.09, 22.19), (114.13, 22.18), (114.17, 22.19),
    (114.18, 22.22), (114.16, 22.25), (114.11, 22.24),
    (114.09, 22.21)
]
HK_ELECTRIC_MULTIPOLY = MultiPolygon([Polygon(HK_ISLAND_PTS), Polygon(LAMMA_PTS)])


def log(msg: str) -> None:
    print(f"[grid] {msg}", flush=True)


# ============================================================
# 区域筛选（保持原逻辑）
# ============================================================
def filter_data_by_region(bldg, ev, bldg_coords, ev_coords):
    log("=" * 50)
    log("正在按港灯实际供电区域（港岛+南丫岛）进行空间筛选 ...")

    if bldg_coords is not None and len(bldg_coords) > 0:
        x_b = bldg_coords["x"].values
        y_b = bldg_coords["y"].values
        in_hk = shapely.vectorized.contains(HK_ELECTRIC_MULTIPOLY, x_b, y_b)
        hk_ids = set(bldg_coords.index[in_hk])
        keep_bldg = [c for c in bldg.columns if c in hk_ids]
        log(f"建筑: {len(bldg.columns)} 栋 -> 过滤后 {len(keep_bldg)} 栋")
        if len(keep_bldg) == 0:
            log("⚠️ 警告：所有建筑都被过滤掉了！暂不剔除。")
        else:
            bldg = bldg[keep_bldg]
            bldg_coords = bldg_coords.loc[keep_bldg]
    else:
        log("⚠️ 建筑无坐标数据，跳过空间筛选！")

    if ev_coords is not None and len(ev_coords) > 0:
        x_e = ev_coords["x"].values
        y_e = ev_coords["y"].values
        in_hk = shapely.vectorized.contains(HK_ELECTRIC_MULTIPOLY, x_e, y_e)
        hk_ids = set(ev_coords.index[in_hk])
        keep_ev = [c for c in ev.columns if c in hk_ids]
        log(f"EV站: {len(ev.columns)} 个 -> 港岛区域内匹配到 {len(keep_ev)} 个")
        if len(keep_ev) < 3:
            log("⚠️ 警告：港岛内匹配到的 EV 站点太少，强制保留所有 EV 负荷")
        else:
            ev = ev[keep_ev]
            ev_coords = ev_coords.loc[keep_ev]
    else:
        log("⚠️ EV 无坐标数据，跳过空间筛选！")

    total_peak_mw = (bldg.sum(axis=1).max() + ev.sum(axis=1).max()) / 1000.0
    log(f"过滤后峰值总负荷 ≈ {total_peak_mw:.1f} MW")
    log("=" * 50)
    return bldg, ev, bldg_coords, ev_coords


# ============================================================
# 工具函数（保持原样）
# ============================================================
def _choose_tx_capacity_mva(peak_mva: float) -> float:
    STD_MVA = [0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0,
               5.0, 6.3, 7.5, 10.0, 12.5, 15.0, 20.0, 25.0]
    target = max(peak_mva, 0.05) * 1.30
    for s in STD_MVA:
        if s >= target:
            return s
    return STD_MVA[-1]


def _detect_crs(x, y):
    x = x[np.isfinite(x)]; y = y[np.isfinite(y)]
    if len(x) == 0:
        return "unknown"
    mx, my = float(np.median(x)), float(np.median(y))
    if 113.0 < mx < 115.0 and 22.0 < my < 23.0:
        return "wgs84"
    if 700_000 < mx < 900_000 and 700_000 < my < 900_000:
        return "hk1980"
    return "unknown"


def _to_wgs84(df, src_crs):
    if src_crs == "wgs84":
        return df
    if src_crs == "hk1980":
        from pyproj import Transformer
        tr = Transformer.from_crs("EPSG:2326", "EPSG:4326", always_xy=True)
        x, y = tr.transform(df["x"].values, df["y"].values)
        return pd.DataFrame({"x": x, "y": y}, index=df.index)
    raise ValueError(f"无法识别的坐标系：{src_crs}")


def _geom_centroid(geom):
    gtype = geom.get("type")
    coords = geom.get("coordinates")
    if not coords:
        return None, None
    try:
        if gtype == "Point":
            return float(coords[0]), float(coords[1])
        if gtype == "Polygon":
            ring = coords[0]
            xs = [p[0] for p in ring]; ys = [p[1] for p in ring]
            return float(np.mean(xs)), float(np.mean(ys))
        if gtype == "MultiPolygon":
            all_x, all_y = [], []
            for poly in coords:
                ring = poly[0]
                all_x.extend(p[0] for p in ring)
                all_y.extend(p[1] for p in ring)
            if all_x:
                return float(np.mean(all_x)), float(np.mean(all_y))
    except Exception:
        pass
    return None, None


def _bus_line_kv_from_name(bname: str) -> float:
    bl = bname.lower().strip()
    if bl in ("sourcebus", "source_bus", "source"):
        return 275.0
    if bl.startswith("bus132_"):
        return 132.0
    if bl.startswith("zonesub_"):
        return 22.0
    if bl.endswith("_lv"):
        return 0.38
    if bl.startswith("f") and "_n" in bl:
        return 22.0
    return 0.0


def load_building_coords(geojson_path):
    if not os.path.exists(geojson_path):
        return None
    with open(geojson_path, "r", encoding="utf-8") as f:
        gj = json.load(f)
    features = gj.get("features", [])
    if not features:
        return None

    sample_props = features[0].get("properties", {}) or {}
    id_key = None
    for cand in ("Building_ID_建筑ID", "Building_ID", "building_id",
                 "BUILDING_ID", "Bldg_ID", "BuildingId", "OBJECTID"):
        if cand in sample_props:
            id_key = cand; break
    if id_key is None:
        for k in sample_props.keys():
            if "id" in k.lower():
                id_key = k; break
    if id_key is None:
        return None

    rows = []
    for feat in features:
        props = feat.get("properties", {}) or {}
        geom = feat.get("geometry")
        if not geom:
            continue
        bid = props.get(id_key)
        if bid is None:
            continue
        lon, lat = _geom_centroid(geom)
        if lon is None:
            continue
        rows.append({"building_id": str(bid).strip(), "x": lon, "y": lat})

    if not rows:
        return None
    out = pd.DataFrame(rows).drop_duplicates("building_id").set_index("building_id")
    crs = _detect_crs(out["x"].values, out["y"].values)
    return _to_wgs84(out, crs)


def load_ev_coords(ev_json):
    if not os.path.exists(ev_json):
        return None
    with open(ev_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    rows = []
    for item in data["data"]["geoLocationResult"]:
        try:
            rows.append({
                "station_id": str(item["itemId"]),
                "x": float(item["longitude"]),
                "y": float(item["latitude"]),
            })
        except (KeyError, ValueError, TypeError):
            continue
    if not rows:
        return None
    out = pd.DataFrame(rows).drop_duplicates("station_id").set_index("station_id")
    crs = _detect_crs(out["x"].values, out["y"].values)
    return _to_wgs84(out, crs)


TREE_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (1, 5), (5, 6),
              (2, 7), (7, 8), (8, 9)]


# ============================================================
# 构网（保持原逻辑）
# ============================================================
def build_circuit(cfg):
    dss.Text.Command("Clear")
    dss.Text.Command("New Circuit.HKGrid basekv=275 pu=1.0")
    dss.Text.Command("Edit Vsource.source R1=1e-6 X1=1e-6 R0=1e-6 X0=1e-6")
    dss.Text.Command("Set VoltageBases=[275, 132, 22, 11, 0.38]")
    dss.Text.Command("CalcVoltageBases")
    dss.Text.Command("Set MaxIterations=200")
    dss.Text.Command("Set MaxControlIter=100")
    dss.Text.Command("Set Tolerance=0.0001")

    dss.Text.Command(
        f"New Linecode.Cable22kV "
        f"R1={cfg['cable_r_ohm_per_km']} X1={cfg['cable_x_ohm_per_km']} "
        f"R0=0.3 X0=0.3 C1=200 C0=100 "
        f"units=km normamps={cfg['cable_max_i_ka']*1000} "
        f"emergamps={cfg['cable_max_i_ka']*1000}"
    )

    zone_tx_kva = {}; dist_tx_kva = {}
    super_tx_kva = float(cfg.get("super_tx_mva", 365.0)) * 1000.0

    for zi in range(cfg["n_zone_sub"]):
        bus132 = f"Bus132_{zi}"
        dss.Text.Command(
            f"New Transformer.SuperTx_{zi} phases=3 windings=2 "
            f"buses=[SourceBus {bus132}] conns=[delta wye] "
            f"kVs=[275 132] kvas=[{super_tx_kva} {super_tx_kva}] "
            f"%Rs=[0.3 0.3] xhl=12"
        )

    for zi in range(cfg["n_zone_sub"]):
        bus132 = f"Bus132_{zi}"; bus22 = f"ZoneSub_{zi}_22"
        for ti in range(cfg["n_zone_tx_per_sub"]):
            name = f"ZoneTx_{zi}_{ti}"
            sn_kva = cfg["zone_tx_mva"] * 1000.0
            dss.Text.Command(
                f"New Transformer.{name} phases=3 windings=2 "
                f"buses=[{bus132} {bus22}] conns=[delta wye] "
                f"kVs=[132 {cfg['zone_hv_kv']}] kvas=[{sn_kva} {sn_kva}] "
                f"%Rs=[0.4 0.4] xhl=12"
            )
            zone_tx_kva[name] = sn_kva

    feeder_records = []
    for zi in range(cfg["n_zone_sub"]):
        bus22 = f"ZoneSub_{zi}_22"
        for fi in range(cfg["n_feeders_per_zone"]):
            tx_idx = fi % cfg["n_zone_tx_per_sub"]; root_bus = bus22
            n_nodes = cfg["n_nodes_per_feeder"]; line_of_node = {}

            first_mv = f"F{zi}_{fi}_N0"; root_line = f"Line_{zi}_{fi}_root"
            dss.Text.Command(
                f"New Line.{root_line} phases=3 Bus1={root_bus} Bus2={first_mv} "
                f"Linecode=Cable22kV Length={cfg['span_km']} units=km"
            )
            line_of_node[0] = root_line

            for (p, c) in TREE_EDGES:
                if c >= n_nodes or p >= n_nodes:
                    continue
                p_bus = f"F{zi}_{fi}_N{p}"; c_bus = f"F{zi}_{fi}_N{c}"
                lname = f"Line_{zi}_{fi}_e{p}_{c}"
                dss.Text.Command(
                    f"New Line.{lname} phases=3 Bus1={p_bus} Bus2={c_bus} "
                    f"Linecode=Cable22kV Length={cfg['span_km']} units=km"
                )
                line_of_node[c] = lname

            for ni in range(n_nodes):
                mv_bus = f"F{zi}_{fi}_N{ni}"; lv_bus = f"F{zi}_{fi}_N{ni}_LV"
                dist_name = f"DistTx_{zi}_{fi}_{ni}"
                sn_kva = cfg["dist_tx_mva"] * 1000.0
                dss.Text.Command(
                    f"New Transformer.{dist_name} phases=3 windings=2 "
                    f"buses=[{mv_bus} {lv_bus}] conns=[delta wye] "
                    f"kVs=[{cfg['zone_hv_kv']} {cfg['dist_lv_kv']}] "
                    f"kvas=[{sn_kva} {sn_kva}] %Rs=[1.0 1.0] xhl=4"
                )
                dist_tx_kva[dist_name] = sn_kva

                load_name = f"Load_{zi}_{fi}_{ni}"
                dss.Text.Command(
                    f"New Load.{load_name} phases=3 Bus1={lv_bus} "
                    f"kV={cfg['dist_lv_kv']} kW=0.01 kvar=0.01 model=1"
                )
                feeder_records.append({
                    "zone": zi, "feeder": fi, "node": ni,
                    "mv_bus": mv_bus, "lv_bus": lv_bus,
                    "load_name": load_name,
                    "line_name": line_of_node.get(ni, ""),
                    "dist_tx_name": dist_name,
                    "zone_tx_name": f"ZoneTx_{zi}_{tx_idx}",
                })

    dss.Text.Command("Set mode=snapshot number=1")
    log("OpenDSS 电路构建完成（含 132 kV 层）：")
    log(f"  线路: {len(dss.Lines.AllNames())}, "
        f"变压器: {len(dss.Transformers.AllNames())}, "
        f"负荷: {len(dss.Loads.AllNames())}")
    return feeder_records, zone_tx_kva, dist_tx_kva


# ============================================================
# 节点坐标生成（保持原样）
# ============================================================
def _density_node_placement(pts: np.ndarray, weights: np.ndarray,
                            n_node: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pts = np.asarray(pts, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    mask = np.isfinite(pts).all(axis=1) & np.isfinite(weights) & (weights > 0)
    pts = pts[mask]; weights = weights[mask]; n_pts = pts.shape[0]

    if n_pts == 0:
        return rng.uniform(0, 1, size=(n_node, 2))
    if n_pts <= n_node:
        reps = int(np.ceil(n_node / n_pts))
        return np.tile(pts, (reps, 1))[:n_node].astype(np.float64)

    xmin, ymin = pts.min(axis=0); xmax, ymax = pts.max(axis=0)
    w = float(xmax - xmin); h = float(ymax - ymin)
    if w <= 0 or h <= 0:
        return np.tile(pts.mean(axis=0), (n_node, 1))

    n_cells_target = max(50, int(np.sqrt(n_pts / 20.0)))
    nx = min(max(1, int(round(n_cells_target * np.sqrt(w / h)))), 512)
    ny = min(max(1, int(round(n_cells_target * np.sqrt(h / w)))), 512)

    ix = np.clip(((pts[:, 0] - xmin) / w * nx).astype(np.int32), 0, nx - 1)
    iy = np.clip(((pts[:, 1] - ymin) / h * ny).astype(np.int32), 0, ny - 1)
    cell_id = ix.astype(np.int64) * ny + iy.astype(np.int64)
    n_cells_total = nx * ny

    cell_weight = np.bincount(cell_id, weights=weights, minlength=n_cells_total)
    occupied = np.where(cell_weight > 0)[0]
    if len(occupied) == 0:
        return rng.uniform([xmin, ymin], [xmax, ymax], size=(n_node, 2))

    cw = cell_weight[occupied].astype(np.float64); cw /= cw.sum()
    raw = cw * n_node; alloc = np.floor(raw).astype(np.int64)
    deficit = n_node - int(alloc.sum())
    if deficit > 0:
        remainders = raw - alloc
        top = np.argsort(-remainders)[:deficit]
        alloc[top] += 1

    order = np.argsort(cell_id, kind="stable")
    sorted_cell = cell_id[order]
    left = np.searchsorted(sorted_cell, occupied, side="left")
    right = np.searchsorted(sorted_cell, occupied, side="right")

    chosen = []
    for k_idx, cid in enumerate(occupied):
        n_a = int(alloc[k_idx])
        if n_a <= 0:
            continue
        s, e = int(left[k_idx]), int(right[k_idx]); pool = order[s:e]
        if len(pool) <= n_a:
            chosen.append(pool)
        else:
            local_w = weights[pool]
            if local_w.sum() <= 0:
                pick = rng.choice(len(pool), n_a, replace=False)
            else:
                p = local_w / local_w.sum()
                pick = rng.choice(len(pool), n_a, replace=False, p=p)
            chosen.append(pool[pick])

    if not chosen:
        chosen_idx = rng.choice(n_pts, n_node, replace=False)
    else:
        chosen_idx = np.concatenate(chosen)

    if len(chosen_idx) < n_node:
        extra = rng.choice(n_pts, n_node - len(chosen_idx), replace=False)
        chosen_idx = np.concatenate([chosen_idx, extra])
    elif len(chosen_idx) > n_node:
        chosen_idx = rng.choice(chosen_idx, n_node, replace=False)

    node_xy = pts[chosen_idx].astype(np.float64)
    node_xy += rng.normal(0.0, 1e-5, size=node_xy.shape)
    return node_xy


# ============================================================
# 配变容量调整（保持原样）
# ============================================================
def resize_dist_tx_adaptively(feeder_records, node_p_mw, dist_tx_kva, cfg):
    pf = cfg["power_factor"]
    node_peak_mw = node_p_mw.max(axis=0)
    node_peak_mva = node_peak_mw / pf
    n_changed = 0; n_up = 0; n_down = 0
    for i, rec in enumerate(feeder_records):
        name = rec["dist_tx_name"]
        old_kva = dist_tx_kva.get(name, cfg["dist_tx_mva"] * 1000.0)
        new_mva = _choose_tx_capacity_mva(float(node_peak_mva[i]))
        new_kva = new_mva * 1000.0
        if abs(new_kva - old_kva) > 1e-6:
            dss.Text.Command(f"Edit Transformer.{name} kvas=[{new_kva} {new_kva}]")
            dist_tx_kva[name] = new_kva
            n_changed += 1
            if new_kva > old_kva:
                n_up += 1
            else:
                n_down += 1
    log(f"  自适应配变容量：调整 {n_changed}/{len(feeder_records)} 台"
        f"（升容 {n_up}，降容 {n_down}）")
    vals = list(dist_tx_kva.values())
    log(f"  调整后容量范围：{min(vals)/1000:.2f} ~ {max(vals)/1000:.2f} MVA")
    return dist_tx_kva


def apply_dist_tx_capacity(feeder_records, dist_tx_kva, cfg):
    applied = {}
    for rec in feeder_records:
        name = rec["dist_tx_name"]
        kva = float(dist_tx_kva.get(name, cfg["dist_tx_mva"] * 1000.0))
        dss.Text.Command(f"Edit Transformer.{name} kvas=[{kva} {kva}]")
        applied[name] = kva
    vals = list(applied.values())
    log(f"  应用固定配变容量：{len(applied)} 台，"
        f"范围 {min(vals)/1000:.2f} ~ {max(vals)/1000:.2f} MVA")
    return applied


# ============================================================
# ★ 核心改动：容量感知的负荷分配
# ============================================================
def allocate_loads_capacity_aware(
    bldg_wide: pd.DataFrame,
    ev_wide: pd.DataFrame,
    feeder_records,
    cfg: dict,
    bldg_coords: pd.DataFrame = None,
    ev_coords: pd.DataFrame = None,
    node_capacity_mw: float = None,
):
    """
    容量感知分配 + 超大建筑虚拟拆分。

    对每栋建筑：
      - 峰值 <= 节点容量：1 片
      - 峰值 >  节点容量：拆成 ceil(peak/capacity) 片，每片 = peak/n_pieces
    每片按「峰值降序、就近降级」挂到节点，权重 = 1/n_pieces。
    总量守恒：Σ(片负荷 × 权重) = 原始建筑负荷。

    返回:
        node_p_mw, node_q_mvar, node_xy,
        bldg_assign_df (building_id, node, weight),
        ev_assign_df   (station_id, node, weight),
        oversize_df    (building_id, peak_kw, n_pieces)
    """
    n_node = len(feeder_records)
    bldg_ids = bldg_wide.columns.astype(str).tolist()
    ev_ids = ev_wide.columns.astype(str).tolist()
    rng = np.random.default_rng(cfg["seed"])

    if node_capacity_mw is None:
        node_capacity_mw = cfg.get("node_capacity_mw")
    if node_capacity_mw is None:
        node_capacity_mw = cfg["dist_tx_mva"] * cfg["power_factor"]
    node_capacity_kw = float(node_capacity_mw) * 1000.0

    bldg_peak_kw = np.asarray(bldg_wide.values.max(axis=0), dtype=float)
    ev_peak_kw = np.asarray(ev_wide.values.max(axis=0), dtype=float)

    # --- 节点坐标 ---
    pts_for_node = []; weights_for_node = []
    if bldg_coords is not None:
        bc = bldg_coords.reindex(bldg_ids)[["x", "y"]].values
        valid = np.isfinite(bc).all(axis=1) & (bldg_peak_kw > 0)
        if valid.any():
            pts_for_node.append(bc[valid])
            weights_for_node.append(bldg_peak_kw[valid])
    if ev_coords is not None:
        ec = ev_coords.reindex(ev_ids)[["x", "y"]].values
        ev_valid = np.isfinite(ec).all(axis=1) & (ev_peak_kw > 0)
        if ev_valid.any():
            pts_for_node.append(ec[ev_valid])
            weights_for_node.append(np.maximum(ev_peak_kw[ev_valid], 1e-3))

    if not pts_for_node:
        log("⚠️ 无有效坐标点，节点坐标随机生成")
        node_xy = rng.uniform(0, 1, size=(n_node, 2))
    else:
        pts_all = np.vstack(pts_for_node)
        weights_all = np.concatenate(weights_for_node)
        log(f"用于生成节点的负荷加权点数：{len(pts_all)}")
        node_xy = _density_node_placement(pts_all, weights_all, n_node, seed=cfg["seed"])

    tree = cKDTree(node_xy)
    node_usage = np.zeros(n_node, dtype=float)

    # --- 确定每栋建筑拆几片 ---
    n_pieces_arr = np.ones(len(bldg_ids), dtype=int)
    for i, p in enumerate(bldg_peak_kw):
        if p > node_capacity_kw:
            n_pieces_arr[i] = int(np.ceil(p / node_capacity_kw))

    # 坐标
    if bldg_coords is not None:
        bc_all = bldg_coords.reindex(bldg_ids)[["x", "y"]].values
        bc_valid = np.isfinite(bc_all).all(axis=1)
    else:
        bc_all = np.full((len(bldg_ids), 2), np.nan)
        bc_valid = np.zeros(len(bldg_ids), dtype=bool)

    # 构造 piece 数组
    piece_owner_idx = []
    piece_peak = []
    piece_xy = []
    piece_has_xy = []
    for i in range(len(bldg_ids)):
        n_p = n_pieces_arr[i]
        p_piece = bldg_peak_kw[i] / n_p
        for _ in range(n_p):
            piece_owner_idx.append(i)
            piece_peak.append(p_piece)
            if bc_valid[i]:
                piece_xy.append(bc_all[i])
                piece_has_xy.append(True)
            else:
                piece_xy.append([np.nan, np.nan])
                piece_has_xy.append(False)

    piece_owner_idx = np.array(piece_owner_idx, dtype=int)
    piece_peak = np.array(piece_peak, dtype=float)
    piece_xy = np.array(piece_xy, dtype=float)
    piece_has_xy = np.array(piece_has_xy, dtype=bool)

    oversize_rows = []
    for i, bid in enumerate(bldg_ids):
        if n_pieces_arr[i] > 1:
            oversize_rows.append({
                "building_id": bid,
                "peak_kw": float(bldg_peak_kw[i]),
                "n_pieces": int(n_pieces_arr[i]),
            })

    def _pick_node(xy, p_kw, has_coord):
        nonlocal node_usage
        if p_kw <= 0:
            return int(rng.integers(0, n_node))
        if not has_coord:
            w = 1.0 / (node_usage + 1.0)
            w = w / w.sum()
            return int(rng.choice(n_node, p=w))
        for k_use in (30, 200, n_node):
            k = min(k_use, n_node)
            _, nn = tree.query(xy, k=k)
            nn = np.atleast_1d(nn)
            for j in range(len(nn)):
                node = int(nn[j])
                if node_usage[node] + p_kw <= node_capacity_kw + 1e-6:
                    return node
        # 兜底：剩余容量最大
        _, nn = tree.query(xy, k=n_node)
        nn = np.atleast_1d(nn)
        best = int(nn[0]); best_usage = node_usage[best]
        for j in range(len(nn)):
            node = int(nn[j])
            if node_usage[node] < best_usage:
                best_usage = node_usage[node]
                best = node
                if node_usage[node] + p_kw <= node_capacity_kw + 1e-6:
                    return node
        return best

    # 降序分配建筑片
    order_b = np.argsort(-piece_peak)
    piece_node = np.zeros(len(piece_peak), dtype=int)
    for idx in order_b:
        node = _pick_node(
            piece_xy[idx] if piece_has_xy[idx] else None,
            float(piece_peak[idx]),
            bool(piece_has_xy[idx]),
        )
        piece_node[idx] = node
        node_usage[node] += piece_peak[idx]

    log(f"  建筑总片数：{len(piece_peak)}（原始 {len(bldg_ids)} 栋，"
        f"{len(oversize_rows)} 栋超容拆分）")

    # EV 分配
    if ev_coords is not None:
        ec_all = ev_coords.reindex(ev_ids)[["x", "y"]].values
        ec_valid = np.isfinite(ec_all).all(axis=1)
    else:
        ec_all = np.full((len(ev_ids), 2), np.nan)
        ec_valid = np.zeros(len(ev_ids), dtype=bool)

    ev_node = np.zeros(len(ev_ids), dtype=int)
    order_e = np.argsort(-ev_peak_kw)
    for idx in order_e:
        node = _pick_node(
            ec_all[idx] if ec_valid[idx] else None,
            float(ev_peak_kw[idx]),
            bool(ec_valid[idx]),
        )
        ev_node[idx] = node
        node_usage[node] += ev_peak_kw[idx]
    log(f"  EV 分配到 {len(np.unique(ev_node))} 个节点")

    # 聚合
    b_arr = bldg_wide.values.astype(float)
    e_arr = ev_wide.values.astype(float)
    n_ts = b_arr.shape[0]

    piece_weight = 1.0 / n_pieces_arr[piece_owner_idx]
    b_piece_vals = b_arr[:, piece_owner_idx] * piece_weight[None, :]

    node_p_kw = np.zeros((n_ts, n_node))
    for t in range(n_ts):
        node_p_kw[t] += np.bincount(piece_node, weights=b_piece_vals[t],
                                    minlength=n_node)
        node_p_kw[t] += np.bincount(ev_node, weights=e_arr[t], minlength=n_node)
    node_p_mw = node_p_kw / 1000.0

    node_peak = node_p_mw.max(axis=0)
    n_over = int((node_peak > node_capacity_mw * 1.01).sum())
    log(f"  节点峰值范围：{node_peak.min():.3f} ~ {node_peak.max():.3f} MW"
        f"（容量上限 {node_capacity_mw:.3f} MW）")
    log(f"  节点峰值超容量 1% 的数量：{n_over}")
    if n_over > 0:
        idx_over = np.argsort(-node_peak)[:min(10, n_node)]
        log(f"  Top10 过载节点：{[(int(i), float(node_peak[i])) for i in idx_over]}")

    bldg_assign_df = pd.DataFrame({
        "building_id": np.array(bldg_ids)[piece_owner_idx],
        "node": piece_node,
        "weight": piece_weight,
    })
    ev_assign_df = pd.DataFrame({
        "station_id": np.array(ev_ids),
        "node": ev_node,
        "weight": 1.0,
    })
    oversize_df = pd.DataFrame(oversize_rows)

    tan_phi = np.tan(np.arccos(cfg["power_factor"]))
    node_q_mvar = node_p_mw * tan_phi

    log(f"  峰值总负荷   : {node_p_mw.sum(axis=1).max():.2f} MW")
    log(f"  平均总负荷   : {node_p_mw.sum(axis=1).mean():.2f} MW")
    return (node_p_mw, node_q_mvar, node_xy,
            bldg_assign_df, ev_assign_df, oversize_df)
# ============================================================
# 时序潮流（保持原样）
# ============================================================
def solve_timeseries(feeder_records, node_p_mw, node_q_mvar,
                     zone_tx_kva, dist_tx_kva):
    n_ts, n_node = node_p_mw.shape
    load_names = [rec["load_name"] for rec in feeder_records]
    line_names = list(dss.Lines.AllNames())
    trafo_names = list(dss.Transformers.AllNames())

    zone_tx_kva_lower = {k.lower(): v for k, v in zone_tx_kva.items()}
    dist_tx_kva_lower = {k.lower(): v for k, v in dist_tx_kva.items()}

    vm = None; bus_names = []; n_bus = 0
    line_load  = np.full((n_ts, len(line_names)), np.nan)
    trafo_load = np.full((n_ts, len(trafo_names)), np.nan)
    p_loss     = np.full((n_ts, 2), np.nan)
    converged = np.zeros(n_ts, dtype=bool)
    solver_retries = np.zeros(n_ts, dtype=int)

    for t in range(n_ts):
        for i, name in enumerate(load_names):
            dss.Loads.Name(name)
            dss.Loads.kW(max(0.0, float(node_p_mw[t, i] * 1000.0)))
            dss.Loads.kvar(max(0.0, float(node_q_mvar[t, i] * 1000.0)))

        dss.Text.Command("Set MaxIterations=200")
        dss.Text.Command("Set Tolerance=0.0001")
        dss.Text.Command("Solve")
        ok = bool(dss.Solution.Converged())
        if not ok:
            dss.Text.Command("Set MaxIterations=500")
            dss.Text.Command("Set Tolerance=0.001")
            dss.Text.Command("Solve")
            ok = bool(dss.Solution.Converged())
            solver_retries[t] = 1
        if not ok:
            continue

        converged[t] = True
        if vm is None:
            bus_names = list(dss.Circuit.AllBusNames())
            n_bus = len(bus_names)
            vm = np.full((n_ts, n_bus), np.nan)

        if n_bus > 0:
            SQRT3 = float(np.sqrt(3.0))
            for i, bname in enumerate(bus_names):
                line_kv = _bus_line_kv_from_name(bname)
                if line_kv <= 0:
                    continue
                try:
                    dss.Circuit.SetActiveBus(bname)
                    vmag = dss.Bus.VMagAngle()
                    if not vmag:
                        continue
                    vbase_phase = line_kv * 1000.0 / SQRT3
                    mags_pu = [vmag[k] / vbase_phase
                               for k in range(0, len(vmag), 2)]
                    valid = [m for m in mags_pu if 0.3 < m < 1.5]
                    if valid:
                        vm[t, i] = max(valid)
                except Exception:
                    pass

        for idx, lname in enumerate(line_names):
            try:
                dss.Circuit.SetActiveElement(f"Line.{lname}")
                amps = dss.CktElement.CurrentsMagAng()
                dss.Lines.Name(lname)
                norm = dss.Lines.NormAmps() or 1.0
                if amps:
                    mags = amps[0::2]
                    max_I = max(mags) if mags else 0.0
                    line_load[t, idx] = max_I / norm * 100.0
            except Exception:
                pass

        for idx, tname in enumerate(trafo_names):
            kva = (zone_tx_kva_lower.get(tname.lower(), 0)
                   or dist_tx_kva_lower.get(tname.lower(), 0))
            if kva <= 0:
                continue
            try:
                dss.Circuit.SetActiveElement(f"Transformer.{tname}")
                powers = dss.CktElement.Powers()
                if not powers:
                    continue
                max_abs = max(abs(v) for v in powers) if powers else 0.0
                scale = 1.0 / 1000.0 if max_abs > 1e5 else 1.0
                if len(powers) >= 16:
                    p1 = (powers[0] + powers[2] + powers[4]) * scale
                    q1 = (powers[1] + powers[3] + powers[5]) * scale
                    p2 = (powers[8] + powers[10] + powers[12]) * scale
                    q2 = (powers[9] + powers[11] + powers[13]) * scale
                    s1 = (p1*p1 + q1*q1) ** 0.5
                    s2 = (p2*p2 + q2*q2) ** 0.5
                    trafo_load[t, idx] = max(abs(s1), abs(s2)) / kva * 100.0
            except Exception:
                pass

        try:
            losses = dss.Circuit.Losses()
            p_loss[t, 0] = abs(losses[0]) / 1e6
        except Exception:
            pass

        if (t + 1) % 12 == 0:
            log(f"  完成 {t+1}/{n_ts} 个时步")

    if vm is None:
        vm = np.full((n_ts, 0), np.nan)
    return (vm, line_load, trafo_load, p_loss, bus_names,
            line_names, trafo_names, converged, solver_retries)


# ============================================================
# 汇总（保持原样）
# ============================================================
def _safe_nanargmin(a):
    out = np.full(a.shape[0], -1, dtype=int)
    for i in range(a.shape[0]):
        if np.any(np.isfinite(a[i])):
            out[i] = int(np.nanargmin(a[i]))
    return out


def summarize_and_save(vm, line_load, trafo_load, p_loss, timestamps,
                       node_p_mw, feeder_records, cfg,
                       node_xy, bldg_assign_df, ev_assign_df, oversize_df,
                       bldg_wide, ev_wide, bldg_coords, ev_coords,
                       bus_names, converged, solver_retries,
                       trafo_names, line_names):
    vm = np.where((vm > 0.3) & (vm < 2.0), vm, np.nan)
    with np.errstate(all="ignore"):
        vm_min = np.nanmin(vm, axis=1)
        vm_max = np.nanmax(vm, axis=1)
        vm_min_bus_idx = _safe_nanargmin(vm)
        line_max = np.nanmax(line_load, axis=1)
        trafo_max = np.nanmax(trafo_load, axis=1)

    total_loss = p_loss[:, 0]
    bus_names_arr = np.array(bus_names)
    vm_min_bus = np.where(vm_min_bus_idx >= 0,
                          bus_names_arr[np.clip(vm_min_bus_idx, 0,
                                                len(bus_names_arr)-1)], "")

    pd.DataFrame({"vm_min": vm_min, "vm_max": vm_max, "vm_min_bus": vm_min_bus,
                  "converged": converged, "solver_retries": solver_retries},
                 index=timestamps).to_csv(
        os.path.join(OUT_DIR, "grid_vm_minmax_15min.csv"))
    pd.DataFrame({"line_max_loading_%": line_max, "converged": converged},
                 index=timestamps).to_csv(
        os.path.join(OUT_DIR, "grid_line_loading_max_15min.csv"))
    pd.DataFrame({"trafo_max_loading_%": trafo_max, "converged": converged},
                 index=timestamps).to_csv(
        os.path.join(OUT_DIR, "grid_trafo_loading_max_15min.csv"))

    total_load = node_p_mw.sum(axis=1)
    pd.DataFrame({
        "total_loss_mw": total_loss,
        "loss_rate_%": total_loss / np.maximum(total_load, 1e-6) * 100,
        "converged": converged,
    }, index=timestamps).to_csv(os.path.join(OUT_DIR, "grid_loss_15min.csv"))
    pd.DataFrame(node_p_mw, index=timestamps,
                 columns=[f"node_{j}" for j in range(node_p_mw.shape[1])]).to_csv(
        os.path.join(OUT_DIR, "grid_node_load_15min.csv"))

    if node_xy is not None:
        pd.DataFrame(node_xy, columns=["x", "y"]).to_csv(
            os.path.join(OUT_DIR, "grid_node_coords.csv"), index=False)
        bldg_assign_df.to_csv(os.path.join(OUT_DIR, "grid_bldg_assignment.csv"), index=False)
        ev_assign_df.to_csv(os.path.join(OUT_DIR, "grid_ev_assignment.csv"), index=False)
        if oversize_df is not None and len(oversize_df) > 0:
            oversize_df.to_csv(os.path.join(OUT_DIR, "oversize_buildings.csv"), index=False)
            log(f"  已输出超容建筑清单：{len(oversize_df)} 栋")

    def _stat(arr, reducer):
        a = arr[converged]
        if a.size == 0 or not np.any(np.isfinite(a)):
            return float("nan")
        return float(reducer(a[np.isfinite(a)]))

    summary = {
        "n_zone_sub": cfg["n_zone_sub"],
        "n_zone_tx": cfg["n_zone_sub"] * cfg["n_zone_tx_per_sub"],
        "n_feeders": cfg["n_zone_sub"] * cfg["n_feeders_per_zone"],
        "n_nodes": len(feeder_records),
        "zone_capacity_mva": (cfg["n_zone_sub"] * cfg["n_zone_tx_per_sub"]
                              * cfg["zone_tx_mva"]),
        "peak_load_mw": float(node_p_mw.sum(axis=1).max()),
        "avg_load_mw": float(node_p_mw.sum(axis=1).mean()),
        "n_timesteps": int(len(converged)),
        "n_converged": int(converged.sum()),
        "n_not_converged": int((~converged).sum()),
        "vm_min": _stat(vm, np.min), "vm_max": _stat(vm, np.max),
        "line_max_loading_%": _stat(line_load, np.max),
        "trafo_max_loading_%": _stat(trafo_load, np.max),
        "total_loss_peak_mw": _stat(p_loss[:, 0], np.max),
        "loss_rate_avg_%": _stat(
            total_loss / np.maximum(node_p_mw.sum(axis=1), 1e-6) * 100, np.mean),
    }
    with open(os.path.join(OUT_DIR, "grid_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    log("\n===== 电网指标汇总 =====")
    for k, v in summary.items():
        log(f"  {k:24s}: {v}")

    if cfg.get("save_plot", False):
        try:
            import matplotlib; matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(10, 8))
            if node_xy is not None:
                ax.scatter(node_xy[:, 0], node_xy[:, 1], s=180, c="red",
                           marker="s", label="Grid nodes", zorder=3,
                           edgecolors="black")
            if bldg_coords is not None:
                bc = bldg_coords.reindex(bldg_wide.columns.astype(str))[["x", "y"]].values
                bc = bc[np.isfinite(bc).all(axis=1)]
                if len(bc):
                    ax.scatter(bc[:, 0], bc[:, 1], s=5, c="blue",
                               alpha=0.3, label="Buildings")
            if ev_coords is not None:
                ec = ev_coords.reindex(ev_wide.columns.astype(str))[["x", "y"]].values
                ec = ec[np.isfinite(ec).all(axis=1)]
                if len(ec):
                    ax.scatter(ec[:, 0], ec[:, 1], s=40, c="green",
                               marker="^", label="EV stations")
            ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
            ax.set_title("Grid nodes vs Buildings vs EV stations (HK Electric)")
            ax.legend(); ax.set_aspect("equal")
            plt.tight_layout()
            plt.savefig(os.path.join(OUT_DIR, "grid_map.png"), dpi=150)
            plt.close()
            log("已保存散点图")
        except Exception as e:
            log(f"⚠️ 画图失败：{e}")

    return summary
def balance_node_loads(node_p_mw: np.ndarray, max_node_mw: float = 1.8) -> np.ndarray:
    """
    水填算法：将超过 max_node_mw 的节点负荷，按比例分配给未超限的节点。
    仅作为 aggregate_to_nodes 的兜底；主路径用容量感知分配，不触发此函数。
    """
    n_ts, n_node = node_p_mw.shape
    balanced = np.zeros_like(node_p_mw)
    for t in range(n_ts):
        load = node_p_mw[t, :].copy()
        for _ in range(20):
            overload = load > max_node_mw
            if not overload.any():
                break
            excess = (load[overload] - max_node_mw).sum()
            load[overload] = max_node_mw
            room = max_node_mw - load[~overload]
            if room.sum() > 0:
                alloc = excess * (room / room.sum())
                alloc = np.minimum(alloc, room)
                load[~overload] += alloc
            else:
                break
        balanced[t, :] = load
    return balanced

def main():
    t0 = time.time()
    log("=" * 60)
    log("港灯配电网仿真（OpenDSS 版，容量感知分配 + 4×60 MVA）")
    log("=" * 60)

    if not os.path.exists(BUILDING_TOTAL_CSV) or not os.path.exists(EV_TOTAL_CSV):
        raise FileNotFoundError("负荷 CSV 文件缺失！")

    bldg = pd.read_csv(BUILDING_TOTAL_CSV, index_col=0)
    ev = pd.read_csv(EV_TOTAL_CSV, index_col=0)
    bldg.columns = bldg.columns.astype(str)
    ev.columns = ev.columns.astype(str)
    log(f"读取原始负荷：建筑 {bldg.shape}，EV {ev.shape}")

    n_ts = min(len(bldg), len(ev))
    bldg = bldg.iloc[:n_ts].reset_index(drop=True)
    ev = ev.iloc[:n_ts].reset_index(drop=True)

    timestamps = pd.date_range("2024-01-01", periods=n_ts, freq="15min")
    bldg.index = timestamps; ev.index = timestamps
    log(f"对齐后：{n_ts} 个时步")

    log("\n--- 读取坐标 ---")
    bldg_coords = load_building_coords(BUILDING_GEOJSON)
    ev_coords = load_ev_coords(EV_JSON)

    log("\n--- 执行港灯供电区空间筛选 ---")
    bldg, ev, bldg_coords, ev_coords = filter_data_by_region(
        bldg, ev, bldg_coords, ev_coords)

    log("\n--- 构建 OpenDSS 电路 ---")
    feeder_records, zone_tx_kva, dist_tx_kva = build_circuit(CFG)

    log("\n--- 分配负荷（容量感知 + 超容拆分）---")
    (node_p_mw, node_q_mvar, node_xy,
    bldg_assign_df, ev_assign_df, oversize_df) = allocate_loads_capacity_aware(
        bldg, ev, feeder_records, CFG,
        bldg_coords=bldg_coords, ev_coords=ev_coords,
    )

    log("\n--- 自适应配变容量（仅用于生成 S0 基线容量，后续场景复用）---")
    dist_tx_kva = resize_dist_tx_adaptively(
        feeder_records, node_p_mw, dist_tx_kva, CFG)

    log("\n--- 时序潮流 ---")
    (vm, line_load, trafo_load, p_loss, bus_names,
     line_names, trafo_names, converged, solver_retries) = solve_timeseries(
        feeder_records, node_p_mw, node_q_mvar, zone_tx_kva, dist_tx_kva)

    log("\n--- 汇总 ---")
    summarize_and_save(
        vm, line_load, trafo_load, p_loss, timestamps, node_p_mw,
        feeder_records, CFG, node_xy, bldg_assign_df, ev_assign_df, oversize_df,
        bldg, ev, bldg_coords, ev_coords, bus_names, converged,
        solver_retries, trafo_names, line_names)
    log(f"\n完成，用时 {time.time()-t0:.1f}s，输出目录：{OUT_DIR}")


if __name__ == "__main__":
    main()