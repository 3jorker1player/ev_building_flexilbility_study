# -*- coding: utf-8 -*-
"""
run_scenarios.py
对 S0–S3 分别执行 OpenDSS 时序潮流，收集指标。

固定容量策略：
  - S0 自适应配变容量
  - S1/S2/S3 复用 S0 的容量（避免“每场景各自规划容量”污染交互项）
"""

from __future__ import annotations
import os
import json
import time
import numpy as np
import pandas as pd

from scenario_generator import generate_scenarios, OUT_DIR as SCEN_DIR
from grid_generation import (
    CFG, build_circuit, solve_timeseries,
    resize_dist_tx_adaptively, apply_dist_tx_capacity, log,
)

GRID_DIR = r"C:\DATAD\download_by\两周任务-冲！\project2.0\data\processed\grid"
OUT_DIR  = os.path.join(r"C:\DATAD\download_by\两周任务-冲！\project2.0\data\processed",
                        "scenario_results")
os.makedirs(OUT_DIR, exist_ok=True)


def run_one_scenario(name, node_p_mw, node_q_mvar, bldg_p_mw, ev_p_mw,
                     timestamps, fixed_dist_tx_kva=None, out_dir=OUT_DIR):
    os.makedirs(out_dir, exist_ok=True)
    log(f"\n{'='*50}\n场景 {name}\n{'='*50}")

    feeder_records, zone_tx_kva, dist_tx_kva = build_circuit(CFG)

    if fixed_dist_tx_kva is None:
        dist_tx_kva = resize_dist_tx_adaptively(
            feeder_records, node_p_mw, dist_tx_kva, CFG)
    else:
        dist_tx_kva = apply_dist_tx_capacity(
            feeder_records, fixed_dist_tx_kva, CFG)

    (vm, line_load, trafo_load, p_loss,
     bus_names, line_names, trafo_names,
     converged, solver_retries) = solve_timeseries(
        feeder_records, node_p_mw, node_q_mvar, zone_tx_kva, dist_tx_kva)

    lower_dist_tx = {k.lower(): v for k, v in dist_tx_kva.items()}
    lower_zone_tx = {k.lower(): v for k, v in zone_tx_kva.items()}
    t_idx, tr_idx = np.unravel_index(np.nanargmax(trafo_load), trafo_load.shape)
    trafo_name = trafo_names[tr_idx].lower()
    kva_val = lower_dist_tx.get(trafo_name, lower_zone_tx.get(trafo_name, 0))
    node_idx = next((i for i, r in enumerate(feeder_records)
                     if r["dist_tx_name"].lower() == trafo_name), -1)
    node_load = node_p_mw[t_idx, node_idx] if node_idx >= 0 else 0.0
    print(f"[诊断] 最大 trafo 过载: {trafo_names[tr_idx]} = "
          f"{trafo_load[t_idx, tr_idx]:.1f}% @ t={t_idx}, "
          f"node_p_mw={node_load:.3f} MW, kva={kva_val:.0f}")

    np.save(os.path.join(out_dir, f"{name}_vm.npy"), vm)
    np.save(os.path.join(out_dir, f"{name}_line_load.npy"), line_load)
    np.save(os.path.join(out_dir, f"{name}_trafo_load.npy"), trafo_load)
    np.save(os.path.join(out_dir, f"{name}_p_loss.npy"), p_loss)
    np.save(os.path.join(out_dir, f"{name}_node_p_mw.npy"), node_p_mw)
    np.save(os.path.join(out_dir, f"{name}_node_q_mvar.npy"), node_q_mvar)
    np.save(os.path.join(out_dir, f"{name}_bldg_p_mw.npy"), bldg_p_mw)
    np.save(os.path.join(out_dir, f"{name}_ev_p_mw.npy"), ev_p_mw)

    meta = {
        "scenario": name,
        "n_timesteps": len(timestamps),
        "n_converged": int(converged.sum()),
        "n_not_converged": int((~converged).sum()),
        "bus_names": bus_names,
        "line_names": line_names,
        "trafo_names": trafo_names,
        "converged": converged.tolist(),
        "solver_retries": solver_retries.tolist(),
    }
    with open(os.path.join(out_dir, f"{name}_meta.json"), "w",
              encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    log(f"场景 {name} 完成：收敛 {converged.sum()}/{len(converged)}")
    return {
        "name": name, "converged": converged, "vm": vm,
        "line_load": line_load, "trafo_load": trafo_load,
        "p_loss": p_loss, "node_p_mw": node_p_mw,
        "timestamps": timestamps, "dist_tx_kva": dist_tx_kva,
    }
