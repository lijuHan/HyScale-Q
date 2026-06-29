#!/usr/bin/env python
"""
SOTA Baseline Comparison Experiment
Compares Ours (Full Model) vs ChemCrow, MolE-RAG, Q-planner.

Usage:
  cd chem-collab
  python experiments/run_sota_comparison.py --dataset data/qm9_2k.jsonl --max_samples 100
"""
from __future__ import annotations

import argparse, json, sys, time
from datetime import datetime
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

from chem_agent.baselines import run_baseline_comparison
from chem_agent.eval_v2 import _load_jsonl, run_eval_v2
from chem_agent.orchestrator_v2 import OrchestratorV2Config


def _fmt(x, d=4):
    if x is None: return "N/A"
    try: return f"{float(x):.{d}f}"
    except: return str(x)

def _safe(d, *k, default=None):
    for kk in k:
        if isinstance(d, dict): d = d.get(kk, default)
        else: return default
    return d


def run_sota(dataset_path, properties=None, max_samples=None, simulate_only=True, output_dir="outputs/sota_comparison"):
    if properties is None: properties = ["mu","alpha","homo","lumo","gap"]
    items = _load_jsonl(_PROJECT_ROOT / dataset_path if not Path(dataset_path).is_absolute() else Path(dataset_path))
    if max_samples: items = items[:max_samples]
    print(f"Loaded {len(items)} samples")

    out = _PROJECT_ROOT / output_dir; out.mkdir(parents=True, exist_ok=True)
    all_results = {}

    # Ours
    print("\n[1/4] Ours (Full Model)"); t0 = time.perf_counter()
    cfg = OrchestratorV2Config(enable_fsm=True, enable_adaptive_routing=True, enable_bidirectional=True, enable_ds_fusion=True)
    our = run_eval_v2(items, properties=properties, config=cfg)
    our["elapsed_s"] = round(time.perf_counter()-t0,1)
    all_results["Ours (Full Model)"] = our
    print(f"Done ({our['elapsed_s']}s)")

    # Baselines
    bl = run_baseline_comparison(items, properties=properties, baseline_modes=["chemcrow","molerag","qplanner"], simulate_only=simulate_only)
    for mode, result in bl.items():
        all_results[{"chemcrow":"ChemCrow","molerag":"MolE-RAG","qplanner":"Q-planner"}[mode]] = result

    (out / "sota_results.json").write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")

    # Report
    lines = ["# SOTA Comparison\n", f"Generated: {datetime.now().isoformat()}\n"]
    lines.append("| System | Avg MAE | Hallucination | Calib Coverage | Calib Error |")
    lines.append("|---|---|---|---|---|")
    for name, r in all_results.items():
        pm = r.get("property_metrics",{})
        maes = [v["mae"] for v in pm.values() if v.get("mae") is not None]
        avg_mae = sum(maes)/len(maes) if maes else None
        hall = _safe(r,"numeric_hallucination_rate","overall_rate")
        cal = r.get("uncertainty_calibration",{})
        lines.append(f"| {name} | {_fmt(avg_mae)} | {_fmt(hall,3)} | {_fmt(cal.get('coverage'),3)} | {_fmt(cal.get('calibration_error_vs_68pct'),3)} |")
    report = "\n".join(lines)
    (out / "sota_report.md").write_text(report, encoding="utf-8")
    print(f"\n{report}\nSaved to {out}")
    return all_results


def main():
    p = argparse.ArgumentParser(description="SOTA Baseline Comparison")
    p.add_argument("--dataset", default="data/qm9_2k.jsonl")
    p.add_argument("--properties", default=None)
    p.add_argument("--max_samples", type=int, default=100)
    p.add_argument("--simulate-only", action="store_true", default=True)
    p.add_argument("--output_dir", default="outputs/sota_comparison")
    args = p.parse_args()
    props = [x.strip() for x in args.properties.split(",")] if args.properties else None
    run_sota(args.dataset, properties=props, max_samples=args.max_samples, simulate_only=args.simulate_only, output_dir=args.output_dir)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
