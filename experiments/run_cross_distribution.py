#!/usr/bin/env python
"""
Cross-Distribution Generalization Experiment
Validates adaptive routing and D-S conflict detection on metal complexes and large molecules.

Usage:
  cd chem-collab
  python experiments/run_cross_distribution.py --max_samples 50
"""
from __future__ import annotations

import argparse, json, time
from datetime import datetime
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

from chem_agent.datasets.cross_distribution import build_cross_distribution_dataset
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


def run_cross_dist(properties=None, max_samples=None, output_dir="outputs/cross_distribution"):
    if properties is None: properties = ["mu","alpha","homo","lumo","gap"]
    out = _PROJECT_ROOT / output_dir; out.mkdir(parents=True, exist_ok=True)

    # Build test datasets
    print("Building cross-distribution datasets...")
    paths = build_cross_distribution_dataset(output_dir=str(_PROJECT_ROOT / "data/cross_distribution"), properties=properties)

    cfg = OrchestratorV2Config(enable_fsm=True, enable_adaptive_routing=True, enable_bidirectional=True, enable_ds_fusion=True)
    all_results = {}

    for ds_name, ds_path in paths.items():
        if ds_name == "metadata" or not str(ds_path).endswith(".jsonl"): continue
        print(f"\n{'='*60}\nEvaluating: {ds_name}\n{'='*60}")
        items = _load_jsonl(Path(ds_path))
        if max_samples: items = items[:max_samples]
        print(f"  Samples: {len(items)}")
        t0 = time.perf_counter()
        result = run_eval_v2(items, properties=properties, config=cfg)
        result["elapsed_s"] = round(time.perf_counter()-t0,1)
        all_results[ds_name] = result
        _print_summary(result)

    (out / "cross_dist_results.json").write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")

    # Report
    lines = ["# Cross-Distribution Results\n", f"Generated: {datetime.now().isoformat()}\n"]
    lines.append("| Dataset | Samples | Avg MAE | Hallucination | DS Conflict | Knowledge Route % |")
    lines.append("|---|---|---|---|---|---|")
    for ds_name, r in all_results.items():
        pm = r.get("property_metrics",{})
        maes = [v["mae"] for v in pm.values() if v.get("mae") is not None]
        avg_mae = sum(maes)/len(maes) if maes else None
        hall = _safe(r,"numeric_hallucination_rate","overall_rate")
        conflict = _safe(r,"ds_fusion_summary","conflict_rate")
        cov = r.get("coverage_by_route",{})
        n = r.get("n_samples",0)
        kr = cov.get("knowledge_only",0)/n if n else 0
        lines.append(f"| {ds_name} | {n} | {_fmt(avg_mae)} | {_fmt(hall,3)} | {_fmt(conflict,3)} | {_fmt(kr,3)} |")
    report = "\n".join(lines)
    (out / "cross_dist_report.md").write_text(report, encoding="utf-8")
    print(f"\n{report}\nSaved to {out}")
    return all_results


def _print_summary(result):
    pm = result.get("property_metrics",{})
    maes = [v["mae"] for v in pm.values() if v.get("mae") is not None]
    print(f"  Avg MAE: {_fmt(sum(maes)/len(maes) if maes else None)}")
    print(f"  Hallucination: {_fmt(_safe(result,'numeric_hallucination_rate','overall_rate'),3)}")
    print(f"  DS Conflict: {_fmt(_safe(result,'ds_fusion_summary','conflict_rate'),3)}")


def main():
    p = argparse.ArgumentParser(description="Cross-Distribution Generalization Test")
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument("--properties", default=None)
    p.add_argument("--output_dir", default="outputs/cross_distribution")
    args = p.parse_args()
    props = [x.strip() for x in args.properties.split(",")] if args.properties else None
    run_cross_dist(properties=props, max_samples=args.max_samples, output_dir=args.output_dir)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
