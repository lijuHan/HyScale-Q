#!/usr/bin/env python
"""
D-S Conflict Injection Experiment
Verifies D-S evidence theory conflict detection under adversarial knowledge injection.

Usage:
  cd chem-collab
  python experiments/run_ds_conflict.py --dataset data/qm9_2k.jsonl --max_samples 100 --perturb_rates 0,0.1,0.3,0.5
"""
from __future__ import annotations

import argparse, json
from datetime import datetime
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

from chem_agent.ds_conflict_test import run_conflict_experiment
from chem_agent.eval_v2 import _load_jsonl


def _fmt(x, d=4):
    if x is None: return "N/A"
    try: return f"{float(x):.{d}f}"
    except: return str(x)


def run_ds_conflict(dataset_path, properties=None, max_samples=None, perturb_rates=None, output_dir="outputs/ds_conflict"):
    if perturb_rates is None: perturb_rates = [0.0, 0.1, 0.3, 0.5]
    items = _load_jsonl(_PROJECT_ROOT / dataset_path if not Path(dataset_path).is_absolute() else Path(dataset_path))
    if max_samples: items = items[:max_samples]
    print(f"Loaded {len(items)} samples, perturb rates: {[f'{r*100:.0f}%' for r in perturb_rates]}")

    all_results = run_conflict_experiment(items=items, perturb_rates=perturb_rates, properties=properties, output_dir=str(_PROJECT_ROOT / output_dir))

    # Report
    out = _PROJECT_ROOT / output_dir; out.mkdir(parents=True, exist_ok=True)
    lines = ["# D-S Conflict Experiment\n", f"Generated: {datetime.now().isoformat()}\n"]
    lines.append("| Perturb Rate | Samples | Total Fusions | High% | Partial% | Conflict% | Avg K | Median K | Max K | Avg Belief |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for rk in sorted(all_results.keys()):
        r = all_results[rk]; ds = r.get("ds_fusion_summary",{})
        lines.append(f"| {r['perturbation_rate']*100:.0f}% | {r.get('n_samples','N/A')} | {ds.get('total_fusions','N/A')} | {_fmt(ds.get('high_consistency_rate'),3)} | {_fmt(ds.get('partial_rate'),3)} | {_fmt(ds.get('conflict_rate'),3)} | {_fmt(ds.get('avg_K'))} | {_fmt(ds.get('median_K'))} | {_fmt(ds.get('max_K'))} | {_fmt(ds.get('avg_fused_belief'),3)} |")
    report = "\n".join(lines)
    (out / "ds_conflict_report.md").write_text(report, encoding="utf-8")
    print(f"\n{report}\nSaved to {out}")
    return all_results


def main():
    p = argparse.ArgumentParser(description="D-S Conflict Injection Experiment")
    p.add_argument("--dataset", default="data/qm9_2k.jsonl")
    p.add_argument("--properties", default=None)
    p.add_argument("--max_samples", type=int, default=100)
    p.add_argument("--perturb_rates", default="0,0.1,0.3,0.5")
    p.add_argument("--output_dir", default="outputs/ds_conflict")
    args = p.parse_args()
    props = [x.strip() for x in args.properties.split(",")] if args.properties else None
    rates = [float(x.strip()) for x in args.perturb_rates.split(",")]
    run_ds_conflict(args.dataset, properties=props, max_samples=args.max_samples, perturb_rates=rates, output_dir=args.output_dir)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
