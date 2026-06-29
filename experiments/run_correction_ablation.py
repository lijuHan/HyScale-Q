#!/usr/bin/env python
"""
Correction Mechanism Ablation Experiment
Compares None / LLM (robust parser) / Local (Ridge) / Hybrid modes.

Usage:
  cd chem-collab
  python experiments/run_correction_ablation.py --dataset data/qm9_2k_noisy.jsonl --max_samples 100
"""
from __future__ import annotations

import argparse, json, time
from datetime import datetime
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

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


CORRECTION_MODES = {
    "none": {"label": "None (Baseline)", "config": OrchestratorV2Config(enable_fsm=True, enable_adaptive_routing=True, enable_bidirectional=False, enable_ds_fusion=True)},
    "llm": {"label": "LLM (Robust Parser)", "config": OrchestratorV2Config(enable_fsm=True, enable_adaptive_routing=True, enable_bidirectional=True, enable_ds_fusion=True, correction_mode="llm")},
    "local": {"label": "Local (Ridge)", "config": OrchestratorV2Config(enable_fsm=True, enable_adaptive_routing=True, enable_bidirectional=True, enable_ds_fusion=True, correction_mode="local")},
    "hybrid": {"label": "Hybrid (LLM+Local)", "config": OrchestratorV2Config(enable_fsm=True, enable_adaptive_routing=True, enable_bidirectional=True, enable_ds_fusion=True, correction_mode="hybrid")},
}


def run_correction_ablation(dataset_path, properties=None, max_samples=None, modes=None, output_dir="outputs/correction"):
    if properties is None: properties = ["mu","alpha","homo","lumo","gap"]
    items = _load_jsonl(_PROJECT_ROOT / dataset_path if not Path(dataset_path).is_absolute() else Path(dataset_path))
    if max_samples: items = items[:max_samples]
    print(f"Loaded {len(items)} samples")

    out = _PROJECT_ROOT / output_dir; out.mkdir(parents=True, exist_ok=True)
    run_modes = [m for m in (modes or CORRECTION_MODES) if m in CORRECTION_MODES]
    all_results = {}

    for mk in run_modes:
        mi = CORRECTION_MODES[mk]
        print(f"\n{'='*60}\n{mk} ({mi['label']})\n{'='*60}")
        t0 = time.perf_counter()
        result = run_eval_v2(items, properties=properties, config=mi["config"])
        result["elapsed_s"] = round(time.perf_counter()-t0,1)
        all_results[mk] = result
        cal = result.get("uncertainty_calibration_error",{})
        print(f"  Orig Calib Error: {_fmt(cal.get('original_calibration_error'),3)}")
        print(f"  Corr Calib Error: {_fmt(cal.get('corrected_calibration_error'),3)}")
        print(f"  Done ({result['elapsed_s']}s)")

    (out / "correction_results.json").write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# Correction Ablation Results\n", f"Generated: {datetime.now().isoformat()}\n"]
    lines.append("| Mode | Orig Calib Err | Corr Calib Err | Improvement | Corr Coverage |")
    lines.append("|---|---|---|---|---|")
    for mk in run_modes:
        r = all_results[mk]
        cal = r.get("uncertainty_calibration_error",{})
        oe = cal.get("original_calibration_error")
        ce = cal.get("corrected_calibration_error")
        imp = (oe-ce)/oe*100 if oe and ce and oe>0 else None
        pm = r.get("property_metrics",{})
        tp = sum(v.get("n",0) for v in pm.values())
        cp = cal.get("corrected_total_pairs",0)
        cov = cp/tp if tp else 0
        lines.append(f"| {CORRECTION_MODES[mk]['label']} | {_fmt(oe,4)} | {_fmt(ce,4)} | {_fmt(imp,1)}% | {_fmt(cov,3)} |")
    report = "\n".join(lines)
    (out / "correction_report.md").write_text(report, encoding="utf-8")
    print(f"\n{report}\nSaved to {out}")
    return all_results


def main():
    p = argparse.ArgumentParser(description="Correction Mechanism Ablation")
    p.add_argument("--dataset", default="data/qm9_2k_noisy.jsonl")
    p.add_argument("--properties", default=None)
    p.add_argument("--max_samples", type=int, default=100)
    p.add_argument("--mode", default="all", help="none|llm|local|hybrid|all")
    p.add_argument("--output_dir", default="outputs/correction")
    args = p.parse_args()
    props = [x.strip() for x in args.properties.split(",")] if args.properties else None
    modes = None if args.mode=="all" else [args.mode]
    run_correction_ablation(args.dataset, properties=props, max_samples=args.max_samples, modes=modes, output_dir=args.output_dir)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
