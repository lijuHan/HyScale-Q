#!/usr/bin/env python
"""
消融实验执行脚本 (Ablation Experiment Runner)
一键执行所有消融实验模式并输出对比结果表格。

运行模式：
  full_model:         完整架构（FSM + 自适应路由 + 双向修正 + D-S 融合）
  no_state_machine:   关闭 FSM 回滚
  no_ds_fusion:       关闭 D-S 融合
  no_bidirectional:   关闭双向不确定度修正
  no_adaptive:        关闭自适应路由，使用静态阈值
  baseline_v1:        基线（v1 架构，所有新模块关闭）

用法：
  cd chem-collab
  python experiments/run_ablation.py --dataset data/qm9_2k_noisy.jsonl --max_samples 200
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from chem_agent.eval_v2 import _load_jsonl, run_eval_v2
from chem_agent.orchestrator_v2 import OrchestratorV2Config

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

ABLATION_MODES = {
    "full_model": {
        "label": "Full Model",
        "config": OrchestratorV2Config(
            enable_fsm=True, enable_adaptive_routing=True,
            enable_bidirectional=True, enable_ds_fusion=True,
        ),
    },
    "no_state_machine": {
        "label": "-FSM Rollback",
        "config": OrchestratorV2Config(
            enable_fsm=False, enable_adaptive_routing=True,
            enable_bidirectional=True, enable_ds_fusion=True,
        ),
    },
    "no_adaptive": {
        "label": "-Adaptive Routing",
        "config": OrchestratorV2Config(
            enable_fsm=True, enable_adaptive_routing=False,
            enable_bidirectional=True, enable_ds_fusion=True,
        ),
    },
    "no_ds_fusion": {
        "label": "-D-S Fusion",
        "config": OrchestratorV2Config(
            enable_fsm=True, enable_adaptive_routing=True,
            enable_bidirectional=True, enable_ds_fusion=False,
        ),
    },
    "no_bidirectional": {
        "label": "-Bidirectional Correction",
        "config": OrchestratorV2Config(
            enable_fsm=True, enable_adaptive_routing=True,
            enable_bidirectional=False, enable_ds_fusion=True,
        ),
    },
    "baseline_v1": {
        "label": "Baseline (v1)",
        "config": OrchestratorV2Config(
            enable_fsm=False, enable_adaptive_routing=False,
            enable_bidirectional=False, enable_ds_fusion=False,
        ),
    },
}


def _safe_get(d: dict, *keys: str, default: Any = None) -> Any:
    for k in keys:
        if isinstance(d, dict): d = d.get(k, default)
        else: return default
    return d


def _fmt(x: Any, digits: int = 4) -> str:
    if x is None: return "N/A"
    try: return f"{float(x):.{digits}f}"
    except (ValueError, TypeError): return str(x)


def _format_comparison_table(all_results: dict[str, dict[str, Any]]) -> str:
    lines = ["# Ablation Experiment Results\n", f"Generated: {datetime.now().isoformat()}\n"]
    lines.append("## Core Prediction Metrics\n")
    header = ["Mode","MAE(mu)","RMSE(mu)","MAE(alpha)","RMSE(alpha)","Coverage","SMILES Acc"]
    lines.append("| "+" | ".join(header)+" |")
    lines.append("|"+"|".join(["---"]*len(header))+"|")
    for mode_key in ABLATION_MODES:
        r = all_results.get(mode_key)
        if r is None: continue
        pm = r.get("property_metrics", {})
        row = [ABLATION_MODES[mode_key]["label"],
               _fmt(_safe_get(pm,"mu","mae")), _fmt(_safe_get(pm,"mu","rmse")),
               _fmt(_safe_get(pm,"alpha","mae")), _fmt(_safe_get(pm,"alpha","rmse")),
               _fmt(_safe_get(r,"numeric_coverage"),3), _fmt(_safe_get(r,"smiles_accuracy"),3)]
        lines.append("| "+" | ".join(row)+" |")

    lines.append("\n## Governance Metrics\n")
    h2 = ["Mode","Hallucination","Disambig Success","Rollback Rate","UCE (orig)","UCE (corr)","DS High","DS Conflict"]
    lines.append("| "+" | ".join(h2)+" |")
    lines.append("|"+"|".join(["---"]*len(h2))+"|")
    for mode_key in ABLATION_MODES:
        r = all_results.get(mode_key)
        if r is None: continue
        row = [ABLATION_MODES[mode_key]["label"],
               _fmt(_safe_get(r,"numeric_hallucination_rate","overall_rate"),3),
               _fmt(_safe_get(r,"disambiguation_success_rate","success_rate"),3),
               _fmt(_safe_get(r,"rollback_stats","rollback_rate"),3),
               _fmt(_safe_get(r,"uncertainty_calibration_error","original_calibration_error"),3),
               _fmt(_safe_get(r,"uncertainty_calibration_error","corrected_calibration_error"),3),
               _fmt(_safe_get(r,"ds_fusion_summary","high_consistency_rate"),3),
               _fmt(_safe_get(r,"ds_fusion_summary","conflict_rate"),3)]
        lines.append("| "+" | ".join(row)+" |")
    return "\n".join(lines)


def run_ablation(
    dataset_path: str,
    properties: list[str] | None = None,
    max_samples: int | None = None,
    output_dir: str = "outputs/ablation",
    modes: list[str] | None = None,
) -> dict[str, Any]:
    dataset_path = _PROJECT_ROOT / dataset_path if not Path(dataset_path).is_absolute() else Path(dataset_path)
    items = _load_jsonl(dataset_path)
    if max_samples: items = items[:max_samples]
    print(f"Loaded {len(items)} samples (perturbed: {sum(1 for it in items if getattr(it,'is_perturbed',False))})")

    run_modes = [m for m in (modes or ABLATION_MODES) if m in ABLATION_MODES]
    all_results: dict[str, dict[str, Any]] = {}
    out = _PROJECT_ROOT / output_dir
    out.mkdir(parents=True, exist_ok=True)

    for mk in run_modes:
        mi = ABLATION_MODES[mk]
        print(f"\n{'='*60}\n{mk} ({mi['label']})\n{'='*60}")
        t0 = time.perf_counter()
        summary = run_eval_v2(items, properties=properties, config=mi["config"])
        summary["mode"] = mk; summary["label"] = mi["label"]
        summary["elapsed_s"] = round(time.perf_counter()-t0, 1)
        all_results[mk] = summary
        print(f"Done ({summary['elapsed_s']}s)")
        (out / f"result_{mk}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    (out / "all_results.json").write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
    table = _format_comparison_table(all_results)
    (out / "comparison_table.md").write_text(table, encoding="utf-8")
    print(f"\nResults saved to {out}")
    print(table)
    return all_results


def main():
    parser = argparse.ArgumentParser(description="Ablation Experiment Runner")
    parser.add_argument("--dataset", default="data/qm9_2k.jsonl")
    parser.add_argument("--properties", default=None, help="Comma-separated property names")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--output_dir", default="outputs/ablation")
    parser.add_argument("--modes", default=None, help="Comma-separated modes")
    args = parser.parse_args()
    props = [p.strip() for p in args.properties.split(",")] if args.properties else None
    modes = [m.strip() for m in args.modes.split(",")] if args.modes else None
    run_ablation(args.dataset, properties=props, max_samples=args.max_samples, output_dir=args.output_dir, modes=modes)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
