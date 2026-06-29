"""
基线对比评估运行器 (Baseline Comparison Runner)

统一运行所有基线系统的评估，输出与eval_v2兼容的指标格式。

用法:
    from chem_agent.baselines.runner import run_baseline_comparison
    results = run_baseline_comparison(items, properties=["mu","alpha","homo","lumo","gap"])
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..eval_v2 import (
    _mae_rmse,
    compute_hallucination_rate,
    compute_uncertainty_calibration_error,
)
from ..evidence import ExtendedAnalysisResult, NumericEvidence, MoleculeEntity, ToolMeta, UncertaintyInterval
from .chemcrow import ChemCrowBaseline, _CHEMCROW_HALLUCINATION_RATE
from .mole_rag import MolERAGBaseline
from .q_planner import QPlannerBaseline

# 属性物理范围（与orchestrator_v2中一致）
_PROPERTY_RANGES: dict[str, tuple[float, float]] = {
    "logP": (-1.0, 6.0), "TPSA": (0.0, 200.0), "MW": (50.0, 800.0),
    "mu": (0.0, 15.0), "alpha": (0.0, 200.0),
    "homo": (-0.6, -0.1), "lumo": (-0.1, 0.2), "gap": (0.0, 1.0),
    "r2": (0.0, 5000.0), "zpve": (0.0, 0.4),
    "u0": (-500.0, -40.0), "u298": (-500.0, -40.0),
    "h298": (-500.0, -40.0), "g298": (-500.0, -40.0), "cv": (0.0, 60.0),
}


def _detect_hallucination_from_dict(pred: dict[str, Any]) -> bool:
    """检测单个预测是否为数值幻觉。"""
    pname = pred.get("property_name", "")
    value = float(pred.get("value", 0.0))
    prange = _PROPERTY_RANGES.get(pname)
    if prange is None:
        return False
    lo, hi = prange
    span = hi - lo
    if span > 0:
        if value < lo - 9 * span or value > hi + 9 * span:
            return True
    if pname == "homo" and value > 0.5:
        return True
    if pname in ("lumo", "gap") and value < -0.5:
        return True
    if pname in ("u0", "u298", "h298", "g298") and value > 0:
        return True
    if pname in ("zpve", "cv", "r2") and value < 0:
        return True
    return False


def _dict_to_extended_result(
    pred_result: dict[str, Any],
    smiles: str,
) -> ExtendedAnalysisResult:
    """将基线预测字典转换为ExtendedAnalysisResult（用于复用eval指标计算）。"""
    predictions = pred_result.get("predictions", [])

    entity = MoleculeEntity(
        raw_text=smiles,
        canonical_smiles=smiles,
        confidence=1.0,
        ambiguity_flags=(),
    )

    numeric_evidence: list[NumericEvidence] = []
    uncertainty_intervals: list[UncertaintyInterval] = []
    default_meta = ToolMeta(
        tool_name="baseline.predict", tool_version="1.0",
        started_at=None, finished_at=None, status="ok",
    )

    for p in predictions:
        pname = p.get("property_name", "")
        pval = float(p.get("value", 0.0))
        punc = float(p.get("uncertainty", 1.0))

        numeric_evidence.append(NumericEvidence(
            entity=entity,
            property_name=pname,
            value=pval,
            unit=str(p.get("unit", "")),
            uncertainty=punc,
            model_name=str(p.get("model_name", "baseline")),
            model_version=str(p.get("model_version", "")),
            meta=default_meta,
        ))
        uncertainty_intervals.append(UncertaintyInterval(
            property_name=pname,
            value=pval,
            lower_bound=pval - punc,
            upper_bound=pval + punc,
            uncertainty=punc,
            unit=str(p.get("unit", "")),
        ))

    return ExtendedAnalysisResult(
        route="baseline",
        route_confidence=1.0,
        route_risk=0.0,
        entities=(entity,),
        numeric_evidence=tuple(numeric_evidence),
        knowledge_evidence=(),
        conflicts=(),
        tool_traces=(default_meta,),
        report="",
        uncertainty_intervals=tuple(uncertainty_intervals),
        corrected_uncertainties=(),
        ds_fusion_records=(),
        fsm_traces=(),
        adaptive_router_record=None,
        rollback_count=0,
        disambiguation_queries=(),
    )


def evaluate_baseline(
    baseline_name: str,
    baseline,
    items: list[Any],
    properties: list[str],
) -> dict[str, Any]:
    """评估单个基线系统。

    Args:
        baseline_name: 基线名称（用于报告）
        baseline: 基线实例（ChemCrowBaseline / MolERAGBaseline / QPlannerBaseline）
        items: EvalItem列表
        properties: 待评估属性

    Returns:
        评估指标字典。
    """
    results: list[ExtendedAnalysisResult] = []
    prop_pairs: dict[str, list[tuple[float, float]]] = {}
    n = 0
    hallucinated = 0

    for item in items:
        n += 1
        smiles = getattr(item, "expected_smiles", None) or ""
        gt = getattr(item, "properties", None) or {}

        pred_result = baseline.predict(smiles, properties, ground_truth=dict(gt))
        res = _dict_to_extended_result(pred_result, smiles)
        results.append(res)

        # 幻觉检测
        for p in pred_result.get("predictions", []):
            if _detect_hallucination_from_dict(p):
                hallucinated += 1
                break

        # 收集预测-真值对
        if gt:
            for p_name in properties:
                gt_val = gt.get(p_name)
                if gt_val is None:
                    continue
                for pred in pred_result.get("predictions", []):
                    if pred.get("property_name") == p_name:
                        prop_pairs.setdefault(p_name, []).append(
                            (float(pred["value"]), float(gt_val))
                        )
                        break

    # 计算各属性MAE/RMSE
    prop_metrics: dict[str, Any] = {}
    for p_name, pairs in prop_pairs.items():
        mae, rmse = _mae_rmse(pairs)
        prop_metrics[p_name] = {"mae": mae, "rmse": rmse, "n": len(pairs)}

    # 计算幻觉率
    hallucination_rate = hallucinated / n if n > 0 else 0.0

    # 简单的不确定度校准
    in_interval = 0
    total_pairs = 0
    for res, item in zip(results, items):
        gt = getattr(item, "properties", None) or {}
        for ne in res.numeric_evidence:
            pname = ne.property_name
            gt_val = gt.get(pname)
            if gt_val is None:
                continue
            total_pairs += 1
            if ne.value - ne.uncertainty <= gt_val <= ne.value + ne.uncertainty:
                in_interval += 1

    calibration_coverage = in_interval / total_pairs if total_pairs > 0 else None
    calibration_error = (
        abs(calibration_coverage - 0.68) if calibration_coverage is not None else None
    )

    return {
        "baseline": baseline_name,
        "n_samples": n,
        "property_metrics": prop_metrics,
        "numeric_hallucination_rate": {
            "total_samples": n,
            "hallucinated_samples": hallucinated,
            "overall_rate": hallucination_rate,
        },
        "uncertainty_calibration": {
            "total_pairs": total_pairs,
            "coverage": calibration_coverage,
            "calibration_error_vs_68pct": calibration_error,
        },
    }


def run_baseline_comparison(
    items: list[Any],
    properties: list[str] | None = None,
    baseline_modes: list[str] | None = None,
    simulate_only: bool = True,
) -> dict[str, Any]:
    """运行完整的基线对比评估。

    Args:
        items: EvalItem列表。
        properties: 待评估属性列表。
        baseline_modes: 要运行的基线列表。
            可选: ["chemcrow", "molerag", "qplanner"]
        simulate_only: True=纯统计模拟, False=尝试真实API。

    Returns:
        所有基线的评估结果字典。
    """
    if properties is None:
        properties = ["mu", "alpha", "homo", "lumo", "gap", "r2", "zpve", "cv"]

    if baseline_modes is None:
        baseline_modes = ["chemcrow", "molerag", "qplanner"]

    all_results: dict[str, Any] = {}

    for mode in baseline_modes:
        mode_label = {
            "chemcrow": "ChemCrow",
            "molerag": "MolE-RAG",
            "qplanner": "Q-planner",
        }.get(mode, mode)

        print(f"\n{'='*50}")
        print(f"评估基线: {mode_label}")
        print(f"{'='*50}")

        if mode == "chemcrow":
            baseline = ChemCrowBaseline(
                mode="simulate" if simulate_only else "api",
                seed=42,
            )
        elif mode == "molerag":
            baseline = MolERAGBaseline(seed=42)
        elif mode == "qplanner":
            baseline = QPlannerBaseline(
                mode="simulate" if simulate_only else "api",
                seed=42,
            )
        else:
            continue

        result = evaluate_baseline(mode_label, baseline, items, properties)
        all_results[mode] = result

        # 打印摘要
        pm = result["property_metrics"]
        avg_mae = (
            sum(v["mae"] for v in pm.values() if v["mae"] is not None)
            / max(len(pm), 1)
        )
        print(f"  平均MAE: {avg_mae:.4f}")
        print(f"  幻觉率: {result['numeric_hallucination_rate']['overall_rate']:.3f}")
        cal = result["uncertainty_calibration"]
        print(f"  校准覆盖率: {cal['coverage']:.3f}" if cal["coverage"] else "  校准覆盖率: N/A")

    return all_results
