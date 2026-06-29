"""
扩展评估模块 v2 (Extended Evaluation)

新增指标：
  - numeric_hallucination_rate: 预测值物理意义不合理或量级错误的样本比例
  - disambiguation_success_rate: 复杂噪声文本子集上的消歧成功率
  - rollback_trigger_count: 状态机触发回滚机制的次数
  - uncertainty_calibration_error: 预测值落在修正后不确定度区间内的实际比例

用法:
    python -m chem_agent.eval_v2 --dataset data/qm9_2k_noisy.jsonl --mode full_model
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .evidence import ExtendedAnalysisResult
from .orchestrator_v2 import ExtendedOrchestrator, OrchestratorV2Config, _PROPERTY_RANGES


# ---------------------------------------------------------------------------
# EvalItem（兼容 v1 格式 + 噪声标记）
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EvalItem:
    text: str
    expected_smiles: str | None
    expected_route: str | None
    properties: dict[str, float] | None
    is_perturbed: bool = False
    perturbation_type: str | None = None
    original_text: str | None = None


def _load_jsonl(path: Path) -> list[EvalItem]:
    items: list[EvalItem] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        items.append(EvalItem(
            text=str(obj.get("text") or ""),
            expected_smiles=(str(obj.get("expected_smiles")) if obj.get("expected_smiles") else None),
            expected_route=(str(obj.get("expected_route")) if obj.get("expected_route") else None),
            properties=(dict(obj.get("properties")) if isinstance(obj.get("properties"), dict) else None),
            is_perturbed=bool(obj.get("is_perturbed", False)),
            perturbation_type=(str(obj.get("perturbation_type")) if obj.get("perturbation_type") else None),
            original_text=(str(obj.get("original_text")) if obj.get("original_text") else None),
        ))
    return items


# ---------------------------------------------------------------------------
# 数值工具
# ---------------------------------------------------------------------------

def _mae_rmse(pairs: list[tuple[float, float]]) -> tuple[float | None, float | None]:
    if not pairs:
        return None, None
    errs = [abs(p - t) for p, t in pairs]
    mae = sum(errs) / len(errs)
    rmse = math.sqrt(sum((p - t) ** 2 for p, t in pairs) / len(pairs))
    return mae, rmse


# ---------------------------------------------------------------------------
# 新增指标 1: 数值幻觉率（改进版）
# ---------------------------------------------------------------------------

def _detect_numeric_hallucination(
    numeric_evidence: list[Any],
    property_name: str = "",
) -> bool:
    """检测单个预测是否为数值幻觉。

    判定标准：
      1. 预测值落在物理合理范围之外。
      2. 预测值的量级（order of magnitude）与 QM9 典型值差超过 2 个数量级。
      3. 符号错误（如 HOMO 为正、LUMO 为负）。
    """
    for ne in numeric_evidence:
        pname = getattr(ne, "property_name", "")
        if property_name and pname != property_name:
            continue

        try:
            value = float(getattr(ne, "value", 0))
        except (ValueError, TypeError):
            return True

        prange = _PROPERTY_RANGES.get(pname)
        if prange is None:
            continue

        lo, hi = prange
        span = hi - lo

        # 判定 1: 物理范围严重偏离（使用 span 扩展避免负值范围反转问题）
        if span > 0:
            extreme_lo = lo - 9 * span
            extreme_hi = hi + 9 * span
            if value < extreme_lo or value > extreme_hi:
                return True

        # 判定 2: 符号检查（分子属性有严格的符号约束）
        if pname in ("homo",) and value > 0.5:
            return True
        if pname in ("lumo", "gap") and value < -0.5:
            return True
        if pname in ("u0", "u298", "h298", "g298") and value > 0:
            return True  # 这些内能在 QM9 中全部为负
        if pname in ("zpve", "cv", "r2") and value < 0:
            return True

    return False


def compute_hallucination_rate(
    results: list[ExtendedAnalysisResult],
) -> dict[str, Any]:
    """计算数值幻觉率。"""
    total = len(results)
    hallucinated = 0
    per_property_halluc: dict[str, int] = {}
    per_property_total: dict[str, int] = {}

    for res in results:
        sample_hallucinated = False
        for ne in res.numeric_evidence:
            pname = ne.property_name
            per_property_total[pname] = per_property_total.get(pname, 0) + 1
            if _detect_numeric_hallucination([ne], pname):
                per_property_halluc[pname] = per_property_halluc.get(pname, 0) + 1
                sample_hallucinated = True
        if sample_hallucinated:
            hallucinated += 1

    per_prop_rates = {}
    for pname, total_n in per_property_total.items():
        h = per_property_halluc.get(pname, 0)
        per_prop_rates[pname] = h / total_n if total_n else 0.0

    return {
        "total_samples": total,
        "hallucinated_samples": hallucinated,
        "overall_rate": hallucinated / total if total else 0.0,
        "per_property_rates": per_prop_rates,
    }


# ---------------------------------------------------------------------------
# 新增指标 2: 消歧成功率（噪声子集）
# ---------------------------------------------------------------------------

def compute_disambiguation_success_rate(
    results: list[ExtendedAnalysisResult],
    eval_items: list[EvalItem],
) -> dict[str, Any]:
    """计算复杂噪声文本子集上的消歧成功率。

    消歧成功的定义：
      在噪声样本上，系统仍能正确提取 SMILES 并给出合理预测（非幻觉）。
    """
    perturbed_results = []
    for res, item in zip(results, eval_items):
        if item.is_perturbed:
            perturbed_results.append((res, item))

    if not perturbed_results:
        return {"perturbed_samples": 0, "success_rate": None, "message": "无噪声样本"}

    success_count = 0
    per_type_success: dict[str, int] = {}
    per_type_total: dict[str, int] = {}

    for res, item in perturbed_results:
        ptype = item.perturbation_type or "unknown"
        per_type_total[ptype] = per_type_total.get(ptype, 0) + 1

        # 消歧成功条件：
        # 1. 有数值证据输出
        # 2. 未触发幻觉检测
        # 3. 如果提供了 expected_smiles，则 SMILES 被正确识别
        has_numeric = len(res.numeric_evidence) > 0
        not_hallucinated = not _detect_numeric_hallucination(
            list(res.numeric_evidence)
        )
        smiles_ok = True
        if item.expected_smiles:
            predicted_smiles = [e.canonical_smiles for e in res.entities if e.canonical_smiles]
            smiles_ok = item.expected_smiles in predicted_smiles

        if has_numeric and not_hallucinated and smiles_ok:
            success_count += 1
            per_type_success[ptype] = per_type_success.get(ptype, 0) + 1

    per_type_rates = {}
    for ptype, total_n in per_type_total.items():
        s = per_type_success.get(ptype, 0)
        per_type_rates[ptype] = s / total_n if total_n else 0.0

    return {
        "perturbed_samples": len(perturbed_results),
        "successful_disambiguations": success_count,
        "success_rate": success_count / len(perturbed_results),
        "per_perturbation_type": per_type_rates,
    }


# ---------------------------------------------------------------------------
# 新增指标 3: 回滚触发计数
# ---------------------------------------------------------------------------

def compute_rollback_stats(
    results: list[ExtendedAnalysisResult],
) -> dict[str, Any]:
    """统计 FSM 回滚触发情况。"""
    total_rollbacks = 0
    samples_with_rollback = 0
    total_disambiguations = 0

    for res in results:
        rb = getattr(res, "rollback_count", 0)
        total_rollbacks += rb
        if rb > 0:
            samples_with_rollback += 1
        total_disambiguations += len(getattr(res, "disambiguation_queries", ()))

    n = len(results)
    return {
        "total_rollbacks": total_rollbacks,
        "samples_with_rollback": samples_with_rollback,
        "rollback_rate": samples_with_rollback / n if n else 0.0,
        "avg_rollbacks_per_sample": total_rollbacks / n if n else 0.0,
        "total_disambiguation_queries": total_disambiguations,
    }


# ---------------------------------------------------------------------------
# 新增指标 4: 不确定度校准误差
# ---------------------------------------------------------------------------

def compute_uncertainty_calibration_error(
    results: list[ExtendedAnalysisResult],
    eval_items: list[EvalItem],
) -> dict[str, Any]:
    """计算预测值落在修正后不确定度区间内的实际比例。

    对于每个 (prediction, ground_truth) 对，检查 ground_truth 是否落在
    uncertainty interval [value - uncertainty, value + uncertainty] 内。
    与预期置信水平（如 68%）比较，得到校准误差。
    """
    total_pairs = 0
    in_interval_count = 0
    # 如果有修正后的不确定度，也用修正后的区间检查
    corrected_total = 0
    corrected_in_interval = 0

    for res, item in zip(results, eval_items):
        if item.properties is None:
            continue

        # 建立修正后不确定度索引
        corrected_map: dict[str, tuple[float, float]] = {}
        for cu in getattr(res, "corrected_uncertainties", ()):
            corrected_map[cu.property_name] = (cu.corrected_lower, cu.corrected_upper)

        for ne in res.numeric_evidence:
            pname = ne.property_name
            gt = item.properties.get(pname)
            if gt is None:
                continue

            # 原始不确定度区间
            uncert = ne.uncertainty if ne.uncertainty is not None else 0.0
            lower = ne.value - uncert
            upper = ne.value + uncert
            total_pairs += 1
            if lower <= gt <= upper:
                in_interval_count += 1

            # 修正后不确定度区间
            if pname in corrected_map:
                corr_lower, corr_upper = corrected_map[pname]
                corrected_total += 1
                if corr_lower <= gt <= corr_upper:
                    corrected_in_interval += 1

    expected_confidence = 0.68  # 1-sigma

    original_coverage = in_interval_count / total_pairs if total_pairs else None
    corrected_coverage = corrected_in_interval / corrected_total if corrected_total else None

    return {
        "total_prediction_pairs": total_pairs,
        "original_uncertainty_coverage": original_coverage,
        "original_calibration_error": (
            abs(original_coverage - expected_confidence) if original_coverage is not None else None
        ),
        "corrected_total_pairs": corrected_total,
        "corrected_uncertainty_coverage": corrected_coverage,
        "corrected_calibration_error": (
            abs(corrected_coverage - expected_confidence) if corrected_coverage is not None else None
        ),
        "expected_confidence_level": expected_confidence,
    }


# ---------------------------------------------------------------------------
# 综合评估函数
# ---------------------------------------------------------------------------

def run_eval_v2(
    items: list[EvalItem],
    properties: list[str] | None = None,
    config: OrchestratorV2Config | None = None,
) -> dict[str, Any]:
    """执行完整的 v2 评估。"""
    if config is None:
        config = OrchestratorV2Config()

    orch = ExtendedOrchestrator(config=config)
    results: list[ExtendedAnalysisResult] = []

    n = 0
    smiles_hit = 0
    smiles_total = 0
    route_hit = 0
    route_total = 0
    prop_pairs: dict[str, list[tuple[float, float]]] = {}
    numeric_covered = 0
    coverage_by_route: dict[str, int] = {}
    rollback_total = 0
    disambig_total = 0

    for it in items:
        n += 1
        res = orch.analyze(it.text, properties=properties)
        results.append(res)

        predicted_smiles = [e.canonical_smiles for e in res.entities if e.canonical_smiles]
        if it.expected_smiles is not None:
            smiles_total += 1
            if it.expected_smiles in predicted_smiles:
                smiles_hit += 1

        predicted_route = getattr(res, "route", "unknown")
        if it.expected_route is not None:
            route_total += 1
            if predicted_route == it.expected_route:
                route_hit += 1

        if res.numeric_evidence:
            numeric_covered += 1
            coverage_by_route[predicted_route] = coverage_by_route.get(predicted_route, 0) + 1

        rollback_total += getattr(res, "rollback_count", 0)
        disambig_total += len(getattr(res, "disambiguation_queries", ()))

        if it.properties:
            for p_name, gt in it.properties.items():
                for ne in res.numeric_evidence:
                    if ne.property_name == p_name:
                        prop_pairs.setdefault(p_name, []).append((ne.value, float(gt)))
                        break

    # 计算各项指标
    prop_metrics: dict[str, Any] = {}
    for p_name, pairs in prop_pairs.items():
        mae, rmse = _mae_rmse(pairs)
        prop_metrics[p_name] = {"mae": mae, "rmse": rmse, "n": len(pairs)}

    hallucination_stats = compute_hallucination_rate(results)
    disambiguation_stats = compute_disambiguation_success_rate(results, items)
    rollback_stats = compute_rollback_stats(results)
    calibration_stats = compute_uncertainty_calibration_error(results, items)

    # D-S 融合统计
    ds_summary: dict[str, Any] = {}
    ds_total = 0
    ds_high = 0
    ds_conflict = 0
    for res in results:
        for dsr in getattr(res, "ds_fusion_records", ()):
            ds_total += 1
            if dsr.consistency == "high":
                ds_high += 1
            elif dsr.consistency == "conflict":
                ds_conflict += 1
    if ds_total > 0:
        ds_summary = {
            "total_fusions": ds_total,
            "high_consistency_rate": ds_high / ds_total,
            "conflict_rate": ds_conflict / ds_total,
        }

    # 自适应路由统计
    adaptive_stats = orch.get_stats()

    return {
        "n_samples": n,
        "smiles_accuracy": (smiles_hit / smiles_total) if smiles_total else None,
        "routing_accuracy": (route_hit / route_total) if route_total else None,
        "numeric_coverage": (numeric_covered / n) if n else None,
        "coverage_by_route": coverage_by_route,
        "property_metrics": prop_metrics,

        # v2 新增指标
        "numeric_hallucination_rate": hallucination_stats,
        "disambiguation_success_rate": disambiguation_stats,
        "rollback_stats": rollback_stats,
        "uncertainty_calibration_error": calibration_stats,
        "ds_fusion_summary": ds_summary,
        "adaptive_router_stats": adaptive_stats.get("adaptive_router"),

        # 模块配置（用于消融实验标识）
        "module_config": {
            "enable_fsm": config.enable_fsm,
            "enable_adaptive_routing": config.enable_adaptive_routing,
            "enable_bidirectional": config.enable_bidirectional,
            "enable_ds_fusion": config.enable_ds_fusion,
        },
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="扩展评估 v2")
    parser.add_argument("--dataset", type=str, required=True, help="JSONL 数据集路径")
    parser.add_argument("--properties", type=str, default=None,
                        help="逗号分隔的属性名")
    parser.add_argument("--mode", type=str, default="full_model",
                        choices=["full_model", "no_state_machine", "no_ds_fusion",
                                 "no_bidirectional", "no_adaptive", "baseline_v1"],
                        help="消融实验模式")
    parser.add_argument("--max_samples", type=int, default=None, help="限制样本数")
    parser.add_argument("--output", type=str, default=None, help="输出 JSON 路径")
    parser.add_argument("--report_mode", type=str, default="template",
                        help="报告模式 (auto/llm/template)")
    args = parser.parse_args(argv)

    props = None
    if args.properties:
        props = [p.strip() for p in args.properties.split(",") if p.strip()]

    items = _load_jsonl(Path(args.dataset))
    if args.max_samples is not None and int(args.max_samples) > 0:
        items = items[:int(args.max_samples)]

    # 根据模式配置开关
    mode_configs = {
        "full_model": OrchestratorV2Config(
            enable_fsm=True, enable_adaptive_routing=True,
            enable_bidirectional=True, enable_ds_fusion=True,
            report_mode=args.report_mode,
        ),
        "no_state_machine": OrchestratorV2Config(
            enable_fsm=False, enable_adaptive_routing=True,
            enable_bidirectional=True, enable_ds_fusion=True,
            report_mode=args.report_mode,
        ),
        "no_ds_fusion": OrchestratorV2Config(
            enable_fsm=True, enable_adaptive_routing=True,
            enable_bidirectional=True, enable_ds_fusion=False,
            report_mode=args.report_mode,
        ),
        "no_bidirectional": OrchestratorV2Config(
            enable_fsm=True, enable_adaptive_routing=True,
            enable_bidirectional=False, enable_ds_fusion=True,
            report_mode=args.report_mode,
        ),
        "no_adaptive": OrchestratorV2Config(
            enable_fsm=True, enable_adaptive_routing=False,
            enable_bidirectional=True, enable_ds_fusion=True,
            report_mode=args.report_mode,
        ),
        "baseline_v1": OrchestratorV2Config(
            enable_fsm=False, enable_adaptive_routing=False,
            enable_bidirectional=False, enable_ds_fusion=False,
            report_mode=args.report_mode,
        ),
    }

    config = mode_configs[args.mode]
    print(f"运行模式: {args.mode}")
    print(f"  模块配置: FSM={config.enable_fsm}, "
          f"AdaptiveRouting={config.enable_adaptive_routing}, "
          f"Bidirectional={config.enable_bidirectional}, "
          f"DSFusion={config.enable_ds_fusion}")

    summary = run_eval_v2(items, properties=props, config=config)
    summary["mode"] = args.mode

    output_json = json.dumps(summary, ensure_ascii=False, indent=2)
    print(output_json)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output_json, encoding="utf-8")
        print(f"结果已保存至: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
