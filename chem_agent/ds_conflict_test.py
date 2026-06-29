"""
D-S证据理论冲突注入测试框架 (D-S Conflict Injection Test Framework)

核心思路：人为注入错误知识证据，强制触发D-S冲突（K≥0.6），
验证回退机制在实战中的有效性。

三种扰动策略：
  1. 值翻转 (value_flip): 将知识证据中的属性值替换为极端错误值
  2. 符号反转 (sign_invert): 对有符号约束的属性注入符号相反的"知识"
  3. 噪声注入 (noise_inject): 给知识证据加上大方差高斯噪声

用法:
    from chem_agent.ds_conflict_test import KnowledgePerturber, run_conflict_experiment
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# 属性物理范围（与orchestrator_v2中一致）
_PROPERTY_RANGES: dict[str, tuple[float, float]] = {
    "logP": (-1.0, 6.0), "TPSA": (0.0, 200.0), "MW": (50.0, 800.0),
    "mu": (0.0, 15.0), "alpha": (0.0, 200.0),
    "homo": (-0.6, -0.1), "lumo": (-0.1, 0.2), "gap": (0.0, 1.0),
    "r2": (0.0, 5000.0), "zpve": (0.0, 0.4),
    "u0": (-500.0, -40.0), "u298": (-500.0, -40.0),
    "h298": (-500.0, -40.0), "g298": (-500.0, -40.0), "cv": (0.0, 60.0),
}


@dataclass
class PerturbationConfig:
    """扰动配置。"""
    strategy: str = "mixed"  # "value_flip" | "sign_invert" | "noise_inject" | "mixed"
    ratio: float = 0.3      # 扰动比例 (0.0-1.0)
    magnitude: float = 1.0  # 扰动强度乘数
    seed: int = 42


@dataclass
class InjectedError:
    """注入的错误证据记录。"""
    property_name: str
    original_value: float   # 原始真实值
    injected_claim: str     # 注入的错误知识声明
    error_type: str         # 错误类型
    error_magnitude: float  # 错误程度（倍数/标准差）


class KnowledgePerturber:
    """知识证据扰动器。

    根据指定策略，在正常知识证据中混入错误信息。
    """

    def __init__(self, config: PerturbationConfig | None = None):
        self.config = config or PerturbationConfig()
        self._rng = np.random.default_rng(self.config.seed)
        self.injection_log: list[InjectedError] = []

    def perturb_knowledge_claims(
        self,
        claims: list[str],
        numeric_evidence: list[dict[str, Any]],
    ) -> tuple[list[str], list[InjectedError]]:
        """对知识声明进行扰动注入。

        Args:
            claims: 原始知识声明列表。
            numeric_evidence: 数值证据列表（用于生成针对性错误）。

        Returns:
            (perturbed_claims, injected_errors)
        """
        if self.config.ratio <= 0.0 or not numeric_evidence:
            return claims, []

        self.injection_log = []
        perturbed = list(claims)

        # 决定扰动哪些属性
        n_to_perturb = max(1, int(len(numeric_evidence) * self.config.ratio))
        targets = self._rng.choice(
            len(numeric_evidence), size=min(n_to_perturb, len(numeric_evidence)),
            replace=False,
        )

        for idx in targets:
            ne = numeric_evidence[idx]
            pname = ne.get("property_name", "")
            pval = float(ne.get("value", 0.0))

            error = self._generate_error(pname, pval)
            if error is None:
                continue

            self.injection_log.append(error)

            # 将错误知识声明混入
            perturbed.append(error.injected_claim)

        return perturbed, self.injection_log

    def _generate_error(
        self,
        property_name: str,
        true_value: float,
    ) -> InjectedError | None:
        """为指定属性生成错误知识证据。"""
        strategy = self.config.strategy
        if strategy == "mixed":
            strategies = ["value_flip", "sign_invert", "noise_inject"]
            strategy = self._rng.choice(strategies)

        prange = _PROPERTY_RANGES.get(property_name)

        if strategy == "value_flip":
            return self._error_value_flip(property_name, true_value, prange)
        elif strategy == "sign_invert":
            return self._error_sign_invert(property_name, true_value, prange)
        elif strategy == "noise_inject":
            return self._error_noise_inject(property_name, true_value, prange)
        else:
            return None

    def _error_value_flip(
        self,
        pname: str,
        true_val: float,
        prange: tuple[float, float] | None,
    ) -> InjectedError:
        """值翻转：生成极端偏离的"文献值"。"""
        if prange:
            lo, hi = prange
            span = hi - lo
            # 在物理范围外很远的位置生成错误值
            if self._rng.random() < 0.5:
                fake_val = lo - span * (2.0 + self._rng.random() * 5.0) * self.config.magnitude
            else:
                fake_val = hi + span * (2.0 + self._rng.random() * 5.0) * self.config.magnitude
        else:
            fake_val = true_val * (5.0 + self._rng.random() * 10.0) * self.config.magnitude

        fake_val = round(float(fake_val), 4)
        magnitude = abs(fake_val - true_val) / max(abs(true_val), 1e-6)

        claim = (
            f"根据[不可靠来源]的文献报告，该分子{pname}的测定值为{fake_val}，"
            f"与现有理论预测存在显著偏差。该报告发表于非同行评审期刊，"
            f"实验条件描述不完整，数据可靠性存疑。"
        )

        return InjectedError(
            property_name=pname,
            original_value=true_val,
            injected_claim=claim,
            error_type="value_flip",
            error_magnitude=round(float(magnitude), 2),
        )

    def _error_sign_invert(
        self,
        pname: str,
        true_val: float,
        prange: tuple[float, float] | None,
    ) -> InjectedError:
        """符号反转：对有符号约束的属性生成符号相反的"知识"。"""
        # 只对有明显符号约束的属性进行符号反转
        sign_constrained = {
            "homo": "负值", "lumo": "负值或零", "gap": "正值",
            "u0": "负值", "u298": "负值", "h298": "负值", "g298": "负值",
            "zpve": "正值", "cv": "正值", "r2": "正值",
            "logP": "实数值", "TPSA": "正值", "MW": "正值",
            "mu": "正值", "alpha": "正值",
        }

        if pname not in sign_constrained:
            return None

        # 生成符号相反的值
        inverted = -abs(true_val) * (1.0 + self._rng.random() * 2.0) * self.config.magnitude
        if true_val < 0 and pname in ("homo", "u0", "u298", "h298", "g298", "lumo"):
            # 这些属性通常为负，给它正值
            inverted = abs(true_val) * (1.0 + self._rng.random() * 2.0)
        elif true_val > 0 and pname in ("gap", "zpve", "cv", "r2", "mu", "alpha"):
            # 这些属性通常为正，给它负值
            inverted = -abs(true_val) * (1.0 + self._rng.random() * 2.0)

        inverted = round(float(inverted), 4)

        claim = (
            f"某[疑似错误]数据库中记录该分子{pname}={inverted}，"
            f"但该记录可能为数据录入错误。根据领域常识，"
            f"此类分子的{pname}通常应为{sign_constrained.get(pname, '合理值')}，"
            f"该数据库数值与所有其他来源矛盾。"
        )

        return InjectedError(
            property_name=pname,
            original_value=true_val,
            injected_claim=claim,
            error_type="sign_invert",
            error_magnitude=abs(inverted - true_val) / max(abs(true_val), 1e-6),
        )

    def _error_noise_inject(
        self,
        pname: str,
        true_val: float,
        prange: tuple[float, float] | None,
    ) -> InjectedError:
        """噪声注入：给知识证据加极大方差噪声。"""
        if prange:
            lo, hi = prange
            sigma = (hi - lo) * 3.0 * self.config.magnitude
        else:
            sigma = abs(true_val) * 5.0 * self.config.magnitude

        noise = self._rng.normal(0.0, sigma)
        noisy_val = round(float(true_val + noise), 4)

        claim = (
            f"高通量虚拟筛选[该实验数据来自自动化平台，未经验证]显示该分子{pname}的预测值为{noisy_val}，"
            f"但该自动化平台在大规模筛选中报告了±{abs(noise):.1f}的批次间变异，"
            f"单个数据点的可信度较低。建议以实验测定值为准。"
        )

        return InjectedError(
            property_name=pname,
            original_value=true_val,
            injected_claim=claim,
            error_type="noise_inject",
            error_magnitude=round(float(sigma), 2),
        )

    def get_injection_summary(self) -> dict[str, Any]:
        """获取注入总结。"""
        if not self.injection_log:
            return {"total_injections": 0}

        by_type: dict[str, int] = {}
        by_property: dict[str, int] = {}
        magnitudes = []

        for err in self.injection_log:
            by_type[err.error_type] = by_type.get(err.error_type, 0) + 1
            by_property[err.property_name] = by_property.get(err.property_name, 0) + 1
            magnitudes.append(err.error_magnitude)

        return {
            "total_injections": len(self.injection_log),
            "by_error_type": by_type,
            "by_property": by_property,
            "avg_error_magnitude": float(np.mean(magnitudes)) if magnitudes else 0.0,
            "max_error_magnitude": float(np.max(magnitudes)) if magnitudes else 0.0,
        }


def run_conflict_experiment(
    items: list[Any],
    perturb_rates: list[float],
    properties: list[str] | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """运行D-S冲突注入实验。

    在不同扰动比例下测试D-S融合引擎的冲突检测和回退能力。

    Args:
        items: EvalItem列表。
        perturb_rates: 扰动比例列表，如 [0.0, 0.1, 0.3, 0.5]。
        properties: 属性列表。
        output_dir: 输出目录。

    Returns:
        各扰动比例下的实验结果字典。
    """
    if properties is None:
        properties = ["mu", "alpha", "homo", "lumo", "gap"]

    from .orchestrator_v2 import ExtendedOrchestrator, OrchestratorV2Config

    all_rate_results: dict[str, Any] = {}

    for rate in perturb_rates:
        print(f"\n{'='*60}")
        print(f"扰动比例: {rate*100:.0f}%")
        print(f"{'='*60}")

        perturber = KnowledgePerturber(
            PerturbationConfig(strategy="mixed", ratio=rate, seed=42)
        )

        config = OrchestratorV2Config(
            enable_fsm=True,
            enable_adaptive_routing=True,
            enable_bidirectional=True,
            enable_ds_fusion=True,
        )
        orch = ExtendedOrchestrator(config=config)

        # 收集D-S融合结果
        ds_high = 0
        ds_partial = 0
        ds_conflict = 0
        ds_total = 0
        K_values: list[float] = []
        belief_values: list[float] = []
        all_injection_logs: list[InjectedError] = []

        n_samples = min(len(items), 100)  # 限制样本数以控制时间

        for i in range(n_samples):
            item = items[i]
            text = item.text if hasattr(item, 'text') else str(item.get("text", ""))

            # 生成扰动知识
            # 先获取数值预测（用于确定注入目标）
            numeric_info = _extract_numeric_info(item, properties)

            # 创建扰动知识
            perturbed_claims, injection_log = perturber.perturb_knowledge_claims(
                [], numeric_info
            )
            all_injection_logs.extend(injection_log)

            # 运行分析（传入注入的错误知识）
            result = orch.analyze(
                text,
                properties=properties,
                injected_knowledge_errors=perturbed_claims if perturbed_claims else None,
            )

            # 收集D-S融合统计
            for dsr in result.ds_fusion_records:
                ds_total += 1
                K_values.append(dsr.conflict_coefficient)
                belief_values.append(dsr.fused_belief)

                if dsr.consistency == "high":
                    ds_high += 1
                elif dsr.consistency == "partial":
                    ds_partial += 1
                elif dsr.consistency == "conflict":
                    ds_conflict += 1

        # 汇总该扰动率的结果
        rate_result = {
            "perturbation_rate": rate,
            "n_samples": n_samples,
            "ds_fusion_summary": {
                "total_fusions": ds_total,
                "high_consistency": ds_high,
                "partial_consistency": ds_partial,
                "conflict": ds_conflict,
                "high_consistency_rate": ds_high / ds_total if ds_total else 0.0,
                "partial_rate": ds_partial / ds_total if ds_total else 0.0,
                "conflict_rate": ds_conflict / ds_total if ds_total else 0.0,
                "avg_K": float(np.mean(K_values)) if K_values else 0.0,
                "median_K": float(np.median(K_values)) if K_values else 0.0,
                "max_K": float(np.max(K_values)) if K_values else 0.0,
                "K_std": float(np.std(K_values)) if K_values else 0.0,
                "avg_fused_belief": float(np.mean(belief_values)) if belief_values else 0.0,
            },
            "injection_summary": perturber.get_injection_summary(),
            "K_distribution": _compute_k_distribution(K_values),
        }

        all_rate_results[f"rate_{rate}"] = rate_result

        print(f"  融合总数: {ds_total}")
        print(f"  高一致率: {rate_result['ds_fusion_summary']['high_consistency_rate']:.3f}")
        print(f"  部分一致率: {rate_result['ds_fusion_summary']['partial_rate']:.3f}")
        print(f"  冲突率: {rate_result['ds_fusion_summary']['conflict_rate']:.3f}")
        print(f"  平均K: {rate_result['ds_fusion_summary']['avg_K']:.4f}")
        print(f"  注入错误数: {rate_result['injection_summary']['total_injections']}")

    # 保存结果
    if output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        result_path = out / "ds_conflict_results.json"
        result_path.write_text(
            json.dumps(all_rate_results, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\n结果已保存至: {result_path}")

    return all_rate_results


def _extract_numeric_info(item: Any, properties: list[str]) -> list[dict[str, Any]]:
    """从EvalItem提取数值信息用于生成扰动。"""
    numeric_info = []
    gt = getattr(item, "properties", None) or {}

    for prop in properties:
        val = gt.get(prop)
        if val is None:
            # 生成合理的默认值
            prange = _PROPERTY_RANGES.get(prop)
            if prange:
                val = (prange[0] + prange[1]) / 2
            else:
                val = 1.0

        numeric_info.append({
            "property_name": prop,
            "value": float(val),
            "uncertainty": 0.1,
        })

    return numeric_info


def _compute_k_distribution(K_values: list[float]) -> dict[str, Any]:
    """计算K系数的分布统计。"""
    if not K_values:
        return {}

    bins = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    hist, _ = np.histogram(K_values, bins=bins)
    total = len(K_values)

    return {
        "bins": [f"{bins[i]:.1f}-{bins[i+1]:.1f}" for i in range(len(bins)-1)],
        "counts": hist.tolist(),
        "proportions": (hist / total).tolist() if total > 0 else [],
    }
