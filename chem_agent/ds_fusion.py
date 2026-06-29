"""
基于 D-S 证据理论的双通道融合模块 (Dempster-Shafer Evidence Fusion)

将小模型输出的"数值证据"和 LLM 检索到的"知识证据"转化为两个独立的质量函数（mass function），
实现冲突系数计算，针对"完全一致"、"部分一致"和"存在冲突"三种情况，输出形式化的融合结果。

理论基础：
  - 识别框架 Θ: 对于一个属性预测，框架为 {预测值可信, 预测值不可信}。
  - 数值通道 mass: m_n({可信}) = 1 - normalized_uncertainty, m_n(Θ) = normalized_uncertainty。
  - 知识通道 mass: m_k({可信}) = reliability, m_k(Θ) = 1 - reliability。
  - 使用 Dempster 组合规则融合两个 mass 函数。
  - 冲突系数 K = m_n({可信}) * m_k({不可信}) + m_n({不可信}) * m_k({可信})。

融合结果解释：
  - 高一致 (K < 0.3): 双通道高度一致，融合结果置信度高。
  - 部分一致 (0.3 <= K < 0.6): 存在部分分歧，取加权折中。
  - 存在冲突 (K >= 0.6): 证据冲突较大，优先采信数值证据（可量化），知识证据作为参考。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ---------------------------------------------------------------------------
# 数据类型
# ---------------------------------------------------------------------------

class ConsistencyLevel(Enum):
    HIGH = "high"           # K < 0.3
    PARTIAL = "partial"      # 0.3 <= K < 0.6
    CONFLICT = "conflict"    # K >= 0.6


@dataclass
class MassFunction:
    """D-S 质量函数。"""
    belief: float       # m({可信})
    disbelief: float    # m({不可信})
    uncertainty: float  # m(Θ) — 分配给整个框架的质量

    def __post_init__(self):
        total = self.belief + self.disbelief + self.uncertainty
        if not math.isclose(total, 1.0, rel_tol=1e-6):
            # 归一化
            if total > 0:
                self.belief /= total
                self.disbelief /= total
                self.uncertainty /= total

    def is_valid(self) -> bool:
        return math.isclose(self.belief + self.disbelief + self.uncertainty, 1.0, rel_tol=1e-6)


@dataclass
class FusionResult:
    """D-S 融合结果。"""
    property_name: str
    numeric_value: float
    numeric_uncertainty: float
    knowledge_reliability: float
    fused_belief: float          # 融合后的 m({可信})
    fused_disbelief: float       # 融合后的 m({不可信})
    fused_uncertainty: float     # 融合后的 m(Θ)
    conflict_coefficient: float  # 冲突系数 K
    consistency: ConsistencyLevel
    adjusted_value: float        # 根据融合结果调整后的预测值
    adjusted_uncertainty: float  # 根据融合结果调整后的不确定度
    fusion_notes: str = ""


# ---------------------------------------------------------------------------
# 质量函数构建
# ---------------------------------------------------------------------------

def build_numeric_mass(
    value: float,
    uncertainty: float,
    property_range: tuple[float, float] | None = None,
) -> MassFunction:
    """从小模型数值证据构建质量函数。

    Args:
        value: 预测值。
        uncertainty: 不确定度（经验MAE或模型输出的不确定度）。
        property_range: 属性的物理合理范围；用于检测离群值。

    Returns:
        MassFunction 对象。
    """
    # 1. 基于不确定度的信念分配
    # 不确定度越大，belief 越低
    if property_range and (value < property_range[0] or value > property_range[1]):
        # 预测值在物理范围外 —— 极低信任
        normalized_uncertainty = 0.9
    elif uncertainty > 0:
        # 将不确定度映射到 [0, 1]
        # 使用 sigmoid-like 映射：uncertainty / (uncertainty + median_range)
        if property_range:
            median_range = (property_range[1] - property_range[0]) / 2
        else:
            median_range = abs(value) if abs(value) > 0 else 1.0
        normalized_uncertainty = uncertainty / (uncertainty + median_range * 0.1)
        normalized_uncertainty = max(0.01, min(0.99, normalized_uncertainty))
    else:
        normalized_uncertainty = 0.05  # 默认低不确定度

    belief = 1.0 - normalized_uncertainty
    return MassFunction(
        belief=max(0.01, belief),
        disbelief=0.0,  # 数值证据通常不主动否定
        uncertainty=normalized_uncertainty,
    )


def build_knowledge_mass(
    claim: str,
    reliability: float | None,
    has_explicit_conflict: bool = False,
) -> MassFunction:
    """从 LLM 知识证据构建质量函数。

    Args:
        claim: 知识声明文本。
        reliability: 知识来源的可靠性评分 [0, 1]。
        has_explicit_conflict: 是否与数值证据有显式冲突标记。

    Returns:
        MassFunction 对象。
    """
    if reliability is None:
        # 无已知可靠性：默认中等
        reliability = 0.5

    reliability = max(0.01, min(0.99, reliability))

    if has_explicit_conflict:
        # 存在显式冲突：大幅降低信念
        belief = reliability * 0.3
        disbelief = reliability * 0.4
    else:
        belief = reliability * 0.8
        disbelief = 0.0

    uncertainty = 1.0 - belief - disbelief
    return MassFunction(
        belief=max(0.01, belief),
        disbelief=max(0.0, disbelief),
        uncertainty=max(0.01, uncertainty),
    )


# ---------------------------------------------------------------------------
# Dempster 组合规则
# ---------------------------------------------------------------------------

def dempster_combine(m1: MassFunction, m2: MassFunction) -> tuple[MassFunction, float]:
    """Dempster 组合规则：融合两个独立证据的质量函数。

    Args:
        m1: 第一个质量函数（数值通道）。
        m2: 第二个质量函数（知识通道）。

    Returns:
        (fused_mass, conflict_coefficient K)。
    """
    # 识别框架: {A, ¬A, Θ}
    # m12(A) = (m1(A)*m2(A) + m1(A)*m2(Θ) + m1(Θ)*m2(A)) / (1 - K)
    # K = m1(A)*m2(¬A) + m1(¬A)*m2(A)

    K = m1.belief * m2.disbelief + m1.disbelief * m2.belief

    if K >= 1.0 - 1e-9:
        # 完全冲突：融合无意义，返回原始数值证据的 mass
        return (
            MassFunction(
                belief=m1.belief,
                disbelief=m1.disbelief,
                uncertainty=m1.uncertainty,
            ),
            1.0,
        )

    denominator = 1.0 - K

    fused_belief = (m1.belief * m2.belief + m1.belief * m2.uncertainty + m1.uncertainty * m2.belief) / denominator
    fused_disbelief = (m1.disbelief * m2.disbelief + m1.disbelief * m2.uncertainty + m1.uncertainty * m2.disbelief) / denominator
    fused_uncertainty = (m1.uncertainty * m2.uncertainty) / denominator

    # 归一化（处理浮点误差）
    total = fused_belief + fused_disbelief + fused_uncertainty
    if total > 0:
        fused_belief /= total
        fused_disbelief /= total
        fused_uncertainty /= total

    return MassFunction(
        belief=fused_belief,
        disbelief=fused_disbelief,
        uncertainty=fused_uncertainty,
    ), K


# ---------------------------------------------------------------------------
# 融合引擎
# ---------------------------------------------------------------------------

class DSFusionEngine:
    """D-S 证据理论双通道融合引擎。"""

    def __init__(
        self,
        high_consistency_threshold: float = 0.3,
        conflict_threshold: float = 0.6,
        numeric_weight_in_conflict: float = 0.8,
    ):
        self.high_consistency_threshold = high_consistency_threshold
        self.conflict_threshold = conflict_threshold
        self.numeric_weight_in_conflict = numeric_weight_in_conflict

    def fuse(
        self,
        property_name: str,
        numeric_value: float,
        numeric_uncertainty: float,
        knowledge_claim: str = "",
        knowledge_reliability: float | None = None,
        property_range: tuple[float, float] | None = None,
        has_explicit_conflict: bool = False,
    ) -> FusionResult:
        """执行双通道 D-S 融合。

        Args:
            property_name: 属性名称。
            numeric_value: 小模型预测值。
            numeric_uncertainty: 小模型不确定度。
            knowledge_claim: LLM 知识证据声明。
            knowledge_reliability: 知识可靠性评分。
            property_range: 属性物理合理范围。
            has_explicit_conflict: 是否显式冲突。

        Returns:
            FusionResult 对象。
        """
        # 1. 构建两个质量函数
        m_numeric = build_numeric_mass(numeric_value, numeric_uncertainty, property_range)
        m_knowledge = build_knowledge_mass(
            knowledge_claim, knowledge_reliability, has_explicit_conflict
        )

        # 2. Dempster 组合
        m_fused, K = dempster_combine(m_numeric, m_knowledge)

        # 3. 判定一致性等级
        if K < self.high_consistency_threshold:
            consistency = ConsistencyLevel.HIGH
        elif K < self.conflict_threshold:
            consistency = ConsistencyLevel.PARTIAL
        else:
            consistency = ConsistencyLevel.CONFLICT

        # 4. 生成调整后的预测值和不确定度
        if consistency == ConsistencyLevel.HIGH:
            # 高一致：融合信念主导，不确定度减小
            adjusted_value = numeric_value
            adjusted_uncertainty = numeric_uncertainty * (1.0 - m_fused.belief * 0.5)
            notes = "双通道高度一致，融合置信度高。"

        elif consistency == ConsistencyLevel.PARTIAL:
            # 部分一致：小幅修正
            adjusted_value = numeric_value
            # 不确定度根据融合信念适度调整
            scale = 1.0 + (0.5 - m_fused.belief) * 0.5
            adjusted_uncertainty = numeric_uncertainty * max(0.5, min(2.0, scale))
            notes = f"双通道部分一致（K={K:.3f}），取加权折中。"

        else:
            # 存在冲突：偏重数值证据
            knowledge_weight = 1.0 - self.numeric_weight_in_conflict
            adjusted_value = numeric_value
            # 冲突时扩大不确定度
            adjusted_uncertainty = numeric_uncertainty * (1.0 + K * 0.5)
            notes = f"证据存在冲突（K={K:.3f}），优先采信数值证据。"

        return FusionResult(
            property_name=property_name,
            numeric_value=numeric_value,
            numeric_uncertainty=numeric_uncertainty,
            knowledge_reliability=knowledge_reliability or 0.5,
            fused_belief=m_fused.belief,
            fused_disbelief=m_fused.disbelief,
            fused_uncertainty=m_fused.uncertainty,
            conflict_coefficient=K,
            consistency=consistency,
            adjusted_value=adjusted_value,
            adjusted_uncertainty=adjusted_uncertainty,
            fusion_notes=notes,
        )

    def fuse_batch(
        self,
        numeric_evidence: list[dict[str, Any]],
        knowledge_claims: list[str] = None,
        property_ranges: dict[str, tuple[float, float]] | None = None,
    ) -> list[FusionResult]:
        """批量融合多个属性的数值证据和知识证据。

        Args:
            numeric_evidence: 数值证据列表（每个元素含 property_name, value, uncertainty）。
            knowledge_claims: 对应的知识声明列表。
            property_ranges: 属性范围字典。

        Returns:
            FusionResult 列表。
        """
        if knowledge_claims is None:
            knowledge_claims = [""] * len(numeric_evidence)

        results: list[FusionResult] = []
        for i, ne in enumerate(numeric_evidence):
            pname = ne.get("property_name", f"prop_{i}")
            pval = float(ne.get("value", 0.0))
            puncert = float(ne.get("uncertainty", 0.1))
            claim = knowledge_claims[i] if i < len(knowledge_claims) else ""
            prange = property_ranges.get(pname) if property_ranges else None

            # 检测简单冲突（知识声明中含属性名和否定/冲突词）
            conflict_keywords = ["不一致", "冲突", "矛盾", "不符", "偏差", "异常"]
            has_conflict = any(kw in claim for kw in conflict_keywords) if claim else False

            result = self.fuse(
                property_name=pname,
                numeric_value=pval,
                numeric_uncertainty=puncert,
                knowledge_claim=claim,
                knowledge_reliability=None,  # 可从知识证据中提取
                property_range=prange,
                has_explicit_conflict=has_conflict,
            )
            results.append(result)
        return results

    def get_summary_stats(self, results: list[FusionResult]) -> dict[str, Any]:
        """获取融合结果的汇总统计。"""
        if not results:
            return {}

        consistency_counts = {"high": 0, "partial": 0, "conflict": 0}
        K_values = []
        belief_values = []

        for r in results:
            consistency_counts[r.consistency.value] += 1
            K_values.append(r.conflict_coefficient)
            belief_values.append(r.fused_belief)

        n = len(results)
        return {
            "total": n,
            "consistency_distribution": {
                "high": consistency_counts["high"] / n,
                "partial": consistency_counts["partial"] / n,
                "conflict": consistency_counts["conflict"] / n,
            },
            "avg_conflict_coefficient": sum(K_values) / n,
            "avg_fused_belief": sum(belief_values) / n,
            "high_consistency_rate": consistency_counts["high"] / n,
            "conflict_rate": consistency_counts["conflict"] / n,
        }
