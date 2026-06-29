from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal


@dataclass(frozen=True)
class ToolMeta:
    tool_name: str
    tool_version: str | None
    started_at: datetime
    finished_at: datetime
    status: Literal["ok", "error"]
    error_message: str | None = None
    extra: dict[str, Any] | None = None


@dataclass(frozen=True)
class MoleculeEntity:
    raw_text: str
    canonical_smiles: str | None
    confidence: float
    ambiguity_flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class NumericEvidence:
    entity: MoleculeEntity
    property_name: str
    value: float
    unit: str
    uncertainty: float | None
    model_name: str
    model_version: str | None
    meta: ToolMeta


@dataclass(frozen=True)
class KnowledgeEvidence:
    entity: MoleculeEntity | None
    claim: str
    source_url: str | None
    published_date: str | None
    reliability: float | None
    meta: ToolMeta


@dataclass(frozen=True)
class ConflictItem:
    summary: str
    related_property: str | None
    numeric: NumericEvidence | None
    knowledge: KnowledgeEvidence | None


# ---------------------------------------------------------------------------
# 新增数据模型 (v2 — 双向协同与不确定度修正)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class UncertaintyInterval:
    """经验不确定度区间（基于测试集 MAE）。"""
    property_name: str
    value: float
    lower_bound: float       # value - uncertainty
    upper_bound: float       # value + uncertainty
    uncertainty: float       # 半区间宽度
    unit: str = ""
    confidence_level: float = 0.68  # 1-sigma 约 68%


@dataclass(frozen=True)
class CorrectedUncertainty:
    """LLM 修正后的不确定度区间。"""
    property_name: str
    original_value: float
    original_lower: float
    original_upper: float
    corrected_lower: float
    corrected_upper: float
    correction_rationale: str = ""  # LLM 给出的修正理由
    confidence: float = 0.0         # LLM 对修正结果的置信度


@dataclass(frozen=True)
class DSFusionRecord:
    """D-S 证据理论融合记录。"""
    property_name: str
    numeric_value: float
    fused_belief: float
    fused_disbelief: float
    fused_uncertainty: float
    conflict_coefficient: float
    consistency: str           # "high" | "partial" | "conflict"
    adjusted_value: float
    adjusted_uncertainty: float


@dataclass(frozen=True)
class FSMTraceRecord:
    """FSM 状态转移追踪记录。"""
    step_name: str
    from_state: str
    to_state: str
    event: str
    success: bool
    confidence: float
    rollback_triggered: bool = False
    disambiguation_query: str | None = None


@dataclass(frozen=True)
class AdaptiveRouterRecord:
    """自适应路由决策记录。"""
    route: str
    confidence: float
    risk: float
    tau_high_effective: float
    tau_low_effective: float
    rho_effective: float
    adjustment_factors: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 原始 AnalysisResult 保持不变，新增字段通过 ExtendedAnalysisResult 支持
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AnalysisResult:
    route: str
    route_confidence: float
    route_risk: float
    entities: tuple[MoleculeEntity, ...]
    numeric_evidence: tuple[NumericEvidence, ...]
    knowledge_evidence: tuple[KnowledgeEvidence, ...]
    conflicts: tuple[ConflictItem, ...]
    tool_traces: tuple[ToolMeta, ...]
    report: str


@dataclass(frozen=True)
class ExtendedAnalysisResult:
    """扩展分析结果 —— 包含 v2 新增的所有模块输出。"""
    # 基础结果（兼容 v1）
    route: str
    route_confidence: float
    route_risk: float
    entities: tuple[MoleculeEntity, ...]
    numeric_evidence: tuple[NumericEvidence, ...]
    knowledge_evidence: tuple[KnowledgeEvidence, ...]
    conflicts: tuple[ConflictItem, ...]
    tool_traces: tuple[ToolMeta, ...]
    report: str

    # v2 新增
    uncertainty_intervals: tuple[UncertaintyInterval, ...] = ()
    corrected_uncertainties: tuple[CorrectedUncertainty, ...] = ()
    ds_fusion_records: tuple[DSFusionRecord, ...] = ()
    fsm_traces: tuple[FSMTraceRecord, ...] = ()
    adaptive_router_record: AdaptiveRouterRecord | None = None
    rollback_count: int = 0
    disambiguation_queries: tuple[str, ...] = ()

    def to_analysis_result(self) -> AnalysisResult:
        """转换为 v1 兼容格式。"""
        return AnalysisResult(
            route=self.route,
            route_confidence=self.route_confidence,
            route_risk=self.route_risk,
            entities=self.entities,
            numeric_evidence=self.numeric_evidence,
            knowledge_evidence=self.knowledge_evidence,
            conflicts=self.conflicts,
            tool_traces=self.tool_traces,
            report=self.report,
        )
