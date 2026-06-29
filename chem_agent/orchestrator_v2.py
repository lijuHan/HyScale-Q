"""
扩展编排器 v2 (Extended Orchestrator)

集成所有新增模块：
  - 自适应动态路由 (AdaptiveRouter)
  - MCP 多步计算链路状态机 (MCPPipelineFSM)
  - 双向协同不确定度修正
  - D-S 证据理论双通道融合 (DSFusionEngine)

支持消融实验开关，可独立启用/禁用各模块。

用法:
    orch = ExtendedOrchestrator(
        enable_fsm=True,
        enable_adaptive_routing=True,
        enable_bidirectional=True,
        enable_ds_fusion=True,
    )
    result = orch.analyze(text, properties=["logP", "TPSA"])
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from .adaptive_router import AdaptiveRouter, AdaptiveRouterConfig, AdaptiveRoutingDecision
from .correction import LocalCorrectionModel, RobustJSONParser, parse_llm_correction_response
from .ds_fusion import DSFusionEngine, FusionResult
from .evidence import (
    AdaptiveRouterRecord,
    AnalysisResult,
    ConflictItem,
    CorrectedUncertainty,
    DSFusionRecord,
    ExtendedAnalysisResult,
    FSMTraceRecord,
    KnowledgeEvidence,
    MoleculeEntity,
    NumericEvidence,
    ToolMeta,
    UncertaintyInterval,
)
from .fsm import FSMContext, FSMState, MCPPipelineFSM, StepResult
from .llm import chat_completions, extract_text, load_deepseek_config
from .mcp import MCPClient, MCPTool
from .skills import molecule_recognize, property_predict, report_synthesize, structure_validate, web_search


# ---------------------------------------------------------------------------
# 风险评分（与 v1 一致）
# ---------------------------------------------------------------------------

def _risk_score(flags: list[str]) -> float:
    weights = {
        "invalid_chars": 0.7,
        "unbalanced_parentheses": 0.7,
        "unbalanced_brackets": 0.7,
        "unbalanced_ring_closure": 0.7,
        "contains_metal": 0.6,
        "possible_mixture": 0.4,
        "possible_polymer": 0.6,
        "name_only": 0.5,
    }
    score = 0.0
    for f in set(flags):
        w = float(weights.get(f, 0.1))
        score = 1.0 - (1.0 - score) * (1.0 - w)
    return max(0.0, min(1.0, score))


# ---------------------------------------------------------------------------
# 属性范围（用于不确定度归一化和幻觉检测）
# ---------------------------------------------------------------------------

_PROPERTY_RANGES: dict[str, tuple[float, float]] = {
    "logP": (-1.0, 6.0),
    "TPSA": (0.0, 200.0),
    "MW": (50.0, 800.0),
    "mu": (0.0, 15.0),
    "alpha": (0.0, 200.0),
    "homo": (-0.6, -0.1),
    "lumo": (-0.1, 0.2),
    "gap": (0.0, 1.0),
    "r2": (0.0, 5000.0),
    "zpve": (0.0, 0.4),
    "u0": (-500.0, -40.0),
    "u298": (-500.0, -40.0),
    "h298": (-500.0, -40.0),
    "g298": (-500.0, -40.0),
    "cv": (0.0, 60.0),
}


# ---------------------------------------------------------------------------
# 默认不确定度（基于 QM9 测试集 MAE，作为经验不确定度的初始值）
# ---------------------------------------------------------------------------

# 经验不确定度 —— 基于 RidgeCV + ExtraTrees 在 QM9 测试集上的平均 MAE
_DEFAULT_UNCERTAINTY: dict[str, float] = {
    "mu": 0.74,
    "alpha": 3.80,
    "homo": 0.0087,
    "lumo": 0.0124,
    "gap": 0.0138,
    "r2": 98.1,
    "zpve": 0.0095,
    "cv": 1.56,
    "u0": 17.6,
    "u298": 17.6,
    "h298": 17.6,
    "g298": 17.6,
    "logP": 0.35,
    "TPSA": 8.0,
    "MW": 5.0,
}


# ---------------------------------------------------------------------------
# 扩展编排器
# ---------------------------------------------------------------------------

@dataclass
class OrchestratorV2Config:
    """扩展编排器配置（消融实验开关）。"""
    # 基础阈值
    tau_high: float = 0.85
    tau_low: float = 0.60
    rho: float = 0.35

    # 模块开关
    enable_adaptive_routing: bool = True
    enable_fsm: bool = True
    enable_bidirectional: bool = True
    enable_ds_fusion: bool = True

    # FSM 参数
    fsm_max_retries: int = 2
    fsm_confidence_threshold: float = 0.60
    fsm_enable_llm_disambiguation: bool = True

    # 自适应路由参数
    adaptive_router_config: AdaptiveRouterConfig | None = None

    # D-S 融合参数
    ds_high_consistency_threshold: float = 0.3
    ds_conflict_threshold: float = 0.6

    # 双向修正模式
    correction_mode: str = "llm"  # "llm" | "local" | "hybrid"
    # hybrid模式下LLM解析失败时自动fallback到local

    # 报告模式
    report_mode: str = "auto"


class ExtendedOrchestrator:
    """扩展编排器 —— 集成所有 v2 新模块。"""

    def __init__(
        self,
        client: MCPClient | None = None,
        config: OrchestratorV2Config | None = None,
    ):
        self.config = config or OrchestratorV2Config()
        self.client = client or MCPClient()
        self._register_local_tools_if_missing()
        self._cache: dict[tuple[str, str], Any] = {}

        # 初始化各模块
        if self.config.enable_adaptive_routing:
            arc = self.config.adaptive_router_config or AdaptiveRouterConfig(
                tau_high_base=self.config.tau_high,
                tau_low_base=self.config.tau_low,
                rho_base=self.config.rho,
            )
            self.adaptive_router = AdaptiveRouter(arc)
        else:
            self.adaptive_router = None

        if self.config.enable_ds_fusion:
            self.ds_engine = DSFusionEngine(
                high_consistency_threshold=self.config.ds_high_consistency_threshold,
                conflict_threshold=self.config.ds_conflict_threshold,
            )
        else:
            self.ds_engine = None

        # 统计
        self._rollback_total: int = 0
        self._disambiguation_total: int = 0

        # 双向校正统计
        self._correction_stats: dict[str, Any] = {
            "total_attempted": 0,
            "llm_success": 0,
            "local_fallback": 0,
            "total_corrected": 0,
            "correction_coverage": 0.0,
        }

        # 本地校正模型（lazy init）
        self._local_corrector: LocalCorrectionModel | None = None
        if self.config.correction_mode in ("local", "hybrid"):
            self._local_corrector = LocalCorrectionModel()

    def _register_local_tools_if_missing(self) -> None:
        local = {
            "chem.molecule_recognize": MCPTool("chem.molecule_recognize", "0.2", molecule_recognize.run),
            "chem.structure_validate": MCPTool("chem.structure_validate", "0.2", structure_validate.run),
            "chem.property_predict": MCPTool("chem.property_predict", "0.2", property_predict.run),
            "chem.web_search": MCPTool("chem.web_search", "0.2", web_search.run),
            "chem.report_synthesize": MCPTool("chem.report_synthesize", "0.2", report_synthesize.run),
        }
        for name, tool in local.items():
            if name not in self.client._tools:
                self.client.register_tool(tool)

    # ------------------------------------------------------------------
    # 步骤 1-2: 分子识别与结构校验（FSM 处理器工厂）
    # ------------------------------------------------------------------

    def _make_recognize_handler(self):
        def handler(ctx: FSMContext) -> StepResult:
            rec = self.client.call("chem.molecule_recognize", {"text": ctx.original_text})
            rec_out = rec.output or {"entities": [], "global_confidence": 0.0}
            entities = list(rec_out.get("entities") or [])
            global_conf = float(rec_out.get("global_confidence") or 0.0)

            ctx.entities = entities
            ctx.global_confidence = global_conf

            success = global_conf >= self.config.fsm_confidence_threshold
            return StepResult(
                step_name="recognizing",
                success=success,
                confidence=global_conf,
                data={"entities": entities, "global_confidence": global_conf},
                needs_disambiguation=not success,
                disambiguation_context=ctx.original_text,
            )
        return handler

    def _make_validate_handler(self):
        def handler(ctx: FSMContext) -> StepResult:
            val = self.client.call("chem.structure_validate", {"entities": ctx.entities})
            val_out = val.output or {"entities": ctx.entities}
            entities = list(val_out.get("entities") or [])
            ctx.entities = entities

            all_flags: list[str] = []
            for e in entities:
                all_flags.extend(list(e.get("ambiguity_flags") or []))
            risk = _risk_score(all_flags)
            ctx.risk_score = risk

            severe = {"invalid_chars", "unbalanced_parentheses", "unbalanced_brackets",
                       "unbalanced_ring_closure"}
            has_severe = bool(severe.intersection(set(all_flags)))
            success = not has_severe

            return StepResult(
                step_name="validating",
                success=success,
                confidence=1.0 - risk,
                data={"entities": entities, "risk_score": risk},
                needs_disambiguation=has_severe,
                disambiguation_context=f"风险标记: {all_flags}",
            )
        return handler

    def _make_extract_handler(self):
        def handler(ctx: FSMContext) -> StepResult:
            # 特征提取隐含在 property_predict 中（内部做 featurization）
            # 这里做预检查
            has_valid_smiles = any(e.get("canonical_smiles") for e in ctx.entities)
            if not has_valid_smiles:
                return StepResult(
                    step_name="extracting",
                    success=False,
                    confidence=0.0,
                    error_message="无可提取特征的SMILES",
                    needs_disambiguation=True,
                )
            return StepResult(
                step_name="extracting",
                success=True,
                confidence=1.0,
                data={"features_ready": True},
            )
        return handler

    def _make_predict_handler(self):
        def handler(ctx: FSMContext) -> StepResult:
            numeric_evidence: list[dict[str, Any]] = []
            uncertainty_intervals: dict[str, tuple[float, float]] = {}

            for ent in ctx.entities:
                smi = ent.get("canonical_smiles")
                if not smi:
                    continue

                severe = {"invalid_chars", "unbalanced_parentheses",
                           "unbalanced_brackets", "unbalanced_ring_closure"}
                flags = set(ent.get("ambiguity_flags") or [])
                if severe.intersection(flags):
                    continue

                cache_key = (smi, ",".join(ctx.properties or []))
                pred_result = self._cache.get(("pred", str(cache_key)))
                if pred_result is None:
                    pred = self.client.call(
                        "chem.property_predict",
                        {"canonical_smiles": smi, "properties": ctx.properties},
                    )
                    pred_result = pred.output or {"predictions": []}
                    self._cache[("pred", str(cache_key))] = pred_result

                for p in list(pred_result.get("predictions") or []):
                    pname = str(p.get("property_name") or "")
                    pval = float(p.get("value") or 0.0)
                    # 使用经验 MAE 作为不确定度
                    emp_uncertainty = _DEFAULT_UNCERTAINTY.get(pname, float(p.get("uncertainty") or 0.1))
                    numeric_evidence.append({
                        "property_name": pname,
                        "value": pval,
                        "unit": str(p.get("unit") or ""),
                        "uncertainty": emp_uncertainty,
                        "model_name": str(p.get("model_name") or ""),
                        "model_version": str(p.get("model_version") or ""),
                    })
                    uncertainty_intervals[pname] = (
                        pval - emp_uncertainty,
                        pval + emp_uncertainty,
                    )

            ctx.numeric_evidence = numeric_evidence
            ctx.uncertainty_intervals = uncertainty_intervals

            success = len(numeric_evidence) > 0
            return StepResult(
                step_name="predicting",
                success=success,
                confidence=0.9 if success else 0.0,
                data={"predictions": numeric_evidence, "uncertainty_intervals": uncertainty_intervals},
                error_message="" if success else "无可用的属性预测结果",
            )
        return handler

    # ------------------------------------------------------------------
    # 双向协同不确定度修正
    # ------------------------------------------------------------------

    def _bidirectional_uncertainty_correction(
        self,
        numeric_evidence: list[dict[str, Any]],
        knowledge_claims: list[str],
        entities: list[dict[str, Any]],
    ) -> list[CorrectedUncertainty]:
        """LLM/本地模型校正不确定度区间。

        支持三种模式：
          - "llm": 调用LLM API + RobustJSONParser（推荐）
          - "local": 纯本地Ridge回归模型
          - "hybrid": 优先LLM，解析失败时fallback到local
        """
        if not self.config.enable_bidirectional:
            return []

        mode = self.config.correction_mode
        n_total = len(numeric_evidence)
        self._correction_stats["total_attempted"] += n_total

        if mode == "local":
            return self._local_correction(numeric_evidence, entities)
        elif mode == "hybrid":
            results = self._llm_correction(numeric_evidence, knowledge_claims, entities)
            n_llm = len(results)
            if n_llm < n_total * 0.5:
                # LLM解析成功率过低，补充local修正
                local_results = self._local_correction(numeric_evidence, entities)
                # 合并且去重
                existing_props = {r.property_name for r in results}
                for lr in local_results:
                    if lr.property_name not in existing_props:
                        results.append(lr)
                        self._correction_stats["local_fallback"] += 1
            self._correction_stats["total_corrected"] += len(results)
            self._correction_stats["correction_coverage"] = (
                self._correction_stats["total_corrected"]
                / max(self._correction_stats["total_attempted"], 1)
            )
            return results
        else:  # "llm"
            results = self._llm_correction(numeric_evidence, knowledge_claims, entities)
            self._correction_stats["llm_success"] += len(results)
            self._correction_stats["total_corrected"] += len(results)
            self._correction_stats["correction_coverage"] = (
                self._correction_stats["total_corrected"]
                / max(self._correction_stats["total_attempted"], 1)
            )
            return results

    def _llm_correction(
        self,
        numeric_evidence: list[dict[str, Any]],
        knowledge_claims: list[str],
        entities: list[dict[str, Any]],
    ) -> list[CorrectedUncertainty]:
        """LLM校正 + RobustJSONParser。"""
        cfg = load_deepseek_config()
        if cfg is None:
            return []

        # 构造给 LLM 的上下文
        numeric_summary = []
        for ne in numeric_evidence:
            pname = ne.get("property_name", "")
            pval = ne.get("value", 0.0)
            punc = ne.get("uncertainty", 0.1)
            prange = _PROPERTY_RANGES.get(pname, (pval - 5 * punc, pval + 5 * punc))
            numeric_summary.append({
                "property": pname,
                "value": pval,
                "uncertainty": punc,
                "lower": pval - punc,
                "upper": pval + punc,
                "physical_range": list(prange),
            })

        system_prompt = (
            "你是一名计算化学专家。小模型对分子属性给出了预测值和基于测试集MAE的不确定度区间。"
            "同时，你可能获得了一些关于该分子官能团、结构特征的知识证据。"
            "请基于这些信息，对小模型的不确定度区间进行修正："
            "如果某属性因分子结构特殊（如强极性基团、共轭体系、金属配位）而可能偏差更大，"
            "请扩大不确定度区间；如果结构简单、预测应更准确，可缩小区间。"
            "输出必须是严格的 JSON 数组，每个元素包含："
            '{"property_name": "...", "corrected_lower": float, "corrected_upper": float, '
            '"rationale": "中文修正理由"}。'
            "不要输出任何非 JSON 内容。"
        )

        user_msg = json.dumps({
            "numeric_predictions": numeric_summary,
            "knowledge_context": knowledge_claims,
            "molecule_entities": [{"smiles": e.get("canonical_smiles", ""),
                                    "flags": e.get("ambiguity_flags", [])}
                                   for e in entities],
        }, ensure_ascii=False)

        try:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_msg},
            ]
            resp = chat_completions(cfg, messages, temperature=0.1)
            text = extract_text(resp).strip()

            # 使用 RobustJSONParser 替代原始 json.loads
            expected_props = [ne.get("property_name", "") for ne in numeric_evidence]
            parsed_items, quality_score, parse_method = parse_llm_correction_response(
                text, expected_properties=expected_props
            )

            if not parsed_items:
                return []

            results: list[CorrectedUncertainty] = []
            for item in parsed_items:
                pname = item.get("property_name", "")
                # 找到原始值
                orig = next((ne for ne in numeric_evidence
                             if ne.get("property_name") == pname), None)
                if orig is None:
                    continue
                orig_val = float(orig.get("value", 0.0))
                orig_unc = float(orig.get("uncertainty", 0.1))

                results.append(CorrectedUncertainty(
                    property_name=pname,
                    original_value=orig_val,
                    original_lower=orig_val - orig_unc,
                    original_upper=orig_val + orig_unc,
                    corrected_lower=float(item.get("corrected_lower", orig_val - orig_unc)),
                    corrected_upper=float(item.get("corrected_upper", orig_val + orig_unc)),
                    correction_rationale=(
                        f"[{parse_method}:q{quality_score:.1f}] "
                        + str(item.get("rationale", ""))
                    ),
                    confidence=0.8 * quality_score,
                ))
            return results
        except Exception:
            return []

    def _local_correction(
        self,
        numeric_evidence: list[dict[str, Any]],
        entities: list[dict[str, Any]],
    ) -> list[CorrectedUncertainty]:
        """本地校正模型：基于RDKit描述符预测不确定度扩展因子。"""
        if self._local_corrector is None:
            self._local_corrector = LocalCorrectionModel()

        # 获取SMILES
        smiles = ""
        for e in entities:
            s = e.get("canonical_smiles", "")
            if s:
                smiles = s
                break

        if not smiles:
            return []

        # 预测各属性扩展因子
        properties = [ne.get("property_name", "") for ne in numeric_evidence]
        factors = self._local_corrector.predict_expansion_factors(smiles, properties)

        results: list[CorrectedUncertainty] = []
        for ne in numeric_evidence:
            pname = ne.get("property_name", "")
            pval = float(ne.get("value", 0.0))
            punc = float(ne.get("uncertainty", 0.1))
            factor = factors.get(pname, 1.0)

            corrected = self._local_corrector.correct_uncertainty(
                property_name=pname,
                value=pval,
                original_uncertainty=punc,
                original_lower=pval - punc,
                original_upper=pval + punc,
                expansion_factor=factor,
            )

            results.append(CorrectedUncertainty(
                property_name=pname,
                original_value=pval,
                original_lower=pval - punc,
                original_upper=pval + punc,
                corrected_lower=corrected["corrected_lower"],
                corrected_upper=corrected["corrected_upper"],
                correction_rationale=corrected["rationale"],
                confidence=0.75,
            ))

        self._correction_stats["local_fallback"] += len(results)
        return results

    # ------------------------------------------------------------------
    # 主管道
    # ------------------------------------------------------------------

    def analyze(
        self,
        text: str,
        properties: list[str] | None = None,
        report_mode: str | None = None,
        injected_knowledge_errors: list[str] | None = None,
    ) -> ExtendedAnalysisResult:
        """执行完整的扩展分析管道。

        Args:
            text: 用户输入文本（可能含 SMILES）。
            properties: 待预测的属性列表。
            report_mode: 报告生成模式。
            injected_knowledge_errors: 人为注入的错误知识声明（用于D-S冲突测试）。

        Returns:
            ExtendedAnalysisResult 包含所有模块的输出。
        """
        if properties is None:
            properties = list(_PROPERTY_RANGES.keys())
        if report_mode is None:
            report_mode = self.config.report_mode

        traces: list[ToolMeta] = []
        fsm_traces: list[FSMTraceRecord] = []
        adaptive_record: AdaptiveRouterRecord | None = None
        rollback_count = 0
        disambiguation_queries: list[str] = []

        # ================================================================
        # 路径 A: 使用 FSM 管道
        # ================================================================
        if self.config.enable_fsm:
            ctx = FSMContext(original_text=text, properties=properties)
            fsm = MCPPipelineFSM(
                max_retries=self.config.fsm_max_retries,
                confidence_threshold=self.config.fsm_confidence_threshold,
                enable_llm_disambiguation=self.config.fsm_enable_llm_disambiguation,
                enable_rollback=self.config.enable_fsm,
            )
            fsm.register_step_handler(FSMState.RECOGNIZING, self._make_recognize_handler())
            fsm.register_step_handler(FSMState.VALIDATING, self._make_validate_handler())
            fsm.register_step_handler(FSMState.EXTRACTING, self._make_extract_handler())
            fsm.register_step_handler(FSMState.PREDICTING, self._make_predict_handler())

            ctx = fsm.run(ctx)

            # 记录 FSM 轨迹
            for (fr, ev, to) in fsm.transition_log:
                fsm_traces.append(FSMTraceRecord(
                    step_name=fr.name.lower(),
                    from_state=fr.name,
                    to_state=to.name,
                    event=ev.name,
                    success=fsm.is_completed,
                    confidence=ctx.global_confidence,
                    rollback_triggered=(to == FSMState.FALLBACK),
                ))

            rollback_count = fsm.rollback_count
            disambiguation_queries = ctx.disambiguation_queries
            self._rollback_total += rollback_count
            self._disambiguation_total += len(disambiguation_queries)

            entities = ctx.entities
            global_conf = ctx.global_confidence
            risk = ctx.risk_score
            numeric_evidence_raw = ctx.numeric_evidence
            uncertainty_intervals_raw = ctx.uncertainty_intervals

        else:
            # ============================================================
            # 路径 B: 传统管道（兼容 v1）
            # ============================================================
            rec = self.client.call("chem.molecule_recognize", {"text": text})
            traces.append(rec.meta)
            rec_out = rec.output or {"entities": [], "global_confidence": 0.0}
            entities = list(rec_out.get("entities") or [])
            global_conf = float(rec_out.get("global_confidence") or 0.0)

            val = self.client.call("chem.structure_validate", {"entities": entities})
            traces.append(val.meta)
            val_out = val.output or {"entities": entities}
            entities = list(val_out.get("entities") or [])

            all_flags: list[str] = []
            for e in entities:
                all_flags.extend(list(e.get("ambiguity_flags") or []))
            risk = _risk_score(all_flags)

            numeric_evidence_raw: list[dict[str, Any]] = []
            uncertainty_intervals_raw: dict[str, tuple[float, float]] = {}

            has_smiles = any(e.get("canonical_smiles") for e in entities)
            if has_smiles and global_conf >= self.config.tau_low:
                for ent in entities:
                    smi = ent.get("canonical_smiles")
                    if not smi:
                        continue
                    severe = {"invalid_chars", "unbalanced_parentheses",
                               "unbalanced_brackets", "unbalanced_ring_closure"}
                    flags = set(ent.get("ambiguity_flags") or [])
                    if severe.intersection(flags):
                        continue
                    cache_key = (smi, ",".join(properties or []))
                    pred_result = self._cache.get(("pred", str(cache_key)))
                    if pred_result is None:
                        pred = self.client.call(
                            "chem.property_predict",
                            {"canonical_smiles": smi, "properties": properties},
                        )
                        traces.append(pred.meta)
                        pred_result = pred.output or {"predictions": []}
                        self._cache[("pred", str(cache_key))] = pred_result

                    for p in list(pred_result.get("predictions") or []):
                        pname = str(p.get("property_name") or "")
                        pval = float(p.get("value") or 0.0)
                        emp_unc = _DEFAULT_UNCERTAINTY.get(pname, float(p.get("uncertainty") or 0.1))
                        numeric_evidence_raw.append({
                            "property_name": pname,
                            "value": pval,
                            "unit": str(p.get("unit") or ""),
                            "uncertainty": emp_unc,
                            "model_name": str(p.get("model_name") or ""),
                            "model_version": str(p.get("model_version") or ""),
                        })
                        uncertainty_intervals_raw[pname] = (pval - emp_unc, pval + emp_unc)

        # ================================================================
        # 自适应路由决策
        # ================================================================
        if self.config.enable_adaptive_routing and self.adaptive_router is not None:
            routing_decision = self.adaptive_router.decide(entities, global_conf, risk)
            route = routing_decision.route
            adaptive_record = AdaptiveRouterRecord(
                route=route,
                confidence=routing_decision.confidence,
                risk=routing_decision.risk,
                tau_high_effective=routing_decision.tau_high_effective,
                tau_low_effective=routing_decision.tau_low_effective,
                rho_effective=routing_decision.rho_effective,
                adjustment_factors=routing_decision.adjustment_factors,
            )
        else:
            # 静态路由（v1 逻辑）
            has_smiles = any(e.get("canonical_smiles") for e in entities)
            if global_conf < self.config.tau_low or not has_smiles:
                route = "knowledge_only"
            elif global_conf >= self.config.tau_high and risk <= self.config.rho:
                route = "pro_enhanced"
            else:
                route = "validate_or_fallback"

        # ================================================================
        # 构建 MoleculeEntity 列表
        # ================================================================
        mol_entities: list[MoleculeEntity] = []
        for e in entities:
            mol_entities.append(MoleculeEntity(
                raw_text=str(e.get("raw_text") or ""),
                canonical_smiles=(str(e.get("canonical_smiles")) if e.get("canonical_smiles") else None),
                confidence=float(e.get("confidence") or 0.0),
                ambiguity_flags=tuple(e.get("ambiguity_flags") or ()),
            ))

        # ================================================================
        # 构建 NumericEvidence（含经验不确定度区间）
        # ================================================================
        numeric_evidence_objs: list[NumericEvidence] = []
        uncertainty_intervals: list[UncertaintyInterval] = []
        default_meta = ToolMeta(
            tool_name="chem.property_predict", tool_version="0.2",
            started_at=datetime.utcnow(), finished_at=datetime.utcnow(), status="ok",
        )

        for ne in numeric_evidence_raw:
            pname = ne.get("property_name", "")
            pval = float(ne.get("value", 0.0))
            punc = float(ne.get("uncertainty", 0.1))
            ent = mol_entities[0] if mol_entities else None
            if ent is None:
                continue

            numeric_evidence_objs.append(NumericEvidence(
                entity=ent,
                property_name=pname,
                value=pval,
                unit=str(ne.get("unit", "")),
                uncertainty=punc,
                model_name=str(ne.get("model_name", "")),
                model_version=str(ne.get("model_version", "")),
                meta=default_meta,
            ))
            uncertainty_intervals.append(UncertaintyInterval(
                property_name=pname,
                value=pval,
                lower_bound=pval - punc,
                upper_bound=pval + punc,
                uncertainty=punc,
                unit=str(ne.get("unit", "")),
            ))

        # ================================================================
        # 知识检索
        # ================================================================
        query = text
        if mol_entities and mol_entities[0].canonical_smiles:
            query = f"{mol_entities[0].canonical_smiles} 分子 性质"
        k = self.client.call("chem.web_search", {"query": query, "properties": properties})
        traces.append(k.meta)
        k_out = k.output or {"results": []}
        knowledge_evidence: list[KnowledgeEvidence] = []
        knowledge_claims: list[str] = []

        # 混入人为注入的错误知识证据（用于D-S冲突测试）
        if injected_knowledge_errors:
            for err_claim in injected_knowledge_errors:
                knowledge_claims.append(err_claim)
                knowledge_evidence.append(KnowledgeEvidence(
                    entity=(mol_entities[0] if mol_entities else None),
                    claim=err_claim,
                    source_url="[injected_error]",
                    published_date=None,
                    reliability=0.15,  # 极低可靠性标记
                    meta=k.meta,
                ))

        for r in list(k_out.get("results") or []):
            claim = str(r.get("claim") or "")
            knowledge_claims.append(claim)
            knowledge_evidence.append(KnowledgeEvidence(
                entity=(mol_entities[0] if mol_entities else None),
                claim=claim,
                source_url=(str(r.get("source_url")) if r.get("source_url") else None),
                published_date=(str(r.get("published_date")) if r.get("published_date") else None),
                reliability=(float(r.get("reliability")) if r.get("reliability") is not None else None),
                meta=k.meta,
            ))

        # ================================================================
        # 双向协同不确定度修正
        # ================================================================
        corrected_uncertainties = self._bidirectional_uncertainty_correction(
            numeric_evidence_raw, knowledge_claims, entities
        )

        # ================================================================
        # D-S 证据理论双通道融合
        # ================================================================
        ds_fusion_records: list[DSFusionRecord] = []
        if self.config.enable_ds_fusion and self.ds_engine is not None:
            for ne in numeric_evidence_raw:
                pname = ne.get("property_name", "")
                pval = float(ne.get("value", 0.0))
                punc = float(ne.get("uncertainty", 0.1))
                prange = _PROPERTY_RANGES.get(pname)
                # 匹配相关知识声明
                matching_claim = ""
                for claim in knowledge_claims:
                    if pname.lower() in claim.lower():
                        matching_claim = claim
                        break

                fusion_result = self.ds_engine.fuse(
                    property_name=pname,
                    numeric_value=pval,
                    numeric_uncertainty=punc,
                    knowledge_claim=matching_claim,
                    property_range=prange,
                )
                ds_fusion_records.append(DSFusionRecord(
                    property_name=pname,
                    numeric_value=pval,
                    fused_belief=fusion_result.fused_belief,
                    fused_disbelief=fusion_result.fused_disbelief,
                    fused_uncertainty=fusion_result.fused_uncertainty,
                    conflict_coefficient=fusion_result.conflict_coefficient,
                    consistency=fusion_result.consistency.value,
                    adjusted_value=fusion_result.adjusted_value,
                    adjusted_uncertainty=fusion_result.adjusted_uncertainty,
                ))

        # ================================================================
        # 冲突检测
        # ================================================================
        conflicts: list[ConflictItem] = []
        for ke in knowledge_evidence:
            text_claim = ke.claim.lower()
            for ne in numeric_evidence_objs:
                if ne.property_name.lower() in text_claim and "冲突" in text_claim:
                    conflicts.append(ConflictItem(
                        summary="知识证据与数值证据可能不一致。",
                        related_property=ne.property_name,
                        numeric=ne,
                        knowledge=ke,
                    ))

        # ================================================================
        # 报告生成
        # ================================================================
        numeric_rows = [
            {"property_name": ne.property_name, "value": ne.value, "unit": ne.unit,
             "uncertainty": ne.uncertainty, "model_name": ne.model_name,
             "model_version": ne.model_version}
            for ne in numeric_evidence_objs
        ]
        knowledge_rows = [
            {"claim": ke.claim, "source_url": ke.source_url,
             "published_date": ke.published_date, "reliability": ke.reliability}
            for ke in knowledge_evidence
        ]
        conflict_rows = [{"summary": c.summary} for c in conflicts]

        # 附加 D-S 融合信息到报告上下文
        ds_summary = ""
        if ds_fusion_records:
            ds_parts = ["D-S证据融合分析："]
            for dsr in ds_fusion_records:
                ds_parts.append(
                    f"  {dsr.property_name}: 融合信念={dsr.fused_belief:.3f}, "
                    f"冲突系数={dsr.conflict_coefficient:.3f}, "
                    f"一致性={dsr.consistency}, 修正不确定度={dsr.adjusted_uncertainty:.4f}"
                )
            ds_summary = "\n".join(ds_parts)

        rep = self.client.call(
            "chem.report_synthesize",
            {
                "entities": [
                    {"raw_text": e.raw_text, "canonical_smiles": e.canonical_smiles,
                     "confidence": e.confidence, "ambiguity_flags": list(e.ambiguity_flags)}
                    for e in mol_entities
                ],
                "numeric_rows": numeric_rows,
                "knowledge_rows": knowledge_rows,
                "conflicts": conflict_rows,
                "mode": report_mode,
            },
        )
        traces.append(rep.meta)
        rep_out = rep.output or {"report": ""}
        report_text = str(rep_out.get("report") or "")
        if ds_summary:
            report_text += "\n\n" + ds_summary

        # ================================================================
        # 记录自适应路由结果
        # ================================================================
        if self.adaptive_router is not None:
            # 根据是否有数值结果判断路由是否成功
            route_success = len(numeric_evidence_raw) > 0
            self.adaptive_router.record_outcome(route, route_success)

        return ExtendedAnalysisResult(
            route=route,
            route_confidence=global_conf,
            route_risk=risk,
            entities=tuple(mol_entities),
            numeric_evidence=tuple(numeric_evidence_objs),
            knowledge_evidence=tuple(knowledge_evidence),
            conflicts=tuple(conflicts),
            tool_traces=tuple(traces),
            report=report_text,
            uncertainty_intervals=tuple(uncertainty_intervals),
            corrected_uncertainties=tuple(corrected_uncertainties),
            ds_fusion_records=tuple(ds_fusion_records),
            fsm_traces=tuple(fsm_traces),
            adaptive_router_record=adaptive_record,
            rollback_count=rollback_count,
            disambiguation_queries=tuple(disambiguation_queries),
        )

    def get_stats(self) -> dict[str, Any]:
        """获取编排器运行统计。"""
        return {
            "total_rollbacks": self._rollback_total,
            "total_disambiguations": self._disambiguation_total,
            "correction_stats": self._correction_stats,
            "adaptive_router": self.adaptive_router.get_stats() if self.adaptive_router else None,
            "config": {
                "enable_fsm": self.config.enable_fsm,
                "enable_adaptive_routing": self.config.enable_adaptive_routing,
                "enable_bidirectional": self.config.enable_bidirectional,
                "enable_ds_fusion": self.config.enable_ds_fusion,
                "correction_mode": self.config.correction_mode,
            },
        }
