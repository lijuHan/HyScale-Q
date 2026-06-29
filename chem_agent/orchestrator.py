from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Iterable

from .evidence import (
    AnalysisResult,
    ConflictItem,
    KnowledgeEvidence,
    MoleculeEntity,
    NumericEvidence,
    ToolMeta,
)
from .mcp import MCPClient, MCPTool
from .skills import molecule_recognize, property_predict, report_synthesize, structure_validate, web_search


def _risk_score(flags: Iterable[str]) -> float:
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


@dataclass(frozen=True)
class RoutingDecision:
    route: str
    confidence: float
    risk: float


class Orchestrator:
    def __init__(
        self,
        client: MCPClient | None = None,
        tau_high: float = 0.85,
        tau_low: float = 0.60,
        rho: float = 0.35,
    ) -> None:
        self.tau_high = tau_high
        self.tau_low = tau_low
        self.rho = rho
        self.client = client or MCPClient()
        self._register_local_tools_if_missing()
        self._cache: dict[tuple[str, str], Any] = {}

    def _register_local_tools_if_missing(self) -> None:
        local = {
            "chem.molecule_recognize": MCPTool("chem.molecule_recognize", "0.1", molecule_recognize.run),
            "chem.structure_validate": MCPTool("chem.structure_validate", "0.1", structure_validate.run),
            "chem.property_predict": MCPTool("chem.property_predict", "0.1", property_predict.run),
            "chem.web_search": MCPTool("chem.web_search", "0.1", web_search.run),
            "chem.report_synthesize": MCPTool("chem.report_synthesize", "0.1", report_synthesize.run),
        }
        for name, tool in local.items():
            if name not in self.client._tools:
                self.client.register_tool(tool)

    def _decide(self, entities: list[dict[str, Any]], global_confidence: float) -> RoutingDecision:
        all_flags: list[str] = []
        has_smiles = False
        for e in entities:
            if e.get("canonical_smiles"):
                has_smiles = True
            all_flags.extend(list(e.get("ambiguity_flags") or []))
        risk = _risk_score(all_flags)

        if global_confidence < self.tau_low or not has_smiles:
            return RoutingDecision(route="knowledge_only", confidence=global_confidence, risk=risk)

        if global_confidence >= self.tau_high and risk <= self.rho:
            return RoutingDecision(route="pro_enhanced", confidence=global_confidence, risk=risk)

        return RoutingDecision(route="validate_or_fallback", confidence=global_confidence, risk=risk)

    def analyze(self, text: str, properties: list[str] | None = None, report_mode: str = "auto") -> AnalysisResult:
        traces: list[ToolMeta] = []
        rec = self.client.call("chem.molecule_recognize", {"text": text})
        traces.append(rec.meta)
        rec_out = rec.output or {"entities": [], "global_confidence": 0.0}
        entities = list(rec_out.get("entities") or [])
        global_conf = float(rec_out.get("global_confidence") or 0.0)

        val = self.client.call("chem.structure_validate", {"entities": entities})
        traces.append(val.meta)
        val_out = val.output or {"entities": entities}
        entities = list(val_out.get("entities") or [])
        decision = self._decide(entities, global_conf)

        mol_entities: list[MoleculeEntity] = []
        for e in entities:
            mol_entities.append(
                MoleculeEntity(
                    raw_text=str(e.get("raw_text") or ""),
                    canonical_smiles=(str(e.get("canonical_smiles")) if e.get("canonical_smiles") else None),
                    confidence=float(e.get("confidence") or 0.0),
                    ambiguity_flags=tuple(e.get("ambiguity_flags") or ()),
                )
            )

        numeric_evidence: list[NumericEvidence] = []
        if decision.route in ("pro_enhanced", "validate_or_fallback"):
            for ent in mol_entities:
                if not ent.canonical_smiles:
                    continue
                severe = {"invalid_chars", "unbalanced_parentheses", "unbalanced_brackets", "unbalanced_ring_closure"}
                if severe.intersection(set(ent.ambiguity_flags)):
                    continue
                cache_key = (ent.canonical_smiles, ",".join(properties or []))
                pred_result = self._cache.get(("pred", str(cache_key)))
                pred_meta = None
                if pred_result is None:
                    pred = self.client.call(
                        "chem.property_predict",
                        {"canonical_smiles": ent.canonical_smiles, "properties": properties},
                    )
                    traces.append(pred.meta)
                    pred_result = pred.output or {"predictions": []}
                    pred_meta = pred.meta
                    self._cache[("pred", str(cache_key))] = (pred_result, pred_meta)
                else:
                    pred_result, pred_meta = pred_result
                    if pred_meta is not None:
                        traces.append(replace(pred_meta, extra={"cache": "hit"}))

                for p in list(pred_result.get("predictions") or []):
                    numeric_evidence.append(
                        NumericEvidence(
                            entity=ent,
                            property_name=str(p.get("property_name") or ""),
                            value=float(p.get("value") or 0.0),
                            unit=str(p.get("unit") or ""),
                            uncertainty=(float(p.get("uncertainty")) if p.get("uncertainty") is not None else None),
                            model_name=str(p.get("model_name") or ""),
                            model_version=(str(p.get("model_version")) if p.get("model_version") else None),
                            meta=pred_meta,
                        )
                    )

        query = text
        if mol_entities and mol_entities[0].canonical_smiles:
            query = f"{mol_entities[0].canonical_smiles} 分子 性质"
        k = self.client.call("chem.web_search", {"query": query})
        traces.append(k.meta)
        k_out = k.output or {"results": []}
        knowledge_evidence: list[KnowledgeEvidence] = []
        for r in list(k_out.get("results") or []):
            knowledge_evidence.append(
                KnowledgeEvidence(
                    entity=(mol_entities[0] if mol_entities else None),
                    claim=str(r.get("claim") or ""),
                    source_url=(str(r.get("source_url")) if r.get("source_url") else None),
                    published_date=(str(r.get("published_date")) if r.get("published_date") else None),
                    reliability=(float(r.get("reliability")) if r.get("reliability") is not None else None),
                    meta=k.meta,
                )
            )

        conflicts: list[ConflictItem] = []
        for ke in knowledge_evidence:
            text_claim = ke.claim.lower()
            for ne in numeric_evidence:
                if ne.property_name.lower() in text_claim and "冲突" in text_claim:
                    conflicts.append(
                        ConflictItem(
                            summary="知识证据与数值证据可能不一致。",
                            related_property=ne.property_name,
                            numeric=ne,
                            knowledge=ke,
                        )
                    )

        numeric_rows = [
            {
                "property_name": ne.property_name,
                "value": ne.value,
                "unit": ne.unit,
                "uncertainty": ne.uncertainty,
                "model_name": ne.model_name,
                "model_version": ne.model_version,
            }
            for ne in numeric_evidence
        ]
        knowledge_rows = [
            {
                "claim": ke.claim,
                "source_url": ke.source_url,
                "published_date": ke.published_date,
                "reliability": ke.reliability,
            }
            for ke in knowledge_evidence
        ]
        conflict_rows = [{"summary": c.summary} for c in conflicts]
        rep = self.client.call(
            "chem.report_synthesize",
            {
                "entities": [
                    {
                        "raw_text": e.raw_text,
                        "canonical_smiles": e.canonical_smiles,
                        "confidence": e.confidence,
                        "ambiguity_flags": list(e.ambiguity_flags),
                    }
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

        return AnalysisResult(
            route=decision.route,
            route_confidence=decision.confidence,
            route_risk=decision.risk,
            entities=tuple(mol_entities),
            numeric_evidence=tuple(numeric_evidence),
            knowledge_evidence=tuple(knowledge_evidence),
            conflicts=tuple(conflicts),
            tool_traces=tuple(traces),
            report=str(rep_out.get("report") or ""),
        )
