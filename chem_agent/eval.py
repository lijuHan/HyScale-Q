from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

from .llm import chat_completions, extract_text, load_deepseek_config
from .orchestrator import Orchestrator


@dataclass(frozen=True)
class EvalItem:
    text: str
    expected_smiles: str | None
    expected_route: str | None
    properties: dict[str, float] | None


def _load_jsonl(path: Path) -> list[EvalItem]:
    items: list[EvalItem] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        items.append(
            EvalItem(
                text=str(obj.get("text") or ""),
                expected_smiles=(str(obj.get("expected_smiles")) if obj.get("expected_smiles") else None),
                expected_route=(str(obj.get("expected_route")) if obj.get("expected_route") else None),
                properties=(dict(obj.get("properties")) if isinstance(obj.get("properties"), dict) else None),
            )
        )
    return items


def _demo_items() -> list[EvalItem]:
    return [
        EvalItem(
            text="请分析该分子：CC(=O)OC1=CC=CC=C1C(=O)O 的logP与TPSA。",
            expected_smiles="CC(=O)OC1=CC=CC=C1C(=O)O",
            expected_route="pro_enhanced",
            properties=None,
        ),
        EvalItem(
            text="阿司匹林的性质和用途是什么？",
            expected_smiles=None,
            expected_route="knowledge_only",
            properties=None,
        ),
        EvalItem(
            text="给出[Fe]C1=CC=CC=C1 的性质预测。",
            expected_smiles="[Fe]C1=CC=CC=C1",
            expected_route="validate_or_fallback",
            properties=None,
        ),
        EvalItem(
            text="分子SMILES: C1CC 的预测。",
            expected_smiles="C1CC",
            expected_route="validate_or_fallback",
            properties=None,
        ),
        EvalItem(
            text="SMILES: CCO.CN 计算logP。",
            expected_smiles="CCO.CN",
            expected_route="validate_or_fallback",
            properties=None,
        ),
    ]


def _mae_rmse(pairs: list[tuple[float, float]]) -> tuple[float | None, float | None]:
    if not pairs:
        return None, None
    errs = [abs(p - t) for p, t in pairs]
    mae = sum(errs) / len(errs)
    rmse = math.sqrt(sum((p - t) ** 2 for p, t in pairs) / len(pairs))
    return mae, rmse


def _latency_ms(meta: Any) -> float | None:
    started = getattr(meta, "started_at", None)
    finished = getattr(meta, "finished_at", None)
    if started is None or finished is None:
        return None
    delta = finished - started
    if not isinstance(delta, timedelta):
        return None
    return delta.total_seconds() * 1000.0


def _num_candidates(x: float) -> list[str]:
    s = str(x)
    outs = {s}
    for d in (6, 4, 3, 2, 1, 0):
        outs.add(f"{x:.{d}f}".rstrip("0").rstrip("."))
    return [o for o in outs if o]


_NUM_RE = re.compile(r"(?<![A-Za-z\[\]])(?P<num>\d+(?:\.\d+)?)")


def _extract_numbers(text: str) -> list[float]:
    out: list[float] = []
    for m in _NUM_RE.finditer(text):
        s = m.group("num")
        start = m.start("num")
        end = m.end("num")
        prev_ch = text[start - 1] if start > 0 else ""
        next_ch = text[end] if end < len(text) else ""
        try:
            x = float(s)
        except ValueError:
            continue
        if prev_ch in ("^", "@"):
            continue
        if x.is_integer() and 0 <= x <= 20 and len(s) <= 2:
            if (prev_ch in ("", "\n", "\r", "\t", " ")) and (next_ch in (".", ")", "）", "、", ":", "：", "]", " ")):
                continue
        out.append(x)
    return out


def _parse_json_object(text: str) -> Any:
    if not text:
        return None
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    segment = text[start : end + 1]
    try:
        return json.loads(segment)
    except Exception:
        return None


def _structure_score(text: str) -> float:
    if not text:
        return 0.0
    required = ["概述", "数值", "讨论", "局限"]
    hit = sum(1 for r in required if r in text)
    return hit / float(len(required))


def _numeric_hallucination_rate(report_text: str, numeric_rows: list[Any], knowledge_claims: list[str]) -> float | None:
    nums = _extract_numbers(report_text)
    if not nums:
        return 0.0
    allowed: list[float] = []
    for r in numeric_rows:
        try:
            allowed.append(float(r.value))
        except Exception:
            pass
        try:
            if r.uncertainty is not None:
                allowed.append(float(r.uncertainty))
        except Exception:
            pass

    for claim in knowledge_claims:
        allowed.extend(_extract_numbers(str(claim)))

    if not allowed:
        return 1.0

    bad = 0
    for x in nums:
        ok = False
        for a in allowed:
            if abs(x - a) <= 1e-3:
                ok = True
                break
        if not ok:
            bad += 1
    return bad / float(len(nums))


def run_eval(items: list[EvalItem], properties: list[str] | None = None, report_mode: str = "auto") -> dict[str, Any]:
    orch = Orchestrator()

    n = 0
    smiles_hit = 0
    route_hit = 0
    route_total = 0
    smiles_total = 0
    prop_pairs: dict[str, list[tuple[float, float]]] = {}
    numeric_covered = 0
    knowledge_covered = 0
    conflict_samples = 0
    numeric_value_count = 0
    unit_missing_count = 0
    unitless_ok = {"logP"}
    tool_counts: dict[str, int] = {}
    tool_errors: dict[str, int] = {}
    tool_latency_sum: dict[str, float] = {}
    tool_latency_n: dict[str, int] = {}
    route_conf_by_route: dict[str, list[float]] = {}
    route_risk_by_route: dict[str, list[float]] = {}
    numeric_in_report_hit = 0
    numeric_in_report_total = 0
    structure_score_sum = 0.0
    report_len_sum = 0
    halluc_rate_sum = 0.0
    halluc_rate_n = 0

    for it in items:
        n += 1
        res = orch.analyze(it.text, properties=properties, report_mode=report_mode)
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

        route_conf_by_route.setdefault(predicted_route, []).append(float(getattr(res, "route_confidence", 0.0)))
        route_risk_by_route.setdefault(predicted_route, []).append(float(getattr(res, "route_risk", 0.0)))

        if res.numeric_evidence:
            numeric_covered += 1
        if res.knowledge_evidence:
            knowledge_covered += 1
        if res.conflicts:
            conflict_samples += 1
        numeric_value_count += len(res.numeric_evidence)
        unit_missing_count += sum(
            1
            for ne in res.numeric_evidence
            if (ne.unit is None or str(ne.unit) == "") and str(ne.property_name) not in unitless_ok
        )

        report_text = str(getattr(res, "report", "") or "")
        report_len_sum += len(report_text)
        structure_score_sum += _structure_score(report_text)
        hr = _numeric_hallucination_rate(
            report_text,
            list(res.numeric_evidence),
            [str(ke.claim) for ke in getattr(res, "knowledge_evidence", ())],
        )
        if hr is not None:
            halluc_rate_sum += float(hr)
            halluc_rate_n += 1
        for ne in res.numeric_evidence:
            numeric_in_report_total += 1
            p_name = str(ne.property_name)
            if p_name and p_name not in report_text:
                continue
            if any(cand in report_text for cand in _num_candidates(float(ne.value))):
                numeric_in_report_hit += 1

        for meta in getattr(res, "tool_traces", ()):
            name = str(getattr(meta, "tool_name", "unknown"))
            tool_counts[name] = tool_counts.get(name, 0) + 1
            if str(getattr(meta, "status", "")) == "error":
                tool_errors[name] = tool_errors.get(name, 0) + 1
            lat = _latency_ms(meta)
            if lat is not None:
                tool_latency_sum[name] = tool_latency_sum.get(name, 0.0) + float(lat)
                tool_latency_n[name] = tool_latency_n.get(name, 0) + 1

        if it.properties:
            for p_name, gt in it.properties.items():
                for ne in res.numeric_evidence:
                    if ne.property_name == p_name:
                        prop_pairs.setdefault(p_name, []).append((ne.value, float(gt)))
                        break

    prop_metrics: dict[str, Any] = {}
    for p_name, pairs in prop_pairs.items():
        mae, rmse = _mae_rmse(pairs)
        prop_metrics[p_name] = {"mae": mae, "rmse": rmse, "n": len(pairs)}

    tool_stats: dict[str, Any] = {}
    for name, cnt in sorted(tool_counts.items(), key=lambda x: x[0]):
        err = tool_errors.get(name, 0)
        lat_n = tool_latency_n.get(name, 0)
        lat_avg = (tool_latency_sum.get(name, 0.0) / lat_n) if lat_n else None
        tool_stats[name] = {
            "calls": cnt,
            "error_rate": (err / cnt) if cnt else None,
            "avg_latency_ms": lat_avg,
        }

    route_stats: dict[str, Any] = {}
    for r, vals in sorted(route_conf_by_route.items(), key=lambda x: x[0]):
        conf_avg = (sum(vals) / len(vals)) if vals else None
        risks = route_risk_by_route.get(r, [])
        risk_avg = (sum(risks) / len(risks)) if risks else None
        route_stats[r] = {"avg_confidence": conf_avg, "avg_risk": risk_avg, "n": len(vals)}

    return {
        "n_samples": n,
        "smiles_accuracy": (smiles_hit / smiles_total) if smiles_total else None,
        "routing_accuracy": (route_hit / route_total) if route_total else None,
        "numeric_coverage": (numeric_covered / n) if n else None,
        "knowledge_coverage": (knowledge_covered / n) if n else None,
        "conflict_rate": (conflict_samples / n) if n else None,
        "avg_numeric_values_per_sample": (numeric_value_count / n) if n else None,
        "unit_missing_rate_in_numeric": (unit_missing_count / numeric_value_count) if numeric_value_count else None,
        "numeric_value_in_report_recall": (
            (numeric_in_report_hit / numeric_in_report_total) if numeric_in_report_total else None
        ),
        "avg_structure_score": (structure_score_sum / n) if n else None,
        "avg_report_length_chars": (report_len_sum / n) if n else None,
        "avg_numeric_hallucination_rate": (halluc_rate_sum / halluc_rate_n) if halluc_rate_n else None,
        "tool_stats": tool_stats,
        "route_stats": route_stats,
        "property_metrics": prop_metrics,
    }


def run_eval_llm_only(items: list[EvalItem], properties: list[str] | None = None) -> dict[str, Any]:
    cfg = load_deepseek_config()
    if cfg is None:
        raise SystemExit("未配置DEEPSEEK_API_KEY，无法运行 LLM-only 评估。")

    props = properties
    if props is None:
        for it in items:
            if it.properties:
                props = list(it.properties.keys())
                break
    if not props:
        return {"n_samples": 0, "property_metrics": {}}

    n = 0
    smiles_total = 0
    smiles_hit = 0
    numeric_covered = 0
    prop_pairs: dict[str, list[tuple[float, float]]] = {}
    debug_shown = 0

    system_prompt = (
        "你是一名化学信息学领域的模型。"
        "根据用户给出的分子SMILES和待预测性质名称，直接给出这些性质的数值预测。"
        "输出必须是单行JSON，不能包含其他任何说明文字。"
        "JSON格式示例："
        '{"smiles":"CCO","properties":{"mu":1.23,"alpha":4.56}}'
        "其中properties的键为性质名称，值为对应的数值。"
    )

    for it in items:
        n += 1
        smi = it.expected_smiles or ""
        prop_str = ",".join(props)
        user_text = f"分子SMILES: {smi}。需要预测的性质: {prop_str}。请只按照上述JSON格式输出一行结果。"
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ]
        try:
            resp = chat_completions(cfg, messages, temperature=0.0)
            text = extract_text(resp)
        except Exception as e:
            print("LLM error:", repr(e))
            text = ""

        if debug_shown < 3:
            print(json.dumps({"llm_user": user_text, "llm_raw": text}, ensure_ascii=False))
            debug_shown += 1

        obj = _parse_json_object(text)
        pred_smiles = None
        pred_props: dict[str, Any] = {}
        if isinstance(obj, dict):
            if isinstance(obj.get("smiles"), str):
                pred_smiles = obj["smiles"]
            raw_props: dict[str, Any] = {}
            if isinstance(obj.get("properties"), dict):
                raw_props = dict(obj["properties"])
            else:
                raw_props = {k: v for k, v in obj.items() if k != "smiles"}
            tmp: dict[str, Any] = {}
            for k, v in raw_props.items():
                if isinstance(v, (int, float)):
                    tmp[k] = v
                else:
                    try:
                        tmp[k] = float(v)
                    except Exception:
                        continue
            pred_props = tmp
            if not any(p in pred_props for p in props):
                nums = _extract_numbers(text)
                pred_props = {}
                for name, val in zip(props, nums, strict=False):
                    pred_props[name] = val
        else:
            nums = _extract_numbers(text)
            pred_props = {}
            for name, val in zip(props, nums, strict=False):
                pred_props[name] = val

        if it.expected_smiles is not None:
            smiles_total += 1
            if pred_smiles == it.expected_smiles:
                smiles_hit += 1

        hit_any = False
        if it.properties:
            for p_name in props:
                if p_name not in it.properties:
                    continue
                gt = it.properties[p_name]
                val = pred_props.get(p_name)
                try:
                    v = float(val)
                except Exception:
                    continue
                hit_any = True
                prop_pairs.setdefault(p_name, []).append((v, float(gt)))
        if hit_any:
            numeric_covered += 1

    prop_metrics: dict[str, Any] = {}
    for p_name, pairs in prop_pairs.items():
        mae, rmse = _mae_rmse(pairs)
        prop_metrics[p_name] = {"mae": mae, "rmse": rmse, "n": len(pairs)}

    return {
        "n_samples": n,
        "smiles_accuracy": (smiles_hit / smiles_total) if smiles_total else None,
        "numeric_coverage": (numeric_covered / n) if n else None,
        "property_metrics": prop_metrics,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--properties", type=str, default=None)
    parser.add_argument("--mode", type=str, default="auto")
    parser.add_argument("--compare_llm", action="store_true")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--llm_only", action="store_true")
    args = parser.parse_args(argv)

    props = None
    if args.properties:
        props = [p.strip() for p in args.properties.split(",") if p.strip()]

    if args.demo:
        items = _demo_items()
    elif args.dataset:
        items = _load_jsonl(Path(args.dataset))
        if args.max_samples is not None and int(args.max_samples) > 0:
            items = items[: int(args.max_samples)]
    else:
        raise SystemExit("需要指定 --demo 或 --dataset")

    if args.compare_llm:
        llm_summary = run_eval(items, properties=props, report_mode="llm")
        tpl_summary = run_eval(items, properties=props, report_mode="template")
        diff: dict[str, Any] = {}
        keys = [
            "routing_accuracy",
            "numeric_coverage",
            "knowledge_coverage",
            "conflict_rate",
            "numeric_value_in_report_recall",
            "avg_structure_score",
            "avg_report_length_chars",
            "avg_numeric_hallucination_rate",
        ]
        for k in keys:
            a = llm_summary.get(k)
            b = tpl_summary.get(k)
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                diff[k] = a - b
            else:
                diff[k] = None
        out = {"llm": llm_summary, "template": tpl_summary, "delta_llm_minus_template": diff}
        print(json.dumps(out, ensure_ascii=False, indent=2))
    elif args.llm_only:
        summary = run_eval_llm_only(items, properties=props)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        summary = run_eval(items, properties=props, report_mode=str(args.mode))
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
