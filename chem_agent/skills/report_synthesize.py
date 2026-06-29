from __future__ import annotations

import json
from typing import Any

from ..llm import chat_completions, extract_text, load_deepseek_config


def _format_numeric_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "无可用数值预测结果。"
    header = ["属性", "数值", "单位", "不确定度", "模型"]
    lines = ["\t".join(header)]
    for r in rows:
        lines.append(
            "\t".join(
                [
                    str(r.get("property_name") or ""),
                    str(r.get("value") or ""),
                    str(r.get("unit") or ""),
                    str(r.get("uncertainty") or ""),
                    f'{r.get("model_name") or ""}@{r.get("model_version") or ""}',
                ]
            )
        )
    return "\n".join(lines)


def run(input_data: dict[str, Any]) -> dict[str, Any]:
    entities = list(input_data.get("entities") or [])
    numeric_rows = list(input_data.get("numeric_rows") or [])
    knowledge_rows = list(input_data.get("knowledge_rows") or [])
    conflicts = list(input_data.get("conflicts") or [])
    mode = str(input_data.get("mode") or "auto").lower()

    cfg = load_deepseek_config()
    if mode in ("auto", "llm") and cfg is not None:
        system_prompt = (
            "你是一名化学信息学与药物化学方向的学术写作助手。"
            "请基于给定的结构化证据生成“学术风格”的分子分析报告。"
            "涉及数值的部分必须严格引用 numeric_rows 中的 value 与 unit，不得改写、推断或补全未给出的数值。"
            "若缺失单位（unit为空），仅按原样呈现，不要自行补单位。"
            "知识性结论仅可引用 knowledge_rows 的 claim，不要编造来源。"
            "输出中文，结构清晰，包含：概述、数值结果汇总（表格或列表）、解释与讨论、局限性与不确定度。"
        )
        user_payload = {
            "entities": entities,
            "numeric_rows": numeric_rows,
            "knowledge_rows": knowledge_rows,
            "conflicts": conflicts,
        }
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ]
        try:
            resp = chat_completions(cfg, messages, temperature=0.2)
            text = extract_text(resp).strip()
            if text:
                return {"report": text}
        except Exception:
            pass

    ent_txt = "；".join(
        [
            f'{e.get("raw_text") or ""}' + (f'（SMILES={e.get("canonical_smiles")}）' if e.get("canonical_smiles") else "")
            for e in entities
        ]
    )
    if not ent_txt:
        ent_txt = "未识别到明确分子实体。"

    report_parts: list[str] = []
    report_parts.append("分子实体识别结果：")
    report_parts.append(ent_txt)
    report_parts.append("")
    report_parts.append("属性预测（数值证据）：")
    report_parts.append(_format_numeric_table(numeric_rows))
    report_parts.append("")
    report_parts.append("知识补充（检索证据）：")
    if knowledge_rows:
        for k in knowledge_rows:
            report_parts.append(f'- {k.get("claim")}')
    else:
        report_parts.append("无可用检索证据。")

    if conflicts:
        report_parts.append("")
        report_parts.append("一致性冲突提示：")
        for c in conflicts:
            report_parts.append(f'- {c.get("summary")}')

    return {"report": "\n".join(report_parts).strip()}
