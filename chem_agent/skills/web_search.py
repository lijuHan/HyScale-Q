"""
知识检索技能 —— 基于 QM9 真实知识库查询分子化学知识。

通过 RDKit Morgan 指纹在 QM9 数据集中检索结构相似分子，
返回基于邻居属性统计的化学知识声明，替代原桩实现。
"""
from __future__ import annotations

import re
from typing import Any

from ..qm9_knowledge_base import search_knowledge


def _extract_smiles_from_query(query: str) -> str | None:
    """从查询字符串中提取 SMILES。"""
    # 匹配 SMILES 子串
    m = re.search(r"([A-Za-z0-9@\[\]\(\)=#$%+\-\\/\.]{3,})", query)
    if m:
        return m.group(1)
    return None


def run(input_data: dict[str, Any]) -> dict[str, Any]:
    query = str(input_data.get("query") or "")
    properties = input_data.get("properties")

    if not query:
        return {"results": []}

    # 尝试从查询中提取 SMILES
    smiles = _extract_smiles_from_query(query)

    if not smiles:
        return {"results": [{
            "claim": f"无法从查询中提取有效的SMILES: \"{query[:80]}\"",
            "source_url": None,
            "published_date": None,
            "reliability": 0.1,
        }]}

    # 查询 QM9 知识库
    try:
        results = search_knowledge(smiles, properties=properties)
    except Exception as e:
        return {"results": [{
            "claim": f"知识库查询异常: {e}",
            "source_url": None,
            "published_date": None,
            "reliability": 0.0,
        }]}

    return {"results": results}
