"""
外部SOTA基线对比模块 (External SOTA Baseline Comparison)

支持的基线系统：
  - ChemCrow: LLM+Tool链式推理（ReAct范式）
  - MolE-RAG: 分子检索增强生成
  - Q-planner: 规划式多步推理

用法:
    from chem_agent.baselines import (
        ChemCrowBaseline,
        MolERAGBaseline,
        QPlannerBaseline,
        run_baseline_comparison,
    )
"""

from .chemcrow import ChemCrowBaseline
from .mole_rag import MolERAGBaseline
from .q_planner import QPlannerBaseline
from .runner import run_baseline_comparison

__all__ = [
    "ChemCrowBaseline",
    "MolERAGBaseline",
    "QPlannerBaseline",
    "run_baseline_comparison",
]
