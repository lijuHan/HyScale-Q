"""
双向协同不确定度修正模块 (Uncertainty Correction Module)

提供两种校正方式：
  - LLM-based: 调用大模型API修正不确定度区间（含鲁棒JSON解析）
  - Local: 本地轻量级Ridge回归模型，基于分子描述符预测不确定性扩展因子

用法:
    from chem_agent.correction import LocalCorrectionModel, RobustJSONParser
"""

from .local_corrector import LocalCorrectionModel
from .robust_json_parser import RobustJSONParser, parse_llm_correction_response

__all__ = [
    "LocalCorrectionModel",
    "RobustJSONParser",
    "parse_llm_correction_response",
]
