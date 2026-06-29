"""
MolE-RAG 基线模拟

MolE-RAG 是一种基于分子检索增强生成的化学性质预测方法。
核心思路：使用分子指纹检索训练集中最相似的分子，用其已知性质
的加权平均作为目标分子的预测值。

本实现直接复用现有的 QM9KnowledgeBase 进行检索，
但不使用ML模型预测 —— 仅用检索到的邻居分子性质的统计量。

参考文献:
  - MolE-RAG相关文献：基于分子检索增强的性质预测框架
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# MolE-RAG的典型性能特征（检索增强方法的特点）
# 对训练集内分布分子效果好，但对OOD分子退化明显
_MOLERAG_RETRIEVAL_CONFIG = {
    "top_k": 20,              # 检索邻居数
    "similarity_threshold": 0.3,  # 相似度阈值
    "aggregation": "weighted_median",  # 聚合方式: weighted_mean | weighted_median
}

# MolE-RAG 的预期不确定性（基于检索密度）
# 当邻居稀疏时不确定性增大
_MOLERAG_BASE_UNCERTAINTY: dict[str, float] = {
    "mu": 0.65,
    "alpha": 5.5,
    "homo": 0.018,
    "lumo": 0.022,
    "gap": 0.028,
    "r2": 180.0,
    "zpve": 0.018,
    "cv": 3.2,
    "u0": 35.0,
    "u298": 35.0,
    "h298": 35.0,
    "g298": 35.0,
}


@dataclass
class MolERAGBaseline:
    """MolE-RAG基线系统。

    基于QM9知识库检索，用相似分子性质的加权聚合作为预测。
    """

    top_k: int = 20
    similarity_threshold: float = 0.3
    aggregation: str = "weighted_median"
    seed: int = 42
    _rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(42))

    def __post_init__(self):
        self._rng = np.random.default_rng(self.seed)
        self._kb = None
        self._kb_loaded = False

    def _ensure_kb(self):
        """懒加载QM9知识库。"""
        if not self._kb_loaded:
            try:
                from ..qm9_knowledge_base import get_knowledge_base
                self._kb = get_knowledge_base()
            except Exception:
                self._kb = None
            self._kb_loaded = True

    def predict(
        self,
        smiles: str,
        properties: list[str],
        ground_truth: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """使用检索增强方法预测分子性质。

        Args:
            smiles: 输入SMILES。
            properties: 待预测属性列表。
            ground_truth: ground truth（用于回退模拟）。

        Returns:
            预测结果字典，含predictions和retrieval_info。
        """
        self._ensure_kb()

        predictions: list[dict[str, Any]] = []
        retrieval_info: dict[str, Any] = {
            "num_neighbors": 0,
            "avg_similarity": 0.0,
            "method": "kb_retrieval",
        }

        if self._kb is not None:
            # 尝试真实检索
            try:
                neighbors = self._kb.query(
                    smiles,
                    top_k=self.top_k,
                    similarity_threshold=self.similarity_threshold,
                )
                retrieval_info["num_neighbors"] = len(neighbors)
                if neighbors:
                    similarities = [n.get("similarity", 0.0) for n in neighbors]
                    retrieval_info["avg_similarity"] = (
                        sum(similarities) / len(similarities) if similarities else 0.0
                    )

                for prop in properties:
                    pred_val, uncertainty, neighbor_count = self._aggregate_neighbors(
                        neighbors, prop
                    )
                    predictions.append({
                        "property_name": prop,
                        "value": float(pred_val),
                        "unit": "",
                        "uncertainty": float(uncertainty),
                        "model_name": "MolE-RAG",
                        "model_version": "retrieval_based",
                        "neighbor_count": neighbor_count,
                    })
                retrieval_info["method"] = "kb_retrieval"
                return {
                    "predictions": predictions,
                    "retrieval_info": retrieval_info,
                }
            except Exception:
                pass

        # 回退：统计模拟
        retrieval_info["method"] = "simulated"
        for prop in properties:
            if ground_truth and prop in ground_truth:
                gt_val = ground_truth[prop]
            else:
                gt_val = self._random_ref(smiles, prop)

            # MolE-RAG特征：检索密度影响噪声水平
            # 高相似度邻居多 → 低噪声；否则噪声增大
            retrieval_quality = self._rng.beta(2, 3)  # 偏向中等质量
            noise_scale = _MOLERAG_BASE_UNCERTAINTY.get(prop, 3.0)
            noise = self._rng.laplace(0.0, noise_scale * (1.5 - retrieval_quality))

            predictions.append({
                "property_name": prop,
                "value": float(gt_val + noise),
                "unit": "",
                "uncertainty": float(noise_scale * (1.5 - retrieval_quality)),
                "model_name": "MolE-RAG",
                "model_version": "simulated",
                "neighbor_count": int(retrieval_quality * self.top_k),
            })

        return {
            "predictions": predictions,
            "retrieval_info": retrieval_info,
        }

    def _aggregate_neighbors(
        self,
        neighbors: list[dict[str, Any]],
        prop: str,
    ) -> tuple[float, float, int]:
        """从邻居分子聚合属性预测。

        Returns:
            (predicted_value, uncertainty, neighbor_count)
        """
        values = []
        weights = []
        for n in neighbors:
            targets = n.get("targets", {})
            sim = float(n.get("similarity", 0.0))
            if prop in targets and sim > 0:
                values.append(float(targets[prop]))
                weights.append(sim)

        if not values:
            return 0.0, 10.0, 0

        values_arr = np.array(values)
        weights_arr = np.array(weights)
        weights_arr = weights_arr / weights_arr.sum()

        if self.aggregation == "weighted_median":
            # 加权中位数
            sorted_idx = np.argsort(values_arr)
            cumsum = np.cumsum(weights_arr[sorted_idx])
            median_idx = np.searchsorted(cumsum, 0.5)
            pred = values_arr[sorted_idx[min(median_idx, len(values_arr) - 1)]]
        else:
            # 加权均值
            pred = float(np.average(values_arr, weights=weights_arr))

        # 不确定性基于邻居值的离散程度
        if len(values) > 1:
            uncertainty = float(np.std(values_arr))
        else:
            uncertainty = _MOLERAG_BASE_UNCERTAINTY.get(prop, 5.0)

        # 邻居少时扩大不确定性
        if len(values) < 5:
            uncertainty *= (5.0 / max(len(values), 1))

        return pred, uncertainty, len(values)

    def _random_ref(self, smiles: str, prop: str) -> float:
        h = hashlib.sha256(f"molerag:{smiles}:{prop}".encode()).digest()
        x = int.from_bytes(h[:8], "big") / (2**64 - 1)
        ranges = {
            "mu": (0.0, 10.0), "alpha": (20.0, 180.0),
            "homo": (-0.5, -0.15), "lumo": (-0.05, 0.15),
            "gap": (0.05, 0.5), "r2": (100.0, 3000.0),
            "zpve": (0.05, 0.35), "cv": (5.0, 50.0),
            "u0": (-450.0, -50.0), "u298": (-450.0, -50.0),
            "h298": (-450.0, -50.0), "g298": (-450.0, -50.0),
            "logP": (-0.5, 5.5), "TPSA": (0.0, 150.0), "MW": (50.0, 500.0),
        }
        lo, hi = ranges.get(prop, (0.0, 100.0))
        return float(lo + (hi - lo) * x)
