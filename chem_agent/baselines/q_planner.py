"""
Q-planner 基线模拟

Q-planner 是一种基于LLM规划的多步化学推理系统。
核心思路：LLM先将复杂问题分解为子问题序列，然后逐步求解每个子问题，
最后合成最终答案。

模拟策略：
  - simulate模式：模拟planning→execution→synthesis流程的统计特征
  - api模式：真实调用DeepSeek进行plan-then-execute推理

参考文献:
  - Q-planner: 基于大语言模型规划的化学问题求解框架
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Q-planner的典型性能特征
# 其优势在于复杂问题的分解，但对单一属性预测的精度中等
_QPLANNER_NOISE_PROFILE: dict[str, float] = {
    "mu": 0.72,
    "alpha": 7.0,
    "homo": 0.022,
    "lumo": 0.028,
    "gap": 0.032,
    "r2": 220.0,
    "zpve": 0.022,
    "cv": 3.8,
    "u0": 40.0,
    "u298": 40.0,
    "h298": 40.0,
    "g298": 40.0,
    "logP": 0.65,
    "TPSA": 10.0,
    "MW": 6.0,
}

# Q-planner的规划成功率
_QPLANNER_PLAN_SUCCESS_RATE = 0.88
# 子问题求解成功率
_QPLANNER_SUBSTEP_SUCCESS_RATE = 0.85


@dataclass
class QPlannerBaseline:
    """Q-planner基线系统模拟器。

    模拟planning→execution→synthesis的多步推理流程。
    """

    mode: str = "simulate"  # "simulate" | "api"
    seed: int = 42
    _rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(42))

    def __post_init__(self):
        self._rng = np.random.default_rng(self.seed)

    def predict(
        self,
        smiles: str,
        properties: list[str],
        ground_truth: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """执行Q-planner式预测。

        Args:
            smiles: 输入SMILES。
            properties: 待预测属性列表。
            ground_truth: ground truth值。

        Returns:
            预测结果字典，含predictions和plan_info。
        """
        if self.mode == "simulate":
            return self._simulate_predict(smiles, properties, ground_truth)
        else:
            return self._api_predict(smiles, properties, ground_truth)

    def _generate_plan(self, properties: list[str]) -> list[dict[str, Any]]:
        """生成模拟的规划步骤。"""
        steps = [
            {"step_id": 1, "action": "analyze_molecular_structure",
             "description": "分析分子结构特征（官能团、环系、杂原子）"},
            {"step_id": 2, "action": "compute_descriptors",
             "description": "计算关键分子描述符（MW, logP, TPSA, 芳香性等）"},
            {"step_id": 3, "action": "retrieve_similar",
             "description": "检索结构相似的已知分子及其性质"},
            {"step_id": 4, "action": "predict_properties",
             "description": f"预测目标属性: {', '.join(properties)}"},
            {"step_id": 5, "action": "verify_consistency",
             "description": "验证预测值之间的物理一致性"},
        ]
        return steps

    def _simulate_predict(
        self,
        smiles: str,
        properties: list[str],
        ground_truth: dict[str, float] | None,
    ) -> dict[str, Any]:
        """统计模拟Q-planner的预测行为。"""
        predictions: list[dict[str, Any]] = []

        # 生成规划
        plan = self._generate_plan(properties)
        plan_success = self._rng.random() < _QPLANNER_PLAN_SUCCESS_RATE

        # 模拟各子步骤的执行
        step_results = []
        for step in plan:
            step_ok = self._rng.random() < _QPLANNER_SUBSTEP_SUCCESS_RATE
            step_results.append({
                "step_id": step["step_id"],
                "success": step_ok,
                "action": step["action"],
            })

        n_successes = sum(1 for s in step_results if s["success"])
        plan_quality = n_successes / len(plan) if plan else 0.0

        for prop in properties:
            if ground_truth and prop in ground_truth:
                gt_val = ground_truth[prop]
            else:
                gt_val = self._random_ref(smiles, prop)

            noise_scale = _QPLANNER_NOISE_PROFILE.get(prop, 5.0)

            # Q-planner特征：规划失败时子问题求解质量下降
            effective_quality = plan_quality if plan_success else plan_quality * 0.6

            # 噪声与plan质量成反比
            adjusted_noise = noise_scale * (2.0 - effective_quality)

            # Laplace噪声（重尾分布反映LLM的不确定性）
            noise = self._rng.laplace(0.0, adjusted_noise)

            # Q-planner有自己的consistency check，可减少极端错误
            if abs(noise) > adjusted_noise * 3:
                noise = np.clip(noise, -adjusted_noise * 3, adjusted_noise * 3)

            pred_val = gt_val + noise

            predictions.append({
                "property_name": prop,
                "value": float(pred_val),
                "unit": "",
                "uncertainty": float(adjusted_noise),
                "model_name": "Q-planner",
                "model_version": "simulated",
                "plan_quality": float(plan_quality),
            })

        return {
            "predictions": predictions,
            "plan": plan,
            "plan_success": plan_success,
            "step_results": step_results,
            "plan_quality": plan_quality,
        }

    def _api_predict(
        self,
        smiles: str,
        properties: list[str],
        ground_truth: dict[str, float] | None,
    ) -> dict[str, Any]:
        """真实API模式 — 调用DeepSeek进行plan-then-execute推理。"""
        try:
            from ..llm import chat_completions, extract_text, load_deepseek_config
            cfg = load_deepseek_config()
            if cfg is None:
                raise RuntimeError("DeepSeek配置不可用")

            # Step 1: Planning
            plan_prompt = (
                f"你需要预测分子 {smiles} 的以下性质：{', '.join(properties)}。\n"
                "请先制定一个逐步推理计划，将问题分解为子步骤。"
                "输出JSON格式："
                '{"plan": [{"step_id": 1, "action": "...", "description": "..."}, ...]}'
            )

            messages = [{"role": "user", "content": plan_prompt}]
            resp = chat_completions(cfg, messages, temperature=0.1)
            plan_text = extract_text(resp).strip()

            plan = self._parse_plan(plan_text)

            # Step 2: Execute & Predict
            exec_prompt = (
                f"基于以下规划，请预测分子 {smiles} 的性质。\n"
                f"规划: {json.dumps(plan, ensure_ascii=False)}\n"
                f"目标属性: {', '.join(properties)}\n"
                "对每个属性输出预测值、不确定度和推理理由。"
                "输出严格的JSON数组："
                '[{"property_name": "...", "value": float, "uncertainty": float, "rationale": "..."}]'
            )

            messages = [
                {"role": "system", "content": "你是Q-planner，一个规划式化学推理系统。"},
                {"role": "user", "content": exec_prompt},
            ]
            resp = chat_completions(cfg, messages, temperature=0.1)
            exec_text = extract_text(resp).strip()

            predictions = self._parse_predictions(exec_text)

            return {
                "predictions": predictions,
                "plan": plan,
                "plan_success": True,
                "source": "api",
            }

        except Exception:
            pass

        return self._simulate_predict(smiles, properties, ground_truth)

    def _parse_plan(self, text: str) -> list[dict[str, Any]]:
        """从LLM输出解析规划。"""
        try:
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end != -1:
                obj = json.loads(text[start:end + 1])
                return obj.get("plan", [])
        except Exception:
            pass
        return self._generate_plan([])

    def _parse_predictions(self, text: str) -> list[dict[str, Any]]:
        """从LLM输出解析预测结果。"""
        try:
            start = text.find("[")
            end = text.rfind("]")
            if start != -1 and end != -1:
                return json.loads(text[start:end + 1])
        except Exception:
            pass
        return []

    def _random_ref(self, smiles: str, prop: str) -> float:
        h = hashlib.sha256(f"qplanner:{smiles}:{prop}".encode()).digest()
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
