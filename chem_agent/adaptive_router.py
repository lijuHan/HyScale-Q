"""
自适应动态路由模块 (Adaptive Dynamic Router)

在原有静态阈值路由基础上，引入基于历史调用成功率和分子特征的动态权重更新。

核心机制：
  1. HistoryTracker: 跟踪每条路由的历史成功/失败记录。
  2. AdaptiveRouter: 结合分子特征（含金属、环闭合状态等）和历史表现，
     使用指数加权移动平均（EWMA）动态调整 tau_high, tau_low, rho 阈值。

理论依据：
  - 当某条路由近期失败率增高时，自动降低该路由的阈值，
    使更多样本被分流到其他通道。
  - 含金属原子的分子通常更复杂，应更保守地路由。
  - 存在未闭合环的分子结构可能不完整，需要更谨慎的判断。
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# 历史追踪器
# ---------------------------------------------------------------------------

@dataclass
class RouteRecord:
    """单条路由的历史记录。"""
    total: int = 0
    successes: int = 0
    ewma_failure_rate: float = 0.0  # 指数加权移动平均失败率

    def update(self, success: bool, alpha: float = 0.1) -> None:
        """用 EWMA 更新失败率。alpha 越大，近期样本权重越高。"""
        self.total += 1
        if success:
            self.successes += 1
        instant = 0.0 if success else 1.0
        self.ewma_failure_rate = (
            alpha * instant + (1.0 - alpha) * self.ewma_failure_rate
        )

    @property
    def success_rate(self) -> float:
        if self.total == 0:
            return 1.0
        return self.successes / self.total


class HistoryTracker:
    """全局路由历史追踪器。"""

    def __init__(self, alpha: float = 0.1, window_size: int = 100):
        self.alpha = alpha
        self.window_size = window_size
        self.routes: dict[str, RouteRecord] = defaultdict(RouteRecord)
        self._recent: list[tuple[str, bool]] = []  # (route, success)

    def record(self, route: str, success: bool) -> None:
        self.routes[route].update(success, alpha=self.alpha)
        self._recent.append((route, success))
        if len(self._recent) > self.window_size:
            self._recent = self._recent[-self.window_size:]

    def recent_success_rate(self, route: str | None = None) -> float:
        """获取近期（窗口内）成功率。"""
        if route is None:
            if not self._recent:
                return 1.0
            return sum(1 for _, s in self._recent if s) / len(self._recent)
        relevant = [s for r, s in self._recent if r == route]
        if not relevant:
            return 1.0
        return sum(1 for s in relevant if s) / len(relevant)

    def ewma_failure_rate(self, route: str) -> float:
        return self.routes[route].ewma_failure_rate


# ---------------------------------------------------------------------------
# 自适应路由器
# ---------------------------------------------------------------------------

@dataclass
class AdaptiveRoutingDecision:
    """自适应路由决策。"""
    route: str
    confidence: float
    risk: float
    tau_high_effective: float   # 实际使用的阈值（调整后）
    tau_low_effective: float
    rho_effective: float
    adjustment_factors: dict[str, float]  # 各类调整因子


@dataclass
class AdaptiveRouterConfig:
    """自适应路由器配置。"""
    # 基础阈值（与原有静态路由兼容）
    tau_high_base: float = 0.85
    tau_low_base: float = 0.60
    rho_base: float = 0.35

    # EWMA 参数
    ewma_alpha: float = 0.1
    history_window: int = 100

    # 调整幅度上限
    max_adjustment: float = 0.15  # 阈值最多偏移 ±0.15

    # 分子特征调整权重
    metal_penalty: float = 0.08   # 含金属时提高 tau_high（更保守）
    ring_closure_penalty: float = 0.05  # 未闭合环时提高 tau_high
    mixture_penalty: float = 0.03  # 可能为混合物时提高 tau_high

    # 历史成功率对阈值的调整系数
    history_influence: float = 0.5  # 历史成功率的影响强度

    # 自适应开关
    enabled: bool = True


class AdaptiveRouter:
    """自适应动态路由器。

    根据历史调用成功率和分子特征，动态调整进入各通道的阈值参数。
    """

    def __init__(self, config: AdaptiveRouterConfig | None = None):
        self.config = config or AdaptiveRouterConfig()
        self.history = HistoryTracker(
            alpha=self.config.ewma_alpha,
            window_size=self.config.history_window,
        )

    def _molecule_feature_adjustments(
        self, entities: list[dict[str, Any]]
    ) -> dict[str, float]:
        """基于分子特征计算阈值调整量。

        Returns:
            字典，键为特征名，值为调整量（正数表示提高阈值/更保守）。
        """
        adjustments: dict[str, float] = {"metal": 0.0, "ring_closure": 0.0, "mixture": 0.0}

        all_flags: set[str] = set()
        for e in entities:
            flags = e.get("ambiguity_flags") or []
            all_flags.update(flags)

        if "contains_metal" in all_flags:
            adjustments["metal"] = self.config.metal_penalty
        if "unbalanced_ring_closure" in all_flags:
            adjustments["ring_closure"] = self.config.ring_closure_penalty
        if "possible_mixture" in all_flags:
            adjustments["mixture"] = self.config.mixture_penalty

        return adjustments

    def _history_adjustment(self, route: str | None = None) -> float:
        """基于历史成功率计算阈值调整量。

        Returns:
            正数表示历史表现差，需要更保守（提高 tau_high）；负数反之。
        """
        if not self.config.enabled:
            return 0.0

        recent_rate = self.history.recent_success_rate(route)
        # 如果近期成功率低于 0.7，提高阈值（更保守）
        # 如果高于 0.95，可以略微降低阈值
        target = 0.85  # 目标成功率
        deviation = target - recent_rate
        adjustment = deviation * self.config.history_influence
        return max(-self.config.max_adjustment, min(self.config.max_adjustment, adjustment))

    def decide(
        self,
        entities: list[dict[str, Any]],
        global_confidence: float,
        risk: float,
        route_hint: str | None = None,
    ) -> AdaptiveRoutingDecision:
        """自适应路由决策。

        Args:
            entities: 分子实体列表（含 ambiguity_flags）。
            global_confidence: 全局置信度。
            risk: 风险评分（由 _risk_score 计算）。
            route_hint: 预期的路由（用于历史追踪）。

        Returns:
            AdaptiveRoutingDecision 包含最终路由和有效阈值。
        """
        # 1. 计算分子特征调整
        mol_adjustments = self._molecule_feature_adjustments(entities)
        mol_adjustment_total = sum(mol_adjustments.values())

        # 2. 计算历史调整
        hist_adjustment = self._history_adjustment(route_hint)

        # 3. 合成有效阈值
        total_adjustment = mol_adjustment_total + hist_adjustment
        total_adjustment = max(
            -self.config.max_adjustment,
            min(self.config.max_adjustment, total_adjustment),
        )

        tau_high_eff = self.config.tau_high_base + total_adjustment
        tau_low_eff = self.config.tau_low_base + total_adjustment * 0.5
        rho_eff = self.config.rho_base - total_adjustment * 0.3

        # 边界保护
        tau_high_eff = max(0.65, min(0.98, tau_high_eff))
        tau_low_eff = max(0.35, min(0.80, tau_low_eff))
        rho_eff = max(0.10, min(0.60, rho_eff))

        # 4. 路由决策（与原有逻辑一致，但使用调整后的阈值）
        has_smiles = any(e.get("canonical_smiles") for e in entities)

        if global_confidence < tau_low_eff or not has_smiles:
            route = "knowledge_only"
        elif global_confidence >= tau_high_eff and risk <= rho_eff:
            route = "pro_enhanced"
        else:
            route = "validate_or_fallback"

        return AdaptiveRoutingDecision(
            route=route,
            confidence=global_confidence,
            risk=risk,
            tau_high_effective=tau_high_eff,
            tau_low_effective=tau_low_eff,
            rho_effective=rho_eff,
            adjustment_factors={
                **mol_adjustments,
                "history": hist_adjustment,
                "total": total_adjustment,
            },
        )

    def record_outcome(self, route: str, success: bool) -> None:
        """记录一次路由调用结果。"""
        self.history.record(route, success)

    def get_stats(self) -> dict[str, Any]:
        """获取当前自适应状态统计。"""
        return {
            "routes": {
                r: {
                    "total": rec.total,
                    "success_rate": rec.success_rate,
                    "ewma_failure_rate": rec.ewma_failure_rate,
                }
                for r, rec in self.history.routes.items()
            },
            "recent_success_rate": self.history.recent_success_rate(),
        }
