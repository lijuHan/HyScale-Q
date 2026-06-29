"""
MCP 多步计算链路有限状态机 (Finite State Machine for MCP Pipeline)

将"分子识别 → 结构校验 → 特征提取 → 属性预测"抽象为有限状态机。
在状态机执行过程中，如果某一步返回异常或置信度过低，
系统能够自动回滚到上一步并向大模型请求消歧指令。

状态定义：
  IDLE           - 初始状态
  RECOGNIZING    - 分子识别中
  VALIDATING     - 结构校验中
  EXTRACTING     - 特征提取中
  PREDICTING     - 属性预测中
  FALLBACK       - 回退/异常处理中
  COMPLETED      - 完成
  FAILED         - 失败

状态转移规则：
  IDLE -> RECOGNIZING  (收到分析请求)
  RECOGNIZING -> VALIDATING  (识别成功，confidence >= threshold)
  RECOGNIZING -> FALLBACK    (识别失败或confidence过低)
  VALIDATING -> EXTRACTING   (校验通过)
  VALIDATING -> FALLBACK     (校验失败或风险过高)
  EXTRACTING -> PREDICTING   (特征提取成功)
  EXTRACTING -> FALLBACK     (特征提取异常)
  PREDICTING -> COMPLETED    (预测完成)
  PREDICTING -> FALLBACK     (预测异常或置信度过低)

回滚逻辑：
  FALLBACK -> VALIDATING    (向LLM请求消歧后重新校验)
  FALLBACK -> RECOGNIZING   (严重问题，重新识别)
  FALLBACK -> FAILED        (超出最大重试次数)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Callable

from .llm import chat_completions, extract_text, load_deepseek_config


# ---------------------------------------------------------------------------
# 状态与事件定义
# ---------------------------------------------------------------------------

class FSMState(Enum):
    IDLE = auto()
    RECOGNIZING = auto()
    VALIDATING = auto()
    EXTRACTING = auto()
    PREDICTING = auto()
    FALLBACK = auto()
    COMPLETED = auto()
    FAILED = auto()


class FSMEvent(Enum):
    START = auto()
    RECOGNIZE_OK = auto()
    RECOGNIZE_LOW_CONF = auto()
    VALIDATE_OK = auto()
    VALIDATE_FAIL = auto()
    EXTRACT_OK = auto()
    EXTRACT_FAIL = auto()
    PREDICT_OK = auto()
    PREDICT_FAIL = auto()
    DISAMBIGUATE = auto()
    RETRY_EXHAUSTED = auto()
    RESET = auto()


# 状态转移表: (当前状态, 事件) -> 下一状态
_TRANSITIONS: dict[tuple[FSMState, FSMEvent], FSMState] = {
    (FSMState.IDLE, FSMEvent.START): FSMState.RECOGNIZING,
    (FSMState.RECOGNIZING, FSMEvent.RECOGNIZE_OK): FSMState.VALIDATING,
    (FSMState.RECOGNIZING, FSMEvent.RECOGNIZE_LOW_CONF): FSMState.FALLBACK,
    (FSMState.VALIDATING, FSMEvent.VALIDATE_OK): FSMState.EXTRACTING,
    (FSMState.VALIDATING, FSMEvent.VALIDATE_FAIL): FSMState.FALLBACK,
    (FSMState.EXTRACTING, FSMEvent.EXTRACT_OK): FSMState.PREDICTING,
    (FSMState.EXTRACTING, FSMEvent.EXTRACT_FAIL): FSMState.FALLBACK,
    (FSMState.PREDICTING, FSMEvent.PREDICT_OK): FSMState.COMPLETED,
    (FSMState.PREDICTING, FSMEvent.PREDICT_FAIL): FSMState.FALLBACK,
    (FSMState.FALLBACK, FSMEvent.DISAMBIGUATE): FSMState.VALIDATING,
    (FSMState.FALLBACK, FSMEvent.RETRY_EXHAUSTED): FSMState.FAILED,
    (FSMState.FALLBACK, FSMEvent.RESET): FSMState.RECOGNIZING,
}


# ---------------------------------------------------------------------------
# 步骤结果
# ---------------------------------------------------------------------------

@dataclass
class StepResult:
    """单步执行结果。"""
    step_name: str
    success: bool
    confidence: float
    data: dict[str, Any] = field(default_factory=dict)
    error_message: str = ""
    needs_disambiguation: bool = False
    disambiguation_context: str = ""


# ---------------------------------------------------------------------------
# FSM 上下文
# ---------------------------------------------------------------------------

@dataclass
class FSMContext:
    """状态机执行上下文，贯穿整个管路。"""
    original_text: str = ""
    properties: list[str] = field(default_factory=list)
    entities: list[dict[str, Any]] = field(default_factory=list)
    global_confidence: float = 0.0
    risk_score: float = 0.0
    numeric_evidence: list[dict[str, Any]] = field(default_factory=list)
    uncertainty_intervals: dict[str, tuple[float, float]] = field(default_factory=dict)
    step_history: list[StepResult] = field(default_factory=list)
    disambiguation_queries: list[str] = field(default_factory=list)
    retry_count: int = 0


# ---------------------------------------------------------------------------
# MCP 多步计算链路状态机
# ---------------------------------------------------------------------------

class MCPPipelineFSM:
    """MCP 多步计算链路有限状态机。

    管理"分子识别 → 结构校验 → 特征提取 → 属性预测"的完整流程，
    支持异常检测、自动回滚和向大模型请求消歧。

    用法:
        fsm = MCPPipelineFSM(max_retries=2)
        fsm.register_step_handler(FSMState.RECOGNIZING, my_recognize_fn)
        fsm.register_step_handler(FSMState.VALIDATING, my_validate_fn)
        fsm.register_step_handler(FSMState.EXTRACTING, my_extract_fn)
        fsm.register_step_handler(FSMState.PREDICTING, my_predict_fn)
        result_context = fsm.run(initial_context)
    """

    def __init__(
        self,
        max_retries: int = 2,
        confidence_threshold: float = 0.60,
        enable_llm_disambiguation: bool = True,
        enable_rollback: bool = True,
    ):
        self.max_retries = max_retries
        self.confidence_threshold = confidence_threshold
        self.enable_llm_disambiguation = enable_llm_disambiguation
        self.enable_rollback = enable_rollback

        self._handlers: dict[FSMState, Callable[[FSMContext], StepResult]] = {}
        self._state: FSMState = FSMState.IDLE
        self._rollback_count: int = 0
        self._transition_log: list[tuple[FSMState, FSMEvent, FSMState]] = []

    # ---- 处理器注册 ----

    def register_step_handler(
        self, state: FSMState, handler: Callable[[FSMContext], StepResult]
    ) -> None:
        """为指定状态注册执行处理器。"""
        self._handlers[state] = handler

    # ---- 状态转移 ----

    def _transition(self, event: FSMEvent) -> FSMState:
        """执行状态转移。"""
        key = (self._state, event)
        next_state = _TRANSITIONS.get(key)
        if next_state is None:
            raise ValueError(f"无效的状态转移: {self._state} + {event}")
        self._transition_log.append((self._state, event, next_state))
        self._state = next_state
        return self._state

    # ---- LLM 消歧 ----

    def _request_llm_disambiguation(self, ctx: FSMContext, failed_step: StepResult) -> str:
        """向大模型请求消歧指令。"""
        if not self.enable_llm_disambiguation:
            return ""

        cfg = load_deepseek_config()
        if cfg is None:
            return ""

        # 构造消歧提示
        hist_summary = "\n".join(
            f"[{s.step_name}] success={s.success}, confidence={s.confidence:.3f}, "
            f"error={s.error_message}"
            for s in ctx.step_history[-3:]
        )

        system_prompt = (
            "你是一个化学信息学专家系统。"
            "当前的分子属性计算管道在某一步骤遇到问题，需要你提供消歧指令。"
            "请基于给定的原始文本、已识别的分子实体和失败步骤的上下文，"
            "给出具体的修正建议。输出为简洁的中文指令，不超过200字。"
        )

        user_msg = json.dumps(
            {
                "original_text": ctx.original_text,
                "entities": ctx.entities,
                "failed_step": failed_step.step_name,
                "error": failed_step.error_message,
                "disambiguation_context": failed_step.disambiguation_context,
                "step_history_summary": hist_summary,
            },
            ensure_ascii=False,
        )

        try:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_msg},
            ]
            resp = chat_completions(cfg, messages, temperature=0.1)
            instruction = extract_text(resp).strip()
            return instruction
        except Exception:
            return "（LLM消歧服务暂不可用，使用默认回退策略）"

    # ---- 回滚逻辑 ----

    def _handle_fallback(self, ctx: FSMContext, previous_step: StepResult) -> FSMContext:
        """处理回退/异常状态。"""
        ctx.retry_count += 1
        self._rollback_count += 1

        if not self.enable_rollback:
            # 回滚关闭：直接失败
            self._transition(FSMEvent.RETRY_EXHAUSTED)
            ctx.step_history.append(
                StepResult(
                    step_name="fallback",
                    success=False,
                    confidence=0.0,
                    error_message="回滚已关闭，管道失败。",
                )
            )
            return ctx

        if ctx.retry_count > self.max_retries:
            self._transition(FSMEvent.RETRY_EXHAUSTED)
            ctx.step_history.append(
                StepResult(
                    step_name="fallback",
                    success=False,
                    confidence=0.0,
                    error_message=f"超出最大重试次数 ({self.max_retries})，管道失败。",
                )
            )
            return ctx

        # 向 LLM 请求消歧
        disambiguation = self._request_llm_disambiguation(ctx, previous_step)
        if disambiguation:
            ctx.disambiguation_queries.append(disambiguation)

        # 根据失败步骤决定回滚目标
        step_name = previous_step.step_name
        if step_name in ("predicting", "extracting"):
            # 回滚到结构校验
            self._transition(FSMEvent.DISAMBIGUATE)
            ctx.step_history.append(
                StepResult(
                    step_name="fallback",
                    success=True,
                    confidence=0.5,
                    data={"disambiguation": disambiguation},
                    error_message="",
                )
            )
        else:
            # 回滚到分子识别
            self._transition(FSMEvent.RESET)
            ctx.step_history.append(
                StepResult(
                    step_name="fallback",
                    success=True,
                    confidence=0.5,
                    data={"disambiguation": disambiguation},
                    error_message="",
                )
            )

        return ctx

    # ---- 主管道执行 ----

    def run(self, ctx: FSMContext) -> FSMContext:
        """运行状态机直至 COMPLETED 或 FAILED。"""
        self._state = FSMState.IDLE
        self._transition_log.clear()

        # 启动
        self._transition(FSMEvent.START)

        execution_order = [
            FSMState.RECOGNIZING,
            FSMState.VALIDATING,
            FSMState.EXTRACTING,
            FSMState.PREDICTING,
        ]

        step_index = 0
        while self._state not in (FSMState.COMPLETED, FSMState.FAILED):
            if self._state == FSMState.FALLBACK:
                # 取当前失败前最后一步的结果
                last_result = ctx.step_history[-1] if ctx.step_history else StepResult(
                    step_name="unknown", success=False, confidence=0.0
                )
                ctx = self._handle_fallback(ctx, last_result)
                # 回滚后重新从对应步骤开始
                if self._state == FSMState.VALIDATING:
                    step_index = 1
                elif self._state == FSMState.RECOGNIZING:
                    step_index = 0
                continue

            if self._state in (FSMState.IDLE, FSMState.COMPLETED, FSMState.FAILED):
                break

            # 执行当前状态的处理器
            handler = self._handlers.get(self._state)
            if handler is None:
                raise RuntimeError(f"状态 {self._state} 未注册处理器")

            try:
                result = handler(ctx)
            except Exception as e:
                result = StepResult(
                    step_name=self._state.name.lower(),
                    success=False,
                    confidence=0.0,
                    error_message=str(e),
                    needs_disambiguation=True,
                )

            ctx.step_history.append(result)

            # 根据结果决定下一事件
            if self._state == FSMState.RECOGNIZING:
                if result.success and result.confidence >= self.confidence_threshold:
                    ctx.global_confidence = result.confidence
                    ctx.entities = result.data.get("entities", [])
                    self._transition(FSMEvent.RECOGNIZE_OK)
                    step_index = 1
                else:
                    self._transition(FSMEvent.RECOGNIZE_LOW_CONF)
                    step_index = -1  # 进入 FALLBACK

            elif self._state == FSMState.VALIDATING:
                if result.success and result.confidence >= self.confidence_threshold:
                    ctx.entities = result.data.get("entities", ctx.entities)
                    ctx.risk_score = result.data.get("risk_score", ctx.risk_score)
                    self._transition(FSMEvent.VALIDATE_OK)
                    step_index = 2
                else:
                    self._transition(FSMEvent.VALIDATE_FAIL)
                    step_index = -1

            elif self._state == FSMState.EXTRACTING:
                if result.success:
                    self._transition(FSMEvent.EXTRACT_OK)
                    step_index = 3
                else:
                    self._transition(FSMEvent.EXTRACT_FAIL)
                    step_index = -1

            elif self._state == FSMState.PREDICTING:
                if result.success:
                    ctx.numeric_evidence = result.data.get("predictions", [])
                    ctx.uncertainty_intervals = result.data.get("uncertainty_intervals", {})
                    self._transition(FSMEvent.PREDICT_OK)
                    step_index = 4
                else:
                    self._transition(FSMEvent.PREDICT_FAIL)
                    step_index = -1

        return ctx

    # ---- 属性查询 ----

    @property
    def state(self) -> FSMState:
        return self._state

    @property
    def rollback_count(self) -> int:
        return self._rollback_count

    @property
    def transition_log(self) -> list[tuple[FSMState, FSMEvent, FSMState]]:
        return list(self._transition_log)

    @property
    def is_completed(self) -> bool:
        return self._state == FSMState.COMPLETED

    @property
    def is_failed(self) -> bool:
        return self._state == FSMState.FAILED
