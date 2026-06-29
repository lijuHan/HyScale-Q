from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Generic, TypeVar

from .evidence import ToolMeta

TIn = TypeVar("TIn")
TOut = TypeVar("TOut")


@dataclass(frozen=True)
class ToolResult(Generic[TOut]):
    output: TOut | None
    meta: ToolMeta


class MCPTool(Generic[TIn, TOut]):
    def __init__(self, name: str, version: str | None, fn: Callable[[TIn], TOut]) -> None:
        self.name = name
        self.version = version
        self._fn = fn

    def call(self, input_data: TIn) -> ToolResult[TOut]:
        started_at = datetime.utcnow()
        try:
            output = self._fn(input_data)
            finished_at = datetime.utcnow()
            return ToolResult(
                output=output,
                meta=ToolMeta(
                    tool_name=self.name,
                    tool_version=self.version,
                    started_at=started_at,
                    finished_at=finished_at,
                    status="ok",
                    extra=None,
                ),
            )
        except Exception as e:
            finished_at = datetime.utcnow()
            return ToolResult(
                output=None,
                meta=ToolMeta(
                    tool_name=self.name,
                    tool_version=self.version,
                    started_at=started_at,
                    finished_at=finished_at,
                    status="error",
                    error_message=str(e),
                    extra=None,
                ),
            )


class MCPClient:
    def __init__(self) -> None:
        self._tools: dict[str, MCPTool[Any, Any]] = {}

    def register_tool(self, tool: MCPTool[Any, Any]) -> None:
        self._tools[tool.name] = tool

    def call(self, tool_name: str, input_data: Any) -> ToolResult[Any]:
        tool = self._tools.get(tool_name)
        if tool is None:
            started_at = datetime.utcnow()
            finished_at = datetime.utcnow()
            return ToolResult(
                output=None,
                meta=ToolMeta(
                    tool_name=tool_name,
                    tool_version=None,
                    started_at=started_at,
                    finished_at=finished_at,
                    status="error",
                    error_message=f"tool_not_found: {tool_name}",
                    extra=None,
                ),
            )
        return tool.call(input_data)
