"""
鲁棒JSON解析器 (Robust JSON Parser)

用于解析LLM返回的不确定度修正JSON，支持多种容错策略：
  1. 标准JSON解析
  2. 从markdown代码块提取
  3. 截断恢复（不完整数组）
  4. 常见格式错误修复
  5. 正则逐行提取（最后手段fallback）

核心指标：解析成功率 = 成功恢复的item数 / 预期item数
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ParseResult:
    """解析结果。"""
    items: list[dict[str, Any]] = field(default_factory=list)
    quality_score: float = 0.0  # 0-1, 解析质量分
    method: str = "unknown"     # 使用的解析方法
    errors: list[str] = field(default_factory=list)
    raw_text_length: int = 0


class RobustJSONParser:
    """鲁棒JSON解析器。

    采用级联策略，从严格到宽松依次尝试：
      Level 0: 标准json.loads
      Level 1: markdown代码块提取 + json.loads
      Level 2: 截断恢复（补全缺失的 }]）
      Level 3: 格式修复（引号/逗号/单引号）
      Level 4: 正则逐行提取
    """

    def __init__(self, expected_properties: list[str] | None = None):
        """
        Args:
            expected_properties: 预期的属性名列表，用于正则提取和验证。
        """
        self.expected_properties = expected_properties or []

    def parse(self, text: str) -> ParseResult:
        """级联解析LLM响应文本。

        Args:
            text: LLM原始响应文本。

        Returns:
            ParseResult包含解析出的items和质量分。
        """
        if not text or not text.strip():
            return ParseResult(
                items=[], quality_score=0.0, method="empty_input",
                errors=["输入为空"], raw_text_length=0,
            )

        text = text.strip()
        result = ParseResult(raw_text_length=len(text))

        # Level 0: 标准解析
        items = self._try_standard_parse(text)
        if items is not None:
            result.items = items
            result.quality_score = 1.0
            result.method = "standard_json"
            return result

        # Level 1: Markdown代码块提取
        items = self._try_markdown_extraction(text)
        if items is not None:
            result.items = items
            result.quality_score = 0.9
            result.method = "markdown_extraction"
            return result

        # Level 2: 截断恢复
        items = self._try_truncation_recovery(text)
        if items is not None:
            result.items = items
            result.quality_score = 0.7
            result.method = "truncation_recovery"
            return result

        # Level 3: 格式修复
        items = self._try_format_fix(text)
        if items is not None:
            result.items = items
            result.quality_score = 0.5
            result.method = "format_fix"
            return result

        # Level 4: 正则逐行提取（最后手段）
        items = self._try_regex_extraction(text)
        if items:
            result.items = items
            result.quality_score = 0.3
            result.method = "regex_extraction"
            return result

        result.errors.append("所有解析策略均失败")
        return result

    def _try_standard_parse(self, text: str) -> list[dict[str, Any]] | None:
        """标准JSON解析：尝试直接解析为JSON数组。"""
        # 先尝试直接解析整个文本
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return self._validate_items(parsed)
            elif isinstance(parsed, dict) and "predictions" in parsed:
                return self._validate_items(parsed["predictions"])
        except (json.JSONDecodeError, ValueError):
            pass

        # 尝试提取 [] 或 {} 包裹的内容
        for bracket_pair in [("[]", "[", "]"), ("{}", "{", "}")]:
            start = text.find(bracket_pair[1])
            end = text.rfind(bracket_pair[2])
            if start != -1 and end != -1 and end > start:
                try:
                    parsed = json.loads(text[start:end + 1])
                    if isinstance(parsed, list):
                        return self._validate_items(parsed)
                    elif isinstance(parsed, dict):
                        items = parsed.get("predictions") or parsed.get("corrections") or []
                        if isinstance(items, list):
                            return self._validate_items(items)
                except (json.JSONDecodeError, ValueError):
                    continue

        return None

    def _try_markdown_extraction(self, text: str) -> list[dict[str, Any]] | None:
        """从markdown代码块中提取JSON。"""
        # 匹配 ```json ... ``` 或 ``` ... ```
        patterns = [
            r'```(?:json)?\s*\n?(.*?)\n?```',
            r'```(?:json)?\s*\r?\n?(.*?)\r?\n?```',
        ]
        for pattern in patterns:
            matches = re.findall(pattern, text, re.DOTALL)
            for match in matches:
                items = self._try_standard_parse(match.strip())
                if items is not None:
                    return items

        return None

    def _try_truncation_recovery(self, text: str) -> list[dict[str, Any]] | None:
        """截断恢复：尝试修复不完整的JSON数组。

        处理LLM输出被截断的情况，例如：
          [{"property_name": "mu", ...}, {"property_name": "alp
        补全为：
          [{"property_name": "mu", ...}]
        """
        # 找到JSON数组的起始位置
        start = text.find("[")
        if start == -1:
            return None

        content = text[start:]

        # 尝试找到最后一个完整的对象
        # 方法是逐步截断并尝试解析
        for end_pos in range(len(content), start + 2, -1):
            # 找到最后一个 } 的位置
            truncated = content[:end_pos]
            last_brace = truncated.rfind("}")
            if last_brace == -1:
                continue

            # 尝试补全
            candidate = truncated[:last_brace + 1] + "]"
            # 如果括号不匹配，尝试补全
            open_braces = candidate.count("{")
            close_braces = candidate.count("}")
            if open_braces > close_braces:
                candidate = truncated[:last_brace + 1] + "}" * (open_braces - close_braces) + "]"

            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, list):
                    return self._validate_items(parsed)
            except (json.JSONDecodeError, ValueError):
                continue

        return None

    def _try_format_fix(self, text: str) -> list[dict[str, Any]] | None:
        """修复常见JSON格式错误。

        处理的错误类型：
          - 单引号替换为双引号
          - 缺失的引号补全
          - 尾部多余逗号
          - Python None/True/False -> JSON null/true/false
        """
        start = text.find("[")
        end = text.rfind("]")
        if start == -1 or end == -1:
            return None

        content = text[start:end + 1]

        # 修复1: 将属性名周围的单引号替换为双引号
        # 但要小心属性值中的引号
        fixed = content

        # 修复 Python bool/None
        fixed = re.sub(r'\bNone\b', 'null', fixed)
        fixed = re.sub(r'\bTrue\b', 'true', fixed)
        fixed = re.sub(r'\bFalse\b', 'false', fixed)

        # 修复尾部多余逗号: ,] 和 ,}
        fixed = re.sub(r',\s*([}\]])', r'\1', fixed)

        # 尝试解析修复后的内容
        try:
            parsed = json.loads(fixed)
            if isinstance(parsed, list):
                return self._validate_items(parsed)
        except (json.JSONDecodeError, ValueError):
            pass

        # 修复3: 尝试将单引号替换为双引号（保守策略）
        # 只替换作为键值边界的单引号
        try:
            # 将 'property_name' 替换为 "property_name"
            quoted_fixed = re.sub(r"'([^']*)'", r'"\1"', fixed)
            parsed = json.loads(quoted_fixed)
            if isinstance(parsed, list):
                return self._validate_items(parsed)
        except (json.JSONDecodeError, ValueError):
            pass

        return None

    def _try_regex_extraction(self, text: str) -> list[dict[str, Any]]:
        """正则逐行提取：最后手段的fallback。

        从自由文本中提取 property_name, corrected_lower, corrected_upper。
        """
        items = []

        # 模式1: 逐行匹配 "属性名: lower -> upper" 或类似格式
        # 例如: "mu": 0.5-2.3 或 mu: 0.5 to 2.3
        line_patterns = [
            # JSON-like
            r'"property_name"\s*:\s*"(\w+)"[^}]*"corrected_lower"\s*:\s*(-?[\d.]+)[^}]*"corrected_upper"\s*:\s*(-?[\d.]+)',
            # 简单格式: prop_name lower upper
            r'(\w+)\s*[:=]\s*范围\s*[-]?\s*(-?[\d.]+)\s*[,，\-~到]\s*(-?[\d.]+)',
            # 英文格式: prop_name: [lower, upper]
            r'(\w+)\s*[:=]\s*\[?\s*(-?[\d.]+)\s*[,，]\s*(-?[\d.]+)\s*\]?',
        ]

        for pattern in line_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                pname = match[0].strip()
                try:
                    lower = float(match[1])
                    upper = float(match[2])
                    if self.expected_properties and pname not in self.expected_properties:
                        continue
                    items.append({
                        "property_name": pname,
                        "corrected_lower": lower,
                        "corrected_upper": upper,
                        "rationale": "regex_extracted",
                    })
                except (ValueError, IndexError):
                    continue

        # 去重：同一属性只保留第一个匹配
        seen = set()
        unique_items = []
        for item in items:
            pname = item["property_name"]
            if pname not in seen:
                seen.add(pname)
                unique_items.append(item)

        return unique_items

    def _validate_items(self, items: list[Any]) -> list[dict[str, Any]] | None:
        """验证并清洗解析出的items。

        确保每个item包含必要的字段。
        """
        if not isinstance(items, list):
            return None

        valid_items = []
        for item in items:
            if not isinstance(item, dict):
                continue
            pname = item.get("property_name", "")
            if not pname:
                continue

            # 确保必需字段存在
            valid_item = {
                "property_name": str(pname),
                "corrected_lower": float(item.get("corrected_lower", 0.0)),
                "corrected_upper": float(item.get("corrected_upper", 0.0)),
                "rationale": str(item.get("rationale", "")),
            }
            valid_items.append(valid_item)

        return valid_items if valid_items else None


# ---------------------------------------------------------------------------
# 便捷函数
# ---------------------------------------------------------------------------

def parse_llm_correction_response(
    text: str,
    expected_properties: list[str] | None = None,
) -> tuple[list[dict[str, Any]], float, str]:
    """解析LLM校正响应的便捷函数。

    Args:
        text: LLM响应文本。
        expected_properties: 预期属性列表。

    Returns:
        (parsed_items, quality_score, method)
    """
    parser = RobustJSONParser(expected_properties=expected_properties)
    result = parser.parse(text)
    return result.items, result.quality_score, result.method
