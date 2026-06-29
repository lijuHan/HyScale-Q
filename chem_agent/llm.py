from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LLMConfig:
    api_key: str
    base_url: str
    model: str
    timeout_s: float = 60.0


def _load_env_from_dotenv() -> None:
    if getattr(_load_env_from_dotenv, "_done", False):
        return
    root = Path(__file__).resolve().parent.parent
    env_path = root / ".env"
    if env_path.exists():
        try:
            text = env_path.read_text(encoding="utf-8")
        except Exception:
            _load_env_from_dotenv._done = True
            return
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if not key:
                continue
            if key not in os.environ:
                os.environ[key] = value
    _load_env_from_dotenv._done = True


def load_deepseek_config() -> LLMConfig | None:
    _load_env_from_dotenv()
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        return None
    base_url = os.environ.get("DEEPSEEK_BASE_URL") or "https://api.deepseek.com"
    model = os.environ.get("DEEPSEEK_MODEL") or "deepseek-v3"
    timeout_s_raw = os.environ.get("DEEPSEEK_TIMEOUT_S")
    timeout_s = float(timeout_s_raw) if timeout_s_raw else 60.0
    return LLMConfig(api_key=api_key, base_url=base_url, model=model, timeout_s=timeout_s)


def chat_completions(config: LLMConfig, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
    url = config.base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": config.model,
        "messages": messages,
    }
    payload.update(kwargs)

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url=url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {config.api_key}",
        },
    )
    with urllib.request.urlopen(req, timeout=config.timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def extract_text(response: dict[str, Any]) -> str:
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    msg = choices[0].get("message")
    if isinstance(msg, dict):
        content = msg.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for seg in content:
                if isinstance(seg, dict):
                    if isinstance(seg.get("text"), str):
                        parts.append(seg["text"])
                    elif isinstance(seg.get("content"), str):
                        parts.append(seg["content"])
                elif isinstance(seg, str):
                    parts.append(seg)
            if parts:
                return "".join(parts)
    content = choices[0].get("text")
    return str(content) if content is not None else ""
