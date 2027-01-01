"""Minimal Ollama REST API client using Python stdlib only (100% offline-ready)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any


class OllamaError(RuntimeError):
    """Raised when communicating with the local Ollama server fails."""


class OllamaClient:
    """Lightweight client for Ollama /api/chat and /api/tags."""

    def __init__(
        self, base_url: str = "http://127.0.0.1:11434", timeout: int = 300
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._think_off_cache: dict[str, bool] = {}

    def supports_think_off(self, model: str) -> bool:
        """Check via /api/show whether the model allows think=False."""
        if model in self._think_off_cache:
            return self._think_off_cache[model]

        body = json.dumps({"model": model}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/show",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        supported = True
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            thinking_cfg = data.get("thinking")
            if isinstance(thinking_cfg, dict):
                values = thinking_cfg.get("values")
                if isinstance(values, list) and values and False not in values:
                    supported = False
        except urllib.error.HTTPError as exc:
            exc.close()
            supported = True
        except (urllib.error.URLError, json.JSONDecodeError, OSError):
            supported = True

        self._think_off_cache[model] = supported
        return supported

    def list_models(self) -> list[dict[str, Any]]:
        req = urllib.request.Request(f"{self.base_url}/api/tags", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise OllamaError(
                f"Ollama 서버({self.base_url})에 연결할 수 없습니다. 'ollama serve' 또는 Ollama 앱이 실행 중인지 확인하세요.\n원인: {exc}"
            ) from exc
        return data.get("models", [])

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        num_ctx: int = 8192,
        think: bool = True,
        on_token: Callable[[str], None] | None = None,
        on_thinking: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "think": think,
            "options": {
                "num_ctx": num_ctx,
            },
        }
        if tools:
            payload["tools"] = tools

        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        content_parts: list[str] = []
        thinking_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        stats: dict[str, Any] = {}

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8").strip()
                    if not line:
                        continue
                    chunk = json.loads(line)
                    if chunk.get("error"):
                        raise OllamaError(str(chunk["error"]))

                    msg = chunk.get("message") or {}
                    t_chunk = msg.get("thinking")
                    if t_chunk:
                        thinking_parts.append(t_chunk)
                        if on_thinking:
                            on_thinking(t_chunk)

                    c_chunk = msg.get("content")
                    if c_chunk:
                        content_parts.append(c_chunk)
                        if on_token:
                            on_token(c_chunk)

                    if msg.get("tool_calls"):
                        tool_calls.extend(msg["tool_calls"])

                    if chunk.get("done"):
                        stats = {
                            "eval_count": chunk.get("eval_count", 0),
                            "prompt_eval_count": chunk.get("prompt_eval_count", 0),
                            "eval_duration": chunk.get("eval_duration", 0),
                        }
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise OllamaError(f"Ollama API 오류 ({exc.code}): {detail}") from exc
        except urllib.error.URLError as exc:
            raise OllamaError(
                f"Ollama 서버({self.base_url})에 연결할 수 없습니다. Ollama가 실행 중인지 확인하세요.\n원인: {exc}"
            ) from exc

        return {
            "role": "assistant",
            "content": strip_thinking_tags("".join(content_parts)),
            "thinking": "".join(thinking_parts),
            "tool_calls": tool_calls,
            "stats": stats,
        }


def strip_thinking_tags(text: str) -> str:
    """Remove <think>...</think> or orphan leading ... </think> blocks if a model leaks them into content."""
    if "</think>" not in text:
        return text
    if "<think>" in text:
        start = text.find("<think>")
        end = text.find("</think>", start)
        if end != -1:
            return (text[:start] + text[end + len("</think>") :]).strip()
    # Orphan closing tag: drop everything up to and including </think>
    _, _, tail = text.partition("</think>")
    return tail.strip()
