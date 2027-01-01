from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass
class TelemetryEvent:
    ts: str
    session_id: str
    mode: str
    event: str
    ok: bool = True
    tool: str | None = None
    error_code: str | None = None
    duration_ms: float | None = None
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    detail: dict[str, Any] | None = None


class SessionTelemetry:
    """Append-only JSONL logger for local-agent runs and tool calls."""

    def __init__(self, log_dir: Path, mode: str, session_id: str | None = None) -> None:
        self.log_dir = Path(log_dir)
        self.mode = mode
        self.session_id = session_id or uuid.uuid4().hex[:12]
        self.path = self.log_dir / f"{self.session_id}.jsonl"
        self.tool_calls = 0
        self.tool_failures = 0
        self.prompt_tokens = 0
        self.output_tokens = 0

    def record(
        self,
        event: str,
        *,
        ok: bool = True,
        tool: str | None = None,
        error_code: str | None = None,
        duration_ms: float | None = None,
        prompt_tokens: int | None = None,
        output_tokens: int | None = None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        if event == "tool_call":
            self.tool_calls += 1
            if not ok:
                self.tool_failures += 1
        if prompt_tokens is not None:
            self.prompt_tokens += prompt_tokens
        if output_tokens is not None:
            self.output_tokens += output_tokens

        payload = TelemetryEvent(
            ts=datetime.now(UTC).isoformat(),
            session_id=self.session_id,
            mode=self.mode,
            event=event,
            ok=ok,
            tool=tool,
            error_code=error_code,
            duration_ms=round(duration_ms, 2) if duration_ms is not None else None,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            detail=detail,
        )
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(payload), ensure_ascii=False) + "\n")
        except OSError:
            # Telemetry must never crash the agent loop.
            pass

    def summary(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "mode": self.mode,
            "tool_calls": self.tool_calls,
            "tool_failures": self.tool_failures,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "log_path": str(self.path),
        }


class Timer:
    def __init__(self) -> None:
        self._start = time.perf_counter()

    @property
    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self._start) * 1000.0
