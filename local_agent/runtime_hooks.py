from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from local_agent.context_compactor import build_compaction_note
from local_agent.knowledge_guard import (
    EvidenceRef,
    Flashcard,
    deduplicate_flashcards,
    evaluate_evidence,
    format_guard_reasons,
    plan_obsidian_note,
    should_block_decision,
)
from local_agent.telemetry import SessionTelemetry, Timer


def classify_error_code(exc_or_msg: str) -> str:
    """Map tool errors to normalized telemetry error codes."""
    upper = exc_or_msg.upper()
    if "TIMEOUT" in upper or "TIMED OUT" in upper:
        return "TIMEOUT"
    if "BLOCKED" in upper or "PERMISSION" in upper or "DENIED" in upper:
        return "BLOCKED"
    if "JSON" in upper or "PARSE" in upper:
        return "PARSE_ERROR"
    return "IO_ERROR"


def run_instrumented_tool(
    telemetry: SessionTelemetry,
    tool_name: str,
    executor: Callable[[], str],
) -> tuple[str, bool]:
    """Execute a tool callable while recording timing and outcome to telemetry."""
    timer = Timer()
    try:
        output = executor()
    except Exception as exc:  # noqa: BLE001
        code = classify_error_code(str(exc))
        telemetry.record(
            "tool_call",
            ok=False,
            tool=tool_name,
            error_code=code,
            duration_ms=timer.elapsed_ms,
        )
        return f"[{code}] {tool_name} failed: {exc}", False

    text = str(output)
    is_error = text.startswith(("[ERROR]", "[BLOCKED]", "[TIMEOUT]"))
    error_code = classify_error_code(text) if is_error else None
    telemetry.record(
        "tool_call",
        ok=not is_error,
        tool=tool_name,
        error_code=error_code,
        duration_ms=timer.elapsed_ms,
    )
    return text, not is_error


def compact_dropped_history(
    dropped_messages: list[dict[str, str]],
    *,
    existing_note: str = "",
    max_chars: int = 800,
) -> str:
    """Merge newly compacted history anchors with an existing state note."""
    fresh = build_compaction_note(dropped_messages, max_chars=max_chars)
    if not fresh:
        return existing_note
    if not existing_note:
        return fresh
    combined = f"{existing_note}\n{fresh}"
    if len(combined) <= max_chars:
        return combined
    return combined[-max_chars:]


@dataclass(frozen=True)
class PreparedObsidianWrite:
    action: str  # "create" | "append" | "skip"
    target_path: Path
    content: str
    reason: str


def prepare_obsidian_write(
    vault_dir: Path,
    relative_path: str,
    body: str,
    *,
    related_notes: list[str] | None = None,
    evidences: list[EvidenceRef] | None = None,
    strict: bool = False,
    require_locator: bool = True,
    telemetry: SessionTelemetry | None = None,
) -> PreparedObsidianWrite:
    """Build final note payload using duplicate detection and wikilinks."""
    plan = plan_obsidian_note(
        vault_dir, relative_path, body, related_notes=related_notes
    )
    if evidences is not None:
        decision = evaluate_evidence(evidences, require_locator=require_locator)
        if should_block_decision(decision, strict=strict):
            if telemetry is not None:
                telemetry.record(
                    "guard_block",
                    ok=False,
                    tool="prepare_obsidian_write",
                    error_code="BLOCKED",
                    duration_ms=0.0,
                )
            return PreparedObsidianWrite(
                action="skip",
                target_path=plan.target_path,
                content="",
                reason=f"blocked_by_knowledge_guard:{format_guard_reasons(decision)}",
            )
    links_line = ""
    if plan.backlinks:
        links_line = "\n\n관련 노트: " + ", ".join(plan.backlinks)

    if plan.action == "skip":
        payload = ""
    elif plan.action == "append":
        payload = f"\n\n## 추가 기록\n\n{body.strip()}{links_line}\n"
    else:
        payload = f"{body.strip()}{links_line}\n"

    return PreparedObsidianWrite(
        action=plan.action,
        target_path=plan.target_path,
        content=payload,
        reason=plan.reason,
    )


def prepare_anki_batch(
    cards: list[dict[str, object]],
    *,
    existing_keys: set[tuple[str, str]] | None = None,
    course: str | None = None,
    mode: str = "default",
    evidences: list[EvidenceRef] | None = None,
    strict: bool = False,
    require_locator: bool = True,
    telemetry: SessionTelemetry | None = None,
) -> tuple[list[Flashcard], int]:
    """Deduplicate and normalize flashcard batch before export."""
    if evidences is not None:
        decision = evaluate_evidence(evidences, require_locator=require_locator)
        if should_block_decision(decision, strict=strict):
            if telemetry is not None:
                telemetry.record(
                    "guard_block",
                    ok=False,
                    tool="prepare_anki_batch",
                    error_code="BLOCKED",
                    duration_ms=0.0,
                )
            return [], len(cards)
    return deduplicate_flashcards(
        cards,
        existing_keys=existing_keys,
        course=course,
        mode=mode,
    )


def format_telemetry_summary(
    summary: dict[str, object], *, compact: bool = False
) -> str:
    """Format SessionTelemetry.summary() for /stats output."""
    session_id = str(summary.get("session_id", "-"))
    mode = str(summary.get("mode", "-"))
    calls = int(summary.get("tool_calls", 0) or 0)
    failures = int(summary.get("tool_failures", 0) or 0)
    prompt_tok = int(summary.get("prompt_tokens", 0) or 0)
    output_tok = int(summary.get("output_tokens", 0) or 0)
    log_path = str(summary.get("log_path", "-"))

    fail_rate = (failures / calls * 100.0) if calls else 0.0
    if compact:
        return (
            f"[stats · {session_id} · {mode}] "
            f"tools={calls} (fail={failures}, {fail_rate:.1f}%) "
            f"tok={prompt_tok}in/{output_tok}out"
        )

    return "\n".join(
        [
            f"세션: {session_id} (모드: {mode})",
            f"도구 호출: {calls}회 (실패: {failures}회, {fail_rate:.1f}%)",
            f"토큰: prompt {prompt_tok} / output {output_tok}",
            f"로그: {log_path}",
        ]
    )
