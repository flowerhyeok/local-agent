from __future__ import annotations

import re
from dataclasses import dataclass

_PATH_RE = re.compile(
    r"(?:[\w.-]+/)+[\w.-]+\.(?:py|md|txt|json|jsonl|tsv|pdf|png|jpg|jpeg|toml|yaml|yml)"
)
_ERROR_RE = re.compile(r"\b(?:TIMEOUT|BLOCKED|IO_ERROR|PARSE_ERROR|Traceback|Error)\b")


@dataclass(frozen=True)
class ContextAnchors:
    files: tuple[str, ...]
    errors: tuple[str, ...]
    decisions: tuple[str, ...]


def extract_anchors(
    messages: list[dict[str, str]],
    *,
    max_files: int = 12,
    max_errors: int = 6,
    max_decisions: int = 6,
) -> ContextAnchors:
    """Extract file paths, error markers, and short decisions from history."""
    files: list[str] = []
    errors: list[str] = []
    decisions: list[str] = []

    seen_files: set[str] = set()
    seen_errors: set[str] = set()
    seen_decisions: set[str] = set()

    for msg in messages:
        content = str(msg.get("content", "")).strip()
        if not content:
            continue

        for match in _PATH_RE.findall(content):
            if match not in seen_files:
                seen_files.add(match)
                files.append(match)
                if len(files) >= max_files:
                    break

        for line in content.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if _ERROR_RE.search(stripped):
                short_err = stripped[:120]
                if short_err not in seen_errors:
                    seen_errors.add(short_err)
                    errors.append(short_err)
            if any(
                token in stripped
                for token in ("결정", "선택", "완료", "변경됨", "저장")
            ):
                short_dec = stripped[:120]
                if short_dec not in seen_decisions:
                    seen_decisions.add(short_dec)
                    decisions.append(short_dec)

    return ContextAnchors(
        files=tuple(files[:max_files]),
        errors=tuple(errors[:max_errors]),
        decisions=tuple(decisions[:max_decisions]),
    )


def build_compaction_note(
    dropped_messages: list[dict[str, str]],
    *,
    max_chars: int = 800,
) -> str:
    """Build a compact state note to keep after trimming older tool outputs."""
    if not dropped_messages or max_chars <= 0:
        return ""

    anchors = extract_anchors(dropped_messages)
    sections: list[str] = ["[압축된 이전 문맥 요약]"]
    if anchors.files:
        sections.append("파일: " + ", ".join(anchors.files))
    if anchors.errors:
        sections.append("오류/경고: " + " | ".join(anchors.errors))
    if anchors.decisions:
        sections.append("결정/상태: " + " | ".join(anchors.decisions))

    note = "\n".join(sections)
    if len(note) <= max_chars:
        return note
    return note[: max_chars - 1].rstrip() + "…"
