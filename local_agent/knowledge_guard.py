from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path


def normalize_key(text: str) -> str:
    """Normalize text for duplicate detection across notes and flashcards."""
    cleaned = re.sub(r"\s+", " ", text.strip().lower())
    cleaned = re.sub(r"[^\w\s가-힣-]", "", cleaned)
    return cleaned.strip()


def normalize_tag(tag: str) -> str:
    """Standardize tags to lowercase hyphen/colon-safe tokens."""
    cleaned = tag.strip().lower().replace(" ", "-")
    cleaned = re.sub(r"[^a-z0-9가-힣:_-]", "", cleaned)
    return re.sub(r"-{2,}", "-", cleaned).strip("-")


def normalize_tags(
    tags: list[str], *, course: str | None = None, mode: str = "default"
) -> list[str]:
    """Return deduplicated, ordered tags with optional med-mode defaults."""
    merged: list[str] = []
    if mode == "med":
        merged.append("needs_review")
        if course:
            merged.append(f"cuba-med::{normalize_tag(course)}")
    merged.extend(tags)

    result: list[str] = []
    seen: set[str] = set()
    for raw in merged:
        norm = normalize_tag(raw)
        if norm and norm not in seen:
            seen.add(norm)
            result.append(norm)
    return result


def to_wikilink(target: str) -> str:
    """Format a note title or path stem into an Obsidian wikilink."""
    stem = Path(target).stem.strip()
    return f"[[{stem}]]"


def content_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class ObsidianPlan:
    action: str  # "create" | "append" | "skip"
    target_path: Path
    reason: str
    backlinks: tuple[str, ...]


def plan_obsidian_note(
    vault_dir: Path,
    relative_path: str,
    body: str,
    *,
    related_notes: list[str] | None = None,
) -> ObsidianPlan:
    """Decide whether to create, append, or skip an Obsidian note."""
    target = Path(vault_dir) / relative_path
    backlinks = tuple(to_wikilink(n) for n in (related_notes or []) if n.strip())
    incoming_hash = content_hash(body)

    if not target.exists():
        return ObsidianPlan(
            action="create",
            target_path=target,
            reason="new_note",
            backlinks=backlinks,
        )

    existing = target.read_text(encoding="utf-8", errors="ignore")
    if f"source_hash: {incoming_hash}" in existing or body.strip() in existing:
        return ObsidianPlan(
            action="skip",
            target_path=target,
            reason="duplicate_content",
            backlinks=backlinks,
        )

    return ObsidianPlan(
        action="append",
        target_path=target,
        reason="existing_note_merge",
        backlinks=backlinks,
    )


@dataclass(frozen=True)
class Flashcard:
    deck: str
    front: str
    back: str
    tags: tuple[str, ...]


def deduplicate_flashcards(
    cards: list[dict[str, object]],
    *,
    existing_keys: set[tuple[str, str]] | None = None,
    course: str | None = None,
    mode: str = "default",
) -> tuple[list[Flashcard], int]:
    """Deduplicate flashcards by (deck, normalized front) and normalize tags."""
    seen: set[tuple[str, str]] = set(existing_keys or ())
    kept: list[Flashcard] = []
    skipped = 0

    for card in cards:
        deck = str(card.get("deck", "Staging::미검수")).strip() or "Staging::미검수"
        front = str(card.get("front", "")).strip()
        back = str(card.get("back", "")).strip()
        raw_tags = card.get("tags")
        tag_list = [str(t) for t in raw_tags] if isinstance(raw_tags, list) else []

        key = (normalize_key(deck), normalize_key(front))
        if not front or key in seen:
            skipped += 1
            continue

        seen.add(key)
        kept.append(
            Flashcard(
                deck=deck,
                front=front,
                back=back,
                tags=tuple(normalize_tags(tag_list, course=course, mode=mode)),
            )
        )

    return kept, skipped


@dataclass
class EvidenceRef:
    source: str
    locator: str = ""
    kind: str = "doc"
    excerpt: str = ""


@dataclass
class GuardDecision:
    status: str  # "allow" | "warn" | "block"
    reasons: list[str] = field(default_factory=list)
    normalized_tags: list[str] = field(default_factory=list)


def evaluate_evidence(
    evidences: list[EvidenceRef] | None,
    *,
    require_locator: bool = False,
    tags: list[str] | None = None,
) -> GuardDecision:
    cleaned_tags = normalize_tags(tags or [])
    items = [e for e in (evidences or []) if e and e.source and e.source.strip()]
    if not items:
        return GuardDecision(
            status="block",
            reasons=["missing_evidence_source"],
            normalized_tags=cleaned_tags,
        )

    reasons: list[str] = []
    if require_locator and any(not e.locator.strip() for e in items):
        reasons.append("missing_evidence_locator")
    if any(not e.excerpt.strip() for e in items):
        reasons.append("missing_evidence_excerpt")

    return GuardDecision(
        status="warn" if reasons else "allow",
        reasons=reasons,
        normalized_tags=cleaned_tags,
    )
def should_block_decision(decision: GuardDecision, *, strict: bool = False) -> bool:
    if decision.status == "block":
        return True
    if strict and decision.status == "warn":
        return True
    return False


def format_guard_reasons(decision: GuardDecision) -> str:
    if not decision.reasons:
        return "none"
    return ", ".join(decision.reasons)
