"""Obsidian vault search/save and AnkiConnect (+ TSV fallback) study tools."""

from __future__ import annotations

import hashlib
import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

from .config import AgentConfig
from .ui import info, print_diff

MAX_OBSIDIAN_MATCHES = 30


def _sanitize_slug(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", name.strip())
    cleaned = re.sub(r"\s+", "_", cleaned).strip("._")
    return cleaned or f"note_{date.today().isoformat()}"


def _resolve_in_dir(base_dir: Path, rel_path: str) -> Path:
    root = base_dir.expanduser().resolve()
    raw = Path(rel_path or ".")
    candidate = (raw if raw.is_absolute() else root / raw).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"접근 거부: '{rel_path}' 는 허용 폴더({root}) 바깥입니다."
        ) from exc
    return candidate


def search_obsidian_notes(config: AgentConfig, query: str, folder: str = "") -> str:
    """Search markdown notes inside the configured Obsidian vault."""
    vault = config.obsidian_vault.expanduser().resolve()
    if not vault.is_dir():
        return f"Error: Obsidian vault not found: {vault}"

    target = _resolve_in_dir(vault, folder or ".")
    if not target.exists():
        return f"Error: Folder not found in Obsidian vault: {folder}"

    try:
        regex = re.compile(query, re.IGNORECASE)
    except re.error:
        regex = re.compile(re.escape(query), re.IGNORECASE)

    matches: list[str] = []
    for md_file in sorted(target.rglob("*.md")):
        if ".obsidian" in md_file.parts:
            continue
        try:
            text = md_file.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        rel = md_file.relative_to(vault)
        for idx, line in enumerate(text.splitlines(), start=1):
            if regex.search(line):
                matches.append(f"{rel}:{idx}: {line[:180]}")
                if len(matches) >= MAX_OBSIDIAN_MATCHES:
                    matches.append(f"... (capped at {MAX_OBSIDIAN_MATCHES} matches)")
                    return "\n".join(matches)

    return (
        "\n".join(matches) if matches else "No matching notes found in Obsidian vault."
    )


def save_obsidian_note(
    config: AgentConfig,
    approve_fn: Callable[[str], bool],
    title: str,
    content: str,
    folder: str = "00_Inbox",
    tags: list[str] | None = None,
    course: str = "",
    lang: str = "ko",
    status: str = "needs_review",
) -> str:
    """Save a markdown note with YAML frontmatter into the configured Obsidian vault."""
    vault = config.obsidian_vault.expanduser().resolve()
    target_dir = _resolve_in_dir(vault, folder or "00_Inbox")
    filename = _sanitize_slug(title)
    if not filename.endswith(".md"):
        filename += ".md"
    target_file = _resolve_in_dir(vault, str(target_dir.relative_to(vault) / filename))

    tag_list = [str(t).strip() for t in (tags or ["local_agent"]) if str(t).strip()]
    fm_lines = [
        "---",
        f"date: {date.today().isoformat()}",
        f"lang: {lang}",
        f"status: {status}",
    ]
    if course:
        fm_lines.append(f"course: {course}")
    fm_lines.append(f"tags: [{', '.join(tag_list)}]")
    fm_lines.append("---")
    full_text = "\n".join(fm_lines) + f"\n\n# {title.strip()}\n\n{content.strip()}\n"

    old_text = (
        target_file.read_text(encoding="utf-8", errors="replace")
        if target_file.is_file()
        else ""
    )
    rel_display = str(target_file.relative_to(vault))
    info(f"\n[Obsidian 노트 저장 제안] {target_file}")
    print_diff(old_text, full_text, rel_display)
    if not approve_fn(f"Obsidian 노트 '{rel_display}' 를 저장할까요?"):
        return "User declined save_obsidian_note."

    target_file.parent.mkdir(parents=True, exist_ok=True)
    target_file.write_text(full_text, encoding="utf-8")
    return f"Saved Obsidian note: {target_file}"


def _push_anki_connect(
    url: str,
    deck: str,
    cards: list[dict[str, str]],
    tags: list[str],
) -> tuple[bool, str]:
    try:
        req_deck = urllib.request.Request(
            url,
            data=json.dumps(
                {"action": "createDeck", "version": 6, "params": {"deck": deck}}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_deck, timeout=3) as resp:
            resp.read()

        notes = [
            {
                "deckName": deck,
                "modelName": "Basic",
                "fields": {"Front": c["front"], "Back": c["back"]},
                "tags": tags,
            }
            for c in cards
        ]
        req_add = urllib.request.Request(
            url,
            data=json.dumps(
                {"action": "addNotes", "version": 6, "params": {"notes": notes}}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_add, timeout=5) as resp:
            result = json.loads(resp.read().decode("utf-8"))
        if result.get("error"):
            return False, str(result["error"])
        return True, "ok"
    except urllib.error.HTTPError as exc:
        detail = f"HTTP {exc.code}"
        exc.close()
        return False, detail
    except (urllib.error.URLError, json.JSONDecodeError, TimeoutError, OSError) as exc:
        return False, str(exc)


def _write_anki_tsv(staging_dir: Path, stem: str, cards: list[dict[str, str]]) -> Path:
    staging_dir.mkdir(parents=True, exist_ok=True)
    tsv_path = staging_dir / f"{_sanitize_slug(stem)}_anki.tsv"
    lines = [
        f"{c['front'].replace(chr(9), ' ').replace(chr(10), '<br>')}\t"
        f"{c['back'].replace(chr(9), ' ').replace(chr(10), '<br>')}"
        for c in cards
    ]
    tsv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return tsv_path


def _dedupe_anki_cards(
    cards: list[dict[str, str]],
    deck: str,
) -> list[dict[str, str]]:
    seen: set[str] = set()
    unique: list[dict[str, str]] = []
    for card in cards:
        front = card.get("front", "").strip()
        back = card.get("back", "").strip()
        if not front or not back:
            continue
        key = hashlib.sha256(f"{deck}\n{front}\n{back}".encode()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        unique.append({**card, "front": front, "back": back})
    return unique


def create_anki_cards(
    config: AgentConfig,
    approve_fn: Callable[[str], bool],
    cards: list[dict[str, Any]],
    deck: str = "",
    tags: list[str] | None = None,
    filename_stem: str = "",
    evidences: list[Any] | None = None,
    strict: bool = False,
) -> str:
    """Create Anki cards via AnkiConnect or fall back to a TSV file in anki_staging_dir."""
    if evidences is not None:
        from local_agent.runtime_hooks import prepare_anki_batch

        prepared_cards, skipped_count = prepare_anki_batch(
            cards,
            evidences=evidences,
            strict=strict,
        )
        if not prepared_cards and skipped_count:
            return "[BLOCKED] 근거 부족으로 Anki 카드 생성이 차단되었습니다."
        cards = prepared_cards
    normalized: list[dict[str, str]] = []
    for item in cards or []:
        if not isinstance(item, dict):
            continue
        front = str(item.get("front", "")).strip()
        back = str(item.get("back", "")).strip()
        if front and back:
            normalized.append({"front": front, "back": back})

    target_deck = deck.strip() or config.anki_default_deck
    normalized = _dedupe_anki_cards(normalized, target_deck)
    if not normalized:
        return "Error: Provide at least one card with non-empty 'front' and 'back'."
    tag_list = [
        str(t).strip()
        for t in (tags or ["auto_draft", "local_agent"])
        if str(t).strip()
    ]

    info(f"\n[Anki 카드 {len(normalized)}개 생성 제안] 덱: {target_deck}")
    for idx, card in enumerate(normalized[:5], start=1):
        print(f"  {idx}. Q: {card['front'][:80]} -> A: {card['back'][:80]}")
    if len(normalized) > 5:
        print(f"  ... 외 {len(normalized) - 5}개")

    if not approve_fn(f"Anki 카드 {len(normalized)}개를 추가(또는 TSV 저장)할까요?"):
        return "User declined create_anki_cards."

    ok, detail = _push_anki_connect(
        config.anki_connect_url, target_deck, normalized, tag_list
    )
    if ok:
        return f"Added {len(normalized)} cards to Anki deck '{target_deck}' via AnkiConnect."

    stem = filename_stem.strip() or f"cards_{date.today().isoformat()}"
    tsv_path = _write_anki_tsv(config.anki_staging_dir.expanduser(), stem, normalized)
    return f"AnkiConnect unreachable ({detail}); saved {len(normalized)} cards as TSV: {tsv_path}"


def collect_anki_evidences(config: AgentConfig, cards: list[dict[str, Any]]) -> list[Any]:
    """Collect offline FTS5 EvidenceRef items matching flashcard fronts/backs."""
    vault = getattr(config, "obsidian_vault", None)
    if not vault or not cards:
        return []
    query = " ".join(
        f"{c.get('front', '')} {c.get('back', '')}".strip()
        for c in cards[:3]
    ).strip()
    if not query:
        return []
    try:
        from local_agent.offline_search import (
            OfflineNoteIndex,
            hits_to_evidences,
            index_db_path_for_vault,
        )

        vault_path = Path(vault)
        index = OfflineNoteIndex(index_db_path_for_vault(vault_path))
        index.sync_vault(vault_path)
        hits = index.search(query, limit=3)
        return hits_to_evidences(hits)
    except Exception:  # noqa: BLE001
        return []
