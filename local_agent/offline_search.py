from __future__ import annotations

import hashlib
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SearchHit:
    source: str
    locator: str
    excerpt: str
    score: float


def index_db_path_for_vault(vault_dir: Path, base_dir: Path | None = None) -> Path:
    """Return an isolated SQLite FTS5 cache path keyed by vault path."""
    root = Path(base_dir) if base_dir is not None else (
        Path.home() / ".local" / "share" / "local-agent"
    )
    digest = hashlib.sha1(str(Path(vault_dir).resolve()).encode("utf-8")).hexdigest()[:10]
    return root / f"notes_fts_{digest}.sqlite"


def _sanitize_fts_query(query: str) -> str:
    tokens = re.findall(r"[\w가-힣-]+", query.lower())
    if not tokens:
        return ""
    return " OR ".join(f'"{t}"' for t in tokens[:12])


def _extract_title_and_excerpt(text: str, max_chars: int = 240) -> tuple[str, str]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    title = "section"
    body_lines: list[str] = []
    for ln in lines:
        if ln.startswith("#") and title == "section":
            title = ln.lstrip("#").strip() or "section"
        else:
            body_lines.append(ln)
    excerpt = " ".join(body_lines)
    if len(excerpt) > max_chars:
        excerpt = excerpt[: max_chars - 3].rstrip() + "..."
    return title, excerpt


class OfflineNoteIndex:
    """Lightweight SQLite FTS5 index for offline Markdown notes on 8GB M1."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS note_meta (
                        source TEXT PRIMARY KEY,
                        mtime_ns INTEGER NOT NULL,
                        size INTEGER NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
                        source UNINDEXED,
                        locator,
                        body,
                        tokenize = 'unicode61'
                    )
                    """
                )

    def sync_vault(self, vault_dir: Path) -> dict[str, int]:
        vault = Path(vault_dir)
        stats = {"indexed": 0, "skipped": 0, "removed": 0}
        if not vault.exists():
            return stats

        md_files = sorted(vault.rglob("*.md"))
        seen_sources: set[str] = set()

        with closing(self._connect()) as conn:
            existing = {
                row[0]: (row[1], row[2])
                for row in conn.execute("SELECT source, mtime_ns, size FROM note_meta")
            }

            with conn:
                for path in md_files:
                    rel = path.relative_to(vault).as_posix()
                    seen_sources.add(rel)
                    stat = path.stat()
                    prev = existing.get(rel)
                    if prev == (stat.st_mtime_ns, stat.st_size):
                        stats["skipped"] += 1
                        continue

                    raw = path.read_text(encoding="utf-8", errors="replace")
                    locator, _ = _extract_title_and_excerpt(raw)

                    conn.execute("DELETE FROM notes_fts WHERE source = ?", (rel,))
                    conn.execute(
                        "INSERT INTO notes_fts (source, locator, body) VALUES (?, ?, ?)",
                        (rel, locator, raw),
                    )
                    conn.execute(
                        """
                        INSERT INTO note_meta (source, mtime_ns, size)
                        VALUES (?, ?, ?)
                        ON CONFLICT(source) DO UPDATE SET
                            mtime_ns = excluded.mtime_ns,
                            size = excluded.size
                        """,
                        (rel, stat.st_mtime_ns, stat.st_size),
                    )
                    stats["indexed"] += 1

                stale = [src for src in existing if src not in seen_sources]
                for src in stale:
                    conn.execute("DELETE FROM notes_fts WHERE source = ?", (src,))
                    conn.execute("DELETE FROM note_meta WHERE source = ?", (src,))
                    stats["removed"] += 1

        return stats

    def search(self, query: str, *, limit: int = 5) -> list[SearchHit]:
        fts_query = _sanitize_fts_query(query)
        if not fts_query:
            return []

        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT
                    source,
                    locator,
                    snippet(notes_fts, 2, '[', ']', '...', 18) AS excerpt,
                    bm25(notes_fts) AS rank_score
                FROM notes_fts
                WHERE notes_fts MATCH ?
                ORDER BY rank_score ASC
                LIMIT ?
                """,
                (fts_query, limit),
            ).fetchall()

        return [
            SearchHit(
                source=row[0],
                locator=row[1],
                excerpt=row[2],
                score=float(row[3]),
            )
            for row in rows
        ]


def hits_to_evidences(hits: list[SearchHit]) -> list[object]:
    """Convert SearchHit items into knowledge_guard.EvidenceRef instances."""
    from local_agent.knowledge_guard import EvidenceRef

    return [
        EvidenceRef(
            source=hit.source,
            locator=hit.locator,
            excerpt=hit.excerpt,
        )
        for hit in hits
    ]
