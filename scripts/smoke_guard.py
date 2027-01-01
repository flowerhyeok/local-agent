#!/usr/bin/env python3
"""Upgrade local smoke check: multi-vault isolation, guard allow/block, corrupt log resilience."""

from __future__ import annotations

import argparse
import json
import sys
import resource
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from local_agent.knowledge_guard import EvidenceRef  # noqa: E402
from local_agent.offline_search import OfflineNoteIndex, index_db_path_for_vault  # noqa: E402
from local_agent.runtime_hooks import (  # noqa: E402
    SessionTelemetry,
    format_telemetry_summary,
    prepare_anki_batch,
    summarize_guard_blocks_from_log,
)


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024, 2)


def run_smoke(keep_temp: bool = False, vault_override: str | None = None, query: str = "BM25") -> int:
    tmp_ctx = tempfile.TemporaryDirectory(prefix="local-agent-smoke-")
    tmp_dir = Path(tmp_ctx.name)
    try:
        t0 = time.perf_counter()
        vault_a = Path(vault_override).expanduser().resolve() if vault_override else (tmp_dir / "vault_a")
        vault_b = tmp_dir / "vault_b"
        vault_b.mkdir(parents=True, exist_ok=True)
        if not vault_override:
            vault_a.mkdir(parents=True, exist_ok=True)
            (vault_a / "bm25-note.md").write_text(
                "# SQLite FTS5\nBM25 ranking keeps offline recall fast on 8GB M1.\n",
                encoding="utf-8",
            )
        (vault_b / "other.md").write_text("# Unrelated\nNo BM25 token here.\n", encoding="utf-8")

        # 1. Multi-vault FTS5 isolation + sync latency
        idx_base = tmp_dir / "indexes"
        db_a = index_db_path_for_vault(vault_a, base_dir=idx_base)
        db_b = index_db_path_for_vault(vault_b, base_dir=idx_base)
        if db_a == db_b:
            raise AssertionError("Expected distinct FTS5 DB paths for different vaults")

        sync_start = time.perf_counter()
        idx_a = OfflineNoteIndex(db_path=db_a)
        synced_a = idx_a.sync_vault(vault_a)
        sync_ms = round((time.perf_counter() - sync_start) * 1000, 2)
        s_t0 = time.perf_counter()
        hits_a = idx_a.search(query, limit=5)
        search_ms = round((time.perf_counter() - s_t0) * 1000, 2)
        if vault_override is None and not hits_a:
            raise AssertionError(f"Expected FTS5 hit in vault_a (synced={synced_a})")

        # 2. Strict block + allowed batch with evidence
        log_dir = tmp_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        telemetry = SessionTelemetry(log_dir, "compact", session_id="smoke-v2")

        blocked_cards, blocked_skipped = prepare_anki_batch(
            cards=[{"front": "Q1", "back": "A1"}],
            evidences=[],
            strict=True,
            telemetry=telemetry,
        )
        if blocked_cards or blocked_skipped < 1:
            raise AssertionError(f"Expected strict block, got cards={blocked_cards}, skipped={blocked_skipped}")

        ev = EvidenceRef(source="vault_a/bm25-note.md", locator="L1-L2", excerpt="BM25 ranking")
        allowed_cards, allowed_skipped = prepare_anki_batch(
            cards=[{"front": "What is BM25?", "back": "Ranking function in FTS5."}],
            evidences=[ev],
            strict=True,
            telemetry=telemetry,
        )
        if not allowed_cards:
            raise AssertionError(f"Expected allowed batch with evidence, skipped={allowed_skipped}")

        # 3. Corrupt line resilience + /stats summary
        logs = sorted(log_dir.glob("*.jsonl"))
        if not logs:
            raise AssertionError("Expected JSONL log file")
        session_log = logs[-1]
        with session_log.open("a", encoding="utf-8") as fh:
            fh.write("{corrupt-json-line\n")

        rotated_log = log_dir / f"{session_log.stem}.1.jsonl"
        session_log.replace(rotated_log)
        telemetry_after_rotate = SessionTelemetry(log_dir, "compact", session_id="smoke-v4-rot")
        prepare_anki_batch(
            cards=[{"front": "Q2", "back": "A2"}],
            evidences=[],
            strict=True,
            telemetry=telemetry_after_rotate,
        )
        new_logs = sorted(log_dir.glob("*.jsonl"))
        total_rot, by_tool_rot = summarize_guard_blocks_from_log(str(rotated_log))
        total_all = 0
        by_tool_all: dict[str, int] = {}
        for lf in new_logs:
            t_part, b_part = summarize_guard_blocks_from_log(str(lf))
            total_all += t_part
            for k, v in b_part.items():
                by_tool_all[k] = by_tool_all.get(k, 0) + v
        total, by_tool = total_all, by_tool_all
        if total < 2 or total_rot < 1:
            raise AssertionError(f"Expected rotated guard_block total >= 2, got {(total_rot, total, by_tool)}")
        summary_compact = format_telemetry_summary({"log_path": str(session_log)}, compact=True)
        summary_full = format_telemetry_summary({"log_path": str(session_log)}, compact=False)

        print(
            json.dumps(
                {
                    "status": "ok",
                    "sync_ms": sync_ms,
                    "search_query": query,
                    "search_ms": search_ms,
                    "vault_a_hits": len(hits_a),
                    "db_size_kb": round(db_a.stat().st_size / 1024, 1) if db_a.exists() else 0.0,
                    "peak_rss_mb": _peak_rss_mb(),
                    "blocked_skipped": blocked_skipped,
                    "allowed_count": len(allowed_cards),
                    "guard_block_total": total,
                    "guard_block_by_tool": by_tool,
                    "compact": summary_compact.splitlines()[0] if summary_compact else "",
                    "full_lines": len(summary_full.splitlines()),
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
                },
                ensure_ascii=False,
            )
        )
        return 0
    finally:
        if keep_temp:
            print(f"[smoke] kept temp dir: {tmp_dir}")
            tmp_ctx.cleanup = lambda: None  # type: ignore[method-assign]
        else:
            tmp_ctx.cleanup()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run upgraded local guard smoke check.")
    parser.add_argument("--keep-temp", action="store_true")
    parser.add_argument("--vault", default=None, help="Optional real Obsidian vault path to benchmark.")
    parser.add_argument("--query", default="BM25")
    args = parser.parse_args()
    return run_smoke(keep_temp=args.keep_temp, vault_override=args.vault, query=args.query)


if __name__ == "__main__":
    raise SystemExit(main())
