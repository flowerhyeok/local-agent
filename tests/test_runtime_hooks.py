from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from local_agent.runtime_hooks import (
    classify_error_code,
    compact_dropped_history,
    prepare_anki_batch,
    prepare_obsidian_write,
    run_instrumented_tool,
)
from local_agent.telemetry import SessionTelemetry


class RuntimeHooksTests(unittest.TestCase):
    def test_instrumented_tool_success_and_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tel = SessionTelemetry(Path(tmp), mode="default", session_id="hooks_1")
            out_ok, ok = run_instrumented_tool(tel, "read_file", lambda: "hello")
            self.assertTrue(ok)
            self.assertEqual(out_ok, "hello")

            def boom() -> str:
                raise TimeoutError("command timed out")

            out_err, ok_err = run_instrumented_tool(tel, "run_command", boom)
            self.assertFalse(ok_err)
            self.assertIn("TIMEOUT", out_err)
            self.assertEqual(tel.tool_calls, 2)
            self.assertEqual(tel.tool_failures, 1)

    def test_compact_dropped_history_merges_notes(self) -> None:
        dropped = [{"role": "tool", "content": "updated local_agent/runtime_hooks.py"}]
        merged = compact_dropped_history(
            dropped, existing_note="[초기 메모]", max_chars=400
        )
        self.assertIn("[초기 메모]", merged)
        self.assertIn("local_agent/runtime_hooks.py", merged)

    def test_prepare_obsidian_and_anki_hooks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp) / "vault"
            prep = prepare_obsidian_write(
                vault,
                "01_Courses/ANAT/심장.md",
                "좌심실 수축",
                related_notes=["판막.md"],
            )
            self.assertEqual(prep.action, "create")
            self.assertIn("[[판막]]", prep.content)

            cards, skipped = prepare_anki_batch(
                [
                    {"deck": "ANAT", "front": "Corazón", "back": "심장", "tags": []},
                    {"deck": "ANAT", "front": "corazón", "back": "심장2", "tags": []},
                ],
                course="ANAT",
                mode="med",
            )
            self.assertEqual(len(cards), 1)
            self.assertEqual(skipped, 1)

    def test_classify_error_code(self) -> None:
        self.assertEqual(classify_error_code("BLOCKED by policy"), "BLOCKED")
        self.assertEqual(classify_error_code("JSON decode error"), "PARSE_ERROR")

    def test_prepare_hooks_knowledge_guard_enforcement(self) -> None:
        import tempfile
        from pathlib import Path

        from local_agent.knowledge_guard import EvidenceRef
        from local_agent.runtime_hooks import prepare_anki_batch, prepare_obsidian_write

        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp)
            blocked_ev = [EvidenceRef(source="", locator="", excerpt="")]
            warn_ev = [EvidenceRef(source="textbook.pdf", locator="", excerpt="")]
            ok_ev = [EvidenceRef(source="textbook.pdf", locator="p.12", excerpt="Key quote")]

            obs_blocked = prepare_obsidian_write(
                vault,
                "notes/card.md",
                "body",
                evidences=blocked_ev,
            )
            self.assertEqual(obs_blocked.action, "skip")
            self.assertTrue(obs_blocked.reason.startswith("blocked_by_knowledge_guard:"))

            obs_warn_default = prepare_obsidian_write(
                vault,
                "notes/card.md",
                "body",
                evidences=warn_ev,
                strict=False,
            )
            self.assertEqual(obs_warn_default.action, "create")

            obs_warn_strict = prepare_obsidian_write(
                vault,
                "notes/card.md",
                "body",
                evidences=warn_ev,
                strict=True,
            )
            self.assertEqual(obs_warn_strict.action, "skip")

            cards = [{"front": "Q1", "back": "A1"}]
            anki_blocked, skipped = prepare_anki_batch(cards, evidences=blocked_ev)
            self.assertEqual(anki_blocked, [])
            self.assertEqual(skipped, 1)

            anki_ok, _ = prepare_anki_batch(cards, evidences=ok_ev, strict=True)
            self.assertEqual(len(anki_ok), 1)

    def test_guard_block_records_telemetry(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        from local_agent.knowledge_guard import EvidenceRef
        from local_agent.runtime_hooks import prepare_anki_batch, prepare_obsidian_write
        from local_agent.telemetry import SessionTelemetry

        blocked_ev = [EvidenceRef(source="", locator="", excerpt="")]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            telemetry = SessionTelemetry(
                session_id="test-guard",
                mode="default",
                log_dir=root / "logs",
            )
            res = prepare_obsidian_write(
                root / "vault",
                "notes/card.md",
                "body",
                evidences=blocked_ev,
                telemetry=telemetry,
            )
            self.assertEqual(res.action, "skip")

            cards, skipped = prepare_anki_batch(
                [{"front": "Q", "back": "A"}],
                evidences=blocked_ev,
                telemetry=telemetry,
            )
            self.assertEqual(cards, [])
            self.assertEqual(skipped, 1)

            summary = telemetry.summary()
            self.assertIn("tool_calls", summary)
            self.assertIn("tool_failures", summary)
            log_lines = Path(summary["log_path"]).read_text(encoding="utf-8").splitlines()
            records = [json.loads(line) for line in log_lines if line.strip()]
            guard_records = [r for r in records if r.get("event") == "guard_block"]
            self.assertEqual(len(guard_records), 2)
            self.assertTrue(all(r.get("error_code") == "BLOCKED" for r in guard_records))

    def test_collect_anki_evidences_and_strict_block(self) -> None:
        import os
        import tempfile
        from pathlib import Path
        from unittest import mock

        from local_agent.config import AgentConfig
        from local_agent.study_tools import collect_anki_evidences, create_anki_cards

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vault = root / "vault"
            (vault / "01_Courses").mkdir(parents=True)
            (vault / "01_Courses" / "heart.md").write_text(
                "# 심장\n\n좌심실은 전신 순환을 담당한다.",
                encoding="utf-8",
            )

            cfg = AgentConfig()
            cfg.obsidian_vault = vault
            cfg.anki_staging_dir = root / "staging"

            cards = [{"front": "좌심실 기능", "back": "전신 순환"}]
            fake_home = root / "home"
            with mock.patch.dict(os.environ, {"HOME": str(fake_home)}, clear=False):
                evs = collect_anki_evidences(cfg, cards)
                self.assertTrue(len(evs) >= 1)

                blocked = create_anki_cards(
                    cfg,
                    lambda _msg: True,
                    cards,
                    evidences=[],
                    strict=True,
                )
                self.assertIn("[BLOCKED]", blocked)

    def test_format_telemetry_summary_includes_guard_blocks(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        from local_agent.runtime_hooks import format_telemetry_summary

        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "session.jsonl"
            records = [
                {"event": "guard_block", "tool": "prepare_obsidian_write", "error_code": "BLOCKED"},
                {"event": "guard_block", "tool": "prepare_anki_batch", "error_code": "BLOCKED"},
                {"event": "guard_block", "tool": "prepare_anki_batch", "error_code": "BLOCKED"},
            ]
            log_file.write_text(
                "\n".join(json.dumps(r) for r in records) + "\n",
                encoding="utf-8",
            )
            summary = {
                "session_id": "s-guard",
                "mode": "med",
                "tool_calls": 3,
                "tool_failures": 3,
                "prompt_tokens": 100,
                "output_tokens": 50,
                "log_path": str(log_file),
            }
            full = format_telemetry_summary(summary)
            compact = format_telemetry_summary(summary, compact=True)
            self.assertIn("가드 차단: 3회", full)
            self.assertIn("prepare_anki_batch:2", full)
            self.assertIn("blocks=3 (prepare_anki_batch:2, prepare_obsidian_write:1)", compact)


if __name__ == "__main__":
    unittest.main()


class TelemetryFormatTests(unittest.TestCase):
    def test_format_telemetry_summary_full_and_compact(self) -> None:
        from local_agent.runtime_hooks import format_telemetry_summary

        summary = {
            "session_id": "sess_1",
            "mode": "med",
            "tool_calls": 4,
            "tool_failures": 1,
            "prompt_tokens": 250,
            "output_tokens": 90,
            "log_path": "/tmp/sess_1.jsonl",
        }
        full = format_telemetry_summary(summary)
        self.assertIn("sess_1", full)
        self.assertIn("25.0%", full)

        compact = format_telemetry_summary(summary, compact=True)
        self.assertIn("tools=4", compact)
        self.assertIn("250in/90out", compact)

    def test_format_telemetry_summary_handles_zero_calls(self) -> None:
        from local_agent.runtime_hooks import format_telemetry_summary

        text = format_telemetry_summary({"session_id": "empty"})
        self.assertIn("0회 (실패: 0회, 0.0%)", text)
