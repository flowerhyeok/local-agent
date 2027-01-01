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
