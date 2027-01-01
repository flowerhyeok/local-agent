from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from local_agent.telemetry import SessionTelemetry, Timer


class TelemetryTests(unittest.TestCase):
    def test_records_events_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "logs"
            tel = SessionTelemetry(log_dir=log_dir, mode="med", session_id="sess_test")
            timer = Timer()
            tel.record(
                "tool_call", ok=True, tool="read_file", duration_ms=timer.elapsed_ms
            )
            tel.record(
                "tool_call",
                ok=False,
                tool="run_command",
                error_code="TIMEOUT",
                duration_ms=120.5,
            )
            tel.record("llm_turn", prompt_tokens=100, output_tokens=40)
            tel.record("session_end", detail=tel.summary())

            summary = tel.summary()
            self.assertEqual(summary["tool_calls"], 2)
            self.assertEqual(summary["tool_failures"], 1)
            self.assertEqual(summary["prompt_tokens"], 100)
            self.assertEqual(summary["output_tokens"], 40)

            lines = tel.path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 4)
            self.assertEqual(json.loads(lines[1])["error_code"], "TIMEOUT")

    def test_swallows_oserror_on_unwritable_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            blocker = Path(tmp) / "not_a_dir"
            blocker.write_text("file", encoding="utf-8")
            tel = SessionTelemetry(
                log_dir=blocker / "sub", mode="default", session_id="err"
            )
            tel.record("tool_call", ok=True, tool="read_file")
            self.assertEqual(tel.tool_calls, 1)


if __name__ == "__main__":
    unittest.main()
