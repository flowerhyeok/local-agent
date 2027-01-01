from __future__ import annotations

import unittest

from local_agent.context_compactor import build_compaction_note, extract_anchors


class ContextCompactorTests(unittest.TestCase):
    def test_extracts_files_errors_and_decisions(self) -> None:
        messages = [
            {
                "role": "tool",
                "content": "wrote local_agent/telemetry.py and notes/plan.md",
            },
            {"role": "tool", "content": "run_command failed with TIMEOUT on pytest"},
            {"role": "assistant", "content": "모드 변경됨: med (ANAT)"},
        ]
        anchors = extract_anchors(messages)
        self.assertIn("local_agent/telemetry.py", anchors.files)
        self.assertIn("notes/plan.md", anchors.files)
        self.assertTrue(any("TIMEOUT" in e for e in anchors.errors))
        self.assertTrue(any("med" in d for d in anchors.decisions))

    def test_compaction_note_respects_budget(self) -> None:
        messages = [
            {
                "role": "tool",
                "content": " ".join(f"local_agent/mod_{i}.py" for i in range(40)),
            }
        ]
        note = build_compaction_note(messages, max_chars=120)
        self.assertLessEqual(len(note), 120)
        self.assertIn("[압축된 이전 문맥 요약]", note)


if __name__ == "__main__":
    unittest.main()
