from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from local_agent.offline_search import OfflineNoteIndex


class OfflineSearchTests(unittest.TestCase):
    def test_sync_incremental_search_and_delete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vault = root / "vault"
            note_a = vault / "01_Courses" / "cardiology.md"
            note_a.parent.mkdir(parents=True)
            note_a.write_text("# 심부전 요약\n\n좌심실 박출률 감소와 이뇨제 관리.", encoding="utf-8")

            note_b = vault / "01_Courses" / "renal.md"
            note_b.write_text("# 신장 생리\n\n사구체 여과율 계산.", encoding="utf-8")

            idx = OfflineNoteIndex(root / "index.sqlite")
            first = idx.sync_vault(vault)
            self.assertEqual(first, {"indexed": 2, "skipped": 0, "removed": 0})

            second = idx.sync_vault(vault)
            self.assertEqual(second, {"indexed": 0, "skipped": 2, "removed": 0})

            hits = idx.search("심부전 이뇨제")
            self.assertTrue(hits)
            self.assertEqual(hits[0].source, "01_Courses/cardiology.md")

            note_b.unlink()
            third = idx.sync_vault(vault)
            self.assertEqual(third["removed"], 1)

    def test_hits_to_evidences_converts_fields(self) -> None:
        from local_agent.knowledge_guard import EvidenceRef, evaluate_evidence
        from local_agent.offline_search import SearchHit, hits_to_evidences

        hits = [
            SearchHit(
                source="01_Courses/cardiology.md",
                locator="심부전 요약",
                excerpt="[이뇨제] 관리",
                score=-1.5,
            )
        ]
        evidences = hits_to_evidences(hits)
        self.assertEqual(len(evidences), 1)
        self.assertIsInstance(evidences[0], EvidenceRef)
        self.assertEqual(evidences[0].source, "01_Courses/cardiology.md")

        decision = evaluate_evidence(evidences, require_locator=True)
        self.assertEqual(decision.status, "allow")

    def test_vault_index_path_isolation_and_tool_runner_search(self) -> None:
        import os
        import tempfile
        from pathlib import Path
        from unittest import mock

        from local_agent.config import AgentConfig
        from local_agent.offline_search import index_db_path_for_vault
        from local_agent.tools import ToolRunner

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vault_a = root / "vault_a"
            vault_b = root / "vault_b"
            (vault_a / "01_Courses").mkdir(parents=True)
            (vault_b / "01_Courses").mkdir(parents=True)

            (vault_a / "01_Courses" / "cardio.md").write_text(
                "# 심부전\n\n베타차단제와 이뇨제 요법.",
                encoding="utf-8",
            )
            (vault_b / "01_Courses" / "neuro.md").write_text(
                "# 뇌졸중\n\n혈전용해제 적응증.",
                encoding="utf-8",
            )

            cache_root = root / "cache"
            path_a1 = index_db_path_for_vault(vault_a, base_dir=cache_root)
            path_a2 = index_db_path_for_vault(vault_a, base_dir=cache_root)
            path_b = index_db_path_for_vault(vault_b, base_dir=cache_root)
            self.assertEqual(path_a1, path_a2)
            self.assertNotEqual(path_a1, path_b)

            cfg = AgentConfig()
            cfg.obsidian_vault = vault_a
            runner = ToolRunner(root, config=cfg)

            fake_home = root / "home"
            with mock.patch.dict(os.environ, {"HOME": str(fake_home)}, clear=False):
                out = runner.search_obsidian_notes("이뇨제", folder="01_Courses")
                self.assertIn("[FTS5]", out)
                self.assertIn("01_Courses/cardio.md", out)

                filtered_out = runner.search_obsidian_notes("이뇨제", folder="99_Other")
                self.assertNotIn("[FTS5]", filtered_out)


if __name__ == "__main__":
    unittest.main()
