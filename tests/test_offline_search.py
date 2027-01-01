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


if __name__ == "__main__":
    unittest.main()
