from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from local_agent.knowledge_guard import (
    content_hash,
    deduplicate_flashcards,
    normalize_tags,
    plan_obsidian_note,
    to_wikilink,
)


class KnowledgeGuardTests(unittest.TestCase):
    def test_obsidian_create_append_and_skip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp) / "vault"
            body = "좌심실은 전신 순환을 담당한다."

            plan1 = plan_obsidian_note(
                vault,
                "01_Courses/ANAT/심장.md",
                body,
                related_notes=["판막_정리.md", "순환계"],
            )
            self.assertEqual(plan1.action, "create")
            self.assertEqual(plan1.backlinks, ("[[판막_정리]]", "[[순환계]]"))

            plan1.target_path.parent.mkdir(parents=True, exist_ok=True)
            digest = content_hash(body)
            plan1.target_path.write_text(
                f"---\nsource_hash: {digest}\n---\n{body}\n",
                encoding="utf-8",
            )

            plan_dup = plan_obsidian_note(vault, "01_Courses/ANAT/심장.md", body)
            self.assertEqual(plan_dup.action, "skip")
            self.assertEqual(plan_dup.reason, "duplicate_content")

            plan_append = plan_obsidian_note(
                vault,
                "01_Courses/ANAT/심장.md",
                "관상동맥은 대동맥 기시부에서 분지한다.",
            )
            self.assertEqual(plan_append.action, "append")

    def test_flashcard_dedup_and_med_tags(self) -> None:
        cards = [
            {
                "deck": "ANAT",
                "front": "Corazón!",
                "back": "심장",
                "tags": ["Heart", "heart"],
            },
            {"deck": "ANAT", "front": "corazón", "back": "심장 중복", "tags": []},
            {"deck": "ANAT", "front": "Aorta", "back": "대동맥", "tags": ["Vessel"]},
        ]
        kept, skipped = deduplicate_flashcards(cards, course="ANAT", mode="med")
        self.assertEqual(skipped, 1)
        self.assertEqual(len(kept), 2)
        self.assertIn("needs_review", kept[0].tags)
        self.assertIn("cuba-med::anat", kept[0].tags)
        self.assertEqual(to_wikilink("01_Courses/ANAT/심장.md"), "[[심장]]")

    def test_normalize_tags_dedupes_case(self) -> None:
        tags = normalize_tags(["Physio", "physio", "  Cardio  "])
        self.assertEqual(tags, ["physio", "cardio"])

    def test_evaluate_evidence_decisions(self) -> None:
        from local_agent.knowledge_guard import EvidenceRef, evaluate_evidence

        blocked = evaluate_evidence([], tags=["Med", "ANAT"])
        self.assertEqual(blocked.status, "block")
        self.assertIn("missing_evidence_source", blocked.reasons)

        warned = evaluate_evidence(
            [EvidenceRef(source="anatomy.pdf", locator="", excerpt="")],
            require_locator=True,
            tags=["Med", "med"],
        )
        self.assertEqual(warned.status, "warn")
        self.assertIn("missing_evidence_locator", warned.reasons)
        self.assertIn("missing_evidence_excerpt", warned.reasons)

        allowed = evaluate_evidence(
            [EvidenceRef(source="anatomy.pdf", locator="p.14", excerpt="좌심실 순환")],
            require_locator=True,
            tags=["Med", "Heart"],
        )
        self.assertEqual(allowed.status, "allow")
        self.assertEqual(allowed.reasons, [])
        self.assertEqual(allowed.normalized_tags, ["med", "heart"])


if __name__ == "__main__":
    unittest.main()
