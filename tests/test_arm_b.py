import tempfile
import unittest
from pathlib import Path

from embedding.artifacts import private_file, write_jsonl
from embedding.catalog import newest
from embedding.dedup import Lexical, fields, questions
from embedding.mine import BM25, eligible
from embedding.sources import european_text, licensed_usa, portal, row


class ArmBTests(unittest.TestCase):
    def test_portal_uses_full_record_and_scope_conflict(self):
        args = (
            "en",
            "1",
            "Bird Count 2025",
            "Seasonal survey",
            "Public Agency",
        )
        title, tags = portal(*args, tags=["Reserve"], temporal="2025")
        self.assertEqual(title["query"], args[2])
        self.assertEqual(tags["query"], "Reserve | Public Agency")
        self.assertIn("title: Bird Count 2025", title["document"]["text"])
        self.assertIn(
            "description: Seasonal survey", title["document"]["text"]
        )
        (other, _) = portal("en", "2", "Bird Count 2024", args[3], args[4])
        title["source"] = other["source"] = "fixture"
        self.assertTrue(eligible(title, other))
        self.assertTrue(
            licensed_usa("https://creativecommons.org/publicdomain/zero/1.0/")
        )
        self.assertFalse(licensed_usa("https://example.test/CC0"))

    def test_eu_checks_declared_and_written_language(self):
        record = {
            "title": {"de": "Vögel"},
            "description": {"de": "Vögel der Stadt."},
            "language": [{"id": "de"}],
            "translation_meta": {
                "details": {"de": {"machine_translated": False}}
            },
        }
        self.assertIsNone(european_text(record, "de", lambda _: "en"))
        self.assertIsNotNone(european_text(record, "de", lambda _: "de"))
        record["language"][0]["id"] = "en"
        self.assertIsNone(european_text(record, "de", lambda _: "de"))

    def test_negative_must_be_a_different_unjudged_entity(self):
        anchor = row(
            "en",
            "Bird Count",
            "1",
            "",
            "Birds",
            entity="birds",
            excluded=["2"],
        )
        anchor["source"] = "portal"
        for key, entity, source in (
            ("2", "unrelated", "portal"),
            ("3", "birds", "portal"),
            ("3", "unrelated", "mirror"),
        ):
            candidate = row("en", "Trees", key, "", "Elm", entity=entity)
            candidate["source"] = source
            self.assertFalse(eligible(anchor, candidate))
        candidate["source"] = "portal"
        self.assertTrue(eligible(anchor, candidate))

    def test_bm25_ranks_source_text(self):
        index = BM25(["urban salamanders", "recycling calendars"])
        self.assertEqual(index.scores("salamanders").most_common(1)[0][0], 0)

    def test_newest_public_catalog_and_lexical_similarity(self):
        old = dict(
            dataset_id="1",
            title="Old",
            notes="",
            state="active",
            visibility="public",
            metadata_created="2020-01-01",
        )
        newest_public = dict(
            old,
            dataset_id="2",
            title="Upland Bird Counts",
            metadata_created="2025-01-01T00:00:00Z",
        )
        private = dict(
            newest_public,
            dataset_id="3",
            title="Private",
            visibility="private",
            metadata_created="2026-01-01",
        )
        ((key, title, _),) = newest([private, old, newest_public], 1)
        self.assertEqual(key, "2")
        self.assertTrue(Lexical([title], 0.76).matches("Upland bird counts!"))

    def test_private_question_contract_and_negative_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.json"
            write_jsonl(
                path,
                [
                    {
                        "split": "dev",
                        "cases": [
                            {"turns": [{"query": "Bird count"}]},
                        ],
                    }
                ],
            )
            self.assertEqual(
                questions(private_file(path), "dev"), ["Bird count"]
            )
            with self.assertRaises(ValueError):
                questions(path, "sealed")

        pair = row("en", "Bird count", "1", "Birds", "Bird text")
        pair["negatives"] = [
            row("en", "Trees", "2", "Trees", "Tree text")["document"]
        ]
        self.assertIn("Tree text", fields(pair))
