"""Check metadata and counts for multi-topic public collections."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from embedding import public_check


class PublicTests(unittest.TestCase):
    def test_topics_resources_and_refused_counts(self):
        row = {"tags": ["rain"], "files": [{"name": "map"}]}
        topics = {"a": "first", "b": "second"}
        grades = {("a", "x"): 1, ("b", "x"): 2}
        with (
            patch.object(public_check, "NTCIR", {"source": ("en", "e")}),
            patch.object(
                public_check, "read_topics", return_value=(topics, grades)
            ),
            patch.object(
                public_check, "read_records", return_value={"x": row}
            ),
            patch.object(
                public_check.documents,
                "document",
                return_value=("t", "n", ["c"]),
            ),
        ):
            files, left = public_check.convert(None)
        self.assertEqual(
            [r["family_id"] for r in files["questions"]["cases"]],
            ["en-1", "en-2"],
        )
        self.assertEqual(files["metadata"][0]["tags"], ["rain"])
        self.assertEqual(files["metadata"][0]["resources"], [{"name": "map"}])
        left["refused"] = {"y": {"a": 2, "b": 0}}
        settings = {
            "public_check": {
                "topics": {"en": 2},
                "topics_without_relevant": {"en": 0},
            }
        }
        made = SimpleNamespace(
            split="public",
            settings=settings,
            grades={"a": {"x": 1}, "b": {"x": 2}},
            questions=[{"language": "en"}] * 2,
            ids=["x"],
            corpus=files["corpus"],
        )
        with patch.object(public_check, "QuestionSet", return_value=made):
            counts = public_check.check({}, left)
        self.assertEqual(counts["refused_relevant_grades"], 1)
