"""Check the final plan and the journal with stand-ins for the vectors."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from embedding import finals
from embedding.artifacts import sha256, write_jsonl
from embedding.search import Stop


class FinalPlanTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output = self.root / "test.json"
        self.staged = self.root / "stage"
        self.ranks = self.root / "rankings.jsonl"
        self.ranks.write_text("first")
        self.files = {"qrels": "g"}
        self.q = SimpleNamespace(split="test", summary={"sha256": self.files})
        self.record = finals.Record([], Mock(), "a", False, output="test")
        self.record.note(
            "ranked",
            rankings_sha256=sha256(self.ranks),
            grades_sha256=self.files.copy(),
        )

    def test_plan_and_median(self):
        files, groups = finals.plan("c2", [])
        self.assertEqual(files["dev-fp32.json"], "dev")
        self.assertEqual(groups["primary"], {"test.json": [("base", "c2")]})
        other = groups["baselines"]
        self.assertEqual(other["public.json"], [("base", "c2")])
        self.assertEqual(other["test.json"], [("bm25", "c2"), ("c1", "c2")])
        self.assertEqual(
            other["dev.json"], other["public.json"] + other["test.json"]
        )
        self.assertEqual(
            finals.median_seed({1: 0.9, 2: 0.3, 3: 0.4}, [1, 2, 3]), 3
        )

    def test_plan_binding(self):
        arm = {
            "recipe": "base",
            "seed": 0,
            "format": "q8_0",
            "weights_sha256": sha256(self.ranks),
        }
        plan = {
            "groups": {"primary": {"test.json": [["base", "bm25"]]}},
            "test": {"sha256": {}, "arm": [arm]},
            "results": {"test.json": "test"},
            "settings_sha256": "s",
        }
        self.q.settings = {
            "search": {"fit_seeds": [1, 2, 3]},
            "baselines": {"base": {}},
        }
        self.files["settings"] = "s"
        with patch.object(finals, "weights_of", return_value=self.ranks):
            for change, reason in (
                ({"results": {}}, "planned"),
                ({"settings_sha256": "x"}, "settings"),
            ):
                with self.assertRaisesRegex(Stop, reason):
                    finals.planned_run(plan | change, self.q, {}, self.output)
            self.ranks.write_text("other")
            with self.assertRaisesRegex(Stop, "model"):
                finals.planned_run(plan, self.q, {}, self.output)
        self.q.questions = []
        with patch.object(finals, "encode", return_value=None):
            (made,) = finals.encode_all(
                {"models": self.root},
                [arm],
                SimpleNamespace(split="public", questions=[]),
                self.root / "vectors",
            )
            self.assertEqual(made["documents"].name, "public.npy")

    def test_journal_stops_incompatible_restarts(self):
        record = self.record
        record.start()
        record.note("started", time="later")
        self.assertEqual(record.last("started")["time"], "later")
        again = finals.Record(record.lines, Mock(), "b", False, output="test")
        with self.assertRaisesRegex(Stop, "commit"):
            again.start()
        again.repaired = True
        again.start()
        self.assertEqual(again.last("repaired")["commit"], "b")
        with patch.object(finals, "load_results") as load:
            finals.open_set({}, self.q, self.output, record)
            load.assert_called_once_with({}, self.root, without=("test.json",))
            record.alone = False
            with self.assertRaisesRegex(Stop, "another plan"):
                finals.open_set({}, self.q, self.output, record)
            record.alone = True
            self.output.touch()
            with self.assertRaisesRegex(Stop, "journal"):
                finals.open_set({}, self.q, self.output, record)

    def test_interruption_and_grades(self):
        args = (self.q, self.staged, self.record, [])
        self.staged.touch()
        with self.assertRaisesRegex(Stop, "no start"):
            finals.note_inputs(*args)
        self.staged.unlink()
        finals.note_inputs(*args)
        self.record.last("scoring")["time"] = "now"
        with self.assertRaisesRegex(Stop, "no result"):
            finals.note_inputs(*args)
        self.record.repaired = True
        self.files["qrels"] = "changed"
        with self.assertRaisesRegex(Stop, "other files"):
            finals.note_inputs(*args[:3], [self.ranks])
        self.q.grades = {"q": {"x": 2}}
        self.q.undecidable = {}
        with self.assertRaisesRegex(Stop, "grades"):
            finals.check_votes(self.q, self.ranks, [self.ranks])

    def test_target_outside_top_ten_and_changed_ranking(self):
        write_jsonl(self.ranks, [{"key": "q", "ranks": {"m": ["a"]}}])
        self.q.keys = ["q"]
        self.q.questions = [{"targets": {"x"}}]
        self.q.without_grade = lambda found: [
            (s - {"a"}, set()) for s in found
        ]
        self.assertEqual(finals.without_grade(self.q, self.ranks), 1)
        self.record.last("ranked")["rankings_sha256"] = sha256(self.ranks)
        args = (self.q, [], [], self.root, self.output, self.record, [])
        with patch.object(
            finals,
            "write_rankings",
            side_effect=lambda *args: args[-1].write_text("other"),
        ):
            with self.assertRaisesRegex(Stop, "graded"):
                finals.score_ranked(*args)
        with (
            patch.object(
                finals,
                "write_rankings",
                side_effect=lambda *args: args[-1].write_bytes(
                    self.ranks.read_bytes()
                ),
            ),
            patch.object(finals, "without_grade", return_value=0),
            patch.object(
                finals,
                "score_set",
                side_effect=lambda *_, **__: self.output.write_text(
                    '{"rankings_sha256":"other"}'
                ),
            ),
        ):
            with self.assertRaisesRegex(Stop, "other rankings"):
                finals.score_ranked(*args)
