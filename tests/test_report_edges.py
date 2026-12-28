"""Check the numbers and file bindings of the printed tables."""

import json
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from embedding import report, search
from tests import test_report


class ReportNumbers(unittest.TestCase):
    def test_list_and_comparison_columns(self):
        row = {
            "ndcg_at_10": {"mean": 0.5, "n": 2},
            "recall_at_20": {"mean": 0.25},
            "recall_at_50": {"mean": 1},
        }
        arm = {
            "ungraded_top10": 1,
            **dict.fromkeys(("vector", "fused", "decided"), row),
        }
        pair = {
            "a": "a",
            "b": "b",
            "n": 2,
            "delta": 0.5,
            "interval_95": [0, 1],
        }
        result = {
            "arms": {},
            "bm25": arm,
            "comparisons": [
                {
                    **pair,
                    "fused": {**pair, "delta": 0},
                    "decided": {**pair, "delta": -0.5},
                }
            ],
        }
        rows = list(report.scores("x", result))
        self.assertEqual(rows[0][5:7], (0.5, 0.25))
        self.assertEqual([r[5] for r in rows[-3:]], [0.5, 0, -0.5])
        with self.assertRaises(ValueError):
            list(report.counts("x", result))

    def test_only_finished_attempts_enter_replay(self):
        row = dict.fromkeys(search.SETTINGS, "")
        row.update(
            stage="1",
            attempt="1",
            name="a",
            status="failed",
            data="",
            seed="1",
            stop_epoch="",
            hours="0",
        )
        rows = {1: {}}
        with (
            patch.object(search, "read_rows", return_value=[row]),
            patch.object(report, "logs", return_value=(0, 0)),
        ):
            list(report.runs(Path(), {"a"}, rows, {"data": {}}))
        self.assertEqual(rows[1], {})

    def test_gain_requires_the_exact_files(self):
        fixture = test_report.ReportTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        args = report.arguments(fixture.argv)
        result = json.loads((fixture.out / "test.json").read_text())
        plan = tomllib.loads(fixture.plan.read_text())
        for name, value in (
            ("rankings_sha256", "other"),
            ("set", {"sha256": {}}),
        ):
            with self.assertRaises(ValueError):
                list(
                    report.gain(
                        args,
                        {"test": {**result, name: value}},
                        plan,
                        fixture.spec,
                    )
                )
        result["descriptive"] = True
        path = fixture.root / "stage-1-final.json"
        path.write_text(json.dumps(result))
        with self.assertRaises(ValueError):
            report.read_score(path, {}, {"base", "r01"}, fixture.spec)

    def test_opening_and_rehearsal(self):
        events = [
            {
                "output": "test.json",
                "time": "2026-01-01",
                "state": "started",
                "final_sha256": x,
            }
            for x in ("a", "b")
        ]
        with (
            patch.object(report, "sha256", return_value="a"),
            patch.object(report, "jsonl", return_value=events),
        ):
            rows = report.openings([Path("q")], {"splits": {"q": "test"}})
            self.assertEqual(
                [row[-1] for row in rows], ["opening", "rehearsal"]
            )
