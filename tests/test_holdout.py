"""Exercise the coordinator CLI with synthetic questions and rankings."""

import hashlib
import io
import json
import stat
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from embedding import holdout

CASE = "SYNTHETIC_CASE"
FIRST_KEY = "SYNTHETIC_CASE/1"
FOLLOW_UP_KEY = "SYNTHETIC_CASE/2"
TURN = "ＳＹＮＴＨＥＴＩＣ_FIRST AND?"
FOLLOW_UP = "SYNTHETIC_FOLLOW_UP!"
TITLE = "SYNTHETIC_TITLE"
ANCHOR = "SYNTHETIC_ANCHOR"
SECOND = "SYNTHETIC_SECOND_ANCHOR"
PROMPTS = [
    "task: search result | query: SYNTHETIC_FIRST and",
    "task: search result | query: SYNTHETIC_FOLLOW_UP",
]


def turn(
    number, query, anchors, *, behavior="search", status="metadata_draft"
):
    return {
        "turn": number,
        "query": query,
        "expected": {
            "behavior": behavior,
            "status": status,
            "datasets": [
                {"dataset_id": anchor, "title": TITLE, "role": "anchor"}
                for anchor in anchors
            ],
        },
    }


def deck(split):
    return {
        "split": split,
        "cases": [
            {
                "case_id": CASE,
                "level": "medium",
                "turns": [
                    turn(1, TURN, [ANCHOR, SECOND]),
                    turn(2, FOLLOW_UP, []),
                    turn(3, "SYNTHETIC_SKIP", [], behavior="clarify"),
                    turn(4, "SYNTHETIC_DEFER", [], status="條件待確認"),
                ],
            }
        ],
    }


def synthetic_rankings():
    fillers = [f"SYNTHETIC_FILLER_{i}" for i in range(52)]
    return {
        "A": {
            FIRST_KEY: [*fillers[:12], ANCHOR, *fillers[12:30], SECOND],
            FOLLOW_UP_KEY: [ANCHOR],
        },
        "C1": {FIRST_KEY: [ANCHOR, SECOND], FOLLOW_UP_KEY: []},
        "C2": {FIRST_KEY: [SECOND, *fillers[:49], ANCHOR], FOLLOW_UP_KEY: []},
    }


class HoldoutTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.questions = self.directory / "questions.json"
        self.questions.write_text(
            json.dumps(deck("holdout")), encoding="utf-8"
        )
        self.output = self.directory / "output"

    def argv(self, output=None):
        return [
            "--questions",
            str(self.questions),
            "--arms",
            "A",
            "C1",
            "C2",
            "--work",
            str(self.directory),
            "--baseline-work",
            str(self.directory),
            "--bakeoff",
            str(self.directory),
            "--private-output",
            str(output or self.output),
        ]

    def invoke(self, output=None):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = holdout.main(self.argv(output))
        return code, stdout.getvalue(), stderr.getvalue()

    def assert_no_input(self, stdout, stderr):
        for item in (TURN, FOLLOW_UP, CASE, TITLE, ANCHOR, SECOND, *PROMPTS):
            self.assertNotIn(item, stdout)
            self.assertNotIn(item, stderr)

    def test_counts_only_and_private_artifact(self):
        def rank_fixture(_args, _options, queries, prompts):
            self.assertEqual(prompts, PROMPTS)
            self.assertEqual(
                [q["key"] for q in queries],
                [
                    FIRST_KEY,
                    FOLLOW_UP_KEY,
                ],
            )
            print(TURN)
            print(TITLE, ANCHOR, file=sys.stderr)
            return synthetic_rankings()

        with (
            patch.object(holdout, "encoder_options"),
            patch.object(holdout, "rank_arms", side_effect=rank_fixture),
        ):
            code, stdout, stderr = self.invoke()

        self.assertEqual((code, stderr), (0, ""))
        self.assert_no_input(stdout, stderr)
        report = json.loads(stdout)
        overall = report["overall"]
        self.assertEqual(report, {"overall": overall, "medium": overall})
        self.assertEqual(overall["turns"], 2)
        for arm, expected in (
            ("A", (0, 0.5, 1)),
            ("C1", (1, 1, 1)),
            ("C2", (1, 0.5, 0.5)),
        ):
            self.assertEqual(
                overall["arms"][arm],
                {
                    metric: {"n": 1, "mean": mean}
                    for metric, mean in zip(holdout.METRICS, expected)
                },
            )
        self.assertEqual(
            overall["paired_bootstrap"]["C1-A"]["anchor_at_10"],
            {
                "n": 1,
                "delta": 1,
                "interval_95": [1, 1],
            },
        )
        self.assertEqual(
            overall["paired_bootstrap"]["C2-A"]["recall_at_50"],
            {
                "n": 1,
                "delta": -0.5,
                "interval_95": [-0.5, -0.5],
            },
        )
        rankings = self.output / "rankings.jsonl"
        self.assertEqual(stat.S_IMODE(self.output.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(rankings.stat().st_mode), 0o600)
        output = rankings.read_text(encoding="utf-8")
        rows = [json.loads(line) for line in output.splitlines()]
        expected = synthetic_rankings()
        self.assertEqual(
            rows,
            [
                {
                    "key": key,
                    "ranks": {arm: expected[arm][key] for arm in expected},
                }
                for key in expected["A"]
            ],
        )
        self.assertNotIn(TITLE, output)
        self.assertNotIn(FOLLOW_UP, output)

    def test_rejects_open_permissions_repo_and_symlink(self):
        real_output = self.directory / "private"
        real_output.mkdir(mode=0o700)
        link = self.directory / "alias"
        link.symlink_to(real_output, target_is_directory=True)
        repo = Path(holdout.__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(dir=repo) as inside:
            for target in (Path(inside), link):
                with self.subTest(target=target.name):
                    self.assertEqual(
                        self.invoke(target), (2, "", "E_OUTPUT\n")
                    )
            self.assertEqual(list(Path(inside).iterdir()), [])
        self.output.mkdir()
        for mode in (0o755, 0o740):
            with self.subTest(mode=mode):
                self.output.chmod(mode)
                self.assertEqual(self.invoke(), (2, "", "E_OUTPUT\n"))
                self.assertEqual(
                    stat.S_IMODE(self.output.stat().st_mode), mode
                )
                self.assertEqual(list(self.output.iterdir()), [])
        self.assertEqual(list(real_output.iterdir()), [])

    def test_errors_never_echo_arguments_or_inputs(self):
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "embedding.holdout",
                *self.argv(),
                f"--{ANCHOR}",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            (result.returncode, result.stdout, result.stderr),
            (2, "", "E_ARGS\n"),
        )
        with (
            patch.object(holdout, "encoder_options"),
            patch.object(holdout, "rank_arms", side_effect=ValueError(TURN)),
        ):
            self.assertEqual(self.invoke(), (2, "", "E_EVALUATION\n"))
        self.assertEqual(list(self.output.iterdir()), [])
        self.questions.write_text(
            json.dumps(
                {
                    "split": "holdout",
                    "cases": [{"level": TITLE}],
                }
            ),
            encoding="utf-8",
        )
        with patch.object(holdout, "encoder_options"):
            self.assertEqual(self.invoke(), (2, "", "E_INPUT\n"))

    def test_dev_uses_only_the_adjudicated_subset_after_matching_prompts(self):
        deck_bytes = json.dumps(deck("dev")).encode()
        self.questions.write_bytes(deck_bytes)
        freeze = self.directory / "evaluation.jsonl"
        index = {
            "questions_sha256": hashlib.sha256(deck_bytes).hexdigest(),
            "prompted_queries_sha256": hashlib.sha256(
                json.dumps(PROMPTS, ensure_ascii=False).encode()
            ).hexdigest(),
            "queries": [
                {"key": FIRST_KEY, "level": "medium", "anchors": [SECOND]},
                {"key": FOLLOW_UP_KEY, "level": "medium", "anchors": []},
            ],
        }
        freeze.write_text(json.dumps(index) + "\n", encoding="utf-8")
        freeze.chmod(0o600)
        queries, prompts = holdout.load_queries(holdout.arguments(self.argv()))
        self.assertEqual(prompts, PROMPTS)
        self.assertEqual([q["anchors"] for q in queries], [{SECOND}, set()])

        index["prompted_queries_sha256"] = "wrong"
        freeze.write_text(json.dumps(index) + "\n", encoding="utf-8")
        with patch.object(holdout, "encoder_options"):
            self.assertEqual(self.invoke(), (2, "", "E_INPUT\n"))
