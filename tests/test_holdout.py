"""Exercise the coordinator CLI with synthetic questions and rankings."""

import hashlib
import io
import json
import random
import stat
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from embedding import holdout, metrics, pool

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
                    for metric, mean in zip(
                        holdout.METRICS, expected, strict=True
                    )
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


class GradedHoldoutTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.questions = self.directory / "questions.json"
        self.questions.write_text(
            json.dumps(deck("holdout")), encoding="utf-8"
        )
        self.output = self.directory / "output"
        self.qrels = self.directory / "fixture.qrels"
        self.filler = [f"SYNTHETIC_GRADE_ZERO_{i}" for i in range(8)]
        self.related = "SYNTHETIC_RELEVANT_NONANCHOR"
        self.unjudged = "SYNTHETIC_UNJUDGED"
        self.grades = {
            FIRST_KEY: {
                ANCHOR: 2,
                self.related: 1,
                **dict.fromkeys(self.filler, 0),
            },
            FOLLOW_UP_KEY: {self.filler[0]: 0},
        }
        # Exercise both conventional iteration tokens and whitespace forms.
        self.qrels.write_text(
            "".join(
                f"{key}\tQ0\t{dataset}\t{grade}\n"
                if grade
                else f"{key} 0 {dataset} {grade}\n"
                for key, grades in self.grades.items()
                for dataset, grade in grades.items()
            ),
            encoding="utf-8",
        )
        self.qrels.chmod(0o600)
        self.vectors = {
            "A": {
                FIRST_KEY: [self.related, ANCHOR],
                FOLLOW_UP_KEY: self.filler[:1],
            },
            "C1": {
                FIRST_KEY: [ANCHOR, self.related, *self.filler, self.unjudged],
                FOLLOW_UP_KEY: [],
            },
        }
        self.final = {
            "A": {FIRST_KEY: [ANCHOR, self.related], FOLLOW_UP_KEY: []},
            "C1": {FIRST_KEY: [self.related], FOLLOW_UP_KEY: []},
        }

    def write_ranks(self, name, rankings):
        artifact = self.directory / name
        with artifact.open("w", encoding="utf-8") as stream:
            for key in self.grades:
                print(
                    json.dumps(
                        {
                            "key": key,
                            "ranks": {
                                arm: turns[key]
                                for arm, turns in rankings.items()
                            },
                        }
                    ),
                    file=stream,
                )
        artifact.chmod(0o600)
        return str(artifact)

    def invoke(self, *flags, include_final=True):
        args = [
            "--questions",
            str(self.questions),
            "--private-output",
            str(self.output),
            "--arms",
            "A",
            "C1",
            "--qrels",
            str(self.qrels),
            "--vector-rankings",
            self.write_ranks("vectors.jsonl", self.vectors),
        ]
        if include_final:
            args.extend(
                [
                    "--end-to-end-rankings",
                    self.write_ranks("final.jsonl", self.final),
                ]
            )
        return subprocess.run(
            [sys.executable, "-B", "-m", "embedding.holdout", *args, *flags],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_full_coverage_scores_both_stages_with_validation_metrics(self):
        proc = self.invoke()
        self.assertEqual((proc.returncode, proc.stderr), (0, ""))
        report = json.loads(proc.stdout)
        self.assertEqual(set(report), {"end_to_end", "vector_stage"})
        queries = holdout.queries_from_deck(deck("holdout"))
        for query in queries:
            query["grades"] = self.grades[query["key"]]
        keys = list(self.grades)
        for stage, ranks in (
            ("end_to_end", self.final),
            ("vector_stage", self.vectors),
        ):
            validation = pool.score_phase(
                queries, ranks, {"overall": keys}, set()
            )
            for arm, arm_scores in report[stage]["arms"].items():
                expected = validation["scores"]["overall"][arm]
                self.assertEqual(
                    arm_scores["ndcg_at_10"], expected["ndcg_at_10"]
                )
                self.assertEqual(
                    arm_scores["success_at_10"], expected["anchor_at_10"]
                )
                self.assertEqual(
                    arm_scores["recall_at_10"],
                    metrics.mean_scores(
                        metrics.by_turn(queries, ranks[arm]),
                        keys,
                        metrics=("recall_at_10",),
                    )["recall_at_10"],
                )
        final = report["end_to_end"]
        vector = report["vector_stage"]
        self.assertEqual(
            final["arms"]["C1"]["recall_at_10"], {"n": 1, "mean": 0.5}
        )
        self.assertEqual(
            final["arms"]["A"]["ndcg_at_10"], {"n": 1, "mean": 1.0}
        )
        for stage, success_delta in ((final, -1), (vector, 0)):
            comparison = stage["paired_bootstrap"]["C1-A"]
            self.assertEqual(
                comparison["success_at_10_delta_turns"], success_delta
            )
            delta = (
                stage["arms"]["C1"]["ndcg_at_10"]["mean"]
                - stage["arms"]["A"]["ndcg_at_10"]["mean"]
            )
            self.assertEqual(
                comparison["ndcg_at_10"],
                {"n": 1, "delta": delta, "interval_95": [delta, delta]},
            )

    def test_one_unjudged_pair_in_either_stage_refuses_with_counts_only(self):
        for rankings in (self.final, self.vectors):
            with self.subTest(
                stage="final" if rankings is self.final else "vector"
            ):
                original = rankings["C1"][FIRST_KEY]
                rankings["C1"][FIRST_KEY] = [self.unjudged]
                proc = self.invoke()
                self.assertEqual((proc.returncode, proc.stdout), (2, ""))
                self.assertEqual(json.loads(proc.stderr), {"A": 0, "C1": 1})
                self.assertEqual(list(self.output.iterdir()), [])
                rankings["C1"][FIRST_KEY] = original

    def test_diagnostics_score_unjudged_pairs_as_zero_and_label_the_report(
        self,
    ):
        self.final["C1"][FIRST_KEY] = [self.unjudged]
        self.vectors["C1"][FIRST_KEY] = [self.unjudged]
        proc = self.invoke("--allow-unjudged-as-zero")
        self.assertEqual((proc.returncode, proc.stderr), (0, ""))
        report = json.loads(proc.stdout)
        self.assertEqual(report["decision_use"], "not for adoption decisions")
        self.assertEqual(report["unjudged_pairs"], {"A": 0, "C1": 1})
        for stage in ("end_to_end", "vector_stage"):
            self.assertEqual(
                report[stage]["arms"]["C1"]["ndcg_at_10"], {"n": 1, "mean": 0}
            )

    def test_vector_only_and_explicit_diagnostics_are_marked(self):
        for proc in (
            self.invoke(include_final=False),
            self.invoke("--allow-unjudged-as-zero"),
        ):
            self.assertEqual((proc.returncode, proc.stderr), (0, ""))
            self.assertEqual(
                json.loads(proc.stdout)["decision_use"],
                "not for adoption decisions",
            )


class QuestionBootstrapTest(unittest.TestCase):
    def test_pairs_resample_questions_and_weight_turns(self):
        keys = [FIRST_KEY, FOLLOW_UP_KEY, "SYNTHETIC_OTHER/1"]
        base = {
            key: {"ndcg_at_10": score}
            for key, score in zip(keys, (0, 1, 0), strict=True)
        }
        candidate = {
            key: {"ndcg_at_10": score}
            for key, score in zip(keys, (1, 0, 0.5), strict=True)
        }
        rng = random.Random(20261215)
        with patch.object(
            metrics.random, "Random", return_value=rng
        ) as seeded:
            with patch.object(rng, "choices", wraps=rng.choices) as draw:
                result = metrics.paired_question_bootstrap(
                    base, candidate, keys
                )
        seeded.assert_called_once_with(20261215)
        self.assertEqual(draw.call_count, 10_000)
        self.assertEqual(
            result, {"n": 3, "delta": 1 / 6, "interval_95": [0.0, 0.5]}
        )
        self.assertEqual(
            metrics.paired_question_bootstrap(base, candidate, reversed(keys)),
            result,
        )
