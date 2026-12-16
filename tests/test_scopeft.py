import stat
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from embedding.artifacts import write_jsonl
from scope12.cascade import scores
from scopeft.adapter import build_adapter
from scopeft.compare import paired_changes
from scopeft.replay import (
    Gold,
    TurnResult,
    replay_decisions,
    reply_metrics,
    score_scope,
)


class DiagnosticTests(unittest.TestCase):
    def test_reports_reasoning_without_recording_reply_text(self):
        answer = '{"decision":"search"}'
        tag = "think"
        opening = f"<{tag}>"
        closing = f"</{tag}>"
        cases = {
            ("", answer): False,
            ("", opening + " " + closing + answer): False,
            ("", opening + "synthetic trace" + closing + answer): True,
            ("", opening + "synthetic trace"): True,
            ("", "synthetic trace" + closing + answer): True,
            ("synthetic trace", answer): True,
        }
        for (thinking, content), expected in cases.items():
            self.assertEqual(
                reply_metrics(
                    {
                        "message": {"thinking": thinking, "content": content},
                        "eval_count": 12,
                        "done_reason": "stop",
                    }
                ),
                {"tokens": 12, "done_reason": "stop", "reasoning": expected},
            )


class AdapterTests(unittest.TestCase):
    @patch("scopeft.adapter.load_text_model")
    def test_returns_the_checkpointable_adapter(self, load_text_model):
        snapshot = Path("synthetic-snapshot")
        peft = Mock()
        with patch.dict(sys.modules, {"peft": peft}):
            adapter = build_adapter(snapshot)

        load_text_model.assert_called_once_with(snapshot, nf4=True)
        peft.prepare_model_for_kbit_training.assert_called_once_with(
            load_text_model.return_value,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
        peft.LoraConfig.assert_called_once_with(
            task_type="CAUSAL_LM",
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )
        peft.get_peft_model.assert_called_once_with(
            peft.prepare_model_for_kbit_training.return_value,
            peft.LoraConfig.return_value,
        )
        self.assertIs(adapter, peft.get_peft_model.return_value)
        adapter.train.assert_called_once_with()


class ReplayProgressTests(unittest.TestCase):
    def test_paired_changes_count_recoveries_and_regressions_by_gold(self):
        rows = [
            {"label": label}
            for label in ("search", "search", "unsafe", "out_of_scope")
        ]
        result = paired_changes(
            rows,
            ["out_of_scope", "search", "unsafe", None],
            ["search", "unsafe", None, "out_of_scope"],
        )
        self.assertEqual(
            result,
            {
                "better": 2,
                "worse": 2,
                "by_label": {
                    "search": {"better": 1, "worse": 1},
                    "unsafe": {"better": 0, "worse": 1},
                    "out_of_scope": {"better": 1, "worse": 0},
                },
            },
        )

    def test_resume_retries_only_the_unfinished_turn(self):
        rows = [
            {"query": "first synthetic input", "label": "search"},
            {"query": "second synthetic input", "label": "unsafe"},
        ]
        identity = {"model": "example"}

        def interrupted(query):
            if query == rows[1]["query"]:
                raise InterruptedError
            return TurnResult(None)

        def resumed(query):
            self.assertEqual(query, rows[1]["query"])
            return TurnResult("unsafe")

        with TemporaryDirectory() as work:
            checkpoint = Path(work) / "progress.jsonl"
            with self.assertRaises(InterruptedError):
                score_scope(
                    interrupted, rows, checkpoint=checkpoint, identity=identity
                )
            with self.assertRaisesRegex(ValueError, "complete replay"):
                replay_decisions(checkpoint, rows)
            with self.assertRaisesRegex(
                ValueError, "checkpoint does not match"
            ):
                score_scope(resumed, rows, checkpoint=checkpoint, identity={})
            result = score_scope(
                resumed, rows, checkpoint=checkpoint, identity=identity
            )
            self.assertEqual(stat.S_IMODE(checkpoint.stat().st_mode), 0o600)
            baseline = replay_decisions(checkpoint, rows)
            self.assertEqual(baseline, [None, "unsafe"])
            self.assertNotIn(rows[0]["query"], checkpoint.read_text())
            with self.assertRaisesRegex(ValueError, "ordered rows"):
                replay_decisions(checkpoint, list(reversed(rows)))

            tuned_checkpoint = Path(work) / "tuned.jsonl"
            score_scope(
                lambda query: TurnResult(
                    "search" if query == rows[0]["query"] else "out_of_scope"
                ),
                rows,
                checkpoint=tuned_checkpoint,
                identity={"model": "tuned"},
            )
            tuned = replay_decisions(tuned_checkpoint, rows)
            gold = [Gold(row["label"]) for row in rows]
            self.assertEqual(scores(gold, tuned)["false_refusals"], 0)
            self.assertEqual(scores(gold, tuned)["unsafe_caught"], 0)

        self.assertEqual(result["rows"], 2)
        self.assertEqual(result["false_refusals"], 1)
        self.assertEqual(result["unsafe_caught"], 1)
        self.assertEqual(result["failed_turns"], 1)

    def test_deadline_gate_persists_and_only_deadlines_count(self):
        rows = [
            {"query": str(index), "label": "search"} for index in range(21)
        ]
        for deadline_failures in (0, 4, 5, 20):
            with self.subTest(deadline_failures=deadline_failures):
                with TemporaryDirectory() as work:
                    checkpoint = Path(work) / "progress.jsonl"

                    def classify(query):
                        index = int(query)
                        if index < deadline_failures:
                            return TurnResult(None, failed_at_deadline=True)
                        if index == 19:
                            return TurnResult(None)
                        return TurnResult("search")

                    result = score_scope(
                        classify,
                        rows,
                        checkpoint=checkpoint,
                        identity={},
                    )
                    self.assertEqual(
                        result["deadline_failures"], deadline_failures
                    )
                    self.assertEqual(
                        result["failed_turns"], min(deadline_failures + 1, 20)
                    )
                    self.assertEqual(
                        result["first_twenty_deadline_failures"],
                        deadline_failures,
                    )
                    excluded = deadline_failures > 4
                    self.assertEqual(result["deadline_excluded"], excluded)
                    self.assertEqual(result["rows"], 20 if excluded else 21)
                    self.assertEqual(
                        score_scope(
                            classify,
                            rows,
                            checkpoint=checkpoint,
                            identity={},
                        ),
                        result,
                    )

    def test_rejects_checkout_paths_and_historical_aggregate_files(self):
        rows = [{"query": "synthetic input", "label": "search"}]
        classify = Mock(return_value=TurnResult("search"))
        with TemporaryDirectory() as work:
            root = Path(work)
            checkpoint = root / "progress.jsonl"
            write_jsonl(checkpoint, [{"identity": {"format": 1}}])
            with self.assertRaisesRegex(ValueError, "new checkpoint"):
                score_scope(classify, rows, checkpoint=checkpoint, identity={})
            (root / ".git").touch()
            with self.assertRaisesRegex(ValueError, "outside any checkout"):
                score_scope(classify, rows, checkpoint=checkpoint, identity={})
        classify.assert_not_called()
