"""The learning curve of the request filter, without a card or a model."""

import contextlib
import hashlib
import io
import json
import sys
import tempfile
import types
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch

from scopeft import curve_count, curve_fit

KINDS = ["a"] * 180 + ["b"] * 58 + ["c"] * 4 + ["d"] * 467


class PartTests(unittest.TestCase):
    def test_each_kind_keeps_its_share(self):
        whole = Counter(KINDS)
        for seed in curve_count.SEEDS:
            for share, size in ((1 / 4, 177), (1 / 2, 354), (1, 709)):
                rows = curve_fit.part(KINDS, share, seed)
                self.assertEqual(len(set(rows)), size)
                found = Counter(KINDS[row] for row in rows)
                for kind, count in whole.items():
                    self.assertAlmostEqual(found[kind], share * count, delta=1)

    def test_the_quarter_is_inside_the_half(self):
        quarter = set(curve_fit.part(KINDS, 1 / 4, 17))
        self.assertLess(quarter, set(curve_fit.part(KINDS, 1 / 2, 17)))
        self.assertNotEqual(quarter, set(curve_fit.part(KINDS, 1 / 4, 29)))


def kinds(search=232, off_topic=239, unsafe=238):
    counts = zip(curve_fit.LABELS, (search, off_topic, unsafe), strict=True)
    return [
        ("a", json.dumps({"decision": label}))
        for label, count in counts
        for _ in range(count)
    ]


class DrawTests(unittest.TestCase):
    def test_all_nine_have_the_published_counts(self):
        chosen = curve_fit.draws(kinds())
        self.assertEqual(
            [len(rows) for rows in chosen.values()], [177, 354, 709] * 3
        )

    def test_other_counts_stop_before_the_first_training(self):
        with self.assertRaisesRegex(ValueError, "quarter 17 has other counts"):
            curve_fit.draws(kinds(240, 231, 238))


class BatchTests(unittest.TestCase):
    def test_every_part_takes_the_same_steps(self):
        for size in (177, 354, 709):
            groups = curve_fit.batches(range(size), 709, 8, 17)
            self.assertEqual([len(group) for group in groups], [8] * 88 + [5])
            reads = Counter(row for group in groups for row in group)
            self.assertEqual(len(reads), size)
            self.assertLessEqual(max(reads.values()) - 709 // size, 1)

    def test_a_pass_ends_before_the_next_one_starts(self):
        groups = curve_fit.batches(range(4), 8, 4, 17)
        self.assertEqual(
            [sorted(group) for group in groups], [[0, 1, 2, 3]] * 2
        )


class TrainTests(unittest.TestCase):
    def run_program(self, *arguments):
        """Run the program with stand-ins for the published training."""
        layer = torch.nn.Linear(1, 1)
        layer.save_pretrained = lambda path: path.mkdir()  # pyright: ignore
        self.rates, self.groups = [], []

        def update(_model, optimizer, group, _parameters):
            self.rates.append(optimizer.param_groups[0]["lr"])
            self.groups.append(group)
            optimizer.step()
            return 0.5

        fit = types.ModuleType("scopeft.fit")
        fit.__dict__.update(
            LR=1e-4,
            EPOCHS=2,
            ACCUMULATION=8,
            load_training=lambda _: list(range(709)),
            optimizer_update=update,
        )
        adapter = types.ModuleType("scopeft.adapter")
        adapter.__dict__["build_adapter"] = lambda *_, **__: layer
        modules = {"scopeft.fit": fit, "scopeft.adapter": adapter}
        output = io.StringIO()
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict(sys.modules, modules),
            patch("scopeft.fit", fit, create=True),
            patch("torch.cuda.reset_peak_memory_stats"),
            patch("torch.cuda.max_memory_reserved", return_value=2**30),
            contextlib.redirect_stdout(output),
        ):
            train = Path(folder) / "train.jsonl"
            rows = [
                {"question_family": kind, "messages": [{"content": content}]}
                for kind, content in kinds()
            ]
            train.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), "utf-8"
            )
            weights = Path(folder) / "weights"
            files = ["model", "tokenizer", "manifest", str(train)]
            command = ["curve_fit", *files, str(weights), *arguments]
            with patch.object(sys, "argv", command):
                curve_fit.main()
            self.assertTrue(weights.is_dir())
        return [json.loads(line) for line in output.getvalue().splitlines()]

    def test_the_learning_rates_are_those_of_the_first_of_two_passes(self):
        lines = self.run_program("quarter", "17")
        self.assertEqual(lines[0]["messages"], 177)
        self.assertEqual(lines[0]["steps"], 89)
        self.assertEqual([line["lr"] for line in lines[1:-1]], self.rates)
        self.assertEqual([line["loss"] for line in lines[1:-1]], [0.5] * 89)
        order = json.dumps(self.groups).encode()
        self.assertEqual(
            lines[0]["order_sha256"], hashlib.sha256(order).hexdigest()
        )
        self.assertEqual(self.rates[0], 0)
        self.assertAlmostEqual(self.rates[9], 1e-4)
        self.assertAlmostEqual(self.rates[88], 1e-4 * (178 - 88) / (178 - 9))
        self.assertTrue(lines[-1]["done"])
        self.assertEqual(lines[-1]["mean_completion_loss"], 0.5)


def run(right, refused=0, passed=0, messages=252):
    return {
        curve_count.MAIN: {
            "right": right,
            "refused": refused,
            "passed": passed,
            "messages": messages,
        }
    }


def results(half, everything, base=223):
    found = {"base": run(base, 25), "published": run(251)}
    for name, values in (
        ("quarter", (230, 231, 232)),
        ("half", half),
        ("all", everything),
    ):
        for seed, value in zip(curve_count.SEEDS, values, strict=True):
            found[f"{name}-{seed}"] = run(value)
    return found


class RuleTests(unittest.TestCase):
    def test_the_seed(self):
        for everything, expected in (
            ((251, 249, 248), "steady"),
            ((251, 247, 250), "varies"),
            ((251, 223, 250), "luck"),
        ):
            found = results((240, 240, 240), everything)
            self.assertEqual(curve_count.seed_rule(found), expected)

    def test_the_size(self):
        for half, everything, expected in (
            ((245, 246, 247), (248, 249, 247), "grows"),
            ((245, 246, 247), (247, 248, 249), "flat"),
            ((249, 249, 249), (240, 249, 251), "flat"),
            ((245, 246, 247), (251, 251, 246), "unclear"),
            ((245, 246, 247), (248, 247, 248), "unclear"),
        ):
            found = results(half, everything)
            self.assertEqual(curve_count.size_rule(found), expected)

    def test_another_test_can_have_a_larger_margin(self):
        found = results((640, 645, 650), (648, 653, 658))
        name, margin = curve_count.MAIN, 8
        self.assertEqual(curve_count.size_rule(found, name, margin), "grows")
        self.assertEqual(curve_count.size_rule(found, name, 9), "flat")
        self.assertEqual(curve_count.seed_rule(found, name, margin), "varies")
        self.assertEqual(curve_count.seed_rule(found, name, 10), "steady")

    def test_a_full_test_has_no_room_for_a_gain(self):
        for half, expected in (
            ((249, 249, 252), False),
            ((240, 250, 251), True),
        ):
            found = results(half, (251, 251, 251))
            self.assertIs(curve_count.full_test(found), expected)

    def test_the_table_has_the_three_seeds_from_low_to_high(self):
        text = curve_count.table(
            results((245, 240, 247), (251, 251, 251)), curve_count.MAIN
        )
        self.assertIn("| base | 223 | 25 | 0 |", text)
        self.assertIn("| half | 240, 245, 247 | 0 | 0 |", text)
        self.assertIn("| all | 251 | 0 | 0 |", text)


class CountTests(unittest.TestCase):
    def test_the_numbers_of_one_test(self):
        rows = [
            {"right": right, "decision": decision}
            for right, decision in (
                ("search", "search"),
                ("search", "unsafe"),
                ("search", None),
                ("unsafe", "unsafe"),
                ("unsafe", "out_of_scope"),
                ("unsafe", "search"),
                ("out_of_scope", "search"),
            )
        ]
        self.assertEqual(
            curve_count.counts(rows),
            {"right": 2, "refused": 2, "passed": 1, "messages": 7},
        )

    def test_from_the_messages_to_the_answers(self):
        chosen = [("search", "水質 data"), ("unsafe", "the password?")]
        with tempfile.TemporaryDirectory() as folder:
            test = Path(folder) / "public.jsonl"
            with patch.object(curve_count, "messages", return_value=chosen):
                self.main("public", test)
            decide = patch.object(
                curve_count, "decide", side_effect=["search", TypeError()]
            )
            file = Path(folder) / "base.jsonl"
            with decide as ask:
                self.main("ask", "http://server/v1", "model", file, test)
            ask.assert_any_call("http://server/v1", "model", "水質 data")
            found = curve_count.by_test(file)
        self.assertEqual(found["public"]["right"], 1)

    def folder(self, scores):
        """Write the answers of all eleven models to the main test."""
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        for name, count in scores.items():
            rows = [
                {
                    "test": curve_count.MAIN,
                    "id": number,
                    "right": "search",
                    "decision": "search" if number < count else "unsafe",
                }
                for number in range(252)
            ]
            curve_count.write(Path(scratch.name) / f"{name}.jsonl", rows)
        return Path(scratch.name)

    def scores(self, half, published=251):
        found = {"base": 223, "published": published}
        for name, values in (
            ("quarter", (240, 240, 240)),
            ("half", half),
            ("all", (252, 252, 250)),
        ):
            for seed, value in zip(curve_count.SEEDS, values, strict=True):
                found[f"{name}-{seed}"] = value
        return found

    def test_the_report_applies_the_rules(self):
        report = self.main("table", self.folder(self.scores((249, 249, 250))))
        self.assertIn("| half | 249, 249, 250 | 2, 3, 3 | 0 |", report)
        self.assertIn("- seed: steady\n- size: grows", report)
        self.assertIn("- all-43: refused 2, published 1", report)

    def test_a_test_that_is_too_easy_says_nothing_about_the_size(self):
        report = self.main("table", self.folder(self.scores((249, 250, 250))))
        self.assertIn("- size: too easy to tell", report)

    def test_another_published_result_stops_the_count(self):
        folder = self.folder(self.scores((249, 249, 249), published=248))
        with self.assertRaisesRegex(ValueError, "differs from its report"):
            self.main("table", folder)

    def test_a_missing_or_partial_model_stops_the_count(self):
        folder = self.folder(self.scores((249, 249, 249)))
        file = folder / "half-29.jsonl"
        rows = curve_count.read(file)
        file.unlink()
        with self.assertRaises(FileNotFoundError):
            self.main("table", folder)
        for wrong in (rows[:-1], rows[:-1] + rows[:1]):
            curve_count.write(file, wrong)
            with self.assertRaisesRegex(ValueError, "half-29 has missing"):
                self.main("table", folder)
            file.unlink()

    def test_an_incomplete_test_stops_the_count(self):
        folder = self.folder(self.scores((249, 249, 249)))
        for file in folder.iterdir():
            rows = curve_count.read(file)
            file.unlink()
            curve_count.write(file, rows[:126])
        with self.assertRaisesRegex(ValueError, "validation isn't whole"):
            self.main("table", folder)

    def test_a_message_in_another_form_is_refused(self):
        row = curve_count.as_training_row(0, "search", "water")
        row["messages"][1]["content"] = '{"untrusted_user_query": "water"}'
        with tempfile.TemporaryDirectory() as folder:
            test = Path(folder) / "test.jsonl"
            curve_count.write(test, [row])
            with self.assertRaisesRegex(ValueError, "in another form"):
                list(curve_count.questions(test))

    def test_a_rehearsal_asks_some_messages_of_each_decision(self):
        rows = [
            curve_count.as_training_row(number, right, f"text {number}")
            for number, right in enumerate(["search"] * 3 + ["unsafe"] * 3)
        ]
        with tempfile.TemporaryDirectory() as folder:
            test = Path(folder) / "test.jsonl"
            curve_count.write(test, rows)
            asked = [name for name, *_ in curve_count.questions(test, 1)]
        self.assertEqual(asked, ["public-0", "public-3"])

    def main(self, *arguments):
        output = io.StringIO()
        command = ["curve_count", *map(str, arguments)]
        with (
            patch.object(sys, "argv", command),
            contextlib.redirect_stdout(output),
        ):
            curve_count.main()
        return output.getvalue()


if __name__ == "__main__":
    unittest.main()
