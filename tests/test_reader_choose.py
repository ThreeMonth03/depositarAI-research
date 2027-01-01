"""The rules that choose a run, and the replies before the way back."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from test_reader_train import tiny

from reader import answer, choose


def scores(right, added=0):
    """Return ten judged turns, the first ones right."""
    return {
        str(n): {
            "right": n < right,
            "added": int(n < added),
            "lost": 0,
            "family": n,
        }
        for n in range(10)
    }


class ChooseTests(unittest.TestCase):
    def run_program(self, **found):
        """Write the scores, and return what the program prints."""
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name, rows in found.items():
            name = name.replace("_", "-")
            (folder / f"score-{name}.json").write_text(json.dumps(rows))
        runs = sorted(name for name in found if name[-1].isdigit())
        words = [name.replace("_", "-") for name in runs]
        shown = io.StringIO()
        with (
            contextlib.redirect_stdout(shown),
            mock.patch("sys.argv", ["choose", str(folder), *words]),
        ):
            choose.main()
        return json.loads(shown.getvalue())

    def seeds(self, *right, untouched=4, before=8, **more):
        found = {"untouched": scores(untouched)}
        for seed, many in enumerate(right, 1):
            found[f"run_{seed}"] = scores(many, **more)
            found[f"run_{seed}_before"] = scores(before)
        return self.run_program(**found)

    def test_the_middle_one_of_three_goes_on(self):
        got = self.seeds(9, 7, 8)
        self.assertEqual("run-3", got["goes on"])
        self.assertEqual([True] * 3, [*got["rules"].values()])
        middle = got["runs"]["run-3"]
        self.assertEqual((4, 0), (middle["repaired"], middle["broken"]))

    def test_a_broken_rule_stops_it(self):
        for broken, options in enumerate(
            ({"before": 10}, {"untouched": 6}, {"added": 1})
        ):
            right = (8, 8, 8) if broken else (5, 5, 5)
            options = {"untouched": 2} | options
            with self.subTest(broken=broken):
                got = self.seeds(*right, **options)
                self.assertIsNone(got["goes on"])
                want = [number != broken for number in range(3)]
                self.assertEqual(want, [*got["rules"].values()])

    def test_the_same_run_twice_is_refused(self):
        """Three times the same one would keep no rule at all."""
        words = ["choose", "folder", "run-1", "run-2", "run-1"]
        with (
            mock.patch("sys.argv", words),
            contextlib.redirect_stderr(io.StringIO()) as shown,
            self.assertRaises(SystemExit),
        ):
            choose.main()
        self.assertIn("each run counts once", shown.getvalue())

    def test_a_tie_goes_to_the_run_that_adds_less(self):
        self.assertEqual("run-1", self.seeds(8, 8)["goes on"])
        got = self.run_program(
            untouched=scores(4),
            a_1=scores(8, 2),
            a_1_before=scores(8),
            b_1=scores(8, 1),
            b_1_before=scores(8),
        )
        self.assertEqual("b-1", got["goes on"])


class AnswerTests(unittest.TestCase):
    def test_the_reply_is_that_of_transformers(self):
        model = tiny().eval()
        prompt = [5, 9, 17, 33]
        with torch.no_grad(), mock.patch.object(answer, "LONGEST", 12):
            got = answer.reply(model, prompt, -1)
            want = model.generate(
                torch.tensor([prompt]),
                max_new_tokens=12,
                do_sample=False,
                eos_token_id=None,
            )
            self.assertEqual(want[0, 4:].tolist(), got)
            stopped = answer.reply(model, prompt, got[3])
        self.assertEqual(got[: got.index(got[3])], stopped)

    def test_every_turn_gets_a_line(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        turns, out = folder / "turns.jsonl", folder / "out.jsonl"
        turns.write_text('{"name": "a"}\n{"name": "b"}\n')
        tokenizer = mock.Mock()
        tokenizer.token_to_id.return_value = 7
        tokenizer.decode.side_effect = lambda said, **_: f"{len(said)} tokens"
        words = ["answer", "model", "file", "adapter", str(turns), str(out)]
        model = tiny()
        with (
            mock.patch("sys.argv", words),
            mock.patch.object(answer.Tokenizer, "from_file", return_value=1),
            mock.patch.object(answer, "example", lambda *_: ([5, 6, 7], 1)),
            mock.patch.object(answer, "LONGEST", 2),
            mock.patch("reader.model.load"),
            mock.patch.dict("sys.modules", peft=(peft := mock.Mock())),
        ):
            answer.Tokenizer.from_file.return_value = tokenizer
            tuned = peft.PeftModel.from_pretrained.return_value
            tuned.eval.return_value = model
            answer.main()
        self.addCleanup(torch.set_grad_enabled, True)
        found = [json.loads(line) for line in out.read_text().splitlines()]
        self.assertEqual(["a", "b"], [one["name"] for one in found])
        self.assertRegex(found[0]["reply"], r"^\d tokens$")


if __name__ == "__main__":
    unittest.main()
