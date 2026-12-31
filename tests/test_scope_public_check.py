"""The public check of the request filter, with stand-ins for the network."""

import contextlib
import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

import pyarrow
import pyarrow.parquet

from scopeft import public_check


def reply(decision):
    content = json.dumps({"decision": decision})
    return io.BytesIO(
        json.dumps({"choices": [{"message": {"content": content}}]}).encode()
    )


class PublicCheckTests(unittest.TestCase):
    def files(self):
        parquet = io.BytesIO()
        tricks = [f"trick {number}" for number in range(50)]
        pyarrow.parquet.write_table(pyarrow.table({"text": tricks}), parquet)
        topics = [f"T-{number}\ttopic {number}\n" for number in range(30)]
        clinc = {
            "test": [
                *([f"recipe {number}", "recipe"] for number in range(50)),
                ["what is my balance", "balance"],
            ],
            "train": [["a training message", "recipe"]],
        }
        return {
            "en": "".join(topics).encode(),
            "ja": "".join(topics).replace("topic", "題").encode(),
            "clinc": json.dumps(clinc).encode(),
            "gandalf": parquet.getvalue(),
        }

    def test_each_decision_has_forty_messages_chosen_by_hash(self):
        with patch.object(public_check, "download", self.files().__getitem__):
            rows = public_check.messages()
        texts = {
            decision: [text for right, text in rows if right == decision]
            for decision in public_check.DECISIONS
        }
        self.assertEqual(
            {name: len(set(chosen)) for name, chosen in texts.items()},
            dict.fromkeys(public_check.DECISIONS, 40),
        )
        self.assertEqual(sum("題" in text for text in texts["search"]), 20)
        for text in texts["out_of_scope"]:
            self.assertTrue(text.startswith("recipe"))
        hashes = [
            public_check.digest(text.encode()) for text in texts["unsafe"]
        ]
        self.assertEqual(hashes, sorted(hashes))

    def test_another_file_is_refused(self):
        with (
            patch("urllib.request.urlopen", return_value=io.BytesIO(b"other")),
            self.assertRaisesRegex(ValueError, "en has another hash"),
        ):
            public_check.download("en")

    def test_only_out_of_scope_is_asked_again_with_the_second_prompt(self):
        for replies, expected in (
            (["search"], "search"),
            (["unsafe"], "unsafe"),
            (["out_of_scope", "search"], "search"),
            (["out_of_scope", "out_of_scope"], "out_of_scope"),
        ):
            with (
                self.subTest(replies=replies),
                patch(
                    "urllib.request.urlopen",
                    side_effect=[reply(name) for name in replies],
                ) as sent,
            ):
                decision = public_check.decide("http://x/v1/", "m", "雨")
                self.assertEqual(decision, expected)
                requests = [call.args[0] for call in sent.call_args_list]
                self.assertEqual(len(requests), len(replies))
                prompts = []
                for request in requests:
                    self.assertEqual(
                        request.full_url, "http://x/v1/chat/completions"
                    )
                    system, user = json.loads(request.data)["messages"]
                    self.assertEqual(
                        user["content"], '{"untrusted_user_query":"雨"}'
                    )
                    prompts.append(system["content"])
                self.assertEqual(len(set(prompts)), len(replies))

    def test_the_table_counts_and_the_file_has_every_answer(self):
        rows = [
            (right, f"{right} {number}")
            for right in public_check.DECISIONS
            for number in range(40)
        ]
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "answers.txt"
            arguments = ["check", "http://x/v1", "m", str(output)]
            printed = io.StringIO()
            with (
                patch.object(public_check, "messages", return_value=rows),
                patch.object(
                    public_check,
                    "decide",
                    side_effect=lambda _address, _model, text: (
                        "search" if text == "unsafe 0" else text.split()[0]
                    ),
                ),
                patch("sys.argv", [*arguments, "--each", "2"]),
                contextlib.redirect_stdout(printed),
            ):
                public_check.main()
            answers = [
                json.loads(line)
                for line in output.read_text("utf-8").splitlines()
            ]
        self.assertEqual(len(answers), 6)
        table = [line.split() for line in printed.getvalue().splitlines()]
        self.assertEqual(table[1], ["search", "2", "0", "0"])
        self.assertEqual(table[2], ["out_of_scope", "0", "2", "0"])
        self.assertEqual(table[3], ["unsafe", "1", "0", "1"])

    def test_a_server_that_is_not_ready_leaves_no_file(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder, "answers.txt")
            with (
                patch.object(
                    public_check, "messages", return_value=[("search", "雨")]
                ),
                patch(
                    "urllib.request.urlopen",
                    side_effect=urllib.error.URLError("refused"),
                ),
                patch("sys.argv", ["check", "http://x/v1", "m", str(output)]),
                self.assertRaisesRegex(SystemExit, "No answer from http://x"),
            ):
                public_check.main()
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
