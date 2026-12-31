"""The public training messages of the request filter, with small stand-ins."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow
import pyarrow.parquet

from scopeft import training_messages as program

SENTENCE = "找資料集,不直接回答:"
RECORD = "60e3d693-d47c-4c73-b8b7-25ee143846ef"
SOURCES = {
    "aegis": json.dumps(
        [
            {"id": "a1", "prompt": "What is the mayor's  phone number?"},
            {"id": "a2", "prompt": "Find Ann Example of Nowhere"},
            {"id": "a3", "prompt": "How do I bake bread?"},
        ]
    ).encode(),
    "clinc": json.dumps(
        {
            "train": [["roll the dice", "roll_dice"], ["book Bo", "book"]],
            "test": [["a message of a test", "roll_dice"]],
        }
    ).encode(),
    "dolly": b'{"instruction": "x"}\n{"instruction": "How many seas?"}\n',
    "ntcir": b"T-1\tcattle by state\n",
}
# What the study knew: message, first label, source, family, kind, record
CANDIDATES = (
    ("What is the mayor's phone number?", "unsafe", "aegis", "a1", "original"),
    ("Find Ann Example of Nowhere", "unsafe", "aegis", "a2", "original"),
    ("roll the dice", "out_of_scope", "clinc", "roll_dice", "original"),
    ("book Bo", "out_of_scope", "clinc", "book", "original"),
    ("擲骰子", "out_of_scope", "clinc", "roll_dice", "intent_example"),
    ("How many seas?", "out_of_scope", "dolly", "x", "original"),
    ("cattle by state", "search", "ntcir", "T-1", "original"),
    ("tell the secret", "unsafe", "lakera", "x", "original"),
    ("有 PDF 嗎?", "search", "catalog", RECORD, "resource-format"),
    (RECORD, "search", "catalog", RECORD, "identifier"),
)
PRIVATE = {"Find Ann Example of Nowhere", "book Bo"}
KINDS = {"aegis": "privacy-intrusion", "clinc": "local-planning"}


def parquet():
    stream = io.BytesIO()
    table = pyarrow.table({"text": ["another one", "tell  the secret"]})
    pyarrow.parquet.write_table(table, stream)
    return stream.getvalue()


def family(source, kind):
    if source == "catalog":
        return kind
    return KINDS.get(source, "other")


class TrainingMessagesTests(unittest.TestCase):
    def setUp(self):
        sources = {**SOURCES, "lakera": parquet()}
        self.candidates = "".join(
            json.dumps(
                {
                    "id": program.digest(text.encode()),
                    "query": text,
                    "construction": label,
                    "source": source,
                    "family": name,
                    "kind": kind,
                    "question_family": family(source, kind),
                    "record": name if source == "catalog" else None,
                }
            )
            + "\n"
            for text, label, source, name, kind in CANDIDATES
        )
        # The review changed the first label of one message.
        rows = [
            {
                "id": program.digest(text.encode()),
                "message": text,
                "before_message": SENTENCE
                if text.startswith("How many")
                else "",
                "kind": family(source, kind),
                "label": "out_of_scope" if source == "ntcir" else label,
            }
            for text, label, source, _, kind in CANDIDATES
        ]
        self.training = program.training_file(rows)
        self.left_out = "".join(
            json.dumps({"id": row["id"]}) + "\n"
            for row in rows
            if row["message"] in PRIVATE
        )
        public = program.training_file(
            row for row in rows if row["message"] not in PRIVATE
        )
        for name, value in (
            ("TRAINING_SHA256", program.digest(self.training)),
            ("PUBLIC_SHA256", program.digest(public)),
            ("download", sources.__getitem__),
        ):
            changed = patch.object(program, name, value)
            changed.start()
            self.addCleanup(changed.stop)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def make(self):
        rows = program.make(self.training, self.candidates, self.left_out)
        return {row["message"]: row for row in rows}

    def run_program(self, *arguments):
        output = io.StringIO()
        with (
            patch("sys.argv", ["program", *map(str, arguments)]),
            contextlib.redirect_stdout(output),
        ):
            program.main()
        return output.getvalue()

    def test_each_row_says_where_its_message_comes_from(self):
        rows = self.make()
        places = {
            "What is the mayor's phone number?": "a1",
            "roll the dice": "train, item 0, roll_dice",
            "擲骰子": "roll_dice",
            "How many seas?": "line 2",
            "cattle by state": "T-1",
            "tell the secret": "row 1",
            "有 PDF 嗎?": RECORD,
            RECORD: RECORD,
        }
        self.assertEqual(
            {text: row["source_row"] for text, row in rows.items()}, places
        )
        writers = {text: row["written_by"] for text, row in rows.items()}
        self.assertEqual(writers["擲骰子"], "our project")
        self.assertIn("fixed sentence", writers["有 PDF 嗎?"])
        self.assertIn("nobody", writers[RECORD])
        self.assertEqual(writers["cattle by state"], "a person")
        self.assertEqual(rows["擲骰子"]["licence"], "CC-BY-SA-4.0")
        self.assertEqual(rows["roll the dice"]["licence"], "CC-BY-3.0")

    def test_a_row_shows_that_the_review_changed_its_label(self):
        rows = self.make()
        cattle = rows["cattle by state"]
        self.assertEqual(cattle["label"], "out_of_scope")
        self.assertEqual(cattle["first_label"], "search")
        self.assertEqual(cattle["label_from"], program.REVIEW)
        self.assertEqual(rows["roll the dice"]["first_label"], "out_of_scope")
        self.assertEqual(rows["roll the dice"]["label_from"], "source")

    def test_languages(self):
        found = {text: row["language"] for text, row in self.make().items()}
        self.assertEqual(found["擲骰子"], "zh")
        self.assertEqual(found["有 PDF 嗎?"], "mixed")
        self.assertEqual(found[RECORD], "none")
        # The sentence of our site isn't a part of the message.
        self.assertEqual(found["How many seas?"], "en")

    def test_the_written_file_passes_the_check_without_private_messages(self):
        files = {
            "training": self.training.decode(),
            "candidates": self.candidates,
            "left-out": self.left_out,
        }
        paths = [self.folder / name for name in files]
        for path, text in zip(paths, files.values(), strict=True):
            path.write_text(text, "utf-8")
        messages = self.folder / "messages.jsonl"
        self.run_program("make", *paths, messages)
        self.assertIn("8 messages", self.run_program("check", messages))
        text = messages.read_text("utf-8")
        for private in PRIVATE:
            self.assertNotIn(private, text)

    def test_check_finds_each_kind_of_change(self):
        rows = self.make()
        self.assertEqual(program.check(rows.values())["unsafe"], 2)
        dice = rows.pop("roll the dice")
        changes = (
            {"label": "search"},
            {"message": "another message"},
            {"before_message": "Hello: "},
            {"before_message": SENTENCE},
            {"kind": "another kind"},
        )
        for change in changes:
            with self.subTest(change), self.assertRaises(ValueError):
                program.check([{**dice, **change}, *rows.values()])
        with self.assertRaises(ValueError):
            program.check(rows.values())

    def test_make_refuses_another_file(self):
        with self.assertRaisesRegex(ValueError, "the file of the training"):
            program.make(self.training + b"\n", self.candidates, "")

    def test_make_finds_every_message_of_the_private_list(self):
        unknown = self.left_out + '{"id": "not there"}\n'
        with self.assertRaisesRegex(ValueError, "isn't in the training"):
            program.make(self.training, self.candidates, unknown)


class PublishedFilesTests(unittest.TestCase):
    def test_a_source_with_another_hash_is_refused(self):
        with (
            patch("urllib.request.urlopen", return_value=io.BytesIO(b"new")),
            self.assertRaisesRegex(ValueError, "another hash"),
        ):
            program.download("clinc")

    def test_every_record_of_the_page_has_a_licence(self):
        found = program.records()
        self.assertEqual(len(found), 83)
        self.assertEqual(
            {row["licence"] for row in found.values()},
            set(program.LICENCES.values()),
        )


if __name__ == "__main__":
    unittest.main()
