"""Convert an invented collection with graded topics in two languages."""

import bz2
import contextlib
import io
import json
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from search.catalog.metadata import MetadataError

from embedding import inputs, public_check, score
from embedding.bv5 import fetch
from embedding.finals import PUBLIC_FILES
from embedding.search import SPEC

TOPICS = {
    "e": {"T-E-1": "bird counts", "T-E-2": "old maps"},
    "j": {"T-J-1": "鳥の数"},
}
GRADES = {
    "e": "T-E-1 001 L2\nT-E-1 002 L0\nT-E-1 003 L1\nT-E-2 002 L0\n",
    "j": "T-J-1 001 L1\nT-J-1 004 L0\n",
}


def record(key, title, **fields):
    return {
        "id": key,
        "title": title,
        "description": f"About {title}.",
        "attribution": "All rights reserved",
        "data_fields": {"tags": ["nature"], **fields},
        "data": [{"data_format": "csv"}],
    }


def document(_, row):
    """Stand in for the product, which needs its data files."""
    if row["title"] == "Refused":
        raise MetadataError("refused")
    return row["title"], row["notes"], [f"{row['title']} 1", "shared part"]


class PublicTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(folder)
        self.output = self.root / "public"
        self.output.mkdir(mode=0o700)
        rows = {
            "e": [record("009", "Not graded"), record("003", "Refused")],
            "j": [],
        }
        rows["e"] += [record("002", "Old maps"), record("001", "Birds")]
        office = {"担当機関": "庁", "政府統計名": "鳥"}
        rows["j"] += [record("004", "地図", **office)]
        rows["j"] += [record("001", "鳥", **office)]
        for code, topics in TOPICS.items():
            text = "\n".join(map(json.dumps, rows[code]))
            path = self.root / f"ntcir-{code}.jsonl.bz2"
            path.write_bytes(bz2.compress(text.encode()))
            text = "".join(f"{key}\t{text}\n" for key, text in topics.items())
            self.write(f"ntcir-{code}-test-topics.tsv", text)
            self.write(f"ntcir-{code}-test-qrels.txt", GRADES[code])
        self.register()
        for patched in (
            patch.object(score, "SETTINGS", self.root / "round2.toml"),
            patch.object(
                public_check, "pinned", lambda root, name: root / name
            ),
            patch.object(public_check.documents, "document", document),
        ):
            self.enterContext(patched)

    def write(self, name, text):
        (self.root / name).write_text(text, encoding="utf-8")

    def register(self, topics="{ en = 2, ja = 1 }", empty="{ en = 1 }"):
        """Register the hash of the questions as the converter names them."""
        rows = [
            {"key": f"{key}/{public_check.TURN}", "text": text}
            for topics_ in TOPICS.values()
            for key, text in topics_.items()
        ]
        text = SPEC.read_text(encoding="utf-8")
        spec = tomllib.loads(text)
        (old,) = (k for k, v in spec["splits"].items() if v == "public")
        for known, new in (
            (old, inputs.question_hash(rows)),
            ("topics = { en = 58, ja = 72 }", f"topics = {topics}"),
            ("{ en = 15, ja = 11 }", empty),
        ):
            self.assertIn(known, text)
            text = text.replace(known, new)
        self.write("round2.toml", text)

    def convert(self):
        with contextlib.redirect_stdout(io.StringIO()) as text:
            public_check.main([str(self.root), str(self.output)])
        return json.loads(text.getvalue())

    def test_the_build_and_the_scorer_can_read_the_set(self):
        self.assertEqual(
            self.convert(),
            {
                "topics": {"en": 2, "ja": 1},
                "topics_without_relevant": {"en": 1},
                "grades": 5,
                "datasets": 4,
                "texts": 5,
                "refused": 1,
            },
        )
        paths = {k: self.output / name for k, name in PUBLIC_FILES.items()}
        made = score.QuestionSet({"name": "public", **paths}, self.root)
        # Both collections have a dataset 001. Only graded ones are ranked.
        self.assertEqual(
            {
                key: set(ranks)
                for key, ranks in zip(made.keys, made.keyword, strict=True)
            },
            {
                "T-E-1/1": {"datagov/001", "datagov/002"},
                "T-E-2/1": {"datagov/002"},
                "T-J-1/1": {"estat/001", "estat/004"},
            },
        )
        self.assertEqual(made.keyword[0][0], "datagov/001")
        self.assertEqual(made.grades["T-J-1/1"]["estat/001"], 1)
        self.assertEqual(made.summary["families"], 3)
        self.assertEqual(made.score(made.keyword)[0]["success_at_10"], None)
        files = [str(paths[name]) for name in ("corpus", "questions")]
        with (
            contextlib.redirect_stdout(io.StringIO()),
            patch("sys.argv", ["inputs", *files, str(self.output)]),
        ):
            inputs.main()
        texts = json.loads((self.output / "documents.json").read_text())
        self.assertEqual(len(texts), 8)
        first = {path: path.read_bytes() for path in paths.values()}
        for path in self.output.iterdir():
            path.unlink()
        self.convert()
        self.assertEqual({p: p.read_bytes() for p in paths.values()}, first)

    def test_nothing_is_kept_of_other_topics_or_counts(self):
        def refuse(reason):
            with self.assertRaisesRegex(ValueError, reason):
                self.convert()
            self.assertEqual(list(self.output.iterdir()), [])

        self.register(empty="{ en = 2 }")
        refuse("other counts")
        self.register(topics="{ en = 3 }")
        refuse("other counts")
        self.register()
        name = "ntcir-e-test-topics.tsv"
        self.write(name, "T-E-1\tbird counts\nT-E-2\tnew maps\n")
        refuse("registered questions")
        self.write(name, "T-E-1\tbird counts\n")
        refuse("unknown topic")

    def test_every_grade_has_its_dataset_and_stands_once(self):
        name = "ntcir-j-test-qrels.txt"
        for more, reason in (
            ("T-J-1 001 L0\n", "repeated"),
            ("T-J-1 777 L0\n", "estat collection"),
        ):
            self.write(name, GRADES["j"] + more)
            with self.assertRaisesRegex(ValueError, reason):
                self.convert()

    def test_the_folder_must_be_empty(self):
        (self.output / "old").touch()
        with self.assertRaisesRegex(ValueError, "isn't empty"):
            self.convert()

    def test_the_downloaded_files_are_the_registered_ones(self):
        """Two tables name the same six files, each with its own names."""
        known = tomllib.loads(SPEC.read_text())["public_check"]
        for code in TOPICS:
            for name, registered in (
                (".jsonl.bz2", f"data_search_{code}_collection.jsonl.bz2"),
                ("-test-topics.tsv", f"data_search_2_{code}_test_topics.tsv"),
                ("-test-qrels.txt", f"data_search_2_{code}_test_qrels.txt"),
            ):
                digest, url = fetch.PINNED[f"ntcir-{code}{name}"]
                self.assertEqual(digest, known["sha256"][registered])
                self.assertTrue(
                    url.endswith(f"{known['revision']}/{registered}")
                )
        self.assertEqual(len(known["sha256"]), 6)


if __name__ == "__main__":
    unittest.main()
