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
from embedding.artifacts import sha256
from embedding.bv5 import fetch
from embedding.finals import PUBLIC_FILES
from embedding.search import SPEC

CHECK_PRODUCT = public_check.check_product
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
        self.rows = rows
        for code, topics in TOPICS.items():
            self.write_collection(code, rows[code])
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
            patch.object(public_check, "check_product"),
        ):
            self.enterContext(patched)

    def write_collection(self, code, rows):
        text = "\n".join(map(json.dumps, rows))
        path = self.root / f"ntcir-{code}.jsonl.bz2"
        path.write_bytes(bz2.compress(text.encode()))

    def write(self, name, text):
        (self.root / name).write_text(text, encoding="utf-8")

    def register(
        self, topics="{ en = 2, ja = 1 }", empty="{ en = 1, ja = 0 }"
    ):
        """Register the questions with a relevant dataset, as numbered."""
        names = {"en-1": "bird counts", "ja-1": "鳥の数"}
        rows = [
            {"key": f"{name}/{public_check.TURN}", "text": text}
            for name, text in names.items()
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
                "questions": {"en": 1, "ja": 1},
                "datasets": 4,
                "texts": 5,
                "grades": 4,
                "relevant_grades": 2,
                "refused_datasets": 1,
                "refused_grades": 1,
                "refused_relevant_grades": 1,
                "topics_without_relevant": {"en": ["T-E-2"], "ja": []},
                "refused": {"datagov/003": {"en-1/1": 1}},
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
                "en-1/1": {"datagov/001", "datagov/002"},
                "ja-1/1": {"estat/001", "estat/004"},
            },
        )
        self.assertEqual(made.keyword[0][0], "datagov/001")
        self.assertEqual(made.grades["ja-1/1"]["estat/001"], 1)
        self.assertEqual(made.summary["families"], 2)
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

    def refuse(self, reason):
        with self.assertRaisesRegex(ValueError, reason):
            self.convert()
        self.assertEqual(list(self.output.iterdir()), [])

    def test_nothing_is_kept_of_other_topics_or_counts(self):
        self.register(empty="{ en = 2 }")
        self.refuse("other counts")
        self.register(topics="{ en = 3 }")
        self.refuse("other counts")
        self.register()
        name = "ntcir-e-test-topics.tsv"
        self.write(name, "T-E-1\tbird count\nT-E-2\told maps\n")
        self.refuse("registered questions")
        self.write(name, "T-E-1\tbird counts\n")
        self.refuse("unknown topic")

    def test_a_question_keeps_a_relevant_dataset(self):
        """The product refuses the only relevant one."""
        grades = GRADES["e"].replace("001 L2", "001 L0")
        self.write("ntcir-e-test-qrels.txt", grades)
        self.refuse("lost all its relevant datasets")

    def test_nothing_is_there_twice(self):
        for name, more, reason in (
            ("ntcir-e-test-topics.tsv", "T-E-2\tbig maps\n", "a topic"),
            ("ntcir-j-test-qrels.txt", "T-J-1 001 L0\n", "a grade"),
            ("ntcir-j-test-qrels.txt", "T-J-1 777 L0\n", "estat collection"),
        ):
            before = (self.root / name).read_text(encoding="utf-8")
            self.write(name, before + more)
            self.refuse(reason)
            self.write(name, before)
        again = record("001", "Another text")
        self.write_collection("e", [*self.rows["e"], again])
        self.refuse("a graded dataset is there twice")

    def test_the_product_is_the_registered_one(self):
        """The installed package has no table of places."""
        folder = Path(public_check.product.__file__).parents[1]
        with self.assertRaisesRegex(ValueError, "has no places.tsv"):
            CHECK_PRODUCT(folder)
        table = self.root / "search" / "catalog" / "region_data" / "places.tsv"
        table.parent.mkdir(parents=True)
        table.write_text("a changed table")
        with self.assertRaisesRegex(ValueError, "isn't at the commit"):
            CHECK_PRODUCT(self.root / "search")
        files = {"catalog/region_data/places.tsv": sha256(table)}
        with patch.object(public_check, "PRODUCT", inputs.digest(files)):
            CHECK_PRODUCT(self.root / "search")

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
