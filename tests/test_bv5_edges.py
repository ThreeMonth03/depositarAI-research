"""Check the B-v5 filters, candidate ranks and blind sample on small inputs."""

import hashlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from embedding.artifacts import jsonl, write_jsonl
from embedding.bv5 import (
    build,
    candidates,
    check,
    control,
    documents,
    human,
    pairs,
    rank,
    sampling,
)
from embedding.prompts import document_prompt, query_prompt
from tests.test_bv5_path import run


def doc(k):
    return {"id": k, "family": k, "title": k, "text": "body " + k}


class DataTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_negative_limit_and_known_answers(self):
        pool = {k: doc(k) for k in "abcdef"}
        found = {
            "positive": 10,
            "candidates": [
                {"key": k, "dense": True, "bm25": False, "score": s}
                for k, s in zip(pool, [3, 2, 1, 0, -1, -2], strict=True)
            ],
        }
        rows, answers = build.negatives("rain", found, pool, -8, Counter())
        self.assertEqual([d["id"] for d in rows], list("bcde"))
        self.assertEqual(answers, ["a"])

    def test_build_keeps_people_grades_and_later_chunks(self):
        portal = {
            "id": "a",
            "source": "s",
            "document": doc("s/a"),
            "query": "rain",
            "pool": "s",
            "language": "en",
            "known": ["s/a"],
        }
        graded = {
            **portal,
            "id": "b",
            "pool": "s/q",
            "document": doc("s/b"),
            "known": ["s/b"],
        }
        candidate = {"key": "k", "score": 9, "dense": True, "bm25": False}
        files = {
            "candidates": [
                {
                    "id": "a",
                    "source": "s",
                    "tags": [],
                    "title": "T",
                    "chunk": 1,
                }
            ],
            "pool": [
                {**doc("x"), "pool": p, "key": "k"} for p in ("s", "s/q")
            ],
            "pairs": [portal, graded, {**portal, "id": "missing"}],
            "ranked": [
                {"id": i, "positive": 10, "candidates": [candidate]}
                for i in "ab"
            ],
        }
        for name, rows in files.items():
            write_jsonl(self.root / f"{name}.jsonl", rows)
        (self.root / "dropped.txt").touch()
        result = json.loads(run(build, self.root))
        self.assertEqual(result["total"]["later chunk"], 1)
        a, b = jsonl(self.root / "ours.jsonl")
        self.assertEqual(a["known"], ["s/a", "x"])
        self.assertEqual(b["negatives"], [doc("x")])

    def test_quotas_and_minima(self):
        self.assertIn("abcde", candidates.NearTitles(["abcde"], 1))
        notes = "a" * 29 + "b"
        self.assertEqual(candidates.note_chunks(["a" * 30], notes), [])
        record = {"notes": "the sea", "title": "T", "tags": [], "files": []}
        self.assertIsNone(candidates.reject(record, "en", 7, set()))
        self.assertEqual(
            candidates.reject(record, "zh", 7, set()), "other language"
        )
        self.assertEqual(
            candidates.reject(record, "en", 7, {"T"}), "excluded title"
        )
        quota = {"minimum": 1, "records": 2, "publisher": 1}
        rows = [
            {"id": k, "title": title, "notes": "the " + k, "publisher": owner}
            for k, title, owner in zip(
                "abcde", ["aa", "aa", "cc", "dd", "ee"], "xyxzw", strict=True
            )
        ]
        counts = Counter()
        with (
            patch.dict(candidates.CONFIG["quota"], datacite=quota),
            patch.object(
                candidates,
                "publisher",
                side_effect=lambda s, r: r["publisher"],
            ),
            patch.object(candidates, "key", side_effect=lambda s, k: k),
            patch.object(candidates, "candidate", side_effect=lambda s, r: r),
            patch.object(candidates, "reject", return_value=None),
        ):
            kept = candidates.sample("datacite", rows, set(), counts)
        self.assertEqual([r["id"] for r in kept], ["a", "d"])
        for reason in ("same family", "publisher limit", "not needed"):
            self.assertEqual(counts["datacite", reason], 1)

    def test_titles_and_copies(self):
        with patch.object(pairs, "pick", return_value=True):
            self.assertEqual(
                pairs.plain_query({"id": "a", "tags": list("abcdef")}),
                ("tags", "a b c d e"),
            )
        rows = [human.pair("s", "en", "ask " + k, doc(k), "s") for k in "abcd"]
        rows[0]["document"]["text"] = "Lake"
        rows[1]["document"]["text"] = "lake!"
        rows[2]["document"]["title"] = "blocked"
        rows[3]["document"]["text"] = "blocked"
        kept = list(pairs.cleaned(rows, {"blocked"}, Counter()))
        self.assertEqual([r["document"]["id"] for r in kept], ["a"])
        item = {
            "id": "x",
            "entity": "sky",
            "title": "  blue ",
            "text": " red  sea ",
        }
        row = {
            "source": "s",
            "language": "en",
            "document": item,
            "query": "rain",
            "excluded": [],
            "negatives": [],
        }
        made = control.convert(row, 1)["document"]
        self.assertEqual((made["title"], made["text"]), ("blue", "red sea"))
        self.assertEqual(
            documents.full_text(
                {
                    "title": "A",
                    "notes": "B",
                    "tags": ["C"],
                    "files": [{"name": "D", "description": "E"}],
                }
            ),
            "A B C D E",
        )

    def test_seed_and_language_boundary(self):
        self.assertTrue(sampling.in_language("the " + "x" * 56, "en"))
        raw = hashlib.sha256((sampling.SEED + "|a").encode()).digest()
        self.assertEqual(sampling.key("a"), raw)
        with patch.object(sampling, "key", return_value=b"\x01" + b"\x00" * 7):
            self.assertEqual(sampling.pick("abcdefg", "a"), "e")

    def test_rank_filters_and_prompts(self):
        pool = [doc(k) for k in "abcdefghij"]
        pool[0]["family"] = pool[1]["family"] = "shared"
        pool[3]["family"] = "c"
        pool[4]["family"] = "d"
        pool[5]["family"] = "d"
        target = doc("z")
        pool[2].update(title=target["title"], text=target["text"])
        pair = {"query": "rain", "document": target, "known": ["a", "z"]}
        encoder = Mock()
        encoder.encode.side_effect = [
            np.arange(10, 0, -1)[:, None],
            np.ones((1, 1)),
        ]
        ((_, found),) = rank.candidates([pair], pool, encoder)
        self.assertEqual(found["dense"], [3, 4, 6, 7, 8])
        self.assertEqual(
            encoder.encode.call_args_list[0].args,
            ([document_prompt(d) for d in pool], 384),
        )
        self.assertEqual(
            encoder.encode.call_args_list[1].args,
            ([query_prompt("rain")], 384),
        )

    def test_two_hundredth_candidate(self):
        pool = [doc(str(i)) for i in range(200)]
        pair = {
            "known": [d["id"] for d in pool[:-1]],
            "query": "rain",
            "document": doc("z"),
        }
        encoder = Mock()
        encoder.encode.side_effect = [
            np.arange(200, 0, -1)[:, None],
            np.ones((1, 1)),
        ]
        index = Mock()
        index.scores.return_value = Counter(dict.fromkeys(range(200), 1))
        with patch.object(rank, "BM25", return_value=index):
            ((_, found),) = rank.candidates([pair], pool, encoder)
        self.assertEqual(found, {"bm25": [199], "dense": [199]})

    def test_graded_passages(self):
        rows = [
            {"id": k, "title": title, "license": "ok"}
            for k, title in zip(
                "abcdefghi",
                [
                    "rain1",
                    "rain2",
                    "sea",
                    "fog",
                    "dew",
                    "ice",
                    "wind",
                    "snow",
                    "cloud",
                ],
                strict=True,
            )
        ]
        rows[-1]["license"] = ""
        grades = list(
            zip("abcdefghi", [1, 0, 2, 2, 2, 2, 2, 2, 2], strict=True)
        )
        with (
            patch.object(human, "pinned"),
            patch.object(
                human.sources, "topics", return_value={"rain": grades}
            ),
            patch.object(human.sources, "datagov", return_value=rows),
            patch.object(human.documents, "full_text", return_value="safe"),
            patch.object(
                human,
                "first_chunk",
                side_effect=lambda s, r: {
                    **doc(s + "/" + r["id"]),
                    "family": sampling.family(s, r["title"]),
                },
            ),
        ):
            found, negative = human.ntcir(
                self.root, "datagov", lambda r: False
            )
        self.assertEqual(negative, [])
        self.assertEqual(len(found), 5)
        self.assertIn("datagov/a", found[0]["known"])
        self.assertFalse(
            {r["document"]["id"] for r in found} & {"datagov/a", "datagov/i"}
        )

    def test_passage_boundaries(self):
        with patch.object(human.chunks, "split", return_value=["abc", "def"]):
            self.assertEqual(human.answer_chunk("abcdef", 3), "def")
        row = {
            "query": "rain",
            "positive_passages": [
                {"docid": "a", "title": "sky", "text": "a" * 80}
            ],
        }
        with (
            patch.object(human, "pinned"),
            patch.object(human, "jsonl", return_value=[row]),
            patch.object(human.chunks, "split", return_value=["text"]),
        ):
            self.assertEqual(len(list(human.mrtydi(self.root, "en"))), 1)

    def test_sample_and_third_vote(self):
        rows = [
            {
                "id": str(i),
                "pool": "p",
                "query": f"rain {i}",
                "negatives": [doc("a")],
            }
            for i in range(201)
        ]
        write_jsonl(self.root / "ours.jsonl", rows)
        write_jsonl(self.root / "pairs.jsonl", rows)
        folder = self.root / "draw"
        check.sample(self.root, folder, "negatives", "2")
        names = [r["id"] for r in jsonl(folder / "key.jsonl")]
        expected = sorted(
            (r["id"] for r in rows),
            key=lambda k: sampling.key("negatives", "2", k),
        )
        self.assertEqual(names, expected[:200])
        with patch.object(
            check, "verdicts", side_effect=[{0: True}, {0: False}, {0: False}]
        ):
            (folder / "third").mkdir()
            self.assertEqual(check.result(folder)["bad"], 0)
