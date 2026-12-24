"""Run all steps of B-v5 on a few made-up records, with fake models."""

import bz2
import contextlib
import gzip
import io
import json
import math
import sys
import tempfile
import unittest
from email.message import Message
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

import numpy as np

from embedding.artifacts import jsonl, sha256, write_jsonl
from embedding.bv5 import (
    attribution,
    build,
    candidates,
    documents,
    fetch,
    human,
    pairs,
    rank,
    review,
    sources,
    wikipedia,
    write,
)

PLANTS = "Oak Elm Ash Fir Yew Fig Bay Box Hop Ivy Rye Tea".split()
TREES = "松柏杉楓竹梅桃李櫻荷蘭菊"
TEXTS = {  # title, one sentence of the notes, how often it is repeated
    "taiwan": ("{}樹的分布", "{}樹在各地的位置和高度，每年記錄一次。", 3),
    "egov": ("{}の分布", "{}の位置と高さの記録です。毎年の調査による。", 3),
    "datacite": (
        "{} trees",
        "Height of the {} and place in the park. ",
        6,
    ),
    "datagov": (
        "{} leaves",
        "Colour of the {} in each week of a year. ",
        6,
    ),
    "overheid": (
        "{} bomen",
        "De hoogte van de {} in het park van stad. ",
        4,
    ),
}
QUERIES = {
    "zh": "哪裡能找到樹木的高度？",
    "ja": "木の高さを知りたい",
    "en": "How tall do plants in a city get?",
    "nl": "Hoe hoog worden de planten in een stad?",
}


def pack(path, rows, opener=gzip.open):
    with opener(path, "wt", encoding="utf-8") as stream:
        stream.writelines(json.dumps(row) + "\n" for row in rows)


def portal(source):
    title, notes, times = TEXTS[source]
    names = TREES if source in ("taiwan", "egov") else PLANTS
    return [
        sources.record(
            f"10.{index}/{source}",
            title.format(name),
            notes.format(name) * times,
            f"office {index}",
            "CC0-1.0",
            ["plants", "nature"],
        )
        for index, name in enumerate(names)
    ]


def ntcir(root):
    """Graded topics. The record "secret" answers a test topic."""
    english = [
        {
            "id": row["id"],
            "title": row["title"],
            "description": row["notes"],
            "attribution": '"x" licensed under CC0',
            "data_fields": {"tags": ["plants"], "Publisher": row["publisher"]},
            "data": [{"data_format": "csv"}],
        }
        for row in portal("datagov")
    ]
    english[0]["id"] = "secret"
    japanese = [
        {
            "id": f"00001{index}",
            "title": f"{name}の統計",
            "description": f"{name}の数の統計です。",
            "data_fields": {"担当機関": "庁", "政府統計名": "調査"},
            "data": [],
        }
        for index, name in enumerate(TREES[:4])
    ]
    pack(root / "ntcir-e.jsonl.bz2", english, bz2.open)
    pack(root / "ntcir-j.jsonl.bz2", japanese, bz2.open)
    a, b, c = (row["id"] for row in english[1:4])
    for name, topic, graded in (
        ("e-train", "leaf colour", [("secret", 2), (a, 2), (b, 1), (c, 0)]),
        ("e-test", "hidden topic", [("secret", 1), (c, 0)]),
        ("j-train", "木の数", [("000010", 2), ("000011", 0)]),
        ("j-test", "秘密", [("000012", 0)]),
    ):
        (root / f"ntcir-{name}-topics.tsv").write_text(f"T\t{topic}\n")
        (root / f"ntcir-{name}-qrels.txt").write_text(
            "".join(f"T {key} L{grade}\n" for key, grade in graded)
        )


def people(root):
    pack(
        root / "mkqa.jsonl.gz",
        [
            {"id": str(i), "title": name, "text": f"{name} is a tree. " * 9}
            | {"zh": f"{i}是什麼", "ja": f"{i}は何", "nl": f"wat is {i}"}
            for i, name in enumerate(PLANTS[:4])
        ],
    )
    pack(
        root / "names.jsonl.gz",
        [
            {"id": str(i), "title": f"{TREES[i]}樹", "text": "樹木很高。" * 20}
            | {"en": f"{PLANTS[i]} tree", "ja": None}
            for i in range(4)
        ],
    )
    for language in ("en", "ja"):
        passage = {"docid": "9#1", "title": "River", "text": "Water. " * 20}
        pack(
            root / f"mrtydi-{language}.jsonl.gz",
            [{"query": f"long {language}", "positive_passages": [passage]}],
        )
    question = {"question": "多長？", "answers": [{"answer_start": 2}]}
    paragraph = {"context": "河流很長。" * 20, "qas": [question]}
    entry = {"id": "1", "title": "河", "paragraphs": [paragraph]}
    (root / "drcd.json").write_text(json.dumps({"data": [entry]}))


def answer(server, text, **options):
    """Act as the language model: write a question, or say yes."""
    if "logprobs" in options:
        tokens = [
            {"token": "Yes", "logprob": math.log(0.9)},
            {"token": "no", "logprob": math.log(0.1)},
            {"token": "good", "logprob": math.log(0.9)},
        ]
        last = {"token": "good", "top_logprobs": tokens}
        return {"logprobs": {"content": [last]}}
    language = next(
        code for code, name in write.LANGUAGES.items() if name in text
    )
    return {
        "finish_reason": "stop",
        "message": {"content": QUERIES[language]},
    }


def document(source, record):
    title, notes = record["title"], record["notes"].strip()
    return title, notes, [f"{title} {notes}"]


class Encoder:
    def __init__(self, *_):
        pass

    def encode(self, texts, _):
        return np.array([[len(text), 1.0] for text in texts])


class Reranker:
    def __init__(self, _):
        pass

    def scores(self, rows):
        # The right document is the first one of each query.
        queries = [None, *(query for query, _ in rows)]
        return [10.0 if a != b else 0.0 for a, b in pairwise(queries)]


def run(step, *args):
    """Call the main function of a step as from the command line."""
    output = io.StringIO()
    with (
        patch.object(sys, "argv", ["step", *map(str, args)]),
        contextlib.redirect_stdout(output),
    ):
        step.main()
    return output.getvalue()


def whole_path(root):
    pack(root / "catalog-titles.jsonl.gz", [{"title": "松樹的分布"}])
    for source in ("taiwan", "egov", "datacite", "overheid"):
        pack(root / f"{source}.jsonl.gz", portal(source))
    ntcir(root)
    people(root)
    quota = {
        name: {**row, "minimum": 20}
        for name, row in fetch.CONFIG["quota"].items()
    }
    with (
        patch.dict(fetch.CONFIG, quota=quota),
        patch.object(candidates, "pinned", lambda root, name: root / name),
        patch.object(human, "pinned", lambda root, name: root / name),
        # The installed product package lacks its data files, so the test
        # brings its own layout and doesn't split.
        patch.object(human.chunks, "split", lambda text: [text]),
        patch.object(documents, "document", document),
        patch.object(write, "chat", answer),
        patch.object(rank, "Reranker", Reranker),
        patch.object(review, "Reranker", Reranker),
        patch.object(review, "chat", answer),
        patch("embedding.model.Encoder", Encoder),
        patch.object(pairs, "cleaned", keep_equal_queries(pairs.cleaned)),
    ):
        run(candidates, root)
        written = root / "written.jsonl"
        run(write, root / "candidates.jsonl", written)
        scored = root / "scored.jsonl"
        given = root / "candidates.jsonl", written
        run(review, "score", *given, root, scored)
        run(review, "check", *given, scored, root / "reviewed.jsonl")
        run(pairs, root)
        run(
            rank,
            root / "pairs.jsonl",
            root / "pool.jsonl",
            root,
            root,
            root / "ranked.jsonl",
        )
        rows = list(jsonl(root / "pairs.jsonl"))
        dropped = next(row for row in rows if row["source"] == "egov")
        (root / "dropped.txt").write_text(dropped["id"] + "\n")
        return dropped, json.loads(run(build, root))


def keep_equal_queries(cleaned):
    """The fake model always asks the same. Number its questions."""

    def numbered(rows, near, counts):
        rows = [
            {**row, "query": f"{row['query']} {index}"}
            for index, row in enumerate(rows)
        ]
        return cleaned(rows, near, counts)

    return numbered


class PathTests(unittest.TestCase):
    def test_the_whole_path_gives_the_same_set_twice(self):
        reports = []
        for _ in range(2):
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                dropped, report = whole_path(root)
                reports.append(report)
                rows = list(jsonl(root / "ours.jsonl"))
                asked = list(jsonl(root / "people.jsonl"))
                portals = list(jsonl(root / "ours-portals.jsonl"))
                articles = list(jsonl(root / "ours-wikipedia.jsonl"))
                self.assertEqual(report["ours"], sha256(root / "ours.jsonl"))
        self.assertEqual(*reports)
        used = {row["document"]["id"] for row in rows}
        used |= {doc["id"] for row in rows for doc in row["negatives"]}
        # The catalog has this title, and the record answers a test topic.
        self.assertNotIn("taiwan/10.0/taiwan", used)
        self.assertNotIn("datagov/secret", used)
        self.assertNotIn(dropped["document"]["id"], used)
        self.assertEqual(
            {row["source"] for row in rows},
            {*TEXTS, "estat", "mkqa", "names", "mrtydi", "drcd"},
        )
        for row in rows:
            known = {*row["known"]}
            self.assertIn(row["document"]["id"], known)
            self.assertFalse(known & {doc["id"] for doc in row["negatives"]})
        self.assertTrue(any(row["negatives"] for row in rows))
        self.assertEqual(
            {row["source"] for row in asked},
            {"datagov", "estat", "mkqa", "names", "mrtydi", "drcd"},
        )
        for row in asked:
            self.assertIn(row, rows)
        # Each text is under the licence of its file.
        self.assertCountEqual([*portals, *articles], rows)
        for group, wiki in ((portals, False), (articles, True)):
            for row in group:
                for doc in (row["document"], *row["negatives"]):
                    self.assertEqual(
                        doc["family"].startswith("wikipedia/"), wiki
                    )


class AttributionTests(unittest.TestCase):
    def test_each_text_of_wikipedia_gets_its_revision(self):
        def article(key, title, redirect, revision):
            start = f"({key},0,'{title}','',{redirect},0,0.5,'2019','2019',"
            return f"{start}{revision},9,'wikitext',NULL)"

        zh = article(7, "臺北市", 0, 71), article(8, "台北", 1, 81)
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(
                attribution, "pinned", lambda root, name: root / name
            ),
            patch.object(
                attribution, "natural_questions", return_value={"3": "nq"}
            ),
        ):
            root = Path(folder)
            pack(
                root / "names.jsonl.gz",
                [{"id": "5", "revision": 51, "title": "河"}],
            )
            pack(root / "mkqa.jsonl.gz", [{"id": "3", "title": "River"}])
            docs = "mrtydi/en/6", "mrtydi/en/9", "drcd/1", "drcd/2"
            rows = [{"document": {"id": doc, "title": "t"}} for doc in docs]
            write_jsonl(root / "ours-wikipedia.jsonl", rows)
            entries = (
                {"id": "1", "title": "台北市"},
                {"id": "2", "title": "台北"},
            )
            (root / "drcd.json").write_text(json.dumps({"data": entries}))
            for name, text in (
                ("enwiki-20190201-page", article(6, "Lake", 0, 61)),
                ("jawiki-20190201-page", ""),
                ("zhwiki-20180301-page", ",".join(zh)),
                ("zhwiki-20180301-redirect", "(8,0,'臺北市','','')"),
            ):
                path = root / f"{name}.sql.gz"
                path.write_bytes(gzip.compress(text.encode()))
            run(attribution, root)
            found = {
                row["id"]: row["url"]
                for row in jsonl(root / "wikipedia-articles.jsonl")
            }
        taipei = "https://zh.wikipedia.org/w/index.php?curid=7&oldid=71"
        self.assertEqual(
            found,
            {
                "names/5": "https://zh.wikipedia.org/w/index.php?curid=5&oldid=51",
                "mkqa/3": "nq",
                "mrtydi/en/6": "https://en.wikipedia.org/w/index.php?curid=6&oldid=61",
                "mrtydi/en/9": None,
                "drcd/1": taipei,
                "drcd/2": taipei,
            },
        )


class WikipediaTests(unittest.TestCase):
    def test_subjects_get_their_chinese_lead(self):
        def ask(url):
            if "sparql" in url:
                row = {"item": "Q1", "zh": "河川", "en": "River"}
                found = {name: {"value": text} for name, text in row.items()}
                return json.dumps({"results": {"bindings": [found]}}).encode()
            page = {"pageid": 5, "title": "河川", "lastrevid": 7}
            if "categorymembers" in url:
                page = {"title": "Lake", "langlinks": [{"title": "湖"}]}
            else:
                page["varianttitles"] = {"zh-tw": "河川"}
                page["extract"] = "河川是水流。"
            return json.dumps({"query": {"pages": [page]}}).encode()

        topics = {
            "nature": {"classes": ["Q4022"], "taiwan": True, "fetch": 5},
            "water": {"categories": ["Lakes"], "fetch": 5},
        }
        with tempfile.TemporaryDirectory() as folder:
            client = wikipedia.Client("test", Path(folder) / "raw")
            with patch.object(client, "ask", side_effect=ask):
                (row,) = wikipedia.names(client, topics)
        self.assertEqual((row["en"], row["topic"]), ("River", "nature"))
        self.assertEqual((row["id"], row["revision"]), ("5", 7))

    def test_the_client_waits_and_gives_up(self):
        busy = wikipedia.urllib.error.HTTPError(
            "u", 429, "busy", Message(), None
        )
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(wikipedia.time, "sleep") as sleep,
            patch.object(
                wikipedia.urllib.request, "urlopen", side_effect=busy
            ),
        ):
            client = wikipedia.Client("test", Path(folder))
            with self.assertRaisesRegex(RuntimeError, "no answer"):
                client.get("https://x")
        self.assertGreater(sleep.call_count, 8)


class FetchTests(unittest.TestCase):
    def test_a_portal_becomes_a_sorted_snapshot_of_open_records(self):
        pages = ("b", "CC0"), ("c", "cc-by cc-by-nc"), ("a", "cc-by")

        def page(url, path):
            start = int(url.rsplit("=", 1)[1]) if url[-1].isdigit() else 0
            rows = [
                {
                    "id": key,
                    "name": key,
                    "title": "T",
                    "notes": "N",
                    "license_title": license_,
                    "resources": [],
                }
                for key, license_ in pages[start : start + 1]
            ]
            path.write_text(json.dumps({"result": {"results": rows}}))

        source = {"live": True, "urls": ["https://x?start={start}"]}
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict(
                fetch.CONFIG["sources"], egov={**source, "license": "x"}
            ),
            patch.object(fetch, "download", page),
        ):
            root = Path(folder)
            report = json.loads(run(fetch, root, "--live", "egov"))
            rows = list(jsonl(root / "egov.jsonl.gz"))
        self.assertEqual([row["id"] for row in rows], ["a", "b"])
        self.assertEqual(report["records"], 2)


if __name__ == "__main__":
    unittest.main()
