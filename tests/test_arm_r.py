import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from embedding.arm_r import configurations, record_provenance
from embedding.arm_r_audit import sample
from embedding.dedup import fields
from embedding.retrieval import (
    beir_pairs,
    miracl_pairs,
    span_pairs,
    unique_pairs,
)


class ArmRTests(unittest.TestCase):
    def setUp(self):
        # Fixture tests are independent of the product host's UTC window.
        window = patch("embedding.retrieval.product_window")
        window.start()
        self.addCleanup(window.stop)
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def test_miracl_uses_official_train_grades_and_converts(self):
        topics, qrels, corpus = (self.root / n for n in ("t", "q", "c.gz"))
        topics.write_text("train\t软件有几种？\n", encoding="utf-8")
        qrels.write_text(
            "train Q0 p 1\ntrain Q0 p2 1\ntrain Q0 n 0\n", encoding="utf-8"
        )
        docs = [
            {"docid": key, "title": "软件", "text": f"软件 {key}"}
            for key in ("p", "p2", "n", "unjudged")
        ]
        with gzip.open(corpus, "wt", encoding="utf-8") as stream:
            json.dump(
                {"positive_passages": docs[:2], "negative_passages": docs[1:]},
                stream,
            )
        pairs = miracl_pairs(
            (topics, qrels, corpus), "zh", lambda s: s.replace("软件", "軟體")
        )
        rows = unique_pairs(pairs, 2, extra_positives=True)
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(row["language"], "zh-Hant")
            self.assertEqual(row["negatives"][0]["id"], "n")
            self.assertEqual(row["known"], ["p", "p2"])
            self.assertNotIn("软件", " ".join(fields(row)))
            self.assertIn("軟體 n", list(fields(row)))

    def test_span_mining_excludes_all_gold_article_paragraphs(self):
        path = self.root / "span.json"
        examples = {
            "drcd": ("河川在哪裡？", "新北市", "河川從新北市流過。"),
            "squad": ("Where is the river?", "Delta", "It is in Delta."),
        }
        for source, (query, answer, body) in examples.items():
            with self.subTest(source=source):
                gold = {
                    "id": "g",
                    "context": body,
                    "qas": [
                        {
                            "id": "q",
                            "question": query,
                            "answers": [{"text": answer}],
                        }
                    ],
                }
                same = {"id": "s", "context": query, "qas": []}
                other = {"id": "o", "context": query, "qas": []}
                data = [
                    {"title": "Gold article", "paragraphs": [gold, same]},
                    {"title": "Other article", "paragraphs": [other]},
                ]
                path.write_text(json.dumps({"version": "1.1", "data": data}))
                (row,) = span_pairs(path, source, 1)
                self.assertEqual(row["document"]["id"], "g")
                self.assertEqual(row["negatives"][0]["id"], "o")

    def test_beir_only_reads_train_qrels_and_excludes_all_gold(self):
        path = self.root / "train.zip"
        with ZipFile(path, "w") as archive:
            for split, ids in (("train", "ab"), ("test", "c")):
                lines = ["query-id\tcorpus-id\tscore"]
                lines.extend(f"{split}\t{key}\t1" for key in ids)
                archive.writestr(
                    f"fixture/qrels/{split}.tsv", "\n".join(lines)
                )
            for member, rows in {
                "queries": [
                    {"_id": key, "text": "river"} for key in ("train", "test")
                ],
                "corpus": [
                    {"_id": key, "title": key, "text": f"river {key}"}
                    for key in "abc"
                ],
            }.items():
                archive.writestr(
                    f"fixture/{member}.jsonl", "\n".join(map(json.dumps, rows))
                )
        (row,) = beir_pairs(path, 2)
        self.assertEqual(row["known"], ["a", "b"])
        self.assertIn(row["document"]["id"], {"a", "b"})
        self.assertEqual(row["negatives"][0]["id"], "c")

    def test_provenance_namespaces_ids_used_by_the_phase_two_loader(self):
        row = {
            "language": "zh-Hant",
            "document": {"id": "a", "family": "A"},
            "negatives": [{"id": "b", "family": "B"}],
            "known": ["a", "c"],
        }
        record_provenance(row, "miracl", "Wikipedia contributors")
        self.assertEqual(row["document"]["id"], "miracl/zh-Hant/a")
        self.assertEqual(row["document"]["family"], "miracl/zh-Hant/A")
        self.assertEqual(row["negatives"][0]["id"], "miracl/zh-Hant/b")
        self.assertEqual(
            row["known"], ["miracl/zh-Hant/a", "miracl/zh-Hant/c"]
        )
        self.assertEqual(row["query_transform"], "OpenCC s2twp")

    def test_audit_stratifies_and_hides_source(self):
        conf = configurations()
        rows = []
        for source in conf:
            for lang in conf[source]["quota"]:
                for number in range(50):
                    key = f"{source}-{lang}-{number}"
                    doc = {"id": key, "title": "Title", "text": "Passage"}
                    rows.append(
                        {
                            "source": source,
                            "language": lang,
                            "query": key,
                            "document": doc,
                            "negatives": [doc],
                        }
                    )
        packet = sample(rows)
        self.assertEqual(len({item["id"] for item, _ in packet}), 120)
        self.assertEqual(
            sum(item["kind"] == "positive" for item, _ in packet), 80
        )
        for item, _ in packet:
            self.assertNotIn("source", item)
            self.assertNotIn("language", item)
            self.assertEqual(
                "for_reference_positive" in item, item["kind"] == "negative"
            )
        self.assertEqual(
            {
                key["language"]
                for _, key in packet
                if key["source"] == "miracl"
            },
            set(conf["miracl"]["quota"]),
        )
