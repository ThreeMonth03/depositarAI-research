import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from embedding.artifacts import jsonl, private_file, sha256, write_jsonl
from embedding.filter_mined import filter_negatives, main
from embedding.sources import row


class FilterMinedTests(unittest.TestCase):
    def test_title_filter_uses_normalized_tokens_in_the_title(self):
        for query, title, removed in (
            ("ＣＡＦÉ—survey", "2024 SURVEY, Cafe\u0301 Annex", True),
            ("forest survey", "Forestry survey 2025", False),
            ("forest survey", "Forest 2025", False),
            ("竹林分布", "北區竹林年度分布圖", True),
            ("竹林分布", "北區竹林圖", False),
            ("みなと地図ＡＢＣ", "地図2025：み・な・と ABC", True),
            ("물길", "물의 흐름과 길", True),
            ("forest", "", False),
            ("－！", "Forest survey", False),
        ):
            with self.subTest(query=query, title=title):
                doc = {"title": title, "text": query}
                pair = {
                    "query": query,
                    "query_kind": "title",
                    "negatives": [doc],
                }
                self.assertEqual(
                    filter_negatives(pair)["negatives"],
                    [] if removed else [doc],
                )
                self.assertEqual(pair["negatives"], [doc])

    def test_tag_rule_preserves_positive_and_unclassified_pairs(self):
        pair = row("en", "moss | shade", "a", "Moss study", "Study notes")
        doc = row("en", "Rock", "b", "Rock study", "Field notes")["document"]
        mined = dict(pair, negatives=[doc])
        self.assertEqual(filter_negatives(mined), mined)
        self.assertEqual(filter_negatives(pair), pair)
        tagged = dict(mined, query_kind="tags")
        self.assertEqual(filter_negatives(tagged), dict(tagged, negatives=[]))

    def test_cli_drops_only_reviewed_rows_and_prints_aggregate_counts(self):
        positive = row("en", "Pond atlas", "a", "Pond atlas", "Atlas notes")
        specific = row("en", "Map", "b", "Pond atlas 2031", "Map")["document"]
        other = row("en", "Pond", "c", "Pond depth", "Depth")["document"]
        title = dict(positive, query_kind="title", negatives=[other, specific])
        all_removed = dict(title, negatives=[specific])
        tags = dict(positive, query_kind="tags", negatives=[other])
        reviewed = dict(positive, source="fixture", negatives=[])
        with tempfile.TemporaryDirectory() as tmp:
            pairs, output, key, arbitration = (
                Path(tmp) / name for name in "pqkr"
            )
            write_jsonl(pairs, [title, reviewed, tags, all_removed, reviewed])
            write_jsonl(key, [{"id": "review", "row": 1, "source": "fixture"}])
            write_jsonl(arbitration, [{"agreed_bad_positive": ["review"]}])
            argv = [
                "filter_mined",
                str(pairs),
                str(output),
                "--blind-key",
                str(key),
                "--arbitration",
                str(arbitration),
                "--input-sha256",
            ]
            stdout = io.StringIO()
            with (
                patch("sys.argv", [*argv, sha256(pairs)]),
                redirect_stdout(stdout),
            ):
                main()
            self.assertEqual(
                list(jsonl(private_file(output))),
                [
                    dict(title, negatives=[other]),
                    dict(tags, negatives=[]),
                    dict(all_removed, negatives=[]),
                    reviewed,
                ],
            )
            self.assertEqual(
                json.loads(stdout.getvalue()),
                {
                    "before": {
                        "pairs": 5,
                        "pairs_with_negatives": 3,
                        "negatives": 4,
                    },
                    "after": {
                        "pairs": 4,
                        "pairs_with_negatives": 1,
                        "negatives": 1,
                    },
                },
            )
            previous = sha256(output)
            with (
                patch("sys.argv", [*argv, "0" * 64]),
                redirect_stderr(io.StringIO()) as stderr,
                self.assertRaises(SystemExit),
            ):
                main()
            self.assertIn(
                "training input checksum mismatch", stderr.getvalue()
            )
            self.assertEqual(sha256(output), previous)
