"""Exercise split isolation and true large-batch training on fixtures."""

import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from embedding.probe_sources import (
    Query,
    beir_data,
    sample_splits,
    span_data,
)
from embedding.retrieval import passage
from embedding.split_probe import bootstrap_gap, build_cases, rank_gold


class ProbeTests(unittest.TestCase):
    def test_exact_cross_split_duplicates_are_removed_from_train(self):
        gold = frozenset({"red"})
        train = [Query("1", "SHARED?", gold), Query("2", "unique", gold)]
        dev = [Query("3", "Shared", gold)]
        first, second = sample_splits(train, dev, 499, 300)
        self.assertEqual([q.key for q in first], ["2"])
        self.assertEqual([q.key for q in second], ["3"])

    def test_beir_nq_keeps_distinct_release_ids_in_shared_corpus(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / f"{i}.zip" for i in range(2)]
            for path, split in zip(paths, ("train", "test"), strict=True):
                with ZipFile(path, "w") as archive:
                    archive.writestr(
                        "fixture/queries.jsonl",
                        json.dumps({"_id": split, "text": f"Find {split}"}),
                    )
                    archive.writestr(
                        "fixture/corpus.jsonl",
                        json.dumps({"_id": "0", "title": "", "text": split}),
                    )
                    archive.writestr(
                        f"fixture/qrels/{split}.tsv",
                        f"query-id\tcorpus-id\tscore\n{split}\t0\t1\n",
                    )
            queries, docs = beir_data(paths, "test", 499, 300)
        self.assertEqual(queries[0][0].positives, {"train/0"})
        self.assertEqual(queries[1][0].positives, {"heldout/0"})
        self.assertEqual(set(docs), {"train/0", "heldout/0"})

    def test_span_questions_point_to_the_passage_of_their_split(self):
        def release(question, answer):
            passages = [
                {
                    "id": "p1",
                    "context": "The survey began in May.",
                    "qas": [
                        {
                            "id": question,
                            "question": question,
                            "answers": [{"text": answer}],
                        }
                    ],
                }
            ]
            return json.dumps(
                {"data": [{"title": "Survey", "paragraphs": passages}]}
            )

        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ("train", "dev")]
            paths[0].write_text(release("When?", "May"), encoding="utf-8")
            paths[1].write_text(release("Which month?", "May"), "utf-8")
            (train, dev), docs = span_data(paths, "drcd", 499, 300)
        self.assertEqual(train[0].positives, {"train/p1"})
        self.assertEqual(dev[0].positives, {"dev/p1"})
        self.assertEqual(dev[0].answers, {"may"})
        self.assertEqual(set(docs), {"train/p1", "dev/p1"})

    def test_candidates_from_other_split_and_no_second_known_positive(self):
        docs = {
            "1": passage("1", "Shared map", "Gold"),
            "2": passage("2", "Second target", "Also gold"),
            "3": passage("3", "Other article", "Distractor"),
        }
        train = [Query("left", "Example", frozenset({"1", "2"}))]
        held = [
            Query("right", "Other", frozenset({"2"})),
            Query("extra", "Elsewhere", frozenset({"3"})),
        ]
        _, first = build_cases(
            (train, held),
            docs,
            "en",
            {"seed": 499, "document_characters": 100, "distractors": 1},
        )
        self.assertEqual(len(first[0]["candidates"]), 2)
        self.assertIn(first[0]["target"], {"1", "2"})
        self.assertIn("3", first[0]["candidates"])

    def test_rank_and_independent_interval(self):
        import numpy as np

        docs = [{"id": "1"}, {"id": "2"}]
        cases = [
            {"split": "train", "target": "1", "candidates": ["1", "2"]},
            {"split": "heldout", "target": "1", "candidates": ["1", "2"]},
        ]
        scores = rank_gold(cases, docs, np.eye(2), np.eye(2))
        summary = bootstrap_gap(scores, 100, 499)
        self.assertEqual(summary["recall@1"]["interval_95"], [1.0, 1.0])
        self.assertEqual(summary["mrr@10"]["delta"], 0.5)

    def test_resamples_public_splits_independently(self):
        ranks = [(1.0, 1.0), (0.0, 0.5)]
        scores = {"train": ranks, "heldout": ranks}
        summary = bootstrap_gap(scores, 1000, 499)
        self.assertEqual(summary["recall@1"]["delta"], 0.0)
        self.assertEqual(summary["recall@1"]["interval_95"], [-1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
