"""Synthetic checks for the AC-1 source, mining and screening contracts."""

import contextlib
import io
import json
import tempfile
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from embedding.artifacts import sample_key, sha256, write_jsonl
from reranker.mining import mine_one, negative_type, select_negatives
from reranker.prepare import (
    apply_sealed_report,
    expand_catalog,
    finalize,
    mix,
    screened,
    summary,
    training_row,
    unique,
)
from reranker.public_mining import eligible, hybrid_ranks, mine_public
from reranker.review import adjudicate, negative_summary, prune, sample
from reranker.screen import STAGES, group_id, matching_groups, training_fields
from reranker.sources import (
    LICENCES,
    catalog_documents,
    catalog_groups,
    usa_rows,
)


def group(index, source="catalog", language="en"):
    title = f"River observation station map {index}"
    card = {
        "id": f"{source}/{index}",
        "entity": f"{source}/{index}",
        "title": title,
        "text": title,
        "description": "",
        "tags": [],
        "attribution": "Fixture publisher",
        "source": source,
        "licence": "CC0-1.0",
        "years": [str(index)],
    }
    return {
        "source": source,
        "language": language,
        "query": title,
        "document": card,
        "negatives": [],
        "query_kind": "title",
        "required_year": str(index),
    }


class SourceTests(unittest.TestCase):
    def test_expansion_adds_grounded_intents_only_to_retained_records(self):
        entry = {
            "dataset_id": "fixture",
            "title": "Nature reserve counts",
            "notes": "Species counted by reserve and season.",
            "name": "reserve-counts",
            "organization": {"title": "Fixture parks department"},
            "tags": ["nature reserve"],
            "resource_formats": ["CSV", "JSON"],
        }
        licence = "CC0-1.0"
        original = next(catalog_groups(entry, licence))
        documents = [
            (entry, licence),
            ({**entry, "dataset_id": "excluded"}, licence),
        ]
        rows = expand_catalog([original], documents)
        self.assertEqual(rows[0], original)
        self.assertEqual(
            [group["query"] for group in rows[1:]],
            [
                "Find Nature reserve counts in CSV format",
                "Who publishes Nature reserve counts?",
            ],
        )
        self.assertTrue(
            all(group["document"] == original["document"] for group in rows)
        )
        self.assertTrue(all(not group["negatives"] for group in rows[1:]))

    def test_datagov_requires_explicit_public_record_licence(self):
        base = {
            "title": "Fixture sample tables",
            "description": "Synthetic field descriptors",
            "publisher": "Fixture publisher",
            "keyword": [],
            "theme": [],
        }
        records = [
            dict(
                base,
                identifier="k",
                access_level="public",
                dcat={
                    "license": "https://creativecommons.org/publicdomain/zero/1.0/",
                },
            ),
            dict(
                base,
                identifier="l",
                access_level="public",
                dcat={
                    "license": "https://www.usa.gov/government-works",
                },
            ),
            dict(
                base,
                identifier="m",
                access_level="non-public",
                dcat={
                    "license": "https://www.usa.gov/government-works",
                },
            ),
            dict(base, identifier="n", access_level="public", dcat={}),
        ]
        with patch("reranker.sources.load", return_value={"results": records}):
            with patch(
                "embedding.sources.load", return_value={"results": records}
            ):
                out = list(usa_rows([None]))
        self.assertEqual(
            sorted(
                {(item["document"]["id"], licence) for item, licence in out}
            ),
            [("k", "CC0-1.0"), ("l", "US federal public domain")],
        )

    def test_catalog_publisher_licence_and_metadata(self):
        base = {
            "visibility": "public",
            "state": "active",
            "license_id": "twogd",
            "license_title": "TWOGDL",
            "title": "雨量 Rainfall 2021",
            "notes": "Annual readings",
            "organization": {
                "id": "approved",
                "name": "example",
                "title": "Fixture publisher",
            },
            "tags": ["rainfall"],
            "resource_formats": ["CSV"],
            "name": "fixture-rainfall",
            "resources": [{"url": "https://example.test/rainfall.csv"}],
        }
        approvals = {
            "approved": {
                "name": "example",
                "jurisdiction": "TW",
                "evidence": "fixture",
            }
        }
        rows = [
            dict(base, dataset_id="one"),
            dict(base, dataset_id="two", visibility="private"),
            dict(base, dataset_id="three", license_title="Different licence"),
            dict(
                base,
                dataset_id="four",
                organization={**base["organization"], "name": "unknown"},
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.jsonl"
            write_jsonl(path, rows)
            counts = Counter()
            ((entry, licence),) = catalog_documents(
                path, approvals, counts=counts
            )
            self.assertFalse(
                list(
                    catalog_documents(
                        path,
                        {
                            "approved": {
                                **approvals["approved"],
                                "jurisdiction": "CN",
                            }
                        },
                    )
                )
            )
        title, tags = catalog_groups(entry, licence)
        self.assertEqual(title["language"], "mixed")
        self.assertEqual(title["required_year"], "2021")
        self.assertEqual(tags["query_kind"], "tags")
        self.assertEqual(title["document"]["aliases"], ["fixture-rainfall"])
        self.assertEqual(len(title["document"]["resource_keys"]), 1)
        self.assertEqual(
            tags["document"]["resource_keys"],
            title["document"]["resource_keys"],
        )
        self.assertEqual(
            counts,
            {
                "snapshot_records": 4,
                "public_active_records": 3,
                "explicit_licence_records": 2,
                "approved_publisher_records": 1,
            },
        )


class MiningTests(unittest.TestCase):
    def test_keeps_a_topical_candidate_with_a_year_conflict(self):
        positive = group(2020)
        conflict, other, topical = (
            group(n)["document"] for n in (2021, 2022, 2023)
        )
        conflict = {
            **conflict,
            "title": "County watershed survey 2021",
            "text": "County watershed survey 2021",
        }
        topical = {
            **topical,
            "title": "River fishing permits 2020",
            "text": "River fishing permits 2020",
            "years": ["2020"],
        }
        docs = {
            "year": conflict,
            "other_year": other,
            "topical": topical,
            "unbacked": {**topical, "id": "fixture/unbacked"},
        }
        branches = {"lexical": ["year", "other_year"], "vector": ["topical"]}
        fused = ["unbacked", "year", "other_year", "topical", "topical"]
        self.assertEqual(
            select_negatives(positive, docs, fused, branches),
            [
                {**conflict, "negative_type": "year_conflict"},
                {**topical, "negative_type": "topical_same_year"},
            ],
        )
        self.assertEqual(
            select_negatives(
                {**positive, "query_kind": "tags"}, docs, fused, branches
            ),
            [],
        )

    def test_mines_a_title_query_without_a_year(self):
        positive = group(2020)
        positive["query"] = "River observation station map"
        positive["required_year"] = None
        topical = {
            **group(2021)["document"],
            "title": "River recreational fishing permits",
            "text": "River recreational fishing permits",
            "years": [],
        }
        branches = {"lexical": [], "vector": ["2021"]}
        product = SimpleNamespace(
            bundle=SimpleNamespace(condition_metadata={"2020", "2021"}),
            withdrawn=set(),
            query=Mock(return_value=(["2021"], branches)),
        )
        result = mine_one(positive, {"2021": topical}, product)
        product.query.assert_called_once_with(positive["query"])
        self.assertEqual(
            result["negatives"], [{**topical, "negative_type": "topical"}]
        )

    def test_ambiguous_and_mirror_candidates_are_excluded(self):
        positive = group(2020)
        doc = positive["document"]
        doc.update(resource_keys=["shared"], description="Fixture station map")
        negative = group(2021)["document"]
        self.assertEqual(negative_type(positive, negative), "year_conflict")
        for overrides in (
            {"id": doc["id"]},
            {"entity": doc["entity"]},
            {"title": doc["title"]},
            {"title": doc["title"] + " published copy", "years": ["2020"]},
            {"aliases": [doc["title"].lower()]},
            {"tags": [doc["title"].lower()]},
            {"resource_keys": ["shared", "unique"]},
            {"description": doc["description"]},
            {"text": "Records include 2020"},
            {"years": ["2021", "2022"]},
        ):
            with self.subTest(overrides=overrides):
                self.assertIsNone(
                    negative_type(positive, {**negative, **overrides})
                )


class ReviewTests(unittest.TestCase):
    def test_blind_sample_covers_each_type_and_prunes_failed_stratum(self):
        rows = [group(2020), group(2010)]
        rows[0]["negatives"] = [
            {**group(2021)["document"], "negative_type": "year_conflict"},
            {**group(2022)["document"], "negative_type": "topical_same_year"},
        ]
        rows[1]["negatives"] = [
            {**group(2011)["document"], "negative_type": "year_conflict"},
            {**group(2012)["document"], "negative_type": "topical"},
        ]
        cards, key = sample(rows, 1)
        self.assertEqual(len(cards), 4)
        self.assertTrue(
            all(set(card) == {"id", "query", "passage"} for card in cards)
        )
        labels = {
            item["id"]: (
                "relevant"
                if not item["position"]
                else "ambiguous"
                if item["stratum"].rsplit("/", 1)[-1] == "year_conflict"
                else "partial"
            )
            for item in key
        }
        accepted = list(prune(rows, key, labels))
        self.assertEqual(
            negative_summary(accepted),
            {
                "groups_with_negatives": 2,
                "negative_groups_by_type": {
                    "topical": 1,
                    "topical_same_year": 1,
                },
                "negatives_by_type": {"topical": 1, "topical_same_year": 1},
            },
        )

    def test_blinding_and_arbitration(self):
        anchor = group(2020)
        anchor["negatives"] = [group(2021)["document"]]
        rows = [anchor]
        cards, key = sample(rows, 20)
        self.assertTrue(
            all(set(x) == {"id", "query", "passage"} for x in cards)
        )
        desired = {
            k["id"]: "relevant" if not k["position"] else "irrelevant"
            for k in key
        }
        problem = next(k["id"] for k in key if k["position"])
        first = {
            "reviewer": "one",
            "packet_sha256": "fixture",
            "labels": desired,
        }
        second = {
            "reviewer": "two",
            "packet_sha256": "fixture",
            "labels": {**desired, problem: "ambiguous"},
        }
        decisions, count = adjudicate(
            key,
            "fixture",
            first,
            second,
            {
                "packet_sha256": "fixture",
                "labels": {problem: "ambiguous"},
            },
        )
        self.assertEqual(count, 1)
        self.assertEqual(list(prune(rows, key, decisions))[0]["negatives"], [])
        with self.assertRaises(ValueError):
            adjudicate(
                key,
                "fixture",
                first,
                first,
                {
                    "packet_sha256": "fixture",
                    "labels": {},
                },
            )


class BundleTests(unittest.TestCase):
    def test_overlap_fields_include_both_polarities_and_tags(self):
        row = group(2020)
        negative = group(2021)["document"]
        row["negatives"] = [negative]
        negative["tags"] = ["sample facet"]
        self.assertSetEqual(
            set(training_fields(row)),
            {
                row["query"],
                negative["title"],
                "sample facet",
            },
        )

    def test_screening_counts_both_text_and_negative_record_matches(self):
        exact, near, record = [group(year) for year in (2010, 2020, 2030)]
        record["negatives"] = [group(2040)["document"]]
        near_title = near["document"]["title"]
        with patch(
            "reranker.screen.overlaps",
            return_value={exact["query"], near_title},
        ):
            self.assertEqual(
                matching_groups(
                    [exact, near, record],
                    [exact["query"].upper()],
                    {record["negatives"][0]["id"]},
                    None,
                ),
                {
                    "normalized_exact": {group_id(exact)},
                    "near_duplicate": {group_id(near)},
                    "catalog_record": {group_id(record)},
                },
            )

    def test_sealed_counts_and_drop_ids_must_agree(self):
        keep, drop = group(2020), group(2021)
        counts = {
            "normalized_exact": 1,
            "near_duplicate": 0,
            "catalog_record": 1,
            "overlapping_groups": 1,
        }
        drop_id = group_id(drop)
        self.assertEqual(
            apply_sealed_report([keep, drop], counts, [drop_id]), [keep]
        )
        for ids in ([], [drop_id, drop_id], [group_id(group(2022))]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                apply_sealed_report([keep, drop], counts, ids)

    def test_digest_chain_fails_on_replacement(self):
        rows = [group(2020)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.jsonl"
            write_jsonl(path, rows)
            receipts = [
                {
                    "stage": stage,
                    "input_sha256": str(i),
                    "output_sha256": sha256(path)
                    if stage == "probe"
                    else str(i + 1),
                    "inputs": 1,
                    "removed": 0,
                    "kept": 1,
                    "questions": 1,
                    "recheck_overlaps": 0,
                }
                for i, stage in enumerate(STAGES)
            ]
            review = {"output_sha256": "0"}
            self.assertEqual(screened(path, review, receipts), rows)
            write_jsonl(path, [group(2021)])
            with self.assertRaises(ValueError):
                screened(path, review, receipts)

    def test_mix_keeps_all_groups_and_minimal_training_schema(self):
        catalog = [
            group(2000 + i, language=("en", "zh-TW", "mixed")[i % 3])
            for i in range(24)
        ]
        catalog[0]["negatives"] = [group(1980)["document"]]
        catalog[0]["negatives"][0]["negative_type"] = "year_conflict"
        public = [
            group(2100 + i, source, ("en", "zh-TW", "mixed")[i % 3])
            for i, source in enumerate(
                ("taiwan", "usa", "drcd", "squad", "wikidata")
            )
        ]
        for i, item in enumerate(public):
            item["negatives"] = [group(2200 + i, item["source"])["document"]]
        with patch("reranker.prepare.MIN_PUBLIC_NEGATIVES", 3):
            pool = mix([*catalog, *public])
        self.assertEqual(len(pool), 29)
        self.assertEqual(sum(x["source"] == "catalog" for x in pool), 24)
        self.assertEqual(sum(x["passages"] for x in summary(pool)), 35)
        self.assertEqual(len(unique([catalog[0], deepcopy(catalog[0])])), 1)
        row = training_row(catalog[0])
        self.assertEqual(
            set(row), {"query", "language", "positive", "negatives"}
        )
        self.assertNotIn("years", row["positive"])
        self.assertEqual(row["negatives"][0]["negative_type"], "year_conflict")
        wrong_source = {**public[0], "negatives": [catalog[0]["document"]]}
        with self.assertRaisesRegex(ValueError, "another source"):
            training_row(wrong_source)
        json.dumps(row)

    def test_finalize_records_sealed_counts_in_private_receipt(self):
        catalog = [
            group(i, language=("en", "zh-TW", "mixed")[i % 3])
            for i in range(21)
        ]
        catalog[0]["negatives"] = [
            {**group(100)["document"], "negative_type": "year_conflict"},
            {**group(101)["document"], "negative_type": "topical"},
        ]
        public = [
            group(i, source, ("en", "zh-TW", "mixed")[i % 3])
            for i, source in enumerate(LICENCES, 200)
        ]
        for i, row in enumerate(public):
            source = row["source"]
            licence = min(LICENCES[source])
            row["document"]["licence"] = licence
            row["negatives"] = [
                {
                    **group(300 + i, source)["document"],
                    "licence": licence,
                    "negative_type": "public_hybrid",
                }
            ]
        counts = {
            "normalized_exact": 1,
            "near_duplicate": 1,
            "catalog_record": 0,
            "overlapping_groups": 1,
        }
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            groups = work / "after-probe.jsonl"
            write_jsonl(groups, [*catalog, *public])
            digest = sha256(groups)
            receipt_paths = [work / f"{stage}.json" for stage in STAGES]
            for path, stage in zip(receipt_paths, STAGES, strict=True):
                write_jsonl(
                    path,
                    [
                        {
                            "stage": stage,
                            "input_sha256": "reviewed"
                            if stage == "dev"
                            else "dev",
                            "output_sha256": "dev"
                            if stage == "dev"
                            else digest,
                            "inputs": 26,
                            "removed": 0,
                            "kept": 26,
                            "questions": 1,
                            "recheck_overlaps": 0,
                        }
                    ],
                )
            ledger = work / "ledger.json"
            write_jsonl(ledger, [{"sources": {}}])
            cards, key = sample([*catalog, *public], 20, public_only=True)
            self.assertTrue(all(item["row"] >= len(catalog) for item in key))
            self.assertEqual(
                key[0]["id"],
                sample_key(
                    f"{key[0]['row']}/{key[0]['position']}/{cards[0]['query']}"
                ).hex(),
            )
            labels = {
                item["id"]: "partial" if item["position"] else "relevant"
                for item in key
            }
            inputs = {
                "input_receipt": {
                    "output_sha256": "reviewed",
                    "source_ledger_sha256": sha256(ledger),
                    "public_mining": {"min_query_cosine": 0.35},
                },
                "sealed_counts": counts,
                "sealed_drops": [group_id(catalog[-1])],
                "identity": {},
                "key": {
                    "packet_sha256": "packet",
                    "groups_sha256": digest,
                    "items": key,
                },
                "first": {
                    "packet_sha256": "packet",
                    "reviewer": "one",
                    "labels": labels,
                },
                "second": {
                    "packet_sha256": "packet",
                    "reviewer": "two",
                    "labels": labels,
                },
                "arbitration": {"packet_sha256": "packet", "labels": {}},
            }
            paths = {name: work / f"{name}.json" for name in inputs}
            for name, value in inputs.items():
                write_jsonl(paths[name], [value])
            args = SimpleNamespace(
                work=work,
                groups=groups,
                receipts=receipt_paths,
                ledger=ledger,
                **paths,
            )
            with (
                contextlib.redirect_stdout(io.StringIO()) as stdout,
                patch("reranker.prepare.MIN_PUBLIC_NEGATIVES", 3),
                patch("reranker.prepare.MIN_PACKET_NEGATIVES", 5),
            ):
                finalize(args)
            receipt = json.loads(stdout.getvalue())
            manifest = work / "bundle" / "manifest.json"
            self.assertEqual(receipt["manifest_sha256"], sha256(manifest))
            self.assertEqual(receipt["screened_input_sha256"], digest)
            self.assertEqual(receipt["sealed_counts"], counts)
            self.assertEqual(receipt["retained_by_source"]["catalog"], 20)
            self.assertEqual(receipt["query_groups"], 25)
            self.assertEqual(receipt["passages"], 32)
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertNotIn("sealed_counts", payload)
            for key in ("negative_groups_by_type", "negatives_by_type"):
                self.assertEqual(
                    list(payload[key]),
                    ["public_hybrid", "topical", "year_conflict"],
                )


class PublicMiningTests(unittest.TestCase):
    def test_guards_reject_aliases_near_copies_and_tag_queries(self):
        positive = group(1, "wikidata")
        positive["document"].update(
            title="", text="河流監測 | River monitoring"
        )
        alternate = group(2, "wikidata")["document"]
        alternate.update(title="", text="河流監測 | River surveillance")
        self.assertFalse(eligible(positive, alternate))
        positive = group(1, "usa")
        positive["document"]["text"] = (
            "A long list of rainfall and stream measurements through the year"
        )
        alternate = {
            **group(2, "usa")["document"],
            "title": "Rainfall",
            "text": positive["document"]["text"] + ".1",
        }
        self.assertFalse(eligible(positive, alternate))
        alternate["text"] = "Seasonal salinity"
        self.assertTrue(eligible(positive, alternate))
        self.assertFalse(
            eligible({**positive, "query_kind": "tags"}, alternate)
        )

    def test_public_mining_uses_both_ranks_and_candidates_from_same_source(
        self,
    ):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy is optional")
        self.assertEqual(
            hybrid_ranks(Counter({0: 5, 1: 3}), np.array([0.2, 0.5, 0.9])), [1]
        )
        left, right = group(1, "usa"), group(2, "usa")
        left["query"] = "river tide"
        left["document"].update(
            title="River tide", text="river tide hourly measurements"
        )
        right["query"] = "river fish"
        right["document"].update(
            title="River fish", text="river fish seasonal population"
        )
        external = deepcopy(right)
        external["source"] = external["document"]["source"] = "squad"
        external["query"] = "river population"
        vectors = {
            left["document"]["text"]: [1, 0],
            right["document"]["text"]: [0, 1],
        }
        with patch("reranker.public_mining.product_window"):
            rows = mine_public(
                [left, right, external],
                lambda texts: np.array(
                    [vectors.get(text, [0.6, 0.8]) for text in texts]
                ),
            )
        self.assertEqual(
            rows[0]["negatives"],
            [{**right["document"], "negative_type": "public_hybrid"}],
        )
        self.assertEqual(rows[2]["negatives"], [])
