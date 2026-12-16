"""Verify the shared public catalog selection policy."""

import tempfile
import unittest
from collections import Counter
from pathlib import Path

from embedding.artifacts import write_jsonl
from reranker.sources import catalog_documents


class SourceTests(unittest.TestCase):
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
        self.assertEqual(entry["dataset_id"], rows[0]["dataset_id"])
        self.assertEqual(licence, "Taiwan OGL 1.0")
        self.assertEqual(
            counts,
            {
                "snapshot_records": 4,
                "public_active_records": 3,
                "explicit_licence_records": 2,
                "approved_publisher_records": 1,
            },
        )
