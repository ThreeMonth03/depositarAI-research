import bz2
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from embedding.artifacts import private_file, settings, write_jsonl
from embedding.catalog import newest
from embedding.dedup import Lexical, fields, main, newest_mirrors, questions
from embedding.mine import BM25, aliases, eligible
from embedding.sources import (
    european_text,
    jqara_rows,
    licensed_usa,
    ntcir,
    ntcir_licensed,
    portal,
    row,
)


class ArmBTests(unittest.TestCase):
    def test_numeric_ids_of_a_source_become_strings(self):
        passages = [
            {
                "q_id": "q",
                "question": "雨?",
                "answers": ["雨"],
                "passage_row_id": key,
                "title": f"title {key}",
                "text": "雨が降る",
                "label": 1,
            }
            for key in (10, 11)
        ]
        first, second = jqara_rows(passages)
        self.assertEqual(first["known"], ["10", "11"])
        self.assertEqual(first["known"], second["known"])
        self.assertEqual(second["document"]["id"], "11")

    def test_portal_uses_full_record_and_scope_conflict(self):
        args = (
            "en",
            "1",
            "Bird Count 2025",
            "Seasonal survey",
            "Public Agency",
        )
        title, tags = portal(*args, tags=["Reserve"], temporal="2025")
        self.assertEqual(title["query"], args[2])
        self.assertEqual(tags["query"], "Reserve | Public Agency")
        self.assertIn("title: Bird Count 2025", title["document"]["text"])
        self.assertIn(
            "description: Seasonal survey", title["document"]["text"]
        )
        (other, _) = portal(
            "en", "2", "Bird Count 1998", "Winter census", args[4]
        )
        title["source"] = other["source"] = "fixture"
        self.assertTrue(eligible(title, other))
        (mirror, _) = portal("en", "3", "Bird Count 2024", args[3], args[4])
        mirror["source"] = "fixture"
        self.assertFalse(eligible(title, mirror))
        other["document"]["family"] = title["document"]["family"]
        self.assertFalse(eligible(title, other))
        self.assertTrue(
            licensed_usa("https://creativecommons.org/publicdomain/zero/1.0/")
        )
        self.assertFalse(licensed_usa("https://example.test/CC0"))

    def test_eu_checks_declared_and_written_language(self):
        record = {
            "title": {"de": "Vögel"},
            "description": {"de": "Vögel der Stadt."},
            "language": [{"id": "de"}],
            "translation_meta": {
                "details": {"de": {"machine_translated": False}}
            },
        }
        self.assertIsNone(european_text(record, "de", lambda _: "en"))
        self.assertIsNotNone(european_text(record, "de", lambda _: "de"))
        self.assertIsNone(
            european_text(
                record,
                "de",
                lambda text: (
                    "en" if text == "Vögel Vögel der Stadt." else "de"
                ),
            )
        )
        record["language"][0]["id"] = "en"
        self.assertIsNone(european_text(record, "de", lambda _: "de"))
        del record["language"]
        self.assertIsNone(european_text(record, "de", lambda _: "de"))

    def test_ntcir_requires_exact_record_licence(self):
        url = "https://creativecommons.org/publicdomain/zero/1.0/"
        doc = {"attribution": url, "data_fields": {}}
        self.assertFalse(ntcir_licensed(doc, "en"))
        doc["data_fields"]["License"] = "https://example.test/" + url
        self.assertFalse(ntcir_licensed(doc, "en"))
        doc["data_fields"]["License"] = url
        self.assertTrue(ntcir_licensed(doc, "en"))

    def test_ntcir_keeps_licensed_highly_relevant_english_records(self):
        def record(key, licence):
            return {
                "id": key,
                "title": f"Title {key}",
                "description": "Counts",
                "attribution": "Agency",
                "data_fields": {"License": licence},
                "data": [],
            }

        free = "https://creativecommons.org/publicdomain/zero/1.0/"
        records = [
            record("open", free),
            record("closed", "All rights reserved"),
            record("partly", free),
            record("wrong", free),
        ]
        # The reader takes the first match, so "open" comes last.
        grades = {"wrong": "L0", "partly": "L1", "closed": "L2", "open": "L2"}
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for code in "ej":
                stem = Path(directory) / f"ntcir-{code}-"
                files = {
                    "collection.jsonl.bz2": bz2.compress(
                        "\n".join(map(json.dumps, records)).encode()
                    ),
                    "qrels.txt": "\n".join(
                        f"q1 {key} {grade}" for key, grade in grades.items()
                    ).encode(),
                    "topics.tsv": b"q1\tbird counts",
                }
                for name, content in files.items():
                    paths.append(Path(f"{stem}{name}"))
                    paths[-1].write_bytes(content)
            (pair,) = ntcir(paths)
        self.assertEqual(pair["query"], "bird counts")
        self.assertEqual(pair["document"]["id"], "open")
        self.assertEqual(set(pair["known"]), {"open", "closed", "partly"})

    def test_negative_must_be_a_different_unjudged_family(self):
        anchor = row(
            "en",
            "Bird Count",
            "1",
            "",
            "Birds",
            family="birds",
            known=["2"],
        )
        anchor["source"] = "portal"
        for key, family, source in (
            ("2", "unrelated", "portal"),
            ("3", "birds", "portal"),
            ("3", "unrelated", "mirror"),
        ):
            candidate = row("en", "Trees", key, "", "Elm", family=family)
            candidate["source"] = source
            self.assertFalse(eligible(anchor, candidate))
        candidate["source"] = "portal"
        self.assertTrue(eligible(anchor, candidate))
        excluded = row("en", "Tree search", "2", "Elm", "Different text")
        self.assertFalse(eligible(anchor, candidate, {"2": aliases(excluded)}))
        candidate["document"]["family"] = "2"
        self.assertFalse(eligible(anchor, candidate))

    def test_bm25_ranks_source_text(self):
        index = BM25(["urban salamanders", "recycling calendars"])
        self.assertEqual(index.scores("salamanders").most_common(1)[0][0], 0)

    def test_newest_public_catalog_and_lexical_similarity(self):
        old = {
            "dataset_id": "1",
            "title": "Old",
            "notes": "",
            "state": "active",
            "visibility": "public",
            "metadata_created": "2020-01-01",
        }
        newest_public = dict(
            old,
            dataset_id="2",
            title="Upland Bird Counts",
            metadata_created="2025-01-01T00:00:00Z",
        )
        private = dict(
            newest_public,
            dataset_id="3",
            title="Private",
            visibility="private",
            metadata_created="2026-01-01",
        )
        ((key, title, _),) = newest([private, old, newest_public], 1)
        self.assertEqual(key, "2")
        self.assertTrue(Lexical([title], 0.76).matches("Upland bird counts!"))

    def test_snapshot_rejects_pairs_with_mirrored_negatives(self):
        older = {
            "dataset_id": "old",
            "title": "Bird census",
            "notes": "Wetland counts",
            "state": "active",
            "visibility": "public",
            "metadata_created": "2020-01-01",
        }
        latest = dict(older, dataset_id="new", metadata_created="2025-01-01")
        pair = row("en", "Tree search", "trees", "Trees", "Tree index")
        safe = row("en", "Map", "old", "Maps", "Atlas")["document"]
        pairs = [
            dict(pair, negatives=[safe]),
            row("en", "Bird search", "new", "Birds", "Bird index"),
        ]
        for key, title, body in (
            ("new", "Ponds", "Pond index"),
            ("ponds", "Bird census", "Pond index"),
            ("ponds", "Ponds", "Wetland counts"),
        ):
            negative = row("en", "Pond search", key, title, body)["document"]
            pairs.append(dict(pair, negatives=[safe, negative]))
        counts = {}
        conf = dict(settings(), holdout_size=1)
        with tempfile.TemporaryDirectory() as tmp:
            snapshot = Path(tmp) / "catalog.jsonl"
            write_jsonl(snapshot, [older, latest])
            with patch(
                "embedding.dedup.overlaps",
                lambda values, refs, *_, **_options: set(values) & set(refs),
            ):
                mirrors = newest_mirrors(pairs, snapshot, counts, None, conf)
        self.assertEqual(mirrors, [False, True, True, True, True])
        self.assertEqual(counts, {"newest_datasets": 1, "newest_overlap": 4})

    def test_private_output_mode_ignores_restrictive_umask(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "output.jsonl"
            previous_umask = os.umask(0o277)
            try:
                write_jsonl(output, [{"fixture": True}])
            finally:
                os.umask(previous_umask)
            self.assertEqual(output.stat().st_mode & 0o777, 0o600)

    def test_private_question_contract_and_negative_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.json"
            write_jsonl(
                path,
                [
                    {
                        "split": "dev",
                        "cases": [
                            {"turns": [{"query": "Bird count"}]},
                        ],
                    }
                ],
            )
            self.assertEqual(
                questions(private_file(path), "dev"), ["Bird count"]
            )
            with self.assertRaises(ValueError):
                questions(path, "sealed")

        pair = row("en", "Bird count", "1", "Birds", "Bird text")
        pair["negatives"] = [
            row("en", "Trees", "2", "Trees", "Tree text")["document"]
        ]
        self.assertIn("Tree text", fields(pair))

    def test_invalid_question_shapes_have_fixed_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "questions.json"
            for value in (
                "Fixture question",
                {"Fixture question": []},
                [12],
                [[]],
                {"cases": "Fixture question"},
                {"cases": [{"turns": "bad"}]},
                {"cases": [{"turns": [{"query": {"text": "bad"}}]}]},
            ):
                with self.subTest(value=value):
                    write_jsonl(path, [value])
                    with self.assertRaisesRegex(
                        ValueError, "^Invalid questions file\\.$"
                    ):
                        questions(path)
            path.write_text('["Fixture question"', encoding="utf-8")
            with self.assertRaises(ValueError) as error:
                questions(path)
            self.assertIs(type(error.exception), ValueError)
            self.assertIsNone(error.exception.__context__)

    def test_counts_only_filter_checks_titles_and_complete_documents(self):
        (positive, _) = portal(
            "en",
            "1",
            "Bird survey",
            "Wetlands",
            "Agency",
            tags=["Sky index", "Feather inventory"],
        )
        keep = row("en", "Map search", "2", "Maps", "Regional atlas")
        self.assertEqual(
            set(fields(positive)),
            {
                "Bird survey",
                "Wetlands",
                "Sky index",
                "Feather inventory",
                positive["document"]["text"],
            },
        )

        def lexical_only(texts, refs, _encoder, threshold, _semantic):
            lexical = Lexical(refs, threshold)
            return {text for text in texts if lexical.matches(text)}

        with tempfile.TemporaryDirectory() as tmp:
            pairs, refs, output = (Path(tmp) / name for name in "pqr")
            write_jsonl(pairs, [positive, keep])
            write_jsonl(refs, [["Feather inventory"]])
            argv = [
                "dedup",
                "--pairs",
                str(pairs),
                "--questions",
                str(refs),
                "--cpu-model",
                tmp,
                "--output",
                str(output),
            ]
            stdout, stderr = io.StringIO(), io.StringIO()
            with (
                patch("sys.argv", argv),
                patch("embedding.dedup.os.nice"),
                patch("embedding.dedup.os.sched_setaffinity"),
                patch("embedding.dedup.product_window"),
                patch("embedding.dedup.cpu_encoder"),
                patch("embedding.dedup.overlaps", lexical_only),
                redirect_stdout(stdout),
                redirect_stderr(stderr),
            ):
                self.assertEqual(main(), 0)
            self.assertEqual(stderr.getvalue(), "")
            self.assertEqual(
                json.loads(stdout.getvalue()),
                {
                    "input_pairs": 2,
                    "questions": 1,
                    "development_or_heldout_overlap": 1,
                    "retained_pairs": 1,
                },
            )
            self.assertEqual(
                json.loads(private_file(output).read_text()), keep
            )

    def test_cli_never_echoes_bad_arguments(self):
        with patch("sys.argv", ["Fixture question", "Extra fixture text"]):
            stderr = io.StringIO()
            with redirect_stderr(stderr), self.assertRaises(SystemExit) as err:
                main()
            self.assertEqual(err.exception.code, 2)
            self.assertEqual(
                stderr.getvalue(), "Invalid overlap check arguments.\n"
            )

    def test_cli_never_echoes_runtime_errors(self):
        argv = ["dedup", "--pairs=p", "--questions=q", "--cpu-model=m"]
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            patch("sys.argv", argv),
            patch(
                "embedding.dedup.run", side_effect=ValueError("Private text")
            ),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            self.assertEqual(main(), 2)
        self.assertEqual(stdout.getvalue(), "")
        self.assertEqual(stderr.getvalue(), "Private overlap check failed.\n")
