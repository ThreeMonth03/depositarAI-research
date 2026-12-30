"""Run the lists for the reranker with invented records and a fake teacher."""

import json
import math
import os
import tempfile
import threading
import unittest
from collections import Counter
from contextlib import contextmanager, redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

from embedding.artifacts import jsonl, sha256, write_jsonl
from reranker import model
from reranker.lists import (
    compare,
    fit,
    gate,
    grade,
    loss,
    pool,
    queries,
    rank,
    screen,
    search,
    teacher,
)
from reranker.lists.grade import FIELDS
from reranker.lists.settings import GATE, QUERIES, SEARCH, SPLITS, TEACHER
from reranker.settings import FIT, MODEL

SUBJECTS = dict(
    zip(
        "濕地 蕨類 茶園 溪流 地震 風速 米倉 古道 漁港 水庫 森林 蝴蝶".split(),
        "wetland fern tea stream quake wind rice trail harbor dam forest "
        "butterfly".split(),
        strict=True,
    )
)
SOURCES = {"taiwan": 6, "datacite": 4, "datagov": 2}
BASE = MODEL["files"]["model.safetensors"]


@contextmanager
def no_tables():
    """Replace what reads data files. The installed product lacks them."""
    with (
        patch("search.catalog.regions.infer_regions", return_value=[]),
        patch("search.catalog.regions.infer_county", return_value=None),
        patch("search.catalog.spatial.region_codes", return_value=[]),
        patch("search.operations.catalog.chunks.split", lambda text: [text]),
    ):
        yield


def record(source, zh, en):
    if source == "taiwan":
        return {
            "id": en,
            "name": en,
            "title": f"{zh}調查成果清冊",
            "notes": f"本調查於民國109年在各地記錄{zh}的分布與數量變化情形,並"
            f"整理每一個測站所觀察到的{zh}類別與出現的月份。詳見 "
            f"https://example.org/a 與「{zh}調查:成果清冊」。",
            "publisher": f"{zh}管理處",
            "license": "OGDL",
            "tags": ["生態"],
            "files": [
                {
                    "name": "",
                    "format": "CSV",
                    "description": "測站、類別 數量",
                },
                {"name": "", "format": "XML", "description": ""},
            ],
        }
    return {
        "id": f"10.1234/{en}",
        "name": en,
        "title": f"Archive of {en} files",
        "notes": f"We counted every {en} in the northern valley during the "
        "summer of 2015 and noted the height, the colour and the state of "
        f"each. The aim was to see how each {en} changes with the weather "
        "and with the use of the land around it.",
        "publisher": f"Office of the {en}",
        "license": "CC0-1.0",
        "tags": [en],
        "files": [{"name": "", "format": "CSV", "description": ""}],
    }


def public_records():
    words = iter(SUBJECTS.items())
    return {
        source: [record(source, *next(words)) for _ in range(count)]
        for source, count in SOURCES.items()
    }


def reply_to(system, payload):
    """Answer like a teacher that only looks for the subject."""
    if "topic" in payload:
        wanted = set(search.words(payload["topic"]))
        shared = wanted & set(search.words(payload["record"]))
        return {"grade": min(len(shared), 2)}
    if "query" in payload:
        return dict.fromkeys(queries.CHECKS, True)
    text = payload["description"]
    zh, en = next(
        pair for pair in SUBJECTS.items() if any(word in text for word in pair)
    )
    forms = [f"{zh}受氣候影響", f"{en} and rain"]
    evidence = [zh, en]
    if en in text:
        forms.reverse()
        evidence.reverse()
    count = 2 if "exactly two conditions" in system else 1
    return {
        "conditions": [{"evidence": evidence[0], "words": "x"}] * count,
        "query": forms[0],
        "translation": forms[1],
    }


class Ollama(BaseHTTPRequestHandler):
    """Speak the two calls of Ollama that the teacher uses."""

    def do_GET(self):
        model = {"name": TEACHER["model"], "digest": TEACHER["digest"]}
        self.answer({"models": [model]})

    def do_POST(self):
        size = int(self.headers["Content-Length"])
        body = json.loads(self.rfile.read(size))
        self.server.bodies.append(body)
        system, user = (message["content"] for message in body["messages"])
        reply = reply_to(system, json.loads(user))
        self.answer(
            {
                "message": {"content": json.dumps(reply)},
                "done": True,
                "done_reason": "stop",
            }
        )

    def answer(self, value):
        text = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(text)))
        self.end_headers()
        self.wfile.write(text)

    def log_message(self, *_):
        """Keep the output of the tests clean."""


def make_pool(folder):
    counts, texts, rows = Counter(), [], []
    with no_tables():
        for source, records in public_records().items():
            for row, parts in pool.collect(source, records, (), (), counts):
                rows.append(row)
                texts += parts
    write_jsonl(folder / "pool.jsonl", rows)
    return rows, texts, counts


class Letters:
    """Make a token of each character, and two of each star."""

    def __call__(self, text, **_):
        places = [
            (place, place + 1)
            for place, letter in enumerate(text)
            for _ in range(1 + (letter == "*"))
        ]
        return {"offset_mapping": places}


def vectors(texts):
    """Give each text one direction for each subject that it names."""
    names = list(SUBJECTS.items())
    found = np.asarray(
        [[float(zh in t or en in t) for zh, en in names] for t in texts]
    )
    return found + 1e-3


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name).resolve()
        self.server = HTTPServer(("localhost", 0), Ollama)
        self.server.bodies = []
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        address = f"http://localhost:{self.server.server_port}/"
        for changed in (
            patch.dict(os.environ, {"ANSWER_ADDRESS": address}),
            patch.dict(QUERIES, {"accepted": SOURCES}),
            # The queries of the fake teacher share half of their words.
            patch.dict(SPLITS, {"every": 3, "lists": 1, "alike": 0.9}),
            patch.dict(SEARCH, {"size": 5}),
        ):
            changed.start()
            self.addCleanup(changed.stop)

    def run_program(self, module, *arguments):
        """Run a program as the command line does, and return its output."""
        output = StringIO()
        command = ["program", *map(str, arguments)]
        with patch("sys.argv", command), redirect_stdout(output):
            module.main()
        return output.getvalue()

    def run_step(self, module, *arguments):
        return self.run_program(module, self.folder, *arguments)

    def make_lists(self):
        rows, texts, _ = make_pool(self.folder)
        self.run_step(queries)
        weights, given = self.folder / "weights", self.folder / "texts.json"
        weights.touch()
        write_jsonl(given, [texts])
        np.save(self.folder / "texts.npy", vectors(texts))
        receipt = {
            "weights_sha256": sha256(weights),
            "inputs_sha256": sha256(given),
            "vectors_sha256": sha256(self.folder / "texts.npy"),
            "limit": 384,
        }
        write_jsonl(self.folder / "texts.receipt.jsonl", [receipt])
        with self.assertRaisesRegex(ValueError, "wrong vectors"):
            self.run_step(search, weights, "base", "nvidia")
        with (
            patch.dict(SEARCH, {"embedding_sha256": sha256(weights)}),
            patch("embedding.encode.load"),
            patch("embedding.encode.encode", lambda _, t, *__: vectors(t)),
            patch.object(search, "load_tokenizer", lambda _: Letters()),
        ):
            self.run_step(search, weights, "base", "nvidia")
        cleared = self.folder / "cleared.jsonl"
        write_jsonl(cleared, jsonl(self.folder / "queries.jsonl"))
        return rows, list(jsonl(self.folder / "lists.jsonl"))

    def test_every_step_goes_on_after_a_stop(self):
        make_pool(self.folder)
        self.assertIn('"requests": 12', self.run_step(queries, "--dry"))
        self.assertEqual(self.server.bodies, [])
        self.run_step(queries, "--limit", 5)
        first = list(jsonl(self.folder / "queries.jsonl"))
        self.assertEqual(len(first), 5)
        asked = len(self.server.bodies)
        with (self.folder / "drafts.jsonl").open("a") as stream:
            stream.write('{"id": "cut off')
        _, lists = self.make_lists()
        self.assertEqual(len(self.server.bodies), 24)
        self.assertEqual(asked, 10)
        self.assertEqual(
            [row["id"] for row in lists[:5]], [r["id"] for r in first]
        )
        self.server.bodies.clear()
        self.run_step(grade, "--limit", 2)
        done = sum(len(row["candidates"]) for row in lists[:2])
        self.assertEqual(len(self.server.bodies), done)
        state = json.loads(self.run_step(grade, "--dry"))
        pairs = sum(len(row["candidates"]) for row in lists)
        self.assertEqual(
            (state["pairs"], state["left"]), (pairs, pairs - done)
        )
        self.assertEqual(state["complete lists"], 2)
        self.run_step(grade)
        self.assertEqual(len(self.server.bodies), pairs)

    def test_lists_have_all_sources_splits_and_languages(self):
        rows, lists = self.make_lists()
        self.assertEqual(
            Counter((row["language"], row["split"]) for row in lists),
            {
                (x, y): n
                for x in ("zh", "en")
                for y, n in (("test", 1), ("choose", 1), ("train", 4))
            },
        )
        passages = {row["id"]: row["passage"] for row in rows}
        owners = {row["id"]: search.owner(row) for row in rows}
        held = {owners[row["id"]] for row in lists if row["split"] != "train"}
        self.assertEqual(len(held), 4)
        shorter = 0
        for row in lists:
            found = {owners[item["id"]] for item in row["candidates"]}
            if row["split"] == "train":
                self.assertFalse(found & held)
                shorter += len(found) < 5
            else:
                self.assertEqual(len(row["candidates"]), 5)
            self.assertEqual(row["source_place"], 1)
            for item in row["candidates"]:
                self.assertEqual(item["passage"], passages[item["id"]])
                form = "zh" if item["id"].startswith("taiwan") else "en"
                self.assertEqual(item["topic"], row[form])
        self.assertGreater(shorter, 0)

    def test_teacher_sees_no_title_publisher_or_address(self):
        make_pool(self.folder)
        self.run_step(queries)
        written = [
            body["messages"][1]["content"]
            for body in self.server.bodies
            if "query" not in json.loads(body["messages"][1]["content"])
        ]
        self.assertEqual(len(written), 12)
        for text in written:
            for hidden in (
                "清冊",
                "管理處",
                "Archive",
                "Office",
                "example.org",
            ):
                self.assertNotIn(hidden, text)

    def test_grades_read_the_pinned_request(self):
        _, lists = self.make_lists()
        self.server.bodies.clear()
        self.run_step(grade, "--limit", 1)
        body = self.server.bodies[0]
        self.assertEqual(
            {key: body[key] for key in ("model", "think", "options")},
            {
                "model": TEACHER["model"],
                "think": False,
                "options": {
                    "num_ctx": 16384,
                    "num_predict": 1024,
                    "temperature": 0,
                    "seed": 11,
                },
            },
        )
        item = lists[0]["candidates"][0]
        self.assertEqual(
            json.loads(body["messages"][1]["content"]),
            {"topic": item["topic"], "record": item["passage"]},
        )
        with self.assertRaisesRegex(ValueError, "no reply yet"):
            grade.read_grades(lists, self.folder / "grades.jsonl")

    def test_gate_and_comparison_read_the_files_of_a_run(self):
        self.make_lists()
        self.run_step(grade)
        lists, scores = (
            self.folder / name for name in ("lists.jsonl", "scores.jsonl")
        )
        snapshot = self.folder / "nvidia"
        snapshot.mkdir()
        (snapshot / "model.safetensors").touch()
        base = {"model.safetensors": sha256(snapshot / "model.safetensors")}
        turned = {"side_effect": lambda _, __, pairs: list(range(len(pairs)))}
        with (
            patch.object(rank, "load", return_value=(None, None)),
            patch("reranker.model.predict", **turned) as predict,
        ):
            for _ in range(2):
                self.run_program(rank, lists, snapshot, scores)
            self.assertEqual(predict.call_count, 12)
            (snapshot / "model.safetensors").write_text("another")
            with self.assertRaisesRegex(ValueError, "another model"):
                self.run_program(rank, lists, snapshot, scores)
        with self.assertRaisesRegex(ValueError, "another model"):
            self.run_program(gate, "check", self.folder)
        limits = {"changed_lists": 4, "judged": 8, "decided": 2}
        with (
            patch.dict(GATE, limits),
            patch.object(
                gate.read_scores,
                "__defaults__",
                (base["model.safetensors"],),
            ),
        ):
            self.run_program(gate, "check", self.folder)
            checked = json.loads((self.folder / "check.json").read_text())
            self.assertTrue(checked["passed"])
            self.run_program(gate, "draw", self.folder)
            for judge in gate.JUDGES:
                place = self.folder / "judges" / judge
                verdicts = [
                    {"item": row["item"], "verdict": "same"}
                    for row in jsonl(place / "items.jsonl")
                ]
                write_jsonl(place / "verdicts.jsonl", verdicts)
            self.run_program(gate, "count", self.folder)
            judged = json.loads((self.folder / "judged.json").read_text())
            self.assertEqual(len(judged["files"]), 9)
            for name in judged["files"]:
                path = self.folder / name
                text = path.read_text()
                path.write_text(text + " ")
                with self.assertRaisesRegex(ValueError, "changed since"):
                    gate.unchanged(self.folder, "judged.json")
                if "verdicts" not in name and "drawn" not in name:
                    with self.assertRaisesRegex(ValueError, "changed since"):
                        self.run_program(gate, "count", self.folder)
                path.write_text(text)
            gate.unchanged(self.folder, "judged.json")
            checked["files"]["cleared.jsonl"] = "another"
            (self.folder / "check.json").write_text(json.dumps(checked))
            with self.assertRaisesRegex(ValueError, "changed since"):
                self.run_program(gate, "draw", self.folder)
            result = json.loads(self.run_step(compare, "test", scores))
        self.assertEqual((judged["pairs"], judged["decided"]), (8, 0))
        self.assertFalse(judged["passed"])
        self.assertEqual(result["gain in nDCG@10"], 0)

    def test_public_test_waits_for_the_choice(self):
        _, rows = self.make_lists()
        run = self.folder / "step-000006.pt"

        def save(**changes):
            state = {"adapter": {}, "losses": [1], "stopped": None}
            fit.save(run, {"run": {"lists": 1}, **state, **changes})
            run.chmod(0o600)
            choice.write_text(json.dumps({"checkpoint_sha256": sha256(run)}))

        output, choice = self.folder / "new.jsonl", self.folder / "choice.json"
        given = (self.folder / "lists.jsonl", "nvidia", output)
        with (
            patch.object(rank, "load", return_value=(None, None)),
            patch("reranker.model.predict", return_value=[0.0] * 5),
        ):
            command = (rank, *given, "--checkpoint", run, "--split")
            for bad in ({"stopped": "the loss explodes"}, {"losses": []}):
                save(**bad)
                with self.assertRaisesRegex(ValueError, "hasn't finished"):
                    self.run_program(*command, "test")
            self.assertFalse(output.exists())
            save()
            choice.unlink()
            self.run_program(*command, "choose")
            with self.assertRaises(FileNotFoundError):
                self.run_program(*command, "test")
            choice.write_text('{"checkpoint_sha256": "another"}')
            with self.assertRaisesRegex(ValueError, "another run"):
                self.run_program(*command, "test")
            choice.write_text(json.dumps({"checkpoint_sha256": sha256(run)}))
            self.run_program(*command, "test")
        seen = {row["id"] for row in jsonl(output)}
        splits = {row["split"] for row in rows if row["id"] in seen}
        self.assertEqual(splits, {"choose", "test"})

    def test_changed_text_needs_new_scores(self):
        _, rows = self.make_lists()
        path = self.folder / "scores.jsonl"
        scores = [[1.0] * len(row["candidates"]) for row in rows]
        given = [
            {"model": BASE, "pairs": rank.digest(row), "scores": values}
            for row, values in zip(rows, scores, strict=True)
        ]
        write_jsonl(path, given)
        self.assertEqual(gate.read_scores(rows, path), scores)
        for changed in (
            patch.object(model, "DIGITS", 5),
            patch.dict(MODEL, {"tokens": 256}),
        ):
            with changed, self.assertRaisesRegex(ValueError, "version"):
                gate.read_scores(rows, path)
        for bad in ([1.0], [*scores[0][1:], math.nan]):
            write_jsonl(path, [{**given[0], "scores": bad}, *given[1:]])
            with self.assertRaisesRegex(ValueError, "one finite score"):
                gate.read_scores(rows, path)
        write_jsonl(path, given)
        rows[0]["candidates"][0]["topic"] += "?"
        with self.assertRaisesRegex(ValueError, "other lists"):
            gate.read_scores(rows, path)
        given[0]["model"] = "a trained one"
        write_jsonl(path, given)
        for model_ in (BASE, None):
            with self.assertRaisesRegex(ValueError, "another model"):
                gate.read_scores(rows, path, model_)

    def test_list_with_too_few_records_stops_the_search(self):
        with (
            patch.dict(SEARCH, {"size": 13}),
            self.assertRaisesRegex(ValueError, "too few"),
        ):
            self.make_lists()

    def test_pool_program_writes_the_input_of_the_encoder(self):
        root = self.folder / "root"
        root.mkdir()
        (root / "dropped.txt").write_text("taiwan/wetland\n")
        with (
            no_tables(),
            patch.object(pool.candidates, "excluded", return_value=((), ())),
            patch.object(pool, "pinned", lambda root, name: root / name),
            patch.object(
                pool, "read", lambda _, source, __: public_records()[source]
            ),
        ):
            output = self.run_program(pool, root, self.folder)
        self.assertIn('["taiwan", "dropped from B-v5", 1]', output)
        (texts,) = jsonl(self.folder / "texts.json")
        rows = list(jsonl(self.folder / "pool.jsonl"))
        self.assertEqual(len(rows), 11)
        self.assertEqual(len(texts), sum(row["chunks"] for row in rows))

    def test_silent_teacher_ends_the_program(self):
        client = teacher.Teacher()
        with (
            patch.object(Ollama, "do_POST", lambda self: self.send_error(500)),
            patch.object(teacher, "PAUSES", (0, 0, None)),
            self.assertRaisesRegex(SystemExit, "same command again"),
        ):
            client.ask(teacher.request("", {}, {}, 1))

    def test_a_reply_that_was_cut_off_is_asked_again(self):
        cut = (
            {"error": "model runner has unexpectedly stopped"},
            {"message": {"content": ""}, "done": False},
            {"message": {}, "done": True, "done_reason": "load"},
        )
        real = Ollama.do_POST

        def post(handler):
            count = next(turns)
            if count < len(cut):
                handler.answer(cut[count])
            elif count == len(cut):
                handler.send_response(200)
                handler.send_header("Content-Length", "99")
                handler.end_headers()
                handler.wfile.write(b'{"message": ')
            else:
                real(handler)

        turns = iter(range(9))
        asked = teacher.request("", {"topic": "", "record": ""}, FIELDS, 1)
        with (
            patch.object(Ollama, "do_POST", post),
            patch.object(teacher, "PAUSES", (0, 0, 0, 0, None)),
        ):
            value, _ = teacher.Teacher().ask(asked)
        self.assertEqual(value, {"grade": 0})

    def test_only_one_program_writes(self):
        path = self.folder / "grades.jsonl"
        path.write_text('{"a": 1}\n{"a": ')
        self.assertEqual(teacher.saved(path), [{"a": 1}])
        self.assertTrue(path.read_text().endswith('{"a": '))
        with teacher.log(path, lambda: (0, 1)) as log:
            log({"a": 2})
            with (
                self.assertRaises(BlockingIOError),
                teacher.log(path, lambda: (0, 1)),
            ):
                pass
        self.assertEqual(teacher.saved(path), [{"a": 1}, {"a": 2}])

    def test_unfinished_replies_have_no_value(self):
        reply = {"done": True, "done_reason": "stop"}
        for text, expected in (
            ('{"a": 1}', {"a": 1}),
            ('{"b": 1}', None),
            ("[1]", None),
            ('{"a": ', None),
            ('{"a": "\\ud83d"}', None),
        ):
            given = {**reply, "message": {"content": text}}
            self.assertEqual(teacher.read(given, {"a"}), expected)
        cut = {**reply, "done_reason": "length"}
        self.assertIsNone(teacher.read(cut, {"a"}))

    def test_another_model_is_refused(self):
        with (
            patch.dict(TEACHER, {"digest": "other"}),
            patch.object(
                Ollama,
                "do_GET",
                lambda self: self.answer(
                    {"models": [{"name": TEACHER["model"], "digest": "new"}]}
                ),
            ),
            self.assertRaisesRegex(ValueError, "pinned teacher"),
        ):
            teacher.Teacher()


class RuleTests(unittest.TestCase):
    def setUp(self):
        with no_tables():
            self.record, _ = pool.entry(
                "taiwan", record("taiwan", "濕地", "wetland")
            )
        self.reply = {
            "conditions": [{"evidence": "濕地的分布", "words": "濕地"}],
            "query": "潮間帶生物怎麼分布",
            "translation": "spread of life in tidal flats",
        }

    def refused(self, style="need", **changes):
        return queries.refusal(self.record, self.reply | changes, style)

    def test_bad_replies(self):
        self.assertIsNone(self.refused())
        for expected, changes in {
            "copies the title": {"query": "濕地調查成果"},
            "number not in the record": {"query": "潮間帶生物 2021 年分布"},
            "wrong language": {"translation": "潮間帶生物"},
            "talks about the record": {"query": "這份資料有哪些生物"},
            "evidence not in the record": {
                "conditions": [{"evidence": "海草床", "words": "x"}]
            },
            "wrong number of conditions": {"conditions": []},
            "skipped by the teacher": {"conditions": [], "query": ""},
        }.items():
            with self.subTest(expected):
                self.assertEqual(self.refused(**changes), expected)
        self.assertEqual(
            self.refused("question"), "wrong number of conditions"
        )
        self.assertEqual(
            queries.refusal(self.record, None, "need"), "unreadable reply"
        )

    def test_roc_year_counts_as_the_same_year(self):
        self.assertIsNone(self.refused(query="潮間帶生物 2020 年分布"))

    def test_same_need_is_accepted_once(self):
        accepted = queries.Accepted()
        checked = dict.fromkeys(queries.CHECKS, True)
        draft = {"style": "need", "reply": self.reply, "check": checked}
        accepted.add(self.record, draft)
        accepted.add(self.record, draft)
        accepted.add(self.record, {**draft, "check": {"supported": "false"}})
        self.assertEqual(len(accepted.rows), 1)
        self.assertFalse(accepted.wants({**self.record, "family": "other"}))
        self.assertTrue(
            accepted.wants({**self.record, "family": "x", "notes": "y"})
        )
        self.assertEqual(
            [row["reason"] for row in accepted.refused],
            ["asks for the same as another", "check failed: supported"],
        )

    def test_no_publisher_is_in_two_parts(self):
        rows = [
            {
                "id": str(number),
                "language": "zh",
                "source": "taiwan",
                "publisher": f"p{number // size}{size}",
            }
            for size, count in ((1, 200), (3, 90), (9, 90))
            for number in range(count)
        ]
        found = queries.divide(rows)
        self.assertEqual(
            Counter(row["split"] for row in found),
            {"train": 320, "test": 30, "choose": 30},
        )
        parts = {(row["publisher"], row["split"]) for row in found}
        self.assertEqual(len(parts), 240)
        large = {row["split"] for row in found if row["publisher"][-1] == "9"}
        self.assertEqual(large, {"train"})

    def test_same_subject_is_found_in_other_order_and_language(self):
        rows = [
            {"id": str(number), "split": split, "zh": zh, "en": en}
            for number, (split, zh, en) in enumerate(
                (
                    ("test", "河川深度", "river depth"),
                    (
                        "train",
                        "水深資料",
                        "I want to find the depth of rivers",
                    ),
                    ("train", "我想查詢河川深度", "how deep the water is"),
                    ("train", "溪水有多深", "how deep the water is"),
                    ("choose", "茶園面積", "area of tea gardens"),
                    ("train", "米倉", "rice stores"),
                )
            )
        ]
        # The fourth means the same in other words. Nothing here sees that.
        self.assertEqual(queries.repeats(rows), {"1", "2"})

    def test_passage_has_the_columns_of_a_csv_file(self):
        self.assertEqual(
            self.record["passage"].splitlines()[:5],
            [
                "Title: 濕地調查成果清冊",
                "Resource:  (CSV)",
                "CSV columns: 測站, 類別, 數量",
                "Formats: CSV, XML",
                "Tags: 生態",
            ],
        )

    def test_pool_leaves_out_long_series_and_copies(self):
        rows = [record("taiwan", "濕地", str(n)) for n in range(9)]
        for number, row in enumerate(rows):
            row["title"] += str(number // 2)
        counts = Counter()
        with no_tables():
            kept = list(pool.collect("taiwan", rows, (), {"taiwan/8"}, counts))
        self.assertEqual(len(kept), 4)
        self.assertEqual(counts["taiwan", "same passage"], 4)
        self.assertEqual(counts["taiwan", "dropped from B-v5"], 1)


class SearchTests(unittest.TestCase):
    def test_words(self):
        self.assertEqual(
            list(
                search.words("The Studies of 濕地植物 and classes, bus 2020")
            ),
            ["study", "濕地", "地植", "植物", "classe", "bus", "2020"],
        )

    def test_best_of_each_ranking_stays(self):
        with patch.dict(SEARCH, {"size": 3}):
            found = search.fuse([[1, 2, 3, 4], [2, 3, 4, 1], [9, 2, 3, 4]])
        self.assertEqual(found, [2, 1, 9])

    def test_only_records_in_the_language_of_the_query_are_found(self):
        records = [
            {
                "language": language,
                "chunks": 1,
                "title": title,
                "important": "map",
                "content": "text",
            }
            for language, title in (
                ("zh", "city budget 市府預算"),
                ("en", "city budget"),
                ("en", "wetland"),
            )
        ]
        found = search.Search(records, np.ones((3, 1)))
        texts, given = ["city budget"], np.ones((1, 1))
        self.assertEqual(found.find("zh", texts, given), [0])
        self.assertEqual(found.find("en", texts, given), [1, 2])


class ModelTests(unittest.TestCase):
    def test_passage_ends_where_the_model_stops_reading(self):
        head = len(MODEL["prompt"].format(query="tea", passage=""))
        for passage, seen in (
            ("abcd", "abcd"),
            ("abcde", "abcd"),
            ("ab*d", "ab*"),
            ("abc*", "abc"),
            ("", ""),
        ):
            with patch.dict(MODEL, {"tokens": head + 4}):
                found = model.visible(Letters(), "tea", passage)
            self.assertEqual(found, seen)

    def test_passage_without_room_is_refused(self):
        head = len(MODEL["prompt"].format(query="tea", passage=""))
        for limit in (head - 1, head):
            with (
                patch.dict(MODEL, {"tokens": limit}),
                self.assertRaisesRegex(ValueError, "no part"),
            ):
                model.visible(Letters(), "tea", "abc")
        # Offsets that point behind the text never make it shorter.
        places = {"offset_mapping": [(head + 3, head + 3)] * 2}
        with (
            patch.dict(MODEL, {"tokens": 1}),
            self.assertRaisesRegex(ValueError, "no part"),
        ):
            model.visible(lambda *_, **__: places, "tea", "abc")

    def test_scores_are_those_of_the_product(self):
        import torch

        given = torch.tensor([1.00001, 1.00002, -2.5])
        with patch.object(model, "logits", return_value=given):
            scores = model.predict(None, None, [("q", "p")] * 3)
        self.assertEqual(scores, [1.0, 1.0, -2.5])
        # Of two equal scores, the first record stays first.
        self.assertAlmostEqual(loss.ndcg([0, 1, 0], scores), 1 / np.log2(3))


class LossTests(unittest.TestCase):
    def test_weights_are_changes_of_ndcg(self):
        grades, scores = [0, 2, 1, None, 0], [5.0, 4.0, 3.0, 2.0, 1.0]
        better, worse, weights = loss.swaps(grades, scores)
        before = loss.ndcg(grades, scores)
        for first, second, weight in zip(better, worse, weights, strict=True):
            turned = scores.copy()
            turned[first], turned[second] = scores[second], scores[first]
            after = loss.ndcg(grades, turned)
            self.assertAlmostEqual(weight, abs(after - before))
        self.assertNotIn(3, [*better, *worse])
        self.assertEqual(len(better), 5)

    def test_equal_grades_teach_nothing(self):
        self.assertEqual(len(loss.swaps([1, 1, None], [1, 2, 3])[0]), 0)
        self.assertEqual(gate.losses([1, 1], [1, 2]), (0.0, 0.0))
        self.assertIsNone(loss.ndcg([0, 0], [1, 2]))

    def test_pairs_after_the_tenth_place_weigh_nothing(self):
        grades = [0] * 11 + [1]
        scores = list(range(12, 0, -1))
        _, worse, weights = loss.swaps(grades, scores)
        self.assertEqual([w > 0 for w in weights], [w < 10 for w in worse])


class FitTests(unittest.TestCase):
    """Compare the cached gradients with those of the whole list at once."""

    def setUp(self):
        import torch

        torch.manual_seed(1)
        self.network = torch.nn.Linear(3, 1).double()
        self.inputs = torch.randn(7, 3).double()
        self.row = {
            "candidates": [
                {"topic": "q", "passage": str(n)} for n in range(7)
            ],
            "grades": [0, 2, None, 1, 0, 0, 2],
            "base": [0.5] * 7,
        }

    def logits(self, network, _, pairs):
        import torch

        places = torch.tensor([int(passage) for _, passage in pairs])
        return network(self.inputs[places]).reshape(-1)

    def test_parts_give_the_gradient_of_the_list(self):
        import torch

        with patch("reranker.model.logits", self.logits):
            value, untrained = fit.learn(self.network, None, self.row)
        weight = self.network.weight
        found = weight.grad.clone()
        self.network.zero_grad()
        scores = self.network(self.inputs).reshape(-1)
        base = torch.full((7,), 0.5).double()
        whole = fit.loss(scores, self.row["grades"], base)
        whole.backward()
        self.assertAlmostEqual(value, whole.item())
        before = gate.losses(self.row["grades"], self.row["base"])[1]
        self.assertAlmostEqual(untrained, before)
        torch.testing.assert_close(found, weight.grad)

    def test_second_pass_has_to_give_the_same_scores(self):
        passes = iter(range(100))

        def drifting(*given):
            return self.logits(*given) + 0.02 * (next(passes) > 3)

        with (
            patch("reranker.model.logits", drifting),
            self.assertRaisesRegex(ValueError, "other scores"),
        ):
            fit.learn(self.network, None, self.row)

    def test_dropout_is_refused(self):
        fit.same_network({"attention_dropout": 0.0, "hidden_size": 8})
        for name in ("attention_dropout", "resid_pdrop"):
            with self.assertRaisesRegex(ValueError, "same masks"):
                fit.same_network({name: 0.1})

    def test_loss_by_hand(self):
        import torch

        scores = torch.tensor([1.0, 0.0])
        value = fit.loss(scores, [0, 1], torch.zeros(2))
        expected = math.log1p(math.e) + 0.1 * 0.5
        self.assertAlmostEqual(value.item(), expected, places=6)
        anchor = fit.loss(scores, [1, 1], torch.zeros(2))
        self.assertAlmostEqual(anchor.item(), 0.05)

    def run_lists(self, folder, stop=None, **watch):
        """Train a tiny network with six lists, or stop it in between."""
        import torch

        torch.manual_seed(3)
        network = torch.nn.Linear(3, 1).double()
        network.gradient_checkpointing_enable = lambda **_: None
        rows = [
            {**self.row, "id": str(n), "family": str(n), "language": "zh"}
            for n in range(6)
        ]
        asked = []

        def learn(row):
            if len(asked) == stop:
                raise KeyboardInterrupt
            asked.append(row["id"])
            return fit.learn(network, None, row)

        def measure():
            return fit.measure(network, None, rows[:2])

        run = {"recipe": "pilot", "seed": 1}
        limits = {"every": 2, "recent": 2, **watch}
        with (
            patch.dict(FIT, {"warmup": 1}),
            patch.dict(fit.WATCH, limits),
            patch("reranker.model.logits", self.logits),
            patch(
                "reranker.model.adapt", lambda n: dict(n.named_parameters())
            ),
            patch("torch.cuda.get_rng_state", torch.get_rng_state),
            patch("torch.cuda.set_rng_state"),
            redirect_stdout(StringIO()) as output,
        ):
            try:
                end = fit.fit(rows, network, folder, run, learn, measure)
            except KeyboardInterrupt:
                end = None
        for path in folder.glob("*.pt"):
            path.chmod(0o600)
        points = [json.loads(line) for line in output.getvalue().splitlines()]
        return end, network.weight.detach().clone(), asked, points

    def test_run_goes_on_after_a_stop_with_the_same_result(self):
        with (
            tempfile.TemporaryDirectory() as one,
            tempfile.TemporaryDirectory() as two,
        ):
            end, whole, order, points = self.run_lists(Path(one))
            self.assertEqual((end, len(order)), ("finished", 6))
            self.assertEqual([p["step"] for p in points], [2, 4, 6])
            self.assertEqual(points[-1]["hours left"], 0)
            self.assertIn("gain in nDCG@10", points[0])
            end, _, first, _ = self.run_lists(Path(two), stop=3)
            self.assertIsNone(end)
            _, again, second, points = self.run_lists(Path(two))
            self.assertEqual(first[:2] + second, order)
            self.assertEqual([p["step"] for p in points], [4, 6])
            self.assertTrue(whole.equal(again))
            self.assertEqual(self.run_lists(Path(two))[2], [])

    def test_first_minutes_say_how_long_a_run_takes(self):
        with tempfile.TemporaryDirectory() as temporary:
            *_, points = self.run_lists(Path(temporary), first=2)
        self.assertEqual([p["step"] for p in points], [2, 2, 4, 6])
        self.assertIn("hours in all", points[0])
        with tempfile.TemporaryDirectory() as temporary:
            # The first step has the rate zero.
            with self.assertRaisesRegex(ValueError, "don't change"):
                self.run_lists(Path(temporary), first=1)
            with self.assertRaisesRegex(ValueError, "too long"):
                self.run_lists(Path(temporary), first=2, hours=0)
            self.assertEqual(list(Path(temporary).iterdir()), [])

    def test_bad_run_stops_and_stays_stopped(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            end, _, asked, points = self.run_lists(folder, loss=0)
            self.assertEqual((end, len(asked)), ("the loss explodes", 2))
            self.assertEqual(points[-1]["step"], 2)
            end, _, asked, _ = self.run_lists(folder)
            self.assertEqual((end, asked), ("the loss explodes", []))

    def test_rules_that_stop_a_run(self):
        good = [(0.5, 0.4)] * 100
        self.assertIsNone(fit.trouble(good, []))
        self.assertIsNone(fit.trouble([(9, 1)] * 99, []))
        self.assertIsNone(fit.trouble([(0.1, 0.0)] * 100, []))
        bad = [(0.7, 0.4)] * 100
        self.assertEqual(fit.trouble(bad, []), "the loss explodes")
        curve = [{"gain in nDCG@10": gain} for gain in (-0.03, 0.01, -0.03)]
        self.assertIsNone(fit.trouble(good, curve))
        curve.append({"gain in nDCG@10": -0.021})
        self.assertEqual(fit.trouble(good, curve), "the order gets worse")


def graded(number, turned):
    """Return a list where the scores do or don't follow the grades."""
    grades = [0, 0, 2, 1] if turned else [2, 1, 0, 0]
    row = {
        "id": f"r{number}",
        "language": "en" if number % 2 else "zh",
        "zh": "茶",
        "en": "tea",
        "split": "train",
        "candidates": [
            {"id": f"r{number}-{n}", "topic": "q", "passage": f"{number} {n}"}
            for n in range(4)
        ],
    }
    return row, grades, [4.0, 3.0, 2.0, 1.0]


def many(turned=lambda _: True):
    """Return 120 lists for training and two for choosing, with all parts."""
    rows = [graded(n, turned(n)) for n in range(122)]
    for row, *_ in rows[120:]:
        row["split"] = "choose"
    return rows


class GateTests(unittest.TestCase):
    def test_check(self):
        lists, grades, scores = map(list, zip(*many(), strict=True))
        self.assertTrue(gate.check(lists, grades, scores)["passed"])
        for value in (0, 2):
            equal = [*grades[:-1], [value] * 4]
            result = gate.check(lists, equal, scores)
            self.assertFalse(result["passed"])
            self.assertEqual(
                result["lists for choosing with different grades"], {"zh": 1}
            )
        same = many(lambda n: n > 1)
        result = gate.check(*map(list, zip(*same, strict=True)))
        self.assertEqual(
            result["lists with another first ten"], {"zh": 59, "en": 59}
        )
        self.assertFalse(result["passed"])
        grades = [[None, *row[1:]] for row in grades]
        self.assertFalse(gate.check(lists, grades, scores)["passed"])
        result = gate.check(lists, [[0] * 4] * len(lists), scores)
        self.assertEqual(result["lists with one grade only"], 120)
        self.assertFalse(result["passed"])

    def test_unknown_grade_is_refused(self):
        row, *_ = graded(1, True)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "grades.jsonl"
            for value in (None, 0, 2, 3, 0.5):
                asked = [grade.question(item) for item in row["candidates"]]
                write_jsonl(
                    path,
                    [{"request": q.digest, "grade": value} for q in asked],
                )
                if value in (None, 0, 2):
                    found = grade.read_grades([row], path)
                    self.assertEqual(found, [[value] * 4])
                    continue
                with self.assertRaisesRegex(ValueError, "unknown grade"):
                    grade.read_grades([row], path)

    def test_equal_scores_are_no_reversal(self):
        self.assertEqual(gate.reversals([0, 2], [1.0, 1.0]), [])
        self.assertEqual(gate.reversals([0, 2], [1.0001, 1.0]), [(1, 0)])

    def test_wrong_order_after_the_tenth_place_is_not_enough(self):
        lists, *_ = zip(*many(), strict=True)
        grades, scores = [[2] * 10 + [0, 1]] * 122, [list(range(12, 0, -1))]
        with patch.dict(GATE, {"changed_lists": 0}):
            result = gate.check(lists, grades, scores * 122)
        self.assertGreater(result["ordering loss"], 0.05)
        self.assertLess(result["weighted ordering loss"], 0.05)
        self.assertFalse(result["passed"])

    def test_teacher_has_to_beat_a_coin(self):
        self.assertEqual(gate.chance(0, 10), 1)
        self.assertEqual(gate.chance(10, 10), 1 / 1024)
        for decided, least in ((60, 39), (80, 50), (100, 61), (120, 72)):
            self.assertGreater(gate.chance(least - 1, decided), GATE["chance"])
            self.assertLessEqual(gate.chance(least, decided), GATE["chance"])

    def test_two_judges_decide(self):
        rows = [graded(n, True) for n in range(140)]
        chosen = gate.sample(*map(list, zip(*rows, strict=True)))
        self.assertEqual(len(chosen), GATE["judged"])
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            gate.packets(folder, chosen, "a check")
            shown = (folder / "claude" / "items.jsonl").read_text()
            self.assertNotIn("teacher", shown)
            answers = list(jsonl(folder / "answers.jsonl"))
            self.assertEqual({r["teacher"] for r in answers}, {"a", "b"})
            for judge, right in (("claude", 80), ("codex", 75)):
                write_jsonl(
                    folder / judge / "verdicts.jsonl",
                    [
                        {
                            "item": row["item"],
                            "verdict": row["teacher"]
                            if number < right
                            else "same",
                        }
                        for number, row in enumerate(answers)
                    ],
                )
            result = gate.count(folder)
            for bad in ({"item": 0, "verdict": "A"}, {"item": 1}):
                rows = [{"item": 1, "verdict": "a"}, {"verdict": "a", **bad}]
                write_jsonl(folder / "claude" / "verdicts.jsonl", rows)
                with self.assertRaisesRegex(ValueError, "repeated or unknown"):
                    gate.count(folder)
            other = Path(temporary) / "other"
            other.mkdir()
            gate.packets(other, chosen, "another check")
            for judge in gate.JUDGES:
                (folder / judge / "verdicts.jsonl").replace(
                    other / judge / "verdicts.jsonl"
                )
            write_jsonl(
                other / "claude" / "verdicts.jsonl",
                jsonl(other / "codex" / "verdicts.jsonl"),
            )
            with self.assertRaisesRegex(ValueError, "another draw"):
                gate.count(other)
        self.assertEqual((result["decided"], result["teacher wins"]), (75, 75))
        self.assertTrue(result["passed"])
        with patch.object(gate, "chance", return_value=0.026):
            self.assertFalse(self.count_again(chosen))

    def count_again(self, chosen):
        """Let both judges agree with the teacher in every pair."""
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            gate.packets(folder, chosen, "a check")
            verdicts = [
                {"item": row["item"], "verdict": row["teacher"]}
                for row in jsonl(folder / "answers.jsonl")
            ]
            for judge in gate.JUDGES:
                write_jsonl(folder / judge / "verdicts.jsonl", verdicts)
            return gate.count(folder)["passed"]

    def test_training_needs_both_receipts(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            row, grades, scores = graded(1, True)
            other = {**row, "id": "z", "candidates": row["candidates"][:2]}
            watched = {**graded(3, True)[0], "split": "choose"}
            write_jsonl(folder / "lists.jsonl", [row, other, watched])
            write_jsonl(folder / "cleared.jsonl", [row, watched])
            write_jsonl(
                folder / "grades.jsonl",
                [
                    {"request": grade.question(item).digest, "grade": value}
                    for given in (row, watched)
                    for item, value in zip(
                        given["candidates"], grades, strict=True
                    )
                ],
            )
            write_jsonl(
                folder / "scores.jsonl",
                [
                    {
                        "id": item["id"],
                        "model": BASE,
                        "pairs": rank.digest(item),
                        "scores": scores[: len(item["candidates"])],
                    }
                    for item in (row, other, watched)
                ],
            )
            files = [
                f"{name}.jsonl"
                for name in ("lists", "cleared", "grades", "scores")
            ]
            (folder / "verdicts").touch()
            receipts = {
                "check": {"passed": True, **gate.digests(folder, *files)},
                "judged": {
                    "passed": True,
                    **gate.digests(folder, "verdicts"),
                },
            }

            def give(**changes):
                for name, value in (receipts | changes).items():
                    path = folder / f"{name}.json"
                    path.write_text(json.dumps(value))
                    path.chmod(0o600)
                return fit.approved(folder)

            known = {"grades": grades, "base": scores}
            self.assertEqual(give(), [[row | known], [watched | known]])
            with self.assertRaisesRegex(ValueError, "say no"):
                give(judged={"passed": False, "files": {}})
            (folder / "verdicts").write_text("changed")
            with self.assertRaisesRegex(ValueError, "changed since judged"):
                give()
            write_jsonl(
                folder / "cleared.jsonl", [row, {**watched, "zh": "another"}]
            )
            self.assertEqual(grade.read_lists(folder), [row])
            with self.assertRaisesRegex(ValueError, "changed since check"):
                give()
            copy = {**row, "zh": "蕨"}
            for name in ("a", row["id"]):
                twice = [row, {**copy, "id": name}]
                if name == row["id"]:
                    twice[1]["candidates"] = other["candidates"]
                for file in ("lists", "cleared"):
                    write_jsonl(folder / f"{file}.jsonl", twice)
                with self.assertRaisesRegex(ValueError, "there twice"):
                    grade.read_lists(folder)
            write_jsonl(folder / "cleared.jsonl", [])
            with self.assertRaisesRegex(ValueError, "no cleared lists"):
                grade.read_lists(folder)

    def test_comparison_counts_only_lists_with_a_good_record(self):
        rows = [graded(n, True) for n in range(4)]
        lists, grades, base = map(list, zip(*rows, strict=True))
        lists = [{**row, "family": row["id"]} for row in lists]
        grades[0] = [0] * 4
        perfect = [[-1.0, -2.0, 9.0, 8.0]] * 4
        with self.assertRaisesRegex(ValueError, "good record"):
            compare.compare(lists[:1], grades[:1], base[:1], perfect[:1])
        result = compare.compare(lists, grades, base, perfect)
        self.assertEqual(result["without a good record"], 1)
        gain = 1 - loss.ndcg(grades[1], base[1])
        self.assertAlmostEqual(result["gain in nDCG@10"], gain)
        self.assertEqual(result["mean change of a score"], 6)
        self.assertEqual((result["shift/zh"], result["shift/en"]), (1, 1))
        # The best score is 9, so the limit goes from -4 up to 1.
        self.assertEqual(
            result["relevant"],
            {
                "grade 2": {"before": 3, "after": 3, "of": 3},
                "grade 0": {"before": 10, "after": 2, "of": 10},
            },
        )

    def test_keeper_drops_queries_that_ask_the_same(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            rows = [
                {
                    "id": "1",
                    "zh": "濕地植物的分布",
                    "en": "plants in wetlands",
                },
                {"id": "2", "zh": "地震的規模", "en": "size of earthquakes"},
                {"id": "3", "zh": "茶園的土壤", "en": "soil in tea gardens"},
            ]
            write_jsonl(folder / "queries.jsonl", rows)
            write_jsonl(
                folder / "ours.jsonl",
                [{"query": "地震的規模"}, {"query": "Soil in tea garden"}],
            )
            output = StringIO()
            command = ["screen", str(folder), str(folder / "ours.jsonl")]
            with patch("sys.argv", command), redirect_stdout(output):
                screen.main()
            self.assertEqual(
                json.loads(output.getvalue()), {"written": 3, "removed": 2}
            )
            self.assertEqual(list(jsonl(folder / "cleared.jsonl")), rows[:1])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            screen.screen(rows, [])

    def test_pairs_have_the_form_of_each_record(self):
        row = {"candidates": [{"topic": "茶", "passage": "x", "id": "1"}]}
        self.assertEqual(rank.pairs(row), [("茶", "x")])
        row["candidates"][0]["topic"] = "ＴＥＡ，茶。"
        self.assertEqual(rank.pairs(row), [("TEA,茶。", "x")])


if __name__ == "__main__":
    unittest.main()
