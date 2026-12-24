"""Parsers and filters of the training set B-v5, on small made-up records."""

import bz2
import gzip
import json
import math
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from embedding.artifacts import jsonl, write_jsonl
from embedding.bv5 import (
    build,
    candidates,
    check,
    control,
    documents,
    fetch,
    human,
    mkqa,
    pairs,
    questions,
    rank,
    review,
    sampling,
    sources,
    wikipedia,
)


def zipped(path, rows):
    text = "".join(json.dumps(row) + "\n" for row in rows)
    path.write_bytes(gzip.compress(text.encode()))


class Folder(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)


class SourceTests(Folder):
    def test_taiwan_keeps_columns_as_file_text_and_no_contact(self):
        path = self.root / "export.csv"
        path.write_text(
            "資料集識別碼,資料集名稱,資料集描述,提供機關,授權方式,服務分類,"
            "檔案格式,主要欄位說明,提供機關聯絡人姓名\n"
            "7,雨量,每日雨量,氣象署,第1版,天氣,CSV;JSON;CSV,站名;雨量,王小明\n",
            encoding="utf-8-sig",
        )
        (row,) = sources.taiwan(path)
        self.assertEqual((row["id"], row["tags"]), ("7", ["天氣"]))
        self.assertEqual(
            [(file["format"], file["description"]) for file in row["files"]],
            [("CSV", "站名 雨量"), ("JSON", "")],
        )
        self.assertNotIn("王小明", json.dumps(row, ensure_ascii=False))

    def test_ckan_takes_the_license_of_the_files_if_the_record_has_none(self):
        file = {
            "name": "a",
            "format": "PDF",
            "description": None,
            "license_id": "cc-by",
            "author_email": "x@example.org",
        }
        row = {
            "id": "1",
            "name": "slug",
            "title": "川",
            "notes": "水位",
            "organization": None,
            "resources": [file, file],
            "tags": [{"display_name": "水"}],
        }
        path = self.root / "page.json"
        path.write_text(json.dumps({"result": {"results": [row]}}))
        (found,) = sources.ckan(path)
        self.assertEqual(found["license"], "cc-by")
        self.assertEqual(found["name"], "slug")
        self.assertNotIn("example.org", json.dumps(found))

    def test_datacite_uses_only_abstracts(self):
        item = {
            "doi": "10.1/x",
            "titles": [{"title": "Tides"}],
            "descriptions": [
                {"description": "Heights.", "descriptionType": "Abstract"},
                {"description": "Ask Ann.", "descriptionType": "Other"},
            ],
            "publisher": "Zenodo",
            "subjects": [{"subject": "sea"}],
            "formats": ["nc"],
        }
        path = self.root / "page.json"
        path.write_text(json.dumps({"data": [{"attributes": item}]}))
        (row,) = sources.datacite(path)
        self.assertEqual(row["notes"], "Heights.")

    def test_datagov_keeps_only_text_with_an_open_license(self):
        rows = [
            {
                "id": key,
                "title": "T",
                "description": "D",
                "attribution": text,
                "data_fields": {"tags": [], "Publisher": "P"},
                "data": [{"data_format": "csv"}],
            }
            for key, text in (
                ("a", '"T" licensed under U.S. Government Work'),
                ("b", '"T" licensed under Other'),
                ("c", None),
            )
        ]
        path = self.root / "e.bz2"
        path.write_bytes(
            bz2.compress("\n".join(map(json.dumps, rows)).encode())
        )
        self.assertEqual([r["id"] for r in sources.datagov(path)], ["a"])
        self.assertEqual(len(list(sources.datagov(path, licensed=False))), 3)

    def test_topics_join_the_text_with_the_grades(self):
        (self.root / "ntcir-e-test-topics.tsv").write_text("T1\train data\n")
        (self.root / "ntcir-e-test-qrels.txt").write_text("T1 a L2\nT1 b L0\n")
        self.assertEqual(
            sources.topics(self.root, "e", "test"),
            {"rain data": [("a", 2), ("b", 0)]},
        )

    def test_a_snapshot_has_the_same_bytes_each_time(self):
        digests = set()
        for name in ("a", "b"):
            path = self.root / f"{name}.jsonl"
            path.write_text('{"id": 1}\n')
            digests.add(fetch.sha256(fetch.compress(path)))
        self.assertEqual(len(digests), 1)

    def test_a_pinned_file_with_another_hash_is_refused(self):
        name = next(iter(fetch.CONFIG["files"]))
        (self.root / name).write_text("changed")
        with self.assertRaisesRegex(ValueError, "another hash"):
            fetch.pinned(self.root, name)


class RuleTests(unittest.TestCase):
    def test_personal_data(self):
        for text, kinds in (
            ("write to a.b@example.org", ["e-mail"]),
            ("電話 02-2345-6789", ["phone"]),
            ("電話　０２－２３４５－６７８９", ["phone"]),
            ("ａ.ｂ＠example.org", ["e-mail"]),
            ("聯絡人：某某", ["contact"]),
            ("Contact: Jane", ["contact"]),
            ("a.b [at] example [dot] org", ["e-mail"]),
            ("a_at_example_dot_org", ["e-mail"]),
            ("a (at) example.org", ["e-mail"]),
            ("洽詢電話:(06)2345678-307或本局", ["phone"]),
            ("call (212) 555-0100 now", ["phone"]),
            ("the corresponding author: J. Doe", ["contact"]),
            ("follow me (@JaneDoe)", ["profile"]),
            ("https://twitter.com/JaneDoe", ["profile"]),
            ("http://www.example.org/~doe/data", ["profile"]),
            ("2019-2020 rainfall, 10.5281/zenodo.0123456", []),
            ("contact lenses in 2020", []),
            ("ask the corresponding author for a copy", []),
            ("orcid.org/0000-0001-2345-6789", []),
            ("orcid.org/0000-0001-2345-678X", []),
            ("@article {doe2020, title={Rain}}", []),
            ("best at home, 1.5 mbar(a) at sea", []),
        ):
            with self.subTest(text=text):
                self.assertEqual(documents.personal(text), kinds)

    def test_family_ignores_digits(self):
        self.assertEqual(
            sampling.family("x", "Rain 2019"), sampling.family("x", "Rain 5")
        )
        self.assertNotEqual(
            sampling.family("x", "Rain"), sampling.family("y", "Rain")
        )

    def test_language(self):
        for text, language, style, wrong in (
            ("台北雨量", "zh", "keywords", False),
            ("台北の雨量", "zh", "sentence", True),
            ("東京 降水量", "ja", "keywords", False),
            ("東京降水量", "ja", "sentence", True),
            ("rain for the city", "en", "sentence", False),
            ("regen in het westen van de stad", "nl", "sentence", False),
            ("rain for the city", "nl", "sentence", True),
        ):
            with self.subTest(text=text, language=language):
                self.assertEqual(
                    questions.wrong_language(text, language, style), wrong
                )
        self.assertTrue(questions.foreign_characters("气温数据", "zh"))

    def test_questions(self):
        row = {
            "title": "Water quality of the northern lakes",
            "language": "en",
            "style": "sentence",
        }
        for text, reason in (
            ("Where can people swim without getting ill?", None),
            ("water quality of the northern lakes", "copies the title"),
            ("What does this dataset say of lakes?", "talks about the record"),
            ("Is the lake clean?\nYes", "no single line"),
            ("Ask a@example.org for the lake", "personal data"),
            ("湖の水質は？", "wrong language"),
        ):
            with self.subTest(text=text):
                self.assertEqual(questions.reject(row, text), reason)

    def test_a_question_cannot_know_the_record(self):
        for text in (
            "請問這份資料有包含各年度的數據嗎",
            "請問資料裡有包含營業時間嗎",
            "I study reefs, does this include fish counts?",
            "このデータに年は含まれますか",
            "Bevat dit ook de kosten?",
        ):
            self.assertTrue(questions.RECORD.search(text), text)
        for text in (
            "哪裡有戒菸門診",
            "計程車公司的資本總額資料",
            "How do they involve patients?",
        ):
            self.assertFalse(questions.RECORD.search(text), text)

    def test_near_titles(self):
        near = candidates.NearTitles(["Annual rainfall in the north"])
        self.assertIn("Annual rainfall in the North.", near)
        self.assertNotIn("Annual snowfall of Norway", near)


class HumanTests(Folder):
    def test_names_lose_the_bracket_that_gives_them_away(self):
        lead = (
            "南屯區（英語：Nantun District）位於臺中市。" + "此區有農地。" * 20
        )
        zipped(
            self.root / "names.jsonl.gz",
            [
                {
                    "id": str(index),
                    "title": f"南屯區{index}",
                    "text": lead,
                    "en": "Nantun District (Taichung)",
                    "ja": None,
                }
                for index in range(5)
            ],
        )
        with patch.object(human.chunks, "split", lambda text: [text]):
            found = human.names(self.root)
        self.assertEqual(found[0]["query"], "Nantun District Taichung")
        self.assertNotIn("Nantun", found[0]["document"]["text"])
        self.assertEqual(found[0]["document"]["family"][:13], "wikipedia/zh/")

    def test_a_name_in_other_characters_counts_as_visible(self):
        row = {"title": "苓雅區", "text": "苓雅區位於高雄。" * 20, "en": None}
        rows = [{**row, "id": str(i), "ja": "苓雅区"} for i in range(5)]
        rows += [{**row, "id": "x", "ja": "リンヤー"}]
        zipped(self.root / "names.jsonl.gz", rows)
        with patch.object(human.chunks, "split", lambda text: [text]):
            found = human.names(self.root)
        self.assertEqual([pair["query"] for pair in found], ["リンヤー"])

    def test_mkqa_needs_a_title_and_the_answer_in_the_passage(self):
        def question(key, query, answer):
            return {
                "example_id": key,
                "query": query,
                "answers": {"en": [{"type": "entity", "text": answer}]},
                "queries": {"zh_tw": "問", "ja": "問い", "nl": "vraag"},
            }

        zipped(
            self.root / "q.gz",
            [
                question(1, "who sings", "Ann Lee"),
                question(3, "who hits Ann Lee", "Ann Lee"),
                question(2, "who paints", "Bob Ray"),
            ],
        )
        with gzip.open(self.root / "t.gz", "wt") as stream:
            stream.write("Blue_Song\nBlue\n")
        table = [
            {"query": "Who sings", "answer": "Blue Song is sung by Ann Lee."},
            {"query": "Who hits Ann Lee", "answer": "Blue Ann Lee sings."},
            {"query": "Who paints", "answer": "Blue Song is a painting."},
        ]
        with (
            patch.object(mkqa.parquet, "read_table") as read,
            patch.object(mkqa.chunks, "split", lambda text: [text]),
        ):
            read.return_value.to_pylist.return_value = table
            (row,) = mkqa.rows(
                self.root / "q.gz", self.root / "p", self.root / "t.gz"
            )
        self.assertEqual(
            (row["id"], row["title"], row["text"]),
            ("1", "Blue Song", "is sung by Ann Lee."),
        )

    def test_the_wiki_client_asks_only_once(self):
        client = wikipedia.Client("test", self.root / "raw")
        with patch.object(client, "ask", return_value=b'{"a": 1}') as ask:
            for _ in range(2):
                self.assertEqual(client.get("https://x", b=2), {"a": 1})
        ask.assert_called_once()


class PairTests(unittest.TestCase):
    def pair(self, query, key="a", text="Lakes", pool="p"):
        doc = {"id": key, "family": key, "title": "T", "text": text}
        return human.pair("s", "en", query, doc, pool)

    def test_repeated_and_unsafe_pairs_are_dropped(self):
        counts = Counter()
        self.enterContext(patch.object(pairs, "SEEN", {"seen"}))
        found = list(
            pairs.cleaned(
                [
                    self.pair("lake water"),
                    self.pair("Lake  Water", "b", "Other", "q"),
                    self.pair("river water", "c", "Lakes"),
                    self.pair("ask me", "d", "Mail x@example.org"),
                    self.pair("water quality", "e", "Rivers"),
                    self.pair("old lake", "seen", "Ponds"),
                ],
                {"water quality"},
                counts,
            )
        )
        self.assertEqual([row["query"] for row in found], ["lake water"])
        self.assertEqual(
            counts,
            {
                ("s", "kept"): 1,
                ("s", "repeated"): 2,
                ("s", "personal data"): 1,
                ("s", "excluded title"): 1,
                ("s", "seen by a judge"): 1,
            },
        )

    def test_the_id_of_a_table_isnt_a_phone_number(self):
        row = self.pair("rain", "s/000007711755", "000007711755 Rain by year")
        self.assertEqual(len(list(pairs.cleaned([row], (), Counter()))), 1)
        row = self.pair("rain", "s/1", "000007711755 Rain by year")
        self.assertEqual(len(list(pairs.cleaned([row], (), Counter()))), 0)

    def test_portal_records_ask_with_their_title_or_tags(self):
        record = {"title": "Tides", "tags": ["sea", "level ", "sea"]}
        rows = [
            {**record, "id": str(i), "source": "s", "language": "en"}
            for i in range(20)
        ]
        rows = [{**row, "text": "t"} for row in rows]
        self.assertEqual(
            {row["query"] for row in pairs.titled(rows)},
            {"Tides", "sea level"},
        )

    def test_only_a_graded_topic_can_repeat_its_query(self):
        rows = [self.pair("rain", f"s/{i}", f"rain in {i}") for i in "ab"]
        self.assertEqual(len(list(pairs.cleaned(rows, (), Counter()))), 1)
        rows = [{**row, "pool": "s/rain"} for row in rows]
        self.assertEqual(len(list(pairs.cleaned(rows, (), Counter()))), 2)

    def test_the_quota_counts_only_portal_records(self):
        rows = [{"id": str(i), "pool": "egov"} for i in range(6)]
        people = [{"id": f"p{i}", "pool": "egov/topic"} for i in range(4)]
        with patch.dict(pairs.QUOTA, {"egov": {"pairs": 3}}):
            found = list(pairs.selected([*rows, *people]))
            again = list(pairs.selected([*people, *reversed(rows)]))
        self.assertEqual(len(found), 7)
        self.assertEqual(found, again)


class ReviewTests(Folder):
    def usable(self, *answers):
        row = {
            "source": "s",
            "id": "1",
            "language": "en",
            "style": "sentence",
            "title": "Lakes of the north",
            "text": "Depth and size",
        }
        write_jsonl(self.root / "candidates.jsonl", [row] * len(answers))
        write_jsonl(self.root / "written.jsonl", answers)
        found = review.usable(
            self.root / "candidates.jsonl", self.root / "written.jsonl"
        )
        return [question for _, question in found]

    def test_the_last_try_has_to_pass_the_first_filters(self):
        text = "How deep are lakes in the north?"
        good = {"text": text, "reason": None}
        bad = {"text": "x", "reason": "failed the check"}
        ours = {"source": "s", "id": "1"}
        self.assertEqual(self.usable({**ours, "tries": [good, bad]}), [text])
        self.assertEqual(self.usable({**ours, "tries": [bad]}), [])
        with patch.object(review, "CHECKED", {"s/1"}):
            self.assertEqual(self.usable({**ours, "tries": [good]}), [])
        with self.assertRaisesRegex(ValueError, "other records"):
            self.usable({"source": "s", "id": "2", "tries": [good]})

    def test_each_source_keeps_its_best_share(self):
        scores = [
            {"source": source, "id": str(index), "score": index + base}
            for source, base in (("a", 0), ("b", 100))
            for index in range(4)
        ]
        with patch.object(review, "SHARE", 0.5):
            self.assertEqual(review.best(scores), {"a/2", "a/3", "b/2", "b/3"})

    def test_the_last_word_decides(self):
        row = {"title": "Lakes", "text": "Depth", "language": "en"}

        def token(word, **shares):
            top = [
                {"token": key, "logprob": math.log(value)}
                for key, value in shares.items()
            ]
            return {"token": word, "top_logprobs": top}

        content = [token("good", good=1.0), token(" Bad", bad=0.6, good=0.2)]
        for words, share in ((content, 0.25), ([token("None")], 0.0)):
            answer = {"logprobs": {"content": words}}
            with patch.object(review, "chat", lambda *_, **__: answer):
                self.assertEqual(review.good("", row, "How deep?"), share)


class BuildTests(unittest.TestCase):
    def test_a_listed_text_is_left_out_under_every_id(self):
        def pair(name, query, text):
            return {
                "id": name,
                "query": query,
                "document": {"id": f"d{name}", "text": text},
            }

        pairs = [
            pair("1", "Tides?", "Sea level"),
            pair("2", "tides", "Waves"),
            pair("3", "rain", "sea level"),
            pair("4", "wind", "Storms"),
            pair("5", "snow", "Ice"),
        ]
        pool = [{"id": "e1", "text": "Sea level"}, {"id": "e2", "text": "ice"}]
        dropped, gone = build.left_out(pairs, pool, {"1", "e2"})
        self.assertEqual(dropped, {"1", "2", "3", "5"})
        self.assertEqual(gone, {"1", "d1", "d2", "d3", "e1", "e2", "d5"})

    def test_a_topic_without_a_wrong_document_has_no_negatives(self):
        pair = {"id": "1"}
        found = list(rank.candidates([pair], [], None))
        self.assertEqual(found, [(pair, {"bm25": [], "dense": []})])

    def test_negatives(self):
        pool = {
            key: {"id": key, "family": family, "title": key, "text": "t"}
            for key, family in (
                ("near", "n"),
                ("answer", "a"),
                ("lexical", "l"),
                ("year", "l"),
                ("rain in the north", "r"),
            )
        }
        found = {
            "positive": 1.5,
            "candidates": [
                {"key": key, "score": score, "bm25": bm25, "dense": not bm25}
                for key, score, bm25 in (
                    ("lexical", 0.1, True),
                    ("year", 0.1, True),
                    ("answer", 2.0, True),
                    ("near", 0.5, False),
                    ("rain in the north", 0.1, False),
                    ("gone", 0.1, False),
                )
            ],
        }
        counts = Counter()
        rows, answers = build.negatives("Rain", found, pool, -0.5, counts)
        self.assertEqual([row["id"] for row in rows], ["near", "lexical"])
        self.assertEqual(answers, ["answer", "rain in the north"])
        self.assertEqual(counts["removed by the reranker"], 1)


class ControlTests(unittest.TestCase):
    def test_arm_r_gets_the_new_fields(self):
        doc = {"id": "n/a", "entity": "Lake", "title": "Lake", "text": "Deep"}
        row = {
            "source": "nq",
            "language": "en",
            "query": "how deep  is it",
            "document": doc,
            "negatives": [{**doc, "id": "n/b", "entity": "Sea"}],
            "excluded": ["n/a", "n/c"],
        }
        found = control.convert(row, 3) or {}
        self.assertEqual(found["id"], "arm-r-3")
        self.assertEqual(found["known"], ["n/a", "n/c"])
        self.assertEqual(found["document"]["family"], "nq/en/lake")
        self.assertEqual(found["negatives"][0]["family"], "nq/en/sea")
        with patch.object(
            control, "normalize_query", side_effect=control.UnsafeQuery
        ):
            self.assertIsNone(control.convert(row, 3))

    def test_a_listed_row_leaves_with_all_that_share_a_text(self):
        rows = [
            {
                "id": query,
                "query": query,
                "document": {"text": right},
                "negatives": [{"text": wrong}],
            }
            for query, right, wrong in ("abc", "dce", "fgh")
        ]
        found = [row["id"] for row in control.screened(rows, {"a"})]
        self.assertEqual(found, ["f"])


class CheckTests(Folder):
    def judge(self, name, verdicts):
        folder = self.root / name
        folder.mkdir()
        write_jsonl(
            folder / "items.jsonl", [{"item": i} for i in range(len(verdicts))]
        )
        write_jsonl(
            folder / "verdicts.jsonl",
            [
                {"item": i, "verdict": "bad" if letter == "b" else "good"}
                for i, letter in enumerate(verdicts)
                if letter != "-"
            ],
        )

    def test_the_third_judge_decides_only_disputed_items(self):
        self.judge("claude", "bbgggg")
        self.judge("codex", "bgbggg")
        check.third(self.root, "questions")
        items = [
            row["item"] for row in jsonl(self.root / "third" / "items.jsonl")
        ]
        self.assertEqual(len(items), 4)
        self.assertLessEqual({1, 2}, set(items))
        write_jsonl(
            self.root / "third" / "verdicts.jsonl",
            [
                {"item": item, "verdict": "bad" if item == 1 else "good"}
                for item in items
            ],
        )
        found = check.result(self.root)
        self.assertEqual((found["bad"], found["disputed"]), (2, 2))
        self.assertEqual(found["bad for claude"], 2)

    def test_the_sample_has_only_written_questions(self):
        doc = {"id": "s/1", "title": "T", "text": "t"}
        rows = [
            {"id": "a", "source": "s", "query": "q", "document": doc},
            {"id": "b", "source": "s", "query": "r", "document": doc},
            {"id": "c", "source": "s", "query": "r", "document": doc},
        ]
        rows = [{**row, "language": "en", "negatives": [doc]} for row in rows]
        write_jsonl(self.root / "ours.jsonl", rows)
        write_jsonl(
            self.root / "candidates.jsonl",
            [{"source": "s", "id": "1", "style": "keywords"}],
        )
        write_jsonl(
            self.root / "pairs.jsonl",
            [
                {"id": "a", "pool": "s"},
                {"id": "b", "pool": "s/topic"},
                {"id": "c", "pool": "s/topic"},
            ],
        )
        for kind, size in (("questions", 1), ("negatives", 2)):
            check.sample(self.root, self.root / kind, kind, "1")
            items = list(jsonl(self.root / kind / "codex" / "items.jsonl"))
            self.assertEqual(len(items), size)
            self.assertEqual("style" in items[0], kind == "questions")

    def test_an_item_without_a_verdict_is_bad(self):
        self.judge("claude", "g-g")
        self.judge("codex", "g-g")
        self.assertEqual(check.result(self.root)["bad"], 1)
        self.assertEqual(check.kappa([True, False], [True, False]), 1.0)
        self.assertEqual(check.kappa([True, False], [False, True]), -1.0)


if __name__ == "__main__":
    unittest.main()
