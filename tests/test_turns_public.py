"""The turns for other people, and the list of records beside them."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import site_stand_in  # noqa: F401 (it names the wordings of the tests)

from reader.turns import public
from reader.turns.server import rows

POOL = [
    {
        "id": f"{source}/{number}",
        "title": title,
        "publisher": "An office, office@example.org",
        "license": licence,
    }
    for source, number, title, licence in (
        ("taiwan", 1, "Rain", "政府資料開放授權條款-第1版"),
        ("datacite", "10.1/x", "Wind", "CC0-1.0"),
        ("datagov", "a", "Rain", "PDDL"),
        ("datagov", "b", "Nobody asks for this", "CC0"),
    )
]


def turn(name, records, *titles):
    shown = {str(n): title for n, title in enumerate(titles, 1)}
    return {
        "name": name,
        "records": records,
        "user": json.dumps({"shown": shown}),
    }


def made(*turns, pool=POOL):
    return public.public(turns, public.Records(pool, turns))


class CreditTests(unittest.TestCase):
    def test_records_and_titles_on_the_page_count(self):
        turns, found = made(
            turn("a", ["datacite/10.1/x"], "Rain"), turn("b", ["taiwan/1"])
        )
        self.assertEqual([[1, 2, 3], [3]], [one["credits"] for one in turns])
        self.assertEqual(["Wind", "Rain", "Rain"], [r["title"] for r in found])
        self.assertEqual(
            [
                "https://doi.org/10.1/x",
                "Data.gov, in the collection of NTCIR Data Search: a",
                "https://data.gov.tw/dataset/1",
            ],
            [one["place"] for one in found],
        )

    def test_a_publisher_of_another_record_has_a_credit(self):
        """A turn may name one that isn't the publisher of its records."""
        subjects = [
            {
                "record": "datagov/a",
                "publisher": "Fern Office",
                "named_in": "datagov/b",
            }
        ]
        some = [turn("a", ["datagov/a"]), turn("b", ["datagov/a"])]
        some[0]["message"] = "only from the Fern Office"
        records = public.Records(POOL, some, subjects)
        turns, _ = public.public(some, records)
        self.assertEqual([[1, 2], [1]], [one["credits"] for one in turns])

    def test_no_address_of_a_person(self):
        _, (one,) = made(turn("a", ["taiwan/1"]))
        self.assertEqual("An office, ", one["publisher"])

    def test_a_turn_with_an_address_stops(self):
        wrong = turn("a", ["taiwan/1"]) | {"message": "ask fern@example.org"}
        with self.assertRaisesRegex(ValueError, "a has an e-mail address"):
            made(wrong)

    def test_a_record_may_name_no_publisher(self):
        pool = [POOL[0] | {"publisher": ""}]
        _, (one,) = made(turn("a", ["taiwan/1"]), pool=pool)
        self.assertEqual("not named in the record", one["publisher"])

    def test_a_title_without_a_source_stops(self):
        for wrong in (turn("a", [], "Snow"), turn("a", ["taiwan/9"])):
            with self.assertRaises(KeyError):
                made(wrong)

    def test_a_long_title_is_cut_on_the_page(self):
        long = POOL[0] | {"id": "taiwan/2", "title": "Rain gauges in May"}
        _, (one,) = made(turn("a", [], "Rain gauges"), pool=[long])
        self.assertEqual("https://data.gov.tw/dataset/2", one["place"])

    def test_a_cut_title_stands_beside_a_longer_one(self):
        long = POOL[0] | {"id": "taiwan/2", "title": "Rain gauges in May"}
        other = POOL[1] | {"title": "Wind at sea, by day"}
        some = turn("a", [], "Rain gauges", "Wind at sea, by day")
        _, found = made(some, pool=[long, other])
        self.assertEqual(2, len(found))


class FileTests(unittest.TestCase):
    def test_close_turns_stay_out_and_the_others_have_a_credit(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name, some in (
            ("pool.jsonl", POOL),
            ("subjects.jsonl", []),
            ("train.jsonl", [turn("a", ["taiwan/1"]), turn("b", [], "Wind")]),
            ("test.jsonl", [turn("c", [], "Wind"), turn("d", [], "Rain")]),
        ):
            text = "".join(json.dumps(one) + "\n" for one in some)
            (folder / name).write_text(text)
        (folder / "close.json").write_text('{"d": 0.5}')
        names = (".", "new", "train.jsonl", "test.jsonl")
        words = [str(folder / name) for name in names]
        with (
            mock.patch(
                "sys.argv",
                ["x", *words, "--close", str(folder / "close.json")],
            ),
            contextlib.redirect_stdout(io.StringIO()) as shown,
        ):
            public.main()
        new = folder / "new"
        self.assertEqual(
            [("a", [2]), ("b", [1])],
            [(r["name"], r["credits"]) for r in rows(new / "train.jsonl")],
        )
        self.assertEqual(
            ["c"], [row["name"] for row in rows(new / "test.jsonl")]
        )
        text = (new / "records.txt").read_text()
        self.assertIn("The 3 turns use", text)
        self.assertIn("Data License, version 1.0 (Taiwan): 1\n", text)
        self.assertIn("2. Rain\n   Publisher: An office, \n", text)
        self.assertIn("test.jsonl 1 turns", shown.getvalue())
        close = ["--close", str(folder / "close.json")]
        for wrong in (
            [],  # nobody has compared these turns
            [*close, "--without", "datacite/10.1/y"],
        ):
            with (
                mock.patch("sys.argv", ["x", *words, *wrong]),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                public.main()

        # Turns with a title of this record stay out, too.
        words[1] = str(folder / "less")
        more = [*close, "--without", "datacite/10.1/x"]
        with (
            mock.patch("sys.argv", ["x", *words, *more]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            public.main()
        self.assertEqual(
            ["a"], [r["name"] for r in rows(folder / "less/train.jsonl")]
        )
        self.assertEqual([], rows(folder / "less/test.jsonl"))
        text = (folder / "less/records.txt").read_text()
        self.assertNotIn("Wind", text)


if __name__ == "__main__":
    unittest.main()
