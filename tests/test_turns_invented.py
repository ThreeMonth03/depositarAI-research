"""All steps with the invented wordings, in both languages.

The other tests plan a single pattern. Here each pattern of the stand-in gives
a plan, a message and a check, so that a reader can run the programs without
our own wordings.
"""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import site_stand_in

site_stand_in.install()

from reader.turns import (  # noqa: E402
    blind,
    make,
    plan,
    server,
    subjects,
)
from reader.turns.files import save  # noqa: E402
from reader.turns.settings import WORDINGS  # noqa: E402

OFFICES = {"zh": "蕨類局", "en": "Fern Office"}
LANGUAGES = ("zh", "en")


def record(number):
    """Return a public record, every second one in Chinese."""
    language = LANGUAGES[number % 2]
    source = {"zh": "taiwan", "en": "datagov"}[language]
    subject = {
        "zh": f"{chr(0x8400 + number)}苔",
        "en": f"{chr(97 + number % 26) * (1 + number // 26)}-moss",
    }[language]
    title = {"zh": f"關於{subject}的調查", "en": f"Survey of {subject}"}[
        language
    ]
    return {
        "id": f"{source}/{number}",
        "source": source,
        "language": language,
        "family": f"{source}:{number}",
        # Most turns name an office that isn't the publisher of the record.
        "publisher": OFFICES[language] if number < 8 else f"Nobody {number}",
        "license": "CC0",
        "usable": True,
        "title": title,
        "notes": title,
    }


def words_of(value):
    return value["title"].removeprefix("Survey of ")


class Writer:
    """Stands in for both models. It writes what each plan asks for."""

    @staticmethod
    def ask(_model, system, value, _fields, **_seed):
        chinese = "Chinese" in value.get("write in", value.get("language", ""))
        if system == subjects.SYSTEM:
            return {
                "subject": value["title"][2:4] if chinese else words_of(value),
                "part": "季節" if chinese else "seasonal",
                "linked": "蕨類" if chinese else "ferns",
            }
        # A question about the page has no such words, but a fact.
        words = value["keep_these_words"] or value["facts"]
        return {"message": " ".join([*words, "我" if chinese else "my page"])}

    @staticmethod
    def read(_model, _plan, _message):
        """Agree with the plan, as the second model does."""
        return {}, []


class InventedTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        save(self.folder / "pool.jsonl", map(record, range(200)))
        by_split = {
            (split, language): [office]
            for split in plan.SPLITS
            for language, office in OFFICES.items()
        }
        for patch in (
            mock.patch.object(server.Model, "_check"),
            mock.patch.object(server.Model, "ask", Writer.ask),
            mock.patch.object(blind, "read", Writer.read),
            mock.patch.object(make, "_publishers", lambda _: by_split),
            mock.patch.object(
                plan,
                "wanted",
                lambda: {"train": 240, "choose": 40, "test": 40},
            ),
            mock.patch.dict("os.environ", ANSWER_ADDRESS="http://nowhere"),
        ):
            self.enterContext(patch)

    def turns(self):
        """Run all steps. Return the plans and the turns."""
        for step in make.STEPS:
            with (
                contextlib.redirect_stdout(io.StringIO()),
                mock.patch("sys.argv", ["make", step, str(self.folder)]),
            ):
                make.main()
        plans = server.rows(self.folder / "plans.jsonl")
        return (
            {one["name"]: one for one in plans},
            [
                row
                for split in plan.SPLITS
                for row in server.rows(self.folder / f"turns-{split}.jsonl")
            ],
        )

    def test_every_pattern_has_a_plan_in_both_languages(self):
        plans, _ = self.turns()
        wanted = {
            (pattern, language)
            for groups in WORDINGS["patterns"].values()
            for some in groups.values()
            for pattern in some
            for language in LANGUAGES
        }
        planned = {
            (one["pattern"], one["language"])
            for one in plans.values()
            if not one["twin"]
        }
        self.assertEqual(wanted, planned)

    def test_a_reply_names_the_dataset_of_its_plan(self):
        """The reply that is written, not the one that was checked before."""
        plans, turns = self.turns()
        found = dict.fromkeys(LANGUAGES, 0)
        for row in turns:
            want, said = plans[row["name"]]["want"], json.loads(row["reply"])
            self.assertEqual(want["record"], said.get("record"), row["name"])
            found[row["language"]] += want["record"] is not None
        self.assertTrue(all(found.values()), found)

    def test_a_publisher_of_another_record_has_a_source(self):
        self.turns()
        pool = {
            one["id"]: one for one in server.rows(self.folder / "pool.jsonl")
        }
        others = 0
        for one in server.rows(self.folder / "subjects.jsonl"):
            source = pool[one["named_in"]]
            self.assertEqual(one["publisher"], source["publisher"])
            self.assertEqual(one["language"], source["language"])
            others += one["named_in"] != one["record"]
        self.assertGreater(others, 9)


if __name__ == "__main__":
    unittest.main()
