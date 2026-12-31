"""The planned turns: the right answer exists before the message."""

import itertools
import random
import unittest

import site_stand_in  # noqa: F401 (it names the wordings of the tests)

from reader.turns.settings import (
    LATER,
    NAMES,
    PATTERNS,
    SPLITS,
    TURNS,
    WAYS,
    mine,
    share,
)
from reader.turns.shown import Titles
from reader.turns.steps import Draft, Phrase, Subjects, build

OWN = Subjects("tidal algae", "seasonal", "moss growth", "Fern Office")
OTHERS = [
    Subjects("honey yield", "per hive", "wasp nests", "Bee Board"),
    Subjects("trail use", "at night", "parking fees", "Path Trust"),
]


def draft(pattern, *, chinese=False, split="train", seed=1):
    return build(Draft(seed, chinese, split, OWN, OTHERS), pattern)


class PatternTests(unittest.TestCase):
    def test_no_pattern_is_in_two_splits(self):
        found = {
            split: set(itertools.chain(*PATTERNS[split].values()))
            for split in SPLITS
        }
        for one, other in itertools.combinations(SPLITS, 2):
            self.assertFalse(found[one] & found[other], (one, other))

    def test_no_combination_of_steps_is_in_two_splits(self):
        found = {
            split: {
                tuple(sorted(pattern.partition(" > ")[2].split()))
                for pattern in itertools.chain(*PATTERNS[split].values())
            }
            for split in SPLITS
        }
        for one, other in itertools.combinations(SPLITS, 2):
            both = found[one] & found[other]
            self.assertFalse([s for s in both if len(s) > 1], (one, other))

    def test_no_wording_is_in_two_splits(self):
        for held in (WAYS, *LATER.values()):
            for step, ways in held.items():
                for some in filter(None, ways.values()):
                    parts = [mine(some, split) for split in SPLITS]
                    self.assertTrue(all(parts), step)
                    self.assertEqual(sorted(some), sorted(sum(parts, [])))
                    self.assertEqual(len(some), len(set(some)), step)

    def test_no_name_is_in_two_splits(self):
        names = [
            str(row[1])
            for split in SPLITS
            for rows in NAMES[split].values()
            for row in rows
        ]
        self.assertEqual(len(names), len(set(names)))

    def test_every_pattern_can_be_built(self):
        for split in SPLITS:
            for pattern in itertools.chain(*PATTERNS[split].values()):
                for chinese in (True, False):
                    made = draft(pattern, chinese=chinese, split=split)
                    self.assertTrue(made.facts, pattern)
                    text = " ".join(made.facts)
                    for words in made.must:
                        self.assertIn(words, text, pattern)

    def test_most_turns_follow_and_a_third_of_them_change_two_things(self):
        groups = TURNS["groups"]
        follow = groups["one"] + groups["two"] + groups["page"] + 0.06
        self.assertAlmostEqual(1, sum(groups.values()))
        self.assertGreaterEqual(follow, 0.5)
        self.assertGreaterEqual(groups["two"] / follow, 1 / 3)

    def test_a_draft_uses_only_what_it_may(self):
        for pattern in (
            "by > swap_by",
            "+ > by_two",
            "year place > keep_only",
        ):
            for seed in range(20):
                made = Draft(
                    seed, False, "train", OWN, OTHERS, can=frozenset()
                )
                self.assertFalse(build(made, pattern).needs, pattern)
        made = draft("year place > keep_only")
        self.assertEqual({"limits"}, made.needs)
        self.assertEqual({"topic", "time"}, set(made.want))

    def test_shares_keep_the_whole(self):
        self.assertEqual({"a": 4, "b": 3}, share(7, {"a": 1, "b": 1}))


class DraftTests(unittest.TestCase):
    def test_a_decoy_changes_nothing(self):
        made = draft("- > subject life_year:moved")
        self.assertEqual({"topic": "tidal algae"}, made.want)
        self.assertEqual(["topic"], [one.role for one in made.phrases])

    def test_a_linked_subject_keeps_the_filters(self):
        made = draft("year > linked")
        self.assertEqual(made.search["time"], made.want["time"])
        self.assertEqual("moss growth", made.want["topic"])
        self.assertEqual("replace", made.kind)

    def test_an_unrelated_subject_drops_them(self):
        made = draft("year place > another")
        self.assertEqual({"topic": "trail use"}, made.want)
        self.assertEqual("new_search", made.kind)

    def test_two_changes(self):
        made = draft("format > swap_format year")
        old = made.search["formats"]["include"][0]
        self.assertNotIn(old, made.want["formats"]["include"])
        self.assertIn("time", made.want)
        self.assertEqual(
            ["only", "remove", "include"], [one.role for one in made.phrases]
        )

    def test_the_same_message_on_another_page(self):
        for seed in range(30):
            one = draft("year > place", seed=seed)
            other = draft("place format > place", seed=seed)
            self.assertNotEqual(one.search, other.search)
            if one.want["place"] != other.search["place"]:
                self.assertEqual(one.ways, other.ways)

    def test_a_search_in_the_other_language(self):
        before = Subjects("潮間帶藻類", "", "", "農業部")
        made = Draft(1, False, "train", OWN, OTHERS, before=before)
        build(made, "by > part")
        self.assertEqual("潮間帶藻類 seasonal", made.want["topic"])
        self.assertEqual({"include": ["農業部"]}, made.want["publisher"])

    def test_what_the_site_can_not_filter(self):
        made = draft("- > subject no_year rather_place")
        self.assertEqual({"topic": "tidal algae"}, made.want)
        self.assertEqual("time", made.refused[0][0])
        roles = [one.role for one in made.phrases]
        self.assertEqual(["exclude", "unsure"], roles)

    def test_a_return_takes_the_filters_of_that_search(self):
        made = draft("year > back")
        self.assertEqual(made.want, made.earlier[made.back_to - 1])

    def test_a_phrase_fits_by_its_values(self):
        any_time = Phrase("time", (), "remove")
        self.assertTrue(any_time.fits("time", ("2016", "2016")))
        exact = Phrase("time", ("2016",), "include")
        self.assertTrue(exact.fits("time", ("2016", "2016")))
        self.assertFalse(exact.fits("time", ("2015", "2016")))
        self.assertFalse(exact.fits("place", ("2016",)))


class TitleTests(unittest.TestCase):
    def test_similar_titles_come_first(self):
        titles = Titles(
            ["Honey prices", "Tidal algae survey", "Bus stops", "漂流木調查"]
        )
        found = titles.near("tidal algae", random.Random(1))
        self.assertEqual("Tidal algae survey", found[0])
        self.assertEqual(4, len(set(found)))
        self.assertEqual("漂流木調查", titles.near("海岸漂流木", random)[0])


if __name__ == "__main__":
    unittest.main()
