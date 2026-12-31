"""The steps that make the turns, with invented models and a small site."""

import contextlib
import fcntl
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import site_stand_in

site_stand_in.install()

from reader.turns import (  # noqa: E402
    again,
    blind,
    compare,
    export,
    files,
    make,
    plan,
    score,
    server,
    settings,
    shown,
    subjects,
    write,
)
from reader.turns.settings import TURNS  # noqa: E402

PHRASES = {"subject": "tidal algae", "part": "seasonal", "linked": "moss"}
PLAN = {
    "name": "a",
    "facts": ["They look for data on: tidal algae", "From 2016."],
    "ways": [],
    "must": ["tidal algae", "2016"],
    "phrases": [
        {
            "field": "time",
            "values": ["2016"],
            "role": "include",
            "needed": True,
        }
    ],
    "language": "en",
    "style": "short",
    "search": {},
    "earlier": [],
    "shown": [],
    "publishers": [],
    "needs": [],
    "pattern": "- > subject year",
    "want": {
        "kind": "new_search",
        "topic": "tidal algae",
        "back_to": None,
        "record": None,
        "refused": [],
        "search": {
            "topic": "tidal algae",
            "time": {"start": "2016", "end": "2016", "role": "coverage"},
        },
    },
}
READ = {
    "asks_for": "datasets",
    "subject": "tidal algae",
    "first": "2016",
    "last": "2016",
    "place": None,
    "publisher": None,
    "refused_publisher": None,
    "language": None,
    "formats": [],
    "refused": [],
    "demands": [],
    "dataset": None,
}


class Everywhere:
    """The same publishers for every split."""

    def __init__(self, names):
        self.names = names

    def __getitem__(self, _place):
        return self.names


class Speaker:
    """A model that gives its texts in turn, and keeps the questions."""

    def __init__(self, *texts):
        self.texts, self.asked = list(texts), []

    def ask(self, _system, value, _fields, *, seed=0):
        self.asked.append((value, seed))
        return self.texts.pop(0)


def named(number):
    """Return a record whose subject is its own."""
    title = f"Survey of {chr(97 + number % 26) * (1 + number // 26)}-moss"
    return {**record(number), "title": title, "notes": title}


def record(number, *, chinese=False):
    source = "taiwan" if chinese else "datagov"
    return {
        "id": f"{source}/{number}",
        "source": source,
        "language": "zh" if chinese else "en",
        "family": f"{source}:{number}",
        "publisher": "Fern Office",
        "license": "CC0",
        "usable": True,
        "title": f"Survey of tidal algae, part {number}",
        "notes": "All about tidal algae.",
    }


class WriteTests(unittest.TestCase):
    def test_a_good_message_gets_its_answer(self):
        model = Speaker({"message": "tidal algae from  2016"})
        written, tries = write.write(model, PLAN)
        self.assertEqual([], tries)
        self.assertEqual("tidal algae from 2016", written["message"])
        self.assertEqual(
            '{"topic":"tidal algae","kind":"new_search",'
            '"roles":{"1":"include"}}',
            written["reply"],
        )

    def test_the_writer_hears_what_was_wrong(self):
        model = Speaker(
            None,
            {"message": "tidal algae"},
            {"message": "tidal algae from 2016, not 2015"},
        )
        written, tries = write.write(model, PLAN)
        self.assertIsNone(written)
        troubles = [one["trouble"] for one in tries]
        self.assertEqual(
            [
                "there is no message",
                "these words are missing: 2016",
                "it has another condition: 2015",
            ],
            troubles,
        )
        value, seed = model.asked[2]
        self.assertEqual(
            (troubles[1], 2), (value["your last try failed"], seed)
        )

    def test_a_condition_that_the_site_does_not_find(self):
        phrase = {**PLAN["phrases"][0], "field": "place", "values": ["x"]}
        with self.assertRaisesRegex(ValueError, "no place condition"):
            write.roles({"phrases": [phrase]}, {}, "")

    def test_words_that_the_site_does_not_look_at(self):
        life = {**PLAN, "pattern": "- > subject life_year:moved"}
        chinese = {**PLAN, "language": "zh"}
        for one, message, trouble in (
            (PLAN, "給我 tidal algae 2016", "not in English"),
            (chinese, "give me tidal algae 2016", "not in Chinese"),
            (PLAN, "2016, not tidal algae", "refuses the subject"),
            (life, "tidal algae in 2016", "about the writer"),
        ):
            with (
                self.subTest(message),
                self.assertRaisesRegex(ValueError, trouble),
            ):
                write.check_words(one, message)
        write.check_words(chinese, "tidal algae 2016")
        write.check_words(life, "I moved in 2016, tidal algae please")

    def test_another_search_is_refused(self):
        want = {**PLAN["want"], "search": {"topic": "tidal algae"}}
        with self.assertRaisesRegex(ValueError, "differ in: time"):
            write.answer({**PLAN, "want": want}, "tidal algae from 2016")

    def test_what_happens_to_the_filters_in_force(self):
        year = {"start": "2016", "end": "2016"}
        xml, both = {"include": ["XML"]}, {"include": ["XML", "CSV"]}
        labels = {"period": "time", "file format": "formats"}
        before = {"topic": "algae", "time": year, "formats": xml}
        cases = [
            ("refine", {"time": year, "formats": both}, "keep keep"),
            ("refine", {"formats": {"include": ["CSV"]}}, "remove remove"),
            ("new_search", {"time": year}, "keep remove"),
            ("record_question", {}, "keep keep"),
        ]
        with mock.patch.object(write.site, "limits", lambda _: labels):
            for kind, after, said in cases:
                want = {"kind": kind, "search": after}
                one = {"search": before, "earlier": [], "want": want}
                found = write.limits(one, None)
                self.assertEqual(said, " ".join(found.values()), kind)
            earlier = {"earlier": [{"topic": "moss", "time": year}]}
            for kind, said in (("refine", "keep"), ("new_search", "remove")):
                want = {"kind": kind, "search": {"topic": "fern"}}
                one = {"search": {"topic": "moss"}, "want": want, **earlier}
                self.assertEqual(said, write.limits(one, None)["period"])

    def test_differences_name_the_place(self):
        one = site_stand_in.State(topic="a", place="county:1")
        two = site_stand_in.State(topic="b", place="prefer:1")
        self.assertEqual(["place", "topic"], write.differences(one, two))


class BlindTests(unittest.TestCase):
    def test_the_same_understanding(self):
        self.assertEqual([], blind.disagreements(PLAN, READ))

    def test_every_difference_has_a_name(self):
        other = {**READ, "last": "2016-05", "formats": ["CSV", "smell"]}
        other |= {"demands": ["files to download"], "dataset": 1}
        other |= {"language": "French", "refused": ["2015"]}
        self.assertEqual(
            ["last", "language", "formats", "refused", "demands", "dataset"],
            blind.disagreements(PLAN, other),
        )
        self.assertEqual(["no reply"], blind.disagreements(PLAN, None))
        counted = {**READ, "asks_for": "how many datasets"}
        self.assertEqual(["asks_for"], blind.disagreements(PLAN, counted))

    def test_a_question_about_the_page(self):
        want = {**PLAN["want"], "kind": "record_question", "record": 2}
        one = {**PLAN, "want": want}
        read = {**READ, "asks_for": "something about one shown dataset"}
        self.assertEqual(["dataset"], blind.disagreements(one, read))
        self.assertEqual([], blind.disagreements(one, {**read, "dataset": 2}))

    def test_a_second_look_has_all_answers_in_the_prompt(self):
        want = {**PLAN["want"], "kind": "count"}
        counted = {**READ, "asks_for": "how many datasets"}
        model = mock.Mock(ask=mock.Mock(side_effect=[READ, counted]))
        read = blind.read(model, {**PLAN, "want": want}, "how many are there?")
        self.assertEqual((counted, []), read)
        prompts = [call.args[0] for call in model.ask.call_args_list]
        self.assertEqual([False, True], ["- how many" in p for p in prompts])

    def test_only_a_rule_that_was_missing_gets_a_second_look(self):
        chinese = {**PLAN["want"]["search"], "topic": "潮間帶海藻"}
        until = {**PLAN["want"]["search"], "time": {"end": "2016"}}
        for search, read, twice in (
            ({}, {"demands": ["files to download"]}, True),
            (chinese, {"subject": "tidal algae"}, True),
            (chinese, {"subject": "海藻"}, False),
            (chinese, {"subject": None}, False),
            (until, {"first": None, "last": "2015"}, True),
            (until, {"first": None, "last": None}, False),
            ({}, {"place": "Oslo"}, False),
            ({}, {}, False),
        ):
            search = search or PLAN["want"]["search"]
            one = {**PLAN, "want": {**PLAN["want"], "search": search}}
            value = {**READ, **read}
            names = blind.disagreements(one, value)
            with self.subTest(search=search, read=read):
                found = blind.wasnt_told(one, value, names)
                self.assertEqual(twice, found)

    def test_a_question_about_the_whole_list(self):
        want = {**PLAN["want"], "kind": "record_question", "record": None}
        one = {**PLAN, "want": want, "pattern": "+ > these"}
        read = {**READ, "asks_for": blind.ASKS_LIST}
        self.assertEqual([], blind.disagreements(one, read))
        this = {**one, "pattern": "+ > this"}
        self.assertEqual(["asks_for"], blind.disagreements(this, read))

    def test_a_subject_needs_all_its_words(self):
        for said, before, same in (
            ("algae, tidal", "", True),
            ("survey of tidal algae", "", True),
            ("algae", "", False),
            ("tidal algae and moss", "moss", False),
        ):
            plan_ = {**PLAN, "search": {"topic": before} if before else {}}
            found = blind.disagreements(plan_, {**READ, "subject": said})
            self.assertEqual([] if same else ["subject"], found, said)

    def test_spaces_count_only_between_english_words(self):
        for left, right, same in (
            ("hot dog", "hotdog", False),
            ("Hot  dog ", "hot dog", True),
            ("PM2.5 監測", "PM2.5監測", True),
            ("河川 水質", "河川水質", True),
        ):
            self.assertEqual(same, shown.same_text(left, right), left)

    def test_the_page_has_no_answer(self):
        search = {"topic": "moss", "place": "prefer:10015", "licence": {}}
        one = {**PLAN, "search": search, "shown": ["A", "B"]}
        model = Speaker(READ)
        blind.read(model, one, "tidal algae")
        page = model.asked[0][0]["page"]
        self.assertEqual("Hualien", page["search"]["place"])
        self.assertNotIn("facts", json.dumps(model.asked[0][0]))


class SubjectTests(unittest.TestCase):
    def test_a_phrase_has_to_stand_in_the_record(self):
        row = record(1)
        self.assertIsNone(subjects.wrong(PHRASES, row))
        other = {**PHRASES, "subject": "river algae"}
        self.assertEqual("not in the record", subjects.wrong(other, row))
        self.assertEqual("no reply", subjects.wrong(None, row))
        self.assertEqual(
            "shape", subjects.wrong({**PHRASES, "part": "since 2016"}, row)
        )
        self.assertEqual(
            "says it twice", subjects.wrong({**PHRASES, "part": "algae"}, row)
        )

    def test_a_family_is_drawn_once_and_keeps_its_split(self):
        pool = [record(n % 40, chinese=n % 2 == 0) for n in range(80)]
        found = subjects.drawn(pool, {"train": 8, "choose": 2, "test": 2})
        families = [row["family"] for row in found]
        self.assertEqual(len(families), len(set(families)))
        self.assertTrue(found)
        for row in found:
            self.assertIn(subjects.split_of(row["family"]), plan.SPLITS)

    def test_only_an_office_is_a_publisher(self):
        def reading(turn):
            office = mock.Mock(field="publisher", values=turn.publishers)
            return mock.Mock(condition_mentions=[office])

        names = (
            "Bureau of Rivers",
            "Fern Office Harvest Source",
            "Ada Example",
            "Not provided",
            "River Protection Agency",
        )
        pool = [{**record(1), "publisher": name} for name in names]
        with mock.patch.object(subjects.site, "reading", reading):
            found = subjects.publishers(pool)
        self.assertEqual(
            {False: ["Bureau of Rivers", "River Protection Agency"], True: []},
            found,
        )


class ScoreTests(unittest.TestCase):
    MESSAGE = "tidal algae from 2016"

    def reply(self, **changes):
        said = {
            "topic": "tidal algae",
            "kind": "new_search",
            "roles": {"1": "include"},
        }
        return json.dumps(said | changes)

    def test_a_right_reply(self):
        got = score.judged(PLAN, self.MESSAGE, self.reply())
        self.assertEqual((True, [], 0, 0), tuple(got.values()))

    def test_what_a_wrong_reply_changes(self):
        got = score.judged(
            PLAN, self.MESSAGE, self.reply(topic="algae", roles={"1": "topic"})
        )
        self.assertEqual((False, ["time", "topic"], 0, 1), tuple(got.values()))
        want = {**PLAN["want"], "search": {"topic": "tidal algae"}}
        got = score.judged(
            {**PLAN, "want": want}, self.MESSAGE, self.reply(kind="count")
        )
        self.assertEqual((False, ["time", "kind"], 1, 0), tuple(got.values()))

    def test_a_question_about_the_page(self):
        want = {**PLAN["want"], "kind": "record_question", "record": 2}
        one = {**PLAN, "want": want, "shown": ["A", "B"]}
        said = self.reply(kind="record_question", record=2, roles={})
        self.assertTrue(score.judged(one, self.MESSAGE, said)["right"])
        said = self.reply(kind="record_question", record=1, roles={})
        self.assertFalse(score.judged(one, self.MESSAGE, said)["right"])

    def test_a_broken_reply_is_wrong(self):
        got = score.judged(PLAN, "tidal algae from 2015", self.reply())
        self.assertEqual((False, ["time"], 1, 1), tuple(got.values()))
        got = score.judged(PLAN, self.MESSAGE, "null")
        self.assertEqual(["no answer"], got["differ"])

    def test_two_models(self):
        yes = {"right": True, "family": "x"}
        no = {"right": False, "family": "x"}
        first = {"a": yes, "b": yes, "c": no}
        second = {"a": no, "b": yes, "c": yes}
        self.assertEqual(
            {"repaired": 1, "broken": 1, "chance": 1.0},
            compare.compared(first, second),
        )
        with self.assertRaisesRegex(ValueError, "different turns"):
            compare.compared(first, {"a": yes})

    def test_turns_of_one_family_count_as_one(self):
        def turns(right, families):
            return {
                str(n): {"right": right, "family": n % families}
                for n in range(10)
            }

        for families, low, high in ((10, 0, 0.01), (1, 0.99, 1)):
            found = compare.chance(
                turns(True, families), turns(False, families)
            )
            self.assertTrue(low <= found <= high, found)


class MakeTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        lines = "".join(json.dumps(named(n)) + "\n" for n in range(80))
        (self.folder / "pool.jsonl").write_text(lines)
        few = dict.fromkeys(plan.SPLITS, 6)
        among = [("first", "- > subject year", False)]
        office = {False: ["Fern Office"], True: []}
        for patch in (
            mock.patch.object(server.Model, "_check"),
            mock.patch.object(server.Model, "ask", self.say),
            mock.patch.object(plan, "patterns", lambda *_: among),
            mock.patch.object(subjects, "publishers", lambda _: office),
            mock.patch.object(plan, "wanted", lambda: few),
            mock.patch.object(
                make, "_publishers", lambda _: Everywhere(office[False])
            ),
            mock.patch.dict("os.environ", ANSWER_ADDRESS="http://nowhere"),
        ):
            self.enterContext(patch)

    @staticmethod
    def say(_model, system, value, _fields, **_seed):
        if system == subjects.SYSTEM:
            subject = value["title"].removeprefix("Survey of ")
            return {**PHRASES, "subject": subject}
        if system == blind.SYSTEM:
            return READ
        return {"message": " ".join(value["keep_these_words"])}

    def run_program(self, program, *words):
        """Run a command, and return what it prints."""
        shown = io.StringIO()
        with (
            contextlib.redirect_stdout(shown),
            mock.patch("sys.argv", ["program", *words]),
        ):
            program.main()
        return shown.getvalue()

    def turns(self):
        """Make the turns. The second model only confirms the training."""

        def read(_model, one, _message):
            right = one["name"].startswith("train")
            return READ, [] if right else ["subject"]

        with mock.patch.object(blind, "read", read):
            for step in make.STEPS:
                shown = self.run_program(make, step, str(self.folder))
        return shown

    def test_all_steps_one_after_another(self):
        self.assertIn('"train": 1', self.turns())
        row = server.rows(self.folder / "turns-train.jsonl")[0]
        self.assertEqual("c0ffee", row["product"])
        self.assertRegex(row["subjects"][0], "^[a-z]+-moss$")

    def test_nothing_is_planned_without_wordings(self):
        folder = str(self.folder)
        with mock.patch.object(settings, "WORDINGS", {}):
            for program, *words in (
                (make, "write", folder),
                (again, folder, str(self.folder / "new")),
                (score, folder, "train", "one"),
            ):
                with self.assertRaisesRegex(SystemExit, "no patterns"):
                    self.run_program(program, *words)

    def test_files_of_other_turns_are_refused(self):
        self.turns()
        folder, path = str(self.folder), self.folder / "written.jsonl"
        text = path.read_text()
        path.write_text(text.replace("-moss 2", "-moss, 2"))
        with self.assertRaisesRegex(ValueError, "run blind"):
            self.run_program(make, "rows", folder)
        path.write_text(text)
        another = mock.patch.dict(TURNS["product"], commit="beef")
        with another, self.assertRaisesRegex(ValueError, "run write"):
            self.run_program(make, "rows", folder)

    def test_two_answers_to_one_request(self):
        with mock.patch.dict(plan.TURNS["draw"], twins=1.0):
            self.turns()
        fates = json.loads((self.folder / "counts-fates.json").read_text())
        self.assertIn("the same request has another answer", str(fates))

    def test_two_runs_at_a_time(self):
        with (self.folder / ".lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with self.assertRaises(BlockingIOError):
                self.run_program(make, "rows", str(self.folder))

    def test_requests_without_an_answer_are_asked_again(self):
        def busy(model, *_, **_seed):
            model.missed += 1
            raise server.NoAnswer

        with (
            mock.patch.object(server.Model, "ask", busy),
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as end,
        ):
            self.run_program(make, "subjects", str(self.folder))
        self.assertEqual(make.ASK_AGAIN, end.exception.code)

    def test_a_turn_waits_for_a_version_that_can_read_it(self):
        among = [("one", "year > drop_time", False)] * 4
        with mock.patch.object(plan, "patterns", lambda *_: among):
            self.turns()
        fates = json.loads((self.folder / "counts-fates.json").read_text())
        waiting = "waits for a version with limits"
        self.assertTrue(any(waiting in one for one in fates.values()))
        found = server.rows(self.folder / "plans.jsonl")
        later = [one for one in found if one["needs"]]
        self.assertTrue(later)
        names = {one["name"] for one in found}
        for one in later:
            self.assertIn(one["name"].removesuffix("-later"), names)

    def render(self, *words):
        """Give the turns the requests of a version that asks for more."""
        new, old_prompt = self.folder / "new", write.site.prompt

        def prompt(turn, read):
            asked = old_prompt(turn, read)
            asked.schema["properties"]["limits"] = {}
            return asked._replace(system="read all of it")

        with mock.patch.multiple(
            write.site,
            prompt=prompt,
            limits=lambda _: {"period": "time"},
            CAN=frozenset({"names", "limits", "replace"}),
        ):
            self.run_program(again, str(self.folder), str(new), *words)
        return new

    def test_a_later_version_gets_the_same_turns(self):
        self.turns()
        new = self.render()
        old, row = (
            server.rows(folder / "turns-train.jsonl")[0]
            for folder in (self.folder, new)
        )
        self.assertEqual(old["message"], row["message"])
        self.assertEqual("read all of it", row["system"])
        self.assertEqual(again.TURNS["product"]["again"], row["product"])
        self.assertEqual({"period"}, {*json.loads(row["reply"])["limits"]})
        lost = json.loads((new / "counts-again.json").read_text())["lost"]
        self.assertEqual({"train": {}, "choose": {}, "test": {}}, lost)

    def test_turns_that_waited_come_in(self):
        among = [("one", "year > drop_time", False)] * 4
        with mock.patch.object(plan, "patterns", lambda *_: among):
            self.turns()
        plans = server.rows(self.folder / "plans.jsonl")
        waiting = {one["name"] for one in plans if one["needs"]}
        path, said = self.folder / "written.jsonl", {"message": "any year"}
        found = [
            {**row, "written": said} if row["name"] in waiting else row
            for row in server.rows(path)
        ]
        files.save(path, found)

        def alone(_fates, one):
            return export.USED if one["name"] in waiting else "old"

        with mock.patch.object(export.Fates, "alone", alone):
            new = self.render("--waiting")
        names = [r["name"] for r in server.rows(new / "candidates.jsonl")]
        self.assertEqual(waiting, {*names})
        self.assertTrue((new / "turns-test-waiting.jsonl").exists())

    def test_a_turn_that_this_version_reads_in_another_way(self):
        row = {"name": "a", "message": "tidal algae 2016"}
        kept, _ = again.again({"a": PLAN}, [row])
        self.assertEqual(1, len(kept))
        kept, why = again.again({"a": PLAN}, [{**row, "message": "2016"}])
        self.assertEqual([], kept)
        self.assertEqual({"these words are missing": 1}, why)

    def test_two_models_get_their_scores(self):
        self.turns()
        row = server.rows(self.folder / "turns-train.jsonl")[0]
        words = str(self.folder), "train"
        right = json.loads(row["reply"])
        with mock.patch.object(server.Model, "send", lambda *_: right):
            shown = self.run_program(
                score, *words, "one", "--model=m", "--digest=d"
            )
        self.assertIn('"right": 1', shown)
        replies = self.folder / "replies.jsonl"
        said = {"name": row["name"], "reply": "no JSON"}
        replies.write_text(json.dumps(said) + "\n")
        words = *words, "two", "--replies", str(replies)
        shown = self.run_program(score, *words, "--against=one")
        self.assertIn('"right": 0', shown)
        self.assertIn('"broken": 1', shown)
        replies.write_text('{"name": "of another file"}\n')
        with self.assertRaisesRegex(ValueError, "other turns"):
            self.run_program(score, *words)

    def test_roles_that_are_no_object_stay_as_they_are(self):
        schema = {"properties": {"roles": {"properties": {"1": {}}}}}
        for reply in ('{"roles": "1"}', '{"roles": []}'):
            self.assertEqual(reply, score.filled(reply, schema))

    def test_a_free_reply_gets_the_fields_of_its_schema(self):
        roles = {"properties": {"1": {}}}
        schema = {"properties": {"topic": {}, "record": {}, "roles": roles}}
        said = '{"topic":"moss","roles":{"1":"include","2":"topic"},"more":1}'
        self.assertEqual(
            {"topic": "moss", "record": None, "roles": {"1": "include"}},
            json.loads(score.filled(said, schema)),
        )
        for reply, form in (("[", schema), (said, {"anyOf": [schema]})):
            self.assertEqual(reply, score.filled(reply, form))


if __name__ == "__main__":
    unittest.main()
