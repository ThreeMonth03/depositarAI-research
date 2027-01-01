"""The client of the local models, without a server."""

import json
import tempfile
import unittest
import urllib.error
from email.message import Message
from pathlib import Path
from unittest import mock

import site_stand_in  # noqa: F401 (it names the wordings of the tests)

from reader.turns import server

MODEL = {"model": "small:1b", "digest": "d1", "think": False}
FIELDS = {"message": {"type": "string"}}


def reply(value, reason="stop"):
    content = value if isinstance(value, str) else json.dumps(value)
    return {"message": {"content": content}, "done_reason": reason}


class ServerTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name, "asked.jsonl")
        self.asked = []

    def model(self, answers, digest="d1"):
        """Return a model whose server gives these answers in turn."""
        answers = iter(answers)

        def call(_, path, data=None):
            if path == "api/tags":
                return {"models": [{"name": "small:1b", "digest": digest}]}
            self.asked.append(json.loads(data))
            found = next(answers)
            if isinstance(found, Exception):
                raise found
            return found

        patch = mock.patch.object(server.Model, "_call", call)
        patch.start()
        self.addCleanup(patch.stop)
        return server.Model(MODEL, self.path, "http://nowhere")

    def test_a_question_is_asked_once(self):
        first = self.model([reply({"message": "hello"})])
        for _ in range(2):
            self.assertEqual(
                {"message": "hello"}, first.ask("s", {"a": 1}, FIELDS)
            )
        again = self.model([])
        self.assertEqual(
            {"message": "hello"}, again.ask("s", {"a": 1}, FIELDS)
        )
        self.assertEqual(1, len(self.asked))
        self.assertEqual(["message"], self.asked[0]["format"]["required"])

    def test_another_seed_is_another_question(self):
        model = self.model([reply({"message": "a"}), reply({"message": "b"})])
        texts = [model.ask("s", {}, FIELDS, seed=n)["message"] for n in (0, 1)]
        self.assertEqual(["a", "b"], texts)

    def test_an_unfinished_reply_is_none(self):
        model = self.model([reply({"message": "a"}, "length"), reply("no")])
        self.assertIsNone(model.ask("s", 1, FIELDS))
        self.assertIsNone(model.ask("s", 2, FIELDS))

    def test_the_program_waits_for_a_busy_server(self):
        model = self.model([OSError(), reply({"message": "a"})])
        with mock.patch.object(server.time, "sleep") as sleep:
            self.assertEqual({"message": "a"}, model.ask("s", 1, FIELDS))
        sleep.assert_called_once_with(server.PAUSES[0])

    def test_a_request_that_the_server_refuses_ends_nothing(self):
        refused = urllib.error.HTTPError("", 400, "", Message(), None)
        model = self.model([refused, reply({"message": "a"})])
        self.assertIsNone(model.ask("s", 1, FIELDS))
        self.assertEqual({"message": "a"}, model.ask("s", 2, FIELDS))
        self.assertEqual(0, model.missed)

    def test_a_busy_server_is_no_answer(self):
        busy = urllib.error.HTTPError("", 503, "", Message(), None)
        tries = sum(pause <= server.MOST_REFUSED for pause in server.PAUSES)
        many = [busy] * (tries + 1)
        model = self.model([*many, reply({"message": "a"})])
        with mock.patch.object(server.time, "sleep"):
            with self.assertRaises(server.NoAnswer):
                model.ask("s", 1, FIELDS)
            self.assertFalse(self.path.exists())
            self.assertEqual({"message": "a"}, model.ask("s", 1, FIELDS))
        self.assertEqual(1, model.missed)

    def test_a_server_that_stays_away_ends_the_run(self):
        many = (len(server.PAUSES) + 1) * server.MOST_MISSED
        model = self.model([OSError()] * many)
        with mock.patch.object(server.time, "sleep"):
            for number in range(1, server.MOST_MISSED):
                with self.assertRaises(server.NoAnswer):
                    model.ask("s", number, FIELDS)
            with self.assertRaises(OSError):
                model.ask("s", 0, FIELDS)
        self.assertFalse(self.path.exists())

    def test_without_a_server_there_are_the_kept_replies(self):
        self.model([reply({"message": "a"})]).ask("s", 1, FIELDS)
        kept = server.Model(MODEL, self.path, server.NO_SERVER)
        self.assertEqual({"message": "a"}, kept.ask("s", 1, FIELDS))
        with self.assertRaises(server.NoAnswer):
            kept.ask("s", 2, FIELDS)

    def test_a_reply_of_another_shape_is_none(self):
        for value in ({"other": "a"}, {"message": 7}, {"message": None}):
            with self.subTest(value):
                model = self.model([reply(value)])
                self.assertIsNone(model.ask("s", str(value), FIELDS))

    def test_a_value_fits_its_schema(self):
        words = {"type": "array", "items": {"enum": ["a"]}, "maxItems": 1}
        for value, rule, good in (
            (None, {"type": ["string", "null"]}, True),
            (True, {"type": "integer"}, False),
            ("abc", {"type": "string", "maxLength": 2}, False),
            (["a"], words, True),
            (["a", "a"], words, False),
            (["b"], words, False),
        ):
            with self.subTest(value):
                self.assertEqual(good, server.fits(value, rule))

    def test_a_file_that_was_cut_off_is_refused(self):
        self.path.write_bytes(b'{"a": 1}\n{"a"')
        with self.assertRaisesRegex(ValueError, "cut off"):
            server.finished(self.path)

    def test_another_model_is_refused(self):
        with self.assertRaisesRegex(ValueError, "pinned"):
            self.model([], digest="d2")

    def test_a_cut_line_does_not_count(self):
        self.path.write_bytes(b'{"a": 1}\n{"a": ')
        self.assertEqual([{"a": 1}], server.rows(self.path))
        self.assertEqual(b'{"a": 1}\n', self.path.read_bytes())


if __name__ == "__main__":
    unittest.main()
