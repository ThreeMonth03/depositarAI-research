"""The filter that keeps training turns away from unseen questions."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import site_stand_in  # noqa: F401 (it names the wordings of the tests)

from reader.turns import near

HELD = [
    "how many otters are near the harbour",
    "海岸漂流木 2016 花蓮",
    "改成 JSON",
]


def turn(name, message, *subjects):
    return {"name": name, "message": message, "subjects": subjects}


class NearTests(unittest.TestCase):
    def test_a_question_in_other_words_is_close(self):
        rows = [
            turn("a", "How many otters live near the old harbour?"),
            turn("b", "想找 2016 年花蓮的海岸漂流木", "海岸漂流木"),
            turn("c", "bakery opening hours in Tainan as CSV"),
        ]
        self.assertEqual(["a", "b"], sorted(near.close_turns(rows, HELD)))

    def test_short_texts_have_to_be_the_same(self):
        rows = [turn("a", "再給我 JSON"), turn("b", "改成 JSON")]
        found = near.close_turns(rows, HELD)
        self.assertEqual(["b"], list(found))
        self.assertEqual(1.0, found["b"]["close"])

    def test_a_text_of_common_words_can_be_the_same(self):
        self.assertIn(
            "a", near.close_turns([turn("a", "請問 有嗎")], ["請問有嗎"])
        )

    def test_a_subject_of_a_question_is_close(self):
        for subject in ("harbour otters", "漂流木", "海岸漂流木"):
            rows = [turn("a", "as CSV", "bakery prices", subject)]
            self.assertIn("a", near.close_turns(rows, HELD), subject)
        rows = [turn("a", "as CSV", "bakery prices", "漂流瓶信件")]
        self.assertFalse(near.close_turns(rows, HELD))

    def test_questions_come_from_json_and_from_lines(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "questions")
            path.write_text('[{"id": 1, "turns": [{"q": "otters"}, null]}]')
            self.assertEqual(["otters"], near.questions(path))
            path.write_text('{"q": "otters"}\n{"q": "moss"}\n')
            self.assertEqual(["otters", "moss"], near.questions(path))
            path.write_text("otters\n\nmoss\n")
            self.assertEqual(["otters", "moss"], near.questions(path))

    def test_the_program_never_prints_a_question(self):
        with tempfile.TemporaryDirectory() as folder:
            turns, held = Path(folder, "turns"), Path(folder, "held")
            rows = [turn("a", "how many otters near this harbour")]
            turns.write_text("".join(json.dumps(row) + "\n" for row in rows))
            held.write_text("\n".join(HELD))
            shown = io.StringIO()
            with redirect_stdout(shown), redirect_stderr(shown):
                near.main([str(turns), str(held)])
        self.assertIn('"close": 1.0', shown.getvalue())
        self.assertNotIn("otters", shown.getvalue())

    def test_turns_need_questions_to_compare_with(self):
        for words in (["turns"], []):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                near.main(words)


if __name__ == "__main__":
    unittest.main()
