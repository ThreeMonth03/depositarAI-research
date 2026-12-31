"""The request that the page of the question reader explains."""

import json
import re
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

PAGE = Path(__file__).parents[1] / "reader" / "page"
sys.path.insert(0, str(PAGE))

import question_reader  # noqa: E402

YEAR = ("period", "2019", ["unsure", "include"])


class RequestTests(unittest.TestCase):
    def test_a_first_search_needs_a_subject(self):
        _, user, schema = question_reader.request("rain gauges")
        self.assertEqual(json.loads(user)["search"], None)
        others, search = schema["anyOf"]
        self.assertEqual(search["properties"]["kind"]["enum"], ["new_search"])
        self.assertEqual(search["properties"]["topic"]["type"], "string")
        self.assertNotIn("new_search", others["properties"]["kind"]["enum"])

    def test_a_number_can_be_left_out(self):
        _, user, schema = question_reader.request("rain in 2019", {2: YEAR})
        self.assertEqual(["2"], [*json.loads(user)["conditions"]])
        self.assertEqual(["2"], schema["properties"]["roles"]["required"])

    def test_a_condition_is_enough_for_a_search(self):
        _, user, schema = question_reader.request("2019", [YEAR])
        self.assertEqual(json.loads(user)["conditions"]["1"]["phrase"], "2019")
        roles = schema["properties"]["roles"]
        self.assertEqual(
            roles["properties"]["1"]["enum"], ["unsure", "include"]
        )

    def test_a_question_can_name_a_dataset_on_the_page(self):
        page = {"search": {"subject": "rain"}, "shown": ["Rain", "May"]}
        for numbered, numbers in ((False, [1, 2]), (True, None)):
            _, user, schema = question_reader.request(
                "who made it", numbered=numbered, **page
            )
            self.assertEqual(json.loads(user)["shown"]["2"], "May")
            held = schema["properties"]
            self.assertIn("record_question", held["kind"]["enum"])
            named = held.get("record", {"anyOf": [0, {}]})["anyOf"][1]
            self.assertEqual(numbers, named.get("enum"))

    def test_filters_and_earlier_searches_get_an_answer(self):
        system, user, schema = question_reader.request(
            "back to the first",
            search={"subject": "rain", "place": "x"},
            open_filters=["place"],
            earlier=[{"subject": "wind"}, {"subject": "snow"}],
        )
        self.assertIn("back_to is the number", system)
        self.assertEqual(json.loads(user)["earlier"]["2"]["subject"], "snow")
        held = schema["properties"]
        self.assertEqual(held["back_to"]["anyOf"][1]["enum"], [1, 2])
        self.assertEqual([*held["limits"]["properties"]], ["place"])


class ExampleTests(unittest.TestCase):
    def test_the_example_builds_three_requests(self):
        """Run the code of the page, with a server that only listens."""
        page = (PAGE / "README.md").read_text("utf-8")
        code = re.search(r"```python\n(.*?)```", page, re.DOTALL)[1]
        asked = []

        def create(**request):
            asked.append(request)
            said = types.SimpleNamespace(content="{}")
            choice = types.SimpleNamespace(message=said)
            return types.SimpleNamespace(choices=[choice])

        client = mock.MagicMock()
        client.chat.completions.create = create
        openai = types.SimpleNamespace(OpenAI=lambda **_options: client)
        with (
            mock.patch.dict(sys.modules, {"openai": openai}),
            mock.patch("builtins.print") as shown,
        ):
            exec(compile(code, "example", "exec"), {})  # noqa: S102
        self.assertEqual(shown.call_count, 3)
        users = [json.loads(one["messages"][1]["content"]) for one in asked]
        self.assertEqual([len(one["shown"]) for one in users], [0, 3, 3])
        self.assertEqual({one["reasoning_effort"] for one in asked}, {"none"})


if __name__ == "__main__":
    unittest.main()
