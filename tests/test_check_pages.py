"""The check of both model pages, with small pages and stand-in programs."""

import contextlib
import hashlib
import io
import json
import os
import re
import runpy
import socket
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

from embedding.prompts import document_prompt, query_prompt
from scopeft import public_check
from scripts import check_pages

ROOT = Path(__file__).parents[1]
FILTER = ROOT / "scopeft" / "page" / "README.md"
SEARCH = ROOT / "embedding" / "bv5" / "page" / "README.md"
SERVER = """#!{python}
import http.server, sys
class Answer(http.server.BaseHTTPRequestHandler):
    log_message = lambda *_: None
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(open(sys.argv[2]).read().encode())
port = int(sys.argv[sys.argv.index("--port") + 1])
http.server.HTTPServer(("localhost", port), Answer).serve_forever()
"""
PAGE = """
```sh
hf download threemonth03/{name} \\
  model.gguf --local-dir here
```
```sh
llama-server -m here/model.gguf \\
  --port {port}
```
```python
import os
from urllib.request import urlopen
text = urlopen("http://localhost:{port}/").read().decode()
print(text, os.getenv("HF_TOKEN"))
```
```text
The answer is 0.5000 None
```
Each number can differ by up to 0.002.
| `model.gguf` | `{digest}` |
"""


def blocks(page, kind):
    return [
        block
        for name, block in check_pages.BLOCK.findall(page.read_text("utf-8"))
        if name == kind
    ]


class CheckPagesTests(unittest.TestCase):
    def check(
        self,
        content="The answer is 0.5010",
        page=PAGE,
        published=False,
        **programs,
    ):
        """Follow two small pages, and return the exit code and the output."""
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            programs |= {"llama-server": SERVER.format(python=sys.executable)}
            programs |= {
                "python": f'#!/usr/bin/env sh\nexec {sys.executable} "$@"\n'
            }
            for program, text in programs.items():
                (root / program).write_text(text)
                (root / program).chmod(0o700)
            for name in check_pages.PAGES:
                folder = root / "pages" / name
                folder.mkdir(parents=True)
                (folder / "model.gguf").write_text(content)
                with socket.socket() as free:
                    free.bind(("localhost", 0))
                    port = free.getsockname()[1]
                digest = hashlib.sha256(b"The answer is 0.5010").hexdigest()
                (folder / "README.md").write_text(
                    page.format(name=name, port=port, digest=digest)
                )
            pages = root / "pages"
            web = {
                check_pages.ADDRESS.replace("NAME", name): pages / name
                for name in check_pages.PAGES
            }

            def answer(address, **_):
                if address in web:
                    return (web[address] / "README.md").open("rb")
                if address.startswith("file:") and not published:
                    return Path(address.removeprefix("file://")).open("rb")
                raise URLError("404")

            printed = io.StringIO()
            with (
                patch.object(check_pages.venv, "create"),
                patch.object(check_pages, "urlopen", side_effect=answer),
                patch.dict(
                    os.environ,
                    PATH=f"{root}:{os.defpath}",
                    HF_TOKEN="a secret",
                ),
                patch(
                    "sys.argv",
                    ["check", str(root / "new"), str(pages)][: 3 - published],
                ),
                contextlib.redirect_stdout(printed),
                self.assertRaises(SystemExit) as stopped,
            ):
                check_pages.main()
        return stopped.exception.code, printed.getvalue()

    def test_a_page_that_keeps_its_word_passes_without_an_account(self):
        code, printed = self.check()
        self.assertEqual(code, 0, printed)
        self.assertEqual(printed.count("right "), 4)
        self.assertNotIn("a secret", printed)

    def test_another_number_and_another_file_are_wrong(self):
        code, printed = self.check(content="The answer is 0.5030")
        self.assertEqual(code, 1)
        self.assertEqual(printed.count("WRONG"), 4)

    def test_without_ollama_its_lines_count_as_not_tried(self):
        page = PAGE + "```sh\nollama pull it\n```\n"
        with patch.object(check_pages.shutil, "which", return_value=None):
            code, printed = self.check(page=page)
        self.assertEqual(code, 1)
        self.assertEqual(printed.count("not tried"), 2)
        self.assertEqual(printed.count("WRONG"), 2)

    def test_ollama_gets_the_same_example_on_its_own_port(self):
        page = PAGE + (
            "```python\nprint('port 8080')\n```\n```text\nport 11434\n```\n"
            "```sh\nollama pull it\n```\n"
        )
        _, printed = self.check(page=page, ollama="#!/usr/bin/env sh\n")
        for name in check_pages.PAGES:
            self.assertIn(f"WRONG {name} port 8080", printed)
            self.assertIn(f"right {name} Ollama: port 11434", printed)

    def test_after_publishing_it_downloads_and_asks_for_our_links(self):
        ours = "https://github.com/ThreeMonth03/"
        page = PAGE + f"[a]({ours}missing#part) [b](https://x.example/missing)"
        download = (
            "#!/usr/bin/env sh\nset -eu\nmkdir here\n"
            "page=${2#threemonth03/}\n"
            'cp "../../pages/$page/model.gguf" here\n'
        )
        code, printed = self.check(page=page, published=True, hf=download)
        self.assertEqual(code, 1)
        self.assertEqual(printed.count("right "), 4, printed)
        self.assertEqual(printed.count("WRONG"), 2)
        self.assertEqual(printed.count(f"no page: {ours}missing\n"), 2)

    def test_after_a_failed_command_it_goes_on_with_the_next_page(self):
        code, printed = self.check(
            published=True, hf="#!/usr/bin/env sh\nexit 1\n"
        )
        self.assertEqual(code, 1)
        for name in check_pages.PAGES:
            self.assertIn(f"WRONG {name} This failed: bash -euc hf", printed)

    def test_only_numbers_may_differ(self):
        for printed, expected, good in (
            ("[0.6970, 0.4067]\n", "[0.6985, 0.4060]", True),
            ("[0.6970, 0.4067]\n", "[0.6995, 0.4067]", False),
            ("[0.4067, 0.6970]\n", "[0.6970, 0.4067]", False),
            ("search", "unsafe", False),
            ("", "0.6970", False),
        ):
            with self.subTest(printed=printed, expected=expected):
                self.assertEqual(
                    check_pages.agree(printed, expected, 0.002), good
                )


class RealPageTests(unittest.TestCase):
    def test_the_example_of_the_filter_asks_like_the_public_check(self):
        decisions = ["search", "out_of_scope", "out_of_scope", "unsafe"]
        texts = [json.dumps({"decision": name}) for name in decisions]
        sent = []

        def create(**request):
            sent.append(request)
            message = types.SimpleNamespace(content=texts[len(sent) - 1])
            choice = types.SimpleNamespace(message=message)
            return types.SimpleNamespace(choices=[choice])

        completions = types.SimpleNamespace(create=create)
        server = types.SimpleNamespace(
            chat=types.SimpleNamespace(completions=completions)
        )
        openai = types.SimpleNamespace(OpenAI=lambda **_: server)
        printed = io.StringIO()
        with (
            tempfile.TemporaryDirectory() as name,
            contextlib.chdir(name),
            patch.dict(sys.modules, openai=openai),
            contextlib.redirect_stdout(printed),
        ):
            Path("filter").symlink_to(FILTER.parent)
            Path("example.py").write_text(blocks(FILTER, "python")[0], "utf-8")
            runpy.run_path("example.py")
        self.assertEqual(printed.getvalue(), blocks(FILTER, "text")[0])

        replies = [
            io.BytesIO(json.dumps({"choices": [choice]}).encode())
            for choice in ({"message": {"content": text}} for text in texts)
        ]
        with patch("urllib.request.urlopen", side_effect=replies) as urlopen:
            for line in printed.getvalue().splitlines():
                decision, message = line.split(" | ")
                self.assertEqual(
                    public_check.decide("http://x/v1", "filter", message),
                    decision,
                )
        self.assertEqual(
            sent,
            [json.loads(call.args[0].data) for call in urlopen.call_args_list],
        )

    def test_the_examples_of_the_search_write_the_texts_of_the_study(self):
        first, second = blocks(SEARCH, "python")
        encoded = []

        class Model:
            def __init__(self, name):
                encoded.append(name)

            def encode(self, texts):
                encoded.append(texts)

            def similarity(self, *_):
                return "scores"

        library = types.SimpleNamespace(SentenceTransformer=Model)
        with (
            tempfile.TemporaryDirectory() as name,
            contextlib.chdir(name),
            patch.dict(sys.modules, sentence_transformers=library),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            Path("example.py").write_text(first, "utf-8")
            example = runpy.run_path("example.py")
        records = [
            {"title": record["title"], "text": record["notes"]}
            for record in example["records"]
        ]
        records = [document_prompt(record) for record in records]
        name, question, texts = encoded
        self.assertEqual(name, f"{check_pages.OWNER}/{check_pages.PAGES[1]}")
        self.assertEqual(question, query_prompt("臺北市的空氣品質"))
        self.assertEqual(texts, records)
        self.assertEqual(
            example["text"]({"notes": "雨"}),
            document_prompt({"title": "", "text": "雨"}),
        )
        for text in (question, *records):
            self.assertIn(json.dumps(text, ensure_ascii=False), second)

    def test_the_pages_name_the_weights_of_the_cards(self):
        for page, count in ((FILTER, 1), (SEARCH, 2)):
            card = (page.parents[1] / "MODEL_CARD.md").read_text("utf-8")
            found = check_pages.WEIGHTS.findall(page.read_text("utf-8"))
            self.assertEqual(len(found), count)
            for name, digest in found:
                with self.subTest(name=name):
                    self.assertIn(digest, card)
        self.assertTrue(re.search(r"by up to \d\.\d+", SEARCH.read_text()))


if __name__ == "__main__":
    unittest.main()
