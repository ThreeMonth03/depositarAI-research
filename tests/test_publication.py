import contextlib
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts.ci import publication


def commit(directory, files):
    for name, content in files.items():
        (Path(directory) / name).write_text(content)
    for command in (
        ["init", "-q"],
        ["add", "-A"],
        [
            *("-c", "user.name=Fixture"),
            *("-c", "user.email=fixture@example.test"),
            *("commit", "-q", "-m", "Fixture"),
        ],
    ):
        subprocess.run(["git", "-C", directory, *command], check=True)


class PublicationTests(unittest.TestCase):
    def test_only_a_package_version_may_look_like_an_address(self):
        number = ".".join(("10", "3", "7", "77"))
        version = f'version = "{number}"\n'
        wheel = f"https://files.pythonhosted.org/any/b-{number}-py3-any.whl\n"
        home = "/" + "home/fixture"
        cases = (
            ("uv.lock", version + wheel, 0),
            ("notes.md", version, 1),
            ("notes.md", wheel, 1),
            ("uv.lock", f'registry = "https://{number}"\n', 1),
            ("uv.lock", f'version = "{number}" # {number}\n', 1),
            ("uv.lock", wheel.replace("org/any", f"org/{number}"), 1),
            ("uv.lock", wheel.replace("files.python", "files.other"), 1),
            ("uv.lock", f'version = "{home}"\n', 1),
            ("uv.lock", 'version = "fixture.private.' + 'lan"\n', 1),
            (
                "uv.lock",
                wheel.replace("any/b", "fixture.private." + "lan/b"),
                1,
            ),
        )
        for name, content, failures in cases:
            with (
                self.subTest(name=name, content=content),
                tempfile.TemporaryDirectory() as directory,
                contextlib.chdir(directory),
            ):
                commit(directory, {name: content})
                self.assertEqual(len(publication.scan("HEAD", "")), failures)

    def test_publication_rules(self):
        for suffix in publication.DATA_SUFFIXES + (b".Tar.Gz",):
            with self.subTest(suffix=suffix):
                self.assertIsNotNone(
                    publication.path_violation(b"sample" + suffix, 10)
                )
        self.assertIsNone(
            publication.path_violation(b"report.md", publication.MAX_BYTES)
        )
        self.assertIsNotNone(
            publication.path_violation(b"report.md", publication.MAX_BYTES + 1)
        )
        blocked = (
            b"/" + b"home/fixture",
            b"/" + b"lab_ui_home/fixture",
            b".".join((b"10", b"0", b"0", b"0")),
            b".".join((b"172", b"16", b"0", b"0")),
            b".".join((b"172", b"31", b"255", b"255")) + b".",
            b".".join((b"192", b"168", b"0", b"1")),
            b"PK\x03\x04",
            b"GGUF",
            b"payload\x00",
            b'{"cases": [{"turns": [{"query": "fixture"}]}]}',
            b'[{"query": "fixture", "document": {}, "negatives": []}]',
            b'[{"query": "fixture", "document": {}}]',
            b'["A synthetic question"]',
            b'{"key": "V001/1", "ranks": {"bm25": ["doc1"]}}\n',
            b'[{"key": "V001/1", "ranks": {}}]',
            b'{"turns": {"V001/1": {"undecidable": ["doc1"]}}}',
            b"# Qrels\n\nturn1 Q0 doc1 1\n",
            b"/" + b"etc/fixture.conf",
            b":".join((b"fd00", b"", b"1")),
            b"ssh " + b"user@example.test",
            b"ssh " + b"-Fconf",
            b"ssh " + b"-i key",
            b"ssh://" + b"fixture-host",
            b"fixture.private." + b"lan",
            b"/" + b"Users/fixture",
            b"C:" + b"\\Users\\fixture",
        )
        allowed = (
            b"reports/summary.md",
            b"https://github.com.evil.test/example/project/issues/7",
            b"https://example.test/",
            b"ssh://example.test/",
            b"/usr/bin/env",
            b"/dev/null",
            b":".join((b"2001", b"4860", b"", b"8888")),
            b".".join((b"172", b"15", b"255", b"255")),
            b".".join((b"172", b"32", b"0", b"0")),
            b".".join((b"192", b"168", b"256", b"1")),
        )
        for value in blocked:
            self.assertIsNotNone(publication.content_violation(value))
        for value in allowed:
            self.assertIsNone(publication.content_violation(value))
        self.assertIsNone(
            publication.path_violation(b"tests/fixtures/test.npy", 10)
        )
        self.assertIsNone(publication.content_violation(b"GGUF", fixture=True))
