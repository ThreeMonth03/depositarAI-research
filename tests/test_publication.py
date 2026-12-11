import unittest

from scripts.ci import publication


class PublicationTests(unittest.TestCase):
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
