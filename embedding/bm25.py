"""Rank the catalog with the keyword search of the question set in #499."""

import math
import re
import unicodedata
from collections import Counter, defaultdict

HAN = (
    "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
    "\U00020000-\U0002ebef\U0002ebf0-\U0002ee5f"
    "\U0002f800-\U0002fa1f\U00030000-\U000323af"
)
TOKEN_RUN = re.compile(rf"(?P<han>[{HAN}]+)|[a-z][a-z0-9]*|[0-9]+")


def tokens(text):
    """Split into words, numbers and overlapping pairs of Han characters."""
    text = unicodedata.normalize("NFKC", text or "").casefold()
    for match in TOKEN_RUN.finditer(text):
        run = match[0]
        if match.lastgroup == "han":
            yield from (run[i : i + 2] for i in range(len(run) - 1))
        else:
            yield run


def records(corpus, metadata):
    """Return the fields of each dataset, from the corpus if it has no record.

    Such a dataset has its title and its text, but no tags and no resources.
    """
    known = {record["id"]: record for record in metadata}
    for dataset in corpus["datasets"]:
        yield known.get(dataset["id"]) or {
            "id": dataset["id"],
            "title": dataset["title"],
            "notes": "\n".join(
                corpus["unique_chunks"][index] for index in dataset["chunks"]
            ),
            "tags": [],
            "resources": [],
        }


def values(record, field):
    if field == "resources":
        return [resource["name"] for resource in record[field]]
    return record[field] if field == "tags" else [record[field]]


class BM25:
    """Add up the BM25 scores of the fields, each with its own weight."""

    def __init__(self, catalog, settings):
        self.ids = {record["id"] for record in catalog}
        self.postings = defaultdict(list)
        k1, b = settings["k1"], settings["b"]
        for field, weight in settings["fields"].items():
            counts = {
                record["id"]: Counter(
                    term
                    for value in values(record, field)
                    for term in tokens(value)
                )
                for record in catalog
            }
            average = sum(map(Counter.total, counts.values())) / len(counts)
            frequency = Counter(
                term for terms in counts.values() for term in terms
            )
            for key, terms in counts.items():
                norm = (
                    k1 * (1 - b + b * terms.total() / average) if terms else 0
                )
                for term, count in terms.items():
                    found = frequency[term]
                    idf = math.log1p(
                        (len(counts) - found + 0.5) / (found + 0.5)
                    )
                    score = weight * idf * (k1 + 1) * count / (count + norm)
                    self.postings[term].append((key, score))

    def matches(self, query):
        """Rank the datasets that share a term with the query."""
        scores = Counter()
        for term in sorted(set(tokens(query))):
            for key, score in self.postings.get(term, ()):
                scores[key] += score
        return sorted(scores, key=lambda key: (-scores[key], key))

    def rank(self, query):
        """Rank all datasets. Those without a match have score 0."""
        found = self.matches(query)
        return found + sorted(self.ids.difference(found))
