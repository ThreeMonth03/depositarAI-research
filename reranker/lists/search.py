"""Make the list of twenty candidates that the site would rank.

The search is a small copy of the one on the site: BM25 over three fields and
our embedding model, each with both forms of the query, joined by reciprocal
rank fusion. The record that a query was written for gets no place that the
search didn't give it.

A list has only records in the language of its query. The pilot searched in
all of them. More than half of what the Chinese lists could teach was then to
put foreign records above those from Taiwan: a query without a place let a
city budget from Texas win. Our visitors don't mean that.
"""

import argparse
import json
import os
import re
from array import array
from collections import Counter
from pathlib import Path
from statistics import median

from search.catalog.query import normalize_query

from embedding import bm25
from embedding.artifacts import jsonl, private_directory, sha256, write_jsonl
from embedding.prompts import query_prompt
from reranker.lists.rank import ranked_by
from reranker.lists.settings import OTHER, SEARCH
from reranker.model import load_tokenizer, visible

# The stop words of the site's index.
STOP = frozenset(
    "a an and are at be but by for if into is it not of on or such that the "
    "their then there these they this to was will with".split()
)
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
FOREIGN = re.compile(r"[A-Za-z]+|[\u3040-\u30ff\uac00-\ud7af]")


def singular(word):
    """Join plurals with Harman's S-stemmer. The site has a full stemmer."""
    if word.endswith("ies") and not word.endswith(("eies", "aies")):
        return word[:-3] + "y"
    if word.endswith("es") and not word.endswith(("aes", "ees", "oes")):
        return word[:-1]
    if word.endswith("s") and not word.endswith(("us", "ss")):
        return word[:-1]
    return word


def words(text):
    for word in bm25.tokens(text):
        if word not in STOP:
            yield singular(word) if word.isascii() and len(word) > 3 else word


def is_chinese(text):
    """Decide as the site does which form of a query ranks a record."""
    return len(HAN.findall(text)) > len(FOREIGN.findall(text))


class Field:
    """Hold the BM25 weight of each word in one field of all records."""

    def __init__(self, texts):
        import numpy as np

        self.terms = {}
        columns = array("i"), array("i"), array("i")
        lengths = np.zeros(len(texts))
        for place, text in enumerate(texts):
            found = Counter(words(text))
            lengths[place] = found.total()
            for word, count in found.items():
                term = self.terms.setdefault(word, len(self.terms))
                for column, value in zip(
                    columns, (term, place, count), strict=True
                ):
                    column.append(value)
        terms, places, counts = (np.asarray(column) for column in columns)
        order = np.argsort(terms, kind="stable")
        self.places, counts = places[order], counts[order]
        self.starts = np.searchsorted(
            terms[order], np.arange(len(self.terms) + 1)
        )
        found = np.diff(self.starts)
        rarity = np.log1p((len(texts) - found + 0.5) / (found + 0.5))
        k1, b = SEARCH["k1"], SEARCH["b"]
        norm = k1 * (1 - b + b * lengths / lengths.mean())
        self.weights = (
            np.repeat(rarity, found) * counts / (counts + norm[self.places])
        )
        self.size = len(texts)

    def scores(self, query):
        import numpy as np

        total = np.zeros(self.size)
        for word in words(query):
            if (term := self.terms.get(word)) is not None:
                part = slice(self.starts[term], self.starts[term + 1])
                total[self.places[part]] += self.weights[part]
        return total


def first(scores, allowed):
    """Return the best places. Ties follow the order of the records."""
    import numpy as np

    scores = np.where(allowed, scores, 0)
    order = np.argsort(-scores, kind="stable")[: SEARCH["depth"]]
    return [int(place) for place in order if scores[place] > 0]


def fuse(rankings):
    """Join rankings as the site does. The best of each always gets in."""
    scores = Counter()
    for ranking in rankings:
        for rank, place in enumerate(ranking, 1):
            scores[place] += 1 / (SEARCH["constant"] + rank)
    order = sorted(scores, key=scores.__getitem__, reverse=True)
    chosen = {ranking[0] for ranking in rankings if ranking}
    for place in order:
        if len(chosen) == SEARCH["size"]:
            break
        chosen.add(place)
    return [place for place in order if place in chosen]


class Search:
    def __init__(self, records, vectors):
        import numpy as np

        self.fields = {
            name: Field([record[name] for record in records])
            for name in SEARCH["fields"]
        }
        counts = [record["chunks"] for record in records]
        self.starts = np.r_[0, np.cumsum(counts)[:-1]]
        self.vectors = vectors
        languages = np.asarray([record["language"] for record in records])
        self.allowed = {name: languages == name for name in OTHER}

    def keywords(self, text, allowed):
        import numpy as np

        text = normalize_query(text)
        return first(
            np.maximum.reduce(
                [
                    field.scores(text) * SEARCH["fields"][name]
                    for name, field in self.fields.items()
                ]
            ),
            allowed,
        )

    def meaning(self, vector, allowed):
        import numpy as np

        scores = np.maximum.reduceat(self.vectors @ vector, self.starts)
        return first(scores, allowed)

    def find(self, language, texts, vectors):
        """Search with each form of a query, the visitor's own form first."""
        allowed, rankings = self.allowed[language], []
        for text, vector in zip(texts, vectors, strict=True):
            rankings += [
                self.keywords(text, allowed),
                self.meaning(vector, allowed),
            ]
        return fuse(rankings)


def make(query, records, places, tokenizer):
    """Return a list with the text that ranks each record.

    A passage ends where the reranker stops reading. So the teacher and the
    judges can't decide by something that the reranker never sees.
    """
    found = [records[place] for place in places]
    candidates = []
    for record in found:
        topic = query["zh" if record["chinese"] else "en"]
        seen = visible(tokenizer, ranked_by(topic), record["passage"])
        candidates.append(
            {"id": record["id"], "topic": topic, "passage": seen}
        )
    ids = [record["id"] for record in found]
    place = ids.index(query["id"]) + 1 if query["id"] in ids else None
    return {**query, "source_place": place, "candidates": candidates}


def read_vectors(folder, weights):
    """Load the vectors only if this model made them from this pool."""
    import numpy as np

    receipt = next(jsonl(folder / "texts.receipt.jsonl"))
    expected = {
        "weights_sha256": sha256(weights),
        "inputs_sha256": sha256(folder / "texts.json"),
        "vectors_sha256": sha256(folder / "texts.npy"),
        "limit": SEARCH["document_tokens"],
    }
    if (
        expected["weights_sha256"] != SEARCH["embedding_sha256"]
        or not expected.items() <= receipt.items()
    ):
        raise ValueError("wrong vectors or embedding model")
    return np.load(folder / "texts.npy")


def slim(record):
    """Keep what the search needs. The whole pool wouldn't fit well."""
    text = " ".join([record["title"], *record["tags"], record["notes"]])
    names = (
        *("id", "source", "publisher", "language", "chunks", "passage"),
        *SEARCH["fields"],
    )
    return {
        **{name: record[name] for name in names},
        "chinese": is_chinese(text),
    }


def owner(record):
    return record["source"], record["publisher"]


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="the folder of pool.jsonl")
    parser.add_argument("weights", type=Path, help="embedding checkpoint")
    parser.add_argument("base", type=Path, help="folder of its base model")
    parser.add_argument("snapshot", type=Path, help="the reranker's tokenizer")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    args = parser.parse_args()
    from embedding.encode import encode, load

    folder = private_directory(args.folder)
    documents = read_vectors(folder, args.weights)
    queries = list(jsonl(folder / "queries.jsonl"))
    if len(queries) == 0:
        raise ValueError("no queries")
    encoder = load(args.weights, args.base, args.device)
    texts = [
        row[form]
        for row in queries
        for form in (row["language"], OTHER[row["language"]])
    ]
    vectors = encode(
        encoder, list(map(query_prompt, texts)), 32, SEARCH["query_tokens"]
    )
    records = [slim(record) for record in jsonl(folder / "pool.jsonl")]
    search, tokenizer = (
        Search(records, documents),
        load_tokenizer(args.snapshot),
    )
    held = {
        (row["source"], row["publisher"])
        for row in queries
        if row["split"] != "train"
    }
    lists = []
    for number, query in enumerate(queries):
        part = slice(2 * number, 2 * number + 2)
        places = search.find(query["language"], texts[part], vectors[part])
        if len(places) != SEARCH["size"]:
            raise ValueError("a list has too few records")
        if query["split"] == "train":
            # Nothing of a publisher that is kept for choosing or testing.
            places = [
                place for place in places if owner(records[place]) not in held
            ]
        lists.append(make(query, records, places, tokenizer))
    write_jsonl(folder / "lists.jsonl", lists)
    places = [row["source_place"] for row in lists]
    print(
        json.dumps(
            {
                "lists": len(lists),
                "pairs": sum(len(row["candidates"]) for row in lists),
                "source record among them": sum(map(bool, places)),
                "its median place": median(list(filter(None, places)) or [0]),
                "lists_sha256": sha256(folder / "lists.jsonl"),
            }
        )
    )


if __name__ == "__main__":
    main()
