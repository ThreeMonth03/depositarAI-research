"""Score the questions with and without a word of the title separately.

The authors of the questions had to avoid the words of the title in half of the
Chinese and mixed questions. Keyword search fails on those, so the result of
the fusion depends on their share. docs/PROTOCOL.md asks for both groups.

SET.toml is the file for embedding.score, or that for embedding.finals. The
rankings and the result are what these programs wrote in one run. The result
has the hash of the ranking file. For all questions together, this program must
get the means of the result. Otherwise it stops. It prints only means and
counts.
"""

import argparse
import json
import re
import tomllib
import unicodedata
from collections import Counter
from itertools import compress
from pathlib import Path

from embedding.artifacts import sha256
from embedding.bm25 import records
from embedding.holm import journaled
from embedding.inputs import read_json
from embedding.metrics import means
from embedding.score import QuestionSet, load_rankings

LANGUAGES = ("zh", "mixed")
# A word in more than 3% of all titles says little about one dataset.
COMMON = 0.03
STOP_WORDS = frozenset(
    "the and for with from data dataset datasets of in on to a an project "
    "report taiwan".split()
)


def words(text):
    """Return the pairs of Han characters and the longer Latin words."""
    text = unicodedata.normalize("NFKC", text).casefold()
    found = set(re.findall(r"[a-z]{3,}", text)) - STOP_WORDS
    for run in re.findall(r"[\u3400-\u9fff]+", text):
        found |= {run[i : i + 2] for i in range(len(run) - 1)}
    return found


def share_a_word(questions, catalog):
    """Say for each question whether it has a word of a title it asks for."""
    titles = {record["id"]: words(record["title"]) for record in catalog}
    seen = Counter(word for title in titles.values() for word in title)
    common = {w for w, count in seen.items() if count > COMMON * len(titles)}
    return [
        any(
            words(question["text"]) & titles[target] - common
            for target in question["targets"]
        )
        for question in questions
    ]


def result_means(result):
    """Map each system of a result file to its mean for all questions."""
    found = {"bm25": result["bm25"]["vector"]}
    for name, arm in result["arms"].items():
        found |= {name: arm["vector"], f"{name}+bm25": arm["fused"]}
    return {name: values["ndcg_at_10"] for name, values in found.items()}


def score_groups(questions, catalog, systems, result):
    """Return the mean nDCG@10 of each system in both groups."""
    if result["descriptive"] or result["set"] != questions.summary:
        raise ValueError("the result has other files, or is only descriptive")
    rows = {name: questions.score(ranks) for name, ranks in systems.items()}

    def average(chosen):
        return {
            name: means(list(compress(values, chosen)))["ndcg_at_10"]
            for name, values in rows.items()
        }

    if average([True] * len(questions.keys)) != result_means(result):
        raise ValueError("the rankings don't give the means of the result")
    shared = share_a_word(questions.questions, catalog)
    groups = {
        name: [
            question["language"] in LANGUAGES and has_word == wanted
            for question, has_word in zip(
                questions.questions, shared, strict=True
            )
        ]
        for name, wanted in (("no_title_word", False), ("title_word", True))
    }
    return {
        name: {"questions": sum(chosen), "ndcg_at_10": average(chosen)}
        for name, chosen in groups.items()
        if any(chosen)
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("set", type=Path, metavar="SET.toml")
    parser.add_argument("rankings", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args(argv)
    config = tomllib.loads(args.set.read_text(encoding="utf-8"))["set"]
    folder = args.set.absolute().parent
    questions = QuestionSet(config, folder)
    catalog = records(questions.corpus, read_json(folder / config["metadata"]))
    if sha256(args.result) not in journaled():
        raise ValueError("the journals here don't have this result")
    result = read_json(args.result)
    if result.get("rankings_sha256") != sha256(args.rankings):
        raise ValueError("the result comes from other rankings")
    systems = load_rankings(args.rankings, questions.keys)
    groups = score_groups(questions, catalog, systems, result)
    print(json.dumps(groups, indent=2))


if __name__ == "__main__":
    main()
