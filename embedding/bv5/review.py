"""Keep only the written questions that two stricter filters accept.

`score` follows InPars-v2 (https://arxiv.org/abs/2301.01820): a reranker
scores each question with its own record, and the best share of each source
stays. `check` is an in-house method: the writer has to name the weakest
point of each question that is left before it says good or bad.
"""

import argparse
import json
import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from embedding.artifacts import jsonl
from embedding.bv5.questions import reject
from embedding.bv5.rank import Reranker, full
from embedding.bv5.write import LANGUAGES, RECORD, chat

# Records of the first blind check, which failed. They stay out.
CHECKED = set(Path(__file__).with_name("checked.txt").read_text().splitlines())
SHARE = 0.6
LIMIT = 0.5
FAULTS = """\
You are a strict librarian. A program wrote a search text for this record. \
Find out if the search text has a fault.

Search text: {question}

Faults:
- false: it states or asks for something that the record doesn't say, such as \
another kind of data, place, year, format or variable.
- answer: the data of this record don't answer it.
- language: it isn't natural {language}, or a word is wrong or missing.
- copy: it repeats the title with little change, or talks about "this data".
- vague: nobody could tell which data are wanted.

In at most 40 words, compare the search text with the record and name the \
weakest point. Then write one last line with one word: "good" if there is no \
fault, or "bad" if there is one.
"""


def name(row):
    return f"{row['source']}/{row['id']}"


def usable(candidates, written):
    """Yield each record with its question, if the first filters passed it."""
    for row, answer in zip(jsonl(candidates), jsonl(written), strict=True):
        if name(row) != name(answer):
            raise ValueError("the questions belong to other records")
        last = answer["tries"][0]
        if (
            last["reason"] is None
            and name(row) not in CHECKED
            and reject(row, last["text"]) is None
        ):
            yield row, last["text"]


def best(scores):
    """Return the names of the best share of each source."""
    groups = defaultdict(list)
    for row in scores:
        groups[row["source"]].append((-row["score"], name(row)))
    return {
        key
        for rows in groups.values()
        for _, key in sorted(rows)[: round(len(rows) * SHARE)]
    }


def good(server, row, question):
    """Return the share of "good" against "bad" in the last word."""
    choice = chat(
        server,
        RECORD.format(title=row["title"], text=row["text"])
        + FAULTS.format(
            question=question, language=LANGUAGES[row["language"]]
        ),
        temperature=0,
        max_tokens=260,
        logprobs=True,
        top_logprobs=10,
    )
    share = {"good": 0.0, "bad": 0.0}
    for token in reversed(choice["logprobs"]["content"]):
        if token["token"].strip().casefold() in share:
            for other in token["top_logprobs"]:
                word = other["token"].strip().casefold()
                if word in share:
                    share[word] += math.exp(other["logprob"])
            break
    return round(share["good"] / (sum(share.values()) or 1), 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("score", "check"))
    parser.add_argument("candidates", type=Path)
    parser.add_argument("written", type=Path)
    parser.add_argument("input", type=Path, help="reranker, or its scores")
    parser.add_argument("output", type=Path)
    parser.add_argument("--server", default="http://127.0.0.1:38871")
    args = parser.parse_args()
    rows = list(usable(args.candidates, args.written))
    with args.output.open("x", encoding="utf-8") as stream:

        def save(row, key, value):
            item = {"source": row["source"], "id": row["id"], key: value}
            print(json.dumps(item), file=stream, flush=True)

        if args.step == "score":
            reranker = Reranker(args.input)
            for row, question in rows:
                score = reranker.scores(question, [full(row)])[0]
                save(row, "score", round(score, 3))
        else:
            chosen = best(jsonl(args.input))
            rows = [(row, text) for row, text in rows if name(row) in chosen]
            with ThreadPoolExecutor(4) as pool:
                found = pool.map(lambda item: good(args.server, *item), rows)
                for (row, _), share in zip(rows, found, strict=True):
                    save(row, "good", share)


if __name__ == "__main__":
    main()
