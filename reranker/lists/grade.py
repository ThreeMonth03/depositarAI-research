"""Let the teacher grade each candidate of each list alone.

Prompt, scale and thinking are those with which this teacher ordered our
development candidates better than the untrained reranker. A request has only
the topic and the passage, no place in the list and no source. Stop the
program at any time. The same command goes on with the next pair.
"""

import argparse
import json
import os
from collections import Counter
from itertools import takewhile
from operator import itemgetter
from pathlib import Path

from embedding.artifacts import jsonl, private_directory, sha256
from reranker.lists import teacher
from reranker.lists.rank import digest
from reranker.lists.settings import TEACHER, prompt

GRADES = (0, 1, 2)
FIELDS = {"grade": {"type": "integer", "enum": list(GRADES)}}


def question(candidate):
    payload = {"topic": candidate["topic"], "record": candidate["passage"]}
    limit = TEACHER["grade_tokens"]
    return teacher.request(prompt("grade"), payload, FIELDS, limit)


def read_grade(value):
    """Return a grade, or None for a reply that nobody can read."""
    grade = value and value["grade"]
    return grade if type(grade) is int and grade in GRADES else None


def grade(client, lists, path):
    """Ask once for each pair, also after a reply without a grade."""
    done = {row["request"] for row in teacher.saved(path)}
    pairs = [
        (row["id"], candidate["id"], question(candidate))
        for row in lists
        for candidate in row["candidates"]
    ]
    left = [pair for pair in pairs if pair[2].digest not in done]
    count = len(pairs) - len(left)
    with teacher.log(path, lambda: (count, len(pairs))) as log:
        for query, record, asked in left:
            value, seconds = client.ask(asked)
            count += 1
            log(
                {
                    "query": query,
                    "record": record,
                    "request": asked.digest,
                    "grade": read_grade(value),
                    "seconds": seconds,
                }
            )


def read_lists(folder):
    """Return the lists that may be used, with exactly the cleared queries.

    `cleared.jsonl` has the queries that the keeper compared with our own.
    That holds for these two texts, not for a query with the same ID.

    :raises ValueError: if a list is there twice. It would count twice.
    """
    texts = itemgetter("id", "zh", "en")
    cleared = set(map(texts, jsonl(folder / "cleared.jsonl")))
    lists = [
        row for row in jsonl(folder / "lists.jsonl") if texts(row) in cleared
    ]
    if not lists:
        raise ValueError("no cleared lists")
    for name in (itemgetter("id"), digest):
        if len(set(map(name, lists))) != len(lists):
            raise ValueError("a list is there twice")
    return lists


def read_grades(lists, path):
    """Return the grades of each list in the order of its candidates.

    :raises ValueError: if a pair hasn't been asked with this very text.
    """
    grades = {row["request"]: row["grade"] for row in teacher.saved(path)}
    if not {None, *GRADES}.issuperset(grades.values()):
        raise ValueError("unknown grade")
    try:
        return [
            [grades[question(item).digest] for item in row["candidates"]]
            for row in lists
        ]
    except KeyError:
        raise ValueError("some pairs have no reply yet") from None


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="the folder of lists.jsonl")
    parser.add_argument("--limit", type=int, help="only the first lists")
    parser.add_argument(
        "--dry", action="store_true", help="check all requests, ask nothing"
    )
    args = parser.parse_args()
    folder = private_directory(args.folder)
    lists = list(jsonl(folder / "lists.jsonl"))[: args.limit]
    path = folder / "grades.jsonl"
    if args.dry:
        done = {row["request"] for row in teacher.saved(path)}
        asked = [[question(c) for c in row["candidates"]] for row in lists]
        left = [sum(q.digest not in done for q in row) for row in asked]
        state = {
            "pairs": sum(map(len, asked)),
            "left": sum(left),
            # Lists are graded in their order.
            "complete lists": len(list(takewhile(lambda n: not n, left))),
            "most bytes": max(len(q.body) for row in asked for q in row),
        }
        print(json.dumps(state))
        return
    grade(teacher.Teacher(), lists, path)
    grades = read_grades(lists, path)
    print(
        json.dumps(
            {
                "lists": len(lists),
                "grades": {
                    str(name): count
                    for name, count in Counter(sum(grades, [])).items()
                },
                "lists_sha256": sha256(folder / "lists.jsonl"),
                "grades_sha256": sha256(path),
            }
        )
    )


if __name__ == "__main__":
    main()
