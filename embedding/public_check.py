"""Turn the test topics of NTCIR-16 Data Search 2 into a question set.

ROOT is the folder of embedding.bv5.fetch. Its six files with the topics, the
grades and the two collections must have the hashes in round2.toml. OUTPUT gets
the four files that embedding.finals reads. Then embedding.inputs adds the
texts to encode:

    python -m embedding.public_check ROOT OUTPUT
    python -m embedding.inputs OUTPUT/corpus.json OUTPUT/questions.json OUTPUT

The rules, all in-house:

- Each topic is a question with its text as it stands, and a family of its own.
  Nobody wrote it for one dataset. So it has no target and no success@10.
- L0, L1 and L2 are the grades 0, 1 and 2.
- The catalog has the datasets with a grade for one of these topics, in both
  languages. A ranking has only the graded datasets of its topic, so others
  would change nothing but the word counts of BM25.
- A dataset has the text that the training set would give it. As for that set,
  the product folder must be on PYTHONPATH. If the product refuses a record,
  the dataset leaves the catalog and the grades.

The program prints only counts. It keeps no file unless the questions, their
number and the number of topics without a relevant dataset are the registered
ones.
"""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from search.catalog.metadata import MetadataError

from embedding.artifacts import private_directory
from embedding.bv5 import documents, sources
from embedding.bv5.fetch import pinned
from embedding.bv5.human import NTCIR
from embedding.finals import PUBLIC_FILES
from embedding.score import QuestionSet

GRADES = {"L0": 0, "L1": 1, "L2": 2}
TURN = 1


def read_topics(root, code):
    """Return the text of each test topic, and its graded datasets."""
    name = f"ntcir-{code}-test-"
    texts, grades = (
        pinned(root, name + end).read_text(encoding="utf-8").splitlines()
        for end in ("topics.tsv", "qrels.txt")
    )
    texts = dict(line.split("\t", 1) for line in texts)
    graded = {}
    for topic, dataset, grade in map(str.split, grades):
        if topic not in texts or (topic, dataset) in graded:
            raise ValueError("a grade is repeated or has an unknown topic")
        graded[topic, dataset] = GRADES[grade]
    return texts, graded


def read_records(root, source, wanted):
    """Read the graded records, also those that nobody may publish again."""
    path = pinned(root, f"ntcir-{NTCIR[source][1]}.jsonl.bz2")
    if source == "estat":
        rows = sources.estat(path, wanted)
    else:
        rows = sources.datagov(path, licensed=False)
    found = {row["id"]: row for row in rows if row["id"] in wanted}
    if found.keys() != wanted:
        raise ValueError(f"a graded dataset isn't in the {source} collection")
    return found


def question(topic, language, text):
    turn = {
        "turn": TURN,
        "query": text,
        "expected": {"behavior": "search", "datasets": []},
    }
    return {
        "case_id": topic,
        "family_id": topic,
        "language": language,
        "turns": [turn],
    }


def convert(root):
    """Return the content of the four files, and the number of refusals."""
    cases, lines, records, refused = [], [], {}, 0
    for source, (language, code) in NTCIR.items():
        texts, graded = read_topics(root, code)
        cases += [question(key, language, text) for key, text in texts.items()]
        found = read_records(root, source, {name for _, name in graded})
        for name, row in found.items():
            try:
                made = documents.document(source, row)
            except MetadataError:
                refused += 1
                continue
            records[f"{source}/{name}"] = row, *made
        lines += [
            f"{topic}/{TURN} 0 {source}/{name} {grade}\n"
            for (topic, name), grade in graded.items()
            if f"{source}/{name}" in records
        ]
    texts, datasets, metadata = {}, [], []
    for key, (row, title, notes, chunks) in sorted(records.items()):
        places = [texts.setdefault(chunk, len(texts)) for chunk in chunks]
        datasets.append({"id": key, "title": title, "chunks": places})
        fields = {"id": key, "title": title, "notes": notes}
        files = [{"name": file["name"]} for file in row["files"]]
        metadata.append({**fields, "tags": row["tags"], "resources": files})
    return {
        "questions": {"split": "public", "cases": cases},
        "qrels": "".join(lines),
        "corpus": {"datasets": datasets, "unique_chunks": list(texts)},
        "metadata": metadata,
    }, refused


def check(paths):
    """Read the files as the scorer does, and compare them with round2.toml."""
    made = QuestionSet({"name": "public", **paths}, Path())
    known = made.settings["public_check"]
    topics = Counter(row["language"] for row in made.questions)
    empty = Counter(
        row["language"]
        for row in made.questions
        if not any(made.grades[row["key"]].values())
    )
    if made.split != "public":
        raise ValueError("these aren't the registered questions")
    if topics != known["topics"] or empty != known["topics_without_relevant"]:
        raise ValueError(f"other counts than registered: {topics}, {empty}")
    return {
        "topics": topics,
        "topics_without_relevant": empty,
        "grades": sum(map(len, made.grades.values())),
        "datasets": len(made.ids),
        "texts": len(made.corpus["unique_chunks"]),
    }


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path, help="a private, empty folder")
    args = parser.parse_args(argv)
    if any(private_directory(args.output).iterdir()):
        raise ValueError("the output folder isn't empty")
    content, refused = convert(args.root)
    paths = {k: args.output / name for k, name in PUBLIC_FILES.items()}
    try:
        for name, value in content.items():
            if not isinstance(value, str):
                value = json.dumps(value, ensure_ascii=False)
            paths[name].write_text(value, encoding="utf-8")
        print(json.dumps({**check(paths), "refused": refused}))
    except ValueError:
        for path in paths.values():
            path.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    main()
