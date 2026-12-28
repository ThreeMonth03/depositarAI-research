"""Turn the test topics of NTCIR-16 Data Search 2 into a question set.

ROOT is the folder of embedding.bv5.fetch. Its six files with the topics, the
grades and the two collections must have the hashes in round2.toml. OUTPUT gets
the four files that embedding.finals reads. Then embedding.inputs adds the
texts to encode:

    python -m embedding.public_check ROOT OUTPUT
    python -m embedding.inputs OUTPUT/corpus.json OUTPUT/questions.json OUTPUT

The rules, all in-house:

- A topic without a relevant dataset is left out, because nDCG is undefined
  there. The others are numbered in each language, in the order of the file.
  Each is a question with its text as it stands, and a family of its own.
  Nobody wrote it for one dataset. So it has no target and no success@10.
- L0, L1 and L2 are the grades 0, 1 and 2.
- The catalog has the datasets with a grade for one of these questions, in both
  languages. A ranking has only the graded datasets of its question, so others
  would change nothing but the word counts of BM25.
- A dataset has the text that the training set would give it. As for that set,
  the product folder must be on PYTHONPATH. If the product refuses a record,
  the dataset leaves the catalog and the grades.

The program prints the counts, and the names of all that it left out. It keeps
no file unless the product, the questions and their number are the registered
ones.
"""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from search.catalog import metadata as product
from search.catalog.metadata import MetadataError

from embedding.artifacts import private_directory, sha256
from embedding.bv5 import documents, sources
from embedding.bv5.fetch import pinned
from embedding.bv5.human import NTCIR
from embedding.finals import PUBLIC_FILES
from embedding.inputs import digest
from embedding.score import QuestionSet

GRADES = {"L0": 0, "L1": 1, "L2": 2}
TURN = 1
# The files in the folder search/ of the product, at the commit in bv5.toml.
PRODUCT = "b6856c61c9e388e658ad5147be49265cd379646431b7581fdbf6f140568f2c5b"


def check_product(folder):
    """Refuse another product, or the installed one, which lacks data files."""
    if not (folder / "catalog" / "region_data" / "places.tsv").exists():
        raise ValueError(
            "the installed product has no places.tsv: "
            "put the product folder first on PYTHONPATH"
        )
    files = {
        str(path.relative_to(folder)): sha256(path)
        for path in sorted(folder.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts
    }
    if digest(files) != PRODUCT:
        raise ValueError("the product isn't at the commit in bv5.toml")


def unique(pairs, name):
    """Make a dictionary, but let nothing replace an older entry."""
    pairs = list(pairs)
    made = dict(pairs)
    if len(made) != len(pairs):
        raise ValueError(f"a {name} is there twice")
    return made


def read_topics(root, code):
    """Return the text of each test topic, and its graded datasets."""
    name = f"ntcir-{code}-test-"
    texts, grades = (
        pinned(root, name + end).read_text(encoding="utf-8").splitlines()
        for end in ("topics.tsv", "qrels.txt")
    )
    texts = unique((line.split("\t", 1) for line in texts), "topic")
    rows = (line.split() for line in grades)
    pairs = (((topic, name), GRADES[grade]) for topic, name, grade in rows)
    graded = unique(pairs, "grade")
    if {topic for topic, _ in graded} - texts.keys():
        raise ValueError("a grade has an unknown topic")
    return texts, graded


def read_records(root, source, wanted):
    """Read the graded records, also those that nobody may publish again."""
    path = pinned(root, f"ntcir-{NTCIR[source][1]}.jsonl.bz2")
    if source == "estat":
        rows = sources.estat(path, wanted)
    else:
        rows = sources.datagov(path, licensed=False)
    rows = ((row["id"], row) for row in rows if row["id"] in wanted)
    found = unique(rows, "graded dataset")
    if found.keys() != wanted:
        raise ValueError(f"a graded dataset isn't in the {source} collection")
    return found


def question(name, language, text):
    turn = {
        "turn": TURN,
        "query": text,
        "expected": {"behavior": "search", "datasets": []},
    }
    return {
        "case_id": name,
        "family_id": name,
        "language": language,
        "turns": [turn],
    }


def convert(root):
    """Return the content of the four files, and all that was left out."""
    cases, lines, records, empty, refused = [], [], {}, {}, {}
    for source, (language, code) in NTCIR.items():
        texts, graded = read_topics(root, code)
        relevant = {topic for (topic, _), grade in graded.items() if grade}
        empty[language] = [topic for topic in texts if topic not in relevant]
        kept = [topic for topic in texts if topic in relevant]
        names = {topic: f"{language}-{n}" for n, topic in enumerate(kept, 1)}
        cases += [question(names[t], language, texts[t]) for t in kept]
        graded = {
            (f"{names[topic]}/{TURN}", name): grade
            for (topic, name), grade in graded.items()
            if topic in names
        }
        found = read_records(root, source, {name for _, name in graded})
        for name, row in found.items():
            try:
                records[f"{source}/{name}"] = (
                    row,
                    *documents.document(source, row),
                )
            except MetadataError:
                refused[f"{source}/{name}"] = {}
        for (key, name), grade in graded.items():
            if f"{source}/{name}" in refused:
                refused[f"{source}/{name}"][key] = grade
            else:
                lines.append(f"{key} 0 {source}/{name} {grade}\n")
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
    }, {"topics_without_relevant": empty, "refused": refused}


def check(paths, left):
    """Read the files as the scorer does, and compare them with round2.toml."""
    made = QuestionSet({"name": "public", **paths}, Path())
    if made.split != "public":
        raise ValueError("these aren't the registered questions")
    if not all(any(grades.values()) for grades in made.grades.values()):
        raise ValueError("a question lost all its relevant datasets")
    known = made.settings["public_check"]
    kept = Counter(row["language"] for row in made.questions)
    empty = {k: len(v) for k, v in left["topics_without_relevant"].items()}
    topics = {language: kept[language] + empty[language] for language in empty}
    if topics != known["topics"] or empty != known["topics_without_relevant"]:
        raise ValueError(f"other counts than registered: {topics}, {empty}")
    grades = [g for row in made.grades.values() for g in row.values()]
    gone = [g for row in left["refused"].values() for g in row.values()]
    return {
        "questions": kept,
        "datasets": len(made.ids),
        "texts": len(made.corpus["unique_chunks"]),
        "grades": len(grades),
        "relevant_grades": sum(map(bool, grades)),
        "refused_datasets": len(left["refused"]),
        "refused_grades": len(gone),
        "refused_relevant_grades": sum(map(bool, gone)),
        **left,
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
    check_product(Path(product.__file__).parents[1])
    content, left = convert(args.root)
    paths = {k: args.output / name for k, name in PUBLIC_FILES.items()}
    try:
        for name, value in content.items():
            if not isinstance(value, str):
                value = json.dumps(value, ensure_ascii=False)
            paths[name].write_text(value, encoding="utf-8")
        print(json.dumps(check(paths, left)))
    except ValueError:
        for path in paths.values():
            path.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    main()
