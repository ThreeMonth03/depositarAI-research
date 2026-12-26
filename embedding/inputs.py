"""Write the texts of one question set and one catalog for encoding.

The program prints the hash of the questions for round2.toml, and then the one
that also covers their families, languages and targets.
"""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path

from embedding.artifacts import private_directory, private_file
from embedding.prompts import document_prompt, query_prompt

# round2.toml fixes IDs and texts. This hash also fixes the families,
# languages and targets of the validation set used since stage 1.
VALIDATION_SHA256 = (
    "938c006b145b04267cd530bf406d0fd3c037fbcc6424979c5fa86fee36427615"
)


def read_json(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def load_questions(path):
    """Return the search turns with their family, language and targets."""
    questions = [
        {
            "key": f"{case['case_id']}/{turn['turn']}",
            "family": case["family_id"],
            "language": case["language"],
            "text": turn["query"],
            "targets": {
                ref["dataset_id"]
                for ref in turn["expected"]["datasets"]
                if ref["role"] == "anchor"
            },
        }
        for case in read_json(private_file(path))["cases"]
        for turn in case["turns"]
        if turn["expected"]["behavior"] == "search"
    ]
    if len({question["key"] for question in questions}) != len(questions):
        raise ValueError("two questions have the same key")
    return questions


def question_hash(questions):
    """Give the hash that round2.toml maps to a split.

    It covers the IDs and the texts, so the same questions keep their split
    whatever else the file says.
    """
    return digest(sorted([row["key"], row["text"]] for row in questions))


def full_question_hash(questions):
    """Give a hash that also covers families, languages and targets.

    The bootstrap draws whole families. So other families can choose another
    recipe, although the questions are the same.
    """
    names = ("key", "text", "family", "language")
    return digest(
        sorted(
            [*(row[name] for name in names), sorted(row["targets"])]
            for row in questions
        )
    )


def query_texts(questions, template=None):
    return [query_prompt(question["text"], template) for question in questions]


def document_texts(corpus, template=None):
    """Return each text once, and the texts of each dataset by position."""
    texts = {}
    offsets = []
    for dataset in corpus["datasets"]:
        if not dataset["chunks"]:
            raise ValueError(f"dataset {dataset['id']} has no text")
        prompts = [
            document_prompt(
                {
                    "title": dataset["title"],
                    "text": corpus["unique_chunks"][index],
                },
                template,
            )
            for index in dataset["chunks"]
        ]
        offsets.append(
            [texts.setdefault(text, len(texts)) for text in prompts]
        )
    return list(texts), offsets


def payload(texts):
    return json.dumps(texts, ensure_ascii=False).encode()


def digest(texts):
    """Give the hash of the file that this program writes for the texts."""
    return hashlib.sha256(payload(texts)).hexdigest()


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("questions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--query-prompt", help='such as "query: {query}"')
    parser.add_argument("--document-prompt", help="with {title} and {text}")
    args = parser.parse_args()
    output = private_directory(args.output)
    documents, _ = document_texts(read_json(args.corpus), args.document_prompt)
    questions = load_questions(args.questions)
    queries = query_texts(questions, args.query_prompt)
    (output / "documents.json").write_bytes(payload(documents))
    (output / "queries.json").write_bytes(payload(queries))
    print(question_hash(questions))
    print(full_question_hash(questions))


if __name__ == "__main__":
    main()
