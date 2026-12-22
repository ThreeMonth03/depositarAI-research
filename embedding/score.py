"""Score vector files on one graded question set, as docs/PROTOCOL.md says.

ARMS.toml names the question set and the vector files. Its relative paths
start at its own folder. With --require-grades, the program writes no scores
and ends with status 3 if a top-ten result has no grade.
"""

import argparse
import json
import os
import sys
import tomllib
from collections import defaultdict
from pathlib import Path

from embedding.artifacts import (
    jsonl,
    private_directory,
    private_file,
    sha256,
    write_jsonl,
)
from embedding.bm25 import BM25, records
from embedding.inputs import (
    digest,
    document_texts,
    load_questions,
    query_texts,
    read_json,
)
from embedding.metrics import (
    DEPTH,
    family_bootstrap,
    fuse,
    means,
    question_metrics,
    rank,
)

UNGRADED = 3


def load_grades(path, questions):
    """Read four-column TREC qrels with grades from 0 to 2."""
    grades = {question["key"]: {} for question in questions}
    for line in private_file(path).read_text(encoding="utf-8").splitlines():
        key, _, dataset, grade = line.split()
        if dataset in grades[key] or grade not in {"0", "1", "2"}:
            raise ValueError("invalid or repeated grade")
        grades[key][dataset] = int(grade)
    return grades


def load_undecidable(path):
    if path is None:
        return {}
    turns = read_json(private_file(path))["turns"]
    return {key: set(turn["undecidable"]) for key, turn in turns.items()}


def load_vectors(path, texts):
    """Load vectors only if their receipt names exactly these texts."""
    import numpy as np

    (receipt,) = jsonl(path.with_suffix(".receipt.jsonl"))
    if receipt["inputs_sha256"] != digest(texts):
        raise ValueError(f"{path.name} was made from other texts")
    if receipt["vectors_sha256"] != sha256(path):
        raise ValueError(f"{path.name} doesn't match its receipt")
    vectors = np.load(path, allow_pickle=False)
    if len(vectors) != len(texts) or not np.allclose(
        np.linalg.norm(vectors, axis=1), 1, atol=1e-5
    ):
        raise ValueError(f"{path.name} needs one unit vector for each text")
    return vectors, receipt


class QuestionSet:
    """Hold the questions, the grades and the catalog of one set."""

    def __init__(self, config, folder):
        paths = {
            name: folder / config[name]
            for name in (
                "questions",
                "qrels",
                "corpus",
                "metadata",
                "settings",
                "undecidable",
            )
            if name in config
        }
        self.settings = tomllib.loads(paths["settings"].read_text("utf-8"))
        self.corpus = read_json(paths["corpus"])
        self.ids = [dataset["id"] for dataset in self.corpus["datasets"]]
        self.questions = load_questions(paths["questions"])
        self.keys = [question["key"] for question in self.questions]
        self.grades = load_grades(paths["qrels"], self.questions)
        self.undecidable = load_undecidable(paths.get("undecidable"))
        self.graded_only = config.get("graded_only", False)
        self.keyword = self.keyword_rankings(read_json(paths["metadata"]))
        self.summary = {
            "name": config["name"],
            "questions": len(self.questions),
            "families": len({q["family"] for q in self.questions}),
            "questions_without_grade_2_target": sum(
                bool(q["targets"])
                and all(
                    self.grades[q["key"]].get(key) != 2 for key in q["targets"]
                )
                for q in self.questions
            ),
            "graded_only": self.graded_only,
            "sha256": {name: sha256(path) for name, path in paths.items()},
        }

    def cut(self, rankings):
        """Keep the first results, if asked only those with a grade."""
        if self.graded_only:
            rankings = [
                [key for key in ranking if key in self.grades[question]]
                for question, ranking in zip(self.keys, rankings, strict=True)
            ]
        return [ranking[:DEPTH] for ranking in rankings]

    def keyword_rankings(self, metadata):
        index = BM25(
            list(records(self.corpus, metadata)), self.settings["bm25"]
        )
        return self.cut([index.rank(q["text"]) for q in self.questions])

    def vector_rankings(self, arm, folder):
        texts, offsets = document_texts(
            self.corpus, arm.get("document_prompt")
        )
        documents, made = load_vectors(folder / arm["documents"], texts)
        queries, asked = load_vectors(
            folder / arm["queries"],
            query_texts(self.questions, arm.get("query_prompt")),
        )
        for field in ("weights_sha256", "tokenizer_sha256", "format"):
            if made[field] != asked[field]:
                raise ValueError(f"{arm['name']} mixes two models")
        # llama.cpp gives other 8-bit vectors for a query in a larger batch.
        if asked["format"] == "q8_0" and asked["batch"] != 1:
            raise ValueError(f"{arm['name']} needs queries with batch size 1")
        rankings = rank(self.ids, offsets, documents, queries)
        return self.cut(rankings), {
            "weights_sha256": asked["weights_sha256"],
            "format": asked["format"],
        }

    def decided(self, rankings):
        """Leave out the results on which the judges couldn't decide."""
        return [
            [key for key in ranking if key not in self.undecidable.get(q, ())]
            for q, ranking in zip(self.keys, rankings, strict=True)
        ]

    def score(self, rankings):
        return [
            question_metrics(ranking, self.grades[q["key"]], q["targets"])
            for q, ranking in zip(self.questions, rankings, strict=True)
        ]

    def languages(self, rows):
        selected = defaultdict(list)
        for question, row in zip(self.questions, rows, strict=True):
            selected[question["language"]].append(row)
        return {name: means(selected[name]) for name in sorted(selected)}

    def open_results(self, *systems):
        """Count the top-ten results that are ungraded or undecidable."""
        ungraded = undecidable = 0
        for position, key in enumerate(self.keys):
            found = {
                dataset
                for rankings in systems
                for dataset in rankings[position][:10]
            } - self.grades[key].keys()
            unclear = found & self.undecidable.get(key, set())
            undecidable += len(unclear)
            ungraded += len(found) - len(unclear)
        return {
            "ungraded_top10": ungraded,
            "undecidable_top10": undecidable,
        }

    def compare(self, first, second):
        """Average the seeds of each recipe and resample families."""

        def average(runs, position):
            values = [run[position]["ndcg_at_10"] for run in runs]
            return None if None in values else sum(values) / len(values)

        differences = {}
        for position, key in enumerate(self.keys):
            before, after = average(first, position), average(second, position)
            if before is not None and after is not None:
                differences[key] = after - before
        families = {q["key"]: q["family"] for q in self.questions}
        return family_bootstrap(differences, families)


def score(config, folder):
    """Return the summary and the rankings of every system."""
    questions = QuestionSet(config["set"], folder)
    systems = {"bm25": questions.keyword}
    recipes = defaultdict(lambda: defaultdict(list))
    arms = {}
    for arm in config["arm"]:
        name = arm["name"]
        if name in systems:
            raise ValueError(f"two arms have the name {name}")
        vector, identity = questions.vector_rankings(arm, folder)
        fused = questions.cut(
            [
                fuse(pair, questions.settings["fusion"])
                for pair in zip(vector, questions.keyword, strict=True)
            ]
        )
        systems[name], systems[f"{name}+bm25"] = vector, fused
        rows = {
            "vector": questions.score(vector),
            "fused": questions.score(fused),
            "decided": questions.score(questions.decided(vector)),
        }
        for stage, values in rows.items():
            recipes[arm["recipe"]][stage].append(values)
        arms[name] = {
            "recipe": arm["recipe"],
            **identity,
            **{stage: means(values) for stage, values in rows.items()},
            "languages": questions.languages(rows["vector"]),
            **questions.open_results(vector, fused),
        }
    if len({arm["format"] for arm in arms.values()}) > 1:
        raise ValueError("the arms have different number formats")
    keyword = questions.score(questions.keyword)
    baseline = config["set"]["baseline"]
    pairs = [(baseline, name) for name in recipes if name != baseline]
    pairs += config["set"].get("comparisons", [])
    recipes = dict(recipes)
    return {
        "set": questions.summary,
        "bm25": {
            **means(keyword),
            "languages": questions.languages(keyword),
            **questions.open_results(questions.keyword),
        },
        "arms": arms,
        "comparisons": [
            {
                "a": a,
                "b": b,
                "metric": "ndcg_at_10",
                **questions.compare(
                    recipes[a]["vector"], recipes[b]["vector"]
                ),
                **{
                    stage: questions.compare(
                        recipes[a][stage], recipes[b][stage]
                    )
                    for stage in ("fused", "decided")
                },
            }
            for a, b in pairs
        ],
    }, {
        key: {name: rankings[i] for name, rankings in systems.items()}
        for i, key in enumerate(questions.keys)
    }


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("arms", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--require-grades", action="store_true")
    parser.add_argument(
        "--rankings", type=Path, help="private file for grading"
    )
    args = parser.parse_args(argv)
    config = tomllib.loads(args.arms.read_text(encoding="utf-8"))
    result, rankings = score(config, args.arms.absolute().parent)
    if args.rankings:
        private_directory(args.rankings.absolute().parent)
        write_jsonl(
            args.rankings,
            ({"key": key, "ranks": ranks} for key, ranks in rankings.items()),
        )
    missing = {
        name: system["ungraded_top10"]
        for name, system in {"bm25": result["bm25"], **result["arms"]}.items()
        if system["ungraded_top10"]
    }
    if args.require_grades and missing:
        print(json.dumps({"ungraded_top10": missing}), file=sys.stderr)
        return UNGRADED
    write_jsonl(args.output, [result])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
