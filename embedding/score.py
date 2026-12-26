"""Score vector files on one graded question set, as docs/PROTOCOL.md says.

ARMS.toml names the question set and the vector files. Its relative paths
start at its own folder. If a top-ten result has no grade, the program writes
no scores and ends with status 3.

round2.toml maps the questions to their split. The result for other questions
is descriptive. Validation also needs the registered families, languages and
targets. Only embedding.finals may open the test set. Local scoring inherits
the thread settings of the caller.
"""

import argparse
import json
import math
import os
import sys
import tomllib
from collections import defaultdict
from pathlib import Path

from embedding import inputs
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
    question_hash,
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

SETTINGS = Path(__file__).with_name("round2.toml")
UNGRADED = 3
STAGES = ("vector", "fused", "decided")
MODEL = ("weights_sha256", "vocabulary_sha256", "format")


def scorer_sha256(folder=Path(__file__).parent):
    """Identify the code that reads the inputs, ranks and scores."""
    sources = ("score", "metrics", "inputs", "bm25", "prompts")
    return digest([sha256(folder / f"{name}.py") for name in sources])


def set_files(config, folder):
    names = ("questions", "qrels", "corpus", "metadata", "undecidable")
    return {name: folder / config[name] for name in names if name in config}


def set_hashes(files, settings):
    """Hash the files of a set, including all grades and undecided results."""
    return {
        "settings": sha256(settings),
        **{name: sha256(path) for name, path in files.items()},
    }


def load_grades(path, questions, datasets):
    """Read four-column TREC qrels with grades from 0 to 2."""
    grades = {question["key"]: {} for question in questions}
    datasets = set(datasets)
    for line in private_file(path).read_text(encoding="utf-8").splitlines():
        key, _, dataset, grade = line.split()
        if dataset in grades[key] or grade not in {"0", "1", "2"}:
            raise ValueError("invalid or repeated grade")
        if dataset not in datasets:
            raise ValueError("a grade for a dataset outside of the catalog")
        grades[key][dataset] = int(grade)
    return grades


def load_undecidable(path):
    if path is None:
        return {}
    turns = read_json(private_file(path))["turns"]
    return {key: set(turn["undecidable"]) for key, turn in turns.items()}


def load_rankings(path, keys):
    """Map each system to its rankings, in the order of the questions."""
    lines = list(jsonl(private_file(path)))
    rows = {line["key"]: line["ranks"] for line in lines}
    if rows.keys() != set(keys) or len(lines) != len(rows):
        raise ValueError(f"{path.name} has other or repeated questions")
    names = rows[keys[0]].keys()
    if any(row.keys() != names for row in rows.values()):
        raise ValueError(f"{path.name} doesn't have all systems everywhere")
    return {name: [rows[key][name] for key in keys] for name in names}


def top_tens(systems):
    """Unite the top tens of all systems for each question."""
    return [
        {dataset for ranking in rankings for dataset in ranking[:10]}
        for rankings in zip(*systems, strict=True)
    ]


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
        paths = set_files(config, folder)
        self.settings = tomllib.loads(SETTINGS.read_text(encoding="utf-8"))
        self.corpus = read_json(paths["corpus"])
        self.ids = [dataset["id"] for dataset in self.corpus["datasets"]]
        self.questions = load_questions(paths["questions"])
        self.keys = [question["key"] for question in self.questions]
        self.grades = load_grades(paths["qrels"], self.questions, self.ids)
        self.undecidable = load_undecidable(paths.get("undecidable"))
        if any(
            unclear & self.grades[key].keys()
            for key, unclear in self.undecidable.items()
        ):
            raise ValueError("a result is both graded and undecided")
        self.identity = question_hash(self.questions)
        self.split = self.settings["splits"].get(self.identity)
        named = read_json(paths["questions"])["split"]
        if self.split is None and named in {"test", "held-out"}:
            raise ValueError(f"the {named} questions aren't registered")
        index = BM25(
            list(records(self.corpus, read_json(paths["metadata"]))),
            self.settings["bm25"],
        )
        texts = [question["text"] for question in self.questions]
        self.keyword = self.eligible(map(index.rank, texts))
        # The fusion reads only the datasets that share a term.
        self.matches = self.eligible(map(index.matches, texts))
        self.summary = {
            "name": config["name"],
            "split": self.split,
            "questions": len(self.questions),
            "families": len({q["family"] for q in self.questions}),
            "questions_without_grade_2_target": sum(
                bool(q["targets"])
                and all(
                    self.grades[q["key"]].get(key) != 2 for key in q["targets"]
                )
                for q in self.questions
            ),
            "sha256": set_hashes(paths, SETTINGS),
        }

    def eligible(self, rankings):
        """In the public check, keep only the datasets that people graded."""
        if self.split != "public":
            return list(rankings)
        return [
            [key for key in ranking if key in self.grades[question]]
            for question, ranking in zip(self.keys, rankings, strict=True)
        ]

    def vector_rankings(self, arm):
        """Rank the catalog, and name the model that made the vectors.

        An arm can say which model it must be, as in final.toml.
        """
        texts, offsets = document_texts(
            self.corpus, arm.get("document_prompt")
        )
        documents, made = load_vectors(arm["documents"], texts)
        queries, asked = load_vectors(
            arm["queries"],
            query_texts(self.questions, arm.get("query_prompt")),
        )
        model = {field: asked[field] for field in MODEL}
        if model != {k: arm.get(k, model[k]) for k in MODEL} or model != {
            k: made[k] for k in MODEL
        }:
            raise ValueError(f"{arm['name']} mixes two models")
        # llama.cpp gives other 8-bit vectors for a query in a larger batch.
        if asked["format"] == "q8_0" and asked["batch"] != 1:
            raise ValueError(f"{arm['name']} needs queries with batch size 1")
        rankings = rank(self.ids, offsets, documents, queries)
        return self.eligible(rankings), model

    def decided(self, rankings):
        """Leave out undecided results, and let no ungraded one move up.

        Return the top tens, and how many ungraded results stood above a
        graded one that moved into them.
        """
        kept, passed = [], 0
        for key, ranking in zip(self.keys, rankings, strict=True):
            grades = self.grades[key]
            unclear = self.undecidable.get(key, set())
            places = [
                place
                for place, dataset in enumerate(ranking)
                if dataset not in unclear and (place < 10 or dataset in grades)
            ][:10]
            kept.append([ranking[place] for place in places])
            above = set(ranking[10 : max(places, default=0)])
            passed += len(above - unclear - grades.keys())
        return kept, passed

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

    def without_grade(self, found):
        """Give the datasets found for each question that have no grade.

        The first set has those that no judge has seen, the second one those
        on which the judges couldn't decide.
        """
        for key, datasets in zip(self.keys, found, strict=True):
            missing = datasets - self.grades[key].keys()
            unclear = missing & self.undecidable.get(key, set())
            yield missing - unclear, unclear

    def open_results(self, *systems):
        """Count the top-ten results that are ungraded or undecidable."""
        pairs = list(self.without_grade(top_tens(systems)))
        return {
            "ungraded_top10": sum(len(new) for new, _ in pairs),
            "undecidable_top10": sum(len(unclear) for _, unclear in pairs),
        }

    def compare(self, first, second):
        """Average the seeds of each recipe and resample families."""

        def average(runs, position):
            values = [run[position]["ndcg_at_10"] for run in runs]
            return None if None in values else math.fsum(values) / len(values)

        differences = {}
        for position, key in enumerate(self.keys):
            before, after = average(first, position), average(second, position)
            if before is not None and after is not None:
                differences[key] = after - before
        families = {q["key"]: q["family"] for q in self.questions}
        return family_bootstrap(differences, families)


def rank_all(questions, planned):
    """Return the rankings of each system and the identity of each arm."""
    systems = {"bm25": questions.keyword}
    arms = {}
    fusion = questions.settings["fusion"]
    for arm in planned:
        name = arm["name"]
        if name in systems or arm["recipe"] == "bm25":
            raise ValueError(f"the name of arm {name} is taken")
        vector, identity = questions.vector_rankings(arm)
        if identity["weights_sha256"] in {
            other["weights_sha256"] for other in arms.values()
        }:
            raise ValueError(f"{name} repeats the checkpoint of another arm")
        systems[name] = vector
        systems[f"{name}+bm25"] = [
            fuse(pair, **fusion)
            for pair in zip(vector, questions.matches, strict=True)
        ]
        arms[name] = {
            "recipe": arm["recipe"],
            "seed": arm["seed"],
            "query_prompt": arm.get("query_prompt"),
            "document_prompt": arm.get("document_prompt"),
            **identity,
        }
    if len({arm["format"] for arm in arms.values()}) > 1:
        raise ValueError("the arms have different number formats")
    return systems, arms


def score(questions, pairs, systems, arms):
    """Compute the metrics of each system and the planned comparisons."""

    def summarize(vector, fused):
        decided, skipped = questions.decided(vector)
        rows = {
            "vector": questions.score(vector),
            "fused": questions.score(fused),
            # With results left out, only the primary metric has a meaning.
            "decided": [
                {"ndcg_at_10": row["ndcg_at_10"]}
                for row in questions.score(decided)
            ],
        }
        return rows, {
            **{stage: means(values) for stage, values in rows.items()},
            "languages": questions.languages(rows["vector"]),
            **questions.open_results(vector, fused),
            # The same result can be in both top tens, so each has its count.
            "undecidable": {
                stage: questions.open_results(ranks)["undecidable_top10"]
                for stage, ranks in (("vector", vector), ("fused", fused))
            },
            "ungraded_skipped": skipped,
        }

    def compare(a, b, stage):
        return questions.compare(
            [run[stage] for run in runs[a]], [run[stage] for run in runs[b]]
        )

    runs = defaultdict(list)
    summaries = {}
    for name, arm in arms.items():
        rows, summary = summarize(systems[name], systems[f"{name}+bm25"])
        runs[arm["recipe"]].append(rows)
        summaries[name] = {**arm, **summary}
    rows, keyword = summarize(systems["bm25"], systems["bm25"])
    runs["bm25"].append(rows)
    comparisons = []
    for a, b in pairs:
        others = {stage: compare(a, b, stage) for stage in STAGES[1:]}
        # Only the primary metric is tested. The others have an interval.
        for other in others.values():
            del other["p"]
        comparisons.append(
            {
                "a": a,
                "b": b,
                "metric": "ndcg_at_10",
                **compare(a, b, "vector"),
                **others,
            }
        )
    return {
        "set": questions.summary,
        "bm25": keyword,
        "arms": summaries,
        "comparisons": comparisons,
    }


def score_set(
    questions,
    planned,
    pairs,
    output,
    rankings=None,
    allow_ungraded=False,
    final_sha256=None,
):
    """Write the rankings, then the scores if every top ten has its grades.

    Return the exit code. The result has the hash of the ranking file. In the
    report, it also has the hash of the final.toml that planned it.
    """
    systems, arms = rank_all(questions, planned)
    recipes = {arm["recipe"] for arm in planned} | {"bm25"}
    if unknown := {name for pair in pairs for name in pair} - recipes:
        raise ValueError(f"no arm has the recipe {', '.join(sorted(unknown))}")
    if rankings:
        rows = [
            {name: ranks[place][:DEPTH] for name, ranks in systems.items()}
            for place in range(len(questions.keys))
        ]
        write_jsonl(
            rankings,
            (
                {"key": key, "ranks": row}
                for key, row in zip(questions.keys, rows, strict=True)
            ),
        )
    missing = {
        name: count
        for name, ranks in systems.items()
        if (count := questions.open_results(ranks)["ungraded_top10"])
    }
    if missing and not allow_ungraded:
        print(json.dumps({"ungraded_top10": missing}), file=sys.stderr)
        return UNGRADED
    result = {
        "descriptive": allow_ungraded or questions.split is None,
        "scorer_sha256": scorer_sha256(),
        "final_sha256": final_sha256,
        "rankings_sha256": rankings and sha256(rankings),
        **score(questions, pairs, systems, arms),
    }
    write_jsonl(output, [result])
    return 0


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("arms", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--rankings", type=Path, help="private file for grading"
    )
    parser.add_argument(
        "--allow-ungraded",
        action="store_true",
        help="count ungraded results as zero and mark the output descriptive",
    )
    args = parser.parse_args(argv)
    for output in filter(None, (args.output, args.rankings)):
        private_directory(output.absolute().parent)
    config = tomllib.loads(args.arms.read_text(encoding="utf-8"))
    folder = args.arms.absolute().parent
    questions = QuestionSet(config["set"], folder)
    if questions.split == "validation" and (
        inputs.full_question_hash(questions.questions)
        != inputs.VALIDATION_SHA256
    ):
        raise ValueError("a family, a language or a target was changed")
    if questions.split == "test":
        raise ValueError("only embedding.finals scores the test set")
    for arm in config["arm"]:
        arm |= {key: folder / arm[key] for key in ("documents", "queries")}
    pairs = [tuple(pair) for pair in config["set"].get("comparisons", ())]
    options = (args.rankings, args.allow_ungraded)
    return score_set(questions, config["arm"], pairs, args.output, *options)


if __name__ == "__main__":
    raise SystemExit(main())
