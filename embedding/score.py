"""Score vector files on one graded question set, as docs/PROTOCOL.md says.

ARMS.toml names the question set and the vector files. Its relative paths
start at its own folder. If a top-ten result has no grade, the program writes
no scores and ends with status 3.

What a run must be stands in two files next to this program. round2.toml maps
the questions to their split. The result for other questions is descriptive.
final.toml holds everything that decides the only run of the test set. The
program compares it with the run before it writes anything. A run that didn't
finish can start again with the same final.toml.
"""

import argparse
import hashlib
import json
import os
import sys
import tomllib
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from embedding.artifacts import (
    jsonl,
    private_directory,
    private_file,
    sha256,
    write_jsonl,
)
from embedding.bm25 import BM25, records
from embedding.holm import FINAL, planned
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
RECORDS = ".depositarai-research-test-runs"
UNGRADED = 3
STAGES = ("vector", "fused", "decided")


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
                "undecidable",
            )
            if name in config
        }
        self.settings = tomllib.loads(SETTINGS.read_text(encoding="utf-8"))
        self.corpus = read_json(paths["corpus"])
        self.ids = [dataset["id"] for dataset in self.corpus["datasets"]]
        self.questions = load_questions(paths["questions"])
        self.keys = [question["key"] for question in self.questions]
        self.grades = load_grades(paths["qrels"], self.questions)
        self.undecidable = load_undecidable(paths.get("undecidable"))
        if any(
            unclear & self.grades[key].keys()
            for key, unclear in self.undecidable.items()
        ):
            raise ValueError("a result is both graded and undecided")
        identity = question_hash(self.questions)
        self.split = self.settings["splits"].get(identity)
        self.record = Path.home() / RECORDS / f"{identity}.jsonl"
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
            "sha256": {
                "settings": sha256(SETTINGS),
                **{name: sha256(path) for name, path in paths.items()},
            },
        }

    def eligible(self, rankings):
        """In the public check, keep only the datasets that people graded."""
        if self.split != "public":
            return list(rankings)
        return [
            [key for key in ranking if key in self.grades[question]]
            for question, ranking in zip(self.keys, rankings, strict=True)
        ]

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
        return self.eligible(rankings), {
            "weights_sha256": asked["weights_sha256"],
            "format": asked["format"],
        }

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


def rank_all(questions, config, folder):
    """Return the rankings of each system and the identity of each arm."""
    systems = {"bm25": questions.keyword}
    arms = {}
    fusion = questions.settings["fusion"]
    for arm in config["arm"]:
        name = arm["name"]
        if name in systems or arm["recipe"] == "bm25":
            raise ValueError(f"the name of arm {name} is taken")
        vector, identity = questions.vector_rankings(arm, folder)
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


def fits(arms):
    """List what decides an arm. final.toml only holds 8-bit models."""
    return sorted(
        (
            arm["recipe"],
            arm["seed"],
            arm["weights_sha256"],
            arm.get("format", "q8_0"),
            arm.get("query_prompt"),
            arm.get("document_prompt"),
        )
        for arm in arms
    )


def check(questions, arms, pairs, missing, args):
    """Stop a wrong run before anything is written.

    For the test set, what is right comes from final.toml and round2.toml.
    Return the attempts at the test run, with this one at the end.
    """
    recipes = {arm["recipe"] for arm in arms.values()} | {"bm25"}
    if unknown := {name for pair in pairs for name in pair} - recipes:
        raise ValueError(f"no arm has the recipe {', '.join(sorted(unknown))}")
    if questions.split != "test":
        return []
    text = FINAL.read_bytes()
    final = tomllib.loads(text.decode())
    attempt = {"final_sha256": hashlib.sha256(text).hexdigest()}
    earlier = (
        list(jsonl(questions.record)) if questions.record.exists() else []
    )
    for run in earlier:
        if "finished" in run or run["final_sha256"] != attempt["final_sha256"]:
            raise ValueError("the test run is finished, or it was another one")
    made = fits(arms.values())
    seeds = defaultdict(list)
    for recipe, seed, *_ in made:
        seeds[recipe].append(seed)
    single = questions.settings["baselines"]
    several = questions.settings["search"]["fit_seeds"]
    found = {
        **questions.summary["sha256"],
        "arms": made,
        "seeds": seeds,
        "output": "test",
        "comparisons": sorted(pairs),
        "--allow-ungraded": args.allow_ungraded,
    }
    expected = {
        **final["test"]["sha256"],
        "arms": fits(final["test"]["arm"]),
        "seeds": {name: [0] if name in single else several for name in seeds},
        "output": final["results"].get(args.output.name),
        "comparisons": planned(final["groups"], args.output.name),
        "--allow-ungraded": False,
    }
    names = found.keys() | expected.keys()
    if missing:
        # This run only gives the rankings that the judges need.
        names -= {"qrels", "undecidable"}
    wrong = sorted(n for n in names if found.get(n) != expected.get(n))
    if wrong:
        raise ValueError(f"not the registered test run: {', '.join(wrong)}")
    return [*earlier, attempt]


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


def record(questions, attempts, state):
    """Write down when the last attempt at the test run started or finished."""
    if attempts:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        attempts[-1][state] = now
        questions.record.parent.mkdir(mode=0o700, exist_ok=True)
        private_directory(questions.record.parent)
        write_jsonl(questions.record, attempts)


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
    systems, arms = rank_all(questions, config, folder)
    pairs = [tuple(pair) for pair in config["set"].get("comparisons", ())]
    missing = {
        name: count
        for name, rankings in systems.items()
        if (count := questions.open_results(rankings)["ungraded_top10"])
    }
    attempts = check(questions, arms, pairs, missing, args)
    if args.rankings:
        rows = [
            {name: ranks[place][:DEPTH] for name, ranks in systems.items()}
            for place in range(len(questions.keys))
        ]
        write_jsonl(
            args.rankings,
            (
                {"key": key, "ranks": row}
                for key, row in zip(questions.keys, rows, strict=True)
            ),
        )
    if missing and not args.allow_ungraded:
        print(json.dumps({"ungraded_top10": missing}), file=sys.stderr)
        return UNGRADED
    descriptive = args.allow_ungraded or questions.split is None
    record(questions, attempts, "started")
    result = score(questions, pairs, systems, arms)
    write_jsonl(args.output, [{"descriptive": descriptive, **result}])
    record(questions, attempts, "finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
