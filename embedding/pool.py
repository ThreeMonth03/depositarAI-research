"""Create blind packets and require coordinator rulings before comparison."""

import argparse
import copy
import os
import re
import secrets
from pathlib import Path

from embedding.artifacts import (
    jsonl,
    private_directory,
    private_file,
    sha256,
    write_jsonl,
)
from embedding.evaluate import (
    checkpoint_name,
    dev_turns,
    one_record,
    read_json,
)
from embedding.metrics import (
    bootstrap,
    by_turn,
    clears_stop_rule,
    groups,
    mean_scores,
)
from embedding.retrieve import verify_host

SCHEMA_FIELDS = {"blind_id", "grade", "undecidable", "reason"}


def rankings(directory, queries, arms):
    keys = {query["key"] for query in queries}
    result = {}
    for arm in arms:
        record = one_record(directory / f"{arm}-ranked.jsonl")
        items = record["rankings"]
        if record["arm"] != arm or items.keys() != keys:
            raise ValueError("ranking covers the wrong arm or dev turns")
        if any(
            len(ids) != 50 or len(set(ids)) != 50 for ids in items.values()
        ):
            raise ValueError("each turn needs 50 unique ranked datasets")
        result[arm] = items
    return result


def missing_pairs(queries, rankings_by_arm):
    by_pair = {}
    for query in queries:
        key = query["key"]
        judged = set(query["grades"]).union(query["undecidable"])
        for arm, items in rankings_by_arm.items():
            for dataset in set(items[key][:10]) - judged:
                by_pair.setdefault((key, dataset), set()).add(arm)
    return by_pair


def evidence(metadata, fallback, dataset_id):
    if dataset_id not in metadata:
        return fallback[dataset_id]
    dataset = metadata[dataset_id]
    fields = (
        "name",
        "title",
        "language",
        "start_time",
        "end_time",
        "spatial",
        "data_type",
        "project",
        "tags",
    )
    resources = dataset["resources"]
    notes = dataset["notes"] or ""
    return {
        **{key: dataset[key] for key in fields},
        "notes_excerpt": notes[:750],
        "notes_truncated": len(notes) > 750,
        "resources": [
            {
                "name": res["name"],
                "format": res["format"],
                "description_excerpt": (res["description"] or "")[:100],
            }
            for res in resources[:14]
        ],
        "resources_truncated": len(resources) > 14,
    }


def make_pool(directory, dev, bakeoff, arms):
    index = one_record(directory / "evaluation.jsonl")
    queries = index["queries"]
    deck = private_file(dev / "dev.v2.json")
    catalog = private_file(dev / "catalog-metadata.json")
    corpus = private_file(bakeoff / "corpus.json.gz")
    for field, path in (
        ("questions", deck),
        ("catalog", catalog),
        ("corpus", corpus),
    ):
        if sha256(path) != index[f"{field}_sha256"]:
            raise ValueError("judging evidence changed")
    prompts = dev_turns(read_json(deck))
    metadata = {dataset["id"]: dataset for dataset in read_json(catalog)}
    corpus_data = read_json(corpus)
    fallback = {
        row["id"]: {
            "title": row["title"],
            "index_text_excerpt": " ".join(
                corpus_data["unique_chunks"][key] for key in row["chunks"][:2]
            )[:1000],
            "metadata_missing": True,
        }
        for row in corpus_data["datasets"]
        if row["id"] not in metadata
    }
    missing = missing_pairs(queries, rankings(directory, queries, arms))
    write_pool(directory, missing, prompts, metadata, fallback)


def write_pool(directory, missing, prompts, metadata, fallback):
    if (directory / "pool-map.jsonl").exists():
        raise ValueError("blind identities already assigned")
    turns, datasets, mapping, rows = {}, {}, [], []
    for (key, dataset), arms in sorted(missing.items()):
        blind_id = secrets.token_hex(32)
        turns.setdefault(key, secrets.token_hex(8))
        datasets.setdefault(dataset, secrets.token_hex(8))
        rows.append(
            {
                "blind_id": blind_id,
                "turn": turns[key],
                "dataset": datasets[dataset],
            }
        )
        mapping.append(
            {
                "blind_id": blind_id,
                "turn_key": key,
                "dataset_id": dataset,
                "arms": sorted(arms),
            }
        )
    shuffle = secrets.SystemRandom().shuffle
    shuffle(rows)
    prompt_rows = list(turns.items())
    dataset_rows = list(datasets.items())
    shuffle(prompt_rows)
    shuffle(dataset_rows)
    packet = {
        "schema_version": 1,
        "turns": {alias: prompts[key] for key, alias in prompt_rows},
        "datasets": {
            alias: evidence(metadata, fallback, dataset)
            for dataset, alias in dataset_rows
        },
        "pairs": rows,
    }
    write_jsonl(directory / "blind-packet.jsonl", [packet])
    write_jsonl(directory / "pool-map.jsonl", mapping)


def checked_ratings(rows, expected):
    found = {}
    for row in rows:
        blind_id = row.get("blind_id")
        grade = row.get("grade")
        flag = row.get("undecidable")
        if (
            set(row) != SCHEMA_FIELDS
            or not isinstance(blind_id, str)
            or not re.fullmatch(r"[0-9a-f]{64}", blind_id)
        ):
            raise ValueError("invalid judgment record")
        if blind_id not in expected or blind_id in found:
            raise ValueError("duplicate or unexpected blind ID")
        decided = type(grade) is int and grade in (0, 1, 2)
        if not (
            (decided and flag is False) or (grade is None and flag is True)
        ):
            raise ValueError("invalid grade and undecidable combination")
        if not isinstance(row["reason"], str) or not row["reason"].strip():
            raise ValueError("each judgment needs a reason")
        found[blind_id] = row
    if found.keys() != expected:
        raise ValueError("judgments are incomplete")
    return found


def judges(directory, expected):
    if not expected:
        return {}, {}
    return tuple(
        checked_ratings(
            read_json(directory / f"judge-{judge}.json")["judgments"], expected
        )
        for judge in (1, 2)
    )


def handoff(directory):
    packet = one_record(directory / "blind-packet.jsonl")
    expected = {item["blind_id"] for item in packet["pairs"]}
    first, second = judges(directory, expected)
    rows = [
        {
            "blind_id": item["blind_id"],
            **packet["turns"][item["turn"]],
            "dataset": packet["datasets"][item["dataset"]],
            "judge_1": first[item["blind_id"]],
            "judge_2": second[item["blind_id"]],
        }
        for item in packet["pairs"]
        if first[item["blind_id"]]["grade"]
        != second[item["blind_id"]]["grade"]
    ]
    output = directory / "disagreements.jsonl"
    write_jsonl(output, rows)
    print(f"Judged {len(expected)} pairs, {len(rows)} disagreements. {output}")


def extended_queries(directory, queries, by_arm):
    mapping = list(jsonl(private_file(directory / "pool-map.jsonl")))
    ids = {row["blind_id"] for row in mapping}
    expected = missing_pairs(queries, by_arm)
    actual = {
        (row["turn_key"], row["dataset_id"]): set(row["arms"])
        for row in mapping
    }
    if (
        actual != expected
        or len(ids) != len(mapping)
        or len(mapping) != len(actual)
    ):
        raise ValueError("pool map does not cover the current top ten")
    first, second = judges(directory, ids)
    disputed = {
        key for key in ids if first[key]["grade"] != second[key]["grade"]
    }
    decision_path = directory / "decisions.jsonl"
    rows = (
        jsonl(private_file(decision_path))
        if disputed or decision_path.exists()
        else ()
    )
    decisions = checked_ratings(rows, disputed)
    selected = {row["key"]: row for row in copy.deepcopy(queries)}
    counts = {
        arm: {"newly_judged": 0, "newly_graded": 0, "undecidable": 0}
        for arm in by_arm
    }
    for row in mapping:
        key, dataset, blind_id = (
            row["turn_key"],
            row["dataset_id"],
            row["blind_id"],
        )
        grade = decisions.get(blind_id, first[blind_id])["grade"]
        if grade is None:
            selected[key]["undecidable"].append(dataset)
        else:
            selected[key]["grades"][dataset] = grade
        for arm in row["arms"]:
            counts[arm]["newly_judged"] += 1
            counts[arm][
                "undecidable" if grade is None else "newly_graded"
            ] += 1
    return list(selected.values()), counts


def compare(directory, arms, merge_only, pairs=()):
    if any(
        base == candidate or not {base, candidate}.issubset(arms)
        for base, candidate in pairs
    ):
        raise ValueError("paired comparisons require two distinct ranked arms")
    index = one_record(directory / "evaluation.jsonl")
    before = index["queries"]
    by_arm = rankings(directory, before, arms)
    after, counts = extended_queries(directory, before, by_arm)
    write_jsonl(
        directory / "extended-evaluation.jsonl", [{**index, "queries": after}]
    )
    if merge_only:
        return
    selected = groups(before)
    reports = {"pool_counts": counts}
    for phase, queries in (("before", before), ("after", after)):
        reports[phase] = score_phase(
            queries, by_arm, selected, set(index["newest"]), pairs
        )
    write_jsonl(directory / "phase2-aggregate.jsonl", [reports])


def score_phase(queries, by_arm, selected, newest, pairs=()):
    scores = {arm: by_turn(queries, by_arm[arm]) for arm in by_arm}
    recent = {arm: by_turn(queries, by_arm[arm], newest) for arm in by_arm}
    selected = {**selected, "newest": selected["overall"]}
    trained = [arm for arm in by_arm if arm != "A"]
    metrics, deltas = {}, {}
    for group, turns in selected.items():
        arm_scores = recent if group == "newest" else scores
        metrics[group] = {
            arm: mean_scores(arm_scores[arm], turns) for arm in by_arm
        }
        deltas[group] = {
            arm: bootstrap(arm_scores["A"], arm_scores[arm], turns)
            for arm in trained
        }
    return {
        "scores": metrics,
        "paired_bootstrap": deltas,
        "additional_paired_bootstrap": {
            f"{candidate}-{base}": bootstrap(
                scores[base], scores[candidate], selected["overall"]
            )
            for base, candidate in pairs
        },
        "clears_stop_rule": {
            arm: clears_stop_rule(deltas["overall"][arm]) for arm in trained
        },
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    stage = parser.add_subparsers(dest="stage", required=True)
    packet = stage.add_parser("packet")
    packet.add_argument("dev", type=Path)
    packet.add_argument("bakeoff", type=Path)
    stage.add_parser("handoff")
    comparison = stage.add_parser("compare")
    comparison.add_argument("--merge-only", action="store_true")
    comparison.add_argument(
        "--paired",
        nargs=2,
        action="append",
        type=checkpoint_name,
        metavar=("BASE", "CANDIDATE"),
        default=[],
        help="also report an overall paired interval for CANDIDATE minus BASE",
    )
    for command in (packet, comparison):
        command.add_argument(
            "--arms",
            nargs="+",
            type=checkpoint_name,
            default=("A", "B1", "B2"),
        )
    args = parser.parse_args()
    verify_host("cpu")
    directory = private_directory(args.work)
    if args.stage != "handoff" and (
        "A" not in args.arms or len(set(args.arms)) < 2
    ):
        parser.error("choose A and at least one trained checkpoint")
    if args.stage == "packet":
        make_pool(directory, args.dev, args.bakeoff, args.arms)
    elif args.stage == "handoff":
        handoff(directory)
    else:
        compare(directory, args.arms, args.merge_only, args.paired)


if __name__ == "__main__":
    main()
