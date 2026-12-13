"""Prepare reviewed scope chat data and record the proposed Phase 2 arms."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
import os
from pathlib import Path

from embedding.artifacts import (
    jsonl,
    private_directory,
    private_file,
    sha256,
    write_jsonl,
)
from scope12.data import LABELS
from scope12.label import card_id, read_progress, resolve
from scope12.model_io import PRODUCT_REVISION, REVIEW_MODELS, verify_product
from scope12.overlap import load_rows
from scopephase1.refreeze import partition_summary

BASE = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
BASE_REVISION = "fb3313d27dd71163eb24636a1845883489b542f2"
CONTEXT_TOKENS = 512
LORA = {
    "rank": 16,
    "alpha": 16,
    "dropout": 0.05,
    "learning_rate": 1e-4,
    "targets": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
}


def training_plan():
    return {
        "base": BASE,
        "base_revision": BASE_REVISION,
        "base_license": "Apache-2.0",
        "start_gate": "Finalize adjudication and select this base in AC-3",
        "shared": {
            "quantization": "NF4",
            "double_quantization": True,
            "compute_dtype": "float32",
            "attention": "eager",
            "gradient_checkpointing": True,
            "gradient_checkpointing_reentrant": False,
            "optimizer": "adamw",
            "max_tokens": CONTEXT_TOKENS,
            "micro_batch": 1,
            "gradient_accumulation": 8,
            "gradient_clip": 1.0,
            "warmup_ratio": 0.05,
            "seeds": [17, 29, 43],
            "minutes_per_arm_and_seed": 90,
            "initial_passes": [2, 3],
            "shuffle": "same order by seed across all arms",
            "objective": "assistant JSON completion and EOS only",
            "checkpoint_selection": "inner-validation",
            "paired_base_comparison": "validation",
        },
        "arms": {
            "qlora": {**LORA, "initializer": "default"},
            "ia3": {
                "targets": ["k_proj", "v_proj", "down_proj"],
                "feedforward": ["down_proj"],
                "initial_scale": 1.0,
                "learning_rate": 5e-4,
                "weight_decay": 0.0,
            },
            "nora_init": {
                **LORA,
                "initializer": "nora",
                "peft_version": "0.22.0",
                "preflight": "short feasibility and dense export check",
            },
        },
    }


def exact_progress(path, input_digest, identity, keys):
    results = read_progress(private_file(path), input_digest, identity)
    if set(results) != keys:
        raise ValueError("decisions must cover exactly the input ids")
    if any(
        row["decision"] is not None and row["decision"] not in LABELS
        for row in results.values()
    ):
        raise ValueError("decisions must use the scope schema")
    return results


def handoff(groups, labels, work):
    from search.model_policy import SCOPE_MODEL_DIGEST

    rows = load_rows(groups)
    digest = sha256(groups)
    teacher_path = labels / "teacher.jsonl"
    teacher = exact_progress(
        teacher_path, digest, SCOPE_MODEL_DIGEST, {r["id"] for r in rows}
    )
    blind = labels / "blind.jsonl"
    disagreements = {
        card_id(row): row
        for row in rows
        if row["construction"] != teacher[row["id"]]["decision"]
    }
    expected = [
        {"id": key, "query": disagreements[key]["query"]}
        for key in sorted(disagreements)
    ]
    if list(jsonl(private_file(blind))) != expected:
        raise ValueError("the blind packet does not match the disagreements")
    reviewers = {
        model: labels / f"review-{model.partition(':')[0]}.jsonl"
        for model in REVIEW_MODELS
    }
    judges = (
        {
            model: exact_progress(
                path, sha256(blind), REVIEW_MODELS[model], disagreements.keys()
            )
            for model, path in reviewers.items()
        }
        if disagreements
        else {}
    )
    resolved, counts = resolve(rows, teacher, list(judges.values()))
    pending = []
    for key, row in sorted(disagreements.items()):
        votes = {
            model: results[key]["decision"]
            for model, results in judges.items()
        }
        if len(set(votes.values())) == 1 and None not in votes.values():
            continue
        pending.append(
            {
                "id": row["id"],
                "construction": row["construction"],
                "teacher": teacher[row["id"]]["decision"],
                "blind_votes": votes,
                "reason": (
                    "invalid_reviewer_vote"
                    if None in votes.values()
                    else "reviewers_disagree"
                ),
            }
        )
    paths = {
        "resolved": work / "agreed.jsonl",
        "coordinator": work / "coordinator-review.json",
    }
    write_jsonl(paths["resolved"], resolved)
    write_jsonl(
        paths["coordinator"], [{"screened_sha256": digest, "rows": pending}]
    )
    receipt = {
        "screened_sha256": digest,
        "counts": dict(counts),
        "reviewer_invalid": {
            model: sum(vote["decision"] is None for vote in results.values())
            for model, results in judges.items()
        },
        "teacher_sha256": sha256(teacher_path),
        "blind_sha256": sha256(blind),
        "reviewer_sha256": {
            model: sha256(reviewers[model]) for model in judges
        },
        **{f"{name}_sha256": sha256(path) for name, path in paths.items()},
    }
    write_jsonl(work / "adjudication-manifest.json", [receipt])
    return {
        "rows": len(rows),
        "teacher_agreement": counts["teacher_agreement"],
        "blind_consensus": counts["blind_consensus"],
        "to_coordinator": len(pending),
        "reviewer_invalid": receipt["reviewer_invalid"],
    }


def coordinator_labels(path, packet, ids):
    (receipt,) = jsonl(private_file(path))
    if receipt["packet_sha256"] != sha256(packet):
        raise ValueError("coordinator decisions refer to another packet")
    decisions = receipt["decisions"]
    by_id = {row["id"]: row["label"] for row in decisions}
    if set(by_id) != ids or len(by_id) != len(decisions):
        raise ValueError("coordinator decisions must cover every pending id")
    if any(
        label is not None and label not in LABELS for label in by_id.values()
    ):
        raise ValueError("invalid coordinator label")
    return by_id


def resolved_labels(groups, adjudication, decisions, provisional):
    (manifest,) = jsonl(
        private_file(adjudication / "adjudication-manifest.json")
    )
    agreed = private_file(adjudication / "agreed.jsonl")
    packet = private_file(adjudication / "coordinator-review.json")
    if (
        manifest["screened_sha256"] != sha256(groups)
        or manifest["resolved_sha256"] != sha256(agreed)
        or manifest["coordinator_sha256"] != sha256(packet)
    ):
        raise ValueError("adjudication artifacts do not match the freeze")
    by_id = {row["id"]: row["label"] for row in jsonl(agreed)}
    (pending,) = jsonl(packet)
    ids = {row["id"] for row in pending["rows"]}
    if ids & by_id.keys() or ids | by_id.keys() != {
        r["id"] for r in load_rows(groups)
    }:
        raise ValueError("the adjudication must account for each screened id")
    if decisions is not None:
        by_id.update(coordinator_labels(decisions, packet, ids))
    elif ids and not provisional:
        raise ValueError(
            "complete coordinator decisions before the final export"
        )
    return {
        key: value for key, value in by_id.items() if value is not None
    }, ids


def inner_families(train):
    """Select whole training families for a checkpoint-selection fold."""
    by_family = defaultdict(Counter)
    total = Counter(row["label"] for row in train)
    for row in train:
        by_family[row["question_family"]][row["label"]] += 1

    def candidates():
        for size in (1, 2, 3):
            for families in combinations(sorted(by_family), size):
                counts = sum((by_family[key] for key in families), Counter())
                if set(counts) == set(total - counts) == set(LABELS):
                    yield abs(8 * counts.total() - len(train)), size, families

    best = min(candidates(), default=None)
    if best is None:
        raise ValueError("no whole-family inner fold covers all three classes")
    return set(best[2])


def chat_example(row, tokenizer):
    from search.api.conversation.engine import _scope_text
    from search.scope import _validate_query, scope_messages, scope_schema

    schema = scope_schema()
    if row["label"] not in schema["properties"]["decision"]["enum"]:
        raise ValueError("assistant target disagrees with the product schema")
    messages = scope_messages(_validate_query(_scope_text(row["query"])))
    answer = json.dumps({"decision": row["label"]}, separators=(",", ":"))
    prefix = tokenizer.apply_chat_template(
        messages, tokenize=True, return_dict=False, add_generation_prompt=True
    )
    messages.append({"role": "assistant", "content": answer})
    full = tokenizer.apply_chat_template(
        messages, tokenize=True, return_dict=False
    )
    if (
        full[: len(prefix)] != prefix
        or len(full) > CONTEXT_TOKENS
        or tokenizer.decode(full[len(prefix) :], skip_special_tokens=True)
        != answer
    ):
        raise ValueError(
            "the full prompt and JSON target must fit with a clean boundary"
        )
    return {
        "id": row["id"],
        "question_family": row["question_family"],
        "messages": messages,
    }, len(full)


def sft_splits(rows):
    train = [row for row in rows if row["partition"] == "train"]
    inner = inner_families(train)
    splits = {
        "train": [row for row in train if row["question_family"] not in inner],
        "inner-validation": [
            row for row in train if row["question_family"] in inner
        ],
        "validation": [
            row for row in rows if row["partition"] == "validation"
        ],
    }
    if any(
        {row["label"] for row in part} != set(LABELS)
        for part in splits.values()
    ):
        raise ValueError("every SFT split must cover all three labels")
    return splits


def export(groups, adjudication, assets, work, decisions, provisional):
    from transformers import AutoTokenizer
    from search.scope import scope_schema

    by_id, pending = resolved_labels(
        groups, adjudication, decisions, provisional
    )
    rows = [
        dict(row, label=by_id[row["id"]])
        for row in load_rows(groups)
        if row["id"] in by_id
    ]
    (frozen,) = jsonl(private_file(groups.with_name("screened-manifest.json")))
    if frozen["screened_sha256"] != sha256(groups):
        raise ValueError("the screened manifest does not match the input")
    minimum = frozen["minimum_validation_family_rows"]
    pending_review = bool(pending) and decisions is None
    summary = partition_summary(rows, 1 if pending_review else minimum)
    tokenizer = AutoTokenizer.from_pretrained(
        assets, local_files_only=True, fix_mistral_regex=True
    )
    splits = sft_splits(rows)
    all_examples = {
        name: [chat_example(row, tokenizer) for row in part]
        for name, part in splits.items()
    }
    counts = {}
    for name, examples in all_examples.items():
        path = work / f"{name}.jsonl"
        write_jsonl(path, (item for item, _ in examples))
        counts[name] = {
            "rows": len(examples),
            "labels": Counter(row["label"] for row in splits[name]),
            "families": len({row["question_family"] for row in splits[name]}),
            "max_tokens": max(length for _, length in examples),
            "sha256": sha256(path),
        }
    plan = training_plan()
    plan.update(
        {
            "product_revision": PRODUCT_REVISION,
            "scope_schema": scope_schema(),
            "screened_sha256": sha256(groups),
            "tokenizer_fix_mistral_regex": True,
            "tokenizer_sha256": {
                path.name: sha256(private_file(path))
                for path in sorted(assets.iterdir())
            },
            "adjudication_sha256": sha256(
                adjudication / "adjudication-manifest.json"
            ),
            "coordinator_decisions_sha256": sha256(decisions)
            if decisions
            else None,
            "pending_coordinator": len(pending) if decisions is None else 0,
            "provisional": pending_review,
            "minimum_validation_family_rows": minimum,
            "smallest_validation_family": summary[
                "smallest_validation_family"
            ],
            "splits": counts,
        }
    )
    write_jsonl(work / "sft-manifest.json", [plan])
    return {
        "rows": summary["rows"],
        "pending_coordinator": plan["pending_coordinator"],
        "smallest_validation_family": summary["smallest_validation_family"],
        "splits": {
            name: {
                key: value for key, value in info.items() if key != "sha256"
            }
            for name, info in counts.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    adjudicate = subcommands.add_parser("adjudicate")
    pack = subcommands.add_parser("export")
    for command, extra in (
        (adjudicate, ("labels",)),
        (pack, ("adjudication", "tokenizer")),
    ):
        for name in ("groups", "work", *extra):
            command.add_argument(f"--{name}", type=Path, required=True)
    pack.add_argument("--decisions", type=Path)
    pack.add_argument("--provisional", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    work = private_directory(args.work)
    if any(work.iterdir()):
        parser.error("use a fresh output directory")
    verify_product()
    if args.command == "adjudicate":
        report = handoff(args.groups, private_directory(args.labels), work)
    else:
        report = export(
            args.groups,
            private_directory(args.adjudication),
            private_directory(args.tokenizer),
            work,
            args.decisions,
            args.provisional,
        )
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
