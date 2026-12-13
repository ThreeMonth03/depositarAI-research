"""Build private query groups and assemble the screened AC-1 bundle."""

import argparse
import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from embedding.artifacts import (
    jsonl,
    private_directory,
    private_file,
    sample_key,
    sha256,
    write_jsonl,
)
from embedding.catalog import normalized
from embedding.dedup import cpu_encoder
from embedding.sources import valid
from reranker.mining import product_cpu, product_window
from reranker.public_mining import (
    DUPLICATE_LIMIT,
    MIN_QUERY_COSINE,
    RANK_DEPTH,
    RRF_OFFSET,
    mine_public,
    public_coverage,
)
from reranker.review import adjudicate, negative_summary, prune, sample
from reranker.screen import CHECKS, STAGES, group_id, overlap_model
from reranker.sources import (
    CATALOG_LICENCES,
    LICENCES,
    catalog_documents,
    catalog_groups,
    catalog_templates,
    public_rows,
)

PASSAGE_FIELDS = ("source", "id", "title", "text", "licence", "attribution")
MIN_PUBLIC_NEGATIVES = 2000
MIN_PACKET_NEGATIVES = 100
LANGUAGES = {"en", "zh-TW", "mixed"}


def read_json(path):
    return json.loads(private_file(path).read_text(encoding="utf-8"))


def read_groups(path):
    return list(jsonl(private_file(path)))


def unique(rows):
    """Keep one deterministic positive per normalized query."""
    by_query = {}
    for row in rows:
        key = normalized(row["query"])
        if key:
            by_query.setdefault(key, row)
    return list(by_query.values())


def build_public(args):
    ledger = {}
    receipt = read_json(args.b_v4)
    required = set(LICENCES) - {"squad"}
    if not required <= receipt.keys():
        raise ValueError("missing source in the B-v4 ledger")
    b_v4 = {name: receipt[name] for name in required}
    rows = unique(public_rows(private_directory(args.inputs), b_v4, ledger))
    work = private_directory(args.work)
    output = work / "public-groups.jsonl"
    write_jsonl(output, rows)
    write_jsonl(
        work / "public-ledger.json",
        [{"sources": ledger, "groups_sha256": sha256(output)}],
    )
    print(json.dumps(summary(rows), sort_keys=True))


def build_pool(args):
    work = private_directory(args.work)
    public = private_file(args.public)
    ledger = read_json(args.ledger)
    if ledger["groups_sha256"] != sha256(public):
        raise ValueError("public groups do not match their source ledger")
    publishers = read_json(args.publishers)
    catalog_counts = Counter()
    generated = [
        row
        for entry, licence in catalog_documents(
            args.snapshot, publishers, counts=catalog_counts
        )
        for row in catalog_groups(entry, licence)
    ]
    catalog = unique(generated)
    public_groups = read_groups(public)
    if not catalog or {r["source"] for r in public_groups} != LICENCES.keys():
        raise ValueError("incomplete source coverage")
    # A query from multiple inputs belongs to one group for screening and mix.
    rows = unique([*catalog, *public_groups])
    output = work / "groups.jsonl"
    write_jsonl(output, rows)
    sources = {
        "catalog": {
            "snapshot_sha256": sha256(args.snapshot),
            "publisher_ledger_sha256": sha256(args.publishers),
        },
        **ledger["sources"],
    }
    write_jsonl(
        work / "source-ledger.json",
        [{"sources": sources, "groups_sha256": sha256(output)}],
    )
    print(
        json.dumps(
            {
                "catalog_filters": {
                    **catalog_counts,
                    "valid_generated_groups": len(generated),
                    "unique_groups": len(catalog),
                },
                "counts": summary(rows),
            },
            sort_keys=True,
        )
    )


def blind_packet(args):
    work = private_directory(args.work)
    cards, key = sample(
        read_groups(args.groups),
        args.per_stratum,
        public_only=args.public_only,
    )
    if args.public_only:
        verify_public_sample(key)
    packet = work / "blind-packet.jsonl"
    write_jsonl(packet, cards)
    write_jsonl(
        work / "blind-key.json",
        [
            {
                "packet_sha256": sha256(packet),
                "groups_sha256": sha256(args.groups),
                "items": key,
            }
        ],
    )
    print(json.dumps({"cards": len(cards)}))


def verify_public_sample(items):
    negative_languages = Counter()
    positives = 0
    for item in items:
        source, language, *_ = item["stratum"].split("/")
        if source not in LICENCES or language not in LANGUAGES:
            raise ValueError("invalid public review stratum")
        if item["position"]:
            negative_languages[language] += 1
        else:
            positives += 1
    if (
        not positives
        or negative_languages.keys() != LANGUAGES
        or negative_languages.total() < MIN_PACKET_NEGATIVES
    ):
        raise ValueError("insufficient public review coverage")


def group_review(args, *, public_only=False):
    key = read_json(args.key)
    if key["groups_sha256"] != sha256(private_file(args.groups)):
        raise ValueError("blind review was drawn from a different input")
    if public_only:
        verify_public_sample(key["items"])
    labels, disagreements = adjudicate(
        key["items"],
        key["packet_sha256"],
        read_json(args.first),
        read_json(args.second),
        read_json(args.arbitration),
    )
    rows = read_groups(args.groups)
    accepted = list(prune(rows, key["items"], labels))
    report = {
        "input_sha256": key["groups_sha256"],
        "packet_sha256": key["packet_sha256"],
        "reviewed": len(labels),
        "disagreements": disagreements,
        "strata": dict(Counter(k["stratum"] for k in key["items"])),
        "before": summary(rows),
        "after": summary(accepted),
        "negatives_before": negative_summary(rows),
        "negatives_after": negative_summary(accepted),
    }
    return accepted, report


def apply_review(args):
    work = private_directory(args.work)
    accepted, report = group_review(args)
    output = work / "reviewed.jsonl"
    write_jsonl(output, accepted)
    report["output_sha256"] = sha256(output)
    write_jsonl(work / "review-receipt.json", [report])
    print(json.dumps(report, sort_keys=True))


def mix(rows):
    if {r["source"] for r in rows} != {"catalog", *LICENCES}:
        raise ValueError("screened mix must cover every approved source")
    if {r["language"] for r in rows if r["source"] == "catalog"} != LANGUAGES:
        raise ValueError("screened catalog must cover zh-TW, en and mixed")
    require_public_coverage(rows)
    return sorted(rows, key=lambda row: sample_key(row["query"]))


def require_public_coverage(rows):
    coverage = public_coverage(rows)
    if (
        coverage.keys() != LANGUAGES
        or sum(coverage.values()) < MIN_PUBLIC_NEGATIVES
    ):
        raise ValueError(
            "insufficient hard-negative coverage in the public pool"
        )
    return coverage


def passage(doc):
    fields = {field: doc[field] for field in PASSAGE_FIELDS}
    licences = LICENCES.get(doc["source"], set(CATALOG_LICENCES.values()))
    if doc["source"] not in {"catalog", *LICENCES}:
        raise ValueError("unexpected training document source")
    if doc["licence"] not in licences:
        raise ValueError("unexpected training document licence")
    return fields


def training_row(row):
    if row["language"] not in LANGUAGES:
        raise ValueError("unexpected query language")
    if len(row["negatives"]) > (2 if row["source"] == "catalog" else 1):
        raise ValueError("unexpected mined negative")
    docs = (row["document"], *row["negatives"])
    if any(doc["source"] != row["source"] for doc in docs):
        raise ValueError("group includes another source")
    negatives = []
    for doc in row["negatives"]:
        negative = passage(doc)
        if "negative_type" in doc:
            negative["negative_type"] = doc["negative_type"]
        negatives.append(negative)
    return {
        "query": row["query"],
        "language": row["language"],
        "positive": passage(row["document"]),
        "negatives": negatives,
    }


def summary(rows):
    grouped, passages = Counter(), Counter()
    for row in rows:
        doc = row["document"]
        grouped[row["source"], row["language"], doc["licence"]] += 1
        for item in (doc, *row["negatives"]):
            passages[item["source"], row["language"], item["licence"]] += 1
    return [
        {
            "source": source,
            "language": lang,
            "licence": licence,
            "query_groups": grouped[source, lang, licence],
            "passages": passages[source, lang, licence],
        }
        for source, lang, licence in sorted(grouped.keys() | passages.keys())
    ]


def screened(path, review_receipt, receipts):
    previous = review_receipt["output_sha256"]
    for receipt, stage in zip(receipts, STAGES, strict=True):
        if (
            receipt["stage"] != stage
            or receipt["input_sha256"] != previous
            or receipt["recheck_overlaps"] != 0
            or receipt["questions"] <= 0
            or receipt["inputs"] != receipt["removed"] + receipt["kept"]
            or receipt["kept"] <= 0
        ):
            raise ValueError("invalid screening chain")
        previous = receipt["output_sha256"]
    if sha256(private_file(path)) != previous:
        raise ValueError("bundle input does not match probe screening")
    rows = read_groups(path)
    if len(rows) != receipts[-1]["kept"] or len(rows) != len(unique(rows)):
        raise ValueError("invalid screened query group counts")
    return rows


def apply_sealed_report(rows, counts, dropped_ids):
    total = counts["overlapping_groups"]
    per_check = [counts[check] for check in CHECKS]
    if set(counts) != {*CHECKS, "overlapping_groups"} or any(
        type(count) is not int or count < 0 for count in [total, *per_check]
    ):
        raise ValueError("invalid sealed counts")
    if not max(per_check) <= total <= sum(per_check):
        raise ValueError("inconsistent sealed counts")
    if not isinstance(dropped_ids, list) or not all(
        isinstance(key, str) for key in dropped_ids
    ):
        raise ValueError("invalid sealed drop list")
    by_id = {group_id(row): row for row in rows}
    dropped = set(dropped_ids)
    if (
        len(dropped_ids) != total
        or len(dropped) != total
        or not dropped <= by_id.keys()
    ):
        raise ValueError("sealed drop list does not match the screened pool")
    return [row for key, row in by_id.items() if key not in dropped]


def expand_catalog(rows, documents):
    survivors = {
        row["document"]["id"]: row["document"]
        for row in rows
        if row["source"] == "catalog"
    }
    additional = []
    for entry, licence in documents:
        if (doc := survivors.get(f"catalog/{entry['dataset_id']}")) is None:
            continue
        for variant in catalog_templates(entry, licence):
            if variant["document"] != doc:
                raise ValueError(
                    "catalog template does not match the screened positive"
                )
            if valid(variant):
                additional.append(variant)
    return unique([*rows, *additional])


def replan(args):
    product_cpu(args.threads)
    work = private_directory(args.work)
    receipts = [read_json(path) for path in args.receipts]
    rows = screened(args.groups, read_json(args.input_receipt), receipts)
    rows = apply_sealed_report(
        rows, read_json(args.sealed_counts), read_json(args.sealed_drops)
    )
    ledger = read_json(args.ledger)["sources"]
    if ledger["catalog"] != {
        "snapshot_sha256": sha256(private_file(args.snapshot)),
        "publisher_ledger_sha256": sha256(private_file(args.publishers)),
    }:
        raise ValueError("catalog inputs do not match the source ledger")
    for row in rows:
        training_row(row)
        if row["source"] in LICENCES and row["negatives"]:
            raise ValueError(
                "public mining input must be the screened positive pool"
            )
    documents = catalog_documents(args.snapshot, read_json(args.publishers))
    expanded = expand_catalog(rows, documents)
    model = overlap_model(args.cpu_model)
    mined = mine_public(expanded, cpu_encoder(args.cpu_model, args.threads))
    coverage = require_public_coverage(mined)
    product_window()
    output = work / "candidates.jsonl"
    write_jsonl(output, mined)
    report = {
        "input_sha256": receipts[-1]["output_sha256"],
        "output_sha256": sha256(output),
        "source_ledger_sha256": sha256(args.ledger),
        "initial_by_source": dict(Counter(row["source"] for row in rows)),
        "catalog_groups_added": len(expanded) - len(rows),
        "public_groups_with_negatives_by_language": coverage,
        "public_mining": {
            "model": model,
            "rank_depth": RANK_DEPTH,
            "rrf_offset": RRF_OFFSET,
            "min_query_cosine": MIN_QUERY_COSINE,
            "duplicate_limit": DUPLICATE_LIMIT,
        },
    }
    write_jsonl(work / "replan-receipt.json", [report])
    print(json.dumps(report, sort_keys=True))


def finalize(args):
    work = private_directory(args.work)
    output = work / "bundle"
    if output.exists():
        raise FileExistsError("bundle already exists")
    replan_receipt = read_json(args.input_receipt)
    receipts = [read_json(path) for path in args.receipts]
    rows = screened(args.groups, replan_receipt, receipts)
    sealed_counts = read_json(args.sealed_counts)
    retained = apply_sealed_report(
        rows, sealed_counts, read_json(args.sealed_drops)
    )
    keep = {group_id(row) for row in retained}
    reviewed, review = group_review(args, public_only=True)
    rows = mix([row for row in reviewed if group_id(row) in keep])
    if replan_receipt["source_ledger_sha256"] != sha256(
        private_file(args.ledger)
    ):
        raise ValueError("bundle source ledger does not match mining")
    sources = read_json(args.ledger)["sources"]
    product = read_json(args.identity)
    aggregate = summary(rows)
    totals = {
        "query_groups": len(rows),
        "passages": sum(c["passages"] for c in aggregate),
        "counts": aggregate,
        "public_groups_with_negatives_by_language": public_coverage(rows),
        **negative_summary(rows),
    }
    tmp = Path(tempfile.mkdtemp(dir=work, prefix=".bundle-"))
    try:
        pairs = tmp / "groups.jsonl"
        write_jsonl(pairs, map(training_row, rows))
        manifest = {
            "format": 1,
            "provenance": sources,
            "candidate_stack": product,
            "public_mining": replan_receipt["public_mining"],
            **totals,
            "sha256": {pairs.name: sha256(pairs)},
        }
        write_jsonl(tmp / "manifest.json", [manifest])
        tmp.rename(output)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    print(
        json.dumps(
            {
                "manifest_sha256": sha256(output / "manifest.json"),
                "screened_input_sha256": receipts[-1]["output_sha256"],
                "sealed_counts": sealed_counts,
                "retained_by_source": Counter(row["source"] for row in rows),
                "public_review": review,
                **totals,
            },
            sort_keys=True,
        )
    )


def command(subs, name, callback, *paths):
    parser = subs.add_parser(name)
    parser.set_defaults(callback=callback)
    parser.add_argument("--work", type=Path, required=True)
    for path in paths:
        parser.add_argument(f"--{path}", type=Path, required=True)
    return parser


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(required=True)
    command(subs, "public", build_public, "inputs", "b-v4")
    command(
        subs, "pool", build_pool, "snapshot", "publishers", "public", "ledger"
    )
    blind = command(subs, "blind", blind_packet, "groups")
    blind.add_argument("--public-only", action="store_true")
    blind.add_argument(
        "--per-stratum",
        type=int,
        choices=range(1, 101),
        default=20,
        metavar="1..100",
    )
    command(
        subs,
        "review",
        apply_review,
        "groups",
        "key",
        "first",
        "second",
        "arbitration",
    )
    replan_cmd = command(
        subs,
        "replan",
        replan,
        "groups",
        "input-receipt",
        "sealed-counts",
        "sealed-drops",
        "ledger",
        "snapshot",
        "publishers",
        "cpu-model",
    )
    replan_cmd.add_argument(
        "--receipts", type=Path, nargs=len(STAGES), required=True
    )
    replan_cmd.add_argument("--threads", type=int, default=4)
    bundle = command(
        subs,
        "bundle",
        finalize,
        "groups",
        "input-receipt",
        "ledger",
        "identity",
        "sealed-counts",
        "sealed-drops",
        "key",
        "first",
        "second",
        "arbitration",
    )
    bundle.add_argument(
        "--receipts", type=Path, nargs=len(STAGES), required=True
    )
    args = parser.parse_args()
    try:
        args.callback(args)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        parser.exit(2, "Private data preparation failed.\n")


if __name__ == "__main__":
    main()
