"""Mine screened negatives from the product's two branches and fused pool."""

import argparse
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from embedding.artifacts import (
    jsonl,
    private_directory,
    private_file,
    sha256,
    write_jsonl,
)
from embedding.catalog import grams, normalized, similar
from embedding.filter_mined import filter_negatives
from reranker.review import negative_summary
from reranker.sources import YEAR

SELECTION_VERSION = 3
YEAR_CONFLICT = "year_conflict"


def product_window():
    now = datetime.now(timezone.utc)
    if now.hour == 20 and now.minute < 50:
        raise RuntimeError("product CPU pause")


def product_cpu(threads):
    """Limit local CPU work before loading any model or product runtime."""
    product_window()
    if not 1 <= threads <= 4:
        raise ValueError("use one to four CPU threads")
    os.nice(19)
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:threads])
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""


def titles_and_aliases(doc):
    return {
        key
        for value in (doc["title"], *doc.get("aliases", ()))
        if (key := normalized(value))
    }


def equivalent(positive, candidate):
    if candidate["id"] == positive["id"] or (
        candidate.get("entity")
        and candidate["entity"] == positive.get("entity")
    ):
        return True
    if not set(positive.get("resource_keys", ())).isdisjoint(
        candidate.get("resource_keys", ())
    ):
        return True
    left, right = map(titles_and_aliases, (positive, candidate))
    if left & right or (
        left.intersection(map(normalized, candidate.get("tags", ())))
        or right.intersection(map(normalized, positive.get("tags", ())))
    ):
        return True
    description, other = (
        normalized(doc.get("description", "")) for doc in (positive, candidate)
    )
    return normalized(positive["text"]) == normalized(candidate["text"]) or (
        bool(description and other)
        and similar(grams(description), grams(other), 0.82)
    )


def negative_type(group, candidate):
    positive = group["document"]
    if equivalent(positive, candidate) or candidate["id"] in group.get(
        "excluded", ()
    ):
        return None
    if not filter_negatives({**group, "negatives": [candidate]})["negatives"]:
        return None
    year, years = group.get("required_year"), candidate["years"]
    if year and years and year not in years:
        if len(years) == 1 and year not in YEAR.findall(candidate["text"]):
            return YEAR_CONFLICT
        return None
    left, right = (
        grams(normalized(doc["title"])) for doc in (positive, candidate)
    )
    if similar(left, right, 0.82):
        return None
    return "topical_same_year" if year and year in years else "topical"


def select_negatives(group, docs, fused, branches):
    supported = set(branches["lexical"]) | set(branches["vector"])
    ranked = []
    for key in dict.fromkeys(fused):
        if key in supported and (candidate := docs.get(key)):
            if kind := negative_type(group, candidate):
                ranked.append({**candidate, "negative_type": kind})
    topical = next(
        (d for d in ranked if d["negative_type"] != YEAR_CONFLICT), None
    )
    conflict = next(
        (d for d in ranked if d["negative_type"] == YEAR_CONFLICT), None
    )
    if topical and conflict:
        return [d for d in ranked if d is topical or d is conflict]
    return ranked[:2]


def cpu_index(base):
    class CpuIndex(base):
        @staticmethod
        def json_request(transport, url, payload=None, *, authorization=None):
            if payload is not None and url.rsplit("/", 1)[-1] == "embed":
                payload = {
                    **payload,
                    "options": {
                        **payload["options"],
                        "num_gpu": 0,
                        "num_thread": min(2, len(os.sched_getaffinity(0))),
                    },
                }
            return base.json_request(
                transport, url, payload, authorization=authorization
            )

    return CpuIndex


class ProductCandidates:
    """Run the product's native retrieval path against a pinned CPU stack."""

    def __init__(self, identity):
        from search.api.retrieval.index import IndexClient
        from search.api.shared.catalog import sealed_bundle, withdrawals
        from search.api.shared.config import Settings

        self.settings = Settings.from_environment()
        self.bundle = sealed_bundle(self.settings)
        self.withdrawals = withdrawals
        self.client_class = cpu_index(IndexClient)
        self.withdrawn = withdrawals(self.settings).ids
        self.top_k = 2 * self.settings.rerank_candidates
        self.identity = {
            "source": self.settings.revision,
            "catalog": self.bundle.manifest_sha256,
        }
        if self.identity != identity:
            raise ValueError("candidate stack identity changed")

    def query(self, text):
        from search.api.retrieval.pipeline import retrieve_with_embedding
        from search.catalog.query import normalize_query

        product_window()
        text = normalize_query(text)
        client = self.client_class(self.bundle, self.withdrawn)
        fused, branches = retrieve_with_embedding(
            client, [text], {}, self.top_k
        )
        if self.withdrawn != self.withdrawals(self.settings).ids:
            raise ValueError("candidate eligibility changed")
        return [item.id for item in fused], branches


def load_documents(path):
    docs = {}
    for group in jsonl(private_file(path)):
        if group["source"] == "catalog":
            doc = group["document"]
            docs[doc["id"].removeprefix("catalog/")] = doc
    return docs


def mine_one(group, docs, product):
    if group["source"] != "catalog":
        return group
    key = group["document"]["id"].removeprefix("catalog/")
    if (
        key not in product.bundle.condition_metadata
        or key in product.withdrawn
    ):
        return None
    if group["query_kind"] == "tags":
        return group
    fused, branches = product.query(group["query"])
    return {
        **group,
        "negatives": select_negatives(group, docs, fused, branches),
    }


def mine(args):
    product_cpu(args.threads)
    work = private_directory(args.work)
    identity = json.loads(private_file(args.identity).read_text())
    product = ProductCandidates(identity)
    input_file = private_file(args.groups)
    digest = sha256(input_file)
    docs = load_documents(input_file)
    raw = list(jsonl(input_file))
    pending = [row for row in raw if row["source"] == "catalog"]
    public = [row for row in raw if row["source"] != "catalog"]
    if not pending or not public:
        raise ValueError("missing candidate cohort")
    for start in range(0, len(pending), args.batch):
        product_window()
        part = work / f"part-{start:08d}.jsonl"
        header = {
            "selection_version": SELECTION_VERSION,
            "input_sha256": digest,
            "product": identity,
            "batch": args.batch,
            "start": start,
        }
        if part.exists():
            previous = list(jsonl(private_file(part)))
            if not previous or previous[0] != header:
                raise ValueError("mining checkpoint belongs to another input")
            continue
        batch = pending[start : start + args.batch]
        result = (mine_one(group, docs, product) for group in batch)
        write_jsonl(
            part,
            (
                header,
                *(item for item in result if item is not None),
            ),
        )
    output = work / "mined.jsonl"
    parts = (
        work / f"part-{n:08d}.jsonl"
        for n in range(0, len(pending), args.batch)
    )
    catalog = [
        row for part in parts for row in list(jsonl(private_file(part)))[1:]
    ]
    write_jsonl(output, [*catalog, *public])
    print(
        json.dumps(
            {
                "catalog_groups": len(catalog),
                "catalog_groups_excluded_by_eligibility": len(pending)
                - len(catalog),
                "catalog_groups_by_query_kind": dict(
                    Counter(r["query_kind"] for r in catalog)
                ),
                "public_groups": len(public),
                **negative_summary(catalog),
            },
            sort_keys=True,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("groups", "identity", "work"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch", type=int, choices=(1, 4, 8, 16), default=4)
    try:
        mine(parser.parse_args())
    except (OSError, RuntimeError, ValueError, KeyError, ImportError):
        parser.exit(2, "Private product mining paused or failed.\n")


if __name__ == "__main__":
    main()
