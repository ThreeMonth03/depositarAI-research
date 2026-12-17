"""Score count-only AC-8 agreement on the frozen AC-3 dev turns."""

import argparse
import json
from pathlib import Path

from scopeft.fit import BASE_REVISION, LABELS
from scopeft.merge_served import ADAPTER_SHA256
from scopeft.replay import (
    PRODUCT_REVISION,
    frozen_dev,
    read_checkpoint,
    replay_counts,
)
from scopeft.stage_adapter import BASE_DIGEST


def load_arm(path, rows, digest):
    data = read_checkpoint(path, rows)
    identity = data["identity"]
    if (
        identity["model_digest"] != digest
        or identity["product_revision"] != PRODUCT_REVISION
        or len(data["turns"]) != len(rows)
    ):
        raise ValueError("expected a complete replay of the pinned arm")
    return data


def paired_agreement(rows, reference, served):
    by_label = {label: {"agree": 0, "total": 0} for label in LABELS}
    for row, before, after in zip(rows, reference, served, strict=True):
        counts = by_label[row["label"]]
        counts["total"] += 1
        counts["agree"] += before["decision"] in LABELS and (
            before["decision"] == after["decision"]
        )
    return {
        "agree": sum(counts["agree"] for counts in by_label.values()),
        "total": len(rows),
        "by_label": by_label,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dev", "controls", "prior-base", "base", "hf", "candidate"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--candidate-digest", required=True)
    args = parser.parse_args()
    rows, _ = frozen_dev(args.dev, args.controls)
    prior_base = load_arm(args.prior_base, rows, BASE_DIGEST)["turns"]
    base = load_arm(args.base, rows, BASE_DIGEST)["turns"]
    hf = load_arm(args.hf, rows, ADAPTER_SHA256)
    if hf["identity"].get("base_revision") != BASE_REVISION:
        raise ValueError("expected the pinned HF reference base")
    candidate = load_arm(args.candidate, rows, args.candidate_digest)["turns"]
    print(
        json.dumps(
            {
                "hf_vs_candidate": paired_agreement(
                    rows, hf["turns"], candidate
                ),
                "prior_base_vs_base": paired_agreement(rows, prior_base, base),
                "hf": replay_counts(rows, hf["turns"]),
                "base": replay_counts(rows, base),
                "candidate": replay_counts(rows, candidate),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
