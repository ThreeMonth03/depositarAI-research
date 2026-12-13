"""Join teacher scores and reserve the #10 held-in groups on the CPU host."""

import argparse
import json
import os
from pathlib import Path

from embedding.artifacts import (
    private_directory,
    private_file,
    sha256,
    write_jsonl,
)
from reranker.distil_data import train_indices, verified_groups, verify_scores
from reranker.distil_model import RECIPE


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("groups", "validation", "teacher-scores", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    private_directory(args.output.parent)
    groups = verified_groups(
        private_file(args.groups).read_bytes(), RECIPE["groups_sha256"]
    )
    validation = verified_groups(
        private_file(args.validation).read_bytes(), RECIPE["validation_sha256"]
    )
    scores = verify_scores(
        json.loads(private_file(args.teacher_scores).read_text()), groups
    )
    indices = train_indices(groups, validation)
    write_jsonl(
        args.output,
        (
            {"group": groups[index], "teacher": scores[index]}
            for index in indices
        ),
    )
    evidence = {
        "train_groups": len(indices),
        "validation_groups": len(validation),
        "singleton_groups": sum(not row["negatives"] for row in groups),
        "groups_excluded_from_ranking_split": sum(
            bool(row["negatives"]) for row in groups
        )
        - len(indices),
        "training_passages": sum(len(scores[index]) for index in indices),
        "training_sha256": sha256(args.output),
        "teacher_scores_sha256": sha256(args.teacher_scores),
    }
    print(json.dumps(evidence, sort_keys=True))


if __name__ == "__main__":
    main()
