"""Score the frozen #10 dev pools against their verified teacher logits."""

import argparse
import json
from pathlib import Path

from reranker.distil_evaluation import arguments, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--dev-teacher", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
