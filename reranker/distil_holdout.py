"""Run one aggregate-only fixed-pool comparison for the sealed coordinator."""

import argparse
import json
import os
import sys
from pathlib import Path

from reranker.distil_evaluation import arguments, evaluate


class PrivateParser(argparse.ArgumentParser):
    def error(self, _message):
        self.exit(2, "Invalid held-out scorer arguments.\n")


def main():
    os.umask(0o077)
    parser = PrivateParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--teacher", type=Path, required=True)
    args = parser.parse_args()
    args.dev_teacher = None
    # Libraries may write to native file descriptors. Suppress both streams
    # while a sealed input is open, and use an independent aggregate output.
    with (
        os.fdopen(os.dup(1), "w") as output,
        os.fdopen(os.dup(2), "w") as errors,
        open(os.devnull, "wb") as quiet,
    ):
        os.dup2(quiet.fileno(), 1)
        os.dup2(quiet.fileno(), 2)
        try:
            metrics = evaluate(args)
        except Exception:
            print("Held-out scoring paused or failed.", file=errors)
            return 2
        print(
            json.dumps(metrics, sort_keys=True, allow_nan=False), file=output
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
