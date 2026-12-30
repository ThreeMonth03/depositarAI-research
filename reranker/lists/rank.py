"""Score the candidates of each list with the reranker, trained or not.

A trained model may only score the lists for choosing, until `choice.json`
beside the lists names it. So nobody can choose by the public test. A run that
stopped early never gets there.
Stop the program at any time. The same command goes on with the next list.
"""

import argparse
import hashlib
import json
import os
import unicodedata
from pathlib import Path

from embedding.artifacts import jsonl, private_directory, private_file, sha256
from reranker import model
from reranker.lists import teacher
from reranker.settings import MODEL


def ranked_by(topic):
    """Write a topic as the product does before it ranks with it."""
    return unicodedata.normalize("NFKC", topic)


def pairs(row):
    """Give each passage the form of the query in its own language."""
    return [
        (ranked_by(item["topic"]), item["passage"])
        for item in row["candidates"]
    ]


def digest(row):
    """Name the texts behind the scores of a list, in their order.

    The name also covers how the product scores them. So after a change of the
    model, its limit or the digits, no old score counts.
    """
    way = [MODEL, model.DIGITS, pairs(row)]
    text = json.dumps(way, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def trained(checkpoint, split):
    """Return the update of a run. Only a finished run may leave `choose`."""
    import torch

    state = torch.load(
        private_file(checkpoint), map_location="cpu", weights_only=True
    )
    whole = len(state["losses"]) == state["run"]["lists"]
    if split != "choose" and (state["stopped"] or not whole):
        raise ValueError("the run hasn't finished")
    return state["adapter"]


def load(snapshot, device, update=None):
    """Load the shipping model, with the update of a run if given."""
    network, tokenizer = model.load(snapshot, device)
    if update is not None:
        model.restore(model.adapt(network), update)
    return network, tokenizer


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lists", type=Path)
    parser.add_argument("snapshot", type=Path, help="the six pinned files")
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--split", choices=("train", "choose", "test"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    private_directory(args.output.absolute().parent)
    rows = [
        row for row in jsonl(args.lists) if args.split in (None, row["split"])
    ]
    arm = sha256(args.checkpoint or args.snapshot / "model.safetensors")
    if args.checkpoint and args.split != "choose":
        choice = json.loads((args.lists.parent / "choice.json").read_text())
        if choice["checkpoint_sha256"] != arm:
            raise ValueError("another run was chosen")
    update = args.checkpoint and trained(args.checkpoint, args.split)
    done = teacher.saved(args.output)
    if any(row["model"] != arm for row in done):
        raise ValueError("the output belongs to another model")
    finished = {row.get("pairs") for row in done}
    network, tokenizer = load(args.snapshot, args.device, update)
    with teacher.log(args.output, lambda: (len(finished), len(rows))) as log:
        for row in rows:
            if digest(row) in finished:
                continue
            finished.add(digest(row))
            log(
                {
                    "id": row["id"],
                    "model": arm,
                    "pairs": digest(row),
                    "scores": model.predict(network, tokenizer, pairs(row)),
                }
            )
    print(json.dumps({"lists": len(rows), "sha256": sha256(args.output)}))


if __name__ == "__main__":
    main()
