"""Pack the results without a grade for the judges.

SETS.toml has two tables like [set] for embedding.score. [set] is the set to
grade. [known] is a set that already has grades. The first pool of a new set
needs another set there, a later one can use its own.

The pool has the top ten of every system in the ranking files, and the datasets
that the questions were written for. Each pair of a question and a dataset is
there once. About 10% are pairs of the known set. Their new grades show whether
the judges still grade as before.

The output folder gets the packets for the judges. A packet shows no system, no
rank, no question ID and no older grade, and the order is random. The judges
don't get the other file, map.json. It has the question and the dataset of each
pair.
"""

import argparse
import json
import math
import os
import random
import re
import tomllib
from pathlib import Path

from embedding.artifacts import private_directory
from embedding.bm25 import records
from embedding.inputs import read_json
from embedding.score import QuestionSet, load_rankings

KNOWN = 0.1
# A known question gets about as many pairs as a new one.
KNOWN_PER_QUESTION = 12
PACKET = 60


def place(spatial):
    """Give the bounds of a GeoJSON shape, or the start of another text."""
    try:
        shape = json.dumps(json.loads(spatial)["coordinates"])
    except (ValueError, KeyError, TypeError):
        return spatial and spatial[:200]
    numbers = [float(value) for value in re.findall(r"-?\d+\.?\d*", shape)]
    if len(numbers) < 2:
        return spatial[:200]
    east, north = numbers[::2], numbers[1::2]
    return (
        f"lon {min(east):.3f}..{max(east):.3f} "
        f"lat {min(north):.3f}..{max(north):.3f}"
    )


def card(record):
    """Return the part of a catalog record that the judges see."""
    notes = record["notes"] or ""
    period = [record.get("start_time"), record.get("end_time")]
    files = [
        f"{(file['name'] or '')[:120]} ({file['format'] or '?'})"
        for file in record["resources"]
    ]
    fields = {
        "title": record["title"],
        "project": record.get("project"),
        "description": notes[:1500] + " [cut]" * (len(notes) > 1500),
        "tags": record["tags"][:30],
        "period": period if any(period) else None,
        "place": place(record.get("spatial")),
        "languages": record.get("language"),
        "types": record.get("data_type"),
        "files": files[:40],
        "files_not_shown": len(files[40:]),
    }
    return {name: value for name, value in fields.items() if value}


def draw_known(known, count, rng):
    """Draw graded pairs of a few questions, up to half of them relevant."""
    size = min(len(known.keys), math.ceil(count / KNOWN_PER_QUESTION))
    pairs = [
        (key, dataset)
        for key in rng.sample(known.keys, size)
        for dataset in known.grades[key]
    ]
    rng.shuffle(pairs)
    relevant = [pair for pair in pairs if known.grades[pair[0]][pair[1]]]
    others = [pair for pair in pairs if not known.grades[pair[0]][pair[1]]]
    relevant = relevant[: count // 2]
    return relevant + others[: count - len(relevant)]


def build_pool(questions, systems, known, rng):
    """Return the packets, the pair behind each code, and the known pairs."""
    # What a question was written for counts as the result of one more system.
    targets = [sorted(question["targets"]) for question in questions.questions]
    found = questions.without_grade(targets, *systems)
    new = [
        (key, dataset)
        for key, (ungraded, _) in zip(questions.keys, found, strict=True)
        for dataset in ungraded
    ]
    if not new:
        raise ValueError("every result has a grade")
    old = draw_known(known, round(KNOWN * len(new)), rng)

    texts = {}
    for question in known.questions + questions.questions:
        key, text = question["key"], question["text"]
        if texts.setdefault(key, text) != text:
            raise ValueError("two different questions have the same key")
    pairs = new + old
    rng.shuffle(pairs)
    numbers = rng.sample(range(16**8), len(pairs))
    codes = {
        f"{number:08x}": pair
        for number, pair in zip(numbers, pairs, strict=True)
    }
    blocks = {}
    for code, (key, dataset) in codes.items():
        blocks.setdefault(key, []).append((code, dataset))
    packets = [[]]
    for key, block in blocks.items():
        filled = sum(len(question["pairs"]) for question in packets[-1])
        if packets[-1] and filled + len(block) > PACKET:
            packets.append([])
        packets[-1].append({"question": texts[key], "pairs": block})
    return packets, codes, old


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("sets", type=Path, metavar="SETS.toml")
    parser.add_argument("output", type=Path, help="a private, empty folder")
    parser.add_argument("rankings", type=Path, nargs="+")
    args = parser.parse_args(argv)
    if any(private_directory(args.output).iterdir()):
        raise ValueError("the output folder isn't empty")
    config = tomllib.loads(args.sets.read_text(encoding="utf-8"))
    folder = args.sets.absolute().parent
    questions, known = (
        QuestionSet(config[name], folder) for name in ("set", "known")
    )
    systems = [
        ranking
        for path in args.rankings
        for ranking in load_rankings(path, questions.keys).values()
    ]
    metadata = read_json(folder / config["set"]["metadata"])
    cards = {r["id"]: card(r) for r in records(questions.corpus, metadata)}

    rng = random.SystemRandom()
    packets, codes, old = build_pool(questions, systems, known, rng)
    (args.output / "packets").mkdir()
    for number, packet in enumerate(packets, 1):
        for question in packet:
            question["pairs"] = [
                {"pair": code, "dataset": cards[dataset]}
                for code, dataset in question["pairs"]
            ]
        text = json.dumps(packet, ensure_ascii=False, indent=1)
        path = args.output / "packets" / f"{number:03}.json"
        path.write_text(f"{text}\n", encoding="utf-8")
    (args.output / "map.json").write_text(json.dumps(codes), encoding="utf-8")
    counts = {"pairs": len(codes), "known": len(old), "packets": len(packets)}
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
