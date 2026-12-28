"""Pack the results without a grade for the judges.

SETS.toml has two tables like [set] for embedding.score. [set] is the set to
grade. [known] is a set that already has grades. The first pool of a new set
needs another set there, a later one can use its own.

The pool has the top ten of every system in the ranking files, and the datasets
that the questions were written for. Each pair of a question and a dataset is
there once. For ten new pairs, it has one of the known set. The new grades of
those show whether the judges still grade as before. Up to half of them are
relevant, far more than among the new ones. So compare them for each old grade,
not only on average.

The output folder gets the packets for the judges. A packet shows no system, no
rank, no question ID and no older grade, and the order is random. The judges
don't get the other file, map.json. It has the question and the dataset of each
pair.

"--questions N" writes nothing. It takes the most results that one question has
in these ranking files, for N questions without a grade, and stops if [known]
has too few pairs for them. So a set shows this before anybody opens it.
"""

import argparse
import json
import os
import random
import re
import tomllib
from pathlib import Path

from embedding.artifacts import private_directory
from embedding.bm25 import records
from embedding.inputs import read_json
from embedding.score import QuestionSet, load_rankings, top_tens

KNOWN = 0.1
KNOWN_PER_QUESTION = 12
PACKET = 60


def place(spatial):
    """Give the bounds of a GeoJSON shape, or the start of another text.

    The bounds are wrong if a position has an altitude. That is so for two
    records of the catalog. It stays, because judges have already seen one.
    """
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


def draw_known(known, count, new, rng):
    """Draw graded pairs of random questions, up to half of them relevant."""
    drawn = []
    for key in rng.sample(known.keys, len(known.keys)):
        size = min(KNOWN_PER_QUESTION, count - len(drawn))
        grades = known.grades[key]
        datasets = [name for name in grades if (key, name) not in new]
        rng.shuffle(datasets)
        relevant = [name for name in datasets if grades[name]]
        others = [name for name in datasets if not grades[name]]
        relevant = relevant[: min(size // 2, len(others))]
        others = others[: size - len(relevant)]
        drawn += [(key, name) for name in relevant + others]
    if len(drawn) < count:
        raise ValueError(f"the known set only has {len(drawn)} pairs to add")
    return drawn


def found_datasets(questions, systems):
    """Give the top tens of all systems and the targets of each question."""
    return [
        datasets | question["targets"]
        for datasets, question in zip(
            top_tens(systems), questions.questions, strict=True
        )
    ]


def check_size(questions, systems, known, count):
    """Stop if the known set is too small for another set of questions."""
    sizes = list(map(len, found_datasets(questions, systems)))
    needed = round(KNOWN * max(sizes) * count)
    results = {"most": max(sizes), "mean": sum(sizes) / len(sizes)}
    print(json.dumps({"results": results, "known_pairs": needed}), flush=True)
    draw_known(known, needed, set(), random.Random(0))


def new_pairs(questions, systems):
    """List the pairs that need a grade, also of datasets no system found."""
    found = found_datasets(questions, systems)
    if set().union(*found) - set(questions.ids):
        raise ValueError("a result or a target isn't in the catalog")
    return [
        (key, dataset)
        for key, (ungraded, _) in zip(
            questions.keys, questions.without_grade(found), strict=True
        )
        for dataset in ungraded
    ]


def question_texts(*sets):
    texts = {}
    for question in (row for one in sets for row in one.questions):
        key, text = question["key"], question["text"]
        if texts.setdefault(key, text) != text:
            raise ValueError("two different questions have the same key")
    return texts


def build_pool(questions, systems, known, rng):
    """Return the packets, the pair behind each code, and the known pairs."""
    new = new_pairs(questions, systems)
    if not new:
        raise ValueError("every result has a grade")
    old = draw_known(known, round(KNOWN * len(new)), set(new), rng)
    texts = question_texts(questions, known)

    pairs = new + old
    rng.shuffle(pairs)
    numbers = rng.sample(range(16**8), len(pairs))
    codes = {
        f"{number:08x}": pair
        for number, pair in zip(numbers, pairs, strict=True)
    }
    blocks = {key: [] for key, _ in pairs}
    for code, (key, dataset) in codes.items():
        blocks[key].append((code, dataset))
    packets = [[]]
    for key in rng.sample(list(blocks), len(blocks)):
        filled = sum(len(question["pairs"]) for question in packets[-1])
        if packets[-1] and filled + len(blocks[key]) > PACKET:
            packets.append([])
        packets[-1].append({"question": texts[key], "pairs": blocks[key]})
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
    parser.add_argument("--questions", type=int, help="only check the size")
    args = parser.parse_args(argv)
    if any(private_directory(args.output).iterdir()):
        raise ValueError("the output folder isn't empty")
    config = tomllib.loads(args.sets.read_text(encoding="utf-8"))
    folder = args.sets.absolute().parent
    questions, known = (
        QuestionSet(config[name], folder) for name in ("set", "known")
    )
    files = [load_rankings(path, questions.keys) for path in args.rankings]
    systems = [ranking for file in files for ranking in file.values()]
    if args.questions:
        check_size(questions, systems, known, args.questions)
        return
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
    print(json.dumps({**counts, "systems": list(map(list, files))}))


if __name__ == "__main__":
    main()
