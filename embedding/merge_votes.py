"""Merge the votes on a pool into the grades of its question set.

    python -m embedding.merge_votes SETS.toml POOL

SETS.toml is the file for embedding.pool, and POOL is the folder that this
program has filled. In POOL, "claude" and "codex" have the answers of the two
judges: JSON lists with "pair" and "grade" in each entry.

The first call writes the agreement of the judges. It packs the pairs with two
different votes for a third judgment, without the votes. For each question,
chance decides between "third-claude" and "third-codex". The answers belong
into "third-claude-out" and "third-codex-out". The second call adds all votes
to grades.jsonl beside the files of [set], and then the new grades to these.
After an interruption, the same command makes the same files.

The grade is what two of three votes say. Otherwise it is 1 for 0, 1 and 2, or
the lower one of two grades beside a "can't decide". A pair that already had a
grade keeps it, and only shows how the judges grade it now.
"""

import argparse
import json
import os
import random
import tomllib
from collections import Counter
from pathlib import Path

from embedding.artifacts import jsonl, private_directory, private_file, sync
from embedding.inputs import read_json

JUDGES = ("claude", "codex")
GRADES = (0, 1, 2, None)
SEED = 26
QUESTIONS = 12


def save(files):
    """Replace these files one by one after all new ones are complete."""
    parts = {path.with_name(f"{path.name}.part"): path for path in files}
    for part, value in zip(parts, files.values(), strict=True):
        text = value if isinstance(value, str) else json.dumps(value)
        part.write_text(text, encoding="utf-8")
        sync(part)
    for part, path in parts.items():
        part.replace(path)
        sync(path)


def answers(folder):
    """Read all votes of a judge, each pair once."""
    votes = {}
    for path in sorted(folder.glob("*.json")):
        for row in read_json(path):
            pair, grade = row["pair"], row["grade"]
            if pair in votes or grade not in GRADES or type(grade) is bool:
                raise SystemExit(f"{path.name}: a repeated or invalid vote")
            votes[pair] = grade
    return votes


def third_votes(pool):
    one, two = (answers(pool / f"third-{name}-out") for name in JUDGES)
    if one.keys() & two.keys():
        raise SystemExit("a pair has two third votes")
    return one | two


def read_votes(qrels):
    """Read the grades beside this file with their votes. Older have none."""
    path = qrels.with_name("grades.jsonl")
    rows = list(jsonl(path)) if path.exists() else []
    if any("all" in r and settle(r["all"]) != r["grade"] for r in rows):
        raise SystemExit("grades.jsonl has a grade that its votes don't give")
    return {(row["key"], row["dataset"]): row for row in rows}


def read_rows(files, pool=None):
    """Read the old grades of a set, and apart from them those of this pool.

    If its merge was interrupted, only grades.jsonl has all of the latter.
    """
    rows = read_votes(files["qrels"])
    names = [pair for pair in rows if rows[pair].get("round", "") == pool]
    merged = {pair: rows.pop(pair) for pair in names}
    lines = private_file(files["qrels"]).read_text(encoding="utf-8")
    found = {}
    for key, _, dataset, grade in map(str.split, lines.splitlines()):
        found[key, dataset] = int(grade)
    turns = read_json(private_file(files["undecidable"]))["turns"]
    for key, turn in turns.items():
        found |= dict.fromkeys((key, name) for name in turn["undecidable"])
    same = [found.get(p, "") == row["grade"] for p, row in rows.items()]
    for pair, row in merged.items():
        same.append(found.pop(pair, row["grade"]) == row["grade"])
    if not all(same):
        raise SystemExit("grades.jsonl has other grades than the set")
    for (key, dataset), grade in found.items():
        row = {"key": key, "dataset": dataset, "grade": grade}
        rows.setdefault((key, dataset), row)
    return rows, merged


def kappa(pairs, weight):
    if not pairs:
        return None
    n = len(pairs)
    left, right = (Counter(votes) for votes in zip(*pairs, strict=True))
    seen = sum(weight(a, b) for a, b in pairs) / n
    chance = sum(
        weight(a, b) * left[a] * right[b] for a in left for b in right
    )
    chance = chance / n / n
    # If all grades are equal, there is nothing to correct.
    return round((seen - chance) / (1 - chance), 3) if chance < 1 else None


def agreement(new, repeats, votes, grades):
    """Compare the first votes, and those on old pairs with their grade."""
    now = {**votes, "result": grades} if grades else votes
    first = [[one[pair] for one in votes.values()] for pair in new]
    both = [(a, b) for a, b in first if a is not None and b is not None]
    again = {
        str(grade): {
            name: Counter(str(one[pair]) for pair in some)
            for name, one in now.items()
        }
        for grade in GRADES
        if (some := [pair for pair, old in repeats.items() if old == grade])
    }
    return {
        "pairs": len(new),
        "differences": sum(a != b for a, b in first),
        "decided_by_both": len(both),
        "undecided": {
            name: sum(one[pair] is None for pair in new)
            for name, one in votes.items()
        },
        "same": round(sum(a == b for a, b in both) / len(both), 3)
        if both
        else None,
        "kappa": kappa(both, lambda a, b: float(a == b)),
        "kappa_quadratic": kappa(both, lambda a, b: 1 - (a - b) ** 2 / 4),
        "kappa_relevant_or_not": kappa(
            both, lambda a, b: float((a > 0) == (b > 0))
        ),
        "votes_on_pairs_with_an_old_grade": again,
    }


def settle(votes):
    value, count = Counter(votes).most_common(1)[0]
    if count > 1 or len(votes) == 1:
        return value
    decided = sorted(vote for vote in votes if vote is not None)
    return 1 if len(decided) == 3 else decided[0]


def pack(pool, disputed):
    """Write the disputed pairs as packets for two third judges, once."""
    rng, parts = random.Random(SEED), {name: [] for name in JUDGES}
    for path in sorted((pool / "packets").glob("*.json")):
        for question in read_json(path):
            pairs = [p for p in question["pairs"] if p["pair"] in disputed]
            if pairs:
                parts[rng.choice(JUDGES)].append({**question, "pairs": pairs})
    packets = {}
    for name, questions in parts.items():
        (pool / f"third-{name}").mkdir(exist_ok=True)
        for start in range(0, len(questions), QUESTIONS):
            number = start // QUESTIONS + 1
            path = pool / f"third-{name}" / f"{number:03}.json"
            packets[path] = questions[start : start + QUESTIONS]
    if all(path.exists() for path in packets):
        raise SystemExit("a third judge isn't finished, or has other pairs")
    save(packets)


def write_grades(files, rows):
    """Write the votes first, because all grades follow from them."""
    rows = [rows[pair] for pair in sorted(rows)]
    lines, turns = [], {}
    for row in rows:
        key, dataset, grade = row["key"], row["dataset"], row["grade"]
        if grade is None:
            turn = turns.setdefault(key, {"undecidable": []})
            turn["undecidable"].append(dataset)
        else:
            lines.append(f"{key} 0 {dataset} {grade}\n")
    votes = "".join(f"{json.dumps(row)}\n" for row in rows)
    save(
        {
            files["qrels"].with_name("grades.jsonl"): votes,
            files["qrels"]: "".join(lines),
            files["undecidable"]: {"turns": turns},
        }
    )


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("sets", type=Path, metavar="SETS.toml")
    parser.add_argument("pool", type=Path)
    args = parser.parse_args(argv)
    pool = private_directory(args.pool)
    config = tomllib.loads(args.sets.read_text(encoding="utf-8"))
    folder = args.sets.absolute().parent
    files, known = (
        {key: folder / config[name][key] for key in ("qrels", "undecidable")}
        for name in ("set", "known")
    )
    rows, merged = read_rows(files, pool.name)
    before = rows
    if not known["qrels"].samefile(files["qrels"]):
        before = read_rows(known)[0] | rows
    pairs = {k: tuple(v) for k, v in read_json(pool / "map.json").items()}
    votes = {name: answers(pool / name) for name in JUDGES}
    if any(one.keys() != pairs.keys() for one in votes.values()):
        raise SystemExit("a judge isn't finished, or has other pairs")
    repeats = {
        code: before[pair]["grade"]
        for code, pair in pairs.items()
        if pair in before
    }
    new = [code for code in pairs if code not in repeats]
    voices = {code: [one[code] for one in votes.values()] for code in pairs}
    disputed = {code for code, (a, b) in voices.items() if a != b}
    third = third_votes(pool)
    done = third.keys() == disputed
    for code in third if done else ():
        voices[code].append(third[code])
    grades = {code: settle(voices[code]) for code in pairs if done}
    report = agreement(new, repeats, votes, grades)
    save({pool / "agreement.json": report})
    print(json.dumps(report))

    fresh = {}
    for code in new if done else ():
        key, dataset = pairs[code]
        fresh[key, dataset] = {
            "key": key,
            "dataset": dataset,
            "grade": grades[code],
            "all": voices[code],
            "round": pool.name,
        }
    if merged and merged != fresh:
        raise SystemExit("grades.jsonl has other votes of a pool of this name")
    if done:
        write_grades(files, rows | fresh)
    else:
        pack(pool, disputed)


if __name__ == "__main__":
    main()
