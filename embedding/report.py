"""Print the six tables of section 7 from private study artifacts."""

import argparse
import csv
import re
import tomllib
from collections import defaultdict
from datetime import datetime
from itertools import chain
from pathlib import Path
from statistics import fmean

from embedding import inputs, score, search
from embedding.artifacts import jsonl, sha256
from embedding.holm import FINAL, load_result

STAGES = ("stage-1", "stage-2", "stage-3")
WRITERS = ("Claude", "Codex")
METRIC = "ndcg_at_10"
ERRORS = (ValueError, LookupError, TypeError, OSError, AttributeError)
STATES = {"started", "failed", "fitted", "done"}
OMITTED = {"omitted: no time", "failed: seed missing"}


def checked(value, allowed):
    if value not in allowed:
        raise ValueError
    return value


def number(value):
    checked(type(value), (int, float, type(None)))
    return "—" if value is None else value


def logs(folder, row):
    path = folder / search.folder_name(row) / "training-run.jsonl"
    if not path.exists() or not path.stat().st_size:
        return "unknown", "unknown"
    start, *epochs = jsonl(path)
    steps = sum(len(e["step_seconds"]) for e in epochs if "step_seconds" in e)
    used = number(start["negatives"]) if "negatives" in start else "unknown"
    return steps or "unknown", used


def runs(folder, names):
    with (folder / "runs.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            stage, attempt = int(row["stage"]), int(row["attempt"])
            name, state = row["name"], row["status"]
            if state in OMITTED:
                pair = row["run"].split(" / ")
                name = " / ".join(checked(n, names) for n in pair)
                yield stage, attempt, name, "", state, "unknown", "unknown"
                continue
            checked(state, STATES)
            job = r"(finals|projection)-[0-9a-f]{12}(-[\d.e-]+)?"
            if re.fullmatch(job, name):
                name = name.split("-")[0]
            checked(name, names)
            seed = int(row["seed"]) if row["seed"] else "unknown"
            yield stage, attempt, name, seed, state, *logs(folder, row)


def openings(paths, spec):
    known = sha256(FINAL)
    for path in paths:
        split = spec["splits"][path.stem]
        for event in jsonl(path):
            state = checked(event["state"], ("started", "scored"))
            time = datetime.fromisoformat(event["time"]).isoformat()
            kind = "opening" if event["final_sha256"] == known else "rehearsal"
            yield split, time, state, kind


def scores(label, result):
    for name, arm in {"bm25": result["bm25"], **result["arms"]}.items():
        for kind in score.STAGES:
            metrics = arm[kind]
            value = metrics[METRIC]
            recall = metrics.get("recall_at_20", {}).get("mean")
            head = label, name, arm.get("seed", ""), kind, number(value["n"])
            yield *head, number(value["mean"]), number(recall), "", ""
    for pair in result["comparisons"]:
        lead = f"{pair['b']} over {pair['a']}"
        for kind in score.STAGES:
            values = pair if kind == "vector" else pair[kind]
            bounds = values["interval_95"]
            low, high = map(number, bounds) if bounds else ("", "")
            head = label, lead, "", kind, number(values["n"])
            yield *head, number(values["delta"]), "", low, high


def choice(spec, stage, result):
    if stage == "stage-3":
        return [search.decide(result, spec["search"]["fit_seeds"])]
    values = defaultdict(dict)
    for arm in result["arms"].values():
        if arm["recipe"] != "base":
            name, epoch = arm["recipe"].split("-e")
            values[name][epoch] = arm["vector"][METRIC]["mean"]
    keep = spec["search"]["keep"] if stage == "stage-1" else 1
    return search.ranked(values, spec["recipes"])[:keep]


def replay(spec, results):
    final = results["stage-3-final"]["set"]["sha256"]
    for name in STAGES:
        old, new = results[name], results[name + "-final"]
        checked(old["rankings_sha256"], [new["rankings_sha256"] or ""])
        checked(new["set"]["sha256"], [final])
        checked(old["arms"].keys(), [new["arms"].keys()])
        before, after = choice(spec, name, old), choice(spec, name, new)
        changed = "yes" if set(before) != set(after) else "no"
        yield name, ", ".join(before), ", ".join(after), changed


def group_rows(groups, projects):
    largest = max(projects, key=lambda p: len(projects[p]), default=None)
    groups["Equal project weight"] = list(chain(*projects.values()))
    others = (v for p, v in projects.items() if p != largest)
    groups["Without largest project"] = list(chain.from_iterable(others))
    omitted = []
    for name, items in groups.items():
        if len(items) < 10:
            omitted.append(name)
            continue
        mean = fmean(v for _, v in items)
        if name == "Equal project weight":
            mean = fmean(fmean(v for _, v in g) for g in projects.values())
        yield name, len(items), len({f for f, _ in items}), mean
    if omitted:
        yield ("Under 10 questions: " + ", ".join(omitted),)


def gain(args, results, plan, spec):
    result = results["test"]
    recipe = checked(plan["product"]["recipe"], spec["recipes"])
    config = tomllib.loads(args.set.read_text())["set"]
    questions = score.QuestionSet(config, args.set.parent)
    checked(questions.summary["sha256"], [result["set"]["sha256"]])
    path = args.finals / f"test-{sha256(FINAL)[:12]}" / "rankings.jsonl"
    checked(sha256(path), [result["rankings_sha256"]])
    ranks = score.load_rankings(path, questions.keys)
    arms = ["base-0", *(f"{recipe}-{s}" for s in spec["search"]["fit_seeds"])]
    rows = [questions.score(ranks[n]) for n in arms]
    writers = inputs.read_json(args.writers)
    metadata = inputs.read_json(args.set.parent / config["metadata"])
    projects = {r["id"]: r["project"] for r in metadata}
    chunks = {d["id"]: len(d["chunks"]) for d in questions.corpus["datasets"]}
    groups = {n: [] for n in (*WRITERS, "One chunk", "Several chunks")}
    by_project = defaultdict(list)
    values = zip(*rows, strict=True)
    for q, scores in zip(questions.questions, values, strict=True):
        base, *fits = [v[METRIC] for v in scores]
        if base is None:
            continue
        (target,) = q["targets"]
        item = q["family"], fmean(fits) - base
        groups[checked(writers[q["key"]], WRITERS)].append(item)
        kind = "One chunk" if chunks[target] == 1 else "Several chunks"
        groups[kind].append(item)
        by_project[projects[target]].append(item)
    yield from group_rows(groups, by_project)


def read_score(path, plan, names):
    reader = load_result if path.name in plan.get("results", {}) else None
    result = reader(plan, path) if reader else inputs.read_json(path)
    checked(result["descriptive"], [False])
    checked(result["scorer_sha256"], [score.scorer_sha256()])
    for name, arm in result["arms"].items():
        recipe = arm["recipe"]
        base = checked(recipe.partition("-e")[0], names)
        label = f"{base}-{number(arm['seed'])}"
        pattern = rf"s[1-5]-{label}-e[1-3]|s0-pilot-0-ebase"
        if not re.fullmatch(pattern, name):
            checked(name, (label, label + "-fp32"))
        checked(recipe, (base, base + name[-3:]))
    for pair in result["comparisons"]:
        checked(pair["a"], names)
        checked(pair["b"], names)
    return result


def table(title, header, rows):
    try:
        rows = list(rows or ())
    except FileNotFoundError:
        rows = []
    except (*ERRORS, EOFError, OverflowError):
        raise SystemExit(f"invalid: {title}") from None
    if not rows:
        print(f"\n### {title}\n\nnot available: {title}")
        return
    if title == "Scores" and any(row[-1] != "" for row in rows):
        title += " · 95% interval"
    print(f"\n### {title}\n\n| {header} |")
    print("|" + "---|" * (header.count("|") + 1))
    for row in rows:
        line = " | ".join(map(str, row))
        print(f"| {line} |" if len(row) > 1 else f"\n{line}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    for option in ("finals", "set", "writers"):
        parser.add_argument("--" + option, type=Path)
    parser.add_argument("--journal", type=Path, action="append")
    args = parser.parse_args(argv)
    args.finals = args.finals or args.folder
    spec = tomllib.loads(search.SPEC.read_text())
    plan = tomllib.loads(FINAL.read_text()) if FINAL.exists() else {}
    names = {*spec["recipes"], *spec["baselines"], "pilot", "finals", "bm25"}
    for _, fits in search.ablations(spec, "c2", 1):
        names.update(r.name for r in fits)
    stages = {*STAGES, *(n + "-final" for n in STAGES)}
    files = {n: args.folder / f"{n}.json" for n in sorted(stages)}
    for name in ("test", "dev", "dev-fp32", "public", "stage-5"):
        if f"{name}.json" in plan.get("results", {}):
            files[name] = args.finals / f"{name}.json"
    results = {}
    for label, path in files.items():
        try:
            results[label] = read_score(path, plan, names)
        except FileNotFoundError:
            continue
        except ERRORS:
            raise SystemExit(f"invalid: {label} score") from None
    missing = [(f"not available: {n}",) for n in files if n not in results]
    values = chain.from_iterable(scores(n, r) for n, r in results.items())
    fields = ("ungraded_top10", "undecidable_top10")
    counts = ((n, *(number(r[k]) for k in fields)) for n, r in results.items())
    header = "Stage | Attempt | Recipe | Seed | State | Steps | Negatives"
    table("Runs", header, runs(args.folder, names))
    header = "Score | Arm | Seed | List | n | nDCG@10 | R@20 | Low | High"
    table("Scores", header, chain(values, missing))
    events = openings(args.journal or (), spec)
    table("Openings", "Set | Time | State | Plan", events)
    table("Ungraded results", "Score | Ungraded | Undecided", counts)
    choices = replay(spec, results) if stages <= results.keys() else None
    table("Final grades", "Stage | Kept | Final | Changed", choices)
    ready = args.set and args.writers and "test" in results
    leads = gain(args, results, plan, spec) if ready else None
    table("Test gain", "Group | Questions | Families | Lead", leads)


if __name__ == "__main__":
    main()
