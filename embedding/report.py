"""Print the six tables of section 7 from private study artifacts."""

import argparse
import re
import tomllib
from collections import Counter, defaultdict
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
ERRORS += (EOFError, OverflowError, search.Stop)
STATES = {"started", "failed", "fitted", "done"}
EVENTS = {"started", "repaired", "ranked", "scoring", "scored"}
OMITTED = {"omitted: no time", "failed: seed missing"}
OUTPUTS = "test dev dev-fp32 public stage-5".split()


def checked(value, allowed):
    if value not in allowed:
        raise ValueError
    return value


def number(value):
    checked(type(value), (int, float, type(None)))
    return "—" if value is None else value


def logs(folder, row):
    run = search.folder_name(row)
    path = folder / checked(run, [Path(run).name]) / "training-run.jsonl"
    if not path.exists() or not path.stat().st_size:
        return "unknown", "unknown"
    start, *epochs = jsonl(path)
    steps = sum(len(e["step_seconds"]) for e in epochs if "step_seconds" in e)
    return steps or "unknown", number(start.get("negatives"))


def runs(folder, names, rows, spec):
    for row in search.read_rows(folder / "runs.csv"):
        stage, attempt = int(row["stage"]), int(row["attempt"])
        name, state = row["name"], row["status"]
        if state in OMITTED:
            pair = row["run"].split(" / ")
            name = " / ".join(checked(n, names) for n in pair)
            yield stage, attempt, name, "", state, 0, *([""] * 9)
            continue
        checked(state, STATES)
        job = r"(finals|projection)-[0-9a-f]{12}(-[0-9.e-]+)?"
        if re.fullmatch(job, name):
            name = name.split("-")[0]
        checked(name, names)
        if state == "done" and stage in (1, 2):
            rows[stage][name] = row
        data = checked(row["data"], ("", *spec["data"]))
        settings = [float(row[k]) if row[k] else "" for k in search.SETTINGS]
        head = stage, attempt, name, int(row["seed"]), state
        stop = int(row["stop_epoch"]) if row["stop_epoch"] else ""
        timing = float(row["hours"]), data, stop
        yield *head, *timing, *settings, *logs(folder, row)


def openings(paths, spec):
    known = sha256(FINAL)
    files = {f"{name}.json" for name in OUTPUTS}
    for path in paths:
        split = spec["splits"][path.stem]
        checked(split, ("dev", "validation", "test", "public"))
        for event in jsonl(path):
            state = checked(event["state"], EVENTS)
            time = datetime.fromisoformat(event["time"]).isoformat()
            kind = "opening" if event["final_sha256"] == known else "rehearsal"
            file = checked(Path(event["output"]).name, files)
            yield split, file, time, state, kind


def systems(result):
    yield "bm25", "", result["bm25"]
    for name, arm in result["arms"].items():
        yield name, arm["seed"], arm


def counts(label, result):
    for name, _, arm in systems(result):
        for kind in ("vector", "fused"):
            # A complete score requires every top ten to be judged.
            missing = checked(arm["ungraded_top10"], [0])
            yield label, name, kind, missing, number(arm["undecidable"][kind])


def scores(label, result):
    for name, seed, arm in systems(result):
        for kind in score.STAGES:
            metrics = arm[kind]
            value = metrics[METRIC]
            recall = metrics.get("recall_at_20", {}).get("mean")
            head = label, name, seed, kind, number(value["n"])
            yield *head, number(value["mean"]), number(recall), "", ""
    for pair in result["comparisons"]:
        lead = f"{pair['b']} over {pair['a']}"
        for kind in score.STAGES:
            values = pair if kind == "vector" else pair[kind]
            bounds = values["interval_95"]
            low, high = map(number, bounds) if bounds else ("", "")
            head = label, lead, "", kind, number(values["n"])
            yield *head, number(values["delta"]), "", low, high


def replay(spec, results, rows, job):
    config = tomllib.loads(job.read_text())["validation"]
    final = score.set_hashes(score.set_files(config, job.parent), search.SPEC)
    for stage, name in enumerate(STAGES, 1):
        old, new = results[name], results[name + "-final"]
        checked(new["set"]["sha256"], [final])
        before, after = search.replay(spec, stage, rows[stage], old, new)
        changed = "yes" if set(before) != set(after) else "no"
        yield name, ", ".join(before), ", ".join(after), changed


def group_rows(groups, projects, totals):
    largest = max(totals, key=totals.__getitem__, default=None)
    groups["Equal project weight"] = list(chain(*projects.values()))
    others = (v for p, v in projects.items() if p != largest)
    groups["Without largest project"] = list(chain.from_iterable(others))
    for name, items in groups.items():
        mean = fmean(v for _, v in items) if items else "—"
        if items and name == "Equal project weight":
            mean = fmean(fmean(v for _, v in g) for g in projects.values())
        yield name, len(items), len({f for f, _ in items}), mean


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
    by_project, totals = defaultdict(list), Counter()
    for q, scores in zip(
        questions.questions, zip(*rows, strict=True), strict=True
    ):
        (target,) = q["targets"]
        totals[projects[target]] += 1
        base, *fits = [v[METRIC] for v in scores]
        if base is None:
            continue
        item = q["family"], fmean(fits) - base
        groups[checked(writers[q["key"]], WRITERS)].append(item)
        kind = "One chunk" if chunks[target] == 1 else "Several chunks"
        groups[kind].append(item)
        by_project[projects[target]].append(item)
    yield from group_rows(groups, by_project, totals)


def read_score(path, plan, names, spec):
    planned = path.name in plan.get("results", {})
    result = load_result(plan, path) if planned else inputs.read_json(path)
    if path.name in plan.get("search", {}):
        checked(sha256(path), [plan["search"][path.name]])
    checked(result["descriptive"], [False])
    checked(result["scorer_sha256"], [score.scorer_sha256()])
    for name, arm in result["arms"].items():
        seed, recipe = arm["seed"], arm["recipe"]
        checked(type(seed), [int])
        if path.stem.startswith("projection-") and recipe != "base":
            config = spec["baselines"]["projection"]
            rate, _, epoch = recipe.partition("-e")
            checked(rate, map(str, config["learning_rate"]))
            checked(epoch, map(str, range(1, config["epochs"] + 1)))
            checked(name, [f"s4-{path.stem}-{rate}-{seed}-e{epoch}"])
            continue
        base = checked(recipe.partition("-e")[0], names)
        label = f"{base}-{seed}"
        allowed = [label, label + "-fp32"] if recipe == base else []
        if recipe == "base" and seed == 0:
            allowed.append("s0-pilot-0-ebase")
        for e in search.EPOCHS:
            if recipe in (base, f"{base}-e{e}"):
                allowed.extend(f"s{s}-{label}-e{e}" for s in (1, 2, 3, 5))
        checked(name, allowed)
    for pair in result["comparisons"]:
        checked(pair["a"], names)
        checked(pair["b"], names)
    return result


def table(title, header, rows):
    try:
        rows = list(rows or ())
    except FileNotFoundError:
        rows = []
    except ERRORS:
        raise SystemExit(f"invalid: {title}") from None
    if not rows:
        print(f"\n### {title}\n\nnot available: {title}")
        return
    if title == "Scores" and any(r[-1] != "" for r in rows if len(r) > 1):
        title += " · 95% interval"
    print(f"\n### {title}\n\n| {header} |")
    print("|" + "---|" * (header.count("|") + 1))
    for row in rows:
        line = " | ".join(map(str, row))
        print(f"| {line} |" if len(row) > 1 else f"\n{line}")


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise SystemExit("invalid arguments")


def arguments(argv):
    parser = Parser(description=__doc__)
    parser.add_argument("folder", type=Path)
    for option in ("finals", "set", "writers"):
        parser.add_argument("--" + option, type=Path)
    parser.add_argument("--journal", type=Path, action="append")
    args = parser.parse_args(argv)
    given = {f"--{n}": getattr(args, n) for n in ("finals", "set", "writers")}
    journals = enumerate(args.journal or (), 1)
    given.update((f"--journal #{n}", path) for n, path in journals)
    for name, path in {"LAB": args.folder, **given}.items():
        # A table without its input is left out, so a wrong path must stop.
        if path and not path.exists():
            raise SystemExit(f"{name}: no such file")
    args.finals = args.finals or args.folder
    return args


def main(argv=None):
    args = arguments(argv)
    spec = tomllib.loads(search.SPEC.read_text())
    plan = tomllib.loads(FINAL.read_text()) if FINAL.exists() else {}
    names = {*spec["recipes"], *spec["baselines"], "pilot", "finals", "bm25"}
    for _, fits in search.ablations(spec, "c2", 1):
        names.update(r.name for r in fits)
    stages = {*STAGES, *(n + "-final" for n in STAGES)}
    files = {n: args.folder / f"{n}.json" for n in sorted(stages)}
    for name in OUTPUTS:
        if f"{name}.json" in plan.get("results", {}):
            files[name] = args.finals / f"{name}.json"
    for name in plan.get("search", {}):
        if re.fullmatch(r"projection-[0-9a-f]{12}\.json", name):
            files[Path(name).stem] = args.folder / name
    results = {}
    for label, path in files.items():
        try:
            results[label] = read_score(path, plan, names, spec)
        except FileNotFoundError:
            continue
        except ERRORS:
            raise SystemExit(f"invalid: {label} score") from None
    missing = [(f"not available: {n}",) for n in files if n not in results]
    values = chain.from_iterable(scores(n, r) for n, r in results.items())
    rows = defaultdict(dict)
    header = "Stage | Attempt | Recipe | Seed | State | Hours | Data | Stop"
    header += " | Rate | Temp | Hard negatives | Batch | Tokens | Steps | Used"
    table("Runs", header, runs(args.folder, names, rows, spec))
    header = "Score | Arm | Seed | List | n | nDCG@10 | R@20 | Low | High"
    table("Scores", header, chain(values, missing))
    events = openings(args.journal or (), spec)
    table("Openings", "Set | File | Time | State | Plan", events)
    totals = chain.from_iterable(counts(n, r) for n, r in results.items())
    header = "Score | Arm | List | Ungraded | Undecided"
    table("Ungraded results", header, totals)
    replayed = args.set and stages <= results.keys()
    choices = replayed and replay(spec, results, rows, args.set)
    table("Final grades", "Stage | Kept | Final | Changed", choices)
    ready = args.set and args.writers and "test" in results
    leads = ready and gain(args, results, plan, spec)
    table("Test gain", "Group | Questions | Families | Lead", leads)


if __name__ == "__main__":
    main()
