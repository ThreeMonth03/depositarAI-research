"""Count how many turns a model reads right, with the site's own code.

python -m reader.turns.score FOLDER SPLIT NAME --model TAG --digest SHA asks
an Ollama server at ANSWER_ADDRESS and writes FOLDER/score-NAME.json. With
--replies FILE it judges replies that `reader.answer` wrote. With --against
OTHER it also compares the result with score-OTHER.json. A turn is right if
the reply leads to the planned search, or to the planned question about the
page.
"""

import argparse
import json
from pathlib import Path

from reader.turns import site, write
from reader.turns.compare import compared, totals
from reader.turns.server import Model, rows
from reader.turns.settings import TURNS, wordings_needed


def _conditions(search):
    """Return each filter with its value, so that a wrong year counts."""
    held = search.model_dump(exclude_none=True)
    skipped = {"topic", "place_source", "place_anchor"}
    return {
        (name, json.dumps(value, sort_keys=True))
        for name, value in held.items()
        if value and name not in skipped
    }


def judged(plan, message, reply):
    """Say whether a reply is right, and which conditions it changes."""
    try:
        want, found, names = write.result(
            plan, write.turn_of(plan, message), reply
        )
    except ValueError:
        return {"right": False, "differ": ["no answer"], "added": 0, "lost": 0}
    before, after = _conditions(want), _conditions(found.search)
    return {
        "right": not names,
        "differ": names,
        "added": len(after - before),
        "lost": len(before - after),
    }


def filled(reply, schema):
    """Give a reply all fields of its schema, as Ollama's grammar does.

    A schema with several forms stays as it is, since the reply chooses one.
    So does a reply whose roles are no object: the site refuses it.
    """
    try:
        value = json.loads(reply)
    except ValueError:
        return reply
    if "properties" not in schema or not isinstance(value, dict):
        return reply
    held = schema["properties"]
    value = {name: value.get(name) for name in held}
    for name in {"roles", "limits"} & held.keys():
        known = held[name].get("properties", {})
        said = {} if value[name] is None else value[name]
        if not isinstance(said, dict):
            return reply
        value[name] = {key: said[key] for key in said if key in known}
    return json.dumps(value)


class Written:
    """Stand in for a model with the replies of a file, in the same order."""

    def __init__(self, path, turns):
        found = rows(path)
        if [one["name"] for one in found] != [one["name"] for one in turns]:
            raise ValueError("the replies are to other turns")
        self.replies = iter(one["reply"] for one in found)

    def say(self, prompt):
        return filled(next(self.replies), prompt.schema)


class Asked:
    """Ask a model on the server, without a thought before the reply."""

    def __init__(self, tag, digest, path):
        pinned = {"model": tag, "digest": digest, "think": False}
        self.model = Model(pinned, path)

    def say(self, prompt):
        value = self.model.send(prompt.system, prompt.user, prompt.schema)
        return json.dumps(value)


def score(speaker, plans, turns):
    """Return the judgement of every finished turn."""
    found = {}
    for row in turns:
        plan = plans[row["name"]]
        turn = write.turn_of(plan, row["message"])
        reply = speaker.say(site.prompt(turn, site.reading(turn)))
        found[row["name"]] = {
            "group": row["group"],
            "family": row["family"],
            **judged(plan, row["message"], reply),
        }
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("split")
    parser.add_argument("name")
    parser.add_argument("--replies", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--digest")
    parser.add_argument("--against")
    args = parser.parse_args()
    wordings_needed()
    folder, name = args.folder, args.name
    turns = rows(folder / f"turns-{args.split}.jsonl")
    plans = {one["name"]: one for one in rows(folder / "plans.jsonl")}
    # The product has to be the version that the requests come from.
    TURNS["product"]["commit"] = turns[0]["product"]
    site.source()
    if args.replies:
        speaker = Written(args.replies, turns)
    else:
        kept = folder / f"asked-{name}.jsonl"
        speaker = Asked(args.model, args.digest, kept)
    found = score(speaker, plans, turns)
    path = folder / f"score-{name}.json"
    path.write_text(json.dumps(found, indent=1) + "\n")
    print(json.dumps(totals(found), indent=1))
    if args.against:
        other = json.loads((folder / f"score-{args.against}.json").read_text())
        print(json.dumps(compared(found, other)))


if __name__ == "__main__":
    main()
