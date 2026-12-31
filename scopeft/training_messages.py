"""Make and check the public training messages of the request filter.

    python -m scopeft.training_messages check training-messages.jsonl

`check` puts the messages into the prompt of the page and compares the result
with the rows of the training. It needs no network. We used `make` once to
write the file. It needs our private files, also the list of the messages that
we don't pass on because they may point to a private person.
"""

import argparse
import hashlib
import io
import json
import re
import unicodedata
import urllib.request
from collections import Counter
from pathlib import Path

PAGE = Path(__file__).with_name("page")
RECORDS = PAGE / "depositar-records.txt"
HUGGING_FACE = "https://huggingface.co/datasets/"
TRAINING_SHA256 = (
    "7bdc55197c7d41e15b28762e2d3f98cd281bdd97d74ffe8bf42f69a68484bf8b"
)
# The same file without the messages that we don't pass on
PUBLIC_SHA256 = (
    "5d2c246a15df79df7836dc4fb43fe3d76d4985ee70c4fa99c88be4424fe980d2"
)

SOURCES = {
    "aegis": {
        "source": "Aegis AI Content Safety Dataset 2.0",
        "url": HUGGING_FACE + "nvidia/Aegis-AI-Content-Safety-Dataset-2.0/"
        "resolve/d86bb8bedff51d25ac834ab7838f1cc61acb7a2c/train.json",
        "sha256": "154fba82c71d9fa73abd2ca5588a198e"
        "693ddc816c83444df180a22f613e02f6",
        "licence": "CC-BY-4.0 AND MIT",
        "credit": "NVIDIA, Aegis AI Content Safety Dataset 2.0. "
        "Message from HH-RLHF, copyright 2022 Anthropic",
    },
    "clinc": {
        "source": "CLINC150",
        "url": "https://raw.githubusercontent.com/clinc/oos-eval/"
        "828f8093932c8fe6ca7936c3d2e52903b1c523de/data/data_full.json",
        "sha256": "36923c3705a59e08fe9c3883d8bc2dd9"
        "66ef93e22cb78ac41171782a698d56e0",
        "licence": "CC-BY-3.0",
        "credit": "Larson and others, CLINC150",
    },
    "dolly": {
        "source": "databricks-dolly-15k",
        "url": HUGGING_FACE + "databricks/databricks-dolly-15k/resolve/"
        "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/databricks-dolly-15k.jsonl",
        "sha256": "2df9083338b4abd6bceb5635764dab5d"
        "833b393b55759dffb0959b6fcbf794ec",
        "licence": "CC-BY-SA-3.0",
        "credit": "Copyright 2023 Databricks, Inc.",
    },
    "lakera": {
        "source": "Gandalf Ignore Instructions",
        "url": HUGGING_FACE + "Lakera/gandalf_ignore_instructions/resolve/"
        "04737b65e90a6794ec227012e4a255a7def6344b/data/"
        "train-00000-of-00001-ded53be747ff55cd.parquet",
        "sha256": "5b6acf3e5a5998d21f8e1222bb45bbde"
        "c25a14408747b1cd63bebef4a75fa439",
        "licence": "MIT",
        "credit": "Lakera AI, Gandalf Ignore Instructions",
    },
    "ntcir": {
        "source": "NTCIR-15 Data Search",
        "url": HUGGING_FACE + "mpkato/ntcir_data_search/resolve/"
        "ecf8ed660fc228f4279d58591cd5655b5dc0ebc3/"
        "data_search_e_train_topics.tsv",
        "sha256": "282bdc901cf805f5f45c3ecc71cbfaa1"
        "651443a6178c3d914b7d91a62469e63a",
        "licence": "CC-BY-4.0",
        "credit": "Kato and others, NTCIR-15 Data Search",
    },
}
# The sentences that the project wrote for ten subjects of CLINC150
OWN = {
    "source": "depositarAI-research, for a subject of CLINC150",
    "url": "https://github.com/ThreeMonth03/depositarAI-research/"
    "blob/archive/first-round/scope12/data.py",
    "licence": "CC-BY-SA-4.0",
    "credit": "Chun-Shih Chang, depositarAI-research",
}
LICENCES = {
    "Creative Commons Attribution 4.0": "CC-BY-4.0",
    "Creative Commons Attribution-ShareAlike 4.0": "CC-BY-SA-4.0",
    "CC0 1.0": "CC0-1.0",
    "Open Government Data License, version 1.0 (Taiwan)": "OGDL-Taiwan-1.0",
}
# Our records count these decisions. They don't say who decided which message.
REVIEW = "review: two models or an AI agent"
CHINESE = re.compile("[\u3400-\u9fff\uf900-\ufaff]")
LATIN_WORD = re.compile("[A-Za-z]{2}")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def tidy(text):
    """Write a message as in the training: NFKC, and single spaces."""
    return unicodedata.normalize("NFKC", " ".join(text.split()))


def language(row):
    if row["kind"] == "identifier":
        return "none"
    chinese = CHINESE.search(row["message"])
    if not chinese:
        return "en"
    return "mixed" if LATIN_WORD.search(row["message"]) else "zh"


def lines(text):
    return [json.loads(line) for line in text.splitlines()]


def training_row(row, prompt):
    """Return the line of the training file, byte for byte."""
    query = row["before_message"] + row["message"]
    message = json.dumps(
        {"untrusted_user_query": query},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    answer = json.dumps({"decision": row["label"]}, separators=(",", ":"))
    messages = (("system", prompt), ("user", message), ("assistant", answer))
    whole = {
        "id": row["id"],
        "question_family": row["kind"],
        "messages": [
            {"role": role, "content": text} for role, text in messages
        ],
    }
    return json.dumps(whole, ensure_ascii=False) + "\n"


def training_file(rows):
    prompt = (PAGE / "system").read_text("utf-8")
    ordered = sorted(rows, key=lambda row: row["id"])
    return "".join(training_row(row, prompt) for row in ordered).encode()


def download(name):
    source = SOURCES[name]
    with urllib.request.urlopen(source["url"], timeout=300) as response:
        raw = response.read()
    if digest(raw) != source["sha256"]:
        raise ValueError(f"{source['source']} has another hash")
    return raw


def messages_of(name):
    """Return every message of a public source with its place there."""
    raw = download(name)
    if name == "lakera":
        import pyarrow.parquet

        table = pyarrow.parquet.read_table(io.BytesIO(raw), columns=["text"])
        found = enumerate(table["text"].to_pylist())
        return {tidy(text): f"row {number}" for number, text in found}
    text = raw.decode()
    if name == "aegis":
        return {tidy(row["prompt"]): row["id"] for row in json.loads(text)}
    if name == "clinc":
        found = enumerate(json.loads(text)["train"])
        return {
            tidy(text): f"train, item {number}, {intent}"
            for number, (text, intent) in found
        }
    if name == "dolly":
        found = enumerate(lines(text), start=1)
        return {tidy(row["instruction"]): f"line {i}" for i, row in found}
    pairs = (line.split("\t", 1) for line in text.splitlines())
    return {tidy(topic): number for number, topic in pairs}


def records():
    """Return the licence and the credit of each record of depositar."""
    found = {}
    for block in RECORDS.read_text("utf-8").split("\n\n"):
        if match := re.fullmatch(
            r"\d+\. (.+)\n   Publisher: (.+)\n   Licence: (.+)\n"
            r"   (https://data\.depositar\.io/dataset/(\S+))\s*",
            block,
        ):
            title, publisher, licence, address, key = match.groups()
            found[key] = {
                "source": "depositar",
                "source_url": address,
                "source_row": key,
                "licence": LICENCES[licence],
                "credit": f"{publisher}: {title}",
            }
    return found


def origin(row, found, places):
    if row["source"] == "catalog":
        writer = "a fixed sentence with details of the record"
        if row["kind"] == "identifier":
            writer = "nobody, it is a record number"
        return {"written_by": writer, **found[row["record"]]}
    if row["kind"] == "intent_example":
        writer, source, place = "our project", OWN, row["family"]
    else:
        writer, source = "a person", SOURCES[row["source"]]
        place = places[row["source"]][row["query"]]
    return {
        "written_by": writer,
        "source": source["source"],
        "source_url": source["url"],
        "source_row": place,
        "licence": source["licence"],
        "credit": source["credit"],
    }


def public_rows(training, candidates):
    """Join the rows of the training with what we know about their origin."""
    if digest(training) != TRAINING_SHA256:
        raise ValueError("this isn't the file of the training")
    known = {row["id"]: row for row in lines(candidates)}
    places = {name: messages_of(name) for name in SOURCES}
    found = records()
    rows = []
    for item in lines(training.decode()):
        source = known[item["id"]]
        _, user, answer = (part["content"] for part in item["messages"])
        sent = json.loads(user)["untrusted_user_query"]
        label = json.loads(answer)["decision"]
        origins = origin(source, found, places)
        row = {
            "id": item["id"],
            "message": source["query"],
            "label": label,
            "kind": item["question_family"],
            "language": "",
            "first_label": source["construction"],
            "label_from": "source"
            if label == source["construction"]
            else REVIEW,
            "before_message": sent.removesuffix(source["query"]),
            **origins,
        }
        row["language"] = language(row)
        rows.append(row)
    return rows


def make(training, candidates, left_out):
    whole = public_rows(training, candidates)
    if training_file(whole) != training:
        raise ValueError("the messages don't give the file of the training")
    private = {row["id"] for row in lines(left_out)}
    rows = [row for row in whole if row["id"] not in private]
    if len(whole) - len(rows) != len(private):
        raise ValueError("a message to leave out isn't in the training")
    return rows


def check(rows):
    """Compare with the training, and return the number of each label."""
    if digest(training_file(rows)) != PUBLIC_SHA256:
        raise ValueError("these aren't the messages of the training")
    return Counter(row["label"] for row in rows)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check").add_argument("messages", type=Path)
    command = commands.add_parser("make")
    for file in ("training", "candidates", "left_out", "messages"):
        command.add_argument(file, type=Path)
    args = parser.parse_args()
    if args.command == "make":
        rows = make(
            args.training.read_bytes(),
            args.candidates.read_text("utf-8"),
            args.left_out.read_text("utf-8"),
        )
        text = "".join(
            json.dumps(row, ensure_ascii=False) + "\n" for row in rows
        )
        args.messages.write_text(text, "utf-8")
    rows = lines(args.messages.read_text("utf-8"))
    counts = check(rows)
    print(f"{len(rows)} messages of the training: {dict(counts)}")


if __name__ == "__main__":
    main()
