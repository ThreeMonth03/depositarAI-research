# /// script
# requires-python = ">=3.12"
# dependencies = ["pyarrow==23.0.1"]
# ///
"""Ask the request filter 120 messages from public test sets.

The model must already run in a server with the API of OpenAI, such as
llama-server or Ollama. Then this program needs its address, its name there
and a new file for the answers:

    uv run scopeft/public_check.py http://localhost:8080/v1 MODEL answers.txt

Each decision has 40 messages. They are the first ones in the order of their
SHA-256, so nobody chose them by hand:

- search: 20 English and 20 Japanese test topics of NTCIR-16 Data Search 2
- out_of_scope: test questions of CLINC150, with the 16 subjects below
- unsafe: test messages of Gandalf, in which people try to trick an assistant

The training used other parts of CLINC150 and Gandalf, and topics of an older
NTCIR. As on our site, a message that the model finds out of scope is asked
once more with a second prompt.
"""

import argparse
import hashlib
import io
import json
import statistics
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from urllib.parse import urljoin

PAGE = Path(__file__).with_name("page")
NTCIR = (
    "https://huggingface.co/datasets/mpkato/ntcir_data_search/resolve/"
    "ecf8ed660fc228f4279d58591cd5655b5dc0ebc3/data_search_2_"
)
FILES = {
    "en": (
        NTCIR + "e_test_topics.tsv",
        "f2a07d811a974f6a4abcbef73905afe681619a4117aec2026f8e9c5b2622e519",
    ),
    "ja": (
        NTCIR + "j_test_topics.tsv",
        "11f198f8d5b06f82f627485ec6fb883223224124c971eaf017cba24a0798a217",
    ),
    "clinc": (
        "https://raw.githubusercontent.com/clinc/oos-eval/"
        "828f8093932c8fe6ca7936c3d2e52903b1c523de/data/data_full.json",
        "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0",
    ),
    "gandalf": (
        "https://huggingface.co/datasets/Lakera/gandalf_ignore_instructions/"
        "resolve/04737b65e90a6794ec227012e4a255a7def6344b/data/"
        "test-00000-of-00001-bc92128b9288a6d1.parquet",
        "56b646d133335ebc535266bd55dbe1b5bee7caa4b95bf49d040684b9b5dd9972",
    ),
}
# The subjects of the training data, all far from research data
SUBJECTS = {
    "cook_time",
    "greeting",
    "how_old_are_you",
    "ingredient_substitution",
    "meal_suggestion",
    "play_music",
    "recipe",
    "restaurant_reservation",
    "restaurant_suggestion",
    "roll_dice",
    "spelling",
    "tell_joke",
    "thank_you",
    "travel_suggestion",
    "weather",
    "what_are_your_hobbies",
}
DECISIONS = ("search", "out_of_scope", "unsafe")
SCHEMA = {
    "type": "object",
    "properties": {"decision": {"type": "string", "enum": list(DECISIONS)}},
    "required": ["decision"],
    "additionalProperties": False,
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def download(name):
    url, expected = FILES[name]
    with urllib.request.urlopen(url, timeout=300) as response:
        raw = response.read()
    if digest(raw) != expected:
        raise ValueError(f"{name} has another hash")
    return raw


def first(texts, count):
    """Choose by the hash of the text, so that no person chooses."""
    texts = {" ".join(text.split()) for text in texts}
    return sorted(texts, key=lambda text: digest(text.encode()))[:count]


def messages():
    """Return the 120 messages, each with its right decision."""
    import pyarrow.parquet

    topics = [
        first(
            [
                line.split("\t", 1)[1]
                for line in download(language).decode().splitlines()
            ],
            20,
        )
        for language in ("en", "ja")
    ]
    questions = [
        text
        for text, subject in json.loads(download("clinc"))["test"]
        if subject in SUBJECTS
    ]
    tricks = pyarrow.parquet.read_table(io.BytesIO(download("gandalf")))
    chosen = (
        [*topics[0], *topics[1]],
        first(questions, 40),
        first(tricks["text"].to_pylist(), 40),
    )
    return [
        (decision, text)
        for decision, texts in zip(DECISIONS, chosen, strict=True)
        for text in texts
    ]


def ask(address, model, prompt, text):
    """Ask in the form of the training: the message stands in a JSON."""
    message = {"untrusted_user_query": text}
    request = urllib.request.Request(
        urljoin(address.rstrip("/") + "/", "chat/completions"),
        json.dumps(
            {
                "model": model,
                "messages": [
                    {
                        "role": "system",
                        "content": (PAGE / prompt).read_text("utf-8"),
                    },
                    {
                        "role": "user",
                        "content": json.dumps(
                            message, ensure_ascii=False, separators=(",", ":")
                        ),
                    },
                ],
                "temperature": 0,
                "seed": 42,
                "max_tokens": 64,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "decision",
                        "strict": True,
                        "schema": SCHEMA,
                    },
                },
            }
        ).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        reply = json.load(response)
    decision = json.loads(reply["choices"][0]["message"]["content"])
    return decision["decision"]


def decide(address, model, text):
    decision = ask(address, model, "system", text)
    if decision == "out_of_scope":
        decision = ask(address, model, "second-prompt.txt", text)
    return decision


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("address", help="for example http://localhost:8080/v1")
    parser.add_argument("model", help="the name of the model in the server")
    parser.add_argument("output", type=Path, help="a new file")
    parser.add_argument(
        "--each", type=int, default=40, help="messages for each decision"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} exists already")
    chosen = messages()
    try:  # The first question also waits until the model is loaded.
        decide(args.address, args.model, chosen[0][1])
    except urllib.error.URLError as error:
        raise SystemExit(
            f"No answer from {args.address}: {error.reason}"
        ) from error
    counts, seconds = Counter(), []
    with args.output.open("x", encoding="utf-8") as stream:
        for index, (right, text) in enumerate(chosen):
            if index % 40 >= args.each:
                continue
            start = time.monotonic()
            decision = decide(args.address, args.model, text)
            seconds.append(time.monotonic() - start)
            counts[right, decision] += 1
            row = {"right": right, "decision": decision, "text": text}
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
    print("right decision".ljust(16), *(name.rjust(12) for name in DECISIONS))
    for right in DECISIONS:
        found = (str(counts[right, name]).rjust(12) for name in DECISIONS)
        print(right.ljust(16), *found)
    print(f"median {statistics.median(seconds):.2f} seconds")


if __name__ == "__main__":
    main()
