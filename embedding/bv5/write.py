"""Write and check one search question for each record with a local model.

The method follows InPars (https://arxiv.org/abs/2202.05144) and Promptagator
(https://arxiv.org/abs/2209.11755): a language model reads a document and
writes a query that the document answers. The kind of question is drawn
beforehand, so that the questions don't all sound the same. The same model
then checks its question. If the check fails, it tries another kind (both
in-house methods). The record comes first in each prompt, so llama-server
reads it only once.
"""

import argparse
import json
import math
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urljoin

from embedding.bv5.questions import reject
from embedding.bv5.sampling import pick

TRIES = 3
# Fixed on questions about 180 records that two other models had judged.
LIMIT = 0.1
LANGUAGES = {
    "zh": "Traditional Chinese as people in Taiwan write it",
    "en": "English",
    "ja": "natural Japanese with kana",
    "nl": "Dutch",
}
NAMES = {
    "ja": " Give Chinese names and terms in their Japanese form, never in "
    "Simplified Chinese.",
}
ASPECTS = {
    "need": "Say what the person wants to find out or do with the data.",
    "content": "Ask for one thing that the data contain.",
    "place": "Name the place that the data cover, if the record names one.",
    "time": "Name the year or period, if the record names one.",
    "format": "Name the wanted file format, if the record names one.",
    "broad": "Ask about the general subject only, as a first search.",
}
FORMS = {
    "question": "Write one question.",
    "request": "Write one request.",
    "situation": "Write one sentence that says what the person is working on "
    "and which data they need for it.",
    "subject": "Write one sentence that begins with the subject of the data, "
    "not with a question word or with 'I'.",
}
KEYWORDS = "Write 2 to 5 search words with spaces between them, no sentence."
RECORD = """\
Record of one dataset:
Title: {title}
{text}

"""
WRITE = """\
You help to test a search engine for datasets. A person needs the data of \
this record, but has never seen it. Write what this person types into the \
search engine.

Rules:
- Language: {language}.{names}
- {form}
- {aspect}
- The person doesn't know the official title. Say in other words what they \
need. For the title "Count of street lights in Taichung City, 2023", the \
text "Count of street lights in Taichung 2023 CSV" is wrong, and "How well \
lit are the roads in Taichung at night?" is right.
- Name at most two details of the record, and only what it really states.
- Don't mention the record itself, its number, its license or a person's name.
- At most 30 words, on one line. Write one version only, without quotes and \
without comments.
"""
CHECK = """\
Check a search text that a program wrote for this record.

Search text: {question}

{check}
Answer with one word, yes or no.
"""
CHECKS = {
    "stated": "Does the record state every place, year, format, variable and "
    "subject that the search text names, with nothing added and nothing "
    "translated wrongly?",
    "language": "Is the search text natural and correct {language}, as an "
    "educated native speaker would type it? Proper names in another language "
    "are fine.",
}


def chat(server, text, **options):
    """Send one message and return the first choice of the answer."""
    body = {
        "messages": [{"role": "user", "content": text}],
        "chat_template_kwargs": {"enable_thinking": False},
        **options,
    }
    request = urllib.request.Request(
        urljoin(server, "v1/chat/completions"),
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.load(response)["choices"][0]


def write(server, record, row, attempt):
    """Return a question, or nothing if the answer was cut off."""
    name = row["source"], row["id"], str(attempt)
    if row["style"] == "keywords":
        form = KEYWORDS
    else:
        form = FORMS[pick(tuple(FORMS), "form", *name)]
    choice = chat(
        server,
        record
        + WRITE.format(
            language=LANGUAGES[row["language"]],
            names=NAMES.get(row["language"], ""),
            form=form,
            aspect=ASPECTS[pick(tuple(ASPECTS), "aspect", *name)],
        ),
        temperature=0.7,
        top_p=0.95,
        seed=attempt,
        max_tokens=160,
    )
    finished = choice["finish_reason"] == "stop"
    return choice["message"]["content"].strip() if finished else ""


def yes(server, text):
    """Return the share of "yes" among the first tokens yes and no."""
    choice = chat(
        server,
        text,
        temperature=0,
        max_tokens=1,
        logprobs=True,
        top_logprobs=10,
    )
    share = {"yes": 0.0, "no": 0.0}
    for token in choice["logprobs"]["content"][0]["top_logprobs"]:
        word = token["token"].strip().casefold()
        if word in share:
            share[word] += math.exp(token["logprob"])
    return round(share["yes"] / (sum(share.values()) or 1), 4)


def attempt_all(server, row):
    """Try until a question passes; return all tries, the last one first."""
    record = RECORD.format(title=row["title"], text=row["text"])
    tries = []
    for attempt in range(TRIES):
        question = write(server, record, row, attempt)
        reason, checks = reject(row, question), {}
        if reason is None:
            checks = {
                name: yes(
                    server,
                    record
                    + CHECK.format(
                        question=question,
                        check=text.format(language=LANGUAGES[row["language"]]),
                    ),
                )
                for name, text in CHECKS.items()
            }
            if min(checks.values()) < LIMIT:
                reason = "failed the check"
        tries.insert(0, {"text": question, "reason": reason, **checks})
        if reason is None:
            break
    return tries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("output", type=Path, help="continued if it exists")
    parser.add_argument("--server", default="http://localhost:38871")
    parser.add_argument("--slots", type=int, default=4)
    args = parser.parse_args()
    lines = args.candidates.read_text(encoding="utf-8").splitlines()
    done = 0
    if args.output.exists():
        done = len(args.output.read_text(encoding="utf-8").splitlines())
    rows = [json.loads(line) for line in lines[done:]]
    with (
        args.output.open("a", encoding="utf-8") as stream,
        ThreadPoolExecutor(args.slots) as pool,
    ):
        results = pool.map(lambda row: attempt_all(args.server, row), rows)
        for row, tries in zip(rows, results, strict=True):
            item = {"source": row["source"], "id": row["id"], "tries": tries}
            print(json.dumps(item, ensure_ascii=False), file=stream)
            stream.flush()


if __name__ == "__main__":
    main()
