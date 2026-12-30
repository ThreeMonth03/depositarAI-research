"""Ask the pinned teacher model on an Ollama server, one request at a time.

The address comes from ANSWER_ADDRESS, for example http://localhost:11434.
"""

import fcntl
import hashlib
import json
import os
import sys
import time
import urllib.request
from contextlib import contextmanager
from http.client import HTTPException
from typing import NamedTuple
from urllib.parse import urljoin

from reranker.lists.settings import TEACHER

# Together half an hour, because nobody starts the program again at night.
PAUSES = (5, 30, 60, 120, 300, 600, 600, None)
MOST_CHARACTERS = 8192


def closed(properties):
    """Return the schema of an object with exactly these fields."""
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(properties),
        "properties": properties,
    }


class Request(NamedTuple):
    body: bytes
    fields: frozenset

    @property
    def digest(self):
        """Name the model and the text, so that a run goes on with both."""
        text = TEACHER["digest"].encode() + self.body
        return hashlib.sha256(text).hexdigest()


def request(system, payload, properties, limit):
    """Build one request, always with the same bytes for the same question."""
    body = {
        "model": TEACHER["model"],
        "messages": [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": json.dumps(payload, ensure_ascii=False),
            },
        ],
        "stream": False,
        "think": TEACHER["think"],
        "format": closed(properties),
        "options": {
            "num_ctx": TEACHER["context"],
            "num_predict": limit,
            "temperature": 0,
            "seed": TEACHER["seed"],
        },
        "keep_alive": -1,
    }
    text = json.dumps(body, ensure_ascii=False, separators=(",", ":"))
    return Request(text.encode(), frozenset(properties))


def read(reply, fields):
    """Return the JSON of a finished reply, or None if there is none.

    :raises ValueError: if the model never came to an end, so ask again.
    """
    reason = reply.get("done_reason")
    if reply.get("done") is not True or reason not in ("stop", "length"):
        raise ValueError("the model didn't finish")
    visible = reply.get("message", {}).get("content") or ""
    if reason == "length" or len(visible) > MOST_CHARACTERS:
        return None
    try:
        value = json.loads(visible)
        # Half of a character can't be written to a file.
        json.dumps(value, ensure_ascii=False).encode()
    except ValueError:
        return None
    if not isinstance(value, dict) or value.keys() != fields:
        return None
    return value


def saved(path):
    """Read a file that grows. A line that a crash cut off doesn't count."""
    if not path.exists():
        return []
    return list(map(json.loads, path.read_bytes().split(b"\n")[:-1]))


@contextmanager
def log(path, progress):
    """Add one line for each reply, and say now and then how it goes.

    `progress` returns how many are done and how many there will be. Only
    one program may write, because a second one would ask everything again.
    """
    count, start, first = 0, time.monotonic(), progress()[0]

    def add(row):
        nonlocal count
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        count += 1
        if count % 50 == 0:
            done, total = progress()
            each = (time.monotonic() - start) / max(done - first, 1)
            state = {
                "done": done,
                "of": total,
                "seconds each": round(each, 2),
                "minutes left": round((total - done) * each / 60),
            }
            print(json.dumps(state), flush=True)

    with path.open("a", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Take away what a crash left of a line.
        os.truncate(path, path.read_bytes().rfind(b"\n") + 1)
        yield add


class Teacher:
    """Refuse every model but the pinned one."""

    def __init__(self, address=None):
        self.address = address or os.environ["ANSWER_ADDRESS"]
        with urllib.request.urlopen(
            urljoin(self.address, "api/tags"), timeout=30
        ) as response:
            models = json.load(response)["models"]
        if not any(
            model["name"] == TEACHER["model"]
            and model["digest"] == TEACHER["digest"]
            for model in models
        ):
            raise ValueError("the server doesn't have the pinned teacher")

    def ask(self, question):
        """Return the value of a reply, or None, and the seconds it took.

        The program ends if the server doesn't answer for half an hour. The
        same command goes on from there.
        """
        call = urllib.request.Request(
            urljoin(self.address, "api/chat"),
            question.body,
            {"Content-Type": "application/json"},
        )
        start = time.monotonic()
        for pause in PAUSES:
            try:
                # The first request also loads the model.
                with urllib.request.urlopen(call, timeout=300) as response:
                    value = read(json.load(response), question.fields)
                return value, round(time.monotonic() - start, 3)
            except (OSError, ValueError, HTTPException) as error:
                if pause is None:
                    sys.exit(
                        f"The teacher doesn't answer ({type(error).__name__})."
                        " Run the same command again to go on."
                    )
                time.sleep(pause)
                start = time.monotonic()
        raise AssertionError
