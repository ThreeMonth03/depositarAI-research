"""Ask a pinned model on an Ollama server, one request at a time.

The address comes from ANSWER_ADDRESS, for example http://localhost:11434.
A run writes each reply down at once. The same command goes on after a stop.
"""

import hashlib
import http.client
import json
import os
import time
import urllib.error
import urllib.request

from reader.turns.settings import TURNS

# The server may exchange the two models in between, or the line may be cut.
PAUSES = (5, 30, 60, 120, 300)
LOST = (OSError, http.client.HTTPException, ValueError)
MOST_REFUSED = 60  # the longest pause if the server does answer
BAD_REQUEST = 400
MOST_MISSED = 3  # in a row, before the run ends
NO_SERVER = "none"  # the address for a run with the kept replies only
MOST_SECONDS = 300


def closed(properties):
    """Return the schema of an object with exactly these fields."""
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(properties),
        "properties": properties,
    }


def body(model, system, text, schema, *, seed=0):
    """Return the bytes of a request, the same for the same question."""
    options = TURNS["options"]
    request = {
        "model": model["model"],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": text},
        ],
        "stream": False,
        "think": model["think"],
        "format": schema,
        "options": options | {"seed": options["seed"] + seed},
        "keep_alive": "30m",
    }
    return json.dumps(request, ensure_ascii=False).encode()


def read(reply):
    """Return the JSON object of a finished reply, or None."""
    try:
        value = json.loads(reply["message"]["content"])
    except (KeyError, TypeError, ValueError):
        return None
    finished = reply.get("done_reason") == "stop"
    return value if finished and isinstance(value, dict) else None


def finished(path):
    """Read a file that a step wrote as a whole.

    :raises ValueError: if a part of it is missing.
    """
    text = path.read_bytes()
    if text and not text.endswith(b"\n"):
        raise ValueError(f"{path.name} is cut off")
    return [json.loads(line) for line in text.splitlines()]


def rows(path):
    """Read a file that grows, without a last line that was cut off."""
    if not path.exists():
        return []
    text = path.read_bytes()
    whole = text[: text.rfind(b"\n") + 1]
    if len(whole) < len(text):
        os.truncate(path, len(whole))
    return [json.loads(line) for line in whole.splitlines()]


def fits(value, rule):
    """Say whether a value has the type and the size of its schema."""
    if "enum" in rule:
        return value in rule["enum"]
    names = {"string": str, "integer": int, "null": type(None), "array": list}
    kinds = rule["type"]
    kinds = [kinds] if isinstance(kinds, str) else kinds
    if type(value) not in [names[kind] for kind in kinds]:
        return False
    if isinstance(value, str):
        return len(value) <= rule.get("maxLength", len(value))
    if isinstance(value, list):
        return len(value) <= rule.get("maxItems", len(value)) and all(
            fits(one, rule["items"]) for one in value
        )
    return True


class NoAnswer(Exception):
    """The server gives no answer now. The next run asks again."""


class Model:
    """One model, and the file that keeps what it said."""

    def __init__(self, model, path, address=None):
        """Open the file, and check the model on the server.

        Without a server there are only the replies in the file.
        """
        self.model, self.path = model, path
        self.address = (address or os.environ["ANSWER_ADDRESS"]).rstrip("/")
        self.kept = {row["request"]: row["value"] for row in rows(path)}
        self.asked, self.seconds = 0, 0.0
        self.missed = self.missed_in_row = 0
        if self.address != NO_SERVER:
            self._check()

    def _call(self, path, data=None):
        request = urllib.request.Request(
            f"{self.address}/{path}",
            data,
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=MOST_SECONDS) as reply:
            return json.load(reply)

    def _check(self):
        """Refuse every model but the pinned one."""
        wanted = (self.model["model"], self.model["digest"])
        held = self._patiently("api/tags")["models"]
        if wanted not in [(one["name"], one["digest"]) for one in held]:
            raise ValueError("the server doesn't have the pinned model")

    def ask(self, system, value, properties, *, seed=0):
        """Return the reply as an object, or None if it doesn't fit.

        :raises NoAnswer: if the server doesn't answer now.
        """
        text = json.dumps(value, ensure_ascii=False)
        found = self.send(system, text, closed(properties), seed=seed)
        if not found or found.keys() != properties.keys():
            return None
        whole = all(fits(found[name], properties[name]) for name in found)
        return found if whole else None

    def send(self, system, text, schema, *, seed=0):
        """Ask with a finished text and schema, like those of the site."""
        data = body(self.model, system, text, schema, seed=seed)
        key = hashlib.sha256(self.model["digest"].encode() + data).hexdigest()
        if key not in self.kept:
            start = time.monotonic()
            reply = read(self._answer(data))
            self.seconds += time.monotonic() - start
            self.asked += 1
            row = {"request": key, "value": reply}
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            self.kept[key] = reply
        return self.kept[key]

    def _answer(self, data):
        """Return the server's reply, or count that there is none now."""
        if self.address == NO_SERVER:
            self.missed += 1
            raise NoAnswer
        try:
            reply = self._patiently("api/chat", data)
        except urllib.error.HTTPError as error:
            if error.code == BAD_REQUEST:
                return {}  # The server works, so this request is at fault.
            self._miss(error)
        except LOST as error:
            self._miss(error)
        self.missed_in_row = 0
        return reply

    def _miss(self, error):
        """Go on with the next request, but not without a server."""
        self.missed += 1
        self.missed_in_row += 1
        if self.missed_in_row == MOST_MISSED:
            raise error
        raise NoAnswer from error

    def _patiently(self, path, data=None):
        """Try again after a while."""
        for pause in PAUSES:
            try:
                return self._call(path, data)
            except LOST as error:
                code = getattr(error, "code", None)
                if code == BAD_REQUEST or (code and pause > MOST_REFUSED):
                    raise
                time.sleep(pause)
        return self._call(path, data)

    def progress(self, done, total):
        """Say now and then how far the run is."""
        if done % 25 == 0 or done == total:
            each = self.seconds / max(self.asked, 1)
            state = {"done": done, "of": total, "seconds each": round(each, 2)}
            print(json.dumps(state), flush=True)
