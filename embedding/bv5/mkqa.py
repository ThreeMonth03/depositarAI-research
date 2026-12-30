"""Join questions that people translated with a passage that answers them.

MKQA (https://arxiv.org/abs/2007.15207) holds questions of real users from
Natural Questions (https://doi.org/10.1162/tacl_a_00276) that people
translated. The passage comes from Natural Questions, that is the English
Wikipedia. A question is used only if its graded answer is in the passage.
"""

import gzip
import re
from collections import defaultdict

from search.operations.catalog import chunks

from embedding.artifacts import jsonl
from embedding.catalog import clean, normalized

ANSWERS = {"entity", "date", "number_with_unit", "short_phrase"}
LANGUAGES = {"zh": "zh_tw", "ja": "ja", "nl": "nl"}
BROKEN = re.compile("â€|Ã.|Â")  # UTF-8 that was read as Latin-1


def contains(text, question, answers):
    """Look for a graded answer of at least three characters as a word.

    An answer that the question names already proves nothing.
    """
    names = {
        name
        for answer in answers
        if answer["type"] in ANSWERS
        for name in [answer.get("text"), *answer.get("aliases", [])]
        if name and len(name) >= 3 and name.lower() not in question.lower()
    }
    return any(
        re.search(rf"\b{re.escape(name)}\b", text, re.I) for name in names
    )


def split(passage, titles):
    """Cut off the title: the longest beginning that is a real title."""
    words = passage.split(" ")
    for size in range(min(len(words) - 1, 15), 0, -1):
        title = " ".join(words[:size])
        if title in titles:
            return title, " ".join(words[size:])
    return None


def rows(questions, passages, title_list):
    # Machines without the packages for data still read the pinned files.
    from pyarrow import parquet

    found = defaultdict(list)
    table = parquet.read_table(passages).to_pylist()
    for row in table:
        found[normalized(row["query"])].append(row["answer"])
    starts = {
        " ".join(passage.split(" ")[:size])
        for texts in found.values()
        for passage in texts
        for size in range(1, 16)
    }
    with gzip.open(title_list, "rt", encoding="utf-8") as stream:
        names = (line.rstrip("\n").replace("_", " ") for line in stream)
        titles = {name for name in names if name in starts}
    for row in jsonl(questions):
        for passage in found.get(normalized(row["query"]), []):
            parts = split(passage, titles)
            if BROKEN.search(passage) or parts is None:
                continue
            if contains(
                chunks.split(clean(parts[1]))[0],
                row["query"],
                row["answers"]["en"],
            ):
                yield {
                    "id": str(row["example_id"]),
                    "title": parts[0],
                    "text": parts[1],
                    **{
                        language: row["queries"][name]
                        for language, name in LANGUAGES.items()
                    },
                }
                break
