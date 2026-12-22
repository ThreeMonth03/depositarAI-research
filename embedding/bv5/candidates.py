"""Sample the records for which a question is written.

The order is the SHA-256 of seed, source and record ID, so it is random but
the same everywhere. One record is taken for each family of titles that
differ only in digits, and a limited number for each publisher.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from search.catalog.metadata import MetadataError

from embedding.artifacts import jsonl, private_directory, write_jsonl
from embedding.bv5 import documents, sources
from embedding.bv5.fetch import CONFIG, pinned
from embedding.bv5.sampling import family, in_language, key, pick
from embedding.catalog import clean, grams, normalized, similar

# Records that a judge has seen. They stay out of the set.
JUDGED = Path(__file__).with_name("judged.txt")
STYLES = ("sentence",) * 17 + ("keywords",) * 3
OPEN_LICENSE = re.compile(
    r"第1版|cc-by(?:-4\.0)?\s*$|gjstu|政府標準利用規約|pdl-1\.0|"
    r"CC-?0|Government Work|PDDL",
    re.I,
)


class NearTitles:
    """Find titles that are nearly the same as one of a blocked list."""

    def __init__(self, titles, threshold=0.8):
        self.threshold = threshold
        self.rows = [grams(normalized(title)) for title in titles]
        self.index = defaultdict(list)
        for position, row in enumerate(self.rows):
            for gram in row:
                self.index[gram].append(position)

    def __contains__(self, title):
        row = grams(normalized(title))
        shared = Counter(
            position for gram in row for position in self.index.get(gram, ())
        )
        return any(
            count >= self.threshold * len(row)
            and similar(row, self.rows[position], self.threshold)
            for position, count in shared.items()
        )


def note_chunks(chunks, notes):
    """Return the chunks that hold at least 100 characters of the notes."""
    content = "".join(chunks)
    start = content.find(notes[:30])
    if start < 0:
        return []
    end, position, result = start + len(notes), 0, []
    for index, chunk in enumerate(chunks):
        overlap = min(end, position + len(chunk)) - max(start, position)
        if overlap >= min(100, len(notes)):
            result.append(index)
        position += len(chunk)
    return result


def publisher(source, record):
    """DataCite names a repository in several ways, but not its prefix."""
    if source == "datacite":
        return record["id"].split("/")[0]
    return record["publisher"]


def reject(record, language, minimum, blocked):
    """Name the first rule that a record breaks."""
    notes = clean(record["notes"])
    if not OPEN_LICENSE.search(record["license"]):
        return "license"
    if documents.personal(documents.full_text(record)):
        return "personal data"
    if len(notes) < minimum or not normalized(record["title"]):
        return "short"
    if not in_language(notes, language):
        return "other language"
    if record["title"] in blocked:
        return "excluded title"
    return None


def candidate(source, record):
    """Return the row of a record, or the reason why it has none."""
    try:
        title, notes, chunks = documents.document(source, record)
    except MetadataError:
        return "not accepted by the product"
    usable = note_chunks(chunks, notes)
    if not usable:
        return "no chunk with notes"
    return {
        "source": source,
        "id": record["id"],
        "language": CONFIG["sources"][source]["language"],
        "style": pick(STYLES, "style", source, record["id"]),
        "publisher": record["publisher"],
        "license": record["license"],
        "tags": record["tags"],
        "title": title,
        "chunks": chunks,
        "chunk": (chunk := pick(usable, "chunk", source, record["id"])),
        "text": chunks[chunk],
    }


def sample(source, records, blocked, counts):
    quota = CONFIG["quota"][source]
    language = CONFIG["sources"][source]["language"]
    size = quota["records"]
    families, publishers, rows = set(), Counter(), []
    for record in sorted(records, key=lambda row: key(source, row["id"])):
        result = reject(record, language, quota["minimum"], blocked)
        same = {family(source, record["title"]), normalized(record["notes"])}
        if result is None and same & families:
            result = "same family"
        owner = publisher(source, record)
        if result is None and publishers[owner] >= quota["publisher"]:
            result = "publisher limit"
        if result is None and len(rows) == size:
            result = "not needed"
        result = result or candidate(source, record)
        if isinstance(result, dict):
            families |= same
            publishers[owner] += 1
            rows.append(result)
            result = "kept"
        counts[source, result] += 1
    return rows


def excluded(root, titles):
    """Return the test records of NTCIR-16 and the titles to keep out.

    Test records are those with a grade above 0 for a test topic.
    """
    records, names = set(), list(titles)
    for language in "ej":
        for graded in sources.topics(root, language, "test").values():
            records |= {name for name, grade in graded if grade > 0}
        path = pinned(root, f"ntcir-{language}.jsonl.bz2")
        names += [
            row["title"] for row in sources.lines(path) if row["id"] in records
        ]
    return records, NearTitles(names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("catalog", type=Path, help="public catalog, JSONL")
    args = parser.parse_args()
    root = private_directory(args.root)
    titles = [row["title"] for row in jsonl(args.catalog)]
    records, blocked = excluded(root, titles)
    judged = set(JUDGED.read_text(encoding="utf-8").splitlines())
    counts, rows = Counter(), []
    for source in CONFIG["quota"]:
        if source == "datagov":
            found = sources.datagov(pinned(root, "ntcir-e.jsonl.bz2"))
        else:
            found = jsonl(root / f"{source}.jsonl.gz")
        found = [
            row
            for row in found
            if row["id"] not in records
            and f"{source}/{row['id']}" not in judged
        ]
        rows += sample(source, found, blocked, counts)
    write_jsonl(root / "candidates.jsonl", rows)
    for (source, reason), count in sorted(counts.items()):
        print(json.dumps([source, reason, count]))


if __name__ == "__main__":
    main()
