"""Name the Wikipedia article and the revision behind each published text.

Wikipedia texts are under CC BY-SA, which asks for a link to the source. The
article names and Natural Questions give the exact revision. TyDi names its
dump, and the page table of a dump has the revision of each article. DRCD
names no date. For it, the last archived dump before its publication is used.
"""

import argparse
import gzip
import html
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfFileSystem
from opencc import OpenCC
from pyarrow import parquet

from embedding.artifacts import jsonl, private_directory, sha256, write_jsonl
from embedding.bv5.fetch import CONFIG, pinned

RULE = CONFIG["attribution"]
PAGE = "https://{}.wikipedia.org/w/index.php?curid={}&oldid={}"
TITLE = r"'((?:[^'\\]|\\.)*)'"
# An article in a page table: number, title, is it a redirect, last revision.
ARTICLE = re.compile(
    rf"\((\d+),0,{TITLE},'[^']*',(?:\d+,)?([01]),[01],"
    r"[\d.e-]+,'\d+',(?:'\d+'|NULL),(\d+),"
)
# A redirect: its number, and the title that it leads to.
REDIRECT = re.compile(rf"\((\d+),0,{TITLE},")


def natural_questions(wanted):
    """Return {ID of the question: address of its article revision}."""
    system = HfFileSystem(token=False)

    def read(path):
        with system.open(path, block_size=2**20) as stream:
            table = parquet.ParquetFile(stream).read(["id", "document.url"])
        return {
            row["id"]: html.unescape(row["document"]["url"])
            for row in table.to_pylist()
            if row["id"] in wanted
        }

    found = {}
    with ThreadPoolExecutor(4) as workers:
        for part in workers.map(read, system.glob(RULE["questions"])):
            found |= part
    return found


def table(path, row):
    """Yield the fields of each article in a table of a Wikipedia dump."""
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            yield from row.findall(line)


def by_title(pages, redirects):
    """Return {title in simplified characters: (number, revision)}.

    A redirect gives the article that it leads to.
    """
    simplify = OpenCC("t2s").convert
    targets = dict(table(redirects, REDIRECT))
    rows = sorted(table(pages, ARTICLE), key=lambda row: row[2], reverse=True)
    found = {row[1]: (row[0], row[3]) for row in rows if row[2] == "0"}
    return {
        simplify(title): found[target]
        for key, title, *_ in rows
        if (target := targets.get(key, title)) in found
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = private_directory(args.root)
    rows = {}

    def add(key, title, url, basis):
        rows[key] = {"id": key, "title": title, "url": url, "from": basis}

    for row in jsonl(root / "names.jsonl.gz"):
        url = PAGE.format("zh", row["id"], row["revision"])
        add(f"names/{row['id']}", row["title"], url, "Wikipedia")
    questions = {row["id"]: row for row in jsonl(root / "mkqa.jsonl.gz")}
    urls = natural_questions(questions)
    for key, row in questions.items():
        add(f"mkqa/{key}", row["title"], urls[key], "Natural Questions")
    pairs = list(jsonl(root / "ours-wikipedia.jsonl"))
    titles = {row["document"]["id"]: row["document"]["title"] for row in pairs}
    for language in ("en", "ja"):
        name = RULE["mrtydi"].format(language)
        for key, _, _, revision in table(pinned(root, name), ARTICLE):
            if (doc := f"mrtydi/{language}/{key}") in titles:
                url = PAGE.format(language, key, revision)
                add(doc, titles[doc], url, name)
    found = by_title(
        pinned(root, RULE["drcd"]), pinned(root, RULE["redirects"])
    )
    simplify = OpenCC("t2s").convert
    for entry in json.loads(pinned(root, "drcd.json").read_bytes())["data"]:
        doc, article = (
            f"drcd/{entry['id']}",
            found.get(simplify(entry["title"])),
        )
        if doc in titles and article:
            add(doc, titles[doc], PAGE.format("zh", *article), RULE["drcd"])
    unknown = [doc for doc in titles if doc not in rows]
    for doc in unknown:
        add(doc, titles[doc], None, None)
    path = root / "wikipedia-articles.jsonl"
    write_jsonl(path, [rows[key] for key in sorted(rows)])
    print(len(rows), "texts,", len(unknown), "without a page,", sha256(path))


if __name__ == "__main__":
    main()
