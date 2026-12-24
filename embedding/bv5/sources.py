"""Read each public source into the same few fields.

A record has id, name (its short name on the portal), title, notes, tags,
publisher, license and files. A file has name, format and description. No
other field is copied.
"""

import bz2
import csv
import json
import re
from collections import defaultdict

# Licences of the files behind a record. A record with another one, or with
# none, is neither used nor published.
OPEN_LICENSE = re.compile(
    r"第1版|cc-by(?:-4\.0)?\s*$|gjstu|政府標準利用規約|pdl-1\.0|CC-?0", re.I
)
US_LICENSE = re.compile(r"licensed under (U\.S\. Government Work|CC0|PDDL)")


def record(
    key, title, notes, publisher, license_, tags=(), files=(), name=None
):
    return {
        "id": str(key),
        "name": name or str(key),
        "title": title or "",
        "notes": notes or "",
        "publisher": publisher or "",
        "license": license_ or "",
        "tags": [tag for tag in tags if tag and tag.strip()],
        "files": [
            {"name": name or "", "format": kind or "", "description": text}
            for name, kind, text in files
        ],
    }


def taiwan(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            columns = row["主要欄位說明"].replace(";", " ")
            kinds = sorted(set(row["檔案格式"].split(";")))
            yield record(
                row["資料集識別碼"],
                row["資料集名稱"],
                row["資料集描述"],
                row["提供機關"],
                row["授權方式"],
                [row["服務分類"]],
                [
                    ("", kind, "" if index else columns)
                    for index, kind in enumerate(kinds)
                ],
            )


def ckan(path):
    for row in json.loads(path.read_bytes())["result"]["results"]:
        files = row["resources"]
        yield record(
            row["id"],
            row["title"],
            row["notes"],
            (row.get("organization") or {}).get("title"),
            row.get("license_title")
            or " ".join(sorted({file["license_id"] for file in files})),
            [tag["display_name"] for tag in row.get("tags", ())],
            [
                (file["name"], file["format"], file["description"] or "")
                for file in files
            ],
            row["name"],
        )


def datacite(path):
    for item in json.loads(path.read_bytes())["data"]:
        row = item["attributes"]
        abstracts = [
            text["description"]
            for text in row["descriptions"]
            if text.get("description")
            and text.get("descriptionType") == "Abstract"
        ]
        yield record(
            row["doi"],
            row["titles"][0]["title"] if row["titles"] else "",
            "\n".join(abstracts),
            row["publisher"],
            "CC0-1.0",
            [subject.get("subject") for subject in row["subjects"]],
            [("", kind, "") for kind in row["formats"]],
        )


def lines(path):
    with bz2.open(path, "rt", encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def datagov(path, licensed=True):
    """Data.gov as frozen in the English NTCIR collection.

    With `licensed`, only records whose text may be published again.
    """
    for row in lines(path):
        license_ = US_LICENSE.search(row["attribution"] or "")
        if license_ or not licensed:
            fields = row["data_fields"]
            yield record(
                row["id"],
                row["title"],
                row["description"],
                fields.get("Publisher") or fields.get("Harvest Source Title"),
                license_[1] if license_ else "",
                fields["tags"],
                [("", file["data_format"], "") for file in row["data"]],
            )


def estat(path, wanted):
    """The wanted e-Stat tables of the Japanese NTCIR collection."""
    for row in lines(path):
        if row["id"] in wanted:
            fields = row["data_fields"]
            yield record(
                row["id"],
                row["title"],
                fields.get("調査の概要") or row["description"],
                fields["担当機関"],
                "e-Stat",
                [fields.get("政府統計名")],
                [("", file["data_format"], "") for file in row["data"]],
            )


def topics(root, language, split):
    """NTCIR-16 topics with the graded records: {topic: [(id, grade)]}."""
    prefix = f"ntcir-{language}-{split}-"
    names = dict(
        line.split("\t", 1)
        for line in (root / f"{prefix}topics.tsv").read_text().splitlines()
    )
    graded = defaultdict(list)
    for line in (root / f"{prefix}qrels.txt").read_text().splitlines():
        topic, key, grade = line.split()
        graded[topic].append((key, int(grade.removeprefix("L"))))
    return {names[topic]: rows for topic, rows in graded.items()}


ADAPTERS = {
    "taiwan": taiwan,
    "egov": ckan,
    "overheid": ckan,
    "datacite": datacite,
}
