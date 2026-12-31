"""Write finished turns for other people, and the credits beside them.

python -m reader.turns.public FOLDER NEW TURNS... --close CLOSE...
    [--without RECORD...]

FOLDER has pool.jsonl and subjects.jsonl of reader.turns.make. Turns whose
names are in a list of near.py stay out, and so do all turns with words of a
record that --without names. NEW gets the others, in files with the same
names, and records.txt: the title, publisher, licence and address of each
public record whose words stand in the turns. The licence of the Taiwanese
portal asks for this list. `credits` of a turn has the numbers of its records
there. These are the records that the turn was made of, those of the titles
on the page, and those of the other publishers that it names. A title may
belong to several records, and then all of them are named.
"""

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

from reader.turns.files import ADDRESS, digest, save
from reader.turns.server import rows

ADDRESSES = {
    "taiwan": "https://data.gov.tw/dataset/{}",
    "datacite": "https://doi.org/{}",
}
PLACES = {"datagov": "Data.gov, in the collection of NTCIR Data Search"}
UNNAMED = "not named in the record"
LICENCES = {
    "政府資料開放授權條款-第1版": (
        "Open Government Data License, version 1.0 (Taiwan)"
    ),
    "公眾領域貢獻宣告(CC0)": "CC0 1.0",
    "CC0-1.0": "CC0 1.0",
    "CC0": "CC0 1.0",
}


class Records:
    """The public records, by their number and by their title on a page.

    :param made: the records with a subject, and with the publisher that the
        turns name for each. It may come from another record.
    """

    def __init__(self, pool, turns, made=()):
        self.known = {one["id"]: one for one in pool}
        self.made = {one["record"]: one for one in made}
        titles = {title for turn in turns for title in self.titles(turn)}
        self.titled = {}
        for one in pool:
            if one["title"].strip() in titles:
                self._add(one["title"].strip(), one)
        # The site cuts a long title, so its beginning has to do.
        for title in titles - self.titled.keys():
            for one in pool:
                if one["title"].strip().startswith(title):
                    self._add(title, one)

    def _add(self, title, one):
        self.titled.setdefault(title, set()).add(one["id"])

    @staticmethod
    def titles(turn):
        """Return the titles on the page of a turn."""
        return json.loads(turn["user"])["shown"].values()

    def of(self, turn):
        """Return the numbers of all records whose words a turn may have.

        :raises KeyError: if a record or a title isn't in the pool.
        """
        found = {self.known[number]["id"] for number in turn["records"]}
        texts = {name: turn[name] for name in turn.keys() - {"system"}}
        text = json.dumps(texts, ensure_ascii=False)
        for one in map(self.made.get, turn["records"]):
            if one and one["publisher"] in text:
                found.add(self.known[one["named_in"]]["id"])
        return found.union(*(self.titled[t] for t in self.titles(turn)))

    def credit(self, number):
        """Return the title, publisher, licence and place of a record."""
        one = self.known[number]
        source, _, rest = number.partition("/")
        place = ADDRESSES.get(source, "").format(rest)
        licence = one["license"]
        return {
            "title": ADDRESS.sub("", one["title"]),
            "publisher": ADDRESS.sub("", one["publisher"] or UNNAMED),
            "licence": LICENCES.get(licence, licence),
            "place": place or f"{PLACES[source]}: {rest}",
        }


def public(turns, records):
    """Return the turns with the numbers of their credits, and the credits.

    :raises ValueError: if a turn has an e-mail address.
    """
    for turn in turns:
        if ADDRESS.search(json.dumps(turn, ensure_ascii=False)):
            raise ValueError(f"{turn['name']} has an e-mail address")
    of_turns = [records.of(turn) for turn in turns]
    order = sorted(set().union(*of_turns))
    number = {one: n for n, one in enumerate(order, 1)}
    kept = [
        turn | {"credits": sorted(number[one] for one in found)}
        for turn, found in zip(turns, of_turns, strict=True)
    ]
    return kept, [records.credit(one) for one in order]


def credit_list(found, turns):
    """Write the credits as a text for people."""
    licences = Counter(one["licence"] for one in found).most_common()
    lines = [
        "Public records whose words stand in the turns of the question reader",
        "",
        f"The {turns} turns use words from these {len(found):,} records:",
        "titles, names of publishers, and subjects from a title or from a",
        "description. The files of the datasets were not used. Title and",
        "publisher are written as in the record.",
        "The publisher of a DataCite record is the prefix of its DOI.",
        "A record of Data.gov has the `id` that it has in the English",
        "collection of NTCIR Data Search, data_search_e_collection.jsonl.bz2:",
        "https://huggingface.co/datasets/mpkato/ntcir_data_search",
        "",
        "Records for each licence:",
        *(f"- {licence}: {many:,}" for licence, many in licences),
    ]
    for n, one in enumerate(found, 1):
        lines += [
            "",
            f"{n}. {one['title']}",
            f"   Publisher: {one['publisher']}",
            f"   Licence: {one['licence']}",
            f"   {one['place']}",
        ]
    return "\n".join(lines) + "\n"


def main():
    """Write the files, and print the numbers for the data card."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("turns", type=Path, nargs="+")
    parser.add_argument("--close", type=Path, nargs="+", required=True)
    parser.add_argument("--without", nargs="+", default=[], metavar="RECORD")
    given = parser.parse_args()
    close = {
        name for path in given.close for name in json.loads(path.read_text())
    }
    files = {
        path.name: [turn for turn in rows(path) if turn["name"] not in close]
        for path in given.turns
    }
    pool, subjects = (
        rows(given.folder / f"{name}.jsonl") for name in ("pool", "subjects")
    )
    records = Records(pool, itertools.chain(*files.values()), subjects)
    for number in given.without:
        if number not in records.known:
            parser.error(f"no record {number}")
    files = {
        name: [t for t in turns if records.of(t).isdisjoint(given.without)]
        for name, turns in files.items()
    }
    kept = [turn for turns in files.values() for turn in turns]
    made, found = public(kept, records)
    given.new.mkdir()
    left = iter(made)
    for name, turns in files.items():
        save(given.new / name, itertools.islice(left, len(turns)))
        print(name, f"{len(turns)} turns,", digest(given.new / name))
    text = credit_list(found, len(kept))
    (given.new / "records.txt").write_text(text, encoding="utf-8")
    many = f"{len(found)} records,"
    print("records.txt", many, digest(given.new / "records.txt"))


if __name__ == "__main__":
    main()
