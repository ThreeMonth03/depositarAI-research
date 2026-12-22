"""Fetch article names in two languages, with the lead of the Chinese article.

Wikipedia links the articles about one subject in several languages. The
English or Japanese name becomes a query, and the lead of the Chinese article
in its Taiwan variant becomes the document. People wrote both. Wikidata
(https://www.wikidata.org, CC0) and the categories of the English Wikipedia
select the subjects.
"""

import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request

from embedding.bv5.sampling import key

SUBJECTS = """
SELECT ?item ?zh ?en ?ja WHERE {
  VALUES ?class { %s }
  ?item wdt:P31 ?class. %s
  ?page schema:about ?item; schema:name ?zh;
        schema:isPartOf <https://zh.wikipedia.org/>.
  OPTIONAL { ?e schema:about ?item; schema:name ?en;
                schema:isPartOf <https://en.wikipedia.org/>. }
  OPTIONAL { ?j schema:about ?item; schema:name ?ja;
                schema:isPartOf <https://ja.wikipedia.org/>. }
  FILTER(BOUND(?en) || BOUND(?ja))
}"""
IN_TAIWAN = "?item wdt:P17 wd:Q865."


class Client:
    """Ask slowly, wait if told to, and store each answer."""

    def __init__(self, agent, store):
        self.agent = agent
        self.store = store
        store.mkdir(mode=0o700, parents=True, exist_ok=True)

    def get(self, url, **parameters):
        query = urllib.parse.urlencode({"format": "json", **parameters})
        name = hashlib.sha256(f"{url}?{query}".encode()).hexdigest()[:24]
        path = self.store / f"{name}.json"
        if not path.exists():
            path.write_bytes(self.ask(f"{url}?{query}"))
        return json.loads(path.read_bytes())

    def ask(self, url):
        request = urllib.request.Request(
            url, headers={"User-Agent": self.agent}
        )
        for attempt in range(8):
            time.sleep(12)
            try:
                with urllib.request.urlopen(request, timeout=90) as response:
                    return response.read()
            except urllib.error.HTTPError as error:
                if error.code not in (429, 500, 502, 503):
                    raise
                told = int(error.headers.get("Retry-After") or 0)
                time.sleep(max(told, 15 * attempt))
        raise RuntimeError(f"no answer from {url[:60]}")


def wiki(client, language, **parameters):
    """Return the pages of a query, with all continued parts merged."""
    pages, more = {}, {}
    while more is not None:
        found = client.get(
            f"https://{language}.wikipedia.org/w/api.php",
            action="query",
            formatversion=2,
            **parameters,
            **more,
        )
        for page in found.get("query", {}).get("pages", []):
            links = pages.get(page["title"], {}).get("langlinks", [])
            page["langlinks"] = links + page.get("langlinks", [])
            pages[page["title"]] = page
        more = found.get("continue")
    return pages.values()


def from_wikidata(client, classes, where):
    names = " ".join(f"wd:{name}" for name in classes)
    found = client.get(
        "https://query.wikidata.org/sparql",
        query=SUBJECTS % (names, where),
    )
    for row in found["results"]["bindings"]:
        yield {name: value["value"] for name, value in row.items()}


def from_category(client, category):
    for page in wiki(
        client,
        "en",
        generator="categorymembers",
        gcmtitle=f"Category:{category}",
        gcmnamespace=0,
        gcmlimit=500,
        prop="langlinks",
        lllang="zh",
        lllimit=500,
    ):
        links = page["langlinks"]
        if links and not page["title"].startswith("List of"):
            yield {"zh": links[0]["title"], "en": page["title"]}


def names(client, topics):
    """Return the sampled subjects of each topic with their Chinese lead."""
    chosen = {}
    for topic, rule in topics.items():
        found = []
        if "classes" in rule:
            where = IN_TAIWAN if rule["taiwan"] else ""
            found += from_wikidata(client, rule["classes"], where)
        for category in rule.get("categories", []):
            found += from_category(client, category)
        subjects = {
            row["zh"]: {**row, "topic": topic}
            for row in found
            if row["zh"] not in chosen
        }
        order = sorted(subjects, key=lambda name: key("names", name))
        chosen |= {name: subjects[name] for name in order[: rule["fetch"]]}
    titles = sorted(chosen)
    for start in range(0, len(titles), 20):
        for page in wiki(
            client,
            "zh",
            titles="|".join(titles[start : start + 20]),
            prop="extracts|info",
            inprop="varianttitles",
            exintro=1,
            explaintext=1,
            exlimit=20,
            variant="zh-tw",
        ):
            if page.get("extract") and page["title"] in chosen:
                row = chosen[page["title"]]
                yield {
                    "id": str(page["pageid"]),
                    "revision": page["lastrevid"],
                    "topic": row["topic"],
                    "title": page["varianttitles"]["zh-tw"],
                    "text": page["extract"],
                    "en": row.get("en"),
                    "ja": row.get("ja"),
                }
