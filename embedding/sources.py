"""Project public upstream fields into Arm B positives."""

import bz2
import csv
import json
import re
from collections import defaultdict
from collections.abc import Callable, Iterable
from typing import Any

from embedding.artifacts import jsonl, sample_key
from embedding.catalog import clean, normalized

MINOR = ("tl", "nl", "vi", "ms", "de", "es", "fr")
DOC_ID = re.compile(r'"id"\s*:\s*"([a-z0-9-]+)"')

WIKI = {
    "english": "en",
    "japanese": "ja",
    "indonesian": "id",
    "korean": "ko",
    "thai": "th",
    "russian": "ru",
}
US_LICENSES = {
    "creativecommons.org/publicdomain/zero/1.0",
    "www.usa.gov/government-works",
    "www.usa.gov/government-copyright",
    "www.usa.gov/publicdomain/label/1.0",
    "www.opendefinition.org/licenses/cc-zero",
}
TRIBES = {
    "阿美族": "ami",
    "泰雅族": "tay",
    "排灣族": "pwn",
    "布農族": "bnn",
    "太魯閣族": "trv",
    "賽夏族": "xsy",
    "魯凱族": "dru",
    "賽德克族": "sdq",
    "卑南族": "pyu",
    "鄒族": "tsu",
    "撒奇萊雅族": "szy",
    "雅美族": "tao",
    "拉阿魯哇族": "sxr",
    "噶瑪蘭族": "ckv",
    "邵族": "ssf",
    "卡那卡那富族": "xnb",
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def licensed_usa(url):
    url = url or ""
    if url.startswith(("https://", "http://")):
        url = url.split("://", 1)[1]
    return url.rstrip("/") in US_LICENSES


def row(lang, query, key, title, text, credit="", family=None, known=()):
    """Return one training row. Every builder and the trainer use this form.

    Documents of the same family count as one target. `known` lists all
    documents that are or may be relevant to the query.
    """
    return {
        "language": lang,
        "query": clean(query),
        "document": {
            "id": str(key),
            "family": str(family or key),
            "title": clean(title),
            "text": clean(text)[:1400],
            "attribution": clean(credit),
        },
        "negatives": [],
        "known": sorted({str(key), *map(str, known)}),
    }


def field_text(value):
    if isinstance(value, str):
        return clean(value)
    return clean(json.dumps(value, ensure_ascii=False))


def values(items):
    if isinstance(items, str):
        return clean(items)
    return " | ".join(dict.fromkeys(clean(item) for item in items if item))


def portal(
    lang,
    key,
    title,
    description,
    publisher,
    *,
    tags=(),
    category="",
    temporal="",
    spatial="",
    formats=(),
):
    # Keep the discovery fields indexed by the product, including the title.
    title, publisher, category = map(clean, (title, publisher, category))
    tags = list(
        dict.fromkeys(tag for tag in map(clean, tags) if normalized(tag))
    )
    qualifier = category or publisher
    facets = {
        "publisher": publisher,
        "temporal": values(temporal),
        "spatial": values(spatial),
    }
    text = "\n".join(
        f"{name}: {value}"
        for name, value in {
            "title": title,
            "keywords": values(tags),
            "category": category,
            **facets,
            "formats": values(formats),
            "description": clean(description),
        }.items()
        if value
    )
    for kind, query in (
        ("title", title),
        ("tags", values([*tags[:3], qualifier]) if tags and qualifier else ""),
    ):
        item = row(lang, query, key, title, "", publisher)
        item["document"].update(
            text=text, facets=facets, description=clean(description)
        )
        yield dict(item, query_kind=kind)


def taiwan(paths):
    for r in table(paths[0]):
        if r["授權方式"] == "政府資料開放授權條款-第1版":
            # This export has field descriptors and no dedicated tags column.
            terms = re.split(r"[、,，;；]", r["主要欄位說明"])
            yield from portal(
                "zh-Hant",
                r["資料集識別碼"],
                r["資料集名稱"],
                r["資料集描述"],
                r["提供機關"],
                tags=terms,
                category=r["服務分類"],
                formats=r["檔案格式"],
            )


def usa(paths):
    for path in paths:
        for r in load(path)["results"]:
            dcat = r["dcat"] or {}
            if r["access_level"] == "public" and licensed_usa(
                dcat.get("license")
            ):
                yield from portal(
                    "en",
                    r["identifier"],
                    r["title"],
                    r["description"],
                    r["publisher"],
                    tags=r["keyword"] or (),
                    category=values(r["theme"] or ()),
                    temporal=dcat.get("temporal") or "",
                    spatial=dcat.get("spatial") or "",
                    formats=[
                        d.get("format") or d.get("mediaType")
                        for d in dcat.get("distribution") or ()
                    ],
                )


def japan(paths):
    for path in paths:
        for r in load(path)["result"]["results"]:
            org = r["organization"]["title"]
            if not org.endswith(("省", "庁", "委員会", "内閣府")):
                continue
            if r.get("license_id") or r["state"] != "active" or r["private"]:
                continue
            yield from portal(
                "ja",
                r["id"],
                r["title"],
                r["notes"],
                r.get("publisher") or org,
                tags=[t["display_name"] for t in r["tags"]],
                category=values(g["title"] for g in r["groups"]),
                temporal=r.get("temporal") or "",
                spatial=r.get("spatial") or r.get("local_government") or "",
                formats=[d.get("format") for d in r["resources"]],
            )


def european_text(r, lang, detect):
    declared = {entry["id"] for entry in (r.get("language") or ())}
    if lang not in declared:
        return None
    native = r["translation_meta"]["details"].get(lang, {})
    if native.get("machine_translated") is not False:
        return None
    title, body = (clean(r[k].get(lang)) for k in ("title", "description"))
    if not title or detect(f"{title} {body}".strip()) != lang:
        return None
    if body and detect(body) != lang:
        return None
    if len(title.split()) >= 5 and detect(title) != lang:
        return None
    return title, body


def eu(paths):
    from langdetect import DetectorFactory, detect_langs
    from langdetect.lang_detect_exception import LangDetectException

    DetectorFactory.seed = 0

    def detect(value):
        try:
            top = detect_langs(value)[0]
            return top.lang if top.prob >= 0.80 else None
        except LangDetectException:
            return None

    for path in paths:
        lang = path.stem.split("-")[-1]
        for r in load(path)["result"]["results"]:
            text = european_text(r, lang, detect)
            if text is None:
                continue
            publisher = r.get("publisher") or {}
            yield from portal(
                lang,
                r["id"],
                *text,
                publisher.get("name")
                or publisher.get("resource", "").rsplit("/", 1)[-1],
                tags=[
                    k["label"]
                    for k in r.get("keywords", ())
                    if k.get("language") == lang
                ],
                category=values(
                    (
                        (k.get("label") or {}).get(lang)
                        if isinstance(k.get("label"), dict)
                        else k.get("label")
                    )
                    or k.get("resource", "").rsplit("/", 1)[-1]
                    for k in r.get("categories", ())
                ),
                temporal=values(
                    json.dumps(k, ensure_ascii=False, sort_keys=True)
                    for k in r.get("temporal", ())
                ),
                spatial=values(
                    json.dumps(k, ensure_ascii=False, sort_keys=True)
                    for k in r.get("spatial", ())
                ),
                formats=[
                    (d.get("format") or {}).get("label")
                    for d in r.get("distributions", ())
                ],
            )


def malaysia(paths):
    for r in table(paths[0]):
        body = " | ".join(filter(None, (r["title_en"], r["subcategory_en"])))
        yield row(
            "ms", r["title_bm"], r["id"], r["title_en"], body, r["source"]
        )


def mrtydi(paths):
    for path in paths:
        lang = WIKI[path.name.removeprefix("mrtydi-").split(".")[0]]
        for r in jsonl(path):
            positives = r["positive_passages"]
            for doc in positives[:1]:
                yield row(
                    lang,
                    r["query"],
                    doc["docid"],
                    doc["title"],
                    doc["text"],
                    family=doc["title"],
                    known=[p["docid"] for p in positives],
                )


def drcd(paths):
    for article in load(paths[0])["data"]:
        title = article["title"]
        for p in article["paragraphs"]:
            for q in p["qas"]:
                if any(a["text"] in p["context"][:1400] for a in q["answers"]):
                    yield row(
                        "zh-Hant",
                        q["question"],
                        p["id"],
                        title,
                        p["context"],
                        family=title,
                    )


def jqara(paths):
    from pyarrow.parquet import ParquetFile

    for path in paths:
        yield from jqara_rows(ParquetFile(path).read().to_pylist())


def ntcir(paths):
    for code, lang in (("e", "en"), ("j", "ja")):
        collection, qrels, topics = sorted(
            p for p in paths if p.name.startswith(f"ntcir-{code}-")
        )
        queries = dict(
            line.split("\t", 1) for line in topics.read_text().splitlines()
        )
        relevant = defaultdict(list)
        for line in qrels.read_text().splitlines():
            query, doc, grade = line.split()
            if grade != "L0":
                relevant[query].append((doc, grade))
        needed = {doc for pairs in relevant.values() for doc, _ in pairs}
        with bz2.open(collection, "rt", encoding="utf-8") as stream:
            docs = {}
            for line in stream:
                match = DOC_ID.search(str(line))
                if match and match[1] in needed:
                    docs[match[1]] = json.loads(line)
        yield from ntcir_rows(lang, queries, relevant, docs)


def wikidata_labels(paths):
    """Read structured labels from the versioned Wikidata entity snapshots."""
    for path in paths:
        for key, item in load(path)["entities"].items():
            yield (
                key,
                {k: v["value"] for k, v in item.get("labels", {}).items()},
            )


def wikidata(paths):
    for key, labels in wikidata_labels(paths):
        zh = labels.get("zh-tw") or labels.get("zh-hant")
        for lang, query, document in (
            ("en", labels.get("en"), zh),
            ("ja", labels.get("ja"), zh),
            ("zh-Hant", zh, labels.get("en")),
            ("zh-Hant", zh, labels.get("ja")),
            *((lang, labels.get(lang), labels.get("en")) for lang in MINOR),
        ):
            if query and document:
                yield row(lang, query, key, "", document)


def itaigi(paths):
    for r in table(paths[0]):
        target = r["HoaBun"].strip()
        query = r["KipUnicode"].strip()
        if target and query and not re.search(r"[;,、/]", target + query):
            yield row(
                "nan-TW", query, r["DictWordID"], "", target, family=target
            )


def indigenous(paths):
    data = load(paths[0])[0]["result"]["records"]
    for r in data:
        tribe = re.split(r"[(（、]", r["族名"])[0].strip()
        query = r["族語名稱"].strip()
        title = r["部落名稱"].strip()
        if tribe in TRIBES and query and title and query != title:
            yield row(
                TRIBES[tribe],
                query,
                r["Seq"],
                "",
                f"{title} {r['所在地']}{r['鄉鎮市區']}",
                family=title,
            )


ADAPTERS: dict[str, Callable[..., Iterable[dict[str, Any] | None]]] = {
    f.__name__: f
    for f in (
        taiwan,
        usa,
        japan,
        eu,
        malaysia,
        ntcir,
        drcd,
        mrtydi,
        jqara,
        wikidata,
        itaigi,
        indigenous,
    )
}


def select(source, files, quotas):
    groups = defaultdict(dict)
    for item in ADAPTERS[source](files):
        if item is None or not valid(item):
            continue
        lang = item["language"] if source != "indigenous" else "indigenous"
        doc = item["document"]
        key = normalized(item["query"]), normalized(doc["text"])
        item.update(source=source, quota_language=lang)
        groups[lang].setdefault(key, item)
    for lang, quota in quotas.items():
        pairs = groups[lang]
        for key in sorted(pairs, key=lambda k: sample_key(str(k)))[:quota]:
            yield pairs[key]


def valid(item):
    query = normalized(item["query"])
    body = normalized(item["document"]["text"])
    if not 1 < len(query) <= 250 or not body or query == body:
        return False
    return "\ufffd" not in item["query"] + item["document"]["text"]


def jqara_rows(rows):
    relevant = defaultdict(list)
    for r in rows:
        if r["label"] == 1:
            relevant[r["q_id"]].append(r)
    for judged in relevant.values():
        for r in judged:
            if any(answer in r["text"] for answer in r["answers"]):
                yield row(
                    "ja",
                    r["question"],
                    r["passage_row_id"],
                    r["title"],
                    r["text"],
                    family=r["title"],
                    known=[p["passage_row_id"] for p in judged],
                )


def ntcir_rows(lang, queries, relevant, docs):
    for query, pairs in relevant.items():
        for key, grade in pairs:
            doc = docs.get(key)
            if not doc or grade != "L2" or not ntcir_licensed(doc, lang):
                continue
            metadata = "\n".join(
                f"{name}: {field_text(value)}"
                for name, value in doc["data_fields"].items()
            )
            item = row(
                lang,
                queries[query],
                key,
                doc["title"],
                "",
                doc["attribution"],
                known=[p for p, _ in pairs],
            )
            resources = values(
                json.dumps(d, ensure_ascii=False) for d in doc["data"]
            )
            item["document"]["text"] = "\n".join(
                (
                    clean(doc["title"]),
                    clean(doc["description"]),
                    metadata,
                    f"resources: {resources}",
                )
            )
            yield item
            break


def ntcir_licensed(doc, lang):
    fields = doc.get("data_fields", {})
    licence = fields.get("License") or fields.get("Licence")
    return lang == "en" and isinstance(licence, str) and licensed_usa(licence)
