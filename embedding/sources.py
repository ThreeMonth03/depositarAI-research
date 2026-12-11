"""Project public upstream fields into Arm B positives."""

import bz2
import csv
import gzip
import itertools
import json
import re
import zipfile
from collections import defaultdict

from embedding.artifacts import jsonl, sample_key
from embedding.catalog import clean, normalized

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
    return url and url.split("://")[-1].rstrip("/") in US_LICENSES


def row(lang, query, key, title, text, credit="", entity=None, excluded=()):
    return {
        "language": lang,
        "query": clean(query),
        "document": {
            "id": str(key),
            "entity": str(entity or key),
            "title": clean(title),
            "text": clean(text)[:1400],
            "attribution": clean(credit),
        },
        "excluded": sorted(set(excluded)),
    }


def portal(lang, key, title, description, credit):
    # Remove a duplicate title or heading before pairing it to the body.
    body = clean(description)
    heading = clean(title)
    if body.startswith(heading):
        body = body[len(heading) :].lstrip(" :：-—。")
    if len(normalized(body)) >= 20:
        return row(lang, heading, key, heading, body, credit)
    return None


def taiwan(paths):
    for r in table(paths[0]):
        if r["授權方式"] == "政府資料開放授權條款-第1版":
            yield portal(
                "zh-Hant",
                r["資料集識別碼"],
                r["資料集名稱"],
                r["資料集描述"],
                r["提供機關"],
            )


def usa(paths):
    for path in paths:
        for r in load(path)["results"]:
            if r["access_level"] == "public" and licensed_usa(
                (r["dcat"] or {}).get("license")
            ):
                yield portal(
                    "en",
                    r["identifier"],
                    r["title"],
                    r["description"],
                    r["publisher"] or "",
                )


def japan(paths):
    for path in paths:
        for r in load(path)["result"]["results"]:
            org = r["organization"]["title"]
            if not org.endswith(("省", "庁", "委員会", "内閣府")):
                continue
            if r.get("license_id") or r["state"] != "active" or r["private"]:
                continue
            yield portal("ja", r["id"], r["title"], r["notes"], org)


def eu(paths):
    for path in paths:
        lang = path.stem.split("-")[-1]
        for r in load(path)["result"]["results"]:
            native = r["translation_meta"]["details"].get(lang, {})
            if native.get("machine_translated") is not False:
                continue
            publisher = r.get("publisher") or {}
            yield portal(
                lang,
                r["id"],
                r["title"].get(lang),
                r["description"].get(lang),
                publisher.get("name") or r["catalog"]["id"],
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
                    entity=doc["title"],
                    excluded=[p["docid"] for p in positives],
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
                        entity=title,
                    )


def jqara(paths):
    from pyarrow.parquet import ParquetFile

    for path in paths:
        yield from jqara_rows(ParquetFile(path).read().to_pylist())


def xor(paths):
    member = "xorqa_reading_comprehension_format/gp_squad_train_data.json"
    with zipfile.ZipFile(paths[0]) as archive:
        articles = json.loads(archive.read(member))["data"]
    for article in articles:
        title = (
            article["title"].removeprefix("title:").split("_parentSection:")[0]
        )
        for p in article["paragraphs"]:
            for q in p["qas"]:
                if q["split"] == "train" and q["lang"] == "ja":
                    yield row(
                        "ja",
                        q["question"],
                        q["id"],
                        title,
                        p["context"],
                        entity=title,
                    )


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
                match = DOC_ID.search(line)
                if match and match[1] in needed:
                    docs[match[1]] = json.loads(line)
        yield from ntcir_rows(lang, queries, relevant, docs)


def clir(paths):
    topics = defaultdict(list)
    for path in (p for p in paths if p.name.endswith(".jsonl.gz")):
        lang = path.name[5:].split(".")[0]
        if lang == "zh":
            lang = "zh-Hans"
        for r in jsonl(path):
            positive = [doc for doc, grade in r["tgt_results"] if grade >= 5]
            related = [doc for doc, grade in r["tgt_results"] if grade > 0]
            if positive:
                topics[lang].append((r["src_query"], positive, related))
    wanted = {
        doc for rows in topics.values() for _, ids, _ in rows for doc in ids
    }
    corpus = next(p for p in paths if p.name.endswith(".tsv.gz"))
    with gzip.open(corpus, "rt", encoding="utf-8") as stream:
        documents = {
            key: txt
            for key, txt in (line.split("\t", 1) for line in stream)
            if key in wanted
        }
    for lang, entries in topics.items():
        for query, positives, related in entries:
            for key in (k for k in positives if k in documents):
                yield row(
                    lang, query, key, "", documents[key], excluded=related
                )
                break


def wikidata(paths):
    for path in paths:
        for key, item in load(path)["entities"].items():
            labels = {k: v["value"] for k, v in item.get("labels", {}).items()}
            zh = labels.get("zh-tw") or labels.get("zh-hant")
            for lang, query, document in (
                ("en", labels.get("en"), zh),
                ("ja", labels.get("ja"), zh),
                ("zh-Hant", zh, labels.get("en")),
                ("zh-Hant", zh, labels.get("ja")),
            ):
                if query and document:
                    yield row(lang, query, key, "", document)


def itaigi(paths):
    for r in table(paths[0]):
        target = r["HoaBun"].strip()
        query = r["KipUnicode"].strip()
        if target and query and not re.search(r"[;,、/]", target + query):
            yield row(
                "nan-TW", query, r["DictWordID"], "", target, entity=target
            )


def hakka(paths):
    for index, r in enumerate(table(paths[0])):
        title = clean(r["Title"])
        text = clean(r["Content"])
        if 4 <= len(title) <= 60 and title in text[:360]:
            yield row(
                "hak-TW", title, index, "", text, r["Accent"], entity=title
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
                entity=title,
            )


ADAPTERS = {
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
        clir,
        xor,
        wikidata,
        itaigi,
        hakka,
        indigenous,
    )
}


def select(source, files, quotas):
    groups = defaultdict(dict)
    for item in ADAPTERS[source](files):
        if item is None or not valid(item, source):
            continue
        lang = item["language"] if source != "indigenous" else "indigenous"
        doc = item["document"]
        key = normalized(item["query"]), normalized(doc["text"])
        item.update(source=source, quota_language=lang)
        groups[lang].setdefault(key, item)
    for lang, quota in quotas.items():
        pairs = groups[lang]
        yield from (
            pairs[key]
            for key in itertools.islice(
                sorted(pairs, key=lambda k: sample_key(str(k))),
                int(quota * 1.4),
            )
        )


def valid(item, source):
    query = normalized(item["query"])
    body = normalized(item["document"]["text"])
    if not 1 < len(query) <= 250 or not body or query == body:
        return False
    if source == "clir" and item["language"] == "zh-Hans":
        # Require script-discriminating characters, not absence of Hant.
        return bool(
            set(query) & set("学国体区场会东发岛对广庆开术条气门风镇县")
        )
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
                    entity=r["title"],
                    excluded=[p["passage_row_id"] for p in judged],
                )


def ntcir_rows(lang, queries, relevant, docs):
    for query, pairs in relevant.items():
        for key, grade in pairs:
            doc = docs.get(key)
            if not doc or grade != "L2" or not ntcir_licensed(doc, lang):
                continue
            body = doc["description"] or " ".join(doc["data_fields"])
            yield row(
                lang,
                queries[query],
                key,
                doc["title"],
                body,
                excluded=[p for p, _ in pairs],
            )
            break


def ntcir_licensed(doc, lang):
    credit = doc["attribution"]
    if lang == "ja":
        return "www.e-stat.go.jp/" in credit
    return any(host in credit for host in US_LICENSES)
