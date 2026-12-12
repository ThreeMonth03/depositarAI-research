"""Create a blind B-v4 review sample and apply two independent judgments."""

from collections import Counter, defaultdict

from embedding.artifacts import sample_key
from embedding.filter_mined import filter_negatives
from reranker.sources import LICENCES

LABELS = {"relevant", "partial", "irrelevant", "ambiguous"}


def negative_summary(rows):
    passages, groups = Counter(), Counter()
    covered = 0
    for row in rows:
        kinds = [
            doc.get("negative_type", "untyped") for doc in row["negatives"]
        ]
        covered += bool(kinds)
        passages.update(kinds)
        groups.update(set(kinds))
    return {
        "groups_with_negatives": covered,
        "negative_groups_by_type": dict(sorted(groups.items())),
        "negatives_by_type": dict(sorted(passages.items())),
    }


def review_stratum(row, doc, position):
    sign = "positive" if position == 0 else "negative"
    parts = [row["source"], row["language"], sign]
    if position and (kind := doc.get("negative_type")):
        parts.append(kind)
    return "/".join(parts)


def sample(rows, per_stratum, *, public_only=False):
    by_stratum = defaultdict(list)
    for index, row in enumerate(rows):
        if public_only and row["source"] not in LICENCES:
            continue
        for position, doc in enumerate((row["document"], *row["negatives"])):
            stratum = review_stratum(row, doc, position)
            token = sample_key(f"{index}/{position}/{row['query']}").hex()
            card = {"id": token, "query": row["query"], "passage": doc["text"]}
            key = {
                "id": token,
                "row": index,
                "position": position,
                "stratum": stratum,
            }
            by_stratum[stratum].append((card, key))
    drawn = [
        pair
        for choices in by_stratum.values()
        for pair in sorted(choices, key=lambda x: x[0]["id"])[:per_stratum]
    ]
    return list(zip(*sorted(drawn, key=lambda x: x[0]["id"]), strict=True))


def decisions(file, packet_digest, expected):
    if file["packet_sha256"] != packet_digest:
        raise ValueError("review used a different packet")
    labels = file["labels"]
    if set(labels) != expected or any(
        v not in LABELS for v in labels.values()
    ):
        raise ValueError("review must label every requested card")
    return labels


def adjudicate(key, packet_digest, first, second, arbitration):
    ids = {item["id"] for item in key}
    left = decisions(first, packet_digest, ids)
    right = decisions(second, packet_digest, ids)
    if not first["reviewer"] or not second["reviewer"]:
        raise ValueError("reviewer identity required")
    if first["reviewer"] == second["reviewer"]:
        raise ValueError("two independent reviews required")
    split = {k for k in ids if left[k] != right[k]}
    agreed = {k: left[k] for k in ids - split}
    agreed.update(decisions(arbitration, packet_digest, split))
    return agreed, len(split)


def prune(rows, key, labels):
    blocked = defaultdict(set)
    failed_strata = set()
    for item in key:
        position = item["position"]
        allowed = {"irrelevant", "partial"} if position else {"relevant"}
        if labels[item["id"]] not in allowed:
            blocked[item["row"]].add(position)
            if position:
                failed_strata.add(item["stratum"])
    for index, row in enumerate(rows):
        if 0 in blocked[index]:
            continue
        negatives = [
            doc
            for position, doc in enumerate(row["negatives"], 1)
            if review_stratum(row, doc, position) not in failed_strata
            and position not in blocked[index]
        ]
        yield filter_negatives({**row, "negatives": negatives})
