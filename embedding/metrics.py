"""Compute the #688 vector metrics on an aligned set of #499 dev turns."""

import math
import random
import re

METRICS = ("anchor_at_10", "ndcg_at_10", "recall_at_20", "recall_at_50")
LANGUAGE_TAGS = {"zh": "zho", "en": "eng", "ja": "jpn"}
CROSS_LANGUAGES = {
    "zh": ("en", "ja"),
    "en": ("zh",),
    "ja": ("zh",),
}


def rank(corpus, offsets, docs, queries, query_vectors):
    """Rank by #688's best-chunk cosine with stable UUID ties."""
    import numpy as np

    ids = [dataset["id"] for dataset in corpus["datasets"]]
    if ids != sorted(set(ids)):
        raise ValueError("catalog UUIDs must be sorted and unique")
    counts = np.asarray([len(indices) for indices in offsets])
    boundaries = np.r_[0, counts.cumsum()[:-1]]
    flatten = np.asarray([index for indices in offsets for index in indices])
    dataset_scores = np.maximum.reduceat(
        (docs @ query_vectors.T)[flatten], boundaries, axis=0
    )
    return {
        query["key"]: [
            ids[j]
            for j in np.argsort(-dataset_scores[:, i], kind="stable")[:50]
        ]
        for i, query in enumerate(queries)
    }


def query_language(text):
    kana = re.search(r"[\u3041-\u30fe]", text)
    han = re.search(r"[\u3400-\u9fff\U00020000-\U0002fa1f]", text)
    latin = re.findall(r"[A-Za-z]{2,}", text)
    if kana:
        return "ja"
    if han:
        return "zh-mixed" if len(latin) >= 2 else "zh"
    if latin:
        return "en-latin"
    return "other"


def language_directions(query, catalog):
    """Identify explicit zh/en/ja language mismatches at the frozen anchors."""
    language = query_language(query["text"])
    source = language.split("-")[0]
    if (
        language == "zh-mixed"
        or source not in CROSS_LANGUAGES
        or not query["anchors"]
    ):
        return []
    known = [
        set(catalog.get(key, {}).get("language") or [])
        for key in query["anchors"]
    ]
    if not all(known) or any(LANGUAGE_TAGS[source] in tags for tags in known):
        return []
    return [
        f"{source}-to-{target}"
        for target in CROSS_LANGUAGES.get(source, ())
        if any(LANGUAGE_TAGS[target] in tags for tags in known)
    ]


def dcg(grades):
    return sum(
        (2**grade - 1) / math.log2(i + 2) for i, grade in enumerate(grades)
    )


def turn_metrics(ranking, anchors, grades):
    relevant = {dataset for dataset, grade in grades.items() if grade > 0}
    ideal = dcg(sorted(grades.values(), reverse=True)[:10])
    top_10 = ranking[:10]
    scores = {
        "anchor_at_10": int(bool(set(anchors).intersection(top_10)))
        if anchors
        else None,
        "ndcg_at_10": dcg(grades.get(key, 0) for key in top_10) / ideal
        if ideal
        else None,
    }
    for k in (10, 20, 50):
        scores[f"recall_at_{k}"] = (
            len(relevant.intersection(ranking[:k])) / len(relevant)
            if relevant
            else None
        )
    return scores


def by_turn(queries, rankings, newest=None):
    result = {}
    for query in queries:
        anchors = query["anchors"]
        grades = query["grades"]
        if newest is not None:
            anchors = newest.intersection(anchors)
            grades = {
                key: grade for key, grade in grades.items() if key in newest
            }
        result[query["key"]] = turn_metrics(
            rankings[query["key"]], anchors, grades
        )
    return result


def groups(queries):
    selected = {"overall": [query["key"] for query in queries]}
    for query in queries:
        labels = [
            f"difficulty/{query['level']}",
            f"language/{query['language']}",
            *(
                f"cross-lingual/{direction}"
                for direction in query["directions"]
            ),
        ]
        if query["directions"]:
            labels.append("cross-lingual/overall")
        for label in labels:
            selected.setdefault(label, []).append(query["key"])
    return selected


def mean_scores(scores, selected, *, metrics=METRICS):
    output = {}
    for metric in metrics:
        values = [
            scores[key][metric]
            for key in selected
            if scores[key][metric] is not None
        ]
        output[metric] = {
            "n": len(values),
            "mean": sum(values) / len(values) if values else None,
        }
    return output


def percentile_interval(means):
    ordered = sorted(means)
    samples = len(ordered)
    return [
        ordered[math.floor(0.025 * samples)],
        ordered[math.ceil(0.975 * samples) - 1],
    ]


def bootstrap(a, b, selected, samples=10_000, seed=499, *, metrics=METRICS):
    """Resample paired turn differences with replacement for each metric."""
    output = {}
    for metric in metrics:
        paired = [(a[key][metric], b[key][metric]) for key in selected]
        delta = [
            right - left
            for left, right in paired
            if left is not None and right is not None
        ]
        if not delta:
            output[metric] = {"n": 0, "delta": None, "interval_95": None}
            continue
        count = len(delta)
        rng = random.Random(seed)
        output[metric] = {
            "n": count,
            "delta": sum(delta) / count,
            "interval_95": percentile_interval(
                sum(rng.choices(delta, k=count)) / count
                for _ in range(samples)
            ),
        }
    return output


def paired_question_bootstrap(base, candidate, selected):
    """Resample questions and average the paired nDCG deltas over turns."""
    by_question: dict[str, list[float]] = {}
    for key in sorted(selected):
        left = base[key]["ndcg_at_10"]
        right = candidate[key]["ndcg_at_10"]
        if left is not None and right is not None:
            question = key.rsplit("/", 1)[0]
            by_question.setdefault(question, []).append(right - left)
    if not by_question:
        return {"n": 0, "delta": None, "interval_95": None}

    # Questions contribute all their scored turns each time they are drawn.
    clusters = [(sum(turns), len(turns)) for turns in by_question.values()]
    count = sum(turns for _, turns in clusters)
    rng = random.Random(20261215)
    means = []
    for _ in range(10_000):
        sample = rng.choices(clusters, k=len(clusters))
        means.append(
            sum(delta for delta, _ in sample)
            / sum(turns for _, turns in sample)
        )
    return {
        "n": count,
        "delta": sum(delta for delta, _ in clusters) / count,
        "interval_95": percentile_interval(means),
    }


def clears_stop_rule(deltas):
    gains = [deltas[metric]["delta"] for metric in METRICS]
    return (
        all(gain is not None for gain in gains)
        and max(gains[:2]) >= 0.03
        and gains[-1] >= 0
    )
