"""Fixed-pool ranking metrics compatible with the #10 replay."""

import math
import statistics
from collections import Counter


def dcg(grades):
    return sum(
        (2**grade - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(grades, 1)
    )


def ranked_ids(entries, scores):
    records = zip(entries, scores, strict=True)
    return [
        row["id"]
        for row, _ in sorted(
            records, key=lambda x: (-x[1], x[0]["input_order"])
        )
    ]


def pool_labels(row):
    ids = {item["id"] for item in row["entries"]}
    equivalence = row["equivalence_groups"]
    grades = {}
    for key, grade in row["marks"].items():
        if key in ids and grade is not None:
            group = equivalence.get(key, key)
            grades[group] = max(grades.get(group, 0), grade)
    return grades


def ordered_grades(groups, labels):
    seen = set()
    for group in groups:
        yield 0 if group in seen else labels.get(group, 0)
        seen.add(group)


def pool_arm(order, row, labels, ideal):
    first_ten = [row["equivalence_groups"].get(x, x) for x in order[:10]]
    anchors = set(row["anchors"])
    anchor_rank = next(
        (i for i, key in enumerate(order, 1) if key in anchors), None
    )
    return {
        "ndcg_at_10": dcg(ordered_grades(first_ten, labels)) / ideal
        if ideal
        else None,
        "anchor_rank": anchor_rank,
        "unjudged_top10": sum(key not in labels for key in first_ten),
        "top10_groups": set(first_ten),
    }


def tally(counts, order, row, teacher, student, labels):
    counts["pools"] += 1
    counts["pools_with_anchor"] += bool(row["anchors"])
    counts["anchors_in_pool"] += teacher["anchor_rank"] is not None
    counts["teacher_anchor_top1"] += teacher["anchor_rank"] == 1
    counts["student_anchor_top1"] += student["anchor_rank"] == 1
    counts["teacher_anchor_top10"] += teacher["anchor_rank"] in range(1, 11)
    counts["student_anchor_top10"] += student["anchor_rank"] in range(1, 11)
    counts["teacher_unjudged_top10"] += teacher["unjudged_top10"]
    counts["student_unjudged_top10"] += student["unjudged_top10"]
    counts["shared_judged_top10_pools"] += (
        teacher["top10_groups"] | student["top10_groups"]
    ) <= labels.keys()
    counts["top1_agreement"] += order[0][0] == order[1][0]


def compare(rows, teacher_scores, student_scores):
    counts = Counter()
    ndcgs = []
    for row, teacher, student in zip(
        rows, teacher_scores, student_scores, strict=True
    ):
        order = [
            ranked_ids(row["entries"], logits) for logits in (teacher, student)
        ]
        labels = pool_labels(row)
        ideal = dcg(sorted(labels.values(), reverse=True)[:10])
        a, b = [pool_arm(arm, row, labels, ideal) for arm in order]
        tally(counts, order, row, a, b, labels)
        if ideal:
            ndcgs.append((a["ndcg_at_10"], b["ndcg_at_10"]))
    if not ndcgs or counts["anchors_in_pool"] == 0:
        raise ValueError("comparison needs judged and anchored pools")
    teacher = statistics.fmean(a for a, _ in ndcgs)
    student = statistics.fmean(b for _, b in ndcgs)
    return {
        **dict(counts),
        "ndcg_pools": len(ndcgs),
        "teacher_ndcg_at_10": teacher,
        "student_ndcg_at_10": student,
        "ndcg_delta": student - teacher,
        "anchor_top1_delta": counts["student_anchor_top1"]
        - counts["teacher_anchor_top1"],
    }


def passes(metrics, ratio):
    delta = metrics["ndcg_delta"]
    top1 = metrics["anchor_top1_delta"]
    return (delta >= -0.01 and top1 >= -2 and ratio <= 0.50) or (
        delta >= 0.01 and top1 >= 2 and ratio <= 1.0
    )
