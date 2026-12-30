"""Weigh each pair of a list by what its order means for nDCG@10.

This is the graded RankNet loss with the weights of LambdaRank
(https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/).
"""

import numpy as np

CUTOFF = 10


def discounts(scores):
    """Return what each candidate's place counts. After ten it's nothing."""
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
    ranks = np.empty(len(order), dtype=int)
    ranks[order] = np.arange(1, len(order) + 1)
    return np.where(ranks <= CUTOFF, 1 / np.log2(ranks + 1), 0)


def gains(grades):
    """Give a missing grade no gain. Its pairs don't count either."""
    return np.asarray([2.0 ** (grade or 0) - 1 for grade in grades])


def ndcg(grades, scores):
    """Return nDCG@10 of the order by score, or None without a good record."""
    gain = gains(grades)
    ideal = np.sum(-np.sort(-gain) * discounts(-np.arange(len(gain))))
    if not ideal:
        return None
    return float(np.sum(gain * discounts(scores)) / ideal)


def swaps(grades, scores):
    """Return the better and the worse place of each pair, and its weight.

    The weight is the change of nDCG@10 if the two changed places in the
    order by score. Equal and missing grades make no pair.
    """
    pairs = [
        (better, worse)
        for better, high in enumerate(grades)
        for worse, low in enumerate(grades)
        if high is not None and low is not None and high > low
    ]
    if not pairs:
        return np.empty(0, int), np.empty(0, int), np.empty(0)
    better, worse = np.asarray(pairs).T
    gain, discount = gains(grades), discounts(scores)
    ideal = np.sum(-np.sort(-gain) * discounts(-np.arange(len(gain))))
    change = np.abs(discount[better] - discount[worse])
    return better, worse, (gain[better] - gain[worse]) * change / ideal
