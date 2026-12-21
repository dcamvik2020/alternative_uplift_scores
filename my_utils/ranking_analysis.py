"""Pairwise rank associations and overlaps without comparing pairs of observations."""
from itertools import combinations_with_replacement
import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from .evaluation import GRID_K, check_alignment, rank_order, segment_size


def ranking_analysis(frame, scores, ks=GRID_K, kendall=True):
    check_alignment(frame, scores)
    joined = scores.assign(p0=frame.p0, p1=frame.p1)
    spearman = joined.corr(method="spearman")
    matrices = {"spearman": spearman.loc[scores.columns, scores.columns],
                "probability_correlations": spearman.loc[scores.columns, ["p0","p1"]]}
    n = len(scores)
    ranks = {}
    for name in scores:
        rank = np.empty(n, dtype=int)
        rank[rank_order(scores[name], frame.sample_id)] = np.arange(1, n+1)
        ranks[name] = rank
    tau = pd.DataFrame(index=scores.columns, columns=scores.columns, dtype=float)
    overlaps = []
    for a, b in combinations_with_replacement(scores.columns, 2):
        if kendall:
            tau.loc[a,b] = tau.loc[b,a] = kendalltau(scores[a], scores[b]).statistic
        for side, last in [("top", np.maximum(ranks[a], ranks[b])),
                           ("bottom", n+1-np.minimum(ranks[a], ranks[b]))]:
            shared = np.bincount(last, minlength=n+1).cumsum()
            for k in ks:
                size = segment_size(n, k)
                value = shared[size] / size if size else np.nan
                overlaps.append((a,b,side,k,value))
                if a != b:
                    overlaps.append((b,a,side,k,value))
    if kendall:
        matrices["kendall"] = tau
    return {**{key: matrix.rename_axis("score").reset_index() for key,matrix in matrices.items()},
            "overlaps": pd.DataFrame(overlaps, columns=["score","other","side","k","overlap"])}
