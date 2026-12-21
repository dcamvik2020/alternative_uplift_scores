"""Stratified paired bootstrap for the seven test metrics on fixed predictions."""
import numpy as np
import pandas as pd

from .evaluation import MAIN_K, PAPER_COLUMNS, check_alignment, effects, rank_order, segment_size
from .score_functions import PAPER_LABELS


def _design(score, ids, y, t):
    order = rank_order(score, ids)
    ordered = np.asarray(score)[order]
    ends = np.r_[np.flatnonzero(ordered[:-1] != ordered[1:])+1, len(order)]
    return order, np.r_[0, ends], _indicators(y[order], t[order])


def _indicators(y, t):
    return np.column_stack((np.ones(len(t), dtype=int), t, y*t, y*(1-t)))


def _prefix(indicators, weights):
    # Count replicated rows, treated rows and positives in each arm in ranking order.
    out = np.zeros((len(weights)+1, 4), dtype=np.int64, order="F")
    np.multiply(indicators, weights[:, None], out=out[1:])
    np.cumsum(out[1:], axis=0, out=out[1:])
    return out


def _qini_area(points):
    """Trapezoid area above random assignment at distinct score thresholds."""
    n, nt, yt, yc = points.T
    nc = n - nt
    gain = yt - np.divide(yc * nt, nc, out=np.zeros(len(n)), where=nc != 0)
    return np.trapezoid(gain, n) - n[-1] * gain[-1] / 2


def _perfect_area(n, nt, yt, yc):
    # The library's perfect score is y * (2*t - 1). Its three blocks have scores 1, 0, -1.
    if yt + yc in (0, n):
        return np.nan
    return _qini_area(np.array([[0, 0, 0, 0], [yt, yt, yt, 0],
                                [n-yc, nt, yt, 0], [n, nt, yt, yc]]))


def _prefix_at(prefix, indicators, k):
    # A repeated observation can straddle the segment boundary.
    end = np.searchsorted(prefix[:,0], k, side="left")
    if end == 0:
        return prefix[0]
    return prefix[end] - (prefix[end,0]-k)*indicators[end-1]


def _draw_metrics(design, weights, perfect, cuts):
    order, ends, indicators = design
    prefix = _prefix(indicators, weights[order])
    area = _qini_area(prefix[ends])
    qini = area / perfect if perfect != 0 else np.nan
    absolute, relative = [], []
    for size in cuts:
        n, nt, yt, yc = _prefix_at(prefix, indicators, size)
        _, _, u, r = effects(nt, n-nt, yt, yc)
        absolute.append(u)
        relative.append(r)
    return [qini, *absolute, *relative]


def paired_bootstrap(frames, scores, dataset, iterations=5000, seed=42):
    """Use one draw within each arm for every score and learner. Draw 0 is the original sample."""
    if iterations < 1:
        raise ValueError("iterations must be positive")
    base = frames["s_learner"]
    t = base.treatment.to_numpy(np.int64)
    y = base.target.to_numpy(np.int64)
    arms = [np.flatnonzero(t == g) for g in (0, 1)]
    cuts = [segment_size(len(t), k) for k in MAIN_K]
    if min(cuts) < 1 or min(map(len, arms)) == 0:
        raise ValueError("Check test sample and treatment arm sizes")

    names = list(scores["s_learner"])
    designs = {}
    for key in ("s_learner", "t_learner"):
        frame, values = frames[key], scores[key]
        cols = ["sample_id", "treatment", "target"]
        pd.testing.assert_frame_equal(base[cols], frame[cols])
        check_alignment(frame, values)
        if list(values) != names or not frame.sample_id.is_unique:
            raise ValueError("Inconsistent scores or duplicate sample IDs")
        # Sort once. Repeated rows only change multiplicities within this order.
        designs[key] = [_design(values[name], frame.sample_id, y, t) for name in names]

    stream = ("lenta", "megafon").index(dataset) + 1
    rng = np.random.default_rng([seed, stream])
    draws = {key: np.empty((iterations+1, len(names), len(PAPER_COLUMNS))) for key in designs}
    weights = np.ones(len(t), dtype=np.int64)
    for r in range(iterations+1):
        if r:
            for arm in arms:
                indices = rng.integers(len(arm), size=len(arm))
                weights[arm] = np.bincount(indices, minlength=len(arm))
        yc, yt = (weights[arm] @ y[arm] for arm in arms)
        perfect = _perfect_area(len(t), len(arms[1]), yt, yc)
        for key, orders in designs.items():
            for j, design in enumerate(orders):
                draws[key][r, j] = _draw_metrics(design, weights, perfect, cuts)

    index = pd.MultiIndex.from_product([range(iterations+1), names], names=["replicate", "score"])
    return {key: pd.DataFrame(array.reshape(len(index), -1), index=index, columns=PAPER_COLUMNS)
            for key, array in draws.items()}


def interval_tables(observed, draws):
    """Pointwise percentile CIs. Subtract RD inside each replicate before taking quantiles."""
    pd.testing.assert_frame_equal(draws.loc[0], observed, check_exact=False, rtol=1e-10, atol=1e-12)
    samples = draws.drop(index=0, level="replicate")
    baseline = samples.xs("absolute", level="score")
    quality = pd.DataFrame(index=observed.index, columns=PAPER_COLUMNS, dtype=object)
    differences = quality.drop("absolute").copy()
    rows = []
    for name in observed.index:
        sample = samples.xs(name, level="score")
        for table, paired in [(quality, False), (differences, True)]:
            if paired and name == "absolute":
                continue
            point = observed.loc[name] - observed.loc["absolute"] if paired else observed.loc[name]
            values = sample - baseline if paired else sample
            for metric in PAPER_COLUMNS:
                scale = 1 if metric == "qini" else 100
                estimate = point[metric] * scale
                valid = values[metric].dropna() * scale
                low, high = np.nan, np.nan
                if np.isfinite(estimate) and len(valid) >= 2:
                    low, high = np.quantile(valid, [.025, .975])
                rows.append(dict(score=PAPER_LABELS[name], reference="RD" if paired else "estimate",
                                 metric=metric, estimate=estimate, low=low, high=high,
                                 n_valid=len(valid), n_iterations=len(values)))
                cell = f"{estimate:.4f}" if np.isfinite(estimate) else "n/a"
                cell += f" [{low:.4f}, {high:.4f}]" if np.isfinite(low) else " [n/a]"
                table.loc[name, metric] = cell

    quality.index = [PAPER_LABELS[name] for name in quality.index]
    differences.index = [PAPER_LABELS[name] + " - RD" for name in differences.index]
    return {"quality": quality.rename_axis("Score").reset_index(),
            "differences_vs_rd": differences.rename_axis("Comparison").reset_index(),
            "ci_details": pd.DataFrame(rows)}
