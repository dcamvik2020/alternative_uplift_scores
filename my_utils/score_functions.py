"""Post-processing of two Bernoulli probabilities. Arguments are always (p1, p0)."""
import numpy as np

EPSILON = 1e-12


def _inputs(p1, p0, epsilon=EPSILON):
    a, b = np.asarray(p1, dtype=float), np.asarray(p0, dtype=float)
    if a.shape != b.shape:
        raise ValueError("p1 and p0 must have matching shapes")
    if hasattr(p1, "index") and hasattr(p0, "index") and hasattr(p1.index, "equals"):
        if not p1.index.equals(p0.index):
            raise ValueError("probability indices differ")
    if not (np.finfo(float).eps <= epsilon < 0.5):
        raise ValueError("epsilon must be in [machine epsilon, 0.5)")
    for p in (a, b):
        if not np.all((0 <= p) & (p <= 1)):
            raise ValueError("probabilities must be finite and in [0, 1]")
    return a, b


def absolute(p1, p0):
    """Return the absolute probability difference."""
    a, b = _inputs(p1, p0)
    return a - b


def relative(p1, p0, epsilon=EPSILON):
    """Return relative uplift with a lower bound on the control probability."""
    p1, p0 = _inputs(p1, p0, epsilon)
    return (p1 - p0) / np.maximum(p0, epsilon)


def _log_change(a, b, epsilon):
    # Linear continuation of log below epsilon preserves the sign in the tail.
    hi, lo = np.maximum(a, b), np.minimum(a, b)
    above = np.maximum(hi, epsilon) - np.maximum(lo, epsilon)
    below = np.minimum(hi, epsilon) - np.minimum(lo, epsilon)
    return np.sign(a - b) * (np.log1p(above / np.maximum(lo, epsilon)) + below / epsilon)


def log_odds_ratio(p1, p0, epsilon=EPSILON):
    """Return the change in log odds, continuing both singular tails linearly."""
    a, b = _inputs(p1, p0, epsilon)
    return _log_change(a, b, epsilon) - _log_change(1-a, 1-b, epsilon)


def normalized_gain(p1, p0, epsilon=EPSILON):
    """Return change divided by the remaining capacity for improvement."""
    a, b = _inputs(p1, p0, epsilon)
    return (a - b) / np.maximum(1 - b, epsilon)


def cohens_h(p1, p0):
    """Return twice the arcsine square-root difference (radians)."""
    a, b = _inputs(p1, p0)
    # Rationalized sine of the angle difference avoids cancellation near 1.
    scale = np.sqrt(a*(1-b)) + np.sqrt(b*(1-a))
    sine = np.divide(a-b, scale, out=np.zeros_like(a), where=scale > 0)
    cosine = np.sqrt(a*b) + np.sqrt((1-a)*(1-b))
    return 2 * np.arctan2(sine, cosine)


def baseline_weighted_uplift(p1, p0):
    """Weight gains by 1 - p0 and losses by p0."""
    p1, p0 = _inputs(p1, p0)
    rd = p1 - p0
    return rd * np.where(rd > 0, 1 - p0, p0)


def geometric_mean_uplift(p1, p0):
    """Return sqrt(RD * RR) for gains and -sqrt(RD * NG) for losses."""
    p1, p0 = _inputs(p1, p0)
    rd = p1 - p0
    scale = np.where(rd > 0, p0, 1 - p0)
    if np.any((scale == 0) & (rd != 0)):
        raise ValueError("GMU needs 0 < p0 < 1 for nonzero RD. Clip the probability pair first.")
    return np.divide(rd, np.sqrt(scale), out=np.zeros_like(rd), where=rd != 0)


PAPER_EPSILON = 1e-6
PAPER_SCORES = {
    "absolute": absolute, "relative": relative, "log_odds_ratio": log_odds_ratio,
    "normalized_gain": normalized_gain, "cohens_h": cohens_h,
    "baseline_weighted_uplift": baseline_weighted_uplift,
    "geometric_mean_uplift": geometric_mean_uplift,
}
PAPER_LABELS = dict(zip(PAPER_SCORES, ["RD", "RR", "LOR", "NG", "Cohen's h", "BWU", "GMU"]))


def clipped_pair(p1, p0):
    """Validate before clipping. Equal clipped probabilities have zero effect."""
    b, a = _inputs(p1, p0)
    return np.clip(b, PAPER_EPSILON, 1-PAPER_EPSILON), np.clip(a, PAPER_EPSILON, 1-PAPER_EPSILON)


def order_checks(p1, p0):
    """Compare equivalent formulas on the same clipped pairs, including numerical ties."""
    from scipy.stats import rankdata

    b, a = clipped_pair(p1, p0)
    rd = b - a
    odds = b * (1-a) / (a * (1-b))
    hellinger = np.hypot(np.sqrt(b)-np.sqrt(a), np.sqrt(1-b)-np.sqrt(1-a)) / np.sqrt(2)
    variants = {
        "absolute": {"100 RD": 100*rd, "RD cubed": rd**3},
        "relative": {"risk ratio": b/a, "log risk ratio": np.log(b/a), "symmetric": 2*rd/(a+b)},
        "log_odds_ratio": {"OR": odds, "Yule Q": (odds-1)/(odds+1)},
        "normalized_gain": {"log complement ratio": np.log((1-a)/(1-b))},
        "cohens_h": {"signed Hellinger": np.sign(rd)*hellinger},
    }
    rows = []
    for name, alternatives in variants.items():
        score = PAPER_SCORES[name](b, a)
        ranks = rankdata(score)
        order = np.argsort(score, kind="stable")
        x = score[order]
        for label, other in alternatives.items():
            z = other[order]
            close_x = np.isclose(x[1:], x[:-1], rtol=1e-10, atol=1e-13)
            close_z = np.isclose(z[1:], z[:-1], rtol=1e-10, atol=1e-13)
            reversals = (np.diff(z) < 0) & ~close_x & ~close_z
            if reversals.any() or not np.isfinite(z).all():
                raise ValueError(f"Unexpected ordering for {label}")
            rows.append(dict(score=PAPER_LABELS[name], variant=label, n=len(x),
                             different_average_ranks=int((ranks != rankdata(other)).sum()),
                             reversals_beyond_tolerance=int(reversals.sum()),
                             tied_excess=len(z)-len(np.unique(z))))
    return rows
