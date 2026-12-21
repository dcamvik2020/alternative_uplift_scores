"""Common segment membership, observed outcomes and integral uplift metrics."""
from decimal import Decimal
import numpy as np
import pandas as pd

from .score_functions import PAPER_SCORES, clipped_pair

MAIN_K = (.1, .2, .3)
GRID_K = tuple(i / 100 for i in range(5, 100, 5))
TIE_SEED = 42
PAPER_COLUMNS = ["qini"] + [f"{metric}@{100*k:g}%" for metric in ("uplift", "uplift_rel")
                            for k in MAIN_K]


def score_frame(frame, names=PAPER_SCORES):
    if not frame.sample_id.is_unique or frame.sample_id.isna().any():
        raise ValueError("sample_id must identify individual rows")
    if frame.empty or not all(frame[c].isin([0, 1]).all() for c in ("target", "treatment")):
        raise ValueError("Expected nonempty observations with binary labels")
    b, a = clipped_pair(frame.p1, frame.p0)
    return pd.DataFrame({name: PAPER_SCORES[name](b, a) for name in names},
                        index=frame.index)


def check_alignment(frame, scores):
    if not frame.index.equals(scores.index) or not frame.index.is_unique:
        raise ValueError("Score and observation indices must match uniquely")
    if not np.isfinite(scores.to_numpy()).all():
        raise ValueError("Nonfinite score")


def rank_order(score, sample_id):
    """Break ties by the same seeded permutation of sorted source IDs, independent of y and t."""
    ids = np.argsort(np.asarray(sample_id))
    shuffled = np.random.default_rng(TIE_SEED).permutation(ids)
    return shuffled[np.argsort(-np.asarray(score, dtype=float)[shuffled], kind="stable")]


def segment_size(n, k):
    if not (0 < k <= 1) or n < 1:
        raise ValueError("Expected n >= 1 and 0 < k <= 1")
    return int(Decimal(str(k)) * int(n))


def effects(nt, nc, yt, yc):
    rt = yt / nt if nt else np.nan
    rc = yc / nc if nc else np.nan
    return rt, rc, rt-rc, rt/rc-1 if rc > 0 else np.nan


def describe_segment(frame, positions):
    sub = frame.iloc[positions]
    treated = sub.treatment.to_numpy() == 1
    y = sub.target.to_numpy()
    nt, nc = int(treated.sum()), int((~treated).sum())
    yt, yc = int(y[treated].sum()), int(y[~treated].sum())
    rt, rc, absolute, relative = effects(nt, nc, yt, yc)
    return dict(n=len(sub), n_treatment=nt, n_control=nc, events=yt+yc,
                events_treatment=yt, events_control=yc, treatment_rate=rt,
                control_rate=rc, low_control_events=yc < 5, uplift=absolute, relative_uplift=relative,
                mean_p0=sub.p0.mean(), mean_p1=sub.p1.mean())


def integral_metrics(y, t, score):
    from sklift.metrics import qini_auc_score, uplift_auc_score
    if len(np.unique(t)) < 2 or len(np.unique(y)) < 2:
        return {"qini_auc": np.nan, "uplift_auc": np.nan}
    with np.errstate(divide="ignore", invalid="ignore"):
        values = {name: fn(y, score, t) for name, fn in
                  [("qini_auc", qini_auc_score), ("uplift_auc", uplift_auc_score)]}
    return {key: value if np.isfinite(value) else np.nan for key, value in values.items()}


def evaluate(frame, scores, main_k=MAIN_K, grid_k=GRID_K):
    check_alignment(frame, scores)
    main, segments, deciles = [], [], []
    gaps = []
    for name, score in scores.items():
        order = rank_order(score, frame.sample_id)
        aucs = integral_metrics(frame.target, frame.treatment, score)
        row = dict(score=name, qini=aucs["qini_auc"], uplift_auc=aucs["uplift_auc"])
        for k in sorted(set(main_k) | set(grid_k)):
            size = segment_size(len(frame), k)
            top = describe_segment(frame, order[:size])
            bottom = describe_segment(frame, order[len(order)-size:])
            for side, stats in [("top", top), ("bottom", bottom)]:
                segments.append(dict(score=name, side=side, k=k, **stats))
            if k in main_k:
                row[f"uplift@{100*k:g}%"] = top["uplift"]
                row[f"uplift_rel@{100*k:g}%"] = top["relative_uplift"]
                gaps.append(dict(score=name, k=k, **{
                    metric: top[metric]-bottom[metric] for metric in ("uplift", "relative_uplift")}))
        main.append(row)
        for i, block in enumerate(np.split(order, np.arange(1, 10) * len(order) // 10), 1):
            deciles.append(dict(score=name, decile=i, **describe_segment(frame, block)))
    return {key: pd.DataFrame(rows) for key, rows in
            [("metrics",main), ("segments",segments), ("deciles",deciles), ("gaps",gaps)]}


def metric_table(metrics):
    """Select the seven metrics in the same order as the bootstrap draws."""
    return metrics.set_index("score").loc[list(PAPER_SCORES), PAPER_COLUMNS]


def score_diagnostics(frame, scores):
    """Count ties as observations beyond the first in each exact tie group."""
    b, a = frame.p1.to_numpy(), frame.p0.to_numpy()
    bc, ac = clipped_pair(b, a)
    changed = (a != ac) | (b != bc)
    rows = []
    for name, score in scores.items():
        after = score.to_numpy()
        if changed.any():
            rd = b-a
            with np.errstate(divide="ignore", invalid="ignore"):
                raw = {"relative": lambda: rd/a,
                       "normalized_gain": lambda: rd/(1-a),
                       "log_odds_ratio": lambda: np.log(b/(1-b))-np.log(a/(1-a)),
                       "geometric_mean_uplift": lambda: np.where(
                           rd == 0, 0.0, rd / np.sqrt(np.where(rd > 0, a, 1-a)))}
                before = after.copy()
                original = raw[name]() if name in raw else PAPER_SCORES[name](b, a)
                before[changed] = original[changed]
        else:
            before = after
        valid = np.isfinite(before)
        old = valid.sum()-np.unique(before[valid]).size
        new = len(after)-np.unique(after).size
        order = rank_order(score, frame.sample_id)
        cutoff = segment_size(len(frame), .1)
        rows.append(dict(score=name, clipped_p0=(a != ac).sum(), clipped_p1=(b != bc).sum(),
                         undefined_raw=(~valid).sum(), raw_ties=old, clipped_ties=new,
                         tie_change_common=valid.sum()-np.unique(after[valid]).size-old,
                         positive=(after > 0).sum(), zero=(after == 0).sum(),
                         negative=(after < 0).sum(),
                         tied_at_cutoff=0 < cutoff < len(after) and after[order[cutoff-1]] == after[order[cutoff]]))
    return pd.DataFrame(rows)
