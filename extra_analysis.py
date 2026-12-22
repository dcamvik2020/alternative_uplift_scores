"""Campaign analysis for the revised paper, adapted from extra_analysis.py.

Run from the repository root, e.g.
python extra_analysis.py results/predictions --name lenta --B 5000
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from my_utils import predictions
from my_utils.evaluation import MAIN_K, rank_order, segment_size
from my_utils.score_functions import PAPER_LABELS, PAPER_SCORES, clipped_pair

GAMMAS = (0., .05, .10, .20)
LABELS = dict(PAPER_LABELS, relative="RL", cohens_h="h")
MAIN = list(LABELS.values())


def rules(a, b):
    """Reuse the original numerical formulas, especially for nearly tied LOR."""
    scores = {LABELS[key]: fn(b, a) for key, fn in PAPER_SCORES.items()}
    scores.update(a=a, b=b)
    for gamma in GAMMAS[1:]:
        scores[f"D-la({gamma:g})"] = b - a - gamma / (1 - gamma) * a
    return scores


def load_test(cache, dataset):
    """Read the exact row order used in block 4. Never load a model."""
    samples = {}
    for key in predictions.LEARNERS:
        table = predictions.read_predictions(cache, dataset, key,
                                             predictions.MODEL_SHA256[dataset, key])
        samples[key] = table.loc[table.split == "test"].reset_index(drop=True)
    predictions.check_matched_samples(samples)
    s, t = samples.values()
    pd.testing.assert_series_equal(s.sample_id, t.sample_id)
    return s, t


def observed(t, y, mask):
    """Observed arm rates and standard error of their difference, in fractions."""
    arms = [y[mask & (t == arm)] for arm in (1, 0)]
    c1, c0 = [z.mean() if z.size else np.nan for z in arms]
    se = np.sqrt(sum(z.var() / z.size for z in arms)) if all(z.size for z in arms) else np.nan
    return c1, c0, se


def top_rates(order, weights, t, y, sizes, cut):
    """Select exactly m rows including partial multiplicity at each boundary."""
    o = order[:cut]
    w = weights[o]
    cum = w.cumsum()
    if cum[-1] < sizes[-1]:
        return top_rates(order, weights, t, y, sizes, len(order))
    idx = np.searchsorted(cum, sizes)
    excess = cum[idx] - sizes
    treated, event = t[o], y[o]

    def count(z):
        return (w * z).cumsum()[idx] - excess * z[idx]

    n1 = count(treated)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.column_stack((count(treated * event) / n1,
                                count((1 - treated) * event) / (sizes - n1)))


def resample(orders, t, y, dataset, iterations, seed):
    """Match the original bootstrap stream. Row zero contains the point estimates."""
    arms = [np.flatnonzero(t == g) for g in (0, 1)]
    rng = np.random.default_rng([seed, list(predictions.DATASETS).index(dataset) + 1])
    sizes = np.array([segment_size(len(t), k) for k in MAIN_K])
    cut = min(len(t), int(sizes[-1] + 12 * np.sqrt(len(t))))
    w = np.ones(len(t), dtype=np.int64)
    rates = np.empty((iterations + 1, len(orders), len(sizes), 2))
    for rep in range(iterations + 1):
        if rep:
            for arm in arms:
                w[arm] = np.bincount(rng.integers(len(arm), size=len(arm)), minlength=len(arm))
        for i, order in enumerate(orders.values()):
            rates[rep, i] = top_rates(order, w, t, y, sizes, cut)
        if rep and (rep % 250 == 0 or rep == iterations):
            print(f"{dataset}: {rep}/{iterations} paired draws", flush=True)
    return rates


def diagnostics(samples, folder):
    s, _ = samples
    t, y = s.treatment.to_numpy(int), s.target.to_numpy(int)
    n = len(y)
    c1, c0, se = observed(t, y, np.ones(n, bool))
    baseline = dict(n=n, share_T=t.mean(), CR1=100*c1, CR0=100*c0,
                    U=100*(c1-c0), U_lo=100*(c1-c0-1.96*se), U_hi=100*(c1-c0+1.96*se),
                    R=100*(c1/c0-1) if c0 else np.nan)
    pd.DataFrame([baseline]).to_csv(folder / "baseline.csv", index=False)
    orders, calibration, concentration, swaps = {}, [], [], []
    for learner, frame in zip(("S", "T"), samples):
        b, a = clipped_pair(frame.p1, frame.p0)
        scores = rules(a, b)
        for name, score in scores.items():
            orders[learner, name] = rank_order(score, frame.sample_id)

        # Round for concentration diagnostics only. Ranking uses the original scores.
        v = np.round(np.log(b*(1-a)/(a*(1-b))), 10)
        values, counts = np.unique(v, return_counts=True)
        concentration.append(dict(learner=learner, distinct=len(values),
                                  mode=values[counts.argmax()], share_top1=counts.max()/n,
                                  share_top10=np.sort(counts)[-10:].sum()/n,
                                  q10=np.quantile(v, .1), median=np.median(v), q90=np.quantile(v, .9),
                                  predicted_U=100*(b-a).mean(), observed_U=baseline["U"]))
        decile = np.empty(n, int)
        decile[rank_order(-a, frame.sample_id)] = pd.qcut(np.arange(n), 10, labels=False)
        for group in range(10):
            mask = decile == group
            r1, r0, err = observed(t, y, mask)
            calibration.append(dict(learner=learner, decile=group+1, mean_a=100*a[mask].mean(),
                                    mean_b=100*b[mask].mean(), CR0=100*r0, CR1=100*r1,
                                    pred_effect=100*(b-a)[mask].mean(), obs_effect=100*(r1-r0),
                                    se=100*err))

        for k in MAIN_K:
            m = segment_size(n, k)
            selected = {}
            for name in scores:
                selected[name] = np.zeros(n, bool)
                selected[name][orders[learner, name][:m]] = True
            base = selected["RD"]
            for name, mask in selected.items():
                if name == "RD":
                    continue
                row = dict(learner=learner, rule=name, k=k, swapped=(mask & ~base).sum(),
                           overlap_RD=(mask & base).sum()/m, mean_a=100*a[mask].mean(),
                           positive_scores=(scores[name] > 0).sum())
                if name.startswith("D-la"):
                    overlap = {r: (mask & selected[r]).sum()/m for r in MAIN}
                    row.update(nearest=max(overlap, key=overlap.get), overlap_nearest=max(overlap.values()))
                for side, z in (("in", mask & ~base), ("out", base & ~mask)):
                    r1, r0, err = observed(t, y, z)
                    row[f"U_{side}"] = 100*(r1-r0)
                    row[f"se_{side}"] = 100*err
                swaps.append(row)
    for name, rows in (("calibration", calibration), ("lor", concentration), ("swapped", swaps)):
        pd.DataFrame(rows).to_csv(folder / f"{name}.csv", index=False)
    return orders, t, y


def interval(x):
    valid = x[1:][np.isfinite(x[1:])]
    lo, hi = np.quantile(valid, [.025, .975]) if len(valid) >= 2 else (np.nan, np.nan)
    return dict(lo=lo, hi=hi, n_valid=len(valid))


def summarize(orders, rates, folder):
    # U, R and profit all use the same selected customers in each replicate.
    metrics, differences, paired = [], [], []
    reference = {}
    for i, (learner, rule) in enumerate(orders):
        for j, k in enumerate(MAIN_K):
            c1, c0 = rates[:, i, j].T
            u = 100*(c1-c0)
            r = np.divide(u, c0, out=np.full_like(u, np.nan), where=c0 > 0)
            measures = {"U": u, "R": r}
            for gamma in GAMMAS[1:]:
                measures[f"pi({gamma:g})"] = u - 100*gamma*c1
            if rule == "RD":
                reference[learner, k] = measures
            key = dict(learner=learner, rule=rule, k=k)
            for name, x in measures.items():
                metrics.append(dict(**key, measure=name, est=x[0], CR1=100*c1[0], CR0=100*c0[0],
                                    **interval(x)))
                if rule != "RD":
                    diff = x - reference[learner, k][name]
                    differences.append(dict(**key, measure=name, diff=diff[0], **interval(diff)))
            if rule in MAIN:
                paired.append(pd.DataFrame(dict(**key, replicate=np.arange(len(u)), U=u, CR1=100*c1)))
    pd.DataFrame(metrics).to_csv(folder / "metrics.csv", index=False)
    pd.DataFrame(differences).to_csv(folder / "diff_vs_RD.csv", index=False)
    pd.concat(paired, ignore_index=True).to_parquet(folder / "paired.parquet", index=False)


def campaign_tables(folder):
    """Match the payout in the ranking rule to the payout in the evaluation."""
    base = pd.read_csv(folder / "baseline.csv").iloc[0]
    metrics = pd.read_csv(folder / "metrics.csv").set_index(["learner", "k", "measure", "rule"]).sort_index()
    diff = pd.read_csv(folder / "diff_vs_RD.csv").set_index(metrics.index.names)
    swaps = pd.read_csv(folder / "swapped.csv").set_index(["learner", "k", "rule"])
    rows, crossing = [], []
    for learner in ("S", "T"):
        for k in MAIN_K:
            rd, rl = (metrics.loc[(learner, k, "U", r), :] for r in ("RD", "RL"))
            gap = rd.CR1 - rl.CR1
            g_star = (rd.est - rl.est) / gap if gap else np.nan
            crossing.append(dict(learner=learner, k=k, gamma_equal=g_star,
                                 gamma_min=max(0., g_star) if gap > 0 and g_star < 1 else np.nan))
            for g in GAMMAS:
                measure = f"pi({g:g})" if g else "U"
                prices = metrics.loc[(learner, k, measure), :]
                for rule in MAIN[1:] + ([f"D-la({g:g})"] if g else []):
                    d = diff.loc[(learner, k, measure, rule), :]
                    audience = swaps.loc[(learner, k, rule), :]
                    rows.append(dict(learner=learner, k=k, gamma=g, rule=rule,
                                     random=base.U-g*base.CR1, RD=prices.loc["RD", "est"],
                                     profit=prices.loc[rule, "est"], diff=d["diff"], lo=d.lo, hi=d.hi,
                                     mean_a=audience.mean_a, overlap_RD=audience.overlap_RD,
                                     nearest=audience.nearest, overlap_nearest=audience.overlap_nearest))
    pd.DataFrame(crossing).to_csv(folder / "break_even.csv", index=False)
    table = pd.DataFrame(rows)
    table.to_csv(folder / "campaign.csv", index=False)
    return table


def simultaneous(root):
    """Joint sup-t bands for the three families defined in manuscript section 6.3."""
    paths = {d: root / d / "extra" / "paired.parquet" for d in predictions.DATASETS}
    if not all(path.exists() for path in paths.values()):
        print("Joint intervals need both datasets. Run this step again after both extra blocks.")
        return
    frames = []
    for dataset, path in paths.items():
        data = pd.read_parquet(path)
        frames.append(data.assign(dataset=dataset))
    full = pd.concat(frames)
    rows = []
    for k in MAIN_K:
        sample = full.loc[full.k == k]
        u, c1 = (sample.pivot(index="replicate", columns=["dataset", "learner", "rule"],
                             values=col) for col in ("U", "CR1"))
        if u.shape[1] != 28 or not np.isfinite(u).all().all() or not np.isfinite(c1).all().all():
            raise ValueError("Check both datasets, replicate counts and missing arm rates")
        families = {"U": {}, "RL_profit": {}}
        for dataset, learner, rule in u:
            if rule == "RD":
                continue
            column, base = (dataset, learner, rule), (dataset, learner, "RD")
            du, dc = (x[column] - x[base] for x in (u, c1))
            families["U"][column + (0.,)] = du
            for g in GAMMAS:
                if rule == "RL":
                    families["RL_profit"][column + (g,)] = du - g*dc
                if k == .1 and g:
                    families.setdefault(f"profit_{g:g}", {})[column + (g,)] = du - g*dc
        for family, members in families.items():
            assert len(members) == (16 if family == "RL_profit" else 24)
            x = np.column_stack(list(members.values()))
            point, draws = x[0], x[1:]
            sd = draws.std(axis=0, ddof=1)
            use = sd > 0
            if not use.any():
                raise ValueError("All contrasts have zero bootstrap variance")
            z = (draws[:, use] - draws[:, use].mean(axis=0)) / sd[use]
            crit = np.quantile(np.max(np.abs(z), axis=1), .95)
            for i, (d, l, rule, g) in enumerate(members):
                half = crit*sd[i] if use[i] else np.nan
                rows.append(dict(dataset=d, learner=l, k=k, rule=rule, gamma=g, family=family,
                                 comparisons=len(members), diff=point[i], **interval(x[:, i]),
                                 crit=crit, sim_lo=point[i]-half, sim_hi=point[i]+half))
    result = pd.DataFrame(rows)
    path = root / "summary" / "simultaneous.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(path, index=False)
    print(f"Saved {path}")
    return result


def run(dataset, cache="results/predictions", iterations=5000, seed=42, root="results"):
    if iterations < 2:
        raise ValueError("Use at least two draws, or skip the extra analysis")
    root = Path(root)
    if iterations != 5000 or seed != 42:
        root = root / "quick" / str(iterations) / f"seed_{seed}"
    folder = root / dataset / "extra"
    samples = load_test(cache, dataset)
    folder.mkdir(parents=True, exist_ok=True)
    print(f"Computing diagnostics for {dataset}", flush=True)
    orders, t, y = diagnostics(samples, folder)
    rates = resample(orders, t, y, dataset, iterations, seed)
    summarize(orders, rates, folder)
    campaign = campaign_tables(folder)
    print(f"Saved {folder}", flush=True)
    return folder, campaign, simultaneous(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--name", choices=predictions.DATASETS, required=True)
    parser.add_argument("--B", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.name, args.cache, args.B, args.seed)
