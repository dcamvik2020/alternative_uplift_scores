"""Independent synthetic experiment from sections 6.4 and 7.4 of the revised paper."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

GAMMAS, KS = (0, .05, .10, .20), (.1, .2, .3)
SHARE = {"weak": .75, "strong": .5}


def sig(z):
    return 1 / (1 + np.exp(-z))


def truth(X, sc):
    """True control and treatment probabilities for the two scenarios."""
    g = X[:, 0] + .6 * X[:, 1] + .5 * np.sin(2 * X[:, 2]) + .4 * X[:, 3] * X[:, 4]
    if sc == "weak":
        eta, tau = -2.9 + g, .10 + .15 * X[:, 5]
    else:
        eta, tau = -2.0 + .8 * g, .50 + .50 * X[:, 5] - .30 * X[:, 0]
    return sig(eta), sig(eta + tau)


def rules(a, b, gamma):
    d = b - a
    pos = d > 0
    return {"RD": d, "RL": d / a, "BWU": np.where(pos, d * (1 - a), d * a),
            "GMU": np.where(pos, d / np.sqrt(a), d / np.sqrt(1 - a)),
            "D-la": d - gamma / (1 - gamma) * a, "b": b}


def fit(X, y, Xv, yv, seed):
    m = CatBoostClassifier(iterations=400, learning_rate=.08, depth=6, eval_metric="AUC", od_type="Iter", od_wait=40,
                           random_seed=seed, verbose=0, thread_count=2, allow_writing_files=False)
    return m.fit(X, y, eval_set=(Xv, yv))


def one(sc, seed, ntr=100_000, nva=30_000, nte=100_000):
    r = np.random.default_rng(1000 + seed)
    n = ntr + nva + nte
    X = r.normal(size=(n, 10))
    T = (r.random(n) < SHARE[sc]).astype(int)
    p0, p1 = truth(X, sc)
    Y = (r.random(n) < np.where(T == 1, p1, p0)).astype(int)
    i = np.arange(n)
    tr, va, te = i < ntr, (i >= ntr) & (i < ntr + nva), i >= ntr + nva
    prob = lambda m, Z: np.clip(m.predict_proba(Z)[:, 1], 1e-6, 1 - 1e-6)
    Z, XT = X[te], np.c_[X, T]
    ms = fit(XT[tr], Y[tr], XT[va], Y[va], seed)
    m0, m1 = (fit(X[tr & (T == t)], Y[tr & (T == t)], X[va & (T == t)], Y[va & (T == t)], seed) for t in (0, 1))
    t0, t1 = p0[te], p1[te]
    pred = {"S": (prob(ms, np.c_[Z, np.zeros(nte)]), prob(ms, np.c_[Z, np.ones(nte)])),
            "T": (prob(m0, Z), prob(m1, Z)), "exact": (t0, t1)}
    jitter = r.random(nte) * 1e-12
    # Budget in expected rewarded events (divide the monetary budget by c > 0).
    budget = np.cumsum(t1[np.argsort(-(t1 - t0))[:nte // 10]])[-1]
    rows = []
    for l, (a, b) in pred.items():
        for g in GAMMAS:
            for name, s in rules(a, b, g).items():
                o = np.argsort(-(s + jitter))
                for k in KS:
                    j = o[:int(nte * k)]
                    U, C1 = 100 * (t1[j] - t0[j]).mean(), 100 * t1[j].mean()
                    rows.append((sc, seed, l, g, name, k, "fixed_n", U, 100 * U / (C1 - U), U - g * C1, C1 - U, np.nan))
                if g == 0 and name != "D-la":
                    m = np.searchsorted(np.cumsum(t1[o]), budget, side="right")
                    rows.append((sc, seed, l, np.nan, name, np.nan, "budget", 100 * (t1[o[:m]] - t0[o[:m]]).sum() / nte,
                                 np.nan, np.nan, np.nan, m))
    return rows


def run(repeats=20, out="results/simulation/sim.csv"):
    """Fit fresh models on synthetic observations only. Keep the paired seed results."""
    if repeats < 1:
        raise ValueError("repeats must be positive")
    rows = []
    for scenario in SHARE:
        for seed in range(repeats):
            print(f"{scenario}: repeat {seed + 1}/{repeats}", flush=True)
            rows.extend(one(scenario, seed))
    frame = pd.DataFrame(rows, columns=["scenario", "seed", "learner", "gamma", "rule", "k",
                                        "task", "U", "R", "profit", "CR0", "contacts"])
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--out", default="results/simulation/sim.csv")
    args = parser.parse_args()
    run(args.repeats, args.out)
