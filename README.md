# Selecting a Customer Ranking Rule in Uplift Modeling When Conversions Trigger Payouts

Code and results for the paper *Selecting a Customer Ranking Rule in Uplift Modeling When Conversions Trigger Payouts*.

How should a campaign select customers when every conversion after contact triggers a payout? We compare seven ranking rules and a payout-dependent rule using the same CatBoost S- and T-learner predictions on Lenta and MegaFon. At fixed coverage, we estimate incremental profit from observed conversion rates under hypothetical payouts. A separate simulation with known treatment effects also compares the expected number of incremental conversions under a fixed payout budget.

The fitted models and training notebooks come from [Uplift Modeling Revisited: From Absolute to Relative Perspective](https://github.com/dcamvik2020/relative_uplift_paradigm).

## Repository Structure

- `1_score_functions.ipynb` - Theoretical comparison of uplift score functions
- `2_lenta.ipynb` and `3_megafon.ipynb` - Original training and experiments for Lenta and MegaFon
- `4_lenta_scores.ipynb` and `5_megafon_scores.ipynb` - Score comparison on the Lenta and MegaFon datasets using the same analysis code
- `extra_analysis.py` - Payouts, calibration, audience changes and simultaneous intervals in section 7 of both dataset notebooks
- `6_simulation.ipynb` and `simulation.py` - Independent experiment with known effects in two synthetic scenarios
- `my_utils/` - Utilities from the first paper and functions for the score comparison
- `experiments_results/` - Saved models and Optuna artifacts from the first paper
- `results/` - Probability cache, diagnostics, figures and paper tables

## Features

- Seven ranking rules for the same predicted probabilities of a positive outcome under control (`p0`) and treatment (`p1`)
- Five scales of effect and two baseline weights, with no parameter tuning
- Normalized Qini AUC, absolute and relative uplift at 10%, 20% and 30% coverage
- Spearman correlations, audience overlap, conversion rates and decile plots
- Pointwise 95% bootstrap intervals for each metric and its paired difference from RD
- Profit per 100 contacts, payout thresholds and simultaneous intervals for selected comparisons with RD

## Ranking rules

All seven rules use the same forecasts clipped to [10⁻⁶, 1 − 10⁻⁶]. Clipping can introduce ties near the boundaries.

| Score | Name | Formula |
|---|---|---|
| RD | Absolute Uplift | `p1 - p0` |
| RR | Relative Uplift | `(p1 - p0) / p0` |
| LOR | Log Odds Ratio | `logit(p1) - logit(p0)` |
| NG | Normalized Gain | `(p1 - p0) / (1 - p0)` |
| Cohen's h | Arcsine Difference | `2 * (arcsin(sqrt(p1)) - arcsin(sqrt(p0)))` |
| BWU | Baseline-Weighted Uplift | `RD * (1 - p0)` for gains, `RD * p0` for losses |
| GMU | Geometric Mean Uplift | `RD / sqrt(p0)` for gains, `RD / sqrt(1 - p0)` for losses |

Both scores are zero when `p1 = p0`. BWU weights each change by the available probability range in its direction. GMU equals `sqrt(RD * RR)` for gains and `-sqrt(RD * NG)` for losses. For the same decrease in probability, both rules assign a lower score at a higher `p0`.

Reversing the outcome reverses the sign of both scores, so `f(1 - p1, 1 - p0) = -f(p1, p0)`.

## Running the comparison

Use Python 3.11 and install the dependencies with `python -m pip install -r requirements.txt`. Start Jupyter in the repository root and run each analysis notebook from top to bottom.

1. Run `1_score_functions.ipynb` for the theory figures, equivalent rankings and small calculation checks.
2. Run `4_lenta_scores.ipynb` and `5_megafon_scores.ipynb` in either order. The first run uses scikit-uplift to fetch the datasets. Set `DATA_HOME` to an existing scikit-uplift dataset directory to use local archives. Only the four hash-checked S/T model files from the original repository are loaded. The original stratified split is 60/20/20 with seed 42. A complete prediction cache skips data and model loading on later runs.

The two dataset notebooks are independent. Notebooks 2 and 3 include model training. Run them in a separate copy only to reproduce model training.

The test sample is ranked jointly. The segment size is rounded down. Equal scores use one permutation of sorted IDs with seed 42, shared across scores and learners. Spearman uses average ranks. Qini uses scikit-uplift's grouped score thresholds.

The final run uses 5,000 bootstrap samples drawn within treatment and control, preserving both arm sizes. Within each dataset the scores and both learners share each sample. Each draw reselects the top 10%, 20% and 30% and recomputes normalized Qini, including its perfect-curve denominator. Rankings are sorted once and repeated customers are represented by their multiplicities.

For a short run set `ITERATIONS = 50` in either notebook. Short runs write to `results/quick/<iterations>/`. With `ITERATIONS = 0` the notebook skips intervals. Set `SAVE_FIGURES = False` to skip diagnostic PNGs.

## Results

All paths below start at the repository root. Notebooks 4 and 5 create the output directories automatically. Replace `<dataset>` with `lenta` or `megafon` and `<learner>` with `s_learner` or `t_learner`. For example, the Lenta S-learner metrics are saved in `results/lenta/s_learner/metrics/test.csv`. Short runs use `results/quick/<iterations>/<dataset>/<learner>/` for the same files.

Sections 1–6 produce three main tables for each dataset and learner combination, giving twelve original tables in total.

| File | Contents |
|---|---|
| `results/<dataset>/<learner>/quality/test.csv` | Seven metrics for each of the seven ranking rules, with individual 95% intervals |
| `results/<dataset>/<learner>/differences_vs_rd/test.csv` | The same seven metrics for six alternatives minus RD, with paired 95% intervals |
| `results/<dataset>/<learner>/spearman/test.csv` | Spearman correlations between the seven ranking rules |

The first two tables use `qini`, `uplift@10%`, `uplift@20%`, `uplift@30%`, `uplift_rel@10%`, `uplift_rel@20%` and `uplift_rel@30%`. Normalized Qini is unitless. Absolute uplift is in percentage points and relative uplift is in percent. Both uplift differences are in percentage points.

Each interval uses the 2.5th and 97.5th percentiles of the bootstrap estimates. For paired comparisons, subtract the RD metric within each replicate before computing the percentiles. Intervals are pointwise, conditional on the fitted models and unadjusted for multiple comparisons.

| Additional file | Contents |
|---|---|
| `results/<dataset>/<learner>/ci_details/test.csv` | Numeric estimates, bounds and valid replicate counts in the same units as the main tables |
| `results/<dataset>/<learner>/metrics/test.csv` | Point estimates with both uplift metrics in fractions |
| `results/<dataset>/<learner>/bootstrap/test.csv` | One row per replicate and score, with both uplift metrics in fractions. Replicate IDs align across learners within each dataset. |
| `results/<dataset>/<learner>/scores/test.parquet` | Seven test scores keyed by `sample_id` |
| `results/predictions/<dataset>_<learner>.parquet` | Original probabilities, IDs, assignments and outcomes for all three splits |
| `results/theory/<figure>/<figure>.csv` | Data for the matching PNG from notebook 1 |

If either arm is absent, both uplift metrics are undefined. Zero control conversion makes relative uplift undefined. Only valid draws enter the percentiles. Bounds require a defined estimate and at least two valid draws.

Overlap matrices, segment composition, deciles, clipping and tie counts, metadata and figures are stored in separate subdirectories of `results/<dataset>/<learner>/`. Notebook previews are in English.

Notebook 1 saves one CSV alongside each figure. The `heatmaps`, `fixed_rd` and `fixed_baseline` files give the seven scores for each probability pair. The `contours` file lists ordered vertices grouped by score, level and segment. The `local_weights` file gives the weights by control probability, with separate columns for gains `(+)` and losses `(-)` for BWU and GMU. Score properties and ranking checks are saved separately in `results/theory/properties/`.

## Payouts and campaign budgets

The paper and section 7 of the dataset notebooks call relative uplift **RL**. Sections 1–6 keep **RR** for the same score. For an event worth V and a payout c per treated conversion, γ = c/V. At fixed coverage, the rule `D-la(γ)` ranks by `p1 - p0 - γ/(1 - γ) * p0`. It equals RD at zero payout. Profit is measured in units of V per 100 contacts, before fixed contact costs, assuming unchanged conversion rates.

With the two prediction caches for a dataset in `results/predictions/`, run **only section 7** of its notebook from the project root. If missing, run the imports and section 1 first. The files under `scores/` omit assignment and observed outcomes. The extra block never loads or trains a model. Equivalent commands are

```bash
python extra_analysis.py results/predictions --name lenta --B 5000
python extra_analysis.py results/predictions --name megafon --B 5000
```

In `results/<dataset>/extra/`, `baseline.csv` gives the random-selection benchmark. `metrics.csv` and `diff_vs_RD.csv` give estimates and paired comparisons. `campaign.csv` evaluates the payout rule at its matching payout. Compare the `profit` column across rules at the same learner, coverage and payout. The `diff`, `lo` and `hi` columns refer to differences from RD. They do not give an interval for BWU versus the payout rule.

`break_even.csv` describes where RL and RD cross. `calibration.csv`, `lor.csv` and `swapped.csv` describe calibration by baseline decile, the distribution of rounded log odds ratios and observed effects among customers entering and leaving the selected group.

The extra analysis uses the same resampling scheme and random streams as section 4. It obtains both conversion rates directly for each selected group. `paired.parquet` stores aggregate treated conversion and uplift for the seven original rules, including the observed sample at replicate 0. Once both datasets are ready, the second run writes `results/summary/simultaneous.csv`. The simultaneous intervals cover 24 uplift contrasts per coverage, 16 RL profit contrasts per coverage and 24 profit contrasts per positive payout at 10% coverage. Extra rules have pointwise intervals only. For a short run use `--B 50` or `EXTRA_ITERATIONS = 50` in both notebooks. Short runs are isolated under `results/quick/50/seed_42/`.

Run **notebook 6 once**, independently of notebooks 4 and 5. It trains CatBoost models on simulated data only. It also evaluates the exact probabilities. Use `REPEATS = 2` for a check or 20 for the paper. Full outputs are in `results/simulation/`. Set `REUSE = False` to regenerate the simulation. Under a fixed budget the unit is additional events per 100 eligible customers.
