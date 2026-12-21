# Evaluating Alternative Treatment Effect Scores in Uplift Modeling

Code repository for the paper *"Evaluating Alternative Treatment Effect Scores in Uplift Modeling"*. The experiments compare how different score functions rank customers given the same treatment and control probabilities from CatBoost S- and T-learners. The models and training notebooks come from [Uplift Modeling Revisited: From Absolute to Relative Perspective](https://github.com/dcamvik2020/relative_uplift_paradigm).

## Repository Structure

- `1_score_functions.ipynb` - Theoretical comparison of uplift score functions
- `2_lenta.ipynb` and `3_megafon.ipynb` - Original training and experiments for Lenta and MegaFon
- `4_lenta_scores.ipynb` and `5_megafon_scores.ipynb` - Score comparison on the Lenta and MegaFon datasets using the same analysis code
- `my_utils/` - Utilities from the first paper and functions for the score comparison
- `experiments_results/` - Saved models and Optuna artifacts from the first paper
- `results/` - Probability cache, diagnostics, figures and paper tables

## Features

- Seven ranking rules for the same predicted probabilities of a positive outcome under control (`p0`) and treatment (`p1`)
- Five scales of effect and two baseline weights, with no parameter tuning
- Normalized Qini AUC, absolute and relative uplift at 10%, 20% and 30% coverage
- Spearman correlations, audience overlap, conversion rates and decile plots
- Pointwise 95% bootstrap intervals for each metric and its paired difference from RD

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

Each dataset and learner combination produces three main tables, giving twelve tables in total.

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
