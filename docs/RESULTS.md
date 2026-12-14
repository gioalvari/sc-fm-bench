# Results: Norman 2019, GEARS vs baselines

Version 0.2.0 (2026-12-13). Norman et al. 2019 (scPerturb copy), GEARS
simulation split, split seeds 1-3. Every model is fitted on the GEARS train
perturbations only (`fit_on: train`); GEARS uses validation to select its
epoch. Numbers are the unweighted mean of the 3 per-seed means. Intervals are
95% bootstrap intervals over test perturbations within split seeds; they
describe the test perturbations of these three splits, not training
variability (one GEARS run per split). Analysis choices made after results were
seen are listed in the change log of [PROTOCOL.md](../PROTOCOL.md) and
labelled post hoc here.

## Runs

All runs below were produced by [`scripts/run_v020.sh`](../scripts/run_v020.sh)
from a clean checkout of `0f6599b` (every result records that commit, not
dirty). They are listed in [`docs/figures/runs.json`](figures/runs.json) and
packaged by `make results-tarball`.

| Setting | Predictors | Result directory (`results/norman2019/`) |
|---|---|---|
| headline (`fit_on: train`) | no_change, train_mean, additive, additive_fallback, linear | `20261213T205622Z_157036f5` |
| headline | GEARS seeds 1, 2, 3 | `20261213T210307Z_157036f5`, `20261213T210336Z_157036f5`, `20261213T210408Z_157036f5` |
| headline | linear_scgpt_gene / _pert / _both (+ train_mean, additive, linear) | `20261213T210434Z_13ac81e8` |
| sensitivity (`fit_on: train_val`) | baselines | `20261213T211310Z_299d738c` |
| sensitivity | GEARS seeds 1, 2, 3 (same predictions) | `20261213T211327Z_299d738c`, `20261213T211332Z_299d738c`, `20261213T211336Z_299d738c` |
| sensitivity | scGPT-embedding linear models | `20261213T211337Z_489d1769` |

Every per-perturbation value of these runs equals that of the corresponding
earlier run (`20261211T2205-2221Z`, code `38ca5a0`; max difference 0); the
v0.2.0 runs add `additive_fallback` and the `fit_seen` column. The baseline
run used a copy of `configs/norman2019-baselines.yaml` whose only change is
`prepared_dir`, pointed at an empty cache so that preparation CPU time is
measured from scratch (the config hash ignores cache locations; the script
writes the copy into its log directory and checks that the rebuilt
`split.json` files equal the cached ones). GEARS was trained once per seed
with `models/gears` (cell-gears 0.1.2, CPU, GEARS defaults, 20 epochs; runner
commit `257b62b` plus uncommitted runner changes later committed in
`62bd253`, recorded in each sidecar) and scored with `scfmbench evaluate
--means`. The three `linear` / `train_mean` / `additive` results in the
scGPT-embedding run are identical per perturbation to those of the baseline
run.

Reproduce the tables (the scGPT-embedding run repeats three baselines, so
`--allow-mixed` is needed to keep one copy of each):

```bash
R=results/norman2019
uv run scfmbench report $R/20261213T205622Z_157036f5 $R/20261213T210307Z_157036f5 \
  $R/20261213T210336Z_157036f5 $R/20261213T210408Z_157036f5 \
  $R/20261213T210434Z_13ac81e8 --allow-mixed --by fit_seen \
  --metric pearson_delta --metric pearson_delta_top20de --metric mse_top20de \
  --metric systema_pearson_delta --metric centroid_accuracy \
  --metric de_overlap_at_k --metric de_average_precision --show-defined
uv run scfmbench compare $R/20261213T205622Z_157036f5 $R/20261213T210307Z_157036f5 \
  $R/20261213T210336Z_157036f5 $R/20261213T210408Z_157036f5 \
  --a additive --b gears --by fit_seen --metric pearson_delta --gene-bootstrap
```

Without `--by fit_seen` the tables use GEARS' own subgroup labels.

## GEARS training: best epoch per seed

GEARS keeps the epoch with the lowest validation top-20-DE MSE.

| Seed | Best epoch | Val top-20-DE MSE (best) | Val cells | Negative predicted means |
|---|---|---|---|---|
| 1 | 1 | 0.1404 | 12,837 | 30.7% |
| 2 | 10 | 0.0756 | 4,809 | 2.7% |
| 3 | 7 | 0.0807 | 13,069 | 3.0% |

On seed 1 the validation MSE never went below its epoch-1 value (range
0.145-0.183 over epochs 2-20, while train MSE fell from 0.097 to
0.050-0.065), so
the kept model had one epoch of training. Its predicted means are the least
trained of the three (30.7% negative entries). Seed 1 still scores close to
seeds 2-3 on test (Pearson Δ 0.549 vs 0.563 / 0.609), so it is kept as GEARS'
own selection rule chose it. The full curves are in each result's `notes`.

The learning rate is halved after every epoch (`StepLR(step_size=1,
gamma=0.5)`, GEARS' default): below 1e-5 from epoch 8, so later epochs change
the model very little. GEARS' predicted means are scored as they are; the
negative entries are not clipped (clipping happens only in the synthetic cells
used by cell-eval). Each seed was trained once (random, numpy and torch seeded
with the split seed), so no interval below includes training variability.

## Primary contrast: additive − GEARS, Pearson Δ, per fit-set subgroup

Declared on 2026-12-13, after the results were seen (PROTOCOL.md). Subgroups
count the target genes whose single perturbation is in the train set
(`fit_seen`). Paired over the same (perturbation, split seed) pairs.

| Subgroup | n pairs | additive | GEARS | additive − GEARS [95% CI] | per seed (1 / 2 / 3) | wins additive / GEARS | 95% CI, genes resampled |
|---|---:|---:|---:|---|---|---|---|
| `combo_fit_seen2` (both genes) | 39 | 0.931 | 0.697 | **+0.234** [+0.198, +0.277] | +0.314 / +0.251 / +0.136 | 39 / 0 | [+0.175, +0.329] |
| `combo_fit_seen1` (one gene) | 147 | 0.695 | 0.602 | **+0.094** [+0.054, +0.132] | +0.070 / +0.100 / +0.112 | 120 / 27 | [+0.009, +0.173] |
| `combo_fit_seen0` (no gene) | 39 | n/d | 0.555 | – | – | – | – |
| `single_fit_seen0` (unseen single) | 78 | n/d | 0.472 | – | – | – | – |

n/d: `additive` predicts no change when no target gene has a training single,
and a Pearson Δ of a zero change is undefined.

Null references for the same predictions (Q3 of PROTOCOL.md, Norman split 1):
ranking genes at random gives DE average precision about 0.12; ranking by the
true held-out shift (oracle) gives 0.78. On `combo_fit_seen2` the DE average
precision is 0.715 for `additive` and 0.551 for GEARS. No oracle ceiling for
Pearson Δ (for example a half-split replicate of the measured profiles) was
computed.

**The full test set.** The headline is conditional on at least one gene with a
training single. Secondary rows, same pairing:

| Comparison (Pearson Δ) | n pairs | A | GEARS | A − GEARS [95% CI] | per seed | wins A / GEARS | genes resampled |
|---|---:|---:|---:|---|---|---|---|
| `additive`, pairs with ≥ 1 gene in the fit set (= `all_common`) | 186 | 0.747 | 0.620 | +0.127 [+0.092, +0.159] | +0.132 / +0.134 / +0.115 | 159 / 27 | [+0.058, +0.197] |
| `additive`, all 303, undefined values scored as 0 | 303 | 0.458 | 0.574 | −0.115 [−0.158, −0.072] | −0.122 / −0.090 / −0.133 | 164 / 139 | – |
| `additive_fallback` (post hoc), all 303 | 303 | 0.706 | 0.574 | +0.132 [+0.118, +0.147] | +0.163 / +0.117 / +0.117 | 267 / 36 | [+0.106, +0.160] |
| `additive_fallback`, `combo_fit_seen0` (descriptive) | 39 | 0.634 | 0.555 | +0.078 [+0.045, +0.108] | +0.096 / +0.071 / +0.068 | 33 / 6 | [−0.003, +0.131] |
| `additive_fallback` = `train_mean`, `single_fit_seen0` | 78 | 0.552 | 0.472 | +0.079 [+0.053, +0.104] | +0.120 / +0.041 / +0.077 | 62 / 16 | [+0.050, +0.105] |

Where no gene has a training single, `additive_fallback` predicts
`control + 2 × (train_mean − control)` for a pair and `train_mean` for a
single; its Pearson Δ there equals that of `train_mean`. With GEARS' own
labels (a gene counts as seen if its single is in train or validation), the
`combo_seen2` difference is +0.221 [+0.182, +0.267] (n = 54; `additive`
0.870, GEARS 0.649, wins 53 / 1); 15 of those 54 pairs have a gene whose
single is only in validation, which the train-only fit does not see.

## Accuracy by fit-set subgroup (mean over 3 seeds)

Pearson Δ, top-20-DE Pearson Δ and DE recovery are undefined for a zero
predicted change (`no_change` everywhere, `additive` where no gene has a
training single), shown as `–`, or with `(k/n)` defined (perturbation, seed)
pairs. 95% intervals: `scfmbench report` (commands above). Subgroups with 12-14
pairs per split (`combo_fit_seen0`) and the `combo_fit_seen2` group (9-15 per
split) are small; `combo_fit_seen0` is descriptive only.

**combo_fit_seen2** (n = 39, 9-15 per split)

| predictor | Pearson Δ | Pearson Δ top-20 DE | MSE top-20 DE | Systema Pearson Δ | centroid acc. | DE overlap@k | DE AP |
|---|---|---|---|---|---|---|---|
| additive | 0.931 | 0.930 | 0.035 | 0.866 | 0.993 | 0.645 | 0.715 |
| additive_fallback | 0.931 | 0.930 | 0.035 | 0.866 | 0.993 | 0.645 | 0.715 |
| gears | 0.697 | 0.818 | 0.112 | 0.472 | 0.762 | 0.525 | 0.551 |
| linear_scgpt_pert | 0.829 | 0.886 | 0.073 | 0.682 | 0.898 | 0.612 | 0.641 |
| linear_scgpt_both | 0.676 | 0.850 | 0.208 | 0.335 | 0.576 | 0.478 | 0.513 |
| linear | 0.764 | 0.835 | 0.154 | 0.399 | 0.631 | 0.605 | 0.641 |
| linear_scgpt_gene | 0.667 | 0.761 | 0.262 | 0.099 | 0.448 | 0.516 | 0.548 |
| train_mean | 0.648 | 0.613 | 0.297 | -0.295 | 0.367 | 0.581 | 0.621 |
| no_change | – | – | 0.396 | -0.295 | 0.353 | – | – |

**combo_fit_seen1** (n = 147, 44-52 per split)

| predictor | Pearson Δ | Pearson Δ top-20 DE | MSE top-20 DE | Systema Pearson Δ | centroid acc. | DE overlap@k | DE AP |
|---|---|---|---|---|---|---|---|
| additive | 0.695 | 0.720 | 0.132 | 0.489 | 0.741 | 0.543 | 0.567 |
| additive_fallback | 0.745 | 0.720 | 0.098 | 0.560 | 0.815 | 0.547 | 0.581 |
| gears | 0.602 | 0.650 | 0.130 | 0.311 | 0.686 | 0.470 | 0.473 |
| linear_scgpt_pert | 0.654 | 0.681 | 0.140 | 0.465 | 0.729 | 0.535 | 0.542 |
| linear_scgpt_both | 0.584 | 0.707 | 0.214 | 0.229 | 0.532 | 0.445 | 0.453 |
| linear | 0.598 | 0.578 | 0.206 | 0.184 | 0.545 | 0.526 | 0.544 |
| linear_scgpt_gene | 0.566 | 0.575 | 0.242 | 0.016 | 0.467 | 0.480 | 0.486 |
| train_mean | 0.588 | 0.556 | 0.242 | -0.149 | 0.436 | 0.515 | 0.538 |
| no_change | – | – | 0.324 | -0.149 | 0.443 | – | – |

**combo_fit_seen0** (n = 39, 12-14 per split)

| predictor | Pearson Δ | Pearson Δ top-20 DE | MSE top-20 DE | Systema Pearson Δ | centroid acc. | DE overlap@k | DE AP |
|---|---|---|---|---|---|---|---|
| additive | – | – | 0.366 | -0.212 | 0.427 | – | – |
| additive_fallback | 0.634 | 0.623 | 0.213 | 0.212 | 0.524 | 0.558 | 0.584 |
| gears | 0.555 | 0.589 | 0.223 | 0.148 | 0.497 | 0.485 | 0.485 |
| linear_scgpt_pert | 0.536 | 0.471 | 0.300 | 0.073 | 0.507 | 0.545 | 0.543 |
| linear_scgpt_both | 0.575 | 0.602 | 0.297 | 0.000 | 0.465 | 0.495 | 0.497 |
| linear | 0.563 | 0.486 | 0.302 | -0.099 | 0.454 | 0.551 | 0.571 |
| linear_scgpt_gene | 0.600 | 0.568 | 0.296 | -0.131 | 0.437 | 0.524 | 0.537 |
| train_mean | 0.634 | 0.623 | 0.273 | -0.212 | 0.445 | 0.558 | 0.584 |
| no_change | – | – | 0.366 | -0.212 | 0.427 | – | – |

**single_fit_seen0** (n = 78, 26-26 per split)

| predictor | Pearson Δ | Pearson Δ top-20 DE | MSE top-20 DE | Systema Pearson Δ | centroid acc. | DE overlap@k | DE AP |
|---|---|---|---|---|---|---|---|
| additive | – | – | 0.194 | 0.159 | 0.705 | – | – |
| additive_fallback | 0.552 | 0.441 | 0.146 | 0.159 | 0.699 | 0.491 | 0.497 |
| gears | 0.472 | 0.513 | 0.132 | 0.144 | 0.739 | 0.422 | 0.406 |
| linear_scgpt_pert | 0.494 | 0.436 | 0.156 | 0.123 | 0.716 | 0.487 | 0.476 |
| linear_scgpt_both | 0.527 | 0.500 | 0.152 | 0.144 | 0.719 | 0.457 | 0.445 |
| linear | 0.482 | 0.442 | 0.160 | 0.188 | 0.720 | 0.486 | 0.491 |
| linear_scgpt_gene | 0.508 | 0.456 | 0.156 | 0.178 | 0.714 | 0.467 | 0.468 |
| train_mean | 0.552 | 0.441 | 0.146 | 0.159 | 0.699 | 0.491 | 0.497 |
| no_change | – | – | 0.194 | 0.159 | 0.705 | – | – |

## All test perturbations, and `all_common` (secondary)

`all` averages each predictor over its own defined perturbations, so for
`additive` it skips the subgroups where it is undefined. `all_common`
averages, per split seed and metric, over the perturbations where every
predictor with a defined value is defined: for Pearson Δ, top-20-DE Pearson Δ
and DE recovery these are the 186 pairs where `additive` is defined, which
favours `additive`; for MSE, Systema Pearson Δ and centroid accuracy all 303.

**all** (n = 303, 97-106 per split)

| predictor | Pearson Δ | Pearson Δ top-20 DE | MSE top-20 DE | Systema Pearson Δ | centroid acc. | DE overlap@k | DE AP |
|---|---|---|---|---|---|---|---|
| additive | 0.747 (186/303) | 0.769 (186/303) | 0.165 | 0.364 | 0.725 | 0.565 (186/303) | 0.598 (186/303) |
| additive_fallback | 0.706 | 0.667 | 0.117 | 0.451 | 0.772 | 0.547 | 0.577 |
| gears | 0.574 | 0.630 | 0.141 | 0.264 | 0.685 | 0.466 | 0.466 |
| linear_scgpt_pert | 0.620 | 0.619 | 0.156 | 0.353 | 0.720 | 0.533 | 0.537 |
| linear_scgpt_both | 0.581 | 0.661 | 0.208 | 0.191 | 0.581 | 0.458 | 0.464 |
| linear | 0.585 | 0.568 | 0.200 | 0.177 | 0.594 | 0.529 | 0.546 |
| linear_scgpt_gene | 0.568 | 0.570 | 0.229 | 0.051 | 0.529 | 0.486 | 0.496 |
| train_mean | 0.592 | 0.545 | 0.229 | -0.094 | 0.500 | 0.523 | 0.543 |
| no_change | – | – | 0.306 | -0.094 | 0.500 | – | – |

**all_common** (n = 303, 97-106 per split)

| predictor | Pearson Δ | Pearson Δ top-20 DE | MSE top-20 DE | Systema Pearson Δ | centroid acc. | DE overlap@k | DE AP |
|---|---|---|---|---|---|---|---|
| additive | 0.747 (186/303) | 0.769 (186/303) | 0.165 | 0.364 | 0.725 | 0.565 (186/303) | 0.598 (186/303) |
| additive_fallback | 0.785 (186/303) | 0.769 (186/303) | 0.117 | 0.451 | 0.772 | 0.568 (186/303) | 0.608 (186/303) |
| gears | 0.620 (186/303) | 0.688 (186/303) | 0.141 | 0.264 | 0.685 | 0.480 (186/303) | 0.487 (186/303) |
| linear_scgpt_pert | 0.690 (186/303) | 0.727 (186/303) | 0.156 | 0.353 | 0.720 | 0.550 (186/303) | 0.562 (186/303) |
| linear_scgpt_both | 0.604 (186/303) | 0.741 (186/303) | 0.208 | 0.191 | 0.581 | 0.451 (186/303) | 0.465 (186/303) |
| linear | 0.632 (186/303) | 0.636 (186/303) | 0.200 | 0.177 | 0.594 | 0.542 (186/303) | 0.563 (186/303) |
| linear_scgpt_gene | 0.586 (186/303) | 0.618 (186/303) | 0.229 | 0.051 | 0.529 | 0.487 (186/303) | 0.498 (186/303) |
| train_mean | 0.600 (186/303) | 0.572 (186/303) | 0.229 | -0.094 | 0.500 | 0.528 (186/303) | 0.554 (186/303) |
| no_change | – | – | 0.306 | -0.094 | 0.500 | – | – |

## GEARS' own subgroup labels (secondary)

For comparison with GEARS and later papers. Pearson Δ and top-20-DE MSE:

pearson_delta
| predictor | combo_seen2 (n=54) | combo_seen1 (n=146) | combo_seen0 (n=25) | unseen_single (n=78) |
|---|---|---|---|---|
| additive | 0.870 | 0.698 | – | – |
| additive_fallback | 0.866 | 0.741 | 0.631 | 0.552 |
| gears | 0.649 | 0.605 | 0.546 | 0.472 |
| linear_scgpt_pert | 0.758 | 0.646 | 0.579 | 0.494 |
| linear_scgpt_both | 0.620 | 0.594 | 0.586 | 0.527 |
| linear | 0.716 | 0.593 | 0.555 | 0.482 |
| linear_scgpt_gene | 0.613 | 0.577 | 0.601 | 0.508 |
| train_mean | 0.589 | 0.608 | 0.631 | 0.552 |
| no_change | – | – | – | – |

mse_top20de
| predictor | combo_seen2 (n=54) | combo_seen1 (n=146) | combo_seen0 (n=25) | unseen_single (n=78) |
|---|---|---|---|---|
| additive | 0.051 | 0.155 | 0.402 | 0.194 |
| additive_fallback | 0.049 | 0.108 | 0.229 | 0.146 |
| gears | 0.117 | 0.135 | 0.244 | 0.132 |
| linear_scgpt_pert | 0.090 | 0.156 | 0.299 | 0.156 |
| linear_scgpt_both | 0.208 | 0.221 | 0.317 | 0.152 |
| linear | 0.158 | 0.213 | 0.342 | 0.160 |
| linear_scgpt_gene | 0.248 | 0.245 | 0.330 | 0.156 |
| train_mean | 0.280 | 0.242 | 0.299 | 0.146 |
| no_change | 0.367 | 0.327 | 0.402 | 0.194 |

## What the secondary comparisons show

Paired over all 303 test perturbations (`compare`, stratified bootstrap):

- **GEARS against the trained linear models and the mean.** GEARS beats
  `linear` and `train_mean` on 4 of the 7 metrics: top-20-DE MSE (−0.059
  [−0.075, −0.044] and −0.088 [−0.105, −0.072]), top-20-DE Pearson Δ (+0.062
  [+0.021, +0.104] and +0.085 [+0.052, +0.119]), Systema Pearson Δ (+0.087
  [+0.040, +0.136] and +0.358 [+0.293, +0.422]) and centroid accuracy (+0.091
  [+0.058, +0.123] and +0.185 [+0.154, +0.216]). It loses on DE overlap and DE
  average precision, and is level with or below them on Pearson Δ over all
  genes (−0.011 [−0.035, +0.014] and −0.019 [−0.036, −0.000]). Its top-20-DE
  MSE (0.141) is the lowest of every arm except the post hoc
  `additive_fallback` (0.117; difference −0.024 [−0.035, −0.013]); the plain
  `additive` is 0.165 on all and 0.132 on `combo_fit_seen1` (GEARS 0.130).
- **Against `linear_scgpt_pert`** GEARS is better only on top-20-DE MSE
  (−0.016 [−0.029, −0.003]); `linear_scgpt_pert` is better on Pearson Δ,
  Systema Pearson Δ, centroid accuracy and DE recovery.
- **`linear_scgpt_both`** (scGPT embeddings on both sides) has the highest
  top-20-DE Pearson Δ of any non-additive model (0.741 on `all_common`, 0.661
  on all; GEARS 0.688 and 0.630) but DE average precision level with or below
  GEARS (0.464 vs 0.466 on all, 0.465 vs 0.487 on `all_common`) and Pearson Δ
  0.581.
- **Unseen single genes (`single_fit_seen0`, 26 per split).** No model beats
  `train_mean` on Pearson Δ over all genes (GEARS −0.079 [−0.104, −0.053],
  `linear` −0.069 [−0.124, −0.021], `linear_scgpt_both` −0.024 [−0.041,
  −0.008]). This holds for that metric only: GEARS beats `train_mean` on
  top-20-DE Pearson Δ (+0.072 [+0.016, +0.131]) and centroid accuracy (+0.041
  [+0.017, +0.068]), with lower top-20-DE MSE that is not significant (−0.014
  [−0.033, +0.001]); `linear_scgpt_both` also beats it on top-20-DE Pearson Δ
  (+0.059 [+0.014, +0.110]).
- **Systema Pearson Δ of `train_mean` and `no_change`** is identical (−0.094
  on all): `train_mean` includes the control profile in its average, so its
  difference from the Systema reference (the mean of the training
  perturbations) is a positive multiple of the `no_change` difference, and a
  correlation ignores the scale.
- **Centroid accuracy** compares each prediction with every other test
  perturbation of its split, from all subgroups, so per-subgroup values also
  depend on the other subgroups.
- **DE recovery.** GEARS recovers fewer held-out DE genes than every baseline
  with a defined value (DE AP 0.466 on all against 0.543 for `train_mean` and
  0.577 for `additive_fallback`; random ranking about 0.12, oracle about 0.78).

## Interval sensitivity: resampling genes instead of perturbations

A pair shares each target gene with other test perturbations, so the
perturbation bootstrap may be too narrow. Resampling target genes (a pair
weighted by the product of its genes' multiplicities, shared across seeds;
`compare --gene-bootstrap`) gives:

| Comparison | Metric, subgroup | A − B | perturbations resampled | genes resampled |
|---|---|---|---|---|
| additive − GEARS | Pearson Δ, `combo_fit_seen2` | +0.234 | [+0.198, +0.277] | [+0.175, +0.329] |
| additive − GEARS | Pearson Δ, `combo_fit_seen1` | +0.094 | [+0.054, +0.132] | [+0.009, +0.173] |
| additive − GEARS | Pearson Δ, `all_common` | +0.127 | [+0.092, +0.159] | [+0.058, +0.197] |
| additive − GEARS | top-20-DE MSE, all | +0.025 | [+0.011, +0.040] | [−0.009, +0.055] |
| additive − GEARS | top-20-DE Pearson Δ, `all_common` | +0.081 | [+0.034, +0.128] | [−0.016, +0.201] |
| additive − GEARS | centroid accuracy, all | +0.040 | [+0.014, +0.067] | [−0.024, +0.113] |
| linear_scgpt_pert − GEARS | top-20-DE MSE, all | +0.016 | [+0.003, +0.029] | [−0.013, +0.044] |
| linear_scgpt_pert − GEARS | Pearson Δ, all | +0.047 | [+0.023, +0.069] | [−0.002, +0.088] |

The primary contrast keeps intervals above 0 in both subgroups (barely on
`combo_fit_seen1`). Several secondary results lose significance under gene
resampling: `additive`'s higher top-20-DE MSE than GEARS, GEARS' lower MSE
than `linear_scgpt_pert`, and `additive`'s advantage on top-20-DE Pearson Δ
and centroid accuracy.

## Compute

All on CPU (Apple arm64 laptop), GPU hours 0. CPU time is process user +
system time over all threads (`getrusage`), the same definition for GEARS and
the baselines. Ranges are over the 3 seeds.

| Predictor | CPU fit + predict / seed | Parameters | Fit wall / seed | Predict wall | Peak RSS of the process (GiB) |
|---|---|---|---|---|---|
| gears | 61,336-63,523 s (17.0-17.6 h) | 2,293,016 | 20,692-21,214 s (5.7-5.9 h) | 47-58 s | 9.2-12.9 |
| linear_scgpt_gene / _pert / _both | 0.13-0.60 s | – | 0.04-0.12 s | 0.003-0.022 s | 6.9 |
| linear | 0.014-0.167 s | – | 0.012-0.014 s | 0.002 s | 10.0-12.2 |
| additive_fallback | 0.004-0.051 s | – | 0.003-0.005 s | < 0.001 s | 10.0-12.2 |
| additive | 0.003-0.039 s | – | 0.003 s | < 0.002 s | 10.0-12.2 |
| train_mean | 0.002 s | – | 0.002 s | < 0.001 s | 9.8-12.2 |
| no_change | 0.001 s | – | 0.001 s | < 0.001 s | 9.6-12.2 |
| *shared: split preparation* | 17.8-18.7 s per split (empty cache) | | | | |

What each number covers:

- **Baselines**: fit + predict only. Below 0.1 s the CPU time is dominated by
  thread start-up and varies tenfold between seeds (`additive` 0.003-0.039 s
  while its wall time is 3-4 ms), so ratios against it are rough. Preparing a
  split (loading, normalisation, split, gene selection, pseudobulks) cost
  17.8-18.7 CPU s per split, shared by every baseline and seed on that split;
  GEARS used the same prepared data through `export-split`. The real-cell DE
  table for cell-eval and DE recovery (computed once per split) is not
  included. Peak RSS is the process high-water mark of the whole run
  (preparation and cell-eval included). The whole baseline run (3 splits from
  an empty cache, 15 fits, 15 cell-eval runs) took 402 s wall, 780 CPU s and
  13.1 GB; the scGPT-embedding run (cached splits, 18 fits and cell-eval
  runs) 515 s wall, 916 CPU s and 7.4 GB.
- **GEARS**: CPU time of the whole GEARS runner process (GEARS'
  preprocessing, 20 training epochs, prediction, cell synthesis), excluding
  sc-fm-bench's `prepare`/`export-split`; fit and predict CPU are not
  reported separately. The 3 seeds trained in parallel on the same laptop, so
  their wall times overlap and contend for cores.
- **Ratios.** Per seed, GEARS used 61,300-63,500 CPU s. That is about 1.6
  million times the largest `additive` fit + predict CPU time (0.039 s), and
  about 3,400 times the CPU of preparing one split (18 s), the cost the
  baselines cannot avoid. The ratio against `linear` (0.014-0.167 s) ranges
  from about 370,000 to 4.5 million.

GEARS `fit_seconds` uses a monotonic clock that stops while macOS sleeps;
`/usr/bin/time` real time was 39,336-39,841 s (11 h) per seed because the
laptop slept about 5 h during epochs 4-5. Scoring one GEARS seed (`evaluate`,
cell-eval included) took 29-32 s wall and 8.7-10.2 GB.

## Sensitivity: baselines fitted on train + validation

`configs/*-trainval.yaml` (the setting of the first runs): baselines see the
validation singles as well; GEARS' predictions are the same. Pearson Δ,
fit-set subgroups (counted against train + val, which equal GEARS' labels):

| Predictor | all | `all_common` | `combo_fit_seen2` (54) | `combo_fit_seen1` (146) | `combo_fit_seen0` (25) | `single_fit_seen0` (78) |
|---|---:|---:|---:|---:|---:|---:|
| additive | 0.746 (200/303) | 0.746 | 0.916 | 0.682 | – | – |
| additive_fallback | 0.718 | 0.794 | 0.916 | 0.748 | 0.625 | 0.549 |
| gears | 0.574 | 0.616 | 0.649 | 0.605 | 0.546 | 0.472 |
| linear_scgpt_pert | 0.629 | 0.692 | 0.811 | 0.648 | 0.590 | 0.488 |
| linear_scgpt_both | 0.583 | 0.606 | 0.643 | 0.593 | 0.584 | 0.525 |
| linear | 0.586 | 0.631 | 0.732 | 0.594 | 0.516 | 0.482 |
| linear_scgpt_gene | 0.569 | 0.589 | 0.618 | 0.579 | 0.586 | 0.507 |
| train_mean | 0.592 | 0.602 | 0.590 | 0.608 | 0.625 | 0.549 |

Primary contrast in this setting: `combo_fit_seen2` +0.267 [+0.230, +0.312]
(54 / 0 wins; per seed +0.358 / +0.250 / +0.194), `combo_fit_seen1` +0.077
[+0.034, +0.118] (115 / 31; genes resampled [−0.012, +0.154]). The earlier
headline value 0.916 for `additive` on `combo_seen2` came from this setting;
with the train-only fit it is 0.870 on GEARS' `combo_seen2` and 0.931 on the
39 pairs whose two singles are both in the train set.

## Sanity checks

- **GEARS' own test metric.** At the end of training GEARS logs the top-20-DE
  MSE of the kept model on its test loader: 0.1325 / 0.1597 / 0.1313 (seeds
  1-3). Our `mse_top20de` on the same predictions is 0.132 / 0.158 / 0.131.
  GEARS selects its DE genes with its own `rank_genes_groups`, we use a Welch
  t-test, so exact equality is not expected; the agreement to about 0.002
  confirms that predictions are mapped to the right perturbations and genes.
- **Qualitative agreement with Ahlmann-Eltze, Huber & Anders (Nat Methods
  2025).** The paper finds that on Norman double perturbations the additive
  baseline is not beaten by GEARS or the foundation models, and that on
  unseen single perturbations no deep model clearly beats the mean or linear
  baselines on its Pearson Δ. Both patterns hold here for Pearson Δ; on unseen
  singles GEARS is better than `train_mean` on top-20-DE Pearson Δ and
  centroid accuracy (above).

## Comparison with published numbers

No published value can be checked numerically against this protocol.

- **GEARS paper (Roohani, Huang & Leskovec, Nat Biotechnol 2024).** Norman
  results are reported only as plots: top-20-DE MSE normalised to a
  reference model. The DE-gene selection behind the metric is not specified
  in the paper, and the `simulation` split with its subgroups exists only in
  the GEARS code. Qualitatively, GEARS beats `no_change` and `train_mean` on
  top-20-DE MSE in every GEARS subgroup here, as the paper reports for its
  no-perturbation baseline.
- **Ahlmann-Eltze, Huber & Anders (Nat Methods 2025).** Their Norman protocol
  (double perturbations only, other split, gene set and metrics) is not
  comparable with the tables above; it is reproduced as a second protocol
  below.

Differences that would move any comparison: 3 seeds instead of 5,
scPerturb cells (111,445) instead of GEARS' file (91,205), 5,000
dispersion-selected HVGs, and our DE-gene definition.

## Linear models with scGPT embeddings

Config `configs/norman2019-scgpt-embeddings.yaml` (same splits, seeds 1-3,
fit on train). Replacing the PCA gene embedding with scGPT's pretrained gene
embedding (the paper's `lpm_scgptGeneEmb` arm, `linear_scgpt_gene`) does not
improve the linear model: Pearson Δ 0.568 against 0.585 for `linear` on all,
Systema Pearson Δ 0.051 against 0.177, DE average precision 0.496 against
0.546. Using scGPT embeddings for the perturbation (`linear_scgpt_pert`, not a
paper arm) gives the best non-additive model on pairs (`combo_fit_seen2`
Pearson Δ 0.829, top-20-DE MSE 0.073, centroid accuracy 0.898; `additive`
0.931, 0.035, 0.993). Embeddings on both sides (`linear_scgpt_both`) give the
highest top-20-DE Pearson Δ among non-additive models but low DE recovery
(above). On unseen singles none of them beats `train_mean` on Pearson Δ. The
ridge penalty is kept at 0.1 for fidelity and is not tuned for
512-dimensional embeddings; the one-off embedding export (about 5 CPU s) and
scGPT pretraining are not counted.

## Caveats

- 3 split seeds, one GEARS training run each. Intervals cover the choice of
  test perturbations within these splits, not training variability.
- `combo_fit_seen0` has 12-14 pairs per split and is descriptive only;
  `combo_fit_seen2` has 9-15.
- Fit-set subgroups, `additive_fallback`, the gene-level bootstrap and the
  primary-contrast declaration were added after the results were seen.
- GEARS ran with default settings on a laptop CPU; on seed 1 its selection
  rule kept the epoch-1 model. GEARS is scored on its raw predicted means
  (negative values not clipped).
- cell-eval metrics derived from predicted-cell DE are `n/c` for every model
  here (all are mean-only).

## Second protocol: Ahlmann-Eltze double perturbations

Protocol of Ahlmann-Eltze, Huber & Anders (Nat Methods 2025), see
`docs/METHODS.md` §6: all singles + half of the doubles for training, the
other 62 doubles held out (paper `test` + `val`), split seeds 1-5, L2 and
Pearson Δ on the 1,000 most expressed control genes, mean over the
5 x 62 = 310 held-out doubles (paper figure) or of the 5 x 31 `test`
doubles. Baselines only; GEARS not trained yet.

### Runs

| Data | Config | Result directory | Code |
|---|---|---|---|
| scFoundation copy (paper's data) | `configs/norman2019-ahlmann-eltze.yaml` | `results/norman2019_scfoundation/20261213T211352Z_044c7765` | `0f6599b` |
| scPerturb (ours) | `configs/norman2019-ahlmann-eltze-scperturb.yaml` | `results/norman2019/20261210T183916Z_c2ff11f3` | `536735c` |

Both runs are from clean checkouts and complete (4 predictors x 5 seeds, 62
scored doubles each, no notes). The scFoundation-copy run was repeated for
v0.2.0 at `0f6599b`: every metric and per-perturbation value equals the
`536735c` run (`20261210T183901Z_044c7765`, max difference 0), so the exact
reproduction below still holds. The scPerturb run is the `536735c` run; the
scoring code of this protocol has not changed since. Both `536735c` runs
reproduced the earlier runs from the uncommitted tree
(`20261210T174832Z_044c7765`, `20261210T175134Z_c2ff11f3`, since deleted)
exactly.

```bash
uv run scfmbench run --config configs/norman2019-ahlmann-eltze.yaml
uv run scfmbench run --config configs/norman2019-ahlmann-eltze-scperturb.yaml
```

The split equals the paper's for all 5 seeds on both copies: the held-out
`test` and `val` sets match the paper's Source Data
(`suppl-pearson_delta_performance.xlsx`, Panel A) exactly.

### Ours vs published

Published values are recomputed from the paper's Source Data
(`41592_2025_2772_MOESM3_ESM.xlsx` = `source_data/perturbation_prediction.xlsx`,
Panel A, `norman_from_scfoundation`): mean of the 5 per-seed means, SD over
seeds. Primary target: the paper's `test` doubles only (31 per seed, our
subgroup `ae_test`). The paper's figure pools `test` and `val`
(`double_perturbation_analysis.Rmd` L171-172); that pooled mean (62 per
seed, our `all`) is the secondary target and gives the often-quoted
4.096 / 0.631, 2.766 / 0.892 and 5.616.

`test` doubles (primary), mean (SD over 5 seeds):

| Predictor | Published L2 | Published Pearson Δ | scFoundation copy: L2 | Pearson Δ | scPerturb: L2 | Pearson Δ |
|---|---:|---:|---:|---:|---:|---:|
| no_change | 5.828 (0.349) | NA | **5.828** (0.349) | NA | 5.369 (0.322) | NA |
| additive | 2.795 (0.137) | 0.892 (0.013) | **2.795** (0.137) | **0.892** (0.013) | 2.572 (0.119) | 0.893 (0.015) |
| GEARS | 4.114 (0.803) | 0.647 (0.074) | not run | | not run | |
| scGPT | 4.726 (0.283) | 0.541 (0.048) | not run | | not run | |
| train_mean | – | – | 4.389 (0.255) | 0.625 (0.063) | 4.069 (0.244) | 0.623 (0.067) |
| linear (`sum_embeddings`) | – | – | 4.253 (0.115) | 0.696 (0.047) | 3.952 (0.118) | 0.689 (0.049) |

`test` + `val` pooled (secondary), mean (SD over 5 seeds):

| Predictor | Published L2 | Published Pearson Δ | scFoundation copy: L2 | Pearson Δ | scPerturb: L2 | Pearson Δ |
|---|---:|---:|---:|---:|---:|---:|
| no_change | 5.616 (0.202) | NA | **5.616** (0.202) | NA | 5.160 (0.177) | NA |
| additive | 2.766 (0.142) | 0.892 (0.009) | **2.766** (0.142) | **0.892** (0.009) | 2.536 (0.124) | 0.893 (0.009) |
| GEARS | 4.096 (0.803) | 0.631 (0.043) | not run | | not run | |
| scGPT | 4.616 (0.270) | 0.527 (0.056) | not run | | not run | |
| train_mean | – | – | 4.279 (0.158) | 0.610 (0.035) | 3.954 (0.137) | 0.607 (0.036) |
| linear (`sum_embeddings`) | – | – | 4.132 (0.089) | 0.692 (0.030) | 3.810 (0.081) | 0.688 (0.029) |

`train_mean` and `linear` are not run on doubles in the paper.

**L2 definition.** The paper's L2 is the Euclidean distance,
`sqrt(sum((prediction - observed)^2))` (`double_perturbation_analysis.Rmd`
L142), not the sum of squares: the Source Data `l2` column equals our
`ae_l2` to 8e-6 for every double, while our squared value differs from it by
up to 130.

On the paper's data the reproduction is exact per perturbation, not only on
average: for all 310 (seed, double) pairs our `ae_l2` and
`ae_pearson_delta` of `additive` and `no_change` differ from the Source Data
by at most 8e-6 and 2e-6, and our `ae_test` / `ae_val` labels equal the
Source Data's `test` / `val` (float32 vs R double precision).

**Why scPerturb gives lower L2 with the same split.** Pearson Δ is
unchanged (0.893 vs 0.892), L2 drops by 7.6-8.3% for every predictor (pooled; 7.1-8.0% on `test`). The two
copies differ in cells (after exclusions scPerturb has 26% more cells and 63% more
control cells, so observed means are less noisy and L2, which includes the
noise of the observed mean, is smaller) and in the gene set (918 of the
1,000 top control genes are shared; scPerturb uses older symbols for 73 of
its top genes and has 15,602 genes the scFoundation list lacks). The
normalisation is the same recipe on the shared cells (`docs/DATASETS.md`).
Which of the two dominates was not separated.

### Other metrics on this protocol (scFoundation copy)

Our metrics of §5 on the same predictions, computed on all 1,093 selected
genes: `additive` Pearson Δ 0.896, top-20-DE Pearson Δ 0.974, DE overlap@k
0.770; `linear` 0.694 / 0.797 / 0.698; `train_mean` 0.610 / 0.690 / 0.681.
The `ae_test` and `ae_val` subgroups give similar values (e.g. `additive` L2
2.795 vs 2.737), as expected for two random halves of the held-out doubles.

### Compute

CPU, Apple arm64 laptop. Fit + predict per seed is at most 0.013 CPU s for
every baseline (`linear` 0.008-0.013 s, the others 0.001-0.003 s).

- **First run (prepared data and real-DE tables built from scratch):** whole
  run (5 splits, 20 fits, DE recovery on) took 87 s wall and 7.3 GB peak RSS
  on the scFoundation copy, and 170 s and 9.2 GB on scPerturb. Preparing a
  split cost 8.9 and 21.8 CPU s.
- **Clean rerun at `536735c` (both caches reused, identical inputs):** 16 s
  wall and 4.9 GB, and 23 s and 8.9 GB; loading a cached split cost 1.7-1.9
  and 3.5-3.6 CPU s (`prepare_cpu_seconds`). The v0.2.0 rerun of the
  scFoundation copy (`0f6599b`, caches reused) took 14 s wall and 3.4 GB.

### GEARS on this protocol: cost estimate (not run)

Our GEARS runs on the GEARS split cost 17.0-17.6 CPU h per seed (5,000+
genes, about 91,000 training cells, 20 epochs, see "Compute" above).
Assuming similar cost per split on the paper's split:

- **on our prepared genes (1,093):** at most 5 splits x about 17 CPU h =
  about 87 CPU h (likely less, since cost grows with the number of genes);
- **as in the paper (all 19,264 genes, GEARS 0.0.2 fork used by
  scFoundation, model selected on `ae_val`):** cost grows roughly linearly
  with genes (an assumption, not measured), about 3.8x per epoch, so about 65 CPU h per split, about
  330 CPU h for 5 splits; the paper requested 80 GB of memory per job for
  this dataset (`run_perturbation_benchmark.R` L62), more than this laptop.

The GEARS export for this protocol needs `ae_val` as GEARS' validation set
(`docs/PREDICTION_CONTRACT.md`); the GEARS runner does not do that yet.
