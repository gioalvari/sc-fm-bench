# Results: Norman 2019, GEARS vs baselines

Status: first external model (GEARS, not a foundation model) scored next to the
four baselines. Numbers below are means over 3 seeds (seed = GEARS simulation
split seed 1, 2, 3); 95% bootstrap intervals are in the `report` output.

## Runs

| Predictor | Result directory | Code |
|---|---|---|
| baselines | `results/norman2019/20261210T135312Z_eef15ffc` | `61ef504` |
| gears, seed 1 | `results/norman2019/20261210T140205Z_eef15ffc` | `61ef504` |
| gears, seed 2 | `results/norman2019/20261210T140358Z_eef15ffc` | `61ef504` |
| gears, seed 3 | `results/norman2019/20261210T140513Z_eef15ffc` | `61ef504` |

All results were produced from a clean checkout of `61ef504`. They reproduce
the earlier runs (`20261209T172319Z_eef15ffc`, `20261210T130443Z_eef15ffc`,
from uncommitted trees) exactly: every metric agrees to within 2.2e-16 and the
per-perturbation tables are identical; only the compute records differ. The
baselines were run with a copy of the config whose only change is
`prepared_dir` (a fresh cache, so that preparation cost is measured; the
config hash ignores cache locations). The rebuilt split and real-DE caches
were byte-identical to the previous ones.

Reproduce the table:

```bash
uv run scfmbench report results/norman2019/20261210T135312Z_eef15ffc \
  results/norman2019/20261210T140205Z_eef15ffc \
  results/norman2019/20261210T140358Z_eef15ffc \
  results/norman2019/20261210T140513Z_eef15ffc \
  --metric pearson_delta --metric pearson_delta_top20de --metric mse_top20de \
  --metric systema_pearson_delta --metric centroid_accuracy \
  --metric de_overlap_at_k --metric de_average_precision --show-defined
```

GEARS was trained with `models/gears` (cell-gears 0.1.2, CPU, GEARS defaults,
20 epochs) and scored with `scfmbench evaluate --means` (pseudobulk metrics on
GEARS' predicted means, cell-eval on), as described in
[models/gears/README.md](../models/gears/README.md).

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

## Accuracy (mean over 3 seeds)

Pearson Δ metrics are undefined for a zero predicted delta (`no_change`
everywhere; `additive` on `unseen_single` and `combo_seen0`), shown as `–`.
The `all` row averages only defined values, so for `additive` it skips the
hardest subgroups; compare predictors on `all_common`.

**all**

| predictor | Pearson Δ | Pearson Δ top-20 DE | MSE top-20 DE | Systema Pearson Δ | centroid acc. | DE overlap@k | DE AP |
|---|---|---|---|---|---|---|---|
| gears | 0.574 | 0.630 | 0.141 | 0.264 | 0.685 | 0.466 | 0.466 |
| additive | 0.746 | 0.765 | 0.154 | 0.407 | 0.748 | 0.567 | 0.600 |
| linear | 0.586 | 0.581 | 0.201 | 0.185 | 0.593 | 0.527 | 0.545 |
| train_mean | 0.592 | 0.546 | 0.227 | -0.083 | 0.500 | 0.522 | 0.543 |
| no_change | – | – | 0.306 | -0.083 | 0.500 | – | – |

**all_common**

| predictor | Pearson Δ | Pearson Δ top-20 DE | MSE top-20 DE | Systema Pearson Δ | centroid acc. | DE overlap@k | DE AP |
|---|---|---|---|---|---|---|---|
| gears | 0.616 | 0.677 | 0.141 | 0.264 | 0.685 | 0.480 | 0.486 |
| additive | 0.746 | 0.765 | 0.154 | 0.407 | 0.748 | 0.567 | 0.600 |
| linear | 0.631 | 0.645 | 0.201 | 0.185 | 0.593 | 0.540 | 0.561 |
| train_mean | 0.602 | 0.572 | 0.227 | -0.083 | 0.500 | 0.530 | 0.555 |
| no_change | – | – | 0.306 | -0.083 | 0.500 | – | – |

**unseen_single** (26 perturbations)

| predictor | Pearson Δ | Pearson Δ top-20 DE | MSE top-20 DE | Systema Pearson Δ | centroid acc. | DE overlap@k | DE AP |
|---|---|---|---|---|---|---|---|
| gears | 0.472 | 0.513 | 0.132 | 0.153 | 0.739 | 0.422 | 0.406 |
| additive | – | – | 0.194 | 0.171 | 0.705 | – | – |
| linear | 0.482 | 0.440 | 0.160 | 0.209 | 0.718 | 0.486 | 0.492 |
| train_mean | 0.549 | 0.441 | 0.145 | 0.171 | 0.697 | 0.490 | 0.496 |
| no_change | – | – | 0.194 | 0.171 | 0.705 | – | – |

**combo_seen0** (12 perturbations over the 3 splits; 4-9 per split)

| predictor | Pearson Δ | Pearson Δ top-20 DE | MSE top-20 DE | Systema Pearson Δ | centroid acc. | DE overlap@k | DE AP |
|---|---|---|---|---|---|---|---|
| gears | 0.546 | 0.640 | 0.244 | 0.143 | 0.480 | 0.489 | 0.488 |
| additive | – | – | 0.402 | -0.192 | 0.431 | – | – |
| linear | 0.516 | 0.455 | 0.358 | -0.120 | 0.431 | 0.553 | 0.579 |
| train_mean | 0.625 | 0.672 | 0.300 | -0.192 | 0.433 | 0.560 | 0.591 |
| no_change | – | – | 0.402 | -0.192 | 0.431 | – | – |

**combo_seen1** (52)

| predictor | Pearson Δ | Pearson Δ top-20 DE | MSE top-20 DE | Systema Pearson Δ | centroid acc. | DE overlap@k | DE AP |
|---|---|---|---|---|---|---|---|
| gears | 0.605 | 0.651 | 0.135 | 0.291 | 0.670 | 0.473 | 0.476 |
| additive | 0.682 | 0.703 | 0.138 | 0.469 | 0.732 | 0.547 | 0.571 |
| linear | 0.594 | 0.589 | 0.215 | 0.141 | 0.535 | 0.529 | 0.547 |
| train_mean | 0.608 | 0.584 | 0.240 | -0.158 | 0.445 | 0.524 | 0.548 |
| no_change | – | – | 0.327 | -0.158 | 0.439 | – | – |

**combo_seen2** (19)

| predictor | Pearson Δ | Pearson Δ top-20 DE | MSE top-20 DE | Systema Pearson Δ | centroid acc. | DE overlap@k | DE AP |
|---|---|---|---|---|---|---|---|
| gears | 0.649 | 0.751 | 0.117 | 0.411 | 0.736 | 0.499 | 0.515 |
| additive | 0.916 | 0.926 | 0.032 | 0.860 | 0.995 | 0.620 | 0.679 |
| linear | 0.732 | 0.795 | 0.155 | 0.401 | 0.640 | 0.570 | 0.600 |
| train_mean | 0.590 | 0.545 | 0.279 | -0.189 | 0.397 | 0.548 | 0.576 |
| no_change | – | – | 0.367 | -0.189 | 0.406 | – | – |

Reading:

- GEARS has the lowest top-20-DE MSE overall (0.141 vs 0.154 additive) and on
  unseen singles and `combo_seen0`, where `additive` has nothing to add. On
  combinations it beats `train_mean` and `linear` on Systema Pearson Δ and
  centroid accuracy; on unseen singles its Systema Pearson Δ is the lowest
  (0.153 vs 0.171-0.209).
- `additive` beats GEARS on combinations with at least one seen gene, on
  every metric except top-20-DE MSE on `combo_seen1` (0.138 vs 0.135), and by
  a wide margin on `combo_seen2` (Pearson Δ 0.916 vs 0.649, MSE top-20 DE
  0.032 vs 0.117).
- GEARS recovers fewer held-out DE genes than every baseline with a defined
  value, `train_mean` included, in every subgroup (DE overlap@k 0.466 vs 0.522; random ranking
  about 0.12, oracle about 0.67, see PROTOCOL.md).

## Compute

All on CPU (Apple arm64 laptop), GPU hours 0. CPU time is process user +
system time over all threads (`getrusage`), the same definition for GEARS and
the baselines. Ranges are over the 3 seeds.

| Predictor | CPU fit + predict / seed (`cpu_hours`) | Parameters | Fit wall / seed | Predict wall | Peak RSS |
|---|---|---|---|---|---|
| gears | 17.0-17.6 h (mean 17.4 h) | 2,293,016 | 5.7-5.9 h | 47-58 s | 9.4-13.2 GB |
| linear | 0.22-0.28 s | – | 0.015-0.020 s | < 0.004 s | 5.7-6.2 GB |
| additive | 0.041-0.042 s | – | < 0.004 s | < 0.002 s | 5.7-6.2 GB |
| train_mean | 0.003-0.039 s | – | < 0.004 s | < 0.001 s | 5.7-6.2 GB |
| no_change | 0.002-0.003 s | – | < 0.003 s | < 0.001 s | 5.5-6.2 GB |
| *shared: split preparation* | 20.8-21.8 s per split (`prepare_cpu_seconds`) | | | | |

What each figure covers:

- **Baselines**: `cpu_hours` is fit + predict only. Preparing a split
  (loading, normalisation, split, gene selection, pseudobulks; cache rebuilt
  for this run) costs 20.8-21.8 CPU seconds and is shared by all predictors
  and seeds on that split; GEARS used the same prepared data through
  `export-split`. The real-cell DE table for cell-eval (computed once per
  split, cached) is not in `prepare_cpu_seconds`. The whole baseline run (3
  splits, 12 fits, 12 cell-eval runs) took 469 s wall and 801 CPU seconds,
  6.5 GB peak. Peak RSS is the process high-water mark, including
  preparation.
- **GEARS**: `cpu_hours` covers the whole GEARS runner process (GEARS'
  preprocessing, 20 training epochs, prediction, cell synthesis), excluding
  sc-fm-bench's `prepare`/`export-split`; fit and predict CPU are not
  reported separately. The 3 seeds trained in parallel on the same laptop.
  Per seed, GEARS uses about 250,000 times the fit + predict CPU of `linear`
  and about 3,000 times the CPU of preparing a split.

GEARS `fit_seconds` uses a
monotonic clock that stops while macOS sleeps; `/usr/bin/time` real time was
39,336-39,841 s (11 h) per seed because the laptop slept about 5 h during
epochs 4-5 (log gaps 03:23-04:39 and 04:39-09:21). Scoring one GEARS seed
(`evaluate`, cell-eval included, run one at a time) took 56-114 s and
4.8-7.2 GB.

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
  baselines. Both patterns hold here: `additive` > GEARS on `combo_seen1` and
  `combo_seen2`; on `unseen_single` GEARS is below `train_mean` on Pearson Δ
  (0.472 vs 0.549) and DE recovery, slightly better on top-20-DE MSE (0.132
  vs 0.145, the 95% intervals overlap: [0.105, 0.168] vs [0.114, 0.183]).

## Comparison with published numbers

No published value can be checked numerically against this protocol yet.

- **GEARS paper (Roohani, Huang & Leskovec, Nat Biotechnol 2024).** Norman
  results are reported only as plots: top-20-DE MSE normalised to a
  reference model, for 5 models with 95% intervals. The DE-gene selection
  behind the metric is not specified in the paper, and the `simulation`
  split with its subgroups exists only in the GEARS code. No numeric
  reproduction against the paper is possible. Qualitatively, GEARS beats
  `no_change` and `train_mean` on top-20-DE MSE in every subgroup here, as
  the paper reports for its no-perturbation baseline.
- **Ahlmann-Eltze, Huber & Anders (Nat Methods 2025).** The closest numeric
  reference, but under a different protocol: double perturbations only,
  trained on all single perturbations plus half of the doubles, 5 random
  splits, metrics on the 1,000 most expressed genes in control cells. On
  Norman they report (L2 distance / Pearson Δ): GEARS 4.096 / 0.631,
  additive 2.766 / 0.892, no change L2 5.616. These values were taken from a
  secondary source and still have to be checked against the paper's Source
  Data. They are not comparable with the tables above (other split, gene
  set and metrics); we plan to reproduce this protocol as a second task.
  The ordering already matches: on `combo_seen2` (both genes seen as
  singles, the closest of our subgroups) `additive` scores Pearson Δ 0.916
  vs 0.649 for GEARS.

Differences that would move any comparison: 3 seeds instead of 5,
scPerturb cells (111,445) instead of GEARS' file (91,205), 5,000
dispersion-selected HVGs, and our DE-gene definition.

## Caveats

- 3 seeds; intervals for the small subgroups (`combo_seen0`: 4-9
  perturbations per split) are wide.
- GEARS fits on train only and selects the epoch on val; the baselines fit on
  train + val (PROTOCOL.md).
- GEARS is scored on its predicted means; cell-eval metrics derived from
  predicted-cell DE are `n/c` for it, as for the baselines.
- Seed 1 GEARS is a one-epoch model (see above).
