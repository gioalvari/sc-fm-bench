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

**combo_seen0** (12 perturbations over the 3 splits; 4-12 per split)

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
- **Ahlmann-Eltze, Huber & Anders (Nat Methods 2025).** Their Norman
  protocol (double perturbations only, other split, gene set and metrics) is
  not comparable with the tables above. It is now reproduced as a second
  protocol; see "Second protocol" below. The ordering already matches here:
  on `combo_seen2` (both genes seen as singles, the closest of our
  subgroups) `additive` scores Pearson Δ 0.916 vs 0.649 for GEARS.

Differences that would move any comparison: 3 seeds instead of 5,
scPerturb cells (111,445) instead of GEARS' file (91,205), 5,000
dispersion-selected HVGs, and our DE-gene definition.

## Linear model with scGPT embeddings

Config `configs/norman2019-scgpt-embeddings.yaml` (same splits, seeds 1-3).
Replacing the PCA gene embedding with scGPT's pretrained gene embedding (the
paper's `lpm_scgptGeneEmb` arm) does not improve the linear model: overall
Pearson Δ is 0.569 vs 0.586 for `linear` and 0.592 for `train_mean`, Systema
Pearson Δ drops from 0.185 to 0.063, and DE recovery falls (overlap@k 0.485 vs
0.527). The loss is on covered genes (0.568 vs 0.585), not caused by the 10% of
genes missing from scGPT's vocabulary. On unseen singles it is level with
`linear` (0.507 vs 0.482) and below `train_mean` (0.549).

Using scGPT embeddings for the perturbation instead (`linear_scgpt_pert`, not a
paper arm) gives the best non-additive model on combinations (`combo_seen2`
Pearson Δ 0.811, MSE top-20 DE 0.069, centroid accuracy 0.916), still below the
additive baseline (0.916, 0.032, 0.995), and overall Pearson Δ 0.629 (GEARS
0.574). On unseen singles it is no better than `train_mean`. Pretrained scGPT
gene embeddings add no extrapolation ability beyond the simple baselines, in
line with Ahlmann-Eltze et al. (2025), at under one CPU second per seed plus a
one-off 5 CPU-second export. The ridge penalty is kept at 0.1 for fidelity and
is not tuned for 512-dimensional embeddings.

Run: `results/norman2019/20261210T183939Z_d69d72b2`, from a clean checkout of
`536735c` (every result records `git_commit` `536735c`, not dirty; 6
predictors x 3 seeds). It reproduces the earlier run from the uncommitted tree
(`20261210T174252Z_d69d72b2`, since deleted): pseudobulk metrics and
per-perturbation tables are identical; cell-eval values differ by at most
4.6e-13 (floating-point summation order in cell-eval).

```bash
uv run scfmbench run --config configs/norman2019-scgpt-embeddings.yaml
```

Compute (CPU, same laptop): fit + predict per seed 0.09-0.37 CPU s for the
three `linear_scgpt_*` models (`linear` 0.09-0.21 s); the whole run (3 splits
from the prepared cache, 18 fits, 18 cell-eval runs) took 426 s wall, 810
CPU s, 12.7 GB peak RSS.

## Caveats

- 3 seeds; intervals for the small subgroups (`combo_seen0`: 4-12
  perturbations per split) are wide.
- GEARS fits on train only and selects the epoch on val; the baselines fit on
  train + val (PROTOCOL.md).
- GEARS is scored on its predicted means; cell-eval metrics derived from
  predicted-cell DE are `n/c` for it, as for the baselines.
- Seed 1 GEARS is a one-epoch model (see above).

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
| scFoundation copy (paper's data) | `configs/norman2019-ahlmann-eltze.yaml` | `results/norman2019_scfoundation/20261210T183901Z_044c7765` | `536735c` |
| scPerturb (ours) | `configs/norman2019-ahlmann-eltze-scperturb.yaml` | `results/norman2019/20261210T183916Z_c2ff11f3` | `536735c` |

Both runs are from a clean checkout of `536735c` (every result records
`git_commit` `536735c`, not dirty) and complete (4 predictors x 5 seeds, 62
scored doubles each, no notes). They reproduce the earlier runs from the
uncommitted tree (`20261210T174832Z_044c7765`, `20261210T175134Z_c2ff11f3`,
since deleted) exactly: every metric and per-perturbation value is
identical (max difference 0).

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
  and 3.5-3.6 CPU s (`prepare_cpu_seconds`).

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
