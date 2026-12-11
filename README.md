# sc-fm-bench

**What do single-cell foundation models buy you per GPU-hour? A reproducible
audit of perturbation prediction.**

`sc-fm-bench` is a harness for scoring predictions of transcriptional responses
to genetic perturbations (single genes and gene pairs) on public Perturb-seq
data. Every predictor, from a no-change baseline to a deep model trained in its
own environment, is scored on the same exact split with the same metric code,
and every run records its CPU/GPU cost, code commit and package versions. So
far it covers Norman et al. 2019 (CRISPRa in K562 cells) under two protocols:
the GEARS simulation split, reproduced exactly, and the double-perturbation
protocol of Ahlmann-Eltze, Huber & Anders (Nat Methods 2025), whose published
baseline numbers it reproduces exactly. On this dataset, GEARS (17 CPU-hours
per seed) does not beat a training-free additive baseline that runs in
0.04 CPU seconds.

A write-up: [17 CPU-hours vs 0.04 seconds](docs/blog/2026-12-perturbation-audit.md).
Full numbers, run directories and caveats: [docs/RESULTS.md](docs/RESULTS.md).

## Key findings (Norman 2019, CPU laptop)

- **The additive baseline wins wherever it applies.** Predicting a gene pair
  as the sum of the two single-gene effects scores Pearson Δ 0.746 on the
  pairs every model can be scored on, against 0.616 for GEARS; on pairs whose
  two genes were both seen in training, 0.916 against 0.649.
- **The deep model costs about 250,000 times more CPU.** GEARS takes
  17.0-17.6 CPU hours per seed (2.3 M parameters); every baseline fits and
  predicts in under 0.3 CPU seconds. GEARS does have the lowest top-20-DE MSE
  overall (0.141 vs 0.154 for `additive`) and beats `linear` and `train_mean`
  on Systema Pearson Δ (0.264 vs 0.185 and -0.083).
- **Nothing beats the training mean on unseen single genes.** `train_mean`
  scores Pearson Δ 0.549; every other model scores 0.472-0.525 (GEARS 0.472,
  `linear` 0.482, linear models with scGPT embeddings 0.488-0.525).
- **Pretrained scGPT embeddings help only as perturbation features.** Used as
  gene embeddings in the linear model (as in Ahlmann-Eltze et al.) they do not
  help (0.589 vs 0.631 on the shared pairs); used to embed the perturbed gene
  they give the best non-additive model (0.692; 0.811 on pairs with both genes
  seen), still below `additive`.
- **Published baselines reproduce exactly.** On the paper's own data copy and
  split, `additive` L2 is 2.795 and `no_change` 5.828 on the held-out test
  doubles, as published; per perturbation, both baselines agree with the
  paper's Source Data on all 310 (seed, double) pairs to within 8e-6.

## Figures

![Pearson delta against CPU seconds per seed, log scale](docs/figures/accuracy_vs_compute.png)

*Pearson Δ on `all_common` (gene pairs with at least one gene seen in training,
where every model has a defined value) against fit + predict CPU time per seed.
Mean of 3 split seeds; vertical bars are 95% bootstrap intervals, horizontal
bars the range over seeds. GEARS' CPU covers its whole runner process.*

![Pearson delta per GEARS subgroup for five predictors](docs/figures/subgroups.png)

*Pearson Δ per GEARS test subgroup. `additive` is not defined when no gene of
the perturbation was seen in training (n/d).*

![Published vs rerun L2 for no_change and additive](docs/figures/ahlmann_eltze_reproduction.png)

*Ahlmann-Eltze et al. protocol, held-out test doubles: L2 (lower is better),
mean ± SD over 5 split seeds. The rerun on the paper's data copy matches the
published values; the scPerturb copy of the same cells gives 7-8% lower L2.
GEARS and scGPT lines are the published values; they were not rerun here.*

Regenerate the figures (matplotlib is not a package dependency; this needs the
result directories listed in docs/RESULTS.md):

```bash
make figures   # uv run --with matplotlib python scripts/make_figures.py
```

Every plotted value is written to
[docs/figures/figure_data.csv](docs/figures/figure_data.csv).

## Headline table

Norman 2019, GEARS simulation split, mean over 3 split seeds. Pearson Δ:
higher is better; top-20-DE MSE: lower is better; n/d: not defined.

| Predictor | Pearson Δ, `all_common` | Pearson Δ, pairs both seen | Pearson Δ, unseen singles | Top-20-DE MSE, all | CPU per seed, fit + predict |
|---|---:|---:|---:|---:|---:|
| `additive` | **0.746** | **0.916** | n/d | 0.154 | 0.04 s |
| linear + scGPT perturbation embedding | 0.692 | 0.811 | 0.488 | 0.147 | 0.10-0.26 s |
| `linear` (PCA embeddings) | 0.631 | 0.732 | 0.482 | 0.201 | 0.22-0.28 s |
| GEARS | 0.616 | 0.649 | 0.472 | **0.141** | 17.0-17.6 h |
| `train_mean` | 0.602 | 0.590 | **0.549** | 0.227 | < 0.04 s |
| linear + scGPT gene embedding | 0.589 | 0.618 | 0.507 | 0.231 | 0.09-0.36 s |
| `no_change` | n/d | n/d | n/d | 0.306 | < 0.004 s |

scGPT rows exclude scGPT pretraining and a one-off 5 CPU-second embedding
export. Reproduce with `uv run scfmbench report <run dirs>` (commands and run
directories in [docs/RESULTS.md](docs/RESULTS.md)).

## Research questions (phase 1)

1. **Reproducibility.** Do released models reproduce the published
   perturbation-prediction numbers?
2. **Accuracy versus compute.** How does accuracy relate to GPU/CPU-hours,
   parameter count and fine-tuning budget, compared with no-change, mean,
   additive and linear baselines?
3. **DEG calibration.** Do predictions recover the genes that are
   differentially expressed in held-out cells (DE recovery at matched size,
   every model), and does the number of DE genes implied by generated cells
   match the number measured in held-out cells (cell-level models only)?

The pre-registered protocol is in [PROTOCOL.md](PROTOCOL.md); metric and split
definitions are in [docs/METHODS.md](docs/METHODS.md).

## Status

- Implemented: dataset download and verification (scPerturb, Zenodo
  13350497), harmonisation, the GEARS simulation split (re-implemented and
  checked against a verbatim port of the GEARS sampling logic), the
  Ahlmann-Eltze double-perturbation split, training-only HVG selection, four
  baselines plus linear models with scGPT embeddings, delta / Systema /
  DE-recovery / cell-eval metrics, compute accounting, external prediction
  scoring, reporting with bootstrap intervals across seeds.
- Run: baselines, linear models with scGPT embeddings and GEARS on Norman 2019
  (GEARS split); baselines on the Ahlmann-Eltze protocol (two data copies).
- Not yet run: scGPT fine-tuning (runner in `models/scgpt`), GEARS on the
  Ahlmann-Eltze protocol, the Replogle datasets.

## Quickstart

Python 3.11+ and `uv`.

```bash
make install                                   # uv sync --extra dev --extra eval
uv run scfmbench list-datasets
uv run scfmbench download norman2019           # ~700 MB into ./data/raw
uv run scfmbench run --config configs/norman2019-baselines.yaml
uv run scfmbench report results/
```

`run` prepares the data (cached under `data/prepared/`), fits every baseline
for every seed, and writes one JSON result plus a per-perturbation parquet file
per seed under `results/<dataset>/<run id>/<predictor>/` (run id = UTC
timestamp + config hash, so runs never overwrite each other).
`configs/synthetic-smoke.yaml` runs in seconds on an in-memory synthetic
dataset; `SCFMBENCH_DATA_DIR` changes the download directory.

`report` prints the mean and 95% bootstrap interval across seeds per predictor
and subgroup, using the newest run per predictor and seed. Its `all_common`
row restricts every predictor to the perturbations where all of them have a
defined value. Add `--metric mse --metric centroid_accuracy` for other metrics
and `--show-defined` to print `(defined/total)` counts. A second table lists
cell-eval metrics; those computed from predicted-cell DE are shown as `n/c`
for mean-only predictors (see Limitations).

cell-eval metrics need the optional `eval` extra (`cell-eval`, which requires
`anndata>=0.12.10`); without it, set `run_cell_eval: false` or the failure is
recorded in each result's `notes`. cell-eval output is pruned to `results.csv`
and `agg_results.csv`; pass `--keep-celleval-artifacts` to `run` or `evaluate`
to keep its full DE tables (~90 MB per run on Norman). The real-cell DE table
is computed once per split and cached as `cell_eval_real_de.csv` next to the
prepared data; set `run_de_recovery: false` to skip DE recovery.

## How external models plug in

Deep models run in separate environments (their Python/PyTorch requirements
differ from this package's) and communicate through files:

1. `scfmbench prepare --config <yaml>` writes `prepared.h5ad` (cells, selected
   genes, split and subgroup columns) and `split.json`
   (`scfmbench export-split --seed <s> --out <dir>` does it for one seed).
2. The model is trained on the train (and optionally val) cells and writes
   cell-level predictions for every test perturbation to an `.h5ad`, plus a
   compute JSON (GPU-hours, parameters, fine-tuning budget).
3. `scfmbench evaluate --config <yaml> --predictions <h5ad> --compute <json>
   --name <model>` scores them with the same code as the baselines.

The full contract is in
[docs/PREDICTION_CONTRACT.md](docs/PREDICTION_CONTRACT.md). `scfmbench report
<baseline run dir> <model result dirs...>` puts external models next to the
baselines. Runners: [models/gears](models/gears/README.md) (GEARS) and
[models/scgpt](models/scgpt/README.md) (scGPT fine-tuning and gene-embedding
export), each with its own uv environment.

## Limitations

**Scope**

- One dataset so far: Norman 2019 (K562, CRISPRa). The Replogle files are
  registered but have not been inspected.
- One split family on the main protocol: the GEARS-compatible simulation
  split, whose test set is mostly gene pairs (26 unseen single genes per split
  against 71-80 pairs), so single-gene extrapolation rests on 26 genes.
- CPU laptop only (Apple arm64), 3 seeds on the GEARS split. Intervals for the
  smallest subgroup (`combo_seen0`, 4-12 perturbations per split) are wide.
- scGPT enters only through its pretrained embeddings in a linear model. The
  full fine-tune (runner in `models/scgpt`) is estimated at about 50-67 hours
  per seed on the laptop GPU (MPS) and has not been run, so no foundation
  model has been fine-tuned and question 1 is answered only for baselines.
- GEARS was run with its defaults for 20 epochs; on seed 1 its own model
  selection kept the epoch-1 model (docs/RESULTS.md).

**Protocol**

- The GEARS split is re-implemented, not imported. On Norman it matches
  GEARS' split of its own data exactly (seeds 1-5) only after a symbol alias
  and the exclusion of six perturbations GEARS drops (`split.gears_compat`,
  see docs/DATASETS.md). GEARS' cells differ (91,205 vs 111,445 cells,
  different QC), so per-perturbation profiles are not identical to GEARS'.
- GEARS fits on train only and selects its epoch on val; the baselines fit on
  train + val (PROTOCOL.md).
- The Norman config varies the split with the seed (`vary_with_seed: true`);
  with a single fixed split the deterministic baselines would have zero-width
  intervals.
- Gene selection uses a simple dispersion criterion, not scanpy's
  implementation; HVG sets will differ slightly from published pipelines.

**Metrics**

- `no_change` predicts a zero delta, so its delta Pearson correlations are
  undefined (reported as missing, not as zero). The same holds for `additive`
  on perturbations with no seen single gene. Subgroup means skip undefined
  values; compare predictors on `all_common`.
- DE counts from cell-eval for mean-only predictors are computed on
  synthesised cells (control cells shifted by the predicted delta, 100 per
  perturbation). They depend on that noise model and cell number, not on the
  model, so results carry `cell_level_model: false` and `report` shows
  cell-eval metrics derived from predicted-cell DE as `n/c`. DE recovery at
  matched size (`de_overlap_at_k`, `de_average_precision`) is the DE metric
  compared across all models.
- `linear` scores below `train_mean` on Norman unseen singles. An audit
  against the authors' R code found no bug: the uncentred gene PCA (as in R)
  extrapolates a few highly expressed unseen targets (CKS1B, SET, NCL) with
  the wrong sign. We keep the paper's `ridge_penalty = 0.1`;
  `ridge_penalty = 100` closes the gap (PROTOCOL.md).

**Compute accounting**

- CPU hours are process user + system time over all threads (`getrusage`).
  For baselines `compute.cpu_hours` covers fit + predict (also split into
  `fit_cpu_seconds` / `predict_cpu_seconds`); data preparation is recorded
  separately as `prepare_cpu_seconds` (about 21 CPU s per split on Norman,
  shared by all predictors). The GEARS runner reports its whole process
  (preprocessing, training, prediction, cell synthesis), excluding
  sc-fm-bench's `prepare` / `export-split`.
- GPU-hours of external models are self-reported in the sidecar JSON.
- Peak memory is the process-wide high-water mark (including data
  preparation), not per-model memory. On macOS it also counts freed memory
  that libmalloc keeps cached; run with `MallocLargeCache=0` for figures close
  to the live peak (Norman `prepare`, three splits: 4.4 GB vs 8.0 GB).

## Roadmap

- Phase 1: perturbation-prediction audit (this repository). Next: scGPT
  fine-tuning on a GPU, GEARS on the Ahlmann-Eltze protocol, Replogle K562 and
  RPE1.
- Phase 2: genetics-oriented evaluation (in design). Working question: for
  genes never perturbed in training, how much of the blood-trait GWAS signal
  carried by measured Perturb-seq profiles (Replogle K562 genome-wide screen)
  is recovered by predicted profiles, and at what compute cost. Measured
  profiles are the upper bound; the predictor's input embeddings are the
  control it has to beat. Data loading and the draft pre-registration are in
  progress; no results yet.

## Development

```bash
make check     # ruff format --check, ruff, mypy src
make full      # check + pytest with branch coverage >= 80%
make figures   # docs/figures/*.png from the runs in docs/RESULTS.md
```

Tests that need network access are marked `network` and deselected by
default (`uv run pytest -m network` runs them). Raw data, prepared data and
results are ignored by git. The earlier multi-task scaffold (annotation and
integration) is preserved in the git tag `v0-multitask-wip`.

## Data licence

scPerturb data are CC-BY-4.0 (Peidli et al. 2024, *Nature Methods*); cite the
original studies (Norman et al. 2019; Replogle et al. 2022) when using them.
