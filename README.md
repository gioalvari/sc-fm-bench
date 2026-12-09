# sc-fm-bench

`sc-fm-bench` is a deliberately conservative benchmark scaffold for asking
whether single-cell foundation models (scGPT, Geneformer, and UCE) improve on
simple baselines under biologically meaningful evaluation splits. It does not
claim that a larger pretrained model is better merely because it can be run.

## Research question

Under donor-, study-, and perturbation-disjoint evaluation, do fixed versions of
single-cell foundation models improve reproducible downstream performance over
HVG + logistic regression, PCA, scVI, control-mean, and additive baselines?

## Tasks

| Task | Evaluation split | Primary metrics | Baselines |
| --- | --- | --- | --- |
| Cell type annotation | Donor or study, never cell | Macro-F1; balanced accuracy | HVG + logistic regression; PCA; scVI |
| Batch integration | Dataset-defined held-out study/batch | ARI; NMI; silhouette; iLISI/kBET pending | PCA; scVI |
| Perturbation prediction | Held-out perturbations on Norman/Replogle | Pearson on delta; MSE on top-20 DE genes | Control mean; additive |

## Install and use

Python 3.11+ and `uv` are required. The core installation intentionally does
not download model weights or GPU frameworks.

```bash
make install
uv run scfmbench list-tasks
uv run scfmbench run --config configs/annotation-example.yaml
uv run scfmbench report results/annotation-hvg_logreg-0.json
```

Optional environments are explicit:

```bash
UV_NO_CONFIG=1 UV_NATIVE_TLS=1 uv sync --extra dev --extra scvi
UV_NO_CONFIG=1 UV_NATIVE_TLS=1 uv sync --extra dev --extra models
```

The current `run` command validates the protocol and writes versioned pending
artifacts. Dataset readers and pinned foundation-model adapters are intentionally
not implemented yet; stubs fail explicitly rather than quietly substituting an
unknown model or preprocessing recipe.

## Protocol

The pre-registration-style protocol is in [PROTOCOL.md](PROTOCOL.md). In brief:

- Hypotheses, datasets, splits, metrics, and comparison baselines are declared
  before looking at test results.
- Annotation splits are grouped by donor or study. A runtime guard rejects any
  group present in both train and test partitions.
- Every comparison uses at least three independent seeds (preferably five), and
  reports bootstrap confidence intervals across independent runs.
- Model repository revision, weight identifier/checksum, preprocessing recipe,
  hardware, package versions, and random seeds are stored with each run.
- Negative, inconclusive, failed, and non-reproducing results remain in the
  final report; they are not replaced with selected successes.

## Roadmap

| Week | Milestone | Evidence of completion |
| --- | --- | --- |
| 1 | Lock protocol and dataset manifests | Reviewed YAML and dataset cards |
| 2 | Annotation data loader and leakage tests | Donor/study-disjoint smoke run |
| 3 | Baseline suite | PCA, HVG-logreg, and scVI result artifacts |
| 4 | Pinned foundation adapters | Reproducible embedding smoke tests |
| 5 | Integration and perturbation runners | Held-out study/perturbation reports |
| 6 | Analysis and release | Complete result table including negatives |

## Honest limitations

- This repository is a scaffold, not a completed comparison or a model-quality
  claim.
- scIB iLISI and kBET are declared placeholders until their exact dependency
  and parameter contracts are implemented and tested.
- scGPT, Geneformer, and UCE adapters intentionally raise `NotImplementedError`
  until their weights, versions, tokenization, and normalization choices are
  pinned.
- Dataset-specific labels, QC rules, and perturbation definitions can dominate
  observed differences. They must be reported rather than generalized away.
- Compute and memory costs are relevant practical outcomes but are not yet a
  registered primary endpoint.

## Development

## Fine-tuning at scale

An isolated `finetune/` environment supplies CPU-testable distributed
Geneformer fine-tuning with Accelerate DDP/FSDP support, measured scaling, and
portable predictions. See [finetune/RUNBOOK.md](finetune/RUNBOOK.md). No
fine-tuning results are reported yet.

```bash
make check
make full
```

`make full` runs formatting, linting, strict type checking, and branch coverage
with an 80% minimum. Raw data and run artifacts are intentionally ignored by
Git; only schemas and documented summaries should be committed.
