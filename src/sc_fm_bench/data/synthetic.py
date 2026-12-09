"""Small synthetic perturbation dataset for tests and smoke runs."""

import itertools

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

SYNTHETIC_SEED = 0


def make_synthetic_perturbation_data(
    n_targets: int = 16,
    n_other_genes: int = 44,
    n_combos: int = 40,
    n_control_cells: int = 300,
    n_cells_per_perturbation: int = 25,
    seed: int = SYNTHETIC_SEED,
) -> ad.AnnData:
    """Simulate raw counts in scPerturb layout (labels ``"A"``, ``"A_B"``).

    Each target gene has a sparse log-fold-change signature; combinations add
    their single signatures plus a small random interaction. Counts are Poisson
    around a per-gene base rate.

    Parameters
    ----------
    n_targets
        Number of perturbed genes (all appear as singles).
    n_other_genes
        Number of additional, never-perturbed genes.
    n_combos
        Number of two-gene combinations (sampled without replacement).
    n_control_cells
        Number of control cells.
    n_cells_per_perturbation
        Cells per perturbation.
    seed
        Random seed.

    Returns
    -------
    anndata.AnnData
        Raw-count AnnData with ``obs["perturbation"]`` in scPerturb format.
    """
    rng = np.random.default_rng(seed)
    targets = [f"TG{index:02d}" for index in range(n_targets)]
    genes = targets + [f"OG{index:02d}" for index in range(n_other_genes)]
    n_genes = len(genes)
    base = rng.gamma(2.0, 2.0, size=n_genes) + 0.1
    signatures = rng.normal(0, 1.0, size=(n_targets, n_genes)) * (
        rng.random((n_targets, n_genes)) < 0.2
    )
    for index in range(n_targets):
        signatures[index, index] = 1.5
    pairs = list(itertools.combinations(range(n_targets), 2))
    chosen = rng.choice(len(pairs), size=min(n_combos, len(pairs)), replace=False)
    conditions: list[tuple[str, np.ndarray, int]] = [
        ("control", np.zeros(n_genes), n_control_cells)
    ]
    for index, gene in enumerate(targets):
        conditions.append((gene, signatures[index], n_cells_per_perturbation))
    for pair_index in sorted(chosen):
        first, second = pairs[pair_index]
        effect = (
            signatures[first] + signatures[second] + rng.normal(0, 0.3, size=n_genes)
        )
        label = f"{targets[second]}_{targets[first]}"
        conditions.append((label, effect, n_cells_per_perturbation))
    blocks = []
    labels: list[str] = []
    for label, effect, n_cells in conditions:
        rate = base * np.exp(effect)
        blocks.append(rng.poisson(rate, size=(n_cells, n_genes)))
        labels.extend([label] * n_cells)
    counts = np.vstack(blocks).astype(np.float32)
    obs = pd.DataFrame(
        {"perturbation": pd.Categorical(labels)},
        index=pd.Index([f"cell{i}" for i in range(len(labels))]),
    )
    return ad.AnnData(
        X=sp.csr_matrix(counts), obs=obs, var=pd.DataFrame(index=pd.Index(genes))
    )
