"""Gene universe for phase 2.

U = perturbed GWPS targets  ∩  GWPS readout genes  ∩  MAGMA genes, all in the
HGNC Ensembl namespace. The builder returns the per-gene table (perturbation
covariates, GRCh37 coordinates, cross-fitting fold) and an ordered list of
mapping / intersection steps for the checkpoint 0 report.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from sc_fm_bench.genetics.idmap import (
    MappingStep,
    check_loss,
    map_ensembl_to_hgnc,
    map_entrez_to_ensembl,
)
from sc_fm_bench.genetics.magma import local_gene_density
from sc_fm_bench.logging import get_logger

logger = get_logger(__name__)


@dataclass
class Universe:
    """Gene universe and its construction report.

    Parameters
    ----------
    genes
        One row per universe gene, indexed by HGNC Ensembl ID.
    steps
        Mapping and intersection steps in order.
    """

    genes: pd.DataFrame
    steps: list[MappingStep] = field(default_factory=list)


def chromosome_groups(genes: pd.DataFrame, n_groups: int) -> dict[str, int]:
    """Assign chromosomes to ``n_groups`` folds balancing gene counts.

    Greedy: chromosomes sorted by gene count (descending, ties by name) go to
    the currently smallest group. Deterministic and outcome-blind.

    Parameters
    ----------
    genes
        Table with a ``chromosome`` column.
    n_groups
        Number of cross-fitting groups.

    Returns
    -------
    dict of str to int
        Chromosome -> group index in ``[0, n_groups)``.
    """
    counts = genes["chromosome"].value_counts()
    order = sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0])))
    totals = np.zeros(n_groups, dtype=int)
    assignment: dict[str, int] = {}
    for chrom, count in order:
        group = int(np.argmin(totals))
        assignment[str(chrom)] = group
        totals[group] += int(count)
    return assignment


def build_universe(
    targets: pd.DataFrame,
    readout: pd.DataFrame,
    magma: pd.DataFrame,
    hgnc: pd.DataFrame,
    essential_targets: pd.DataFrame,
    n_groups: int,
    max_loss: float = 0.15,
) -> Universe:
    """Build the phase 2 gene universe.

    Parameters
    ----------
    targets
        GWPS targets from
        :func:`sc_fm_bench.genetics.perturb.add_perturbation_covariates`,
        indexed by source Ensembl ID with a ``symbol`` column.
    readout
        GWPS readout-gene table indexed by Ensembl ID with ``gene_name``.
    magma
        A MAGMA ``.genes.out`` table (coordinates, NSNPS, NPARAM).
    hgnc
        Output of :func:`sc_fm_bench.genetics.idmap.load_hgnc`.
    essential_targets
        Essential-screen targets (collapsed), indexed by Ensembl ID with
        ``symbol``.
    n_groups
        Number of chromosome cross-fitting groups.
    max_loss
        Maximum tolerated loss at an identifier-mapping step.

    Returns
    -------
    Universe
        Gene table and step report.

    Raises
    ------
    sc_fm_bench.genetics.idmap.MappingLossError
        If an identifier-mapping step loses more than ``max_loss``.
    """
    steps: list[MappingStep] = []
    target_map, step = map_ensembl_to_hgnc(
        targets.index, hgnc, targets["symbol"], "GWPS target Ensembl -> HGNC"
    )
    check_loss(step, max_loss)
    steps.append(step)
    readout_map, step = map_ensembl_to_hgnc(
        readout.index, hgnc, readout["gene_name"], "GWPS readout Ensembl -> HGNC"
    )
    check_loss(step, max_loss)
    steps.append(step)
    magma_map, step = map_entrez_to_ensembl(magma["GENE"], hgnc)
    check_loss(step, max_loss)
    steps.append(step)
    essential_map, _ = map_ensembl_to_hgnc(
        essential_targets.index, hgnc, essential_targets["symbol"], "essential"
    )

    mapped = targets.loc[target_map.index].copy()
    mapped.index = pd.Index(target_map.to_numpy(), name="ensembl_id")
    mapped = mapped[~mapped.index.duplicated(keep="first")]
    readout_ids = set(readout_map.to_numpy())
    in_readout = mapped[mapped.index.isin(readout_ids)]
    steps.append(MappingStep("targets ∩ readout genes", len(mapped), len(in_readout)))

    magma_tab = magma.assign(ensembl_id=magma["GENE"].map(magma_map)).dropna(
        subset=["ensembl_id"]
    )
    magma_tab = magma_tab.drop_duplicates("ensembl_id").set_index("ensembl_id")
    magma_tab["local_gene_density"] = local_gene_density(magma_tab)
    genes = in_readout.join(
        magma_tab[
            ["GENE", "CHR", "START", "STOP", "NSNPS", "NPARAM", "local_gene_density"]
        ],
        how="inner",
    )
    steps.append(MappingStep("∩ MAGMA genes", len(in_readout), len(genes)))

    genes = genes.rename(
        columns={
            "GENE": "entrez_id",
            "CHR": "chromosome",
            "START": "start",
            "STOP": "stop",
        }
    )
    symbols = (
        hgnc.dropna(subset=["ensembl_gene_id"])
        .drop_duplicates("ensembl_gene_id")
        .set_index("ensembl_gene_id")["symbol"]
    )
    genes["hgnc_symbol"] = symbols.reindex(genes.index).to_numpy()
    genes["log_gene_length"] = np.log10(genes["stop"] - genes["start"] + 1)
    genes["log_control_expr"] = np.log1p(genes["control_expr"])
    genes["essential"] = genes.index.isin(set(essential_map.to_numpy()))
    groups = chromosome_groups(genes, n_groups)
    genes["cv_group"] = genes["chromosome"].map(groups).astype(int)
    logger.info("Universe: %d genes", len(genes))
    return Universe(genes=genes.sort_index(), steps=steps)
