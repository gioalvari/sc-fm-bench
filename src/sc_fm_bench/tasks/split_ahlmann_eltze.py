"""Faithful port of the Ahlmann-Eltze et al. double-perturbation split.

Reference: Ahlmann-Eltze, Huber & Anders, "Deep-learning-based gene
perturbation effect prediction does not yet outperform simple linear
baselines", Nat Methods 22, 1657 (2025); code in
``const-ae/linear_perturbation_prediction-Paper``,
``benchmark/src/prepare_perturbation_data.py``. Line numbers below refer to
that file.

For ``dataset_name == "norman_from_scfoundation"`` (L100-115) the script, after
``np.random.seed(seed)`` (L30), takes the sorted categories of
``adata.obs["condition"]`` (L104) and:

* ``single_pert``: every condition containing ``"ctrl"``, i.e. ``ctrl`` and
  all single perturbations (L105);
* ``double_pert = np.setdiff1d(conds, single_pert)`` (sorted, L106);
* ``double_training``: ``np.random.choice(double_pert, len // 2,
  replace=False)`` (L107);
* ``double_test``: a second draw of half of the sorted remainder (L108-109);
* ``double_holdout``: the rest (L110);
* ``train = single_pert + double_training``, ``test = double_test``,
  ``val = double_holdout`` (L111-115).

Both draws come from one global legacy RNG stream; here a single local
``numpy.random.RandomState(seed)`` produces the identical stream. The paper
runs seeds 1-5 (``benchmark/submission/run_perturbation_benchmark.R``
L56-60 and L92) and scores every non-training perturbation, pooling ``test``
and ``val`` (``notebooks/double_perturbation_analysis.Rmd`` L171-172).

The perturbations the paper's GEARS 0.0.2 fork drops when loading the data
(conditions with genes outside its GO graph) never enter the split. From the
paper's Source Data (``suppl-pearson_delta_performance.xlsx``, Panel A) the
held-out sets of all five seeds are reproduced exactly when the single
condition ``LYL1+IER5L`` is removed from the 125 doubles of the scFoundation
file; the inferred exclusion is therefore every condition containing
``IER5L`` (:data:`AE_COMPAT`).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from sc_fm_bench.data.labels import CONTROL_LABEL
from sc_fm_bench.tasks.split_gears import (
    GEARS_CONTROL,
    GEARS_SEPARATOR,
    GearsCompat,
    PerturbationSplit,
    _gears_condition,
)
from sc_fm_bench.tasks.splits import assert_disjoint_groups

AE_TEST = "ae_test"
AE_VAL = "ae_val"
AE_SEEDS = (1, 2, 3, 4, 5)

AE_COMPAT: dict[str, GearsCompat] = {
    # Inferred from the paper's Source Data (see module docstring).
    "norman2019_scfoundation": GearsCompat(
        excluded_genes=frozenset({"IER5L"}),
        reference="Ahlmann-Eltze et al. 2025 Source Data, Panel A (5 seeds)",
    ),
    # scPerturb has 10 more conditions than the scFoundation copy, all with
    # genes missing from scFoundation's 19,264-gene list (C19orf26, C3orf72,
    # ELMSAN1, KIAA1804). Excluding them and IER5L leaves the same 124 doubles
    # in the same orientation, so the split equals the paper's (docs/METHODS.md).
    "norman2019": GearsCompat(
        excluded_genes=frozenset(
            {"IER5L", "C19orf26", "C3orf72", "ELMSAN1", "KIAA1804"}
        ),
        reference="scFoundation Norman copy conditions + paper Source Data",
    ),
}


@dataclass(frozen=True)
class AhlmannEltzeSplit:
    """Result of the paper's split in GEARS condition format.

    Parameters
    ----------
    train
        ``ctrl``, all singles and the training doubles.
    test
        Doubles labelled ``test`` by the paper.
    val
        Doubles labelled ``val`` (``double_holdout``) by the paper.
    """

    train: list[str]
    test: list[str]
    val: list[str] = field(default_factory=list)


def ahlmann_eltze_double_split(
    conditions: Sequence[str], seed: int = 1
) -> AhlmannEltzeSplit:
    """Reproduce ``prepare_perturbation_data.py`` for Norman doubles.

    Parameters
    ----------
    conditions
        GEARS-format conditions (``ctrl``, ``A+ctrl``, ``A+B``); duplicates
        allowed.
    seed
        Split seed (the paper uses 1-5).

    Returns
    -------
    AhlmannEltzeSplit
        Train/test/val conditions, each sorted.
    """
    # L104: sorted unique conditions.
    conds = sorted({str(c) for c in conditions})
    # L105-106
    single_pert = [x for x in conds if GEARS_CONTROL in x]
    double_pert = np.setdiff1d(conds, single_pert).tolist()
    rng = np.random.RandomState(seed)
    # L107
    double_training = rng.choice(
        double_pert, size=len(double_pert) // 2, replace=False
    ).tolist()
    # L108-109
    remaining = np.setdiff1d(double_pert, double_training).tolist()
    double_test = rng.choice(remaining, size=len(remaining) // 2, replace=False)
    double_test = double_test.tolist()
    # L110
    double_holdout = np.setdiff1d(double_pert, double_training + double_test)
    train = [*single_pert, *(str(x) for x in double_training)]
    test = [str(x) for x in double_test]
    val = [str(x) for x in double_holdout.tolist()]
    assert_disjoint_groups(train, test)
    assert_disjoint_groups(train, val)
    assert_disjoint_groups(test, val)
    return AhlmannEltzeSplit(train=sorted(train), test=sorted(test), val=sorted(val))


def ahlmann_eltze_split(
    labels: Sequence[str],
    seed: int = 1,
    orientation: Mapping[str, Sequence[str]] | None = None,
    compat: GearsCompat | None = None,
) -> PerturbationSplit:
    """Paper's double-perturbation split on package-convention labels.

    Every held-out double (paper ``test`` and ``val``) is a test perturbation
    here, with subgroup :data:`AE_TEST` or :data:`AE_VAL`; ``val`` is empty
    so that no evaluated perturbation is ever fitted on (``fit_on``). Models
    that select checkpoints on a validation set, as GEARS does in the paper,
    take the paper's ``val`` from the :data:`AE_VAL` subgroup.

    Parameters
    ----------
    labels
        Package labels (``"control"``, ``"A"``, ``"A+B"``).
    seed
        Split seed.
    orientation
        Source gene order per combo label; the paper samples from the sorted
        strings of the source conditions (e.g. ``"CEBPE+CEBPB"``), so the
        orientation matters for exact replication.
    compat
        Exclusions applied before splitting (:data:`AE_COMPAT`).

    Returns
    -------
    PerturbationSplit
        Split in package labels; ``test_subgroup`` maps each held-out double
        to ``"ae_test"`` or ``"ae_val"``.
    """
    orientation = orientation or {}
    compat = compat or GearsCompat()
    to_label: dict[str, str] = {GEARS_CONTROL: CONTROL_LABEL}
    excluded: list[str] = []
    for label in dict.fromkeys(str(x) for x in labels):
        condition = _gears_condition(label, orientation.get(label), compat.aliases)
        genes = set(condition.split(GEARS_SEPARATOR)) - {GEARS_CONTROL}
        if genes & compat.excluded_genes:
            excluded.append(label)
            continue
        if to_label.get(condition, label) != label:
            raise ValueError(f"Labels {to_label[condition]!r} and {label!r} collide")
        to_label[condition] = label
    split = ahlmann_eltze_double_split(list(to_label), seed)
    subgroup = {to_label[x]: AE_TEST for x in split.test}
    subgroup.update({to_label[x]: AE_VAL for x in split.val})
    return PerturbationSplit(
        train=sorted(to_label[x] for x in split.train),
        val=[],
        test=sorted(subgroup),
        test_subgroup=subgroup,
        val_subgroup={},
        excluded=sorted(excluded),
    )
