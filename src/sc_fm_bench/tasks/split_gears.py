"""Faithful re-implementation of the GEARS ``simulation`` split.

Reference: GEARS (snap-stanford/GEARS, commit f374e43, 2025-02-01),
``gears/data_utils.py`` class ``DataSplitter`` and ``gears/pertdata.py``
``PertData.prepare_split``. Line numbers below refer to that commit.

GEARS calls, for ``split="simulation"`` (``pertdata.py`` L351-363)::

    DataSplitter(adata, split_type="simulation").split_data(
        train_gene_set_size=0.75, combo_seen2_train_frac=0.75, seed=seed,
        test_perts=None, only_test_set_perts=False)

``split_data`` (``data_utils.py`` L145-198) first splits all non-control
conditions into train/test with ``get_simulation_split`` (L231-289), then
re-splits the train part into train/val with the same function and fixed
fractions 0.9/0.9, and finally adds ``ctrl`` to train. Each
``get_simulation_split`` call re-seeds NumPy's legacy global RNG with ``seed``
before sampling train genes and again before sampling seen-2 training combos.
Here the legacy global RNG is replaced by an equivalent, local
``numpy.random.RandomState(seed)`` per draw, which produces the identical
stream without touching global state.

GEARS label format: ``"ctrl"`` (control), ``"A+ctrl"`` (single),
``"A+B"`` (combo). Adapters to and from the package convention
(``"control"``, ``"A"``, ``"A+B"`` sorted) are provided.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from sc_fm_bench.data.labels import CONTROL_LABEL, make_label
from sc_fm_bench.tasks.splits import assert_disjoint_groups

GEARS_CONTROL = "ctrl"
GEARS_SEPARATOR = "+"
SUBGROUPS = ("combo_seen0", "combo_seen1", "combo_seen2", "unseen_single")
VAL_GENE_SET_SIZE = 0.9
VAL_COMBO_SEEN2_TRAIN_FRAC = 0.9


def to_gears_label(label: str, orientation: Sequence[str] | None = None) -> str:
    """Convert a package label to GEARS format.

    Parameters
    ----------
    label
        ``"control"``, ``"A"`` or ``"A+B"``.
    orientation
        Optional gene order for a combo (GEARS keeps the source order, e.g.
        ``"CEBPE+RUNX1T1"``); defaults to the sorted order of ``label``.

    Returns
    -------
    str
        ``"ctrl"``, ``"A+ctrl"`` or ``"A+B"``.
    """
    if label == CONTROL_LABEL:
        return GEARS_CONTROL
    genes = label.split("+")
    if len(genes) == 1:
        return f"{genes[0]}{GEARS_SEPARATOR}{GEARS_CONTROL}"
    if orientation is not None:
        if sorted(orientation) != sorted(genes):
            raise ValueError(f"Orientation {orientation} does not match {label}")
        genes = list(orientation)
    return GEARS_SEPARATOR.join(genes)


def from_gears_label(label: str) -> str:
    """Convert a GEARS label to the package convention.

    Parameters
    ----------
    label
        ``"ctrl"``, ``"A+ctrl"``, ``"ctrl+A"`` or ``"A+B"``.

    Returns
    -------
    str
        ``"control"``, ``"A"`` or sorted ``"A+B"``.
    """
    if label == GEARS_CONTROL:
        return CONTROL_LABEL
    return make_label(g for g in label.split(GEARS_SEPARATOR) if g != GEARS_CONTROL)


def _parse_any_pert(pert: str) -> list[str]:
    """Port of ``utils.parse_any_pert`` (``utils.py`` L16-39)."""
    parts = pert.split(GEARS_SEPARATOR)
    if (GEARS_CONTROL in pert) and (pert != GEARS_CONTROL):
        return [parts[1] if parts[0] == GEARS_CONTROL else parts[0]]
    return [parts[0], parts[1]]


def _genes_from_perts(perts: Sequence[str]) -> np.ndarray:
    """Port of ``DataSplitter.get_genes_from_perts`` (L401-411)."""
    gene_list = [p.split(GEARS_SEPARATOR) for p in np.unique(np.asarray(perts))]
    flat = [g for sub in gene_list for g in sub if g != GEARS_CONTROL]
    return np.unique(flat)


def _perts_from_genes(
    genes: Sequence[str] | np.ndarray, pert_list: Sequence[str], type_: str
) -> list[str]:
    """Port of ``DataSplitter.get_perts_from_genes`` (L377-399)."""
    singles = [p for p in pert_list if (GEARS_CONTROL in p) and (p != GEARS_CONTROL)]
    combos = [p for p in pert_list if GEARS_CONTROL not in p]
    candidates = singles if type_ == "single" else combos
    gene_set = {str(g) for g in genes}
    return [p for p in candidates if any(g in gene_set for g in _parse_any_pert(p))]


def _simulation_split(
    pert_list: Sequence[str],
    train_gene_set_size: float,
    combo_seen2_train_frac: float,
    seed: int,
) -> tuple[list[str], list[str], dict[str, list[str]]]:
    """Port of ``DataSplitter.get_simulation_split`` (L231-289).

    Only the default branch ``test_set_perts=None`` is implemented.
    """
    pert_list = [str(p) for p in pert_list]
    unique_pert_genes = _genes_from_perts(pert_list)
    # L237-245: seed, then sample the train gene set without replacement.
    train_gene_candidates = np.random.RandomState(seed).choice(
        unique_pert_genes,
        int(len(unique_pert_genes) * train_gene_set_size),
        replace=False,
    )
    train_genes = {str(g) for g in train_gene_candidates}
    # L255: out-of-distribution genes.
    ood_genes = np.setdiff1d(unique_pert_genes, train_gene_candidates)
    # L257-259
    pert_train = _perts_from_genes(train_gene_candidates, pert_list, "single")
    pert_combo = _perts_from_genes(train_gene_candidates, pert_list, "combo")
    pert_test: list[str] = []
    # L262-264: combos with exactly one train gene.
    combo_seen1 = [
        x
        for x in pert_combo
        if len([t for t in x.split(GEARS_SEPARATOR) if t in train_genes]) == 1
    ]
    pert_test.extend(combo_seen1)
    # L266-273: re-seed and sample seen-2 training combos from the sorted rest.
    remaining = np.setdiff1d(
        np.asarray(pert_combo, dtype=str), np.asarray(combo_seen1, dtype=str)
    )
    pert_combo_train = np.random.RandomState(seed).choice(
        remaining, int(len(remaining) * combo_seen2_train_frac), replace=False
    )
    combo_seen2 = [str(x) for x in np.setdiff1d(remaining, pert_combo_train)]
    pert_test.extend(combo_seen2)
    pert_train.extend(str(x) for x in pert_combo_train)
    # L276-283
    unseen_single = _perts_from_genes(ood_genes, pert_list, "single")
    combo_ood = _perts_from_genes(ood_genes, pert_list, "combo")
    pert_test.extend(unseen_single)
    combo_seen0 = [
        x
        for x in combo_ood
        if len([t for t in x.split(GEARS_SEPARATOR) if t in train_genes]) == 0
    ]
    pert_test.extend(combo_seen0)
    # L284
    total = len(combo_seen1) + len(combo_seen0) + len(unseen_single)
    assert total + len(pert_train) + len(combo_seen2) == len(pert_list)
    return (
        pert_train,
        pert_test,
        {
            "combo_seen0": combo_seen0,
            "combo_seen1": combo_seen1,
            "combo_seen2": combo_seen2,
            "unseen_single": unseen_single,
        },
    )


@dataclass(frozen=True)
class GearsSplit:
    """Result of the GEARS simulation split (GEARS label format).

    Parameters
    ----------
    train
        Training conditions including ``"ctrl"``.
    val
        Validation conditions.
    test
        Test conditions.
    test_subgroup
        Test conditions per subgroup (``combo_seen0``, ``combo_seen1``,
        ``combo_seen2``, ``unseen_single``).
    val_subgroup
        Validation conditions per subgroup.
    """

    train: list[str]
    val: list[str]
    test: list[str]
    test_subgroup: dict[str, list[str]] = field(default_factory=dict)
    val_subgroup: dict[str, list[str]] = field(default_factory=dict)


def gears_simulation_split(
    conditions: Sequence[str],
    seed: int = 1,
    train_gene_set_size: float = 0.75,
    combo_seen2_train_frac: float = 0.75,
) -> GearsSplit:
    """Reproduce ``PertData.prepare_split(split="simulation", ...)``.

    Mirrors ``DataSplitter.split_data`` (``data_utils.py`` L145-198) for
    ``split_type="simulation"``.

    Parameters
    ----------
    conditions
        GEARS-format conditions (duplicates allowed, e.g. one per cell).
    seed
        GEARS split seed (GEARS default 1).
    train_gene_set_size
        Fraction of perturbed genes sampled as "seen".
    combo_seen2_train_frac
        Fraction of seen-2 combos kept in training.

    Returns
    -------
    GearsSplit
        Train/val/test conditions and subgroups, each list sorted.
    """
    # L153-154: unique non-control conditions in order of appearance.
    unique_perts = [
        str(p) for p in dict.fromkeys(str(c) for c in conditions) if p != GEARS_CONTROL
    ]
    # L157-164
    train, test, test_subgroup = _simulation_split(
        unique_perts, train_gene_set_size, combo_seen2_train_frac, seed
    )
    train, val, val_subgroup = _simulation_split(
        train, VAL_GENE_SET_SIZE, VAL_COMBO_SEEN2_TRAIN_FRAC, seed
    )
    # L166
    train.append(GEARS_CONTROL)
    assert_disjoint_groups(train, test)
    assert_disjoint_groups(train, val)
    assert_disjoint_groups(val, test)
    return GearsSplit(
        train=sorted(train),
        val=sorted(val),
        test=sorted(test),
        test_subgroup={k: sorted(v) for k, v in test_subgroup.items()},
        val_subgroup={k: sorted(v) for k, v in val_subgroup.items()},
    )


@dataclass(frozen=True)
class PerturbationSplit:
    """GEARS simulation split expressed in package labels.

    Parameters
    ----------
    train
        Training perturbations (including ``"control"``).
    val
        Validation perturbations.
    test
        Test perturbations.
    test_subgroup
        Mapping from each test perturbation to its subgroup.
    val_subgroup
        Mapping from each validation perturbation to its subgroup.
    """

    train: list[str]
    val: list[str]
    test: list[str]
    test_subgroup: dict[str, str]
    val_subgroup: dict[str, str]

    def assignment(self) -> dict[str, str]:
        """Return ``label -> {"train", "val", "test"}``.

        Returns
        -------
        dict[str, str]
            Split name per perturbation label.
        """
        out = {label: "train" for label in self.train}
        out.update({label: "val" for label in self.val})
        out.update({label: "test" for label in self.test})
        return out


def _invert(groups: Mapping[str, Sequence[str]]) -> dict[str, str]:
    return {
        from_gears_label(label): name
        for name, labels in groups.items()
        for label in labels
    }


def simulation_split(
    labels: Sequence[str],
    seed: int = 1,
    train_gene_set_size: float = 0.75,
    combo_seen2_train_frac: float = 0.75,
    orientation: Mapping[str, Sequence[str]] | None = None,
) -> PerturbationSplit:
    """GEARS simulation split on package-convention labels.

    Parameters
    ----------
    labels
        Package labels (``"control"``, ``"A"``, ``"A+B"``).
    seed
        GEARS split seed.
    train_gene_set_size
        Fraction of perturbed genes treated as seen.
    combo_seen2_train_frac
        Fraction of seen-2 combos kept in training.
    orientation
        Optional source gene order per combo label. GEARS samples seen-2
        training combos from the *sorted strings* of its own labels, so the
        orientation used by the GEARS data files matters for exact replication.

    Returns
    -------
    PerturbationSplit
        Split in package labels.
    """
    orientation = orientation or {}
    unique = list(dict.fromkeys(str(label) for label in labels))
    gears = [to_gears_label(label, orientation.get(label)) for label in unique]
    split = gears_simulation_split(
        gears, seed, train_gene_set_size, combo_seen2_train_frac
    )
    result = PerturbationSplit(
        train=sorted(from_gears_label(x) for x in split.train),
        val=sorted(from_gears_label(x) for x in split.val),
        test=sorted(from_gears_label(x) for x in split.test),
        test_subgroup=_invert(split.test_subgroup),
        val_subgroup=_invert(split.val_subgroup),
    )
    assert_disjoint_groups(result.train, result.test)
    assert_disjoint_groups(result.train, result.val)
    assert_disjoint_groups(result.val, result.test)
    return result
