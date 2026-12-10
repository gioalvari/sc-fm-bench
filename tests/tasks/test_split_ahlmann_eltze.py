"""Tests of the Ahlmann-Eltze et al. double-perturbation split port."""

import numpy as np
import pytest

from sc_fm_bench.tasks.split_ahlmann_eltze import (
    AE_COMPAT,
    AE_TEST,
    AE_VAL,
    ahlmann_eltze_double_split,
    ahlmann_eltze_split,
)
from sc_fm_bench.tasks.split_gears import GearsCompat

GENES = [f"G{i:02d}" for i in range(12)]


def gears_conditions(n_doubles: int = 25) -> list[str]:
    """Return ``ctrl``, ``G+ctrl`` singles and oriented doubles (GEARS format)."""
    singles = [f"{gene}+ctrl" for gene in GENES]
    doubles = [
        f"{GENES[(i * 5 + 3) % 12]}+{GENES[i % 12]}"
        for i in range(n_doubles)
        if (i * 5 + 3) % 12 != i % 12
    ]
    return ["ctrl", *singles, *dict.fromkeys(doubles)]


def reference_split(conds_in: list[str], seed: int) -> dict[str, list[str]]:
    """Verbatim copy of prepare_perturbation_data.py L30 and L104-115."""
    np.random.seed(seed)
    conds = sorted(set(conds_in))
    single_pert = [x for x in conds if "ctrl" in x]
    double_pert = np.setdiff1d(conds, single_pert).tolist()
    double_training = np.random.choice(
        double_pert, size=len(double_pert) // 2, replace=False
    ).tolist()
    double_test = np.setdiff1d(double_pert, double_training).tolist()
    double_test = np.random.choice(
        double_test, size=len(double_test) // 2, replace=False
    ).tolist()
    double_holdout = np.setdiff1d(double_pert, double_training + double_test).tolist()
    return {
        "train": single_pert + double_training,
        "test": double_test,
        "val": double_holdout,
    }


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5, 17])
def test_matches_reference_code(seed: int) -> None:
    """The port equals the paper's code for the same conditions and seed."""
    conditions = gears_conditions()
    expected = reference_split(conditions, seed)
    split = ahlmann_eltze_double_split(conditions * 2, seed)
    assert split.train == sorted(expected["train"])
    assert split.test == sorted(expected["test"])
    assert split.val == sorted(expected["val"])


def test_partition_sizes_and_singles_in_train() -> None:
    """All singles and ctrl train; doubles split 1/2, 1/4, 1/4 (floor)."""
    conditions = gears_conditions()
    doubles = [c for c in conditions if "ctrl" not in c]
    split = ahlmann_eltze_double_split(conditions, seed=1)
    assert {c for c in conditions if "ctrl" in c} <= set(split.train)
    train_doubles = [c for c in split.train if "ctrl" not in c]
    assert len(train_doubles) == len(doubles) // 2
    remaining = len(doubles) - len(doubles) // 2
    assert len(split.test) == remaining // 2
    assert len(split.val) == remaining - remaining // 2
    assert sorted([*train_doubles, *split.test, *split.val]) == sorted(doubles)


def test_seeds_give_different_splits() -> None:
    """Different seeds give different held-out sets; equal seeds identical ones."""
    conditions = gears_conditions()
    first = ahlmann_eltze_double_split(conditions, seed=1)
    assert first == ahlmann_eltze_double_split(conditions, seed=1)
    assert first.test != ahlmann_eltze_double_split(conditions, seed=2).test


def test_global_rng_untouched() -> None:
    """The split uses a local RandomState, not NumPy's global stream."""
    np.random.seed(123)
    expected = np.random.random()
    np.random.seed(123)
    ahlmann_eltze_double_split(gears_conditions(), seed=4)
    assert np.random.random() == expected


def package_labels() -> tuple[list[str], dict[str, list[str]]]:
    """Package labels plus the GEARS orientation of each double."""
    orientation: dict[str, list[str]] = {}
    labels = ["control"]
    for condition in gears_conditions():
        if condition == "ctrl":
            continue
        genes = [g for g in condition.split("+") if g != "ctrl"]
        label = "+".join(sorted(genes))
        labels.append(label)
        if len(genes) == 2:
            orientation[label] = genes
    return labels, orientation


@pytest.mark.parametrize("seed", [1, 3])
def test_package_labels_match_gears_conditions(seed: int) -> None:
    """With the source orientation, package labels split like the reference."""
    labels, orientation = package_labels()
    split = ahlmann_eltze_split(labels, seed=seed, orientation=orientation)
    reference = ahlmann_eltze_double_split(gears_conditions(), seed)

    def to_label(condition: str) -> str:
        return "+".join(sorted(g for g in condition.split("+") if g != "ctrl"))

    assert split.val == []
    assert {k for k, v in split.test_subgroup.items() if v == AE_TEST} == {
        to_label(c) for c in reference.test
    }
    assert {k for k, v in split.test_subgroup.items() if v == AE_VAL} == {
        to_label(c) for c in reference.val
    }
    assert sorted(split.test) == sorted(split.test_subgroup)
    assert "control" in split.train
    assert not set(split.train) & set(split.test)
    assert split.assignment()["control"] == "train"


def test_orientation_changes_the_split() -> None:
    """Sorted labels sort differently from oriented conditions in general."""
    labels, orientation = package_labels()
    oriented = ahlmann_eltze_split(labels, seed=1, orientation=orientation)
    unoriented = ahlmann_eltze_split(labels, seed=1)
    assert oriented.test_subgroup != unoriented.test_subgroup


def test_compat_excludes_conditions_before_splitting() -> None:
    """Excluded genes remove every condition containing them."""
    labels, orientation = package_labels()
    compat = GearsCompat(excluded_genes=frozenset({"G00"}))
    split = ahlmann_eltze_split(labels, seed=1, orientation=orientation, compat=compat)
    assert split.excluded and all("G00" in label for label in split.excluded)
    assert "G00" in split.excluded
    kept = set(split.train) | set(split.test)
    assert not any("G00" in label.split("+") for label in kept)


def test_colliding_labels_raise() -> None:
    """Two labels mapping to one condition (via aliases) are rejected."""
    compat = GearsCompat(aliases={"G01": "G00"})
    with pytest.raises(ValueError, match="collide"):
        ahlmann_eltze_split(["control", "G00", "G01"], compat=compat)


def test_compat_tables_exclude_ier5l() -> None:
    """Both Norman copies drop IER5L, as the paper's GEARS fork does."""
    assert "IER5L" in AE_COMPAT["norman2019_scfoundation"].excluded_genes
    assert {"IER5L", "KIAA1804"} <= AE_COMPAT["norman2019"].excluded_genes
