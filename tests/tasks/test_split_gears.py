"""Tests for the GEARS simulation split re-implementation."""

import itertools
import random

import numpy as np
import pytest

from sc_fm_bench.tasks.split_gears import (
    EXCLUDED,
    GEARS_COMPAT,
    SUBGROUPS,
    GearsCompat,
    fit_seen_counts,
    from_gears_label,
    gears_simulation_split,
    simulation_split,
    to_gears_label,
)
from sc_fm_bench.tasks.splits import assert_disjoint_groups


def synthetic_labels(n_genes: int = 20, n_combos: int = 60, seed: int = 0) -> list[str]:
    """Return package labels: control, all singles and random combos."""
    genes = [f"G{i:02d}" for i in range(n_genes)]
    pairs = list(itertools.combinations(genes, 2))
    rng = random.Random(seed)
    combos = ["+".join(pair) for pair in rng.sample(pairs, n_combos)]
    return ["control", *genes, *combos]


# --- Verbatim-logic oracle of GEARS DataSplitter (global legacy RNG) ---------


def _oracle_perts_from_genes(genes, pert_list, type_):  # type: ignore[no-untyped-def]
    singles = [p for p in pert_list if ("ctrl" in p) and (p != "ctrl")]
    combos = [p for p in pert_list if "ctrl" not in p]
    candidates = singles if type_ == "single" else combos
    out = []
    for p in candidates:
        parts = p.split("+")
        parsed = (
            [parts[1] if parts[0] == "ctrl" else parts[0]]
            if ("ctrl" in p and p != "ctrl")
            else [parts[0], parts[1]]
        )
        for g in genes:
            if g in parsed:
                out.append(p)
                break
    return out


def _oracle_genes(perts):  # type: ignore[no-untyped-def]
    gene_list = [p.split("+") for p in np.unique(perts)]
    gene_list = [item for sub in gene_list for item in sub]
    return np.unique([g for g in gene_list if g != "ctrl"])


def _oracle_split(pert_list, tgs, frac, seed):  # type: ignore[no-untyped-def]
    unique_pert_genes = _oracle_genes(pert_list)
    pert_train, pert_test = [], []
    np.random.seed(seed=seed)
    train_genes = np.random.choice(
        unique_pert_genes, int(len(unique_pert_genes) * tgs), replace=False
    )
    ood_genes = np.setdiff1d(unique_pert_genes, train_genes)
    pert_train.extend(_oracle_perts_from_genes(train_genes, pert_list, "single"))
    pert_combo = _oracle_perts_from_genes(train_genes, pert_list, "combo")
    seen1 = [
        x for x in pert_combo if len([t for t in x.split("+") if t in train_genes]) == 1
    ]
    pert_test.extend(seen1)
    pert_combo = np.setdiff1d(pert_combo, seen1)
    np.random.seed(seed=seed)
    combo_train = np.random.choice(
        pert_combo, int(len(pert_combo) * frac), replace=False
    )
    seen2 = np.setdiff1d(pert_combo, combo_train).tolist()
    pert_test.extend(seen2)
    pert_train.extend(combo_train)
    unseen = _oracle_perts_from_genes(ood_genes, pert_list, "single")
    combo_ood = _oracle_perts_from_genes(ood_genes, pert_list, "combo")
    pert_test.extend(unseen)
    seen0 = [
        x for x in combo_ood if len([t for t in x.split("+") if t in train_genes]) == 0
    ]
    pert_test.extend(seen0)
    return (
        pert_train,
        pert_test,
        {
            "combo_seen0": seen0,
            "combo_seen1": seen1,
            "combo_seen2": seen2,
            "unseen_single": unseen,
        },
    )


def _oracle(conditions, seed):  # type: ignore[no-untyped-def]
    np.random.seed(seed=seed)
    unique = [p for p in dict.fromkeys(conditions) if p != "ctrl"]
    train, test, test_sub = _oracle_split(unique, 0.75, 0.75, seed)
    train, val, val_sub = _oracle_split(train, 0.9, 0.9, seed)
    train.append("ctrl")
    return train, val, test, test_sub, val_sub


@pytest.mark.parametrize("seed", [1, 2, 3, 7])
def test_matches_gears_oracle(seed: int) -> None:
    """Sets and subgroups equal a verbatim port using NumPy's global RNG."""
    labels = synthetic_labels(n_genes=24, n_combos=80, seed=seed)
    conditions = [to_gears_label(label) for label in labels]
    split = gears_simulation_split(conditions, seed=seed)
    train, val, test, test_sub, val_sub = _oracle(conditions, seed)
    assert set(split.train) == {str(x) for x in train}
    assert set(split.val) == {str(x) for x in val}
    assert set(split.test) == {str(x) for x in test}
    for name in SUBGROUPS:
        assert set(split.test_subgroup[name]) == {str(x) for x in test_sub[name]}
        assert set(split.val_subgroup[name]) == {str(x) for x in val_sub[name]}


def test_subgroups_count_val_singles_as_seen_like_gears() -> None:
    """Regression: "seen" means a train *or* val single, as in GEARS.

    GEARS ``DataSplitter.split_data`` (commit f374e43, ``gears/data_utils.py``
    L157-160) returns ``test_subgroup`` from the first ``get_simulation_split``
    call, before that call's train part is re-split into train/val
    (L161-164). A seen gene can therefore have its single perturbation in val
    only. The port keeps this definition; ``fit_seen_counts`` gives the
    stricter count against the set a model is fitted on.
    """
    found_val_only = False
    for seed in (1, 2, 3, 7):
        labels = synthetic_labels(n_genes=24, n_combos=80, seed=seed)
        conditions = [to_gears_label(label) for label in labels]
        _, _, _, test_sub, _ = _oracle(conditions, seed)
        split = simulation_split(labels, seed=seed)
        expected = {
            from_gears_label(str(x)): name for name, xs in test_sub.items() for x in xs
        }
        assert split.test_subgroup == expected
        train_only = fit_seen_counts(split, split.train)
        both = fit_seen_counts(split, split.train + split.val)
        for label, group in split.test_subgroup.items():
            gears_seen = 0 if group == "unseen_single" else int(group[-1])
            assert both[label] == gears_seen
            assert train_only[label] <= gears_seen
            found_val_only |= train_only[label] < gears_seen
    assert found_val_only, "expected seen genes whose single is only in val"


def test_partitions_are_disjoint_and_complete() -> None:
    """Train, val and test are disjoint and cover every label exactly once."""
    labels = synthetic_labels()
    split = simulation_split(labels, seed=1)
    assert_disjoint_groups(split.train, split.test)
    assert_disjoint_groups(split.val, split.test)
    assert_disjoint_groups(split.train, split.val)
    assert sorted(split.train + split.val + split.test) == sorted(labels)
    assert "control" in split.train
    assert set(split.test_subgroup) == set(split.test)
    assert set(split.val_subgroup) == set(split.val)
    assignment = split.assignment()
    assert assignment["control"] == "train"
    assert {assignment[label] for label in split.test} == {"test"}


def test_subgroup_definitions() -> None:
    """Subgroups follow the number of 'seen' genes of the first-stage split."""
    labels = synthetic_labels(n_genes=20, n_combos=80)
    split = simulation_split(labels, seed=1)
    seen = {
        label
        for label in split.train + split.val
        if label != "control" and "+" not in label
    }
    assert len(seen) == int(20 * 0.75)
    for label, group in split.test_subgroup.items():
        n_seen = sum(gene in seen for gene in label.split("+"))
        if group == "unseen_single":
            assert "+" not in label and n_seen == 0
        else:
            assert "+" in label
            assert n_seen == int(group[-1])
    for label in split.train + split.val:
        if "+" in label:
            assert all(gene in seen for gene in label.split("+"))


def test_determinism_and_order_invariance() -> None:
    """Equal seeds give equal splits regardless of label order."""
    labels = synthetic_labels()
    shuffled = labels.copy()
    random.Random(5).shuffle(shuffled)
    first = simulation_split(labels, seed=3)
    assert first == simulation_split(shuffled * 2, seed=3)
    assert first != simulation_split(labels, seed=4)


def test_orientation_changes_only_seen2_sampling() -> None:
    """Combo orientation can change seen-2 membership but not seen sets."""
    labels = synthetic_labels(n_combos=80)
    flipped = {
        label: list(reversed(label.split("+"))) for label in labels if "+" in label
    }
    a = simulation_split(labels, seed=1)
    b = simulation_split(labels, seed=1, orientation=flipped)
    for group in ("unseen_single", "combo_seen0", "combo_seen1"):
        assert {k for k, v in a.test_subgroup.items() if v == group} == {
            k for k, v in b.test_subgroup.items() if v == group
        }


def test_label_adapters() -> None:
    """Package and GEARS labels convert both ways."""
    assert to_gears_label("control") == "ctrl"
    assert to_gears_label("A") == "A+ctrl"
    assert to_gears_label("A+B") == "A+B"
    assert to_gears_label("A+B", ["B", "A"]) == "B+A"
    with pytest.raises(ValueError, match="Orientation"):
        to_gears_label("A+B", ["A", "C"])
    assert from_gears_label("ctrl") == "control"
    assert from_gears_label("A+ctrl") == "A"
    assert from_gears_label("ctrl+A") == "A"
    assert from_gears_label("B+A") == "A+B"


def test_group_leakage_raises() -> None:
    """Directly supplied overlapping groups are rejected."""
    with pytest.raises(ValueError, match="leakage"):
        assert_disjoint_groups(["a"], ["a"])


def _rename(label: str, aliases: dict[str, str]) -> str:
    if label == "control":
        return label
    return "+".join(sorted(aliases.get(gene, gene) for gene in label.split("+")))


def test_compat_aliases_and_exclusions_match_renamed_split() -> None:
    """Aliases and exclusions equal splitting pre-renamed, pre-filtered labels."""
    labels = synthetic_labels(n_genes=24, n_combos=80)
    aliases = {"G05": "Z05", "G07": "A07"}
    compat = GearsCompat(aliases=aliases, excluded_genes=frozenset({"G03"}))
    split = simulation_split(labels, seed=2, compat=compat)
    dropped = [label for label in labels if "G03" in label.split("+")]
    assert split.excluded == sorted(dropped)
    assert {split.assignment()[label] for label in dropped} == {EXCLUDED}
    renamed = {label: _rename(label, aliases) for label in labels}
    kept = [renamed[label] for label in labels if label not in dropped]
    reference = simulation_split(kept, seed=2)
    back = {v: k for k, v in renamed.items()}
    assert sorted(back[x] for x in reference.test) == split.test
    assert sorted(back[x] for x in reference.val) == split.val
    assert {back[k]: v for k, v in reference.test_subgroup.items()} == (
        split.test_subgroup
    )
    plain = simulation_split([x for x in labels if x not in dropped], seed=2)
    assert plain.excluded == []


def test_compat_rejects_colliding_aliases() -> None:
    """Two labels that alias to the same GEARS condition are an error."""
    compat = GearsCompat(aliases={"A": "B"})
    with pytest.raises(ValueError, match="collide"):
        simulation_split(["control", "A", "B", "C", "A+C"], compat=compat)


def test_norman_compat_entry() -> None:
    """Norman uses GEARS' RHOXF2BB symbol and drops genes outside its graph."""
    norman = GEARS_COMPAT["norman2019"]
    assert norman.aliases == {"RHOXF2": "RHOXF2BB"}
    assert norman.excluded_genes == {"IER5L", "KIAA1804", "RHOXF2BB"}
    labels = ["control", "RHOXF2", "RHOXF2+SET", "SET", "IER5L+LYL1", "LYL1"]
    split = simulation_split(labels, compat=norman)
    assert split.excluded == ["IER5L+LYL1", "RHOXF2", "RHOXF2+SET"]
