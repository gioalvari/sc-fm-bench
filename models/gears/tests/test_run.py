"""Unit tests of the GEARS runner helpers (no training)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from scfmbench_gears.run import (
    GO_FILES,
    build_gears_adata,
    check_go_files,
    from_gears_label,
    gears_split,
    genes_missing_from_go,
    to_gears_label,
)


def test_label_mapping_round_trips() -> None:
    """Package labels map to GEARS conditions and back."""
    cases = {"control": "ctrl", "A": "A+ctrl", "A+B": "A+B"}
    for label, condition in cases.items():
        assert to_gears_label(label) == condition
        assert from_gears_label(condition) == label
    assert from_gears_label("ctrl+A") == "A"


def test_gears_split_and_go_coverage() -> None:
    """The custom split keeps every set; missing GO genes are reported."""
    split = {"train": ["control", "A", "A+B"], "val": ["B"], "test": ["C+D"]}
    out = gears_split(split)
    assert out == {
        "train": ["ctrl", "A+ctrl", "A+B"],
        "val": ["B+ctrl"],
        "test": ["C+D"],
    }
    conditions = [c for names in out.values() for c in names]
    assert genes_missing_from_go(conditions, ["A", "B", "C"]) == ["D"]


def test_build_gears_adata_keeps_cells_and_genes() -> None:
    """Cells, gene order and values are unchanged; GEARS columns are added."""
    x = np.array([[0.0, 1.5], [2.0, 0.0], [0.5, 0.5]], dtype=np.float32)
    prepared = AnnData(
        X=x,
        obs=pd.DataFrame(
            {"perturbation": ["control", "A", "A+B"]}, index=["a", "b", "c"]
        ),
        var=pd.DataFrame(index=["g1", "g2"]),
    )
    out = build_gears_adata(prepared)
    assert out.obs["condition"].tolist() == ["ctrl", "A+ctrl", "A+B"]
    assert set(out.obs["cell_type"]) == {"K562"}
    assert out.var["gene_name"].tolist() == ["g1", "g2"]
    np.testing.assert_array_equal(out.X.toarray(), x)


def test_check_go_files(tmp_path: Path) -> None:
    """Missing or corrupted GO files are rejected before GEARS downloads them."""
    with pytest.raises(FileNotFoundError, match="gene2go_all.pkl"):
        check_go_files(tmp_path)
    for name in GO_FILES:
        (tmp_path / name).write_bytes(b"x")
    with pytest.raises(ValueError, match="SHA-256"):
        check_go_files(tmp_path)
