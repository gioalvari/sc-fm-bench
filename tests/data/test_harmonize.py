"""Tests for harmonisation, labels and preprocessing helpers."""

import zipfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from sc_fm_bench.data import harmonize
from sc_fm_bench.data.labels import is_combo, label_genes, make_label
from sc_fm_bench.data.preprocess import (
    dispersion_scores,
    library_sizes,
    normalize_log1p,
    pseudobulk,
    select_hvgs,
    select_top_mean_genes,
)


def test_labels_round_trip() -> None:
    """Canonical labels sort combo genes and treat control specially."""
    assert make_label([]) == "control"
    assert make_label(["B", "A", "A"]) == "A+B"
    assert label_genes("control") == []
    assert label_genes("A+B") == ["A", "B"]
    assert is_combo("A+B") and not is_combo("A")


def test_scperturb_label_mapping() -> None:
    """scPerturb labels map to the shared convention."""
    assert harmonize.scperturb_label("control") == "control"
    assert harmonize.scperturb_label("KLF1") == "KLF1"
    assert harmonize.scperturb_label("RUNX1T1_CEBPE") == "CEBPE+RUNX1T1"


def test_normalize_log1p_matches_manual() -> None:
    """Normalisation equals log1p(x / total * 1e4) and keeps zero rows zero."""
    counts = np.array([[1.0, 3.0, 0.0], [0.0, 0.0, 0.0], [2.0, 2.0, 4.0]])
    result = normalize_log1p(sp.csr_matrix(counts)).toarray()
    expected = np.log1p(counts[[0, 2]] / counts[[0, 2]].sum(1, keepdims=True) * 1e4)
    np.testing.assert_allclose(result[[0, 2]], expected, rtol=1e-5)
    assert not result[1].any()
    assert sp.issparse(normalize_log1p(counts))


def test_hvg_forces_targets_and_respects_n() -> None:
    """Forced genes are always kept; total equals n_top when possible."""
    rng = np.random.default_rng(0)
    matrix = rng.poisson(rng.gamma(2, 2, size=30), size=(200, 30)).astype(float)
    matrix[:, 5] = 0.0
    genes = [f"g{i}" for i in range(30)]
    chosen = select_hvgs(np.log1p(matrix), genes, 10, force_include=["g5", "zz"])
    assert len(chosen) == 10 and "g5" in chosen
    assert chosen == sorted(chosen, key=genes.index)
    dense_scores = dispersion_scores(np.log1p(matrix))
    sparse_scores = dispersion_scores(sp.csr_matrix(np.log1p(matrix)))
    np.testing.assert_allclose(dense_scores, sparse_scores)
    assert np.isneginf(dense_scores[5])
    assert np.isneginf(dispersion_scores(np.zeros((3, 2)))).all()


def test_pseudobulk_means() -> None:
    """Pseudobulk averages cells per label, sorted by label."""
    matrix = sp.csr_matrix(np.array([[1.0, 0.0], [3.0, 2.0], [5.0, 5.0]]))
    frame = pseudobulk(matrix, ["b", "b", "a"], ["x", "y"])
    assert list(frame.index) == ["a", "b"]
    np.testing.assert_allclose(frame.loc["b"], [2.0, 1.0])
    dense = pseudobulk(matrix.toarray(), ["b", "b", "a"], ["x", "y"])
    pd.testing.assert_frame_equal(frame, dense)


def test_load_synthetic_is_harmonised() -> None:
    """The synthetic dataset is harmonised with counts and canonical labels."""
    adata = harmonize.load_dataset("synthetic")
    labels = set(adata.obs["perturbation"].astype(str))
    assert "control" in labels
    assert any("+" in label for label in labels)
    assert "counts" in adata.layers
    assert adata.uns["dataset"] == "synthetic"
    assert "synthetic" in harmonize.available_datasets()


def test_harmonize_rejects_bad_input() -> None:
    """Non-count matrices and missing controls are rejected."""
    obs = pd.DataFrame({"perturbation": ["control", "A"]}, index=["c1", "c2"])
    with pytest.raises(ValueError, match="raw integer counts"):
        harmonize.harmonize_scperturb(ad.AnnData(X=np.array([[0.5], [1.0]]), obs=obs))
    obs_no_ctrl = pd.DataFrame({"perturbation": ["A", "B"]}, index=["c1", "c2"])
    with pytest.raises(ValueError, match="No control"):
        harmonize.harmonize_scperturb(
            ad.AnnData(X=np.array([[1.0], [2.0]]), obs=obs_no_ctrl)
        )


def test_load_dataset_from_file_and_missing(tmp_path: Path) -> None:
    """Registry datasets are read from the cache dir; missing files raise."""
    with pytest.raises(FileNotFoundError, match="scfmbench download"):
        harmonize.load_dataset("norman2019", root=tmp_path, download=False)
    from sc_fm_bench.data.synthetic import make_synthetic_perturbation_data

    raw = make_synthetic_perturbation_data(n_targets=4, n_other_genes=4, n_combos=2)
    raw.write_h5ad(tmp_path / "NormanWeissman2019_filtered.h5ad")
    loaded = harmonize.load_dataset("norman2019", root=tmp_path, download=False)
    assert loaded.uns["dataset"] == "norman2019"
    assert loaded.n_vars == 8


def test_csc_and_csr_normalisation_agree() -> None:
    """The chunked CSC path equals the CSR path and shares index arrays."""
    rng = np.random.default_rng(1)
    counts = rng.poisson(1.0, size=(50, 30)).astype(np.float32)
    counts[3] = 0.0
    csr = normalize_log1p(sp.csr_matrix(counts))
    csc_in = sp.csc_matrix(counts)
    csc = normalize_log1p(csc_in)
    assert csc.format == "csc"
    assert np.shares_memory(csc.indices, csc_in.indices)
    np.testing.assert_array_equal(csr.toarray(), csc.toarray())
    totals = library_sizes(sp.csc_matrix(counts))
    np.testing.assert_array_equal(totals, counts.sum(axis=1))
    np.testing.assert_array_equal(library_sizes(counts), counts.sum(axis=1))
    subset = normalize_log1p(sp.csr_matrix(counts[:, :10]), totals=totals)
    np.testing.assert_array_equal(subset.toarray(), csr.toarray()[:, :10])


def test_hvg_on_counts_with_mask_equals_lognorm_subset() -> None:
    """On-the-fly normalisation with a row mask equals the materialised path."""
    rng = np.random.default_rng(2)
    counts = rng.poisson(rng.gamma(2, 2, size=40), size=(120, 40)).astype(np.float32)
    genes = [f"g{i}" for i in range(40)]
    mask = rng.random(120) < 0.6
    lognorm = normalize_log1p(sp.csr_matrix(counts))
    expected = select_hvgs(lognorm[mask], genes, 12, force_include=["g1"])
    totals = library_sizes(counts)
    for matrix in (sp.csc_matrix(counts), counts):
        chosen = select_hvgs(
            matrix,
            genes,
            12,
            force_include=["g1"],
            row_mask=mask,
            counts_totals=totals,
        )
        assert chosen == expected
    np.testing.assert_allclose(
        dispersion_scores(lognorm, row_mask=mask),
        dispersion_scores(lognorm[mask].toarray()),
    )


def test_harmonize_can_keep_counts_in_x() -> None:
    """normalize=False keeps raw counts in .X and stores library sizes."""
    adata = harmonize.load_dataset("synthetic", normalize=False)
    assert adata.uns["x_is_counts"]
    assert adata.X is adata.layers["counts"]
    np.testing.assert_allclose(
        adata.obs["total_counts"], np.asarray(adata.X.sum(axis=1)).ravel()
    )


def test_gears_condition_label() -> None:
    """GEARS conditions map to package labels."""
    assert harmonize.gears_condition_label("ctrl") == "control"
    assert harmonize.gears_condition_label("KLF1+ctrl") == "KLF1"
    assert harmonize.gears_condition_label("ctrl+KLF1") == "KLF1"
    assert harmonize.gears_condition_label("CEBPE+CEBPB") == "CEBPB+CEBPE"


def gears_lognorm_adata() -> ad.AnnData:
    """Small GEARS-format AnnData with log-normalised expression."""
    x = np.log1p(np.array([[1.0, 0.0], [2.0, 1.0], [0.0, 3.0], [1.0, 1.0]]))
    obs = pd.DataFrame(
        {"condition": ["ctrl", "A+ctrl", "B+A", "ctrl"]},
        index=[f"c{i}" for i in range(4)],
    )
    return ad.AnnData(X=x, obs=obs, var=pd.DataFrame(index=["A", "B"]))


def test_harmonize_gears_lognorm_keeps_expression() -> None:
    """X is kept as distributed; labels and source conditions are recorded."""
    source = gears_lognorm_adata()
    out = harmonize.harmonize_gears_lognorm(source)
    assert out.uns["x_is_counts"] is False
    assert not out.layers
    np.testing.assert_allclose(out.X.toarray(), source.X, rtol=1e-6)
    assert list(out.obs["perturbation"]) == ["control", "A", "A+B", "control"]
    assert list(out.obs["perturbation_raw"]) == ["ctrl", "A+ctrl", "B+A", "ctrl"]


def test_harmonize_gears_lognorm_rejects_bad_input() -> None:
    """Negative values or a missing control raise."""
    bad = gears_lognorm_adata()
    bad.X = -bad.X - 1.0
    with pytest.raises(ValueError, match="non-negative"):
        harmonize.harmonize_gears_lognorm(bad)
    no_control = gears_lognorm_adata()
    no_control.obs["condition"] = ["A+ctrl"] * 4
    with pytest.raises(ValueError, match="No control"):
        harmonize.harmonize_gears_lognorm(no_control)


def test_select_top_mean_genes() -> None:
    """Top control-mean genes plus forced targets, in column order."""
    x = np.array([[5.0, 1.0, 3.0, 0.0], [5.0, 1.0, 3.0, 0.0], [0.0, 9.0, 0.0, 9.0]])
    genes = ["a", "b", "c", "d"]
    mask = np.array([True, True, False])
    assert select_top_mean_genes(x, genes, 2, row_mask=mask) == ["a", "c"]
    assert select_top_mean_genes(x, genes, 2, ["d"], row_mask=mask) == [
        "a",
        "c",
        "d",
    ]
    assert select_top_mean_genes(sp.csr_matrix(x), genes, 1) == ["b"]


def test_select_top_mean_genes_on_counts_equals_lognorm() -> None:
    """Raw counts with totals give the same genes as log-normalised input."""
    rng = np.random.default_rng(1)
    counts = rng.poisson(2.0, size=(30, 12)).astype(np.float32)
    totals = library_sizes(counts)
    genes = [f"g{i}" for i in range(12)]
    expected = select_top_mean_genes(normalize_log1p(counts).toarray(), genes, 5)
    got = select_top_mean_genes(sp.csr_matrix(counts), genes, 5, counts_totals=totals)
    assert got == expected


def test_load_zipped_gears_dataset(tmp_path: Path) -> None:
    """The scFoundation Norman copy is extracted from its zip and harmonised."""
    from sc_fm_bench.data.registry import get_dataset_spec

    spec = get_dataset_spec("norman2019_scfoundation")
    assert spec.archive_member is not None
    h5ad = tmp_path / "member.h5ad"
    gears_lognorm_adata().write_h5ad(h5ad)
    with zipfile.ZipFile(tmp_path / spec.filename, "w") as bundle:
        bundle.write(h5ad, spec.archive_member)
    loaded = harmonize.load_dataset(
        "norman2019_scfoundation", root=tmp_path, download=False
    )
    assert loaded.uns["dataset"] == "norman2019_scfoundation"
    assert loaded.uns["x_is_counts"] is False
    assert (tmp_path / Path(spec.archive_member).name).is_file()
