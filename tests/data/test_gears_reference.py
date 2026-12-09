"""Tests for the GEARS reference data helpers and split fidelity."""

import pickle
import zipfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sc_fm_bench.data import gears_reference as gr
from sc_fm_bench.data.registry import DatasetSpec
from sc_fm_bench.tasks.split_gears import (
    GEARS_COMPAT,
    from_gears_label,
    gears_simulation_split,
    simulation_split,
)

CONDITIONS = [
    "ctrl",
    "A+ctrl",
    "ctrl+A",
    "B+ctrl",
    "C+ctrl",
    "D+ctrl",
    "X+ctrl",
    "A+B",
    "B+C",
    "C+D",
    "A+D",
    "A+X",
]


def _write_gears_files(directory: Path) -> None:
    (directory / "norman").mkdir(parents=True)
    obs = pd.DataFrame(
        {"condition": pd.Categorical(CONDITIONS * 2)},
        index=pd.Index([f"c{i}" for i in range(2 * len(CONDITIONS))]),
    )
    ad.AnnData(X=np.zeros((len(obs), 1), dtype=np.float32), obs=obs).write_h5ad(
        directory / gr.NORMAN_H5AD
    )
    with (directory / "gene2go_all.pkl").open("wb") as handle:
        pickle.dump({g: {"GO:1"} for g in "ABCDY"}, handle)
    with (directory / "essential_all_data_pert_genes.pkl").open("wb") as handle:
        pickle.dump(list("ABCDXZ"), handle)


def test_graph_filter_and_reference_split(tmp_path: Path) -> None:
    """GEARS keeps conditions whose genes are all in its graph, then splits."""
    _write_gears_files(tmp_path)
    conditions = gr.read_conditions(tmp_path / gr.NORMAN_H5AD)
    assert conditions == CONDITIONS * 2
    genes = gr.perturbation_graph_genes(
        tmp_path / "gene2go_all.pkl", tmp_path / "essential_all_data_pert_genes.pkl"
    )
    assert genes == set("ABCD")
    assert gr.in_perturbation_graph("ctrl", genes)
    assert gr.in_perturbation_graph("ctrl+A", genes)
    assert not gr.in_perturbation_graph("A+X", genes)
    kept, dropped = gr.filter_conditions(conditions, genes)
    assert dropped == ["A+X", "X+ctrl"]
    assert len(kept) == 2 * (len(CONDITIONS) - 2)
    split = gr.gears_reference_split(conditions, genes, seed=1)
    assert split == gears_simulation_split(kept, seed=1)


def test_fetch_extracts_h5ad(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Files are fetched into <root>/gears and the h5ad is extracted once."""
    staging = tmp_path / "staging"
    _write_gears_files(staging)
    fetched: list[str] = []

    def fake_download(spec: DatasetSpec, destination: Path) -> Path:
        fetched.append(spec.url)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if spec.key == "norman":
            with zipfile.ZipFile(destination, "w") as archive:
                archive.write(staging / gr.NORMAN_H5AD, gr.NORMAN_H5AD)
        else:
            destination.write_bytes((staging / spec.filename).read_bytes())
        return destination

    monkeypatch.setattr(gr, "download_file", fake_download)
    directory = gr.fetch_gears_norman(tmp_path)
    assert directory == gr.gears_dir(tmp_path) == tmp_path / "gears"
    assert (directory / gr.NORMAN_H5AD).is_file()
    assert all(url.startswith("https://dataverse.harvard.edu/") for url in fetched)
    gr.fetch_gears_norman(tmp_path)
    assert len(fetched) == 6


@pytest.mark.network
def test_norman_split_matches_gears_own_data() -> None:
    """Our split of scPerturb Norman equals GEARS' split of its own copy.

    Downloads GEARS' Norman files (~180 MB, ~2.2 GB extracted) and the
    scPerturb Norman file (~700 MB) into the data cache directory.
    """
    from sc_fm_bench.data.download import download_dataset
    from sc_fm_bench.data.harmonize import scperturb_label

    directory = gr.fetch_gears_norman()
    conditions = gr.read_conditions(directory / gr.NORMAN_H5AD)
    genes = gr.perturbation_graph_genes(
        directory / gr.GEARS_FILES["gene2go"].filename,
        directory / gr.GEARS_FILES["essential_genes"].filename,
    )
    backed = ad.read_h5ad(download_dataset("norman2019"), backed="r")
    raw = backed.obs["perturbation"].astype(str).unique().tolist()
    backed.file.close()
    labels = [scperturb_label(value) for value in raw]
    orientation = {scperturb_label(r): r.split("_") for r in raw if "_" in r}
    compat = GEARS_COMPAT["norman2019"]
    gears_labels = {from_gears_label(c) for c in set(conditions)}
    aliased = {
        "+".join(sorted(compat.aliases.get(g, g) for g in label.split("+")))
        if label != "control"
        else label
        for label in labels
    }
    assert gears_labels == aliased
    for seed in (1, 2, 3):
        reference = gr.gears_reference_split(conditions, genes, seed=seed)
        ours = simulation_split(
            labels, seed=seed, orientation=orientation, compat=compat
        )

        def rename(label: str) -> str:
            return "+".join(sorted(compat.aliases.get(g, g) for g in label.split("+")))

        for name in ("train", "val", "test"):
            expected = {from_gears_label(c) for c in getattr(reference, name)}
            assert {rename(x) for x in getattr(ours, name)} == expected
        for group, members in reference.test_subgroup.items():
            expected = {from_gears_label(c) for c in members}
            got = {rename(k) for k, v in ours.test_subgroup.items() if v == group}
            assert got == expected
