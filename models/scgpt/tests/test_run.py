"""Unit tests of the scGPT runner helpers (no fine-tuning, no checkpoint)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch
from anndata import AnnData, read_h5ad
from sc_fm_bench.runner import ExternalCompute

from scfmbench_scgpt.embeddings import coverage, encoder_output, lookup
from scfmbench_scgpt.run import (
    CHECKPOINT_FILES,
    COMPUTE_JSON,
    MEANS_PARQUET,
    PREDICTIONS_H5AD,
    PairedCells,
    best_epoch,
    build_graph,
    check_checkpoint,
    chunk_weights,
    extrapolate_hours,
    from_gears_label,
    input_panel,
    load_fit_cells,
    make_sidecar,
    pair_controls,
    pert_positions,
    target_genes,
    to_gears_label,
    vocab_ids,
    write_predictions,
)

GENES = ["g1", "g2", "A", "B"]


def _export(tmp_path: Path) -> Path:
    """Write a tiny ``export-split`` hand-off (control, train, val, test)."""
    labels = ["control"] * 4 + ["A"] * 2 + ["B"] * 2 + ["A+B"] * 2
    split = ["train"] * 6 + ["val"] * 2 + ["test"] * 2
    rng = np.random.default_rng(0)
    x = sp.csr_matrix(rng.random((len(labels), len(GENES))).astype(np.float32))
    obs = pd.DataFrame(
        {"perturbation": labels, "split": split},
        index=[f"c{i}" for i in range(len(labels))],
    )
    AnnData(X=x, obs=obs, var=pd.DataFrame(index=GENES)).write_h5ad(
        tmp_path / "prepared.h5ad"
    )
    payload = {
        "train": ["control", "A"],
        "val": ["B"],
        "test": ["A+B"],
        "genes": GENES,
        "split_seed": 1,
    }
    (tmp_path / "split.json").write_text(json.dumps(payload), encoding="utf-8")
    return tmp_path


def test_label_mapping_round_trips() -> None:
    """Package labels map to GEARS conditions and back."""
    cases = {"control": "ctrl", "A": "A+ctrl", "A+B": "A+B"}
    for label, condition in cases.items():
        assert to_gears_label(label) == condition
        assert from_gears_label(condition) == label


def test_input_panel_appends_missing_targets() -> None:
    """Targets outside the prepared genes are appended once, in order."""
    labels = ["control", "A", "X+A", "B+Y", "X"]
    assert target_genes(labels) == ["A", "X", "B", "Y"]
    panel = input_panel(["g1", "A", "B"], labels)
    assert panel == ["g1", "A", "B", "X", "Y"]
    positions = pert_positions(labels, panel)
    assert positions == {
        "control": [],
        "A": [1],
        "X+A": [3, 1],
        "B+Y": [2, 4],
        "X": [3],
    }


def test_vocab_ids_use_aliases_and_pad() -> None:
    """Missing genes get <pad>; outdated target symbols use the alias."""
    vocab = {"g1": 5, "CBARP": 7, "<pad>": 0}
    ids, missing = vocab_ids(["g1", "C19orf26", "zz"], vocab, pad_id=0)
    assert ids.tolist() == [5, 7, 0]
    assert missing == ["zz"]


def test_pair_controls_follows_gears_rule() -> None:
    """Control cells are their own input; perturbed cells get a control cell."""
    labels = np.array(["control", "A", "control", "A+B", "B"])
    rows = pair_controls(labels, np.random.default_rng(0))
    assert rows[0] == 0 and rows[2] == 2
    assert set(rows[[1, 3, 4]]) <= {0, 2}
    with pytest.raises(ValueError, match="No control"):
        pair_controls(np.array(["A"]), np.random.default_rng(0))


def test_build_graph_matches_gears_002_layout() -> None:
    """Cell graphs equal cell-gears 0.0.2 ``PertData.create_cell_graph``."""
    from gears.pertdata import PertData

    expression = np.array([0.0, 1.5, 2.0, 0.5], dtype=np.float32)
    target = np.array([1.0, 0.0, 3.0, 0.25], dtype=np.float32)
    ours = build_graph(expression, target, [1, 3], "A+B")
    ref = PertData.create_cell_graph(
        None, expression[None, :], target[None, :], [0], "A+B", [1, 3]
    )
    torch.testing.assert_close(ours.x, ref.x)
    torch.testing.assert_close(ours.y, ref.y)
    assert ours.pert == ref.pert


def test_paired_cells_batch_like_tutorial() -> None:
    """A PyG batch has the shapes the tutorial's train loop reshapes."""
    from torch_geometric.loader import DataLoader

    matrix = sp.csr_matrix(np.arange(12, dtype=np.float32).reshape(3, 4))
    cells = PairedCells(
        matrix,
        np.array([1, 2]),
        np.array([0, 0]),
        ["A", "control"],
        {"A": [2], "control": []},
    )
    batch = next(iter(DataLoader(cells, batch_size=2, shuffle=False)))  # type: ignore[arg-type]
    assert batch.x.shape == (8, 2) and batch.y.shape == (2, 4)
    values = batch.x[:, 0].view(2, 4)
    flags = batch.x[:, 1].long().view(2, 4)
    torch.testing.assert_close(values[0], torch.tensor([0.0, 1, 2, 3]))
    torch.testing.assert_close(batch.y[0], torch.tensor([4.0, 5, 6, 7]))
    assert flags.tolist() == [[0, 0, 1, 0], [0, 0, 0, 0]]
    assert batch.pert == ["A+ctrl", "ctrl"]


def test_chunk_weights_make_accumulation_exact() -> None:
    """Weighted chunk losses sum to scGPT's masked MSE of the whole batch."""
    from scgpt.loss import masked_mse_loss

    gen = torch.Generator().manual_seed(0)
    pred = torch.rand(6, 5, generator=gen)
    target = torch.rand(6, 5, generator=gen)
    mask = torch.ones(6, 5, dtype=torch.bool)
    mask[:, -1] = False  # appended target column, excluded from the loss
    full = masked_mse_loss(pred, target, mask)
    parts = [slice(0, 4), slice(4, 6)]
    weights = chunk_weights([int(mask[p].sum()) for p in parts])
    summed = sum(
        w * masked_mse_loss(pred[p], target[p], mask[p])
        for p, w in zip(parts, weights, strict=True)
    )
    torch.testing.assert_close(summed, full)


def test_best_epoch_follows_tutorial_rule() -> None:
    """Highest validation Pearson above 0 wins; first one on ties."""
    assert best_epoch([0.8, 0.9, 0.85, 0.9]) == 2
    assert best_epoch([-0.1]) is None
    assert best_epoch([]) is None


def test_extrapolate_hours_from_smoke_timings() -> None:
    """Full-run hours: drop_last batches, val pass per epoch, 300-cell pools."""
    estimate = extrapolate_hours(
        seconds_per_batch=0.5,
        train_cells=64 * 100 + 10,  # the last partial batch is dropped
        val_seconds_per_cell=0.01,
        val_cells=1000,
        predict_seconds_per_cell=0.002,
        n_test=10,
        preprocess_seconds=60.0,
    )
    epoch_seconds = 100 * 0.5 + 1000 * 0.01
    seed_seconds = 60.0 + 15 * epoch_seconds + 10 * 300 * 0.002
    assert estimate["est_train_batches_per_epoch"] == 100
    assert estimate["est_hours_per_epoch"] == pytest.approx(epoch_seconds / 3600)
    assert estimate["est_hours_per_seed"] == pytest.approx(seed_seconds / 3600)
    one = extrapolate_hours(
        seconds_per_batch=1.0,
        train_cells=64,
        val_seconds_per_cell=0.0,
        val_cells=0,
        predict_seconds_per_cell=0.0,
        n_test=0,
        epochs=1,
    )
    assert one["est_hours_per_seed"] == pytest.approx(1 / 3600)


def test_check_checkpoint(tmp_path: Path) -> None:
    """Missing or altered checkpoint files are rejected."""
    with pytest.raises(FileNotFoundError, match="args.json"):
        check_checkpoint(tmp_path)
    for name in CHECKPOINT_FILES:
        (tmp_path / name).write_bytes(b"x")
    with pytest.raises(ValueError, match="SHA-256"):
        check_checkpoint(tmp_path)


def test_load_fit_cells_drops_test_cells(tmp_path: Path) -> None:
    """Only train (incl. control) and val cells reach the model."""
    split, prepared = load_fit_cells(_export(tmp_path))
    assert split["test"] == ["A+B"]
    assert set(prepared.obs["perturbation"]) == {"control", "A", "B"}
    assert prepared.n_obs == 8
    assert list(prepared.var_names) == GENES


def test_load_fit_cells_checks_genes(tmp_path: Path) -> None:
    """A gene order that differs from split.json stops the run."""
    path = _export(tmp_path)
    payload = json.loads((path / "split.json").read_text(encoding="utf-8"))
    payload["genes"] = GENES[::-1]
    (path / "split.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="genes differ"):
        load_fit_cells(path)


def test_outputs_follow_prediction_contract(tmp_path: Path) -> None:
    """Means, cells and sidecar match docs/PREDICTION_CONTRACT.md."""
    means = pd.DataFrame(
        [[0.5, -0.1, 1.0, 2.0]],
        index=pd.Index(["A+B"], name="perturbation"),
        columns=pd.Index(GENES),
    )
    control = sp.csr_matrix(np.full((3, 4), 0.5, dtype=np.float32))
    notes = write_predictions(means, control, tmp_path, n_cells=5, seed=1)
    assert any("< 0" in note for note in notes)
    saved = pd.read_parquet(tmp_path / MEANS_PARQUET)
    pd.testing.assert_frame_equal(saved, means)
    cells = read_h5ad(tmp_path / PREDICTIONS_H5AD)
    assert list(cells.var_names) == GENES
    assert (cells.obs["perturbation"] == "A+B").sum() == 5
    x = cells.X.toarray() if sp.issparse(cells.X) else np.asarray(cells.X)
    assert np.isfinite(x).all() and (x >= 0).all()

    sidecar = make_sidecar(
        seed=1,
        device_type="mps",
        device_name="mps:arm64",
        total_hours=0.5,
        n_parameters=10,
        budget={
            "epochs": 15,
            "best_epoch": None,
            "frozen_parameters": 0,
            "gpu_name": "NVIDIA GeForce RTX 4090",
            "est_hours_per_seed": 3.5,
        },
        fit_seconds=1.0,
        predict_seconds=2.0,
        notes=notes,
    )
    (tmp_path / COMPUTE_JSON).write_text(json.dumps(sidecar), encoding="utf-8")
    parsed = ExternalCompute.model_validate_json(
        (tmp_path / COMPUTE_JSON).read_text(encoding="utf-8")
    )
    assert parsed.cell_level_model is False
    assert parsed.gpu_hours == 0.5
    assert parsed.finetune_budget["gpu_name"] == "NVIDIA GeForce RTX 4090"
    cpu = make_sidecar(
        seed=1,
        device_type="cpu",
        device_name="cpu",
        total_hours=0.5,
        n_parameters=10,
        budget={},
        fit_seconds=1.0,
        predict_seconds=2.0,
        notes=[],
    )
    assert cpu["gpu_hours"] == 0.0


def test_encoder_output_matches_scgpt_gene_encoder() -> None:
    """The exported embedding equals scGPT's GeneEncoder (embedding + norm)."""
    from scgpt.model.generation_model import GeneEncoder

    torch.manual_seed(0)
    encoder = GeneEncoder(10, 8)
    with torch.no_grad():
        encoder.enc_norm.weight.uniform_()
        encoder.enc_norm.bias.uniform_()
        expected = encoder(torch.tensor([2, 5])).numpy()
    ours = encoder_output(
        encoder.embedding.weight.detach().numpy()[[2, 5]],
        encoder.enc_norm.weight.detach().numpy(),
        encoder.enc_norm.bias.detach().numpy(),
    )
    np.testing.assert_allclose(ours, expected, rtol=1e-5, atol=1e-5)


def test_lookup_and_coverage() -> None:
    """Coverage counts genes and targets, aliases resolve old symbols."""
    found, missing = lookup(["g1", "C3orf72", "zz"], {"g1": 1, "FOXL2NB": 2})
    assert found == {"g1": 1, "C3orf72": 2}
    assert missing == ["zz"]
    summary = coverage(["g1", "zz"], ["C3orf72", "zz"], missing)
    assert summary["genes_in_vocab"] == 1
    assert summary["targets_in_vocab"] == 1
    assert summary["targets_missing"] == ["zz"]
    assert summary["targets_via_alias"] == ["C3orf72"]
