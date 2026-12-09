"""Tests for the cell-eval wrapper."""

import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy import sparse

from sc_fm_bench.metrics import run_cell_eval


def _adata(seed: int = 0, n_per_group: int = 20) -> AnnData:
    """Log-normalised cells for control and two perturbations."""
    rng = np.random.default_rng(seed)
    labels = ["control", "A", "B"]
    x = rng.uniform(0.1, 3.0, size=(n_per_group * len(labels), 8))
    x[n_per_group : 2 * n_per_group, 0] += 1.5
    obs = pd.DataFrame(
        {"perturbation": np.repeat(labels, n_per_group)},
        index=[f"c{i}" for i in range(x.shape[0])],
    )
    var = pd.DataFrame(index=[f"g{i}" for i in range(8)])
    return AnnData(X=x.astype(np.float32), obs=obs, var=var)


def test_run_cell_eval_input_validation(tmp_path: Path) -> None:
    """Misaligned genes, labels or non-lognorm input fail before cell-eval."""
    pred, real = _adata(0), _adata(1)
    swapped = pred[:, ::-1].copy()
    with pytest.raises(ValueError, match="identical var_names"):
        run_cell_eval(swapped, real, tmp_path)
    with pytest.raises(ValueError, match="no column"):
        run_cell_eval(pred, real, tmp_path, pert_col="missing")
    with pytest.raises(ValueError, match="no 'ctrl' cells"):
        run_cell_eval(pred, real, tmp_path, control_label="ctrl")
    counts = pred.copy()
    counts.X = np.round(np.asarray(counts.X) * 10)
    with pytest.raises(ValueError, match="integer counts"):
        run_cell_eval(counts, real, tmp_path)
    huge = pred.copy()
    huge.X = np.asarray(huge.X) + 20.5
    with pytest.raises(ValueError, match="log1p range"):
        run_cell_eval(huge, real, tmp_path)
    nonfinite = pred.copy()
    x = np.asarray(nonfinite.X).copy()
    x[0, 0] = np.nan
    nonfinite.X = x
    with pytest.raises(ValueError, match="non-finite"):
        run_cell_eval(nonfinite, real, tmp_path)
    empty_sparse = pred.copy()
    empty_sparse.X = sparse.csr_matrix(np.zeros(pred.shape, dtype=np.float32))
    with pytest.raises(ValueError, match="empty"):
        run_cell_eval(empty_sparse, real, tmp_path)
    no_x = AnnData(obs=pred.obs.copy(), var=pred.var.copy())
    with pytest.raises(ValueError, match="X is None"):
        run_cell_eval(no_x, real, tmp_path)


def test_run_cell_eval_missing_dependency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing cell-eval install raises ImportError with an install hint."""
    monkeypatch.setitem(sys.modules, "cell_eval", None)
    with pytest.raises(ImportError, match="uv pip install cell-eval"):
        run_cell_eval(_adata(0), _adata(1), tmp_path)


class _FakePolars:
    """Minimal stand-in for a polars DataFrame."""

    def __init__(self, frame: Any) -> None:
        self._frame = frame

    def to_pandas(self) -> Any:
        return self._frame


def test_run_cell_eval_calls_evaluator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The wrapper forwards arguments and converts results to pandas."""
    calls: dict[str, Any] = {}

    class FakeEvaluator:
        def __init__(self, **kwargs: Any) -> None:
            calls["init"] = kwargs

        def compute(self, profile: str) -> tuple[Any, Any]:
            calls["profile"] = profile
            return _FakePolars(pd.DataFrame({"m": [1.0]})), pd.DataFrame({"a": [2]})

    fake = types.ModuleType("cell_eval")
    fake.MetricsEvaluator = FakeEvaluator  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cell_eval", fake)
    outdir = tmp_path / "nested" / "out"
    results, agg = run_cell_eval(_adata(0), _adata(1), outdir, num_threads=2)
    assert outdir.is_dir()
    assert calls["init"]["control_pert"] == "control"
    assert calls["init"]["pert_col"] == "perturbation"
    assert calls["init"]["num_threads"] == 2
    assert calls["init"]["outdir"] == str(outdir)
    assert calls["profile"] == "full"
    assert results["m"].tolist() == [1.0]
    assert agg["a"].tolist() == [2]

    class BadEvaluator(FakeEvaluator):
        def compute(self, profile: str) -> tuple[Any, Any]:
            return _FakePolars([1]), _FakePolars([2])

    fake.MetricsEvaluator = BadEvaluator  # type: ignore[attr-defined]
    with pytest.raises(TypeError, match="unexpected result"):
        run_cell_eval(_adata(0), _adata(1), outdir)


def test_run_cell_eval_real_backend(tmp_path: Path) -> None:
    """End-to-end smoke test with the real cell-eval package when installed."""
    pytest.importorskip("cell_eval")
    results, agg = run_cell_eval(
        _adata(0, 30), _adata(1, 30), tmp_path, num_threads=1, profile="minimal"
    )
    assert isinstance(results, pd.DataFrame) and not results.empty
    assert isinstance(agg, pd.DataFrame) and not agg.empty
