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

from sc_fm_bench.metrics import real_de_table, run_cell_eval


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


def _fake_de_module(calls: list[dict[str, Any]]) -> types.ModuleType:
    """cell_eval stand-in that writes real_de.csv unless de_real is given."""

    class FakeEvaluator:
        def __init__(self, **kwargs: Any) -> None:
            calls.append(kwargs)
            if kwargs["de_real"] is None:
                real = kwargs["adata_real"]
                targets = sorted(set(real.obs["perturbation"]) - {"control"})
                frame = pd.DataFrame(
                    [(t, g, 0.5) for t in targets for g in real.var_names],
                    columns=["target", "feature", "fdr"],
                )
                frame.to_csv(Path(kwargs["outdir"]) / "real_de.csv", index=False)

        def compute(self, profile: str) -> tuple[Any, Any]:
            return pd.DataFrame({"m": [1.0]}), pd.DataFrame({"a": [2]})

    fake = types.ModuleType("cell_eval")
    fake.MetricsEvaluator = FakeEvaluator  # type: ignore[attr-defined]
    return fake


def test_run_cell_eval_real_de_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real DE is computed once, then passed as de_real while it stays valid."""
    calls: list[dict[str, Any]] = []
    monkeypatch.setitem(sys.modules, "cell_eval", _fake_de_module(calls))
    cache = tmp_path / "cache" / "real_de.csv"
    real = _adata(1)
    run_cell_eval(_adata(0), real, tmp_path / "run1", real_de_cache=cache)
    assert calls[-1]["de_real"] is None
    assert cache.is_file() and (cache.parent / "real_de.csv.meta.json").is_file()
    run_cell_eval(_adata(2), real, tmp_path / "run2", real_de_cache=cache)
    assert calls[-1]["de_real"] == str(cache)
    # Different real cells (one perturbation dropped) invalidate the cache.
    subset = real[real.obs["perturbation"] != "B"].copy()
    pred = _adata(0)
    pred = pred[pred.obs["perturbation"] != "B"].copy()
    run_cell_eval(pred, subset, tmp_path / "run3", real_de_cache=cache)
    assert calls[-1]["de_real"] is None
    # A corrupted sidecar or a table missing a gene also forces recomputation.
    (cache.parent / "real_de.csv.meta.json").write_text("{not json", "utf-8")
    run_cell_eval(pred, subset, tmp_path / "run4", real_de_cache=cache)
    assert calls[-1]["de_real"] is None
    table = pd.read_csv(cache)
    table[table["feature"] != "g0"].to_csv(cache, index=False)
    run_cell_eval(pred, subset, tmp_path / "run5", real_de_cache=cache)
    assert calls[-1]["de_real"] is None
    run_cell_eval(pred, subset, tmp_path / "run6", real_de_cache=cache)
    assert calls[-1]["de_real"] == str(cache)
    # Without caching the argument is never set.
    run_cell_eval(pred, subset, tmp_path / "run7")
    assert calls[-1]["de_real"] is None


def test_run_cell_eval_densify(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """densify=True hands dense float32 matrices with the same values to cell-eval."""
    calls: list[dict[str, Any]] = []
    monkeypatch.setitem(sys.modules, "cell_eval", _fake_de_module(calls))
    real = _adata(1)
    real.X = sparse.csr_matrix(real.X)
    run_cell_eval(_adata(0), real, tmp_path / "sparse")
    assert sparse.issparse(calls[-1]["adata_real"].X)
    run_cell_eval(_adata(0), real, tmp_path / "dense", densify=True)
    passed = calls[-1]["adata_real"]
    assert isinstance(passed.X, np.ndarray) and passed.X.dtype == np.float32
    np.testing.assert_array_equal(passed.X, real.X.toarray())
    assert passed.obs.equals(real.obs)


def test_run_cell_eval_real_de_cache_without_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No cache is written when cell-eval produced no real_de.csv."""

    class SilentEvaluator:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def compute(self, profile: str) -> tuple[Any, Any]:
            return pd.DataFrame(), pd.DataFrame()

    fake = types.ModuleType("cell_eval")
    fake.MetricsEvaluator = SilentEvaluator  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cell_eval", fake)
    cache = tmp_path / "real_de.csv"
    run_cell_eval(_adata(0), _adata(1), tmp_path / "out", real_de_cache=cache)
    assert not cache.exists()


def test_run_cell_eval_real_de_cache_real_backend(tmp_path: Path) -> None:
    """With cell-eval installed, cached and fresh real DE give equal results."""
    pytest.importorskip("cell_eval")
    cache = tmp_path / "real_de.csv"
    pred, real = _adata(0, 30), _adata(1, 30)
    fresh, _ = run_cell_eval(
        pred,
        real,
        tmp_path / "a",
        num_threads=1,
        profile="minimal",
        real_de_cache=cache,
    )
    cached, _ = run_cell_eval(
        pred,
        real,
        tmp_path / "b",
        num_threads=1,
        profile="minimal",
        real_de_cache=cache,
    )
    assert cache.is_file()
    assert not (tmp_path / "b" / "real_de.csv").exists()
    pd.testing.assert_frame_equal(fresh, cached)


def test_real_de_table_matches_cell_eval(tmp_path: Path) -> None:
    """pdex real DE equals cell-eval's real_de.csv and is cached for reuse."""
    pytest.importorskip("cell_eval")
    pred, real = _adata(0, 30), _adata(1, 30)
    cache = tmp_path / "cache" / "real_de.csv"
    table = real_de_table(real, cache=cache, num_threads=1)
    assert cache.is_file() and (cache.parent / "real_de.csv.meta.json").is_file()
    run_cell_eval(
        pred, real, tmp_path / "ce", num_threads=1, profile="minimal", densify=True
    )
    reference = pd.read_csv(tmp_path / "ce" / "real_de.csv")
    key = ["target", "feature"]
    pd.testing.assert_frame_equal(
        table.sort_values(key).reset_index(drop=True),
        reference.sort_values(key).reset_index(drop=True),
        check_dtype=False,
    )
    cached = real_de_table(real, cache=cache, num_threads=1)
    pd.testing.assert_frame_equal(cached, pd.read_csv(cache))
    # cell-eval then reuses the cache instead of recomputing real DE.
    run_cell_eval(
        pred,
        real,
        tmp_path / "ce2",
        num_threads=1,
        profile="minimal",
        real_de_cache=cache,
    )
    assert not (tmp_path / "ce2" / "real_de.csv").exists()
    uncached = real_de_table(real, num_threads=1)
    assert len(uncached) == len(table)


def test_real_de_table_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pandas pdex result is cached via pandas; missing pdex raises ImportError."""
    real = _adata(1)

    def fake_pdex(adata: AnnData, **kwargs: Any) -> pd.DataFrame:
        assert kwargs["reference"] == "control" and kwargs["epsilon"] == 0.0
        return pd.DataFrame(
            [(t, g, 0.01) for t in ("A", "B") for g in adata.var_names],
            columns=["target", "feature", "fdr"],
        )

    fake = types.ModuleType("pdex")
    fake.pdex = fake_pdex  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pdex", fake)
    cache = tmp_path / "real_de.csv"
    table = real_de_table(real, cache=cache)
    pd.testing.assert_frame_equal(pd.read_csv(cache), table)
    monkeypatch.setitem(sys.modules, "pdex", None)
    with pytest.raises(ImportError, match="cell-eval"):
        real_de_table(real)
