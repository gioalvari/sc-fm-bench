"""Tests for the linear model with pretrained gene embeddings."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sc_fm_bench.models import (
    PREDICTORS,
    EmbeddingLinearPredictor,
    LinearPredictor,
    NoChangePredictor,
    ScGPTBothLinearPredictor,
    ScGPTGeneLinearPredictor,
    ScGPTPertLinearPredictor,
    get_predictor,
)
from sc_fm_bench.models.embedding_linear import load_gene_embeddings
from sc_fm_bench.models.predictors import register_predictor

RIDGE = 0.1


def low_rank_problem(
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, list[str]]:
    """Return train means (singles + one combo), held-out truth, control, labels."""
    rng = np.random.default_rng(seed)
    n_genes, rank = 60, 3
    genes = [f"G{i:02d}" for i in range(n_genes)]
    loadings = rng.normal(size=(n_genes, rank))
    mixing = rng.normal(size=(rank, rank))
    control = pd.Series(rng.uniform(1.0, 3.0, n_genes), index=genes)
    profiles = {
        gene: control.to_numpy() + 0.3 * loadings @ mixing @ loadings[i]
        for i, gene in enumerate(genes)
    }
    table = pd.DataFrame.from_dict(profiles, orient="index", columns=genes)
    held_out = genes[45:]
    train = table.loc[genes[:45]].copy()
    train.loc["G00+G01"] = control.to_numpy() + 0.5
    return train, table.loc[held_out], control, held_out


def write_table(table: pd.DataFrame, path: Path) -> Path:
    """Write an embedding table as the exporter does (float32, dim_* columns)."""
    table = table.astype(np.float32)
    table.columns = [f"dim_{i}" for i in range(table.shape[1])]
    table.index.name = "gene"
    table.to_parquet(path)
    return path


def random_embeddings(genes: list[str], dim: int = 8, seed: int = 0) -> pd.DataFrame:
    """Random gene embeddings indexed by gene."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(size=(len(genes), dim)), index=genes)


def r_reference(
    train: pd.DataFrame,
    control: pd.Series,
    gene_table: pd.DataFrame,
    pert_table: pd.DataFrame,
    labels: list[str],
) -> pd.DataFrame:
    """Literal port of run_linear_pretrained_model.R with file embeddings.

    ``gene_table`` is genes x dims (``G``), ``pert_table`` perturbations x
    dims (``P`` transposed). Returns predictions for the genes with a ``G``
    row only, as the R script does (lines 137-163).
    """
    baseline = control.to_numpy()
    conditions = [*train.index, "ctrl"]
    change = pd.DataFrame(
        np.column_stack(
            [train.to_numpy().T - baseline[:, None], np.zeros_like(baseline)]
        ),
        index=control.index,
        columns=conditions,
    )
    pert_emb = pert_table.T.copy()
    pert_emb["ctrl"] = 0.0
    pert_cols = [c for c in pert_emb.columns if c in conditions]
    gene_rows = [g for g in gene_table.index if g in change.index]
    a = gene_table.loc[gene_rows].to_numpy(dtype=float)
    b = pert_emb[pert_cols].to_numpy(dtype=float)
    y = change.loc[gene_rows, pert_cols].to_numpy()
    center = y.mean(axis=1)
    y = y - center[:, None]
    k = (
        np.linalg.inv(a.T @ a + RIDGE * np.eye(a.shape[1]))
        @ a.T
        @ y
        @ b.T
        @ np.linalg.inv(b @ b.T + RIDGE * np.eye(b.shape[0]))
    )
    p_all = pert_emb[labels].to_numpy(dtype=float)
    pred = a @ k @ p_all + center[:, None] + control.loc[gene_rows].to_numpy()[:, None]
    return pd.DataFrame(pred.T, index=labels, columns=gene_rows)


def test_registry_names() -> None:
    """The three scGPT variants are registered with fixed G/P sources."""
    expected = {
        "linear_scgpt_gene": ("pretrained", "pca"),
        "linear_scgpt_pert": ("pca", "pretrained"),
        "linear_scgpt_both": ("pretrained", "pretrained"),
    }
    for name, (gene, pert) in expected.items():
        model = get_predictor(name, embeddings_path="x.parquet")
        assert isinstance(model, EmbeddingLinearPredictor)
        assert PREDICTORS[name] is type(model)
        assert (model.gene_embedding, model.pert_embedding) == (gene, pert)
        assert model.embeddings_path == Path("x.parquet")
    assert isinstance(get_predictor("linear_scgpt_gene"), ScGPTGeneLinearPredictor)
    assert ScGPTPertLinearPredictor.name in PREDICTORS
    assert ScGPTBothLinearPredictor.name in PREDICTORS
    assert register_predictor(ScGPTGeneLinearPredictor) is ScGPTGeneLinearPredictor

    class Clash(NoChangePredictor):
        name = "linear"

    with pytest.raises(ValueError, match="already taken"):
        register_predictor(Clash)


def test_pca_pca_equals_linear() -> None:
    """With PCA on both sides the model is the plain linear model."""
    train, _, control, held_out = low_rank_problem()
    labels = [*held_out, "G00+G03"]
    expected = LinearPredictor().fit(train, control).predict(labels)
    model = EmbeddingLinearPredictor(
        gene_embedding="pca", pert_embedding="pca", embeddings_path="missing.parquet"
    )
    got = model.fit(train, control).predict(labels)
    pd.testing.assert_frame_equal(got, expected)
    assert model.coverage_["n_genes_embedded"] == len(control)


@pytest.mark.parametrize(
    ("gene", "pert"),
    [("pretrained", "pca"), ("pca", "pretrained"), ("pretrained", "pretrained")],
)
def test_pca_table_reproduces_linear(tmp_path: Path, gene: str, pert: str) -> None:
    """A pretrained table holding the PCA scores reproduces the linear model."""
    train, _, control, held_out = low_rank_problem(seed=1)
    linear = LinearPredictor()
    full = np.column_stack([train.to_numpy().T, control.to_numpy()])
    scores = pd.DataFrame(linear._pca_scores(full), index=control.index)
    path = write_table(scores, tmp_path / "emb.parquet")
    labels = [*held_out, "G02+G07"]
    expected = linear.fit(train, control).predict(labels)
    model = EmbeddingLinearPredictor(
        gene_embedding=gene,  # type: ignore[arg-type]
        pert_embedding=pert,  # type: ignore[arg-type]
        embeddings_path=path,
    )
    got = model.fit(train, control).predict(labels)
    np.testing.assert_allclose(got.to_numpy(), expected.to_numpy(), atol=1e-4)


def test_gene_embedding_matches_r_with_partial_vocabulary(tmp_path: Path) -> None:
    """G from a file with missing genes follows the R script; the rest get b."""
    train, _, control, held_out = low_rank_problem(seed=2)
    genes = list(control.index)
    vocab = genes[5:]  # G00-G04 have no pretrained embedding
    table = random_embeddings(vocab, dim=12)
    path = write_table(table, tmp_path / "emb.parquet")
    model = ScGPTGeneLinearPredictor(embeddings_path=path)
    got = model.fit(train, control).predict(held_out)
    assert model.coverage_ == {
        "n_genes": 60,
        "n_genes_embedded": 55,
        "n_train_conditions_fit": 45,
        "n_train_conditions_unmatched": 1,
    }

    full = np.column_stack([train.to_numpy().T, control.to_numpy()])
    pca = pd.DataFrame(LinearPredictor()._pca_scores(full), index=genes)
    reference = r_reference(
        train, control, table.astype(np.float32).astype(float), pca, held_out
    )
    np.testing.assert_allclose(got[vocab].to_numpy(), reference.to_numpy(), atol=1e-6)

    # Genes without an embedding: mean training change (singles + ctrl).
    singles = train.drop(index="G00+G01")
    change = singles.to_numpy() - control.to_numpy()
    fallback = control.to_numpy() + change.sum(axis=0) / (len(singles) + 1)
    for label in held_out:
        np.testing.assert_allclose(got.loc[label, genes[:5]], fallback[:5])


def test_pert_embedding_covers_off_panel_targets(tmp_path: Path) -> None:
    """A pretrained P embeds targets outside the gene set, as the R script would."""
    train, _, control, _ = low_rank_problem(seed=3)
    genes = list(control.index)
    off_panel = control.to_numpy() + 0.2
    train.loc["OFF1"] = off_panel
    table = random_embeddings([*genes, "OFF1", "OFF2"], dim=6, seed=4)
    path = write_table(table, tmp_path / "emb.parquet")
    labels = ["OFF2", "G50", "OFF1+G50"]

    pert = ScGPTPertLinearPredictor(embeddings_path=path).fit(train, control)
    assert pert.coverage_["n_train_conditions_fit"] == 46

    both = ScGPTBothLinearPredictor(embeddings_path=path).fit(train, control)
    got = both.predict(labels)
    reference = r_reference(
        train, control, table.loc[genes], table, ["OFF2", "G50", "OFF1"]
    )
    np.testing.assert_allclose(
        got.loc[["OFF2", "G50"]].to_numpy(), reference.iloc[:2].to_numpy(), atol=1e-5
    )
    # Combination = sum of constituent embeddings, i.e. sum of deltas around b.
    base = both.predict(["control"]).iloc[0]
    delta_off1 = reference.loc["OFF1"] - base
    delta_g50 = got.loc["G50"] - base
    np.testing.assert_allclose(
        got.loc["OFF1+G50"], base + delta_off1 + delta_g50, atol=1e-5
    )

    # The PCA P has no embedding for off-panel targets.
    gene_only = ScGPTGeneLinearPredictor(embeddings_path=path).fit(train, control)
    assert gene_only.coverage_["n_train_conditions_unmatched"] == 2
    with pytest.raises(ValueError, match="no pca perturbation embedding"):
        gene_only.predict(["OFF2"])
    lenient = ScGPTGeneLinearPredictor(embeddings_path=path, on_missing_gene="control")
    pred = lenient.fit(train, control).predict(["OFF2", "control"])
    np.testing.assert_allclose(pred.iloc[0], pred.iloc[1])


def test_combo_nan_strategy(tmp_path: Path) -> None:
    """combo_strategy='nan' reproduces the reference NA for combinations."""
    train, _, control, _ = low_rank_problem()
    path = write_table(random_embeddings(list(control.index)), tmp_path / "e.parquet")
    model = ScGPTBothLinearPredictor(embeddings_path=path, combo_strategy="nan")
    pred = model.fit(train, control).predict(["G50", "G50+G51"])
    assert np.isfinite(pred.loc["G50"]).all()
    assert pred.loc["G50+G51"].isna().all()


def test_missing_file_gives_export_command(tmp_path: Path) -> None:
    """A missing embedding table fails at fit with the export command."""
    train, _, control, _ = low_rank_problem()
    model = ScGPTGeneLinearPredictor(embeddings_path=tmp_path / "nope.parquet")
    with pytest.raises(FileNotFoundError, match="scfmbench-scgpt-embeddings"):
        model.fit(train, control)
    with pytest.raises(RuntimeError, match="fitted"):
        model.predict(["G50"])


def test_too_few_matches(tmp_path: Path) -> None:
    """Fewer than two embedded genes or no embedded training single fails."""
    train, _, control, _ = low_rank_problem()
    path = write_table(random_embeddings(["G00", "X1"]), tmp_path / "e.parquet")
    with pytest.raises(ValueError, match="gene names and the gene embedding"):
        ScGPTGeneLinearPredictor(embeddings_path=path).fit(train, control)
    path = write_table(random_embeddings(["X1", "X2"]), tmp_path / "f.parquet")
    with pytest.raises(ValueError, match="training conditions"):
        ScGPTPertLinearPredictor(embeddings_path=path).fit(train, control)


def test_invalid_arguments_and_tables(tmp_path: Path) -> None:
    """Bad embedding sources and malformed tables are rejected."""
    with pytest.raises(ValueError, match="embedding source"):
        EmbeddingLinearPredictor(gene_embedding="scgpt")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ridge_penalty"):
        ScGPTGeneLinearPredictor(ridge_penalty=-1.0)

    empty = tmp_path / "empty.parquet"
    pd.DataFrame({"dim_0": pd.Series([], dtype=float)}).to_parquet(empty)
    with pytest.raises(ValueError, match="empty"):
        load_gene_embeddings(empty)
    dup = tmp_path / "dup.parquet"
    pd.DataFrame({"dim_0": [1.0, 2.0]}, index=["A", "A"]).to_parquet(dup)
    with pytest.raises(ValueError, match="duplicated"):
        load_gene_embeddings(dup)
    bad = tmp_path / "bad.parquet"
    pd.DataFrame({"dim_0": [1.0, np.nan]}, index=["A", "B"]).to_parquet(bad)
    with pytest.raises(ValueError, match="non-finite"):
        load_gene_embeddings(bad)
    good = tmp_path / "good.parquet"
    pd.DataFrame({"dim_0": np.float32([1.0, 2.0])}, index=["A", "B"]).to_parquet(good)
    loaded = load_gene_embeddings(str(good))
    assert loaded.dtypes.iloc[0] == np.float64
    assert list(loaded.index) == ["A", "B"]
