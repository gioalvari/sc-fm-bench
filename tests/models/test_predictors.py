"""Tests for perturbation-effect predictors."""

import logging

import numpy as np
import pandas as pd
import pytest

from sc_fm_bench.models import (
    PREDICTORS,
    AdditiveFallbackPredictor,
    AdditivePredictor,
    LinearPredictor,
    NoChangePredictor,
    TrainMeanPredictor,
    get_predictor,
    parse_perturbation,
)

N_GENES = 40


@pytest.fixture()
def genes() -> list[str]:
    """Gene symbols G00..G39."""
    return [f"G{i:02d}" for i in range(N_GENES)]


@pytest.fixture()
def control(genes: list[str]) -> pd.Series:
    """Positive control mean profile."""
    rng = np.random.default_rng(0)
    return pd.Series(rng.uniform(1.0, 3.0, N_GENES), index=genes)


@pytest.fixture()
def single_deltas(genes: list[str]) -> dict[str, np.ndarray]:
    """Random single-perturbation deltas for the first 12 genes."""
    rng = np.random.default_rng(1)
    return {gene: rng.normal(0.0, 0.3, N_GENES) for gene in genes[:12]}


@pytest.fixture()
def train_means(
    genes: list[str], control: pd.Series, single_deltas: dict[str, np.ndarray]
) -> pd.DataFrame:
    """Training singles plus one additive training combo."""
    rows = {gene: control.to_numpy() + delta for gene, delta in single_deltas.items()}
    rows["G00+G01"] = control.to_numpy() + 5.0  # must be ignored by additive
    return pd.DataFrame.from_dict(rows, orient="index", columns=genes)


def low_rank_problem(
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, list[str]]:
    """Return train means, held-out truth, control and held-out labels."""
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
    return table.loc[genes[:45]], table.loc[held_out], control, held_out


def test_parse_perturbation() -> None:
    """Labels split into target genes; malformed labels are rejected."""
    assert parse_perturbation("control") == ()
    assert parse_perturbation("A") == ("A",)
    assert parse_perturbation("A+B") == ("A", "B")
    for bad in ("", "A+", "+B"):
        with pytest.raises(ValueError, match="Malformed"):
            parse_perturbation(bad)


def test_registry_and_factory() -> None:
    """Registry keys map to predictor classes; unknown names fail clearly."""
    assert set(PREDICTORS) == {
        "no_change",
        "train_mean",
        "additive",
        "additive_fallback",
        "linear",
        "linear_scgpt_gene",
        "linear_scgpt_pert",
        "linear_scgpt_both",
    }
    assert isinstance(get_predictor("linear", n_components=3), LinearPredictor)
    with pytest.raises(ValueError, match="Unknown predictor"):
        get_predictor("nope")
    with pytest.raises(TypeError):
        PREDICTORS["x"] = NoChangePredictor  # type: ignore[index]


def test_no_change_predicts_control(
    train_means: pd.DataFrame, control: pd.Series
) -> None:
    """The no-change baseline returns the control mean in request order."""
    shuffled = control.sample(frac=1.0, random_state=0)
    pred = NoChangePredictor().fit(train_means, shuffled).predict(["B", "A+C", "A"])
    assert list(pred.index) == ["B", "A+C", "A"]
    assert list(pred.columns) == list(train_means.columns)
    np.testing.assert_allclose(pred.to_numpy(), np.tile(control.to_numpy(), (3, 1)))
    assert NoChangePredictor().fit(train_means, control).predict([]).shape == (
        0,
        N_GENES,
    )


def test_train_mean_includes_control_like_r_source(
    train_means: pd.DataFrame, control: pd.Series
) -> None:
    """Default averages training profiles and the control profile."""
    with_ctrl = TrainMeanPredictor().fit(train_means, control).predict(["X"])
    expected = np.vstack([train_means.to_numpy(), control.to_numpy()]).mean(axis=0)
    np.testing.assert_allclose(with_ctrl.iloc[0].to_numpy(), expected)
    without = TrainMeanPredictor(include_control=False).fit(train_means, control)
    np.testing.assert_allclose(
        without.predict(["X"]).iloc[0].to_numpy(), train_means.mean().to_numpy()
    )


def test_train_means_control_row_is_ignored(
    train_means: pd.DataFrame, control: pd.Series
) -> None:
    """A control row in train_means is dropped in favour of control_mean."""
    with_row = pd.concat(
        [
            train_means,
            pd.DataFrame(
                [control.to_numpy() + 9], index=["control"], columns=train_means.columns
            ),
        ]
    )
    a = TrainMeanPredictor().fit(with_row, control).predict(["X"])
    b = TrainMeanPredictor().fit(train_means, control).predict(["X"])
    pd.testing.assert_frame_equal(a, b)


def test_additive_is_exact_on_additive_combos(
    train_means: pd.DataFrame,
    control: pd.Series,
    single_deltas: dict[str, np.ndarray],
) -> None:
    """Combos are control + sum of training single deltas; unseen genes add 0."""
    model = AdditivePredictor().fit(train_means, control)
    pred = model.predict(["G00+G01", "G02", "G03+G30", "G30", "control"])
    base = control.to_numpy()
    np.testing.assert_allclose(
        pred.loc["G00+G01"], base + single_deltas["G00"] + single_deltas["G01"]
    )
    np.testing.assert_allclose(pred.loc["G02"], base + single_deltas["G02"])
    np.testing.assert_allclose(pred.loc["G03+G30"], base + single_deltas["G03"])
    np.testing.assert_allclose(pred.loc["G30"], base)
    np.testing.assert_allclose(pred.loc["control"], base)
    seen_only = model.predict(["G04+G05"]).iloc[0]
    np.testing.assert_allclose(
        seen_only, base + single_deltas["G04"] + single_deltas["G05"]
    )


def test_additive_fallback_uses_mean_delta_for_unseen_genes(
    train_means: pd.DataFrame,
    control: pd.Series,
    single_deltas: dict[str, np.ndarray],
) -> None:
    """Unseen genes add the train_mean delta; seen genes as in additive."""
    model = AdditiveFallbackPredictor().fit(train_means, control)
    labels = ["G00+G01", "G03+G30", "G30", "G30+G31"]
    pred = model.predict(labels)
    base = control.to_numpy()
    mean = TrainMeanPredictor().fit(train_means, control).predict(["G30"])
    fallback = mean.iloc[0].to_numpy() - base
    np.testing.assert_allclose(pred.loc["G30"], mean.iloc[0])
    np.testing.assert_allclose(
        pred.loc["G03+G30"], base + single_deltas["G03"] + fallback
    )
    np.testing.assert_allclose(pred.loc["G30+G31"], base + 2 * fallback)
    additive = AdditivePredictor().fit(train_means, control).predict(["G00+G01"])
    np.testing.assert_allclose(pred.loc["G00+G01"], additive.iloc[0])
    assert get_predictor("additive_fallback").name == "additive_fallback"


def test_additive_without_singles_warns(control: pd.Series, genes: list[str]) -> None:
    """Only combos in training yields control predictions."""
    combos = pd.DataFrame([control.to_numpy()], index=["G00+G01"], columns=genes)
    pred = AdditivePredictor().fit(combos, control).predict(["G00+G01"])
    np.testing.assert_allclose(pred.iloc[0], control.to_numpy())


def test_linear_matches_reference_formula() -> None:
    """Coefficients equal the closed form of solve_y_axb in the R source."""
    train, _, control, _ = low_rank_problem()
    model = LinearPredictor(n_components=5, ridge_penalty=0.1).fit(train, control)
    expression = np.column_stack([train.to_numpy().T, control.to_numpy()])
    centered = expression - expression.mean(axis=0)
    u, s, _ = np.linalg.svd(centered, full_matrices=False)
    g = u[:, :5] * s[:5]
    b = np.column_stack([g[:45].T, np.zeros(5)])
    y = np.column_stack(
        [train.to_numpy().T - control.to_numpy()[:, None], np.zeros(60)]
    )
    center = y.mean(axis=1)
    lam = 0.1
    k = (
        np.linalg.inv(g.T @ g + lam * np.eye(5))
        @ g.T
        @ (y - center[:, None])
        @ b.T
        @ np.linalg.inv(b @ b.T + lam * np.eye(5))
    )
    pred = model.predict(["G50", "control"])
    np.testing.assert_allclose(
        pred.loc["G50"], g @ k @ g[50] + center + control.to_numpy(), atol=1e-10
    )
    np.testing.assert_allclose(pred.loc["control"], center + control.to_numpy())


def _r_reference_linear(
    train: pd.DataFrame, control: pd.Series, pca_dim: int, ridge: float
) -> dict[str, np.ndarray]:
    """Literal transcription of run_linear_pretrained_model.R (training_data).

    Follows the R script line by line: ``ctrl`` appended to the training set
    (64-66), PCA of the genes x conditions ``X`` (96, 116), ``P`` columns named
    by gene with a zero ``ctrl`` column (115-118, 134-136), ridge fit only on
    conditions matched to a ``P`` column (137-151) and prediction for every
    gene-named condition (154-160). PCA signs are flipped at random to check
    that the prediction does not depend on them (irlba fixes no sign).
    """
    genes = list(control.index)
    x = pd.concat([train, control.to_frame("ctrl").T]).T  # genes x conditions
    change = x.sub(control, axis=0)
    centered = x - x.mean(axis=0)
    u, s, _ = np.linalg.svd(centered.to_numpy(), full_matrices=False)
    signs = np.random.default_rng(7).choice([-1.0, 1.0], size=pca_dim)
    scores = u[:, :pca_dim] * s[:pca_dim] * signs
    gene_emb = pd.DataFrame(scores, index=genes)
    pert_emb = gene_emb.T.copy()
    pert_emb["ctrl"] = 0.0
    matched = [c for c in pert_emb.columns if c in x.columns]
    y = change[matched].to_numpy()
    center = y.mean(axis=1)
    a = gene_emb.to_numpy()
    b = pert_emb[matched].to_numpy()
    k = (
        np.linalg.solve(a.T @ a + ridge * np.eye(pca_dim), a.T)
        @ (y - center[:, None])
        @ b.T
        @ np.linalg.inv(b @ b.T + ridge * np.eye(pca_dim))
    )
    return {
        name: a @ k @ pert_emb[name].to_numpy() + center + control.to_numpy()
        for name in pert_emb.columns
    }


def test_linear_matches_literal_r_port_with_combos_in_training() -> None:
    """Regression test of the R audit: combos and off-panel targets in training.

    Combinations and an off-panel single enter the PCA but not the ridge fit, as
    in the R source; training-row order and PCA signs do not matter.
    """
    train, _, control, held_out = low_rank_problem(seed=3)
    rng = np.random.default_rng(4)
    extra = pd.DataFrame(
        control.to_numpy() + rng.normal(0.0, 0.5, size=(3, len(control))),
        index=["G01+G02", "G03+G50", "OFFPANEL"],
        columns=control.index,
    )
    training = pd.concat([train, extra]).sample(frac=1.0, random_state=0)
    reference = _r_reference_linear(training, control, pca_dim=6, ridge=0.1)
    model = LinearPredictor(n_components=6, ridge_penalty=0.1).fit(training, control)
    labels = ["G00", "G44", *held_out, "control"]
    pred = model.predict(labels)
    for label in labels:
        key = "ctrl" if label == "control" else label
        np.testing.assert_allclose(pred.loc[label], reference[key], atol=1e-8)


def test_linear_embedding_tracks_expression_level_like_r() -> None:
    """PCA centres conditions, not genes, as prcomp does in the R source.

    Highly expressed genes therefore get large embeddings (the cause of the
    linear < train_mean gap on Norman unseen singles); per-gene centring would
    be a deviation from the reference.
    """
    train, _, control, _ = low_rank_problem(seed=5)
    shifted_control = control.copy()
    shifted_control["G50"] += 8.0
    shifted_train = train.copy()
    shifted_train["G50"] += 8.0
    model = LinearPredictor(n_components=5).fit(shifted_train, shifted_control)
    assert model._gene_embedding is not None
    norms = np.linalg.norm(model._gene_embedding, axis=1)
    assert int(np.argmax(norms)) == 50
    np.testing.assert_allclose(model._gene_embedding.sum(axis=0), 0.0, atol=1e-8)


def test_linear_beats_no_change_on_low_rank_effects() -> None:
    """The linear model recovers unseen low-rank single effects."""
    train, truth, control, held_out = low_rank_problem()
    linear = LinearPredictor().fit(train, control).predict(held_out)
    baseline = NoChangePredictor().fit(train, control).predict(held_out)
    mse_linear = float(((linear - truth) ** 2).to_numpy().mean())
    mse_baseline = float(((baseline - truth) ** 2).to_numpy().mean())
    assert mse_linear < 0.25 * mse_baseline


def test_linear_combos_and_missing_genes() -> None:
    """Combos sum embeddings or give NaN; missing genes raise or use zero."""
    train, _, control, _ = low_rank_problem()
    model = LinearPredictor().fit(train, control)
    pred = model.predict(["G50", "G51", "G50+G51", "control"])
    offset = pred.loc["control"]
    np.testing.assert_allclose(
        pred.loc["G50+G51"] - offset,
        (pred.loc["G50"] - offset) + (pred.loc["G51"] - offset),
        atol=1e-10,
    )
    nan_model = LinearPredictor(combo_strategy="nan").fit(train, control)
    assert nan_model.predict(["G50+G51"]).isna().all(axis=None)
    with pytest.raises(ValueError, match="not in the gene set"):
        model.predict(["ZZZ"])
    lenient = LinearPredictor(on_missing_gene="control").fit(train, control)
    fallback = lenient.predict(["ZZZ", "G50+ZZZ", "G50", "control"])
    np.testing.assert_allclose(fallback.loc["ZZZ"], fallback.loc["control"])
    np.testing.assert_allclose(fallback.loc["G50+ZZZ"], fallback.loc["G50"])


def test_linear_fit_edge_cases(
    control: pd.Series, genes: list[str], caplog: pytest.LogCaptureFixture
) -> None:
    """No usable singles fails; too many components are clipped."""
    combos_only = pd.DataFrame([control.to_numpy()], index=["G00+G01"], columns=genes)
    with pytest.raises(ValueError, match="at least one training single"):
        LinearPredictor().fit(combos_only, control)
    train = pd.DataFrame(
        [control.to_numpy() + 0.1, control.to_numpy() - 0.1, control.to_numpy()],
        index=["G00", "G01", "G00+G01"],
        columns=genes,
    )
    caplog.set_level(logging.WARNING)
    model = LinearPredictor(n_components=10).fit(train, control)
    assert model.predict(["G02"]).notna().all(axis=None)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_components": 0}, "n_components"),
        ({"ridge_penalty": -1.0}, "ridge_penalty"),
        ({"combo_strategy": "bad"}, "combo_strategy"),
        ({"on_missing_gene": "bad"}, "on_missing_gene"),
    ],
)
def test_linear_rejects_bad_hyperparameters(
    kwargs: dict[str, object], match: str
) -> None:
    """Invalid hyperparameters fail at construction."""
    with pytest.raises(ValueError, match=match):
        LinearPredictor(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("name", sorted(PREDICTORS))
def test_predict_before_fit_fails(name: str) -> None:
    """Predicting before fitting raises RuntimeError."""
    with pytest.raises(RuntimeError, match="fitted"):
        get_predictor(name).predict(["A"])


def test_fit_input_validation(train_means: pd.DataFrame, control: pd.Series) -> None:
    """Misaligned or malformed inputs raise clear ValueErrors."""
    model = NoChangePredictor()
    with pytest.raises(ValueError, match="DataFrame"):
        model.fit(train_means.to_numpy(), control)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Series"):
        model.fit(train_means, control.to_numpy())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="control profile is missing"):
        model.fit(train_means, pd.Series(dtype=float))
    with pytest.raises(ValueError, match="Gene mismatch"):
        model.fit(train_means, control.iloc[1:])
    with pytest.raises(ValueError, match="duplicated perturbation"):
        model.fit(pd.concat([train_means, train_means.iloc[:1]]), control)
    dup_cols = train_means.copy()
    dup_cols.columns = [train_means.columns[0]] * N_GENES
    with pytest.raises(ValueError, match="duplicated gene columns"):
        model.fit(dup_cols, control)
    with pytest.raises(ValueError, match="control_mean has duplicated"):
        model.fit(train_means, pd.concat([control, control.iloc[:1]]))
    bad_control = control.copy()
    bad_control.iloc[0] = np.nan
    with pytest.raises(ValueError, match="control_mean contains non-finite"):
        model.fit(train_means, bad_control)
    bad_train = train_means.copy()
    bad_train.iloc[0, 0] = np.inf
    with pytest.raises(ValueError, match="train_means contains non-finite"):
        model.fit(bad_train, control)
    only_control = pd.DataFrame(
        [control.to_numpy()], index=["control"], columns=train_means.columns
    )
    with pytest.raises(ValueError, match="no perturbed training"):
        model.fit(only_control, control)
