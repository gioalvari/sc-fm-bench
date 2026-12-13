"""End-to-end and decision-rule tests for week 2 (go/no-go 1)."""

import json
import urllib.request
from pathlib import Path

import pandas as pd
import pytest

from sc_fm_bench.genetics import checkpoint, gonogo
from sc_fm_bench.genetics.config import Phase2Config, Week2Config

Vep = tuple[checkpoint.JsonOpener, list[urllib.request.Request]]
REPO_ROOT = Path(__file__).resolve().parents[2]


def week2_config(cp0_yaml: Path, out_dir: Path) -> Week2Config:
    """Return a small week 2 configuration for the synthetic data."""
    return Week2Config.model_validate(
        {
            "checkpoint0_config": cp0_yaml,
            "out_dir": out_dir,
            "seed": 1,
            "features": {"cis_window_bp": 50_000, "pca_k": 2, "pca_k_sensitivity": [1]},
            "scoring": {"ridge_lambda_grid": [0.1, 10.0], "random_split_folds": 2},
            "metrics": {"n_bootstrap": 20, "top_fraction": 0.5, "ci_level": 0.9},
            "unit_priority": ["A", "B", "C"],
            "gonogo": {"condition2_traits": ["A", "C"], "condition2_min_pass": 1},
        }
    )


def test_run_week2_end_to_end(
    synthetic_phase2: Phase2Config, vep_opener: Vep, tmp_path: Path
) -> None:
    """Week 2 runs on synthetic inputs and writes a complete report."""
    checkpoint.run_checkpoint0(synthetic_phase2, vep_opener=vep_opener[0])
    cp0_yaml = tmp_path / "cp0.yaml"
    cp0_yaml.write_text(synthetic_phase2.model_dump_json())
    config = week2_config(cp0_yaml, tmp_path / "week2")
    results = gonogo.run_week2(config)
    written = json.loads((tmp_path / "week2/results.json").read_text())
    assert written["gonogo1"]["verdict"] == results["gonogo1"]["verdict"]
    assert results["gonogo1"]["verdict"] in {"GO", "NO-GO"}
    arms = {row["arm"] for row in results["z_metrics"]}
    assert arms == {"B", "C", "C_k1", "C_chromosome", "C_unmasked", "C_random_split"}
    assert set(results["fine_mapping_pooled"]) == {
        "erythroid_megakaryocyte",
        "non_blood",
    }
    scores = pd.read_parquet(tmp_path / "week2/scores.parquet")
    pooled = results["fine_mapping_pooled"]["erythroid_megakaryocyte"]
    assert pooled["units"] == 1 and "delta_auprc" in pooled["arms"]["C"]
    assert pooled["chance_auprc"] == pytest.approx(
        pooled["positives"] / pooled["genes"], abs=1e-6
    )
    post_hoc = results["post_hoc_exploratory"]["positive_control_magma_z"]
    assert set(post_hoc) == set(results["fine_mapping_pooled"])
    control = post_hoc["erythroid_megakaryocyte"]
    assert set(control["arms"]) == {"A0", "MAGMA_z"}
    assert control["genes"] == pooled["genes"]
    assert control["arms"]["A0"]["auprc"] == pooled["arms"]["A0"]["auprc"]
    assert "delta_auprc" in control["arms"]["MAGMA_z"]
    assert "MAGMA_z" not in {row["arm"] for row in results["z_metrics"]}
    magma = gonogo.positive_control_scores(scores)
    a0 = scores[scores["arm"] == "A0"]
    assert (magma["yhat"].to_numpy() == a0["y"].to_numpy()).all()
    assert results["noise_ceiling"]["shared_genes"] == 6
    assert results["features"]["readout_genes_used"] == 7
    assert results["compute"]["peak_rss_mb"] > 0
    assert set(scores["trait"]) == {"A", "B", "C"}


def ci(lower: float) -> dict[str, float]:
    """Return a CI dict with the given lower bound."""
    return {"estimate": lower + 0.1, "lower": lower, "upper": lower + 0.2}


@pytest.mark.parametrize(
    ("auprc_lo", "lor_lo", "z_lows", "contrast", "verdict"),
    [
        (0.01, 0.01, [0.01, 0.02, -0.1, -0.1], 0.1, "GO"),
        (0.01, -0.01, [0.01, 0.02, -0.1, -0.1], 0.1, "NO-GO"),
        (0.01, 0.01, [0.01, -0.02, -0.1, -0.1], 0.1, "NO-GO"),
        (0.01, 0.01, [0.01, 0.02, 0.1, 0.1], -0.1, "NO-GO"),
    ],
)
def test_decide(
    auprc_lo: float, lor_lo: float, z_lows: list[float], contrast: float, verdict: str
) -> None:
    """All three signed-off conditions are required for GO."""
    config = Week2Config.from_yaml(REPO_ROOT / "configs/phase2/week2.yaml")
    pooled = {
        "erythroid_megakaryocyte": {
            "arms": {"C": {"delta_auprc": ci(auprc_lo), "delta_mh_log_or": ci(lor_lo)}}
        }
    }
    z_table = pd.DataFrame(
        {
            "trait": ["RBC", "MCH", "PLT", "MPV", "LDL"],
            "arm": ["C"] * 5,
            "delta_r2_lower": [*z_lows, 1.0],
        }
    )
    decision = gonogo.decide(pooled, z_table, {"estimate": contrast}, config)
    assert decision["verdict"] == verdict


def test_main_parses_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The CLI loads the YAML and runs week 2."""
    seen: list[Week2Config] = []
    monkeypatch.setattr(gonogo, "run_week2", lambda config: seen.append(config) or {})
    gonogo.main(["--config", str(REPO_ROOT / "configs/phase2/week2.yaml")])
    assert seen[0].features.pca_k == 50 and seen[0].metrics.n_bootstrap == 2000
