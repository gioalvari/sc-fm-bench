"""CPU smoke tests for train metrics and scaling reports."""

from pathlib import Path

import numpy as np
import pandas as pd
from anndata import AnnData
from torch.utils.data import DataLoader
from transformers import BertConfig, BertForSequenceClassification

from scfm_finetune.data import (
    AnnotationDataset,
    assert_assignment_group_disjointness,
    collate_batch,
)
from scfm_finetune.report import generate_scaling_report
from scfm_finetune.schema import FineTuneMetrics, StepMetric
from scfm_finetune.tokenizer import GeneformerRankTokenizer
from scfm_finetune.train import train_steps


def test_two_step_cpu_training_writes_metrics(tmp_path: Path) -> None:
    """A tiny random BERT completes two CPU steps and writes schema-valid JSON."""
    adata = AnnData(
        np.array([[3, 1], [1, 3], [2, 1], [1, 2]]),
        obs=pd.DataFrame(
            {
                "donor_id": ["a", "b", "c", "d"],
                "cell_type": ["x", "y", "x", "y"],
            },
            index=["cell-1", "cell-2", "cell-3", "cell-4"],
        ),
        var=pd.DataFrame(index=["gene-1", "gene-2"]),
    )
    assignments = pd.DataFrame(
        {
            "obs_id": adata.obs_names,
            "split": ["train", "train", "validation", "test"],
        }
    )
    assert_assignment_group_disjointness(adata, assignments, "donor_id")
    dataset = AnnotationDataset(
        adata,
        assignments,
        "train",
        GeneformerRankTokenizer({"gene-1": 1, "gene-2": 2}, {"gene-1": 1, "gene-2": 1}),
        "cell_type",
    )
    model = BertForSequenceClassification(
        BertConfig(
            vocab_size=16,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=64,
            num_labels=2,
        )
    )
    metrics = train_steps(
        model,
        DataLoader(dataset, batch_size=2, collate_fn=collate_batch),
        tmp_path,
        "tiny",
        max_steps=2,
    )
    assert len(metrics.steps) == 2
    assert (
        FineTuneMetrics.model_validate_json(
            (tmp_path / "tiny/metrics.json").read_text()
        ).world_size
        == 1
    )


def test_report_writes_markdown_and_plot(tmp_path: Path) -> None:
    """Scaling report calculates ideal one-GPU-relative speedup fields."""
    paths = []
    for world, rate in [(1, 10.0), (2, 18.0)]:
        path = tmp_path / f"{world}.json"
        path.write_text(
            FineTuneMetrics(
                run_id=str(world),
                world_size=world,
                rank=0,
                torch_version="x",
                steps=[
                    StepMetric(
                        step=0,
                        wall_seconds=1,
                        samples_per_second=rate,
                        tokens_per_second=rate,
                    )
                ],
            ).model_dump_json()
        )
        paths.append(path)
    report = generate_scaling_report(paths, tmp_path / "report")
    assert "90.00%" in report
    assert (tmp_path / "report/scaling.png").exists()
