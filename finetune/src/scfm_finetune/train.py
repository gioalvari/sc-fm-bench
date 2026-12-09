"""Accelerate-based Geneformer sequence-classification fine-tuning runner."""

import os
import pickle
import subprocess
import time
from pathlib import Path

import pandas as pd
import torch
import typer
from accelerate import Accelerator
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import BertConfig, BertForSequenceClassification, set_seed

from scfm_finetune.data import (
    AnnotationDataset,
    assert_assignment_group_disjointness,
    collate_batch,
    load_adata,
    read_split_assignments,
)
from scfm_finetune.schema import FineTuneMetrics, StepMetric
from scfm_finetune.tokenizer import GeneformerRankTokenizer

app = typer.Typer(help="Distributed Geneformer fine-tuning from pre-exported splits.")


def freeze_bottom_layers(
    model: BertForSequenceClassification, freeze_n_layers: int
) -> None:
    """Freeze embeddings and the requested number of encoder layers."""
    if freeze_n_layers < 0:
        raise ValueError("freeze_n_layers must be non-negative.")
    modules = [model.bert.embeddings, *model.bert.encoder.layer[:freeze_n_layers]]
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad = False


def git_sha() -> str | None:
    """Return the checked-out Git SHA when the checkout is available."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def train_steps(
    model: BertForSequenceClassification,
    dataloader: DataLoader,
    output_dir: Path,
    run_id: str,
    max_steps: int,
    learning_rate: float = 1e-4,
    mixed_precision: str = "no",
) -> FineTuneMetrics:
    """Train a model for bounded steps and emit rank-local scaling measurements."""
    accelerator = Accelerator(mixed_precision=mixed_precision)
    optimizer = AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=learning_rate
    )
    model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)
    model.train()
    records: list[StepMetric] = []
    iterator = iter(dataloader)
    for step in range(max_steps):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(dataloader)
            batch = next(iterator)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        model_batch = {
            key: value
            for key, value in batch.items()
            if key != "obs_id" and isinstance(value, torch.Tensor)
        }
        output = model(**model_batch)
        accelerator.backward(output.loss)
        optimizer.step()
        optimizer.zero_grad()
        elapsed = max(time.perf_counter() - started, 1e-9)
        tokens = int(model_batch["attention_mask"].sum().item())
        records.append(
            StepMetric(
                step=step,
                wall_seconds=elapsed,
                samples_per_second=int(model_batch["input_ids"].shape[0]) / elapsed,
                tokens_per_second=tokens / elapsed,
                peak_gpu_memory_bytes=(
                    torch.cuda.max_memory_allocated()
                    if torch.cuda.is_available()
                    else None
                ),
            )
        )
    metrics = FineTuneMetrics(
        run_id=run_id,
        world_size=accelerator.num_processes,
        rank=accelerator.process_index,
        gpu_name=(torch.cuda.get_device_name() if torch.cuda.is_available() else None),
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
        git_sha=git_sha(),
        steps=records,
    )
    accelerator.wait_for_everyone()
    rank_dir = output_dir / run_id
    rank_dir.mkdir(parents=True, exist_ok=True)
    (rank_dir / f"metrics-rank-{accelerator.process_index}.json").write_text(
        metrics.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        rank_metrics = [
            FineTuneMetrics.model_validate_json(
                (rank_dir / f"metrics-rank-{rank}.json").read_text(encoding="utf-8")
            )
            for rank in range(accelerator.num_processes)
        ]
        metrics.gpu_name_per_rank = {item.rank: item.gpu_name for item in rank_metrics}
        metrics.peak_gpu_memory_bytes_per_rank = {
            item.rank: max(
                (step.peak_gpu_memory_bytes for step in item.steps), default=None
            )
            for item in rank_metrics
        }
        (rank_dir / "metrics.json").write_text(
            metrics.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
    return metrics


@app.command()
def smoke(
    output_dir: Path = typer.Option(Path("results/finetune")),
    run_id: str = typer.Option("cpu-smoke"),
    steps: int = typer.Option(2, min=1),
) -> None:
    """Run a tiny random CPU-compatible BERT smoke training loop."""
    set_seed(0)
    config = BertConfig(
        vocab_size=32,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        num_labels=2,
    )
    model = BertForSequenceClassification(config)
    batch = {
        "input_ids": torch.tensor([[1, 2, 3], [3, 2, 1]]),
        "attention_mask": torch.ones((2, 3), dtype=torch.long),
        "labels": torch.tensor([0, 1]),
    }
    train_steps(model, DataLoader([batch, batch]), output_dir, run_id, steps)  # type: ignore[arg-type]


@app.command()
def run(
    adata_path: Path = typer.Option(..., exists=True),
    split_path: Path = typer.Option(..., exists=True),
    token_dictionary: Path = typer.Option(..., exists=True),
    gene_medians: Path = typer.Option(..., exists=True),
    checkpoint: str = typer.Option(...),
    label_key: str = typer.Option(...),
    output_dir: Path = typer.Option(Path("results/finetune")),
    run_id: str = typer.Option("geneformer"),
    max_steps: int = typer.Option(100, min=1),
    batch_size: int = typer.Option(4, min=1),
    freeze_n_layers: int = typer.Option(0, min=0),
    gradient_checkpointing: bool = typer.Option(False),
    seed: int = typer.Option(0),
    version: str = typer.Option("v1"),
    group_key: str = typer.Option("donor_id"),
    global_batch_size: int | None = typer.Option(None, min=1),
) -> None:
    """Fine-tune a pinned checkpoint using only root-exported assignments.

    ``token_dictionary`` and ``gene_medians`` are pickle files downloaded from
    the same pinned HF revision as ``checkpoint``. This avoids guessing names
    or silently mixing incompatible Geneformer artifacts.
    """
    set_seed(seed)
    with token_dictionary.open("rb") as handle:
        token_map = pickle.load(handle)
    with gene_medians.open("rb") as handle:
        medians = pickle.load(handle)
    if not isinstance(token_map, dict) or not isinstance(medians, dict):
        raise typer.BadParameter(
            "Geneformer dictionaries must deserialize to dictionaries."
        )
    tokenizer = GeneformerRankTokenizer(
        token_map,
        medians,
        max_length=(4096 if version == "v2" else 2048),
        version=version,
    )
    adata = load_adata(adata_path)
    assignments = read_split_assignments(split_path)
    assert_assignment_group_disjointness(adata, assignments, group_key)
    train_dataset = AnnotationDataset(adata, assignments, "train", tokenizer, label_key)
    if not train_dataset:
        raise typer.BadParameter("The externally exported training split is empty.")
    model = BertForSequenceClassification.from_pretrained(
        checkpoint,
        num_labels=len(train_dataset.class_names),
        ignore_mismatched_sizes=True,
    )
    freeze_bottom_layers(model, freeze_n_layers)
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
    precision = (
        "bf16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "no"
    )
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if global_batch_size is not None:
        if global_batch_size % world_size:
            raise typer.BadParameter(
                "global_batch_size must be divisible by the Accelerate world size."
            )
        batch_size = global_batch_size // world_size
    metrics = train_steps(
        model,
        DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_batch
        ),
        output_dir,
        run_id,
        max_steps,
        mixed_precision=precision,
    )
    if metrics.rank == 0:
        test_dataset = AnnotationDataset(
            adata, assignments, "test", tokenizer, label_key
        )
        test_loader = DataLoader(
            test_dataset, batch_size=batch_size, collate_fn=collate_batch
        )
        rows: list[dict[str, object]] = []
        model.eval()
        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch["input_ids"]
                attention_mask = batch["attention_mask"]
                labels = batch["labels"]
                obs_ids = batch["obs_id"]
                if (
                    not isinstance(input_ids, torch.Tensor)
                    or not isinstance(attention_mask, torch.Tensor)
                    or not isinstance(labels, torch.Tensor)
                    or not isinstance(obs_ids, list)
                ):
                    raise TypeError("Unexpected collated test batch.")
                logits = model(
                    input_ids=input_ids, attention_mask=attention_mask
                ).logits
                probabilities = torch.softmax(logits, dim=-1)
                for obs_id, label, predicted, probability in zip(
                    obs_ids,
                    labels.tolist(),
                    probabilities.argmax(dim=-1).tolist(),
                    probabilities.tolist(),
                    strict=True,
                ):
                    rows.append(
                        {
                            "obs_id": obs_id,
                            "y_true": test_dataset.class_names[label],
                            "y_pred": test_dataset.class_names[predicted],
                            "probs": probability,
                        }
                    )
        pd.DataFrame(rows).to_parquet(
            output_dir / run_id / "predictions.parquet", index=False
        )


if __name__ == "__main__":
    app()
