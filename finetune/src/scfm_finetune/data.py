"""AnnData-to-torch data handling using root-exported split assignments."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from anndata import AnnData, read_h5ad
from scipy import sparse
from torch.utils.data import Dataset

from scfm_finetune.tokenizer import GeneformerRankTokenizer


def read_split_assignments(path: Path) -> pd.DataFrame:
    """Read an externally generated split artifact without re-splitting cells."""
    splits = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    if set(splits.columns) != {"obs_id", "split"}:
        raise ValueError(
            "Split assignments must contain exactly obs_id and split columns."
        )
    if not splits["obs_id"].astype(str).is_unique:
        raise ValueError("Split assignment obs_id values must be unique.")
    if not set(splits["split"]).issubset({"train", "validation", "test"}):
        raise ValueError("Split assignment contains an unknown split name.")
    return splits


def assert_assignment_group_disjointness(
    adata: AnnData, assignments: pd.DataFrame, group_key: str
) -> None:
    """Assert that exported labels keep every donor/study in one partition."""
    if group_key not in adata.obs:
        raise ValueError(f"Missing donor/study column: {group_key}")
    split_by_obs = assignments.set_index("obs_id")["split"]
    groups = pd.DataFrame(
        {
            "group": adata.obs[group_key].to_numpy(),
            "split": split_by_obs.loc[adata.obs_names.astype(str)].to_numpy(),
        }
    )
    if (groups.groupby("group", observed=True)["split"].nunique() > 1).any():
        raise ValueError("Split assignments are not donor/study-disjoint.")


class AnnotationDataset(Dataset[object]):
    """Tokenized annotation subset selected exclusively from supplied assignments."""

    def __init__(
        self,
        adata: AnnData,
        assignments: pd.DataFrame,
        split: str,
        tokenizer: GeneformerRankTokenizer,
        label_key: str,
    ) -> None:
        """Construct an in-memory tokenized subset for one preassigned split."""
        if label_key not in adata.obs:
            raise ValueError(f"Missing label column: {label_key}")
        assignment = assignments.set_index("obs_id")
        names = adata.obs_names.astype(str)
        if set(names).difference(assignment.index):
            raise ValueError(
                "All AnnData observations must occur in the split assignment file."
            )
        selected = np.flatnonzero(assignment.loc[names, "split"].to_numpy() == split)
        labels = pd.Categorical(adata.obs[label_key])
        self.class_names = [str(category) for category in labels.categories]
        matrix = adata.X.toarray() if sparse.issparse(adata.X) else np.asarray(adata.X)
        genes = adata.var_names.astype(str).tolist()
        self.examples = [
            {
                "input_ids": torch.tensor(tokenizer.encode(matrix[index], genes)),
                "labels": torch.tensor(labels.codes[index]),
                "obs_id": str(adata.obs_names[index]),
            }
            for index in selected
        ]

    def __len__(self) -> int:
        """Return number of cells in this preassigned partition."""
        return len(self.examples)

    def __getitem__(self, index: int) -> object:
        """Return one tokenized cell and original observation identifier."""
        return self.examples[index]


def load_adata(path: Path) -> AnnData:
    """Read one AnnData file for fine-tuning."""
    return read_h5ad(path)


def collate_batch(
    examples: list[dict[str, torch.Tensor | str]],
) -> dict[str, torch.Tensor | list[str]]:
    """Pad rank-token sequences and create attention masks for BERT."""
    max_length = max(
        int(example["input_ids"].shape[0])
        for example in examples
        if isinstance(example["input_ids"], torch.Tensor)
    )
    input_ids = torch.zeros((len(examples), max_length), dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    labels: list[torch.Tensor] = []
    for row, example in enumerate(examples):
        tokens = example["input_ids"]
        label = example["labels"]
        if not isinstance(tokens, torch.Tensor) or not isinstance(label, torch.Tensor):
            raise TypeError(
                "Tokenized examples must contain tensor input_ids and labels."
            )
        input_ids[row, : len(tokens)] = tokens
        attention_mask[row, : len(tokens)] = 1
        labels.append(label)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": torch.stack(labels),
        "obs_id": [str(example["obs_id"]) for example in examples],
    }
