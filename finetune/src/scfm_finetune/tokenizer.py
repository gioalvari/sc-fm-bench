"""Minimal Geneformer-compatible rank-value tokenizer with explicit artifacts."""

from collections.abc import Mapping

import numpy as np


class GeneformerRankTokenizer:
    """Encode count vectors by rank after Geneformer-style median normalization."""

    def __init__(
        self,
        token_dictionary: Mapping[str, int],
        gene_medians: Mapping[str, float],
        max_length: int = 2_048,
        version: str = "v1",
    ) -> None:
        """Initialize an encoder for Ensembl-indexed expression matrices."""
        if version not in {"v1", "v2"}:
            raise ValueError("version must be 'v1' or 'v2'.")
        if max_length < (2 if version == "v2" else 1):
            raise ValueError(
                "max_length is too small for the selected tokenizer version."
            )
        self.token_dictionary = dict(token_dictionary)
        self.gene_medians = dict(gene_medians)
        self.max_length = max_length
        self.version = version

    def encode(self, counts: np.ndarray, ensembl_ids: list[str]) -> list[int]:
        """Normalize, rank genes descending, and return model input token IDs."""
        values = np.asarray(counts, dtype=float)
        if values.ndim != 1 or len(values) != len(ensembl_ids):
            raise ValueError("counts must be 1D and match ensembl_ids length.")
        total = values.sum()
        normalized = values if total == 0 else values / total * 10_000
        ranked: list[tuple[str, float]] = []
        for gene, value in zip(ensembl_ids, normalized, strict=True):
            median = self.gene_medians.get(gene)
            token = self.token_dictionary.get(gene)
            if value > 0 and median is not None and median > 0 and token is not None:
                ranked.append((gene, value / median))
        ranked.sort(key=lambda item: (-item[1], item[0]))
        special_tokens = 2 if self.version == "v2" else 0
        gene_tokens = [self.token_dictionary[gene] for gene, _ in ranked]
        gene_tokens = gene_tokens[: self.max_length - special_tokens]
        if self.version == "v2":
            missing = {"<cls>", "<eos>"}.difference(self.token_dictionary)
            if missing:
                raise ValueError(
                    f"V2 token dictionary is missing special tokens: {missing}"
                )
            return [
                self.token_dictionary["<cls>"],
                *gene_tokens,
                self.token_dictionary["<eos>"],
            ]
        return gene_tokens
