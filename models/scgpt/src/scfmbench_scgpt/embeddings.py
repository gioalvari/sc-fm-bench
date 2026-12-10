"""Export scGPT's pretrained gene embeddings for the prepared genes and targets.

Follows Ahlmann-Eltze, Huber & Anders (Nat Methods 2025), who took the
data-independent gene embedding of scGPT "following their tutorial on gene
regulatory inference": the output of the pretrained model's gene encoder,
i.e. the token embedding followed by its LayerNorm
(``model.encoder(gene_ids)``; ``benchmark/src/extract_gene_embedding_scgpt.py``
in const-ae/linear_perturbation_prediction-Paper, commit ``bfa6eeea``). Only
the two encoder tensors are read from the checkpoint, so no model is built.
Contextual (expression-dependent) embeddings are not exported; the paper
does not use them.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scfmbench_scgpt.run import (
    SPECIAL_TOKENS,
    SPLIT_JSON,
    VOCAB_ALIASES,
    check_checkpoint,
    target_genes,
)

logger = logging.getLogger("scfmbench_scgpt.embeddings")
EMBEDDING_KEY = "encoder.embedding.weight"
NORM_KEYS = ("encoder.enc_norm.weight", "encoder.enc_norm.bias")
LAYER_NORM_EPS = 1e-5  # torch.nn.LayerNorm default, used by scGPT's GeneEncoder


def encoder_output(
    embedding: np.ndarray, weight: np.ndarray, bias: np.ndarray
) -> np.ndarray:
    """Apply scGPT's ``GeneEncoder`` LayerNorm to token embeddings.

    Parameters
    ----------
    embedding : numpy.ndarray
        Token embeddings, shape ``(n_tokens, dim)``.
    weight, bias : numpy.ndarray
        LayerNorm affine parameters, shape ``(dim,)``.

    Returns
    -------
    numpy.ndarray
        ``LayerNorm(embedding)``, float32.
    """
    x = embedding.astype(np.float64)
    mean = x.mean(axis=1, keepdims=True)
    var = x.var(axis=1, keepdims=True)
    normed = (x - mean) / np.sqrt(var + LAYER_NORM_EPS)
    return (normed * weight + bias).astype(np.float32)


def lookup(
    genes: Sequence[str],
    vocab: Mapping[str, int],
    aliases: Mapping[str, str] = VOCAB_ALIASES,
) -> tuple[dict[str, int], list[str]]:
    """Return the vocabulary id of each gene found (aliases as fallback).

    Parameters
    ----------
    genes : Sequence of str
        Gene symbols.
    vocab : Mapping of str to int
        scGPT vocabulary.
    aliases : Mapping of str to str, optional
        Symbol -> vocabulary symbol.

    Returns
    -------
    found : dict of str to int
        Gene -> token id.
    missing : list of str
        Genes without a token.
    """
    found: dict[str, int] = {}
    missing: list[str] = []
    for gene in genes:
        token = gene if gene in vocab else aliases.get(gene, gene)
        if token in vocab:
            found[gene] = vocab[token]
        else:
            missing.append(gene)
    return found, missing


def coverage(
    genes: Sequence[str], targets: Sequence[str], missing: Sequence[str]
) -> dict[str, Any]:
    """Summarise vocabulary coverage.

    Parameters
    ----------
    genes : Sequence of str
        Prepared genes (union over the exports).
    targets : Sequence of str
        Perturbed genes.
    missing : Sequence of str
        Genes without a token.

    Returns
    -------
    dict
        Counts and the missing targets.
    """
    absent = set(missing)
    return {
        "genes": len(genes),
        "genes_in_vocab": sum(g not in absent for g in genes),
        "targets": len(targets),
        "targets_in_vocab": sum(t not in absent for t in targets),
        "targets_missing": sorted(set(targets) & absent),
        "targets_via_alias": sorted(t for t in targets if t in VOCAB_ALIASES),
    }


def run(inputs: Sequence[Path], model_dir: Path, out: Path) -> dict[str, Any]:
    """Write ``gene_embeddings.parquet`` and a coverage JSON next to it.

    Parameters
    ----------
    inputs : Sequence of pathlib.Path
        ``export-split`` directories (genes and targets are pooled).
    model_dir : pathlib.Path
        ``scGPT_human`` checkpoint folder.
    out : pathlib.Path
        Parquet path (index gene symbol, columns ``dim_0`` ...).

    Returns
    -------
    dict
        Coverage summary (also written as ``<out stem>_coverage.json``).
    """
    import torch

    check_checkpoint(model_dir)
    genes: dict[str, None] = {}
    labels: list[str] = []
    for path in inputs:
        split = json.loads((path / SPLIT_JSON).read_text(encoding="utf-8"))
        genes.update(dict.fromkeys(str(g) for g in split["genes"]))
        labels += [*split["train"], *split["val"], *split["test"]]
    targets = target_genes(labels)
    wanted = [*genes, *(t for t in targets if t not in genes)]
    vocab = json.loads((model_dir / "vocab.json").read_text(encoding="utf-8"))
    for token in SPECIAL_TOKENS:
        vocab.setdefault(token, len(vocab))
    found, missing = lookup(wanted, vocab)
    state = torch.load(
        model_dir / "best_model.pt", map_location="cpu", weights_only=True
    )
    embedding = state[EMBEDDING_KEY].float().numpy()
    if embedding.shape[0] != len(vocab):
        raise RuntimeError("Embedding rows differ from the vocabulary size")
    weight, bias = (state[key].float().numpy() for key in NORM_KEYS)
    ids = np.array(list(found.values()), dtype=np.int64)
    values = encoder_output(embedding[ids], weight, bias)
    frame = pd.DataFrame(
        values,
        index=pd.Index(list(found), name="gene"),
        columns=[f"dim_{i}" for i in range(values.shape[1])],
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out)
    summary = coverage(list(genes), targets, missing)
    summary["exports"] = [p.name for p in inputs]
    summary["embedding"] = "LayerNorm(token embedding) = scGPT GeneEncoder output"
    summary["dim"] = int(values.shape[1])
    out.with_name(f"{out.stem}_coverage.json").write_text(
        json.dumps(summary, indent=2) + "\n", "utf-8"
    )
    logger.info("Wrote %s (%d genes x %d dims): %s", out, *values.shape, summary)
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point (``scfmbench-scgpt-embeddings``).

    Parameters
    ----------
    argv : Sequence of str, optional
        Arguments; ``sys.argv[1:]`` when omitted.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--model-dir", type=Path, default=Path("data/scgpt/scGPT_human")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("data/scgpt/gene_embeddings.parquet")
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    run(args.input, args.model_dir, args.out)
