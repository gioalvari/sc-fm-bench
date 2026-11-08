"""Embedding adapters and transparent baseline models."""

from sc_fm_bench.models.baselines import HVGLogisticRegression, PCAEmbedder
from sc_fm_bench.models.foundation import GeneformerEmbedder, ScGPTEmbedder, UCEEmbedder

__all__ = [
    "GeneformerEmbedder",
    "HVGLogisticRegression",
    "PCAEmbedder",
    "ScGPTEmbedder",
    "UCEEmbedder",
]
