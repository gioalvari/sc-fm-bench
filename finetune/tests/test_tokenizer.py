"""Tests for transparent rank-value Geneformer tokenization."""

import numpy as np

from scfm_finetune.tokenizer import GeneformerRankTokenizer


def test_rank_value_encoding_matches_hand_computed_example() -> None:
    """Counts normalize then rank by normalized value divided by gene median."""
    tokenizer = GeneformerRankTokenizer(
        {"g1": 11, "g2": 12, "g3": 13}, {"g1": 1000, "g2": 100, "g3": 500}
    )
    assert tokenizer.encode(np.array([10, 5, 0]), ["g1", "g2", "g3"]) == [12, 11]


def test_v2_adds_special_tokens_and_truncates() -> None:
    """V2 reserves sequence capacity for CLS and EOS."""
    tokenizer = GeneformerRankTokenizer(
        {"g1": 1, "g2": 2, "<cls>": 3, "<eos>": 4},
        {"g1": 1, "g2": 1},
        max_length=3,
        version="v2",
    )
    assert tokenizer.encode(np.array([2, 1]), ["g1", "g2"]) == [3, 1, 4]
