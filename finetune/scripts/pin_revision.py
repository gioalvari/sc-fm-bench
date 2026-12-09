"""Resolve and print the immutable commit SHA for the Geneformer HF repository."""

from huggingface_hub import HfApi

REPOSITORY = "ctheodoris/Geneformer"

if __name__ == "__main__":
    print(HfApi().model_info(REPOSITORY, revision="main").sha)
