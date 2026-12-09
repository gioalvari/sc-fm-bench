"""Dataset registry, download, harmonisation and preprocessing."""

from sc_fm_bench.data.download import data_dir, dataset_path, download_dataset
from sc_fm_bench.data.harmonize import available_datasets, load_dataset
from sc_fm_bench.data.labels import CONTROL_LABEL, label_genes, make_label
from sc_fm_bench.data.registry import DATASETS, DatasetSpec, get_dataset_spec

__all__ = [
    "CONTROL_LABEL",
    "DATASETS",
    "DatasetSpec",
    "available_datasets",
    "data_dir",
    "dataset_path",
    "download_dataset",
    "get_dataset_spec",
    "label_genes",
    "load_dataset",
    "make_label",
]
