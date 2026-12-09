"""Shared perturbation label convention.

Labels used throughout the package:

- ``"control"`` for non-targeting control cells;
- ``"A"`` for a single-gene perturbation of gene ``A``;
- ``"A+B"`` for a two-gene combination, gene symbols sorted alphabetically.
"""

from collections.abc import Iterable

CONTROL_LABEL = "control"
COMBO_SEPARATOR = "+"


def make_label(genes: Iterable[str]) -> str:
    """Build a canonical label from perturbed gene symbols.

    Parameters
    ----------
    genes
        Target gene symbols; an empty iterable denotes control.

    Returns
    -------
    str
        ``"control"``, ``"A"`` or ``"A+B"`` with sorted, de-duplicated genes.
    """
    unique = sorted(set(genes))
    if not unique:
        return CONTROL_LABEL
    return COMBO_SEPARATOR.join(unique)


def label_genes(label: str) -> list[str]:
    """Return the target genes of a canonical label.

    Parameters
    ----------
    label
        Canonical perturbation label.

    Returns
    -------
    list[str]
        Empty for control, otherwise the target genes.
    """
    if label == CONTROL_LABEL:
        return []
    return label.split(COMBO_SEPARATOR)


def is_combo(label: str) -> bool:
    """Return whether ``label`` is a multi-gene perturbation.

    Parameters
    ----------
    label
        Canonical perturbation label.

    Returns
    -------
    bool
        ``True`` when the label perturbs two or more genes.
    """
    return len(label_genes(label)) > 1
