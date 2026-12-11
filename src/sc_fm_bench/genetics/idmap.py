"""Gene identifier mapping (Entrez <-> Ensembl <-> HGNC symbol).

All mapping goes through the HGNC complete set so that every input is
expressed in one namespace: the current HGNC-approved Ensembl gene ID. Each
mapping step returns a :class:`MappingStep` with the number of identifiers in
and out, so losses can be reported and gated (stop if a step loses > 15%).
"""

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from sc_fm_bench.logging import get_logger

logger = get_logger(__name__)

MAX_MAPPING_LOSS = 0.15
HGNC_COLUMNS = [
    "hgnc_id",
    "symbol",
    "status",
    "locus_group",
    "alias_symbol",
    "prev_symbol",
    "entrez_id",
    "ensembl_gene_id",
    "location",
]


class MappingLossError(RuntimeError):
    """Raised when an identifier-mapping step loses more than the allowed share."""


@dataclass(frozen=True)
class MappingStep:
    """Bookkeeping for one identifier-mapping or filtering step.

    Parameters
    ----------
    name
        Human-readable step name.
    n_in
        Number of unique identifiers entering the step.
    n_out
        Number of unique identifiers kept.
    n_rescued
        Identifiers recovered through a fallback (for example a symbol match).
    """

    name: str
    n_in: int
    n_out: int
    n_rescued: int = 0

    @property
    def loss_fraction(self) -> float:
        """Return the share of identifiers lost (0 when nothing entered)."""
        return 0.0 if self.n_in == 0 else 1.0 - self.n_out / self.n_in

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable summary including the loss fraction."""
        out: dict[str, object] = asdict(self)
        out["loss_fraction"] = round(self.loss_fraction, 4)
        return out


def check_loss(step: MappingStep, max_loss: float = MAX_MAPPING_LOSS) -> None:
    """Raise if ``step`` lost more than ``max_loss`` of its identifiers.

    Parameters
    ----------
    step
        Mapping step to check.
    max_loss
        Maximum tolerated loss fraction.

    Raises
    ------
    MappingLossError
        If the loss exceeds ``max_loss``.
    """
    if step.loss_fraction > max_loss:
        raise MappingLossError(
            f"{step.name}: lost {step.loss_fraction:.1%} (> {max_loss:.0%}) "
            f"of {step.n_in} identifiers"
        )


def load_hgnc(path: Path) -> pd.DataFrame:
    """Load the approved entries of the HGNC complete set.

    Parameters
    ----------
    path
        ``hgnc_complete_set.txt`` (tab-separated).

    Returns
    -------
    pandas.DataFrame
        One row per approved gene with the columns in :data:`HGNC_COLUMNS`;
        ``entrez_id`` is a string without decimals.
    """
    frame = pd.read_csv(path, sep="\t", usecols=HGNC_COLUMNS, dtype=str)
    frame = frame[frame["status"] == "Approved"].copy()
    frame["entrez_id"] = frame["entrez_id"].str.replace(r"\.0$", "", regex=True)
    logger.info("Loaded %d approved HGNC genes from %s", len(frame), path.name)
    return frame.reset_index(drop=True)


def _unique_map(frame: pd.DataFrame, key: str, value: str) -> pd.Series:
    """Return ``key -> value`` keeping only keys with exactly one value."""
    pairs = frame[[key, value]].dropna().drop_duplicates()
    counts = pairs[key].value_counts()
    pairs = pairs[pairs[key].isin(counts[counts == 1].index)]
    return pairs.set_index(key)[value]


def _symbol_map(hgnc: pd.DataFrame, column: str) -> pd.Series:
    """Return an unambiguous ``symbol -> ensembl_gene_id`` map from ``column``."""
    exploded = hgnc[[column, "ensembl_gene_id"]].dropna().copy()
    exploded[column] = exploded[column].str.split("|")
    exploded = exploded.explode(column)
    exploded[column] = exploded[column].str.strip()
    return _unique_map(exploded, column, "ensembl_gene_id")


def map_entrez_to_ensembl(
    entrez_ids: Iterable[str], hgnc: pd.DataFrame
) -> tuple[pd.Series, MappingStep]:
    """Map Entrez gene IDs to HGNC Ensembl gene IDs.

    Parameters
    ----------
    entrez_ids
        Entrez gene IDs (strings).
    hgnc
        Output of :func:`load_hgnc`.

    Returns
    -------
    mapping : pandas.Series
        Entrez ID -> Ensembl ID for identifiers with a unique match.
    step : MappingStep
        Loss bookkeeping.
    """
    ids = pd.Index(pd.unique(pd.Series(list(entrez_ids), dtype=str)))
    lookup = _unique_map(hgnc, "entrez_id", "ensembl_gene_id")
    mapping = lookup.reindex(ids).dropna()
    # Two Entrez IDs pointing at one Ensembl ID would make the gene ambiguous.
    mapping = mapping[~mapping.duplicated(keep=False)]
    mapping.index.name = "entrez_id"
    step = MappingStep("MAGMA Entrez -> HGNC Ensembl", len(ids), len(mapping))
    return mapping, step


def map_ensembl_to_hgnc(
    ensembl_ids: Iterable[str],
    hgnc: pd.DataFrame,
    symbols: Iterable[str] | None = None,
    name: str = "Ensembl -> HGNC Ensembl",
) -> tuple[pd.Series, MappingStep]:
    """Map (possibly outdated) Ensembl gene IDs onto HGNC Ensembl IDs.

    IDs present in HGNC map to themselves. When ``symbols`` is given, IDs not
    in HGNC are rescued through an unambiguous approved-symbol match, then a
    previous-symbol match.

    Parameters
    ----------
    ensembl_ids
        Source Ensembl gene IDs (may contain missing values as ``"nan"``).
    hgnc
        Output of :func:`load_hgnc`.
    symbols
        Gene symbols aligned with ``ensembl_ids``, used for rescue.
    name
        Step name for the report.

    Returns
    -------
    mapping : pandas.Series
        Source ID -> HGNC Ensembl ID.
    step : MappingStep
        Loss bookkeeping (``n_rescued`` counts symbol rescues).
    """
    source = pd.Series(list(ensembl_ids), dtype=str)
    syms = (
        pd.Series(list(symbols), dtype=str)
        if symbols is not None
        else pd.Series([None] * len(source), dtype=object)
    )
    table = pd.DataFrame({"source": source, "symbol": syms}).drop_duplicates("source")
    known = set(hgnc["ensembl_gene_id"].dropna())
    direct = table["source"].isin(known)
    mapping = pd.Series(
        table.loc[direct, "source"].to_numpy(),
        index=table.loc[direct, "source"].to_numpy(),
        dtype=str,
    )
    rescued = 0
    if symbols is not None:
        approved = _symbol_map(hgnc, "symbol")
        previous = _symbol_map(hgnc, "prev_symbol")
        for _, row in table.loc[~direct].iterrows():
            target = approved.get(row["symbol"])
            if target is None:
                target = previous.get(row["symbol"])
            if target is not None:
                mapping[row["source"]] = target
                rescued += 1
    mapping = mapping[~mapping.duplicated(keep="first")]
    mapping.index.name = "source"
    step = MappingStep(name, len(table), len(mapping), rescued)
    return mapping, step
