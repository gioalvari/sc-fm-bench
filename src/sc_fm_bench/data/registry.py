"""Registry of public perturbation datasets used by the audit.

Most files come from the scPerturb harmonised collection on Zenodo
(record 13350497, version 1.4, CC-BY-4.0). ``norman2019_scfoundation`` is the
scFoundation reprocessing of Norman et al. 2019 on figshare (article
24049200, file 44477939), the copy used by Ahlmann-Eltze, Huber & Anders
(Nat Methods 2025, "Data availability").
"""

from dataclasses import dataclass

ZENODO_RECORD = "13350497"
ZENODO_URL_TEMPLATE = "https://zenodo.org/api/records/{record}/files/{name}/content"
SCPERTURB_LICENSE = "CC-BY-4.0"
SCFOUNDATION_FIGSHARE_ARTICLE = "figshare:24049200"
SCFOUNDATION_NORMAN_ZIP = (
    "gse133344_k562gi_oe_pert227_84986_19264_withtotalcount.h5ad.zip"
)


@dataclass(frozen=True)
class DatasetSpec:
    """Immutable description of one downloadable dataset file.

    Parameters
    ----------
    key
        Registry key used in configs and on the command line.
    filename
        File name inside the Zenodo record.
    size_bytes
        Expected file size in bytes.
    md5
        Expected MD5 checksum, or ``None`` when not yet known. When unknown the
        checksum is computed and logged on first download.
    description
        Short human-readable description.
    record
        Zenodo record identifier.
    license
        SPDX license identifier of the data.
    download_url
        Explicit URL for files not hosted in the scPerturb Zenodo record.
    archive_member
        Path of the ``.h5ad`` inside ``filename`` when the download is a zip
        archive; the member is extracted next to the archive on first use.
    """

    key: str
    filename: str
    size_bytes: int
    md5: str | None
    description: str
    record: str = ZENODO_RECORD
    license: str = SCPERTURB_LICENSE
    download_url: str | None = None
    archive_member: str | None = None

    @property
    def url(self) -> str:
        """Return the download URL (Zenodo unless ``download_url`` is set)."""
        if self.download_url is not None:
            return self.download_url
        return ZENODO_URL_TEMPLATE.format(record=self.record, name=self.filename)


DATASETS: dict[str, DatasetSpec] = {
    spec.key: spec
    for spec in (
        DatasetSpec(
            key="norman2019",
            filename="NormanWeissman2019_filtered.h5ad",
            size_bytes=698_680_199,
            md5="c870e6967d91c017d9da827bab183cd6",
            description="Norman et al. 2019, K562 CRISPRa single and double "
            "perturbations (scPerturb filtered).",
        ),
        DatasetSpec(
            key="replogle2022_rpe1",
            filename="ReplogleWeissman2022_rpe1.h5ad",
            size_bytes=1_236_886_900,
            md5="cc7f1ec50aeb3a3e1b4a6cfa713d80fa",
            description="Replogle et al. 2022, RPE1 essential-gene CRISPRi.",
        ),
        DatasetSpec(
            key="replogle2022_k562_essential",
            filename="ReplogleWeissman2022_K562_essential.h5ad",
            size_bytes=1_546_729_675,
            md5=None,
            description="Replogle et al. 2022, K562 essential-gene CRISPRi.",
        ),
        DatasetSpec(
            key="norman2019_scfoundation",
            filename=SCFOUNDATION_NORMAN_ZIP,
            size_bytes=614_079_631,
            md5="f9c76065fafa43303dae3f80fe4587a8",
            description="Norman et al. 2019 as reprocessed by scFoundation (GEARS "
            "format, log-normalised, 19,264 genes); the copy used by "
            "Ahlmann-Eltze, Huber & Anders (Nat Methods 2025).",
            record=SCFOUNDATION_FIGSHARE_ARTICLE,
            license="not stated on the figshare record",
            download_url="https://ndownloader.figshare.com/files/44477939",
            archive_member=(
                "scFoundation/GEARS/data/"
                "gse133344_k562gi_oe_pert227_84986_19264_withtotalcount.h5ad"
            ),
        ),
    )
}


def get_dataset_spec(key: str) -> DatasetSpec:
    """Return the registry entry for ``key``.

    Parameters
    ----------
    key
        Registry key, for example ``"norman2019"``.

    Returns
    -------
    DatasetSpec
        The matching dataset description.

    Raises
    ------
    KeyError
        If ``key`` is not registered.
    """
    try:
        return DATASETS[key]
    except KeyError:
        known = ", ".join(sorted(DATASETS))
        raise KeyError(f"Unknown dataset {key!r}; known datasets: {known}") from None
