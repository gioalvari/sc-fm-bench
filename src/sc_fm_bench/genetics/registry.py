"""Registry of the phase 2 (GWAS gene prioritisation) input files.

Every source records where it came from, its licence, and the size and
checksums of the copy used for the analysis, so that a rerun can verify it is
reading the same bytes. Files live under ``data/phase2/raw`` (git-ignored).
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from sc_fm_bench.logging import get_logger

logger = get_logger(__name__)

CHUNK_SIZE = 1 << 20
REDISTRIBUTION_UNVERIFIED = "licence unverified, do not redistribute"


@dataclass(frozen=True)
class SourceSpec:
    """Immutable description of one phase 2 input file.

    Parameters
    ----------
    key
        Short registry key.
    filename
        File name under the raw-data directory (may include a subdirectory).
    url
        Download URL or landing page.
    size_bytes
        Expected size in bytes.
    md5
        Expected MD5 hex digest.
    sha256
        Expected SHA-256 hex digest.
    licence
        Licence of the data, or :data:`REDISTRIBUTION_UNVERIFIED`.
    description
        Short human-readable description.
    retrieved
        ISO date on which the copy was retrieved.
    """

    key: str
    filename: str
    url: str
    size_bytes: int
    md5: str
    sha256: str
    licence: str
    description: str
    retrieved: str = "2026-12-11"


SOURCES: dict[str, SourceSpec] = {
    spec.key: spec
    for spec in (
        SourceSpec(
            key="gwps_bulk",
            filename="K562_gwps_normalized_bulk_01.h5ad",
            url="https://ndownloader.figshare.com/files/35773217",
            size_bytes=374_587_922,
            md5="a3dfaa94ea8724217f5ecb1e14a5f0c8",
            sha256="37e48c474d8b5dead4151f96ea8f5fe7bbe6beb10eeea48685b740c3f74490a2",
            licence="CC-BY-4.0",
            description="Replogle et al. 2022 K562 genome-wide Perturb-seq, "
            "pseudobulk, gemgroup z-normalised (figshare article 20029387).",
        ),
        SourceSpec(
            key="essential_bulk",
            filename="K562_essential_normalized_bulk_01.h5ad",
            url="https://ndownloader.figshare.com/files/35780870",
            size_bytes=79_766_954,
            md5="30496767641cd2e660ee6ecb5baee132",
            sha256="c1ca6456c9c9f1aa2b02c496eb64d1dc3e6a852edbd744d682b8d2c95fd36829",
            licence="CC-BY-4.0",
            description="Replogle et al. 2022 K562 essential-gene Perturb-seq, "
            "pseudobulk, gemgroup z-normalised (figshare article 20029387).",
        ),
        SourceSpec(
            key="magma_outputs",
            filename="MAGMA_outputs.zip",
            url="https://zenodo.org/api/records/22959154/files/"
            "MAGMA_outputs.zip/content",
            size_bytes=209_101_332,
            md5="a4fda8a82cfc0fb36891342a0ceca802",
            sha256="5a94bba72baef551a35a3dbfe020287dda406a3ac595ecde74b8a5bc14881749",
            licence="CC-BY-4.0",
            description="Perturbscape supplementary data: MAGMA v1.08 gene "
            "analysis (.genes.out/.genes.raw) for 57 GWAS, GRCh37, Entrez IDs.",
        ),
        SourceSpec(
            key="perturbscape_trs",
            filename="Perturbscape_TRS_pathways.txt",
            url="https://zenodo.org/api/records/22959154/files/"
            "Perturbscape_TRS_pathways.txt/content",
            size_bytes=14_441_051,
            md5="860c4cbc96ce2492497661895c2285ee",
            sha256="d50689f22e8d71ecd9b687425f4951402f179e6b8d2bc2d99a5a9f8205b39b37",
            licence="CC-BY-4.0",
            description="Perturbscape trait-relevance scores for pathways "
            "(context only; not used as truth).",
        ),
        SourceSpec(
            key="ot_gold_standards",
            filename="ot_gwas_gold_standards.191108.tsv",
            url="https://raw.githubusercontent.com/opentargets/"
            "genetics-gold-standards/master/gold_standards/processed/"
            "gwas_gold_standards.191108.tsv",
            size_bytes=1_295_305,
            md5="47172a7ede699ad79d7d6bc3eef96795",
            sha256="f653a341ba3b0108f42126992a54e5b4782139117e68d71a8b91a37ff83ca0ef",
            licence="Apache-2.0",
            description="Open Targets Genetics GWAS gold-standard causal genes "
            "(secondary truth).",
        ),
        SourceSpec(
            key="hgnc",
            filename="hgnc_complete_set.txt",
            url="https://storage.googleapis.com/public-download-files/hgnc/tsv/"
            "tsv/hgnc_complete_set.txt",
            size_bytes=17_074_053,
            md5="57ecce1c6388ebfba3f8c35e509f4f71",
            sha256="806c55f9a3527fe220c9d99846677181534529f1231c76e97c015eaa51b96eed",
            licence="CC0-1.0",
            description="HGNC complete set (last modified 2026-12-08), used for "
            "Entrez <-> Ensembl <-> symbol mapping.",
        ),
        SourceSpec(
            key="ukbb_finemap_tarball",
            filename="UKBB_94traits_release1.1.tar.gz",
            url="https://www.dropbox.com/s/cdsdgwxkxkcq8cn/"
            "UKBB_94traits_release1.1.tar.gz?dl=1",
            size_bytes=889_779_304,
            md5="73c4f5100ce0b01593b5b7e2de4b5b4b",
            sha256="ab1f5db7e7c377c238880588c35a3041007035b5df7f996168519d919c169174",
            licence=REDISTRIBUTION_UNVERIFIED,
            description="UK Biobank fine-mapping of 94 traits (SuSiE + FINEMAP, "
            "hg19, up to 361,194 white British), release 1.1.",
        ),
        SourceSpec(
            key="ukbb_finemap_bed",
            filename="release1.1/UKBB_94traits_release1.bed.gz",
            url="member of UKBB_94traits_release1.1.tar.gz",
            size_bytes=244_375_620,
            md5="e6ce95c090c2e4baf0e743211dc9a4e7",
            sha256="837266ff547ede8a5a016b167b91ffe46b0b47c9f50f2b098f1ae3a880463170",
            licence=REDISTRIBUTION_UNVERIFIED,
            description="Primary variant table of the fine-mapping release "
            "(variants in 95% credible sets or PIP > 0.001).",
        ),
        SourceSpec(
            key="ukbb_finemap_traits",
            filename="release1.1/UKBB_94traits_release1.traits",
            url="member of UKBB_94traits_release1.1.tar.gz",
            size_bytes=6_331,
            md5="f8bacdd932b55fe2a9c8211f8dc4da0c",
            sha256="d4cb0c78c4e79ec5757c05ddb15dcec7ceebe724ba58194070f2133c15289c8d",
            licence=REDISTRIBUTION_UNVERIFIED,
            description="Trait table of the fine-mapping release (code, "
            "description, UK Biobank field, sample size).",
        ),
    )
}


def get_source(key: str) -> SourceSpec:
    """Return the registry entry for ``key``.

    Parameters
    ----------
    key
        Registry key, for example ``"gwps_bulk"``.

    Returns
    -------
    SourceSpec
        The matching source description.

    Raises
    ------
    KeyError
        If ``key`` is not registered.
    """
    try:
        return SOURCES[key]
    except KeyError:
        known = ", ".join(sorted(SOURCES))
        raise KeyError(f"Unknown source {key!r}; known sources: {known}") from None


def source_path(key: str, raw_dir: Path) -> Path:
    """Return the local path of a registered source.

    Parameters
    ----------
    key
        Registry key.
    raw_dir
        Raw-data directory.

    Returns
    -------
    pathlib.Path
        Location of the file.
    """
    return raw_dir / get_source(key).filename


def file_digests(path: Path) -> tuple[str, str]:
    """Compute MD5 and SHA-256 digests of a file in one streaming pass.

    Parameters
    ----------
    path
        File to hash.

    Returns
    -------
    tuple of str
        ``(md5, sha256)`` hex digests.
    """
    md5 = hashlib.md5()
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_SIZE):
            md5.update(chunk)
            sha.update(chunk)
    return md5.hexdigest(), sha.hexdigest()


def verify_source(spec: SourceSpec, raw_dir: Path, *, checksum: bool = True) -> Path:
    """Check that a registered file exists with the expected size and digests.

    Parameters
    ----------
    spec
        Source description.
    raw_dir
        Raw-data directory.
    checksum
        Also verify MD5 and SHA-256 (slower for large files).

    Returns
    -------
    pathlib.Path
        Path of the verified file.

    Raises
    ------
    FileNotFoundError
        If the file is missing.
    ValueError
        If size or a digest differs from the registry.
    """
    path = raw_dir / spec.filename
    if not path.exists():
        raise FileNotFoundError(f"{spec.key}: {path} not found; get it from {spec.url}")
    size = path.stat().st_size
    if size != spec.size_bytes:
        raise ValueError(f"{spec.key}: size {size} != expected {spec.size_bytes}")
    if checksum:
        md5, sha = file_digests(path)
        if (md5, sha) != (spec.md5, spec.sha256):
            raise ValueError(f"{spec.key}: checksum mismatch for {path}")
    logger.info("Verified %s (%d bytes)", spec.key, size)
    return path
