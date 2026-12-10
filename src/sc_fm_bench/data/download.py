"""Resume-safe streaming download of registered datasets."""

import hashlib
import os
import shutil
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

from sc_fm_bench.data.registry import DatasetSpec, get_dataset_spec
from sc_fm_bench.logging import get_logger

logger = get_logger(__name__)

DATA_DIR_ENV = "SCFMBENCH_DATA_DIR"
DEFAULT_DATA_DIR = Path("data") / "raw"
CHUNK_SIZE = 1 << 20
TIMEOUT_SECONDS = 60
PROGRESS_EVERY_BYTES = 100 << 20

Opener = Callable[[urllib.request.Request], BinaryIO]


def data_dir() -> Path:
    """Return the raw-data cache directory.

    Returns
    -------
    pathlib.Path
        ``$SCFMBENCH_DATA_DIR`` when set, otherwise ``./data/raw``.
    """
    return Path(os.environ.get(DATA_DIR_ENV, str(DEFAULT_DATA_DIR)))


def dataset_path(key: str, root: Path | None = None) -> Path:
    """Return the local path of a registered dataset file.

    Parameters
    ----------
    key
        Registry key.
    root
        Cache directory; defaults to :func:`data_dir`.

    Returns
    -------
    pathlib.Path
        Location of the (possibly not yet downloaded) file.
    """
    spec = get_dataset_spec(key)
    return (root or data_dir()) / spec.filename


def file_md5(path: Path) -> str:
    """Compute the MD5 hex digest of a file in streaming fashion.

    Parameters
    ----------
    path
        File to hash.

    Returns
    -------
    str
        Lowercase hexadecimal MD5 digest.
    """
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_valid(path: Path, spec: DatasetSpec) -> bool:
    """Check size and (when known) MD5 of a downloaded file.

    Parameters
    ----------
    path
        Local file.
    spec
        Registry entry with expected size and checksum.

    Returns
    -------
    bool
        ``True`` if the file exists and matches the registry.
    """
    if not path.is_file() or path.stat().st_size != spec.size_bytes:
        return False
    if spec.md5 is None:
        return True
    return file_md5(path) == spec.md5


def _default_opener(request: urllib.request.Request) -> BinaryIO:
    response: BinaryIO = urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS)
    return response


def download_file(
    spec: DatasetSpec,
    destination: Path,
    opener: Opener = _default_opener,
) -> Path:
    """Stream ``spec.url`` to ``destination`` with resume and verification.

    A ``<destination>.part`` temporary file is used; an interrupted download
    resumes from its current size via an HTTP ``Range`` request. The final file
    is moved into place only after the size and MD5 checks pass.

    Parameters
    ----------
    spec
        Registry entry describing the file.
    destination
        Final local path.
    opener
        Callable returning a readable response for a request; injectable for
        tests.

    Returns
    -------
    pathlib.Path
        ``destination``.

    Raises
    ------
    OSError
        If the downloaded file fails size or checksum verification.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    if is_valid(destination, spec):
        logger.info("Dataset already present and valid: %s", destination)
        return destination
    partial = destination.with_name(destination.name + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > spec.size_bytes:
        partial.unlink()
        offset = 0
    if offset < spec.size_bytes:
        request = urllib.request.Request(spec.url)
        if offset:
            request.add_header("Range", f"bytes={offset}-")
            logger.info("Resuming %s at byte %d", spec.filename, offset)
        else:
            logger.info("Downloading %s from %s", spec.filename, spec.url)
        response = opener(request)
        status = getattr(response, "status", 200)
        mode = "ab" if offset and status == 206 else "wb"
        written = offset if mode == "ab" else 0
        next_report = written + PROGRESS_EVERY_BYTES
        try:
            with partial.open(mode) as handle:
                for chunk in iter(lambda: response.read(CHUNK_SIZE), b""):
                    handle.write(chunk)
                    written += len(chunk)
                    if written >= next_report:
                        logger.info(
                            "%s: %.0f%%",
                            spec.filename,
                            100.0 * written / spec.size_bytes,
                        )
                        next_report += PROGRESS_EVERY_BYTES
        finally:
            response.close()
    size = partial.stat().st_size
    if size != spec.size_bytes:
        raise OSError(
            f"Size mismatch for {spec.filename}: {size} != {spec.size_bytes}; "
            "re-run to resume."
        )
    checksum = file_md5(partial)
    if spec.md5 is None:
        logger.info("MD5 of %s (not in registry): %s", spec.filename, checksum)
    elif checksum != spec.md5:
        partial.unlink()
        raise OSError(f"MD5 mismatch for {spec.filename}: {checksum} != {spec.md5}")
    partial.replace(destination)
    logger.info("Saved %s", destination)
    return destination


def download_dataset(key: str, root: Path | None = None) -> Path:
    """Download a registered dataset into the cache directory if needed.

    Parameters
    ----------
    key
        Registry key.
    root
        Cache directory; defaults to :func:`data_dir`.

    Returns
    -------
    pathlib.Path
        Local path of the verified file.
    """
    spec = get_dataset_spec(key)
    return download_file(spec, dataset_path(key, root))


def extracted_path(key: str, root: Path | None = None) -> Path:
    """Return the local path of a dataset's ``.h5ad`` file.

    Parameters
    ----------
    key
        Registry key.
    root
        Cache directory; defaults to :func:`data_dir`.

    Returns
    -------
    pathlib.Path
        :func:`dataset_path` for plain files; for zip archives the member's
        file name next to the archive.
    """
    spec = get_dataset_spec(key)
    if spec.archive_member is None:
        return dataset_path(key, root)
    return (root or data_dir()) / Path(spec.archive_member).name


def extract_member(key: str, root: Path | None = None) -> Path:
    """Extract the ``.h5ad`` member of a zipped dataset if not done yet.

    The member is streamed to ``<name>.part`` and renamed when complete, so an
    interrupted extraction is redone rather than read half-written.

    Parameters
    ----------
    key
        Registry key of a dataset with ``archive_member`` set.
    root
        Cache directory; defaults to :func:`data_dir`.

    Returns
    -------
    pathlib.Path
        Path of the extracted file (:func:`extracted_path`).

    Raises
    ------
    ValueError
        If the dataset is not an archive.
    """
    spec = get_dataset_spec(key)
    if spec.archive_member is None:
        raise ValueError(f"Dataset {key!r} is not a zip archive")
    target = extracted_path(key, root)
    if target.is_file():
        return target
    archive = dataset_path(key, root)
    partial = target.with_name(target.name + ".part")
    logger.info("Extracting %s from %s", spec.archive_member, archive)
    with (
        zipfile.ZipFile(archive) as bundle,
        bundle.open(spec.archive_member) as source,
        partial.open("wb") as handle,
    ):
        shutil.copyfileobj(source, handle, CHUNK_SIZE)
    partial.replace(target)
    return target
