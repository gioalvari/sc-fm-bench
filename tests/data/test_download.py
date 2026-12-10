"""Tests for the dataset registry and resume-safe downloader."""

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path
from typing import BinaryIO

import pytest

from sc_fm_bench.data import download as dl
from sc_fm_bench.data.registry import DATASETS, DatasetSpec, get_dataset_spec

PAYLOAD = b"0123456789" * 50


class FakeResponse(io.BytesIO):
    """In-memory HTTP response with a status code."""

    def __init__(self, data: bytes, status: int) -> None:
        """Store ``data`` and ``status``."""
        super().__init__(data)
        self.status = status


def make_spec(md5: str | None = None) -> DatasetSpec:
    """Return a spec describing :data:`PAYLOAD`."""
    return DatasetSpec(
        key="fake",
        filename="fake.h5ad",
        size_bytes=len(PAYLOAD),
        md5=md5,
        description="fake",
    )


def fake_opener(requests: list[urllib.request.Request]) -> dl.Opener:
    """Return an opener honouring Range headers and recording requests."""

    def opener(request: urllib.request.Request) -> BinaryIO:
        requests.append(request)
        header = request.get_header("Range")
        if header:
            start = int(header.removeprefix("bytes=").rstrip("-"))
            return FakeResponse(PAYLOAD[start:], 206)
        return FakeResponse(PAYLOAD, 200)

    return opener


def test_registry_urls_and_lookup() -> None:
    """Registry entries build Zenodo URLs and unknown keys raise."""
    spec = get_dataset_spec("norman2019")
    assert spec.url == (
        "https://zenodo.org/api/records/13350497/files/"
        "NormanWeissman2019_filtered.h5ad/content"
    )
    assert DATASETS["replogle2022_k562_essential"].md5 is None
    with pytest.raises(KeyError, match="Unknown dataset"):
        get_dataset_spec("nope")


def test_data_dir_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The cache directory follows SCFMBENCH_DATA_DIR."""
    monkeypatch.setenv(dl.DATA_DIR_ENV, str(tmp_path))
    assert dl.data_dir() == tmp_path
    assert dl.dataset_path("norman2019").parent == tmp_path
    monkeypatch.delenv(dl.DATA_DIR_ENV)
    assert dl.data_dir() == dl.DEFAULT_DATA_DIR


def test_download_verifies_and_skips_existing(tmp_path: Path) -> None:
    """A fresh download is verified; a second call does not hit the network."""
    spec = make_spec(hashlib.md5(PAYLOAD).hexdigest())
    requests: list[urllib.request.Request] = []
    target = tmp_path / spec.filename
    dl.download_file(spec, target, fake_opener(requests))
    assert target.read_bytes() == PAYLOAD
    dl.download_file(spec, target, fake_opener(requests))
    assert len(requests) == 1


def test_download_resumes_partial_file(tmp_path: Path) -> None:
    """An existing .part file is resumed with a Range request."""
    spec = make_spec()
    target = tmp_path / spec.filename
    partial = target.with_name(target.name + ".part")
    partial.write_bytes(PAYLOAD[:123])
    requests: list[urllib.request.Request] = []
    dl.download_file(spec, target, fake_opener(requests))
    assert requests[0].get_header("Range") == "bytes=123-"
    assert target.read_bytes() == PAYLOAD
    assert not partial.exists()


def test_download_restarts_when_server_ignores_range(tmp_path: Path) -> None:
    """A 200 response to a Range request overwrites the partial file."""
    spec = make_spec()
    target = tmp_path / spec.filename
    target.with_name(target.name + ".part").write_bytes(b"garbage")

    def opener(request: urllib.request.Request) -> BinaryIO:
        return FakeResponse(PAYLOAD, 200)

    dl.download_file(spec, target, opener)
    assert target.read_bytes() == PAYLOAD


def test_download_rejects_bad_checksum_and_size(tmp_path: Path) -> None:
    """MD5 and size mismatches raise and never produce the final file."""
    target = tmp_path / "fake.h5ad"
    with pytest.raises(OSError, match="MD5 mismatch"):
        dl.download_file(make_spec("0" * 32), target, fake_opener([]))
    assert not target.exists()
    short = DatasetSpec("fake", "fake.h5ad", len(PAYLOAD) + 5, None, "fake")
    with pytest.raises(OSError, match="Size mismatch"):
        dl.download_file(short, target, fake_opener([]))


def test_oversized_partial_is_discarded(tmp_path: Path) -> None:
    """A partial file larger than expected is deleted and re-downloaded."""
    spec = make_spec()
    target = tmp_path / spec.filename
    target.with_name(target.name + ".part").write_bytes(PAYLOAD + b"extra")
    dl.download_file(spec, target, fake_opener([]))
    assert target.read_bytes() == PAYLOAD


def test_is_valid_checks_size_and_md5(tmp_path: Path) -> None:
    """is_valid requires matching size and, when known, MD5."""
    path = tmp_path / "f"
    path.write_bytes(PAYLOAD)
    assert dl.is_valid(path, make_spec(hashlib.md5(PAYLOAD).hexdigest()))
    assert not dl.is_valid(path, make_spec("0" * 32))
    assert not dl.is_valid(tmp_path / "missing", make_spec())


@pytest.mark.network
def test_zenodo_record_is_reachable() -> None:
    """The registered Norman URL answers a ranged request (network only)."""
    request = urllib.request.Request(get_dataset_spec("norman2019").url)
    request.add_header("Range", "bytes=0-15")
    with urllib.request.urlopen(request, timeout=30) as response:
        assert len(response.read()) == 16


def test_scfoundation_norman_is_a_zip_on_figshare() -> None:
    """The paper's Norman copy is a figshare zip with one h5ad member."""
    spec = get_dataset_spec("norman2019_scfoundation")
    assert spec.url == "https://ndownloader.figshare.com/files/44477939"
    assert spec.archive_member is not None
    assert spec.archive_member.endswith(".h5ad")


def test_extract_member(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Zip members are extracted once next to the archive."""
    spec = DatasetSpec(
        key="zipped",
        filename="bundle.zip",
        size_bytes=0,
        md5=None,
        description="zipped",
        archive_member="inner/dir/data.h5ad",
    )
    monkeypatch.setitem(DATASETS, "zipped", spec)
    with zipfile.ZipFile(tmp_path / "bundle.zip", "w") as bundle:
        bundle.writestr("inner/dir/data.h5ad", PAYLOAD)
    target = dl.extract_member("zipped", tmp_path)
    assert target == tmp_path / "data.h5ad" == dl.extracted_path("zipped", tmp_path)
    assert target.read_bytes() == PAYLOAD
    (tmp_path / "bundle.zip").unlink()
    assert dl.extract_member("zipped", tmp_path) == target
    assert dl.extracted_path("norman2019", tmp_path) == dl.dataset_path(
        "norman2019", tmp_path
    )
    with pytest.raises(ValueError, match="not a zip"):
        dl.extract_member("norman2019", tmp_path)
