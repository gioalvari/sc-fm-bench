"""Package the result folders cited in the write-up into a release tarball.

Reads ``docs/figures/runs.json`` (key ``runs``: every run directory cited in
``docs/RESULTS.md`` and the README, relative to the results root) and writes
``dist/sc-fm-bench-results-v<version>.tar.gz`` with, per run, only the files
``scfmbench report``, ``scfmbench compare`` and ``scripts/make_figures.py``
read: result JSONs and per-perturbation parquet files. cell-eval output
folders (``*_cell_eval``) are left out; their summary values are already in
the result JSONs. The manifest is included, so after extracting::

    tar -xzf sc-fm-bench-results-v0.2.0.tar.gz
    make figures RESULTS_ROOT=sc-fm-bench-results-v0.2.0/results

rebuilds the figures. Run with ``make results-tarball``.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import tarfile
from collections.abc import Sequence
from pathlib import Path

DEFAULT_MANIFEST = Path("docs/figures/runs.json")
DEFAULT_RESULTS_ROOT = Path("results")
DEFAULT_DIST = Path("dist")
SUFFIXES = (".json", ".parquet")
README = """sc-fm-bench result files, version {version}

Result JSONs and per-perturbation parquet files of the runs cited in
docs/RESULTS.md of https://github.com/gioalvari/sc-fm-bench
(runs.json lists them). cell-eval output folders are not included.

Rebuild the tables and figures from a checkout of the repository:

    uv run scfmbench report <this folder>/results/norman2019/<run> ...
    make figures RESULTS_ROOT=<this folder>/results
"""


def run_files(run_dir: Path) -> list[Path]:
    """List the files of one run that go into the tarball.

    Parameters
    ----------
    run_dir
        Run directory (``<dataset>/<run id>``).

    Returns
    -------
    list[pathlib.Path]
        JSON and parquet files, excluding cell-eval folders, sorted.
    """
    return sorted(
        path
        for path in run_dir.rglob("*")
        if path.is_file()
        and path.suffix in SUFFIXES
        and not any(part.endswith("_cell_eval") for part in path.parts)
    )


def _add_bytes(archive: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mode = 0o644
    archive.addfile(info, io.BytesIO(data))


def package(manifest_path: Path, results_root: Path, dist: Path) -> Path:
    """Write the tarball.

    Parameters
    ----------
    manifest_path
        ``runs.json``.
    results_root
        Directory holding the run folders.
    dist
        Output directory.

    Returns
    -------
    pathlib.Path
        The written tarball.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    version = str(manifest["version"])
    top = f"sc-fm-bench-results-v{version}"
    dist.mkdir(parents=True, exist_ok=True)
    out = dist / f"{top}.tar.gz"
    missing = [run for run in manifest["runs"] if not (results_root / run).is_dir()]
    if missing:
        sys.exit(f"Missing run directories under {results_root}: {missing}")
    n_files = 0
    with tarfile.open(out, "w:gz") as archive:
        _add_bytes(
            archive, f"{top}/README.txt", README.format(version=version).encode()
        )
        _add_bytes(archive, f"{top}/runs.json", manifest_path.read_bytes())
        for run in manifest["runs"]:
            run_dir = results_root / run
            for path in run_files(run_dir):
                relative = path.relative_to(results_root).as_posix()
                info = archive.gettarinfo(str(path), f"{top}/results/{relative}")
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                with path.open("rb") as handle:
                    archive.addfile(info, handle)
                n_files += 1
    size_kb = out.stat().st_size / 1024
    print(f"wrote {out} ({n_files} files, {size_kb:.0f} KB)")
    return out


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point.

    Parameters
    ----------
    argv
        Command-line arguments (default: ``sys.argv``).
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--dist", type=Path, default=DEFAULT_DIST)
    args = parser.parse_args(argv)
    package(args.manifest, args.results_root, args.dist)


if __name__ == "__main__":
    main()
