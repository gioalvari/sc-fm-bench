"""Compute and environment accounting."""

import importlib.metadata
import importlib.util
import platform
import resource
import subprocess
import sys
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from sc_fm_bench.logging import get_logger

logger = get_logger(__name__)

TRACKED_PACKAGES = (
    "sc-fm-bench",
    "anndata",
    "cell-eval",
    "numpy",
    "pandas",
    "pydantic",
    "scipy",
    "torch",
)
GIT_TIMEOUT_SECONDS = 5


SECONDS_PER_HOUR = 3600.0


@dataclass
class Stopwatch:
    """Mutable holder for the wall-clock and CPU duration of a block.

    ``seconds`` is wall-clock time; ``cpu_seconds`` is process CPU time
    (user + system, all threads; see :func:`process_cpu_seconds`).
    """

    seconds: float = 0.0
    cpu_seconds: float = 0.0


def process_cpu_seconds() -> float:
    """Return the CPU time used so far by this process (user + system).

    Same definition as the GEARS runner's ``cpu_hours``
    (``getrusage(RUSAGE_SELF)``): all threads of the process, e.g. BLAS,
    are included; child processes are not.

    Returns
    -------
    float
        ``ru_utime + ru_stime`` in seconds.
    """
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


@contextmanager
def timed() -> Iterator[Stopwatch]:
    """Measure wall-clock and process CPU time of a ``with`` block.

    Yields
    ------
    Stopwatch
        Holder whose ``seconds`` and ``cpu_seconds`` are set when the block
        exits.
    """
    watch = Stopwatch()
    start = time.perf_counter()
    cpu_start = process_cpu_seconds()
    try:
        yield watch
    finally:
        watch.seconds = time.perf_counter() - start
        watch.cpu_seconds = process_cpu_seconds() - cpu_start


def peak_rss_mb() -> float:
    """Return the process-lifetime peak resident set size in MiB.

    ``ru_maxrss`` is reported in bytes on macOS and KiB on Linux.

    Returns
    -------
    float
        Peak RSS of the current process (high-water mark, not per-call).
    """
    peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    divisor = 1024.0**2 if sys.platform == "darwin" else 1024.0
    return peak / divisor


def detect_device() -> str:
    """Describe the compute device.

    Returns
    -------
    str
        ``"cuda:<name>"`` if PyTorch is importable and sees a GPU, else
        ``"cpu"``.
    """
    if importlib.util.find_spec("torch") is None:
        return "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            return f"cuda:{torch.cuda.get_device_name(0)}"
    except Exception as error:  # pragma: no cover - depends on local torch
        logger.warning("torch present but device query failed: %s", error)
    return "cpu"


def package_versions(packages: Sequence[str] = TRACKED_PACKAGES) -> dict[str, str]:
    """Return installed versions of the given distributions.

    Parameters
    ----------
    packages
        Distribution names.

    Returns
    -------
    dict[str, str]
        Name to version, for installed distributions only.
    """
    versions: dict[str, str] = {}
    for name in packages:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def _git(args: Sequence[str], cwd: Path) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_SECONDS,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip()


def git_commit(cwd: Path | None = None) -> str | None:
    """Return the current git commit, suffixed ``-dirty`` if uncommitted changes.

    Parameters
    ----------
    cwd
        Directory inside the repository; defaults to the current directory.

    Returns
    -------
    str or None
        Commit hash, or ``None`` outside a git checkout.
    """
    directory = cwd or Path.cwd()
    commit = _git(["rev-parse", "HEAD"], directory)
    if not commit:
        return None
    status = _git(["status", "--porcelain", "--untracked-files=no"], directory)
    return f"{commit}-dirty" if status else commit


def environment_info() -> dict[str, str | None]:
    """Collect python version, platform and git commit.

    Returns
    -------
    dict
        Keys ``python_version``, ``platform`` and ``git_commit``.
    """
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "git_commit": git_commit(),
    }
