.PHONY: install check test full figures results-tarball

RESULTS_ROOT ?= results

install:
	UV_NO_CONFIG=1 UV_NATIVE_TLS=1 uv sync --extra dev --extra eval

check:
	UV_NO_CONFIG=1 UV_NATIVE_TLS=1 uv run ruff format --check .
	UV_NO_CONFIG=1 UV_NATIVE_TLS=1 uv run ruff check .
	UV_NO_CONFIG=1 UV_NATIVE_TLS=1 uv run mypy src

test:
	UV_NO_CONFIG=1 UV_NATIVE_TLS=1 uv run pytest

full: check
	UV_NO_CONFIG=1 UV_NATIVE_TLS=1 uv run pytest --cov=sc_fm_bench --cov-branch --cov-report=term-missing --cov-fail-under=80

# Rebuild docs/figures from the runs in docs/figures/runs.json; with the
# release tarball: make figures RESULTS_ROOT=sc-fm-bench-results-v0.2.0/results
figures:
	UV_NO_CONFIG=1 UV_NATIVE_TLS=1 uv run --with matplotlib python scripts/make_figures.py --results-root $(RESULTS_ROOT)

# Package the cited result folders (JSON + parquet) into dist/ (git-ignored).
results-tarball:
	UV_NO_CONFIG=1 UV_NATIVE_TLS=1 uv run python scripts/package_results.py --results-root $(RESULTS_ROOT)
