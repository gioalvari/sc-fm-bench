.PHONY: install check test full figures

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

figures:
	UV_NO_CONFIG=1 UV_NATIVE_TLS=1 uv run --with matplotlib python scripts/make_figures.py
