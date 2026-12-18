#!/bin/sh
# The gate: every check the CI workflow runs, run locally (pre-push hook and release).
set -e
uv run ruff check nanuquant tests
uv run ruff format --check nanuquant tests
uv run mypy nanuquant
uv run pytest -m "not benchmark" --tb=short -q
uv build
