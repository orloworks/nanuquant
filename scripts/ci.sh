#!/bin/sh
# The gate: every check the CI workflow runs, run locally (pre-push hook and release).
set -e
uv run ruff check nanuquant tests experiments
uv run ruff format --check nanuquant tests experiments
uv run mypy nanuquant experiments
uv run pytest -m "not benchmark" --tb=short -q
uv build
