#!/bin/bash
set -euo pipefail

.venv/bin/ruff format --check src tests
.venv/bin/ruff check src tests
.venv/bin/mypy src
.venv/bin/pytest -q "$@"
