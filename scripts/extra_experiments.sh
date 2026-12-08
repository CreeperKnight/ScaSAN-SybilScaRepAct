#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec "${PYTHON_BIN:-python}" -m scasan.extra.cli "$@"
