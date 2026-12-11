#!/usr/bin/env bash
# One-command acceptance for coastal_salt:
#   1. built-in seven-check verification (four mandated conservation cases +
#      missing telemetry + 300x900 memory gate + HTTP p99 gate), writes
#      reports/verification_report.json
#   2. benchmark matrix, writes reports/benchmark.json
#   3. full pytest suite (62 tests, incl. the marked-slow 300x900 memory test)
#
# Run from the repository root:  bash scripts/verify.sh
set -euo pipefail
cd "$(dirname "$0")/.."

export PYTHONUNBUFFERED=1
# The package pins single-threaded BLAS itself on import; these exports make
# the intent explicit for any child process.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

echo "== [1/3] coastal_salt.verify (acceptance checks) =="
python3 -m coastal_salt.verify

echo "== [2/3] coastal_salt.benchmark (reports/benchmark.json) =="
python3 -m coastal_salt.benchmark

echo "== [3/3] pytest =="
python3 -m pytest

echo "ALL ACCEPTANCE STEPS COMPLETED"
