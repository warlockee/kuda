#!/usr/bin/env bash
# Intended for a clean, matching WSL installation. Logs stay in the recipe directory.
set -euo pipefail
cd "$(dirname "$0")"
bash bootstrap.sh 2>&1 |tee bootstrap.log
source paths.sh
bash runbuild.sh 2>&1 |tee reference-build.log
python -u kv_aten.py 2>&1 |tee kernels.log
python audit.py
python driver_check.py |tee driver-activation.log
python verify_raw.py |tee raw.log
bash select.sh reference
bash run-checks.sh reference
bash runhybrid.sh 2>&1 |tee hybrid-build.log
( cd "$P/wheels"; sha256sum torch-*.whl > SHA256SUMS )
bash select.sh hybrid
bash run-checks.sh hybrid

