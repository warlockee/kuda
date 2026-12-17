#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source paths.sh
mkdir -p "$P/tests"
install -m644 env.sh "$P/env.sh"
install -m755 titan-python "$P/bin/titan-python"
install -m644 smoke.py verify.py activations.py extended.py ddp.py verify_raw.py bench.py "$P/tests/"

install -m644 shell.rc paths.sh select.sh "$P/"
mkdir -p "$P/example"
install -m644 example/extension.py example/rmsnorm.cu "$P/example/"
