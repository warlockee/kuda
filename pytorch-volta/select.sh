#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source paths.sh
case "${1-}" in
    reference) version=2.15.0+ku129.volta ;;
    hybrid) version=2.15.0+ku129.volta.kv135 ;;
    *) printf '%s\n' 'Usage: bash select.sh reference|hybrid' >&2; exit 1 ;;
esac
wheels=("$P/wheels/torch-$version"-cp312-cp312-*.whl)
if [[ "${#wheels[@]}" != 1 || ! -f "${wheels[0]}" ]]; then
    printf 'Exactly one local wheel for %s is required.\n' "$version" >&2
    exit 1
fi
if test -f "$P/wheels/SHA256SUMS"; then
   ( cd "$P/wheels"; sha256sum -c SHA256SUMS )
fi
python -m pip install --no-index --no-deps --force-reinstall "${wheels[0]}"
python -m pip check
python -c 'import torch, sys; print(torch.__version__, torch.version.git_version); assert str(torch.__version__)==sys.argv[1]' "$version"

