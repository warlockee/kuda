#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source paths.sh
source "$P/env.sh"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export PYTHONUNBUFFERED=1
variant="${1:?choose reference or hybrid}"
case "$variant" in
  reference) compare=(--save reference.pt) ;;
  hybrid) compare=(--compare reference.pt) ;;
  *) exit 2 ;;
esac
python audit.py --image "$variant" |tee "image-$variant.log"
python verify.py |tee "verify-$variant.log"
python activations.py "${compare[@]}" |tee "activations-$variant.log"
python extended.py |tee "extended-$variant.log"
if [[ "$(python -c 'import torch;print(torch.cuda.device_count())')" = 2 ]]; then
    timeout -k 10s 150s python ddp.py |tee "ddp-$variant.log"
fi

