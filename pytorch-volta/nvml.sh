#!/usr/bin/env bash
set -euo pipefail
: "${P:?source paths.sh first}"
nvml=cuda_nvml_dev-linux-x86_64-12.9.79-archive
sha=1ad0866dbfff6a9e2661f5348e4ca4c2a4e40882b90014ab127f2734856ecccb
if ! test -s "$nvml.tar.xz"; then
  curl -fSL --retry 4 "https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvml_dev/linux-x86_64/$nvml.tar.xz" -o "$nvml.tar.xz.part"
  mv "$nvml.tar.xz.part" "$nvml.tar.xz"
fi
echo "$sha  $nvml.tar.xz" | sha256sum -c -
tar -xf "$nvml.tar.xz" "$nvml/include/nvml.h" "$nvml/LICENSE"
target="$P/cuda/include/nvml.h"
if test -e "$target"; then
  cmp "$nvml/include/nvml.h" "$target"
else
  install -m 644 "$nvml/include/nvml.h" "$target"
fi
install -Dm 644 "$nvml/LICENSE" "$P/deps/licenses/nvml/LICENSE"
grep -m1 nvmlDeviceGetGpuFabricInfoV "$target"
