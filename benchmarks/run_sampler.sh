#!/usr/bin/env bash
# Compare greedy device-side decisions, requiring actual sampled tokens.
set -euo pipefail
if [[ $# -lt 4 || $# -gt 5 ]]; then
    echo "Usage: bash run_sampler.sh MODEL.gguf tokenizer.json /path/to/llama-runner output_dir [prompt_tokens]" >&2
    exit 2
fi
model=$1
tokenizer=$2
runner=$3
dest=$4
prompt=${5:-128}
if [[ ! $prompt =~ ^[1-9][0-9]{0,3}$ ]] || (( prompt > 4032 )); then
    echo "Choose a prompt size from 1 to 4032" >&2
    exit 2
fi
src=$(dirname "$(realpath "$0")")
name=$(basename "$model" .gguf)
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
mkdir -p "$dest"/{runs,reverse,logs}
fixture="$dest/$name.ids"
python "$src/fixture.py" "$tokenizer" "$fixture" --count "$((prompt+64))" >"$dest/$name.fixture.sha256"
run_backend() {
    local order="$1"
    "$runner" "$model" "$fixture" "$prompt" 9 3 --backend-greedy \
        >"$dest/$order/$name-llama.jsonl" 2>"$dest/logs/$name-$order-llama.log"
}
run_kuda() {
    local order="$1"
    python "$src/language.py" "$model" "$fixture" --prompt "$prompt" \
        >"$dest/$order/$name-kuda.jsonl" 2>"$dest/logs/$name-$order-kuda.log"
}
run_backend runs
run_kuda runs
run_kuda reverse
run_backend reverse
python "$src/report.py" "$dest/runs" --reverse "$dest/reverse"
