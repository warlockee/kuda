#!/usr/bin/env bash
# Run one local GGUF, one GPU and the exact same input for all backends.
set -euo pipefail
if [[ $# -ne 5 ]]; then
    echo "Usage: bash run_language.sh MODEL.gguf tokenizer.json /path/to/llama-runner /path/to/llama-bench output_dir" >&2
    exit 2
fi
model=$1
tokenizer=$2
runner=$3
bench=$4
dest=$5
name=$(basename "$model" .gguf)
src=$(dirname "$(realpath "$0")")
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
mkdir -p "$dest"/{runs,reverse,quality,logs}
base="$dest/runs/$name"
log="$dest/logs/$name"
quality="$dest/quality/$name"
python "$src/fixture.py" "$tokenizer" "$dest/$name.ids" >"$dest/$name.fixture.sha256"
"$bench" -m "$model" -p 128 -n 64 -t 12 -r 7 -ngl 99 -fa 1 -o json -oe md \
    >"$base-standard.json" 2>"$log-standard.log"
"$runner" "$model" "$dest/$name.ids" 128 9 3 >"$base-llama.jsonl" 2>"$log-llama.log"
# Repeat the two headline engines in reverse order, each process with its
# own model load, graph captures and warmups. Do not time any quality dumps.
python "$src/language.py" "$model" "$dest/$name.ids" >"$base-kuda.jsonl" 2>"$log-kuda.log"
reverse="$dest/reverse/$name"
python "$src/language.py" "$model" "$dest/$name.ids" >"$reverse-kuda.jsonl" 2>"$log-reverse-kuda.log"
"$runner" "$model" "$dest/$name.ids" 128 9 3 >"$reverse-llama.jsonl" 2>"$log-reverse-llama.log"
for backend in dynamic unfused; do
    opts=()
    case "$backend" in
        dynamic) opts=(--dynamic-prompt) ;;
        unfused) opts=(--backend unfused) ;;
    esac
    python "$src/language.py" "$model" "$dest/$name.ids" "${opts[@]}" \
        >"$base-$backend.jsonl" 2>"$log-$backend.log"
done
"$runner" "$model" "$dest/$name.ids" 128 1 0 "$quality-pairs.jsonl" \
    >"$log-score-out.log" 2>"$log-score.log"
python "$src/quality.py" "$model" "$dest/$name.ids" "$quality-pairs.jsonl" >"$quality.json"
python "$src/report.py" "$dest/runs" --reverse "$dest/reverse"
