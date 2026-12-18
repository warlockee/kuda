# Seven queries per KV head on TITAN V

[简体中文](VOLTA-GQA7.zh-CN.md) · [Enable the kernel](../docs/serving.md#share-each-kv-read-across-seven-query-heads-on-volta) · [Six raw runs](results/volta-gqa7/)

**Use the opt-in reader for long, reused prompts.** In vLLM 0.19.1 with Qwen2.5-7B-Instruct-AWQ, four simultaneous requests for the same 8,128-token prompt took 699 ms together, down from 1,474 ms with the original KUDA paged reader. Single-request time fell from 494 ms to 443 ms. For 52 tokens, keep the original reader. Total time grew 1.44% at batch one and 4.07% at batch four.

## Measured latency and aggregate throughput

All three paths use KUDA AWQ projections and the same prefill implementation. `prior` uses the original paged reader, `fa3` uses the standard KUDA FA3 cache path and `gqa7` adds the Volta kernel. Seven query heads share one KV head in this model. A thread block loads a slice once and accumulates seven separate softmax states, then a second kernel merges the FP32 partitions.

| Prompt | Batch | Path | First token ms | Total ms | Decode tok/s | Including first tok/s |
|---:|---:|:---|---:|---:|---:|---:|
| 52 | 1 | prior | 25.99 | 343.00 | 97.92 | 93.29 |
| 52 | 1 | fa3 | 41.73 | 357.52 | 98.10 | 89.51 |
| 52 | 1 | gqa7 | 29.52 | 347.96 | 97.39 | 91.97 |
| 52 | 4 | prior | 37.00 | 486.63 | 276.08 | 263.03 |
| 52 | 4 | fa3 | 53.32 | 506.90 | 273.32 | 252.51 |
| 52 | 4 | gqa7 | 54.47 | 506.46 | 274.29 | 252.73 |
| 8128 | 1 | prior | 82.10 | 493.84 | 75.30 | 64.80 |
| 8128 | 1 | fa3 | 81.76 | 508.31 | 72.71 | 62.95 |
| 8128 | 1 | gqa7 | 81.52 | 442.51 | 85.89 | 72.32 |
| 8128 | 4 | prior | 101.85 | 1473.82 | 90.39 | 86.85 |
| 8128 | 4 | fa3 | 102.15 | 1001.09 | 137.94 | 127.86 |
| 8128 | 4 | gqa7 | 100.80 | 698.65 | 207.51 | 183.21 |

At 8,128 tokens, aggregate decode increased **14.06% and 129.58%** over prior for batches one and four. Against standard KUDA FA3, it increased 18.12% and 50.44%. For four requests the ten decode rates spanned 207.32–207.56 tok/s. Each request saw 8,112 cached tokens, leaving 16 to process. The short prompt had 48 cache hits. Dispatch uses table capacity, so an 8,192-slot graph also selects the specialization for the short prompt.

## What was timed

* One TITAN V, PyTorch 2.10.0+cu128, FP16, 16-token pages, up to four requests, 512-token chunks, full decode graphs. The default vLLM AWQ loader rejects this GPU. [The original comparison](FA3.md) covers that check and separate llama.cpp workloads. These three columns compare KUDA paths only.
* Time starts before submitting the first pretokenized request to the in-process engine. The timer stops when all 32 greedy token IDs have arrived for every request. First and last emissions must be synchronized across the batch. Decode rate is `31 × batch / median(seconds after first token)`. The inclusive rate uses all 32 tokens and the median total time. First and total times are separate medians.
* Each of six fresh processes resets the prefix cache per case, primes it with one request, warms twice and measures five rounds. The second pass reverses both process and case order. All 444 responses, including 300 timed responses, matched the expected 32 IDs. The utility verifies cache hits, source digests, dispatch traces, environment and timing consistency. Cooling is outside the measured intervals.
* This tests repeated identical input in one engine. Cold prefill, tokenization, HTTP, mixed requests, different weights and sustained traffic need separate measurements. The FA3 name here denotes KUDA's implementation of an interface. Volta executes its own kernels.

## Reproduce

From a clean checkout run `python -S benchmarks/verify_volta_gqa7.py` to verify the archived records on a CPU, including the published cubin and bridge digests. For new runs, set up the [pinned vLLM environment and AWQ files](../docs/serving.md#replay-the-titan-v-awq-check) and allow the card to cool between processes. Check that no other GPU workload is running.

~~~bash
set -e
export PYTHONPATH="$PWD/src:$PWD"
export CUDA_VISIBLE_DEVICES=0
model=models/Qwen2.5-7B-Instruct-AWQ
python -m kuda.build --compiler nvcc --arch 70 --only attention fa3 quant fa3_gqa7
out=$(mktemp -d)
for run in prior-a fa3-a gqa7-a gqa7-b fa3-b prior-b; do
    opts=()
    if [[ "$run" == *-b ]]; then opts+=(--reverse); fi
    python -m benchmarks.volta_gqa7 "$model" "$out/$run.json" \
        --mode "${run%-*}" "${opts[@]}"
done
python -S benchmarks/verify_volta_gqa7.py "$out"
~~~

The verifier with a directory argument checks that all runs used the same corresponding binaries, allowing a local rebuild. It still requires the same software versions, source hashes, prompt hashes and greedy results. A run that fails a thermal guard produces no valid timing record.
