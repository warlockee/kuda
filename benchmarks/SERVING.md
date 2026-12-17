# Qwen2.5-7B-Instruct on a TITAN V

[All measurements](results/titan-v/serving/tables.md) · [36 raw sessions](results/titan-v/serving/raw) · [Input hashes](results/titan-v/serving/inputs.json) · [Serving guide](../docs/serving.md) · [中文部署指南](../docs/serving.zh-CN.md)

**The useful choice depends on the engine, checkpoint and request count.** The largest gains came from replacing projection kernels. KUDA also enabled an AWQ configuration rejected by upstream vLLM on sm_70. In two 1Cat workloads keeping the engine's projections was faster for overlapping requests.

| Engine and format | Single, default → full KUDA (tok/s) | Four staggered, default → full KUDA (tok/s) | Four outputs identical? |
| --- | ---: | ---: | --- |
| vLLM 0.19.1 · Q4_K_M | 69.05 → 87.90 | 76.77 → 142.24 | No |
| vLLM 0.19.1 · AWQ | Requires sm_75 → 89.45 | Requires sm_75 → 147.26 | No baseline |
| vLLM 0.19.1 · GPTQ | 86.75 → 89.58 | 138.28 → 147.58 | Yes |
| 1Cat 1.6.1 · Q4_K_M | 82.98 → 87.88 | 155.13 → 132.60 | No |
| 1Cat 1.6.1 · AWQ | 86.28 → 89.70 | 172.52 → 139.25 | Yes |
| 1Cat 1.6.1 · GPTQ | 26.34 → 89.81 | 57.36 → 139.07 | Yes |

Here “full KUDA” means KUDA attention plus KUDA projections inside the same vLLM engine. Time includes scheduling and first-token latency. The separate [attention-only rows](results/titan-v/serving/tables.md) isolate the effect of changing the projection path with KUDA attention held fixed. Each throughput is calculated from ten timed batches across two engine processes, run in opposite orders. Two warmups per process and scenario are excluded.

## What the results support

- **GGUF with upstream vLLM.** Changing attention alone yielded 68.52 tok/s for a single request. Enabling KUDA projections raised that to 87.90 and reduced median time to first token from 113.19 to 51.42 ms.
- **GPTQ with 1Cat.** The single-request rates were 26.34 with engine defaults, 26.46 with KUDA attention, and 89.81 with both changes. The corresponding staggered rates were 57.36, 57.49 and 139.07. Output IDs matched across all three routes in both scenarios. The 3.41× single-request improvement applies to this particular 1Cat baseline. Upstream vLLM already reached 86.75 tok/s on the same GPTQ input.
- **1Cat with overlapping Q4 or AWQ requests.** Keep the engine's projections for this workload. With KUDA attention they delivered 161.28 and 173.03 tok/s respectively. Replacing the projections reduced throughput to 132.60 and 139.25. The 0.3% difference between the two fastest AWQ configurations does not establish a winner.
- **AWQ with upstream vLLM.** Its default projection path rejected sm_70 twice per attention configuration. The four capability checks have no latency or throughput values. KUDA’s INT4 projection made this model runnable on the TITAN V.
- **Standalone Q4.** [KUDA and llama.cpp](results/titan-v/serving/direct.json) generated identical 32-token sequences. KUDA took 314.90 ms and llama.cpp 347.38 ms, or 101.62 and 92.12 tok/s including the first token. Decode alone reached 116.66 and 104.23 tok/s. These direct runners bypass the vLLM scheduler. See [longer contexts, speech and vision](README.md) for the separate model suite.
- **One attention layer.** With a populated 8,192-token cache and batch one, automatic partitioning took 125.33 µs on TITAN V versus 1,086.41 µs with a single partition. At 128 tokens the gap was under 1%. The [paged results](results/titan-v/serving/tables.md#one-paged-attention-layer) exclude projections, cache writes and sampling. Applying the layer ratio to model throughput would overstate the benefit.

**Output agreement.** Every single request yielded the same 32 token IDs, including warmups. The four-request schedule produced three different traces. Number lists matched. Short Python completions diverged in the code prefix, including whether to import `datetime`. Compare the output digests before interpreting the fixed-length throughput rows. Neither task scores general language quality. These short runs exclude model loading, tokenization, HTTP and detokenization. They do not measure saturation under an open-ended request stream.

## 中文结论

同一块 TITAN V 上，官方 vLLM 跑 Q4 时，单请求从 69.05 提高到 87.90 tok/s，首 token 中位延迟从 112.17 降到 51.42 ms。官方 AWQ 默认要求 sm_75，换用 KUDA 的 INT4 投影后可在 sm_70 上执行。1Cat 的 GPTQ 收益主要来自投影，单请求达到原来的 3.41 倍。官方 vLLM 的 GPTQ 基线本身就很快，不能套用该倍数。

四路交错时，1Cat 的 Q4 和 AWQ 建议保留引擎投影。全部替换会让这两组吞吐分别下降约 14.5% 和 19.3%。单请求各路径的 32 个输出 token 一致。四路测试出现三种输出，差别集中在代码补全，数字列表一致。独立运行 Q4 时，KUDA 与 llama.cpp 分别为 101.62 和 92.12 tok/s，均计入首 token。请结合[逐项表格](results/titan-v/serving/tables.md)中的输出摘要、首 token 延迟和实际并发选择配置。

## Verify the published results

```bash
python benchmarks/verify_serving.py --audit benchmarks/results/titan-v/serving/raw
python benchmarks/verify_serving.py
python benchmarks/serving_tables.py
```

These checks use the Python standard library. They validate route selection, rejection reasons, prompt IDs, timing bounds, overlapping requests, GPU samples and token agreement. The two scripts recompute the checked-in summary and tables. The 32 successful sessions reached a sampled peak of 76 °C with zero sampled thermal slowdown flags. The GPU telemetry is sampled between runs and does not measure energy per token.

## Collect a fresh series

Prepare `RUN` and the input file as shown [below](#reproduce-the-standalone-and-paged-comparisons). Use the [engine setup](../docs/serving.md) with two isolated environments. The protocol targets a TITAN V, vLLM 0.19.1 and 1Cat-vLLM 1.6.1+cu128. Each environment needs a compatible installed KUDA package. Use the same normalized GGUF and tokenizer on every GGUF route. Point AWQ and GPTQ to local Qwen2.5-7B-Instruct checkpoints matching the pinned formats.

```bash
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
taskset -c 0-3 python benchmarks/collect_serving.py \
  --official /path/to/official/bin/python --cat /path/to/1cat/bin/python \
  --q4 "$RUN/7b-q4.gguf" --tokenizer "$HF" \
  --awq "$AWQ" \
  --gptq "$GPTQ" "$RUN/raw"
python benchmarks/verify_serving.py --audit "$RUN/raw"
```

Run one session at a time without competing GPU or compiler loads. The plan has 36 entries. Each engine runs GGUF, AWQ and GPTQ with default kernels, KUDA attention, and KUDA attention plus projections. Two passes reverse the order. Keep unsupported routes visible. A failed launch provides no timing value.

Each successful process keeps the weights resident. It records two warm-ups and five timed repetitions per case. A single request generates 32 tokens. Four staggered requests generate 32, 10, 20 and 16 tokens, arriving at scheduler steps 0, 4, 8 and 16. Timing includes host scheduling. The verifier checks routes, config, thermal samples, token counts, prompt IDs and timing bounds.

Use a fresh directory on a filesystem supporting hard links and directory synchronization. Each record is written to a private file, flushed and linked into place without overwriting a previous result. Keep incomplete runs separate. An unexpected stop can leave a hidden temporary file. Confirm a complete fresh series before drawing performance conclusions. A successful audit covers scheduled engine records only. The full summary also requires standalone and paged measurements. See [the verification code](verify_serving.py) for all required fields.

## Reproduce the standalone and paged comparisons

The serving runs used the [frozen KUDA build](https://github.com/warlockee/kuda/tree/e7e2c4aa10695317d9c29a8679e3677f7b7617de) with NVCC images, PyTorch 2.10.0+cu128 for both vLLM engines and a separate KUDA PyTorch 2.15.0 environment for the direct runs. We used a TITAN V as GPU 0 and an RTX 2080 as GPU 1 in PCI bus order. The two vLLM processes used four host CPU cores, with two OpenMP threads. They ran sequentially. For 1Cat's host-side Triton compilation, install the development headers for the selected Python version.

Build the pinned [llama.cpp runner](README.md#reproduction). Use the original Qwen2.5-7B-Instruct Q4_K_M from the [manifest](results/titan-v/manifest.json) and the matching HF tokenizer. The normalization step removed only singleton dimensions from 339 tensor shapes. The original and normalized tensor payloads have identical SHA-256 hashes. The GPTQ tokenizer serialization differs from AWQ. Comparing the entire parsed tokenizer JSON yields the same digest. The engines receive pretokenized prompts.

Create a fresh run directory. The optional input check reads all the local weight files. Its default record is [inputs.json](results/titan-v/serving/inputs.json). To record a different experiment, select a new path with `--record "$RUN/inputs.json" --write`.

```bash
export RUN=/path/to/new-run
export HF=/models/Qwen2.5-7B-Instruct
export AWQ=/models/Qwen2.5-7B-Instruct-AWQ
export GPTQ=/models/Qwen2.5-7B-Instruct-GPTQ-Int4
export SOURCE=/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf
export CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p "$RUN"
python -m kuda.normalize_gguf "$SOURCE" "$RUN/7b-q4.gguf"
python benchmarks/serving_inputs.py --original "$SOURCE" --q4 "$RUN/7b-q4.gguf" \
  --tokenizer "$HF" --awq "$AWQ" --gptq "$GPTQ"
```

Use `"$RUN/raw"` for the 36 sessions above, with `"$RUN/7b-q4.gguf"` as the normalized GGUF. The [direct runner](free_run.py) alternates processes in llama.cpp, KUDA, KUDA, llama.cpp order. Run the layer benchmark with the appropriate device indices. Use a clean directory and keep the same inputs for all commands.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
test ! -e "$RUN/direct.json" && CUDA_VISIBLE_DEVICES=0 taskset -c 0-3 \
  python benchmarks/free_run.py "$RUN/7b-q4.gguf" "$HF/tokenizer.json" ./llama-runner \
  --task list --limit 32 --warmup 2 --reps 5 > "$RUN/direct.json"
CUDA_VISIBLE_DEVICES=0 python benchmarks/paged_decode.py "$RUN/paged-70.json"
CUDA_VISIBLE_DEVICES=1 python benchmarks/paged_decode.py "$RUN/paged-75.json"
python benchmarks/verify_serving.py "$RUN" --write
python benchmarks/serving_tables.py "$RUN" --write
```

The summary requires all 36 sessions, both standalone engines and both paged devices. If only one card is available, `--audit "$RUN/raw"` checks the engine matrix independently. Keep the original records separate when changing GPU, software version or input.
