# Radeon RX 7600 XT development node

[简体中文](rocm.zh-CN.md) · [Saved runs](../benchmarks/results/rocm-gfx1102/) · [CPU verifier](../benchmarks/verify_rocm.py)

The standalone KUDA decoder ran Qwen3-8B Q4_K_M and Q6_K on an RX 7600 XT. Each precision matched the corresponding TITAN V KUDA output IDs on all 16 bilingual prompts. This establishes a useful cross-vendor regression test. The two sets of identical outputs met the task rubric on 10/16 and 12/16 prompts respectively. Exact reproduction includes model errors.

## Try it

Use Linux with an active ROCm environment, `amdclang++`, `libamdhip64.so`, ROCm PyTorch and one visible `gfx1102` wave32 GPU. The tested machine used Windows 11, WSL2, Ubuntu 24.04, Python 3.12, ROCm 10.2.0 and PyTorch 2.15.0+rocm10.2.0. It reported 16,344 MiB VRAM. PyTorch logged a topology adjustment under WSL. We do not use its CU count to predict throughput. This is a measurement on one board. Check the [AMD WSL platform matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/wsl/wsl_compatibility.html) separately when selecting a supported deployment.

The core test needs only PyTorch. The extended test and decoder also need NumPy and gguf-py 0.19.0. The text example needs tokenizers 0.22.2. In a dedicated environment already providing ROCm PyTorch, `python -m pip install -e '.[gguf,models]'` installs the optional model dependencies. An existing checkout can also use `PYTHONPATH`. Keep the CUDA and ROCm environments separate. Do not spoof GFX versions. Use a private, trusted cache.

~~~bash
# In a ROCm shell at the checkout root
export PYTHONPATH="$PWD/src:$PWD"
export KUDA_ROCM_CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/kuda-rocm"
python -m kuda.rocm build
python -m kuda.rocm check
python -m kuda.rocm check --gguf
~~~

The check runs on a non-default stream. It compares packed weights, gathering, projections, SwiGLU and its gradients, residual RMSNorm, rotary encoding, KV writes and grouped decode against CPU references. It poisons future slots and exercises non-aligned tiles. With `--gguf`, gguf-py independently expands six on-disk formats. A failing comparison raises and exits nonzero.

Use [the same weights and tokenizer as the CUDA tests](../examples/fetch_inputs.py) from `qwen3q4`, `qwen3q6` and `qwen3tokenizer`. The model uses [Qwen/Qwen3-8B-GGUF revision 7c41481f](https://huggingface.co/Qwen/Qwen3-8B-GGUF/tree/7c41481f57cb95916b40956ab2f0b139b296d974). The acceptance utility hashes each file before loading. It consumes pretokenized prompts, so only the free-text example uses the tokenizer.

~~~bash
root=/path/to/inputs/models
model="$root/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf"
python -m kuda.generate "$model" --tokenizer "$root/Qwen3-8B/tokenizer.json" \
    --prompt 'What is the capital of Canada? Answer with just the city.' --max-new-tokens 16
out=$(mktemp -d)
python -m benchmarks.rocm_qwen "$model" "$out/answers.json" --mode answers
python -m benchmarks.rocm_qwen "$model" "$out/graph.json" --mode graph
~~~

## How it runs

* [PyTorch HIP semantics](https://docs.pytorch.org/docs/main/notes/hip.html) retain the `torch.cuda` interface. KUDA selects HIP only for a ROCm PyTorch build. Its module loader checks the device and SHA-256 digests and launches on the current PyTorch stream. No compiler runs during inference.
* The [offline builder](../src/kuda/_hip.py) adapts private copies of the common packing, projection, fusion and cache sources. [HIP synchronization intrinsics](https://rocm.docs.amd.com/projects/HIP/en/latest/reference/cpp_language_extensions.html) take a 64-bit lane mask. Reductions here use the low 32 lanes. Wider wavefronts are rejected. The CUDA files and cubin cache stay separate.
* Up to four rows use fused GEMV. Larger projections unpack directly into on-chip storage. [KUDA's RDNA 3 prefill kernel](../src/kuda/csrc/rocm/prefill.hip) uses FP16 operands, FP32 accumulation and [AMD wave matrix instructions](https://gpuopen.com/learn/wmma_on_rdna3/). It never expands the whole model into dense FP16. The causal cache reader processes 128 prompt tokens per chunk by default. Choose 1 to 256 with `prefill_chunk_size`.
* These measurements cover the standalone decoder. [Radeon serving](rocm-serving.md) has separate vLLM, native BF16, FA3 and HTTP tests. We have not qualified other Radeon targets or mixed-vendor model splitting. The CUDA runner and `kuda.doctor` remain CUDA-specific.

## 128 prompt tokens and 64 fixed decode steps

**Q4 had faster first-token latency in the installed llama.cpp build. KUDA decoded faster. On Q6 KUDA led on both measures.** These comparisons apply to the measured builds on this card. The llama.cpp 1.2.0 library had HIP graphs and FlashAttention disabled. KUDA used decode graph replay. This is a deployment comparison with unequal optimization settings.

| Qwen3-8B | Path | First ms | Decode tok/s | Total ms | Top-1 vs llama.cpp |
|---|---|---:|---:|---:|---:|
| Q4_K_M | block4 | 992.34 | 47.55 | 2,338.17 | 64/65 |
| Q4_K_M | wmma | 139.72 | 47.54 | 1,486.12 | 64/65 |
| Q4_K_M | graph | 138.83 | 47.50 | 1,487.21 | 64/65 |
| Q4_K_M | llama.cpp | 112.28 | 45.02 | 1,533.79 | 65/65 |
| Q6_K | block4 | 986.60 | 39.24 | 2,618.22 | 65/65 |
| Q6_K | wmma | 130.48 | 39.26 | 1,760.74 | 65/65 |
| Q6_K | graph | 129.40 | 39.25 | 1,759.91 | 65/65 |
| Q6_K | llama.cpp | 155.72 | 36.40 | 1,914.27 | 65/65 |

* `block4` is KUDA with four-token prompt chunks, `wmma` uses 128-token chunks and `graph` also captures prompt execution. All use the same KUDA HIP decode path. The first two isolate the change from repeated narrow projections to a larger prompt tile with matrix instructions. First-token time fell by 85.92% on Q4 and 86.78% on Q6. There was little additional benefit from capturing prompt execution here.
* Compared with the installed llama.cpp runner, KUDA with both graphs increased Q4 and Q6 decode rates by 5.49% and 7.82%. Total time fell by 3.04% and 8.06%. Q4 time to first token increased by 26.55 ms. These are hot runs. The first graph requests including capture took 726–810 ms to the first token on Q4 and 733–791 ms on Q6, after weights were loaded. One-off requests can favor different choices.
* Each row pools five timed requests from each of two fresh processes. We reversed the process order on pass two. Each process warmed twice. Medians for the first token, remaining 64 steps and total time are independent. Rate is 64 divided by median decode seconds. No prefix reuse. Batch one, 256 FP16 cache slots, identical [input IDs](../benchmarks/results/titan-v/fixtures/qwen-128.ids), greedy top-1 returned to the host at each step. These are teacher-forced measurements. Both engines consume the same continuation, even after a different top-1 choice.
* At zero-based position 57, Q4 KUDA selected ID 198 and llama.cpp selected ID 374. An [untimed score pass](../benchmarks/results/rocm-gfx1102/q4-margin.json) matched the timed winners and found the same five candidates. The first two logits differed by 0.0625 in KUDA and about 0.0088 in llama.cpp. Q6 agreed at all 65 positions.
* During the answer tests the PyTorch allocator peaked at 4,857 MiB for Q4 and 6,486 MiB for Q6. Driver overhead is outside this number. AMD SMI snapshots before and after each process were unthrottled. These snapshots cannot establish sustained temperature, power or stability. A separate rocprofv3 run recorded 131 dispatches across [85 KUDA kernel names](../benchmarks/results/rocm-gfx1102/trace.json) during the 107 operator comparisons.

## Reproduce

Run `python -S benchmarks/verify_rocm.py` from the repository root for a CPU-only replay. It checks the source fingerprint, fixture, recorded images, telemetry, answers and timing rows, then recomputes all eight medians. It does not discover or certify hardware.

To collect fresh results, use the previous shell environment. Keep only the target GPU visible as ROCm0. Set `root` as above and use a local llama.cpp 1.2.0 HIP shared build for gfx1102. The installed build reported an unknown Git revision, so the records pin the executable and linked libraries by SHA-256. The runner uses four CPU threads, full offload (37/37), FP16 KV and the backend greedy sampler. The code below creates the two configuration changes in a private copy. Set `OMP_NUM_THREADS=2` and `OPENBLAS_NUM_THREADS=1` for the Python runs. The optional `--smi` switch expects temperature and power records from AMD SMI. Use it for a full archive. The model checks run independently of the measured requests.

~~~bash
set -eo pipefail
LLAMA=/path/to/llama.cpp-1.2.0
lib="$LLAMA/build-radeon/bin"
work=$(mktemp -d)
out="$work/results"
mkdir "$out"
sed 's/cp.n_threads_batch = 12;/cp.n_threads_batch = 4;/;s/LLAMA_FLASH_ATTN_TYPE_ENABLED/LLAMA_FLASH_ATTN_TYPE_DISABLED/' \
    benchmarks/llama_runner.cpp > "$work/llama-hip.cpp"
g++ -O3 -std=c++17 -I"$LLAMA/include" -I"$LLAMA/ggml/include" "$work/llama-hip.cpp" \
    -L"$lib" -Wl,-rpath,"$lib" -lllama -o "$work/llama-hip"
python -m kuda.rocm check --gguf --output "$out/check.json"
small=/path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf
python -m benchmarks.rocm_qwen "$small" "$out/small-answers.json" --mode answers --smi
for tag in q6 q4; do
    quant=Q4_K_M
    if [[ "$tag" == q6 ]]; then quant=Q6_K; fi
    model="$root/Qwen3-8B-GGUF/Qwen3-8B-$quant.gguf"
    python -m benchmarks.rocm_qwen "$model" "$out/$tag-answers.json" --mode answers --smi
done
for tag in q4 q6; do
    quant=Q4_K_M
    if [[ "$tag" == q6 ]]; then quant=Q6_K; fi
    model="$root/Qwen3-8B-GGUF/Qwen3-8B-$quant.gguf"
    for run in llama-a graph-a wmma-a block4-a block4-b wmma-b graph-b llama-b; do
        mode=${run%-*}
        opts=()
        if [[ "$mode" == llama ]]; then opts+=(--runner "$work/llama-hip"); fi
        python -m benchmarks.rocm_qwen "$model" "$out/$tag-$run.json" \
            --mode "$mode" --smi "${opts[@]}"
    done
done
python -S benchmarks/verify_rocm.py "$out"
~~~

To inspect any Q4 top-1 disagreement, run the following after the measured passes. The score pass copies logits to the CPU and is excluded from timings. When profiling is available, collect the counters in a fresh process. The trace reducer retains only recognized names and dispatch counts.

~~~bash
q4="$root/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf"
python -m benchmarks.rocm_margin "$q4" "$work/llama-hip" "$out" --tag q4
rocprofv3 --kernel-trace -f csv -d "$work/trace" -- \
    python -m kuda.rocm check --gguf --output "$work/profiled-check.json"
python -S -m benchmarks.rocm_trace "$work"/trace/*/*kernel_trace.csv \
    "$work/profiled-check.json" "$out/trace.json"
python -S benchmarks/verify_rocm.py "$out"
~~~
