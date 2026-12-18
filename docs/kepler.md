# Kepler experiments with KUDA

[简体中文](kepler.zh-CN.md) · [Native image checks](../benchmarks/results/targets/kepler.json) · [Kernels](../src/kuda/kepler/kernels.cu)

This backend targets one dense GGUF on one Kepler device. It uses the CUDA Driver API, a prebuilt cubin and FP32 arithmetic. CPU reference tests and offline code inspection have passed. **Kepler hardware execution, speed and model quality remain unverified.** There is no speed comparison to report.

## Choose the target

Check the card in [NVIDIA’s legacy GPU list](https://developer.nvidia.com/cuda/gpus/legacy). [CUDA 12 removed Kepler support](https://docs.nvidia.com/cuda/archive/12.0.0/cuda-toolkit-release-notes/index.html). The main KUDA compiler targets and its PyTorch build are separate. Leave the host driver in place.

| Physical target | Example | [CUDA 10.2](https://docs.nvidia.com/cuda/archive/10.2/cuda-compiler-driver-nvcc/index.html) | [CUDA 11.8](https://docs.nvidia.com/cuda/archive/11.8.0/cuda-compiler-driver-nvcc/index.html) |
| --- | --- | --- | --- |
| sm_30 | Tesla K10 | inspected | unavailable |
| sm_32 | Tegra K1 | inspected, device code only | unavailable |
| sm_35 | Tesla K20, K40 | inspected | inspected |
| sm_37 | Tesla K80 | inspected | inspected |

For sm_32 we compiled the common compute_30 instruction set to PTX, then used `ptxas -arch=sm_32`. The x86-64 10.2 NVRTC package lacks usable compute_32 builtins. We checked the physical ELF flags, seven entry points, argument types in PTX and the FP32 multiply-add and shuffle instructions in the assembled reductions. The host bindings require little-endian 64-bit Linux. ARM host software for Tegra K1 remains outside this test.

A native Linux machine with a compatible NVIDIA driver and a visible Kepler GPU is needed to run kernels. A WSL2 build can generate binaries without a GPU. [NVIDIA’s WSL support matrix](https://docs.nvidia.com/cuda/archive/12.6.0/wsl-user-guide/index.html) excludes Kepler. Installing an old toolkit in WSL cannot supply a missing host driver.

## Build in a private directory

Run these commands from a source checkout on Linux x86-64, with Python 3.10 or newer. For an existing toolkit, set `TK` directly to its root and skip extraction. The extraction helper needs `dpkg-deb`. It checks the [package sizes and SHA-256 values](kepler-packages.json) pinned from NVIDIA’s signed Ubuntu 18.04 index. It never installs packages or drivers. Review the NVIDIA terms before downloading. To work offline use `--from-directory /path/to/debs` in place of `--download`.

```bash
python -m pip install '.[kepler,test]'
TK=$(python toolchain/extract_kepler.py 10.2 .local/kepler102 --download)
export KUDA_KEPLER_CACHE="$HOME/.cache/kuda/kepler"
python -m kuda.kepler.build --toolkit "$TK" --arch 35
python benchmarks/verify_kepler.py
python -m pytest -q tests/test_kepler.py
```

Choose the exact SM. Omit `--arch` to build every Kepler target offered by that toolkit. Build and inference use the same `KUDA_KEPLER_CACHE`. If multiple toolkits share a cache, the latest build for an SM wins. Use only a trusted cache. A hash detects stale or damaged files, it does not authenticate downloaded executables. Inference never invokes NVRTC, downloads weights or recompiles on a cache miss.

The verifier reads the checked-in evidence by default. To reproduce it independently, build both toolkits and compare the result in a separate file. Disassembly requires the matching `nvdisasm`. CPU tests compile the scalar version of the same source with G++ and `_Float16` support, then compare to gguf-py and full-prefix NumPy calculations. A stub exercises argument packing, allocation bounds and cleanup. These checks cannot exercise GPU warp synchronization or driver compatibility.

```bash
TK11=$(python toolchain/extract_kepler.py 11.8 .local/kepler118 --download)
python benchmarks/verify_kepler.py --rebuild "$TK" "$TK11" --record .local/kepler-check.json
diff -u benchmarks/results/targets/kepler.json .local/kepler-check.json
```

## Cross-check the GPU path on newer cards

We reassembled each of the five distinct PTX inputs with the matching toolkit for both a TITAN V and an RTX 2080. The SHA-256 of the PTX must match the recorded Kepler input. Targets sm_30 and sm_32 share compute_30 PTX. Each of ten runs passed 18 device checks, including seven weight formats, page tables, fully masked rows, BF16 rounding and token logits for three synthetic models. The [180 recorded checks](../benchmarks/results/targets/kepler-replay.json) exercise real driver calls and parallel reductions on sm_70 and sm_75. Execution of the sm_3x binaries and their performance on Kepler remain open. The production device check still rejects other GPU families.

```bash
python benchmarks/verify_replay.py
CUDA_VISIBLE_DEVICES=0 python benchmarks/kepler_replay.py \
  --toolkit "$TK" --compute 30 --sm 70 --record .local/replay-102-30-70.json
```

To reproduce the complete matrix, use compute_30, 35 and 37 for CUDA 10.2, plus compute_35 and 37 for 11.8. Run each with sm_70 and sm_75, selecting the matching physical device. Place the ten individual records in a new directory, then run `python benchmarks/verify_replay.py --merge DIR --record .local/replay.json`. Each GPU test uses a fresh context.

## Token checks with real weights

We ran the reassembled CUDA 10.2 compute_30 program on the TITAN V. For each [pinned GGUF](../benchmarks/results/titan-v/manifest.json) we checked the file length and SHA-256, consumed the same 128 input IDs, and fed the same 64 continuation IDs to the decoder. The last prompt prediction plus each subsequent position yields 65 top-1 IDs. We compared those IDs with the existing llama.cpp and main KUDA [measurements](../benchmarks/results/titan-v/runs). The [new records](../benchmarks/results/targets/kepler-models) also contain 64 negative log likelihoods (NLL) for the supplied continuation.

| File | Matches with llama.cpp | Matches with KUDA | Replay mean NLL | llama.cpp mean NLL | KUDA mean NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct-F16 | 65/65 | 64/65 | 1.552749 | 1.553003 | 1.552721 |
| Qwen2.5-7B-Instruct-Q4_K_M | 63/65 | 65/65 | 1.032997 | 1.023622 | 1.033622 |
| Qwen2.5-7B-Instruct-Q6_K | 65/65 | 65/65 | 1.046271 | 1.036689 | 1.046111 |
| Qwen2.5-7B-Instruct-Q8_0 | 65/65 | 65/65 | 1.028058 | 1.019658 | 1.028032 |
| Qwen3-8B-Q4_K_M | 63/65 | 65/65 | 1.314406 | 1.312733 | 1.314686 |
| Qwen3-8B-Q6_K | 65/65 | 65/65 | 1.246793 | 1.249111 | 1.246067 |
| TinyLlama-1.1B-Chat-v1.0-Q4_K_M | 64/65 | 65/65 | 0.751289 | 0.751279 | 0.751567 |

The totals are 450/455 with llama.cpp and 454/455 with the optimized KUDA path. These are agreement counts on fixed inputs. This small test cannot establish general model accuracy, unconstrained generation quality or Kepler throughput. The first command verifies all records on CPU. The second collects a single new measurement on a TITAN V. Use the original model filename.

```bash
python benchmarks/kepler_models.py
CUDA_VISIBLE_DEVICES=0 python benchmarks/kepler_models.py \
  --toolkit "$TK" --model ./Qwen2.5-7B-Instruct-Q4_K_M.gguf --directory .local/replay-models
```

## Check memory before loading a model

```bash
python -m kuda.kepler.generate ./model.gguf --estimate 2048
```

The estimator reads the GGUF directory via a read-only memory map. It checks shapes and storage formats without uploading or scanning all weights. Capacity includes prompt and generated positions. Payload equals packed weights, floating normalization and bias vectors, scratch space, and `8 × layers × KV heads × head dimension × capacity` bytes of FP32 key/value cache. Leave extra room for the CUDA context, allocations and other programs. Each row below describes one local file with capacity 2,048. Other conversions can use different tensor layouts.

| GGUF | Weight payload (GiB) | KV (MiB) | Minimum total (GiB) |
| --- | ---: | ---: | ---: |
| TinyLlama 1.1B Q4_K_M | 0.621 | 88 | 0.707 |
| Qwen2.5 0.5B F16 | 0.920 | 48 | 0.968 |
| Qwen2.5 7B Q4_K_M | 4.356 | 224 | 4.575 |
| Qwen2.5 7B Q6_K | 5.819 | 224 | 6.039 |
| Qwen2.5 7B Q8_0 | 7.537 | 224 | 7.756 |
| Qwen2.5 7B F16 | 14.186 | 224 | 14.405 |
| Qwen3 8B Q4_K_M | 4.677 | 576 | 5.240 |
| Qwen3 8B Q6_K | 6.258 | 576 | 6.822 |

## Validate on a real card

First check the actual device, then run the optional CUDA tests. The driver checks the capability before loading a matching image. On a dual-GPU card each visible device has its own memory budget. The decoder never pools devices.

```bash
nvidia-smi
KUDA_TEST_KEPLER=0 python -m pytest -q -rs tests/test_kepler.py
python -m kuda.kepler.generate ./model.gguf --device 0 \
  --tokenizer ./tokenizer.json --prompt "What is two plus two?" --max-new-tokens 8
```

The decoder accepts dense Qwen2, Qwen2.5, Qwen3 and conventional Llama with full, unscaled RoPE and equal even key/value widths up to 128. Use the matching tokenizer. Qwen defaults to chat markers. Llama uses the tokenizer's special-token processing. `--raw` disables both. Use one model session per `Device` context and reuse it with `reset()`. Destroying the context releases all weights and KV storage.

Weight formats include F32, F16, BF16, Q4_0, Q4_K, Q6_K and Q8_0. The decoder unpacks in registers, performs FP32 GEMV, RMSNorm, RoPE, grouped-query online softmax and SwiGLU, and returns greedy tokens. Prompt ingestion is sequential. The decoder uses contiguous KV storage. The standalone `kuda.kepler.ops.attention` also accepts a page table, THD queries and paged K/V. Its NumPy adapter copies inputs and outputs. `bf16_bits` converts to BF16 storage with round-to-nearest-even. Kepler has no native BF16 instruction or Tensor Core path.

For an OpenAI-compatible local endpoint, see the [experimental vLLM CPU host](kepler-vllm.md). It queues requests and runs one sequence at a time. The [HTTP checks](kepler-vllm.md#http-checks) include separate instructions for TITAN V replay and a native Kepler run.

The scope excludes PyTorch CUDA extensions, upstream FlashAttention-3, training, sliding windows, scaled RoPE, MoE, speech and vision. Please include the exact device, driver, toolkit, image hash, passing and skipped tests, model digest, prompt and token IDs with hardware reports.
