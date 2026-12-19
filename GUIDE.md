# KUDA setup and workloads

[Project home](README.md) · [中文指南](GUIDE.zh-CN.md) · [Benchmark protocol and data](benchmarks/README.md) · [vLLM and attention](docs/serving.md) · [PyTorch API](docs/operators.md) · [Build from source](docs/build.md)

**[Radeon RX 7600 XT on ROCm](docs/rocm-serving.md)** · [Standalone GGUF](docs/rocm.md) · [Raw records](benchmarks/results/rocm-serving/)

On `gfx1102`, KUDA runs vLLM 0.35.0 with paged HIP attention, six FlashAttention-3 Python entry points and native BF16 matrix instructions. All [40 FA3 replays](benchmarks/results/rocm-serving/fa3-replay.json) passed against CPU FP64 and upstream RTX 4090 captures.

| Qwen3-8B on one RX 7600 XT | Stock vLLM + GGUF plugin 0.0.5 | KUDA | Throughput ratio |
|---|---:|---:|---:|
| Q4_K_M · FP16 | 12.97 tok/s | 42.64 tok/s | **3.29×** |
| Q6_K · FP16 | 8.31 tok/s | 36.16 tok/s | **4.35×** |

One request, 128 prompt tokens and 64 greedy outputs. The median of five trials includes prefill. Both pairs matched on 32/32 chat sequences and 64/64 generated code tokens. The [component controls](docs/rocm-serving.md#which-change-accounts-for-the-q4-result) attribute most of this short-request gain to packed projections. We also checked BF16, [8K prefix reuse](benchmarks/results/rocm-serving/q4-8k-context.json) and [streaming after a startup error](docs/rocm-serving.md#long-context). [Q6 BF16 remains experimental](docs/rocm-serving.md#q6-bf16-reliability).

**[Long prefix hits on TITAN V](benchmarks/VOLTA-GQA7.md).** With Qwen2.5-7B-AWQ in vLLM, four identical concurrent requests with 8,112 cached tokens reached 207.51 aggregate decode tok/s, up from 90.39 on the original KUDA reader. Single-request decode rose from 75.30 to 85.89 tok/s. The kernel is optional. Short prompts took longer overall.

Run quantized Qwen and Llama models, Whisper, single-speaker VITS and a ViT classifier on a 12 GB NVIDIA TITAN V. The Python package provides offline-compiled kernels and explicit PyTorch integration. The repository also contains the Linux KUDA driver bridge, a compiler experiment and an experimental source recipe for PyTorch 2.16.0.

**[FlashAttention 3 interface results](benchmarks/FA3.md).** [KUDA kernels](docs/fa3.md) cover six Python entry points. We replayed 40 upstream cases on three GPUs with two compilers. On TITAN V, both KUDA and llama.cpp answered the same Qwen3-8B Q4 and Q6 questions after 40,896-token documents. KUDA stored 2,880 MiB of FP8 KV for 40,960 slots, while llama.cpp used 3,060 MiB with Q8_0. For the [vLLM 0.19.1 AWQ check](docs/serving.md#replay-the-titan-v-awq-check), the default loader refused the card and KUDA served 7B with paged FA3 decode. Run `python -S benchmarks/fa3_report.py kuda-fa3.html` to explore the measurements offline.

[Check your own GPU without model weights](benchmarks/FA3-REPRODUCE.md#check-another-gpu-without-a-model) · [Rebuild the one-minute AWQ replay](benchmarks/FA3-REPRODUCE.md#read-the-archived-measurements) · [Compare the same 8K workload with llama.cpp](benchmarks/FA3.md#alternating-kuda-and-llamacpp)

**Preview 1.** GPU tests ran on a TITAN V (sm_70), RTX 2080 (sm_75) and [RTX 4090 (sm_89)](benchmarks/ADA.md) under Ubuntu 24.04 on WSL2. Both compilers produced native images for Ampere sm_80, sm_86 and sm_87. [Binary checks](benchmarks/results/targets) verify FP16 and BF16 Tensor Core instructions. Ampere numerical results, throughput and Jetson host integration still require hardware validation. This source distribution contains no model weights or compiled CUDA code.

**PyTorch 2.16.0 from source.** [The same two wheels](benchmarks/ADA.md#pytorch-2160-from-source) passed 576 activation and gradient cases across those three GPUs. The hybrid build embeds 15 `kvcc` activation units. On TITAN V it matched the RTX 4090 at every tested Qwen3-8B Q4 and Q6 next-token position. [Replay the attention check](benchmarks/ADA.md#replay-native-flash-sdpa-across-gpus) using native PyTorch Flash SDPA on the 4090 as a reference.

**Kepler has a [separate experimental decoder](docs/kepler.md).** It runs standalone or with an optional [vLLM CPU scheduler](docs/kepler-vllm.md) and a private GPU cache. We built and inspected six native images across sm_30, sm_32, sm_35 and sm_37, and tested the scalar code against NumPy. [Reassembly on two newer GPUs](docs/kepler.md#cross-check-the-gpu-path-on-newer-cards) passed 180 checks. On TITAN V, the [HTTP replay](docs/kepler-vllm.md#http-checks) matched all 420 tokens from the standalone decoder. Kepler hardware execution remains unverified. The CUDA 12.9 instructions below cover Volta, Turing, Ampere and Ada.

## Try the two TITAN V experiments

* **One compatibility gap.** On the official vLLM 0.19.1 wheel, the default Qwen2.5-7B AWQ path rejects sm_70. The [explicit KUDA plugin](docs/serving.md#replay-the-titan-v-awq-check) completed the same checkpoint at 88.37–89.52 end-to-end tok/s for a single 32-token request across two runs. The plugin uses custom attention and AWQ projections. A refusal has no speed ratio.
* **A separate routing comparison.** [Unmodified llama.cpp runs Qwen3.5-9B on this card too](benchmarks/QWEN35.md). On 24 synthetic English and Chinese support tickets, both prefix-reusing routes scored 24/24. Pooled P95 was 44.84 ms for llama.cpp and 29.72 ms for KUDA with CUDA Graph replay and a three-token output head. KUDA with ordinary prefix restoration took 62.90 ms. The measurements exclude tokenization, loading and network time.

Use `python -m kuda.probe` for a small hardware inventory. The [offline pilot](deploy/README.md#evaluate-a-routing-target) can check the recorded data without CUDA, then compare both engines on a local, labeled set. The [Docker template](deploy/README.md) mounts a privately staged runtime and selects one CUDA device per process.

[Try longer tickets](benchmarks/QWEN35.md#what-happens-when-tickets-get-longer) with only Python 3.10+ and this checkout. On the 18 development cases, the optional tiled 9B router's P95 was 32.97 ms against 53.46 ms for llama.cpp. On the separate 36-case challenge KUDA reached 86.71 ms, missing the same 35 ms target. Its extra packed copies cost about 1.7 GiB. Open the two generated `report.html` files for the complete comparison.

```bash
python benchmarks/pilot.py --recorded --variant 9B --tiled --example mixed --min-accuracy 95 --p95-ms 35 --out local/mixed
python benchmarks/pilot.py --recorded --variant 9B --tiled --example challenge --min-accuracy 95 --p95-ms 35 --out local/challenge
```

## What works

| Workload | Implementation | Boundaries |
| --- | --- | --- |
| [Dense Qwen3.5](benchmarks/QWEN35.md) | Gated DeltaNet, partial RoPE, gated full attention, compact Q5_K, optional prefix snapshots and graph replay | Separate text-only GGUF decoder for 0.8B Q4_0 and 9B Q4_K_M. One sequence, 4,096 tokens including output. |
| Local language models | GGUF, AWQ GEMM and GPTQ INT4 checkpoints, fused W4/W5/W6/W8 × FP16 decode, FP16 WMMA prompt processing with FP32 accumulation, GPU KV cache and graph replay | Dense Qwen2/2.5/3 and conventional Llama with compatible RoPE. Equal-length batches of 1–4, greedy generation. No MoE or scaled RoPE. |
| [vLLM serving](docs/serving.md) | V1 plugin, paged KV cache, mixed request lengths, sliding windows, logit soft-capping, graph replay and optional KUDA projections | One GPU, causal decoder attention. Tested with vLLM 0.19.1 and 1Cat-vLLM 1.6.1 on TITAN V and with vLLM 0.35.0 on RTX 4090. |
| PyTorch attention | Online softmax, GQA, local windows, chunk masks, soft-capping and first-order backward | Head dimensions 32, 64, 80, 96 and 128. FP16 and BF16 storage on all six PyTorch targets. See the explicit FA2 and [FA3](docs/fa3.md) adapters for their extended contracts. |
| BF16 | Volta and Turing widen BF16 attention operands in registers and use FP32 math. Ampere and Ada have a native BF16 dense and paged attention path with FP32 accumulation. | KUDA leaves the device capability and autocast policy unchanged. The FA3 adapter also accepts E4M3FN storage for inference. |
| [FlashAttention 3 calls](docs/fa3.md) | QV scores, different key and value widths, E4M3FN scales, split merge and checked scheduler metadata | Six Python entry points with KUDA kernels. Cache operations and FP8 are inference only. |
| Speech and images | Multilingual Whisper short-clip transcription, FP32 MMS-TTS and FP16 ViT classification | Greedy ASR up to 30 seconds per clip, single-speaker synthesis, one image per example. Graph capture depends on shape. |

## NVIDIA quick start

The standalone and PyTorch examples below target NVIDIA. Build the [Radeon text stack](docs/rocm-serving.md) in a separate environment from the optional dependencies used by these examples.

Use Linux x86-64 with a working NVIDIA driver, a PyTorch installation that can actually execute on your GPU, GCC and a CUDA 12.9 development toolkit. Start in the repository root inside the active Python environment. CUDA users who need a compatible compiler or PyTorch build can follow [the build guide](docs/build.md). We validated Python 3.12. The package deliberately leaves the choice of PyTorch build to you.

```bash
python -c 'import torch; print(torch.__version__, torch.cuda.get_arch_list(), torch.cuda.get_device_name(0))'
python -m pip install ".[gguf,models,test]"
python -m kuda.build --arch native --jobs 4
python -m kuda.doctor
python -m pytest -q tests
```

Choose `--arch ampere` for the three Ampere targets or `--arch ada` for sm_89. Use `--arch all` for all six. The `native` option selects visible supported GPUs. The build stores native cubins and a shared driver bridge under `~/.cache/kuda-volta/kernels` or `$KUDA_CACHE`. Inference loads the images into the current CUDA context. There is no runtime compilation of KUDA operators.

### Generate from a dense Qwen3.5 checkpoint

Use the pinned GGUF and tokenizer pair. The explicit download checks byte counts and SHA-256. Add `--offline` to the first command to check files already on disk.

```bash
python examples/qwen35_inputs.py 9B
q=models/Qwen3.5-9B-GGUF
python -m kuda.qwen35 "$q/Qwen3.5-9B-Q4_K_M.gguf" --tokenizer "$q/tokenizer.json" \
  --adaptive --prompt 'Write a Python function square(n). Return only the code.'
python examples/router.py "$q/Qwen3.5-9B-Q4_K_M.gguf" --qwen35 --tokenizer "$q/tokenizer.json"
```

Use `python benchmarks/verify_hybrid.py` to check the recorded results on a CPU. See the [comparison and reproduction guide](benchmarks/QWEN35.md) for paired timings, differences and limitations.

### Generate from a public 8B checkpoint

The explicit download below fetches the [Qwen3-8B tokenizer](https://huggingface.co/Qwen/Qwen3-8B) and [official Q4_K_M GGUF](https://huggingface.co/Qwen/Qwen3-8B-GGUF). Reserve about 5 GB for the model. The example uses the Qwen chat format and disables thinking in the prompt. Generation is local after download.

```bash
python examples/fetch_inputs.py qwen3tokenizer qwen3q4
python -m kuda.generate models/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf \
  --tokenizer models/Qwen3-8B --prompt 'What is the capital of France? Reply with one word.'
python examples/router.py models/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf \
  --tokenizer models/Qwen3-8B/tokenizer.json
```

For repeated independent prompts, run `python -m kuda.console models/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf --tokenizer models/Qwen3-8B`. Use `/route TEXT` for constrained classification or `/quit` to exit.

For Q6 use `qwen3q6` and `Qwen3-8B-Q6_K.gguf`. For a smaller model run `python examples/fetch_inputs.py qwen05b` and `python -m kuda.generate models/Qwen2.5-0.5B-Instruct`. A full 7B FP16 checkpoint exceeds a single 12 GB card. See [the examples](docs/models.md) for a two-GPU split, draft verification, direct Python calls and streaming individual token steps.

For a small mixed-precision GGUF, run `python examples/fetch_inputs.py qwen05b qwen05q4`. The [paired Qwen2.5-0.5B results](benchmarks/ADA.md#mixed-q5_0-and-q8_0-decode) cover all three tested GPUs. Enabling decode fusion raised TITAN V throughput from 437.2 to 526.3 tokens/s using kvcc at batch one. Both runs used KUDA and the same weights.

## Use existing PyTorch code

```python
import torch
import torch.nn.functional as F
import kuda

with torch.inference_mode():
    x = torch.randn(1, 1024, device="cuda", dtype=torch.float16)
    layer = torch.nn.Linear(1024, 256, device="cuda", dtype=x.dtype)
    y = kuda.PackedLinear.from_linear(layer, bits=4)(x)

    q = torch.randn(1, 8, 256, 64, device="cuda", dtype=x.dtype)
    with kuda.sdpa_kernel(strict=True) as mode:
        result = F.scaled_dot_product_attention(q, q, q, is_causal=True)
    print(y.shape, result.shape, mode.counts)
```

The mode is scoped to its context. It leaves the process-wide PyTorch backend registry unchanged. [Examples and precision rules](docs/operators.md) cover BF16, fallback counters, gradients and packed weights.

### Speech and vision

```bash
python -m pip install ".[media]"
python examples/fetch_inputs.py asr vision samples
python -m kuda.media asr models/whisper-small data/aishell.wav --language zh
python -m kuda.media asr models/whisper-small data/jfk.flac --language en
python -m kuda.media vision models/vit-base-patch16-224 data/cats.png
```

The [MMS-TTS English weights](https://huggingface.co/facebook/mms-tts-eng) have a **CC BY-NC 4.0** license. For a permitted use, download them separately and choose a new WAV output path.

```bash
python examples/fetch_inputs.py tts
python -m kuda.media tts models/mms-tts-eng 'This is a test of local speech synthesis.' --output speech.wav
```

## Measurements

**[Qwen2.5-7B serving on TITAN V](benchmarks/SERVING.md).** In vLLM 0.19.1, Q4_K_M rose from 69.05 to 87.90 tok/s for one 32-token response. KUDA also enabled AWQ on sm_70. With 1Cat, GPTQ improved from 26.34 to 89.81 tok/s, while Q4 and AWQ favored the engine's projections for overlapping requests. The [full tables](benchmarks/results/titan-v/serving/tables.md) include first-token latency and output digests.

### Standalone workloads

<!-- summary:begin -->
On one TITAN V, KUDA's clearest advantages were short-prompt inference and Whisper. The table compares resident models on the same GGUF, with greedy device-side selection, 128 prompt tokens and 64 fixed continuation steps. Values are medians over two runs of nine requests per engine. Time excludes model loading and warmup.

| Checkpoint | KUDA first decision | llama.cpp first decision | KUDA tok/s | llama.cpp tok/s | Same top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-7B Q4_K_M | 54.6 ms | 141.7 ms | 115.9 | 105.0 | 63/65 |
| Qwen2.5-7B Q6_K | 82.1 ms | 133.0 ms | 85.2 | 83.4 | 65/65 |
| Qwen3-8B Q4_K_M | 78.5 ms | 144.7 ms | 99.4 | 93.4 | 63/65 |
| Qwen3-8B Q6_K | 87.9 ms | 122.0 ms | 79.3 | 76.5 | 65/65 |

- **Free generation** produced identical token sequences in four small Q4 tests. On the Python task the 7B model generated 91 decisions including the stop symbol in 855 ms with KUDA and 997 ms with llama.cpp. This measures latency, without scoring or executing the code.
- **Longer prompts** narrowed or reversed the advantage. At 1,024 prompt tokens, Qwen3-8B Q4 decoded at 90.6 and 90.7 tok/s respectively. Sustained load also triggered software thermal throttling. The report includes separate runs after cooldown.
- **Whisper small** took 57 ms for 4.2 seconds of Mandarin and 84 ms for 11 seconds of English, including feature extraction and text decoding. Transformers took 191 and 299 ms. These are two single-clip checks.
- **Vision** saw little difference from graphed PyTorch SDPA. **BF16** is checked software compatibility. The language timings above use FP16 activations.

[Read the full comparison](benchmarks/README.md) · [Inspect the records](benchmarks/results/titan-v) · [Build an offline, bilingual report](benchmarks/README.md#inspect-the-records)
<!-- summary:end -->

## Compiler scope

The regular path uses CUDA 12.9 NVCC. The optional [`kvcc` path](toolchain/README.md) compiles device code with Clang, selected CUDA 13.5.1 device headers, CCCL and libdevice, then uses a CUDA 12.9 assembler and host runtime. The [PyTorch build](pytorch-volta/README.md) routes 15 ATen CUDA activation units through that experimental path. The rest of the framework uses the CUDA 12.9 baseline. The inference package is usable independently of the hybrid framework build.

[NVIDIA documents the offline target change](https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers/). A program that requires a CUDA 13 host runtime or contains only machine code for newer GPUs cannot run through this project. The driver and reported hardware capabilities are unchanged.

## Project and license

[Contributing](CONTRIBUTING.md) · [Source and model credits](docs/sources.md) · [NOTICE](NOTICE) · [Apache-2.0](LICENSE)

This independent port uses the [EwokOS KUDA project](https://github.com/MisaZhu/ewokos.projects/tree/0505a5c926c9fe1fbe1e385238653e50e0fab3a8/kuda). Third-party software, model weights and example inputs remain subject to their own licenses.
