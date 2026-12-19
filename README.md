# KUDA

**Run quantized language models on the GPU you already own.** KUDA provides a vLLM plugin, a standalone GGUF decoder and PyTorch operators for selected NVIDIA GPUs and the AMD Radeon RX 7600 XT.

[简体中文](README.zh-CN.md) · [Download Preview 1](https://github.com/warlockee/kuda/releases/tag/v0.3.0-alpha.1) · [Setup guide](GUIDE.md) · [Measurements](benchmarks/README.md) · [Report a result](https://github.com/warlockee/kuda/issues/new?template=reproduction.yml)

[![TITAN V runs Qwen2.5-7B-Instruct-AWQ with KUDA after the default vLLM loader refuses sm_70](docs/assets/titan-v-replay.gif)](https://github.com/warlockee/kuda/releases/download/v0.3.0-alpha.1/kuda-titan-v-en.mp4)

**TITAN V in 24 seconds** · [Download MP4](https://github.com/warlockee/kuda/releases/download/v0.3.0-alpha.1/kuda-titan-v-en.mp4) · [中文视频](https://github.com/warlockee/kuda/releases/download/v0.3.0-alpha.1/kuda-titan-v-zh-CN.mp4) · [Interactive replay · 24 s / 60 s](https://github.com/warlockee/kuda/releases/download/v0.3.0-alpha.1/kuda-titan-v-replay.html)

The default AWQ loader stopped at `sm_70`. With KUDA enabled, the same TITAN V and weights reached **89.51 tok/s** for one request and **145.75 tok/s** across four staggered requests. Both figures include prefill. [Check the timings](benchmarks/results/awq-fa3/).

## What runs today

| Hardware | What we ran | Start here |
| --- | --- | --- |
| NVIDIA TITAN V · 12 GB | Qwen2.5-7B-Instruct-AWQ on the official vLLM 0.19.1 wheel. Its default AWQ path rejected `sm_70`. Enabling KUDA attention and projections let the same weights generate a response. | [Replay the test](docs/serving.md#replay-the-titan-v-awq-check) |
| AMD RX 7600 XT · 16 GB | Qwen3-8B Q4 and Q6 on vLLM 0.35.0, with HIP paged attention and FP16 or BF16 activations. | [ROCm setup](docs/rocm-serving.md) |
| NVIDIA RTX 2080 and RTX 4090 | FlashAttention interface checks on both cards, plus model and serving tests on the 4090. | [FA3 tests](benchmarks/FA3.md) · [Ada results](benchmarks/ADA.md) |

Tested under Ubuntu 24.04 on WSL2. A TITAN V result does not establish V100 support. [Ampere](benchmarks/results/targets/) has compile and instruction checks. [Kepler](docs/kepler.md) has an experimental decoder. Both still need physical hardware validation.

## Try it without a GPU

Download the [TITAN V replay](https://github.com/warlockee/kuda/releases/download/v0.3.0-alpha.1/kuda-titan-v-replay.html) or the [Radeon comparison](https://github.com/warlockee/kuda/releases/download/v0.3.0-alpha.1/kuda-radeon.html) and open the file in a browser. Both run offline.

The 24-second edit shortens startup and slows down the answer. Select the 60-second replay to follow the original clock. The player on `main` and the earlier player in the preview tag use the same recorded data.

To check the underlying records and rebuild the reports, use Git and Python 3.12 in a fresh directory. These commands read archived measurements. They do not download model weights or benchmark your machine.

```bash
git clone --branch main --depth 1 https://github.com/warlockee/kuda.git
cd kuda
python -B -S benchmarks/replay_awq.py --fa3 --output titan-v.html
python -B -S -m benchmarks.verify_rocm_serving
python -B -S -m benchmarks.rocm_report radeon.html
```

Open `titan-v.html` and `radeon.html` from the checkout. For the attention tests, run `python -B -S benchmarks/fa3_report.py fa3.html` or download the [FA3 comparison](https://github.com/warlockee/kuda/releases/download/v0.3.0-alpha.1/kuda-fa3.html).

## What got faster on Radeon?

**Qwen3-8B on one RX 7600 XT**, using identical model files, FP16 activations, one 128-token prompt and 64 greedy outputs. These figures include prefill and use the median of five engine runs after warmup. They exclude loading and HTTP.

| Weights | Stock vLLM + GGUF plugin | vLLM + KUDA | Throughput ratio | Identical chat sequences |
| --- | ---: | ---: | ---: | ---: |
| Q4_K_M | 12.97 tok/s | 42.64 tok/s | **3.29×** | 32/32 |
| Q6_K | 8.31 tok/s | 36.16 tok/s | **4.35×** | 32/32 |

[Isolating the changes](docs/rocm-serving.md#which-change-accounts-for-the-q4-result) showed that packed weight projections accounted for most of the Q4 gain. Output agreement measures reproducibility. [Task accuracy](docs/rocm-serving.md#q4-bf16-and-the-task-rubric) is scored separately.

**Already using llama.cpp?** In a [separate fixed-token decode test](docs/rocm-serving.md#prefill-and-standalone-decode), Q4 reached 47.38 tok/s with KUDA and 45.02 with llama.cpp on the same Radeon. On the TITAN V, [some concurrent workloads](benchmarks/SERVING.md) ran faster with the existing engine projections. Compare your workload before switching.

## Run your own workload

- **NVIDIA** · [Build CUDA kernels](docs/build.md) with a compatible PyTorch installation. Try [Qwen3-8B](GUIDE.md#generate-from-a-public-8b-checkpoint), [Qwen3.5 routing](benchmarks/QWEN35.md) or the [vLLM plugin](docs/serving.md).
- **AMD** · Follow the [standalone GGUF guide](docs/rocm.md) or the [text-only vLLM build](docs/rocm-serving.md#reproduce-the-text-only-vllm-build). Use an isolated environment and start with Q4_K_M and FP16 activations.
- **PyTorch** · See [operator examples](docs/operators.md), [attention APIs](docs/fa3.md) and [Whisper, speech synthesis and vision](GUIDE.md#speech-and-vision).

Preview 1 ships Python code and kernel sources. Build the selected kernels locally. The wheel contains no driver, PyTorch runtime, weights or compiled GPU images.

## Limits and feedback

KUDA implements [six FlashAttention-3 Python entry points](docs/fa3.md) with its own kernels. BF16 attention uses FP32 math on Volta and Turing. The Radeon path uses native BF16 matrix instructions. Read the [Q6 BF16 warmup failures](docs/rocm-serving.md#q6-bf16-reliability) and [8K startup retest](docs/rocm-serving.md#long-context) before deployment. The underlying errors remain unresolved.

[Share a successful run or a failure](https://github.com/warlockee/kuda/issues/new?template=reproduction.yml). Include the exact GPU, software versions, workload, baseline and first redacted error. Keep credentials, private paths and customer prompts out of public issues.

[Contributing](CONTRIBUTING.md) · [Apache 2.0](LICENSE) · [NOTICE](NOTICE) · [Sources and model terms](docs/sources.md)

KUDA builds on the [EwokOS KUDA project](https://github.com/MisaZhu/ewokos.projects/tree/0505a5c926c9fe1fbe1e385238653e50e0fab3a8/kuda). The repository license covers its code. Third-party components, checkpoints and examples have separate terms.
