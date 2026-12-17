# KUDA for Volta

[简体中文](README.zh-CN.md) · [Benchmark protocol and data](benchmarks/README.md) · [PyTorch API](docs/operators.md) · [Build from source](docs/build.md)

Run quantized Qwen and Llama models, Whisper, single-speaker VITS and a ViT classifier on a 12 GB NVIDIA TITAN V. The Python package provides offline-compiled kernels and explicit PyTorch integration. The repository also contains the Linux KUDA driver bridge, a compiler experiment and a source recipe for PyTorch 2.15.0.

**Experimental release 0.2.0.** Tested on Ubuntu 24.04 under WSL2 with a TITAN V (`sm_70`) and an RTX 2080 (`sm_75`). Performance results are for the TITAN V unless specified. Other Volta and Turing products remain unverified. There are no packaged GPU binaries or model weights.

## What works

| Workload | Implementation | Boundaries |
| --- | --- | --- |
| Local language models | Compact GGUF weights, fused W4/W6/W8 × FP16 decode, FP16 WMMA prompt processing with FP32 accumulation, GPU KV cache and graph replay | Dense Qwen2/2.5/3 and conventional Llama with compatible RoPE. Equal-length batches of 1–4, greedy generation. No MoE or scaled RoPE. |
| PyTorch attention | Tiled online softmax, grouped-query attention, causal offsets and first-order backward | FP16 head dimensions 32, 64, 80, 96 and 128. The scoped SDPA mode delegates unsupported FP16 calls to PyTorch. |
| BF16 compatibility | BF16 storage, checked power-of-two scaling into FP16 WMMA, per-tile FP32 fallback and FP32 attention | Software path with explicit operators. Volta has no native BF16 Tensor Core instructions. Verify accuracy and cost for your data. |
| Speech and images | Multilingual Whisper short-clip transcription, FP32 MMS-TTS and FP16 ViT classification | Greedy ASR up to 30 seconds per clip, single-speaker synthesis, one image per example. Graph capture depends on shape. |

## Quick start

Use Linux x86-64 with a working NVIDIA driver, a PyTorch installation that can actually execute on your GPU, GCC and a CUDA 12.9 development toolkit. Start in the repository root inside the active Python environment. CUDA users who need a compatible compiler or PyTorch build can follow [the build guide](docs/build.md). We validated Python 3.12. The package deliberately leaves the choice of PyTorch build to you.

```bash
python -c 'import torch; print(torch.__version__, torch.cuda.get_arch_list(), torch.cuda.get_device_name(0))'
python -m pip install ".[gguf,models,test]"
python -m kuda.build --arch 70 --jobs 4
python -m pytest -q tests
```

Compile `--arch 70,75` if both devices are visible during testing. The build stores native cubins and a shared driver bridge under `~/.cache/kuda-volta/kernels` or `$KUDA_CACHE`. Inference loads the images into the current CUDA context. There is no runtime compilation of KUDA operators.

### Generate from a public 8B checkpoint

The explicit download below fetches the [Qwen3-8B tokenizer](https://huggingface.co/Qwen/Qwen3-8B) and [official Q4_K_M GGUF](https://huggingface.co/Qwen/Qwen3-8B-GGUF). Reserve about 5 GB for the model. The example uses the Qwen chat format and disables thinking in the prompt. Generation is local after download.

```bash
python examples/fetch_inputs.py qwen3tokenizer qwen3q4
python -m kuda.generate models/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf \
  --tokenizer models/Qwen3-8B --prompt 'What is the capital of France? Reply with one word.'
python examples/router.py models/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf \
  --tokenizer models/Qwen3-8B/tokenizer.json
```

For Q6 use `qwen3q6` and `Qwen3-8B-Q6_K.gguf`. For a smaller model run `python examples/fetch_inputs.py qwen05b` and `python -m kuda.generate models/Qwen2.5-0.5B-Instruct`. A full 7B FP16 checkpoint exceeds a single 12 GB card. See [the examples](docs/models.md) for a two-GPU split, draft verification, direct Python calls and streaming individual token steps.

### Use existing PyTorch code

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

<!-- summary:begin -->
[See the measured results and raw runs](benchmarks/README.md).
<!-- summary:end -->

## Compiler scope

The regular path uses CUDA 12.9 NVCC. The optional [`kvcc` path](toolchain/README.md) compiles device code with Clang, selected CUDA 13.5.1 device headers, CCCL and libdevice, then uses a CUDA 12.9 assembler and host runtime. The [PyTorch build](pytorch-volta/README.md) routes 15 ATen CUDA activation units through that experimental path. The rest of the framework uses the CUDA 12.9 baseline. The inference package is usable independently of the hybrid framework build.

[NVIDIA documents the offline target change](https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers/). A program that requires a CUDA 13 host runtime or contains only machine code for newer GPUs cannot run through this project. The driver and reported hardware capabilities are unchanged.

## Project and license

[Contributing](CONTRIBUTING.md) · [Source and model credits](docs/sources.md) · [NOTICE](NOTICE) · [Apache-2.0](LICENSE)

This independent port uses the [EwokOS KUDA project](https://github.com/MisaZhu/ewokos.projects/tree/0505a5c926c9fe1fbe1e385238653e50e0fab3a8/kuda). Third-party software, model weights and example inputs remain subject to their own licenses.
