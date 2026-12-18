# One Kepler decoder behind the vLLM CPU engine

[简体中文](kepler-vllm.zh-CN.md) · [GGUF and cubin setup](kepler.md) · [Volta and Turing serving](serving.md)

The optional `kuda-kepler` model loader gives vLLM control of the request queue, tokenizer, sampling and OpenAI-compatible endpoints. KUDA reads local GGUF weights, owns a private FP32 KV cache and runs the decoder through the CUDA Driver API. A Kepler machine needs a working native driver and an offline cubin matching its compute capability. **Physical Kepler execution remains unverified.**

## How it works

1. The launcher enables the [vLLM plugin](https://docs.vllm.ai/en/stable/design/plugin_system/) only for its child process. It selects a [registered model](https://docs.vllm.ai/en/stable/contributing/model/registration/) with a dedicated [local loader](../src/kuda/kepler/vllm_model.py). Other models and attention backends keep their original registrations.
2. The loader checks the GGUF family, vocabulary size, layer count, dimensions and KV requirements before opening the GPU. Supply the tokenizer from the same checkpoint. Shape checks cannot detect a reordered vocabulary.
3. vLLM submits one sequence at a time. A request starting at position zero resets the decoder. The worker rejects gaps and interleaved positions. The attention-free flag describes vLLM's own cache manager. KUDA still runs causal attention inside every layer.
4. vLLM selects final hidden rows on the host. The output projection can reuse the final device row when the selected bytes match. Other rows go back through the GPU projection, including prompt log probabilities. The sampler receives FP32 logits on the CPU.

The tradeoffs include serial prefill, host transfers and one active sequence per GPU. Additional requests queue. This path excludes prefix caching, chunked prefill, speculative decoding, adapters, embeddings as input, multi-GPU execution and CUDA graphs. It provides no upstream FlashAttention-3 kernels.

## Run locally

Use a dedicated Linux x86-64 environment with a matching [vLLM CPU wheel](https://docs.vllm.ai/en/stable/getting_started/installation/cpu/). The test environment used Python 3.12, vLLM 0.35.0+cpu, torch 2.14.0+cpu, Triton 3.8.0+cpu, Transformers 5.25.1, tokenizers 0.23.3 and gguf 0.19.0. Install a C++ compiler and Python development headers for the host sampler. The standalone Kepler decoder can run without these serving packages. Avoid mixing the modern GPU serving environment into this one.

From the KUDA checkout, set `CPU_WHEEL` to the downloaded CPU wheel. The tested x86-64 wheel targets glibc 2.39. Check the CPU instruction requirements for your host.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install "$CPU_WHEEL" --torch-backend cpu
uv pip install '.[kepler,test]'
python -c 'import torch, vllm; print(torch.__version__, vllm.__version__); assert torch.version.cuda is None'
KUDA_TEST_VLLM_CPU=1 python -m pytest -q tests/test_kepler_vllm.py
```

Build the [exact Kepler image](kepler.md#build-in-a-private-directory) first. Run the estimator and the standalone decoder before starting the service. The config directory must include `config.json` and `tokenizer.json`. Keep the same `KUDA_KEPLER_CACHE` in the worker. The 64 MiB CPU cache setting avoids a vLLM profiling pass. It does not cap GPU memory.

```bash
python -m kuda.kepler.generate ./model.gguf --estimate 512
python -m kuda.kepler.serve ./model.gguf --config ./hf --device 0 --context 512 --port 8000
```

Add `--dry-run` to inspect the invocation. The launcher binds to `127.0.0.1`. Use `--uds /path/to/private/kepler.sock` instead of `--port` for a local Unix socket. In another terminal, try a completion.

```bash
curl -fsS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"kuda-kepler","prompt":"The capital of France is","temperature":0,"max_tokens":8}'
```

For in-process applications, set both `KUDA_KEPLER_VLLM=1` and `TRITON_DEFAULT_BACKEND=cpu` before importing vLLM. The launcher sets these in its child process. With a visible NVIDIA device, Triton can otherwise choose the GPU backend and call CUDA APIs in a CPU-only PyTorch process. Keep the GPU visible to the KUDA driver. Pass `**kuda.kepler.vllm.engine_args("./hf", "./model.gguf", capacity=512)` to `vllm.LLM`. The plugin rejects simultaneous `KUDA_VLLM=1` and `KUDA_KEPLER_VLLM=1`.

## What has been tested

The [test suite](../tests/test_kepler_vllm.py) compares selected hidden rows against the NumPy decoder. Its optional integration test starts the real CPU engine with a small mixed-format Qwen3 fixture and executes the scalar versions of the CUDA kernels. It checks four queued prompts, the repeated first prompt and prompt/output log probabilities. There is no timing claim for Kepler.

## HTTP checks

On TITAN V, vLLM returned the same 420 tokens as direct decoding with the same kernels. Each GGUF ran in a fresh server behind a private Unix socket. A batch of 128, 27 and 128 input tokens exercised state reset. A chat request exercised the template. A streamed request repeated the shorter input. Each case used 12 greedy tokens with EOS ignored. The worker recorded the GPU and image digest after the first `kp_attention` completed. A separate process decoded the actual input IDs received by the server.

| GGUF | Matched tokens | Chat prompt tokens | Streaming chunks |
| --- | ---: | ---: | ---: |
| [Qwen2.5-0.5B-Instruct-F16](../benchmarks/results/targets/kepler-vllm/Qwen2.5-0.5B-Instruct-F16.json) | 60/60 | 38 | 12 |
| [Qwen2.5-7B-Instruct-Q4_K_M](../benchmarks/results/targets/kepler-vllm/Qwen2.5-7B-Instruct-Q4_K_M.json) | 60/60 | 38 | 12 |
| [Qwen2.5-7B-Instruct-Q6_K](../benchmarks/results/targets/kepler-vllm/Qwen2.5-7B-Instruct-Q6_K.json) | 60/60 | 38 | 12 |
| [Qwen2.5-7B-Instruct-Q8_0](../benchmarks/results/targets/kepler-vllm/Qwen2.5-7B-Instruct-Q8_0.json) | 60/60 | 38 | 12 |
| [Qwen3-8B-Q4_K_M](../benchmarks/results/targets/kepler-vllm/Qwen3-8B-Q4_K_M.json) | 60/60 | 17 | 12 |
| [Qwen3-8B-Q6_K](../benchmarks/results/targets/kepler-vllm/Qwen3-8B-Q6_K.json) | 60/60 | 17 | 12 |
| [TinyLlama-1.1B-Chat-v1.0-Q4_K_M](../benchmarks/results/targets/kepler-vllm/TinyLlama-1.1B-Chat-v1.0-Q4_K_M.json) | 60/60 | 24 | 12 |

This checks serving integration. See the [fixed-prefix comparison with llama.cpp](kepler.md) for an independent implementation. CUDA 10.2 produced `compute_30` PTX that we reassembled for `sm_70`. Runs can pause for cooling. They give no Kepler timing or driver compatibility evidence.

Verify the seven records offline in a source checkout. This command requires no vLLM installation, weights or GPU.

```bash
python benchmarks/kepler_vllm.py
```

### On a Kepler machine

First [build the exact cubin](kepler.md) for the device. Use the CPU vLLM environment above, the original weights and the exact [manifest filename](../benchmarks/results/titan-v/manifest.json). The hashes of `config.json`, `tokenizer.json` and `tokenizer_config.json` in `./hf` must match the linked record. The first Python command uses the native loader, requires a Kepler GPU and refuses to overwrite an existing record. The second checks the file for consistency. An offline check cannot authenticate its origin.

```bash
MODEL=./Qwen2.5-0.5B-Instruct-F16.gguf
python benchmarks/kepler_native.py native.json --device 0 --model "$MODEL" --config ./hf
python benchmarks/kepler_native.py native.json
```

### Reproduce on TITAN V

Set `TK` to the CUDA 10.2 toolkit root. Use the same `MODEL` and `./hf` as above. Adjust the visible device and the physical `nvidia-smi` index to match. Only this benchmark registers the temporary replay plugin. The verifier expects the recorded toolchain, executable image and driver API version. The installed KUDA loader has no replay switch.

```bash
CUDA_VISIBLE_DEVICES=0 python benchmarks/kepler_vllm.py --model "$MODEL" --config ./hf \
  --toolkit "$TK" --directory ./local-replay --smi-index 0
```
