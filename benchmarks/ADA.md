# RTX 4090 validation

[中文摘要](#中文摘要) · [GPU records](results/targets/ada) · [Operator parity](results/targets/ada-parity.json) · [TITAN V results](README.md)

We built native `sm_89` images with NVIDIA NVCC 12.9.86 and KUDA `kvcc`. Both ran on an [Ada RTX 4090](https://developer.nvidia.com/cuda/gpus) in x86-64 Ubuntu 24.04 on WSL2 with driver 621.14, driver API 13050 and an official PyTorch 2.16.0+cu132 wheel. This check covers inference kernels independently of the source-built PyTorch wheels. NVIDIA also documents [Ampere cubin compatibility on Ada](https://docs.nvidia.com/cuda/ada-compatibility-guide/index.html). KUDA requires the exact SM here and checks the driver-reported binary version of each resolved function.

## Numerical checks

The [device script](native_device.py) checks FP16 and BF16 Q/K/V against FP32 PyTorch. Each precision covers head widths 32, 64, 80, 96 and 128, contexts of 21 and 1,027 tokens, four query heads and two KV heads. It includes dense output, three input gradients, paged prefill, short decode and split decode on a reversed page table. The largest observed absolute errors across these cases are below.

| Precision | Dense | dQ | dK | dV | Paged prefill | Paged decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 | 0.000805 | 0.000977 | 0.001954 | 0.000489 | 0.000805 | 0.000358 |
| BF16 | 0.006547 | 0.007813 | 0.015625 | 0.000977 | 0.006547 | 0.003864 |

The table rounds upper bounds up to six decimal places. Both compilers passed W4A16, W5A16, W6A16 and W8A16 decode and prefill against FP32 multiplication with dequantized weights. The separate [driver test](../toolchain/tests/parity.py) compared 86 production operators with NVCC on fixed inputs. All outputs agreed byte for byte. It exercised 36 operators in the sequence runner and another 50 with memory guards. Six auxiliary probes are counted separately.

## Cross-check on earlier GPUs

The [TITAN V and RTX 2080 records](results/targets/pre-ampere) use a locally built PyTorch 2.15.0+ku129.volta.kv135 with CUDA 12.9. Each compiler ran the same operator sweep on each card, with separate BF16 storage kernels. Dense queries, backward, paged prefill and split decode all use FP32 arithmetic on these two cards. The 76 resolved symbols in each record include the BF16 software paths. The largest absolute errors across the recorded attention outputs and gradients were 0.001953125 for FP16 and 0.015625 for BF16. The earlier cards have no native BF16 Tensor Core instructions.

[Additional tests](../tests/test_local_attention.py) cover windows, attention chunks, soft-capping, empty rows, packed requests, left-padded KV pages and replay of short cache updates with retired pages. The operator records contain the basic sweep. To exercise the additional cases use `python -m pytest -q tests/test_local_attention.py`. The [vLLM tests](../integration/test_vllm.py) separately exercise the two KV layouts, window sizes including one, logit soft-capping and split decoding. Use FP16 with the vLLM plugin on Volta and Turing.

## Mixed Q5_0 and Q8_0 decode

The [official Qwen2.5-0.5B-Instruct Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf) has 133 Q5_0 tensors. Twelve of 24 layers use Q5_0 for Q and K with Q8_0 for V. The [benchmark](mixed_qkv.py) compares the same packed weights with `Session.fused` disabled and enabled. This switch covers QKV, normalization, RoPE and cache writes, plus eligible residual projections. Both modes already use KUDA. The previous loader could not open this file.

| GPU and compiler | First token off (ms) | First token on (ms) | Decode off (tok/s) | Decode on (tok/s) | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| [TITAN V kvcc](results/targets/mixed-qkv/sm_70-kvcc.json) | 9.697 | 9.691 | 437.2 | 526.3 | +20.4% |
| [TITAN V nvcc](results/targets/mixed-qkv/sm_70-nvcc.json) | 9.986 | 9.987 | 431.3 | 508.9 | +18.0% |
| [RTX 2080 kvcc](results/targets/mixed-qkv/sm_75-kvcc.json) | 11.203 | 11.145 | 452.8 | 528.1 | +16.6% |
| [RTX 2080 nvcc](results/targets/mixed-qkv/sm_75-nvcc.json) | 10.687 | 10.951 | 446.5 | 515.4 | +15.4% |
| [RTX 4090 kvcc](results/targets/mixed-qkv/sm_89-kvcc.json) | 5.180 | 5.170 | 835.6 | 973.2 | +16.5% |
| [RTX 4090 nvcc](results/targets/mixed-qkv/sm_89-nvcc.json) | 5.053 | 5.082 | 834.7 | 952.2 | +14.1% |

We used one sequence, a 128-token [code prompt](fixture.py) and greedy selection on the GPU. Wall time includes CUDA synchronization after the first token and after 64 more steps. Rates divide 64 by median decode time. Four paired warmups precede ten paired trials with alternating order. We keep generating through stop markers. The first-token measurement includes prefill. Graph capture, model load, tokenization and HTTP are outside the timed interval. Every trial is checked against the same GPU's unfused 65-token output. The generated IDs also agree across all six records. The earlier cards used the local 2.15.0 PyTorch build above. These RTX 4090 runs used PyTorch 2.14.0+cu130 in the vLLM environment. Compare paired columns within each row. Timings vary with clock speeds and system activity.

The same records include a synthetic single-layer run at width 896 with 14 query heads, two KV heads and head width 64. Separate projections, grouped projection, and fused normalization with QKV, RoPE and cache writes all produced identical tensors on each tested device. The benchmark measures a warm CUDA graph containing 64 calls, repeated 31 times for each batch size from one to four. These microseconds describe one layer's projection work.

## vLLM 0.35 on RTX 4090

[Worker and prefix records](results/targets/ada-serving) cover the same GGUF with FP16 activations and the original BF16 safetensors using both compilers. The engine reused 432 of 447 input tokens for each of four requests. Greedy outputs matched their cold runs token for token. Four concurrent HTTP calls per case, two streamed, returned Paris. Trace checks identified KUDA paged prefill and decode, plus the mixed projection formats for GGUF. The [serving instructions](../docs/serving.md#vllm-035-on-ada) use a separate environment with vLLM 0.35.0 and PyTorch 2.14.0+cu130.

Run `python benchmarks/ada_serving.py` for offline checks. To repeat the capture use `python benchmarks/ada_serving.py --images images.json --capture new.json --model MODEL` in that environment. For a GGUF file also pass `--tokenizer TOKENIZER_DIR`. To repeat the fusion comparison use `python benchmarks/mixed_qkv.py --model GGUF_FILE --tokenizer TOKENIZER_DIR/tokenizer.json --output new-timing.json`. The [download helper](../examples/fetch_inputs.py) accepts `qwen05b qwen05q4` for this pair.

## Qwen3-8B

The same [128 prompt IDs and 64 fixed continuation IDs](results/titan-v/fixtures/qwen-128.ids) yield 65 next-token predictions and 64 negative log likelihood values per run. The reference columns count matches with stored TITAN V runs. The Q4 differences from llama.cpp are at positions 56 and 57, counting from zero. Confidence scores can differ while the most likely token stays the same.

| Model and compiler | Mean negative log likelihood | TITAN V KUDA | TITAN V llama.cpp |
| --- | ---: | ---: | ---: |
| [Q4_K_M kvcc](results/targets/ada/Qwen3-8B-Q4_K_M-kvcc.json) | 1.314025 | 65/65 | 63/65 |
| [Q4_K_M nvcc](results/targets/ada/Qwen3-8B-Q4_K_M-nvcc.json) | 1.314837 | 65/65 | 63/65 |
| [Q6_K kvcc](results/targets/ada/Qwen3-8B-Q6_K-kvcc.json) | 1.247468 | 65/65 | 65/65 |
| [Q6_K nvcc](results/targets/ada/Qwen3-8B-Q6_K-nvcc.json) | 1.246203 | 65/65 | 65/65 |

Each run also started free generation twice from the same prompt. The 32 greedy tokens agreed across replays and compilers for each model. These small fixtures test reproducibility. They cannot establish general model quality, performance on another GPU, or upstream FlashAttention-3 support.

During the initial suite, one NVCC run exited with SIGSEGV after reporting 273 passed and one optional CPU vLLM skip. WSL recorded the fault in `libcuda` on a PyTorch autograd thread. Three fresh runs (NVCC, kvcc, NVCC) then finished with the same counts and exit status zero. The cause is unresolved. All four model runs finished normally.

## Reproduce

Check the records without a GPU or model weights in a source checkout.

```bash
python benchmarks/verify_targets.py --images-only
python benchmarks/native_device.py
python benchmarks/ada_serving.py
python -m pytest -q tests/test_device_records.py tests/test_mixed_records.py
```

To generate a new capture, start in the project root with `.[gguf,test]` and a CUDA-enabled PyTorch. Set `MODEL` to a [pinned GGUF](results/titan-v/manifest.json) with the original filename. For a split setup, build and inspect on the compiler host and transfer the KUDA checkout, compiler-specific caches and JSON manifests to a compatible Linux runtime. Keep each cache separate and use trusted binaries. File hashes detect changes but cannot establish provenance. A locally built NVCC cubin can differ from a published digest, for example when line information changes.

```bash
for compiler in nvcc kvcc; do
  export KUDA_CACHE="$HOME/.cache/kuda-ada/$compiler"
  python -m kuda.build --arch ada --jobs 2 --compiler "$compiler"
  python benchmarks/verify_arch.py --arch ada --output "$compiler-images.json"
  python -m kuda.doctor --require ada --full
  python benchmarks/native_device.py "local-$compiler.json" --capture \
    --model "$MODEL" --images "$compiler-images.json"
  python -m pytest -q tests
done
```

The lower-level parity runner uses the [installed driver toolchain](../toolchain/README.md). Run from that installation. `--prepare` compiles the reference and probe images. Copy the comparison folder together with matching KUDA test binaries, driver bridge, Python bindings, `src/ops.txt` and `share` files to a compatible machine for `--check`. The second command requires the exact physical GPU and no compiler.

```bash
python tests/parity.py --prepare ./comparison --sm 89
python tests/parity.py --check ./comparison --sm 89 --device 0 --record ./ada-check.json
```

## 中文摘要

RTX 4090 已在 WSL2 上运行两套原生 `sm_89` 内核。FP16、BF16 注意力前向与梯度、分页缓存、W4/W5/W6/W8 投影均通过。底层 86 个生产算子在指定输入上与 NVCC 逐字节一致。Qwen3-8B 的 Q4 和 Q6 在 130 个固定前缀位置上均与 TITAN V 版 KUDA 一致。与 TITAN V 上的 llama.cpp 比较时，Q4 有两处差异，Q6 全部一致。每种量化各自生成的 32 个 token 也在两个编译器间一致。

混合量化的 Qwen2.5-0.5B 使用同一份权重，分别关闭和开启解码融合，逐轮核对全部 65 个生成 token。上表是单卡配对结果。4090 上的 vLLM 0.35.0 还通过了 BF16 和 GGUF 的共享前缀、并发聊天与流式响应测试。四个请求各命中 432 个缓存 token，输入长度均为 447。

最初的一轮 NVCC 测试在打印通过数后发生退出阶段段错误，后续三轮均正常退出，原因仍未查明。这里使用的是官方 PyTorch wheel。实测范围限于 Ada，不能据此推断 Ampere 或 Kepler 的真机表现。
