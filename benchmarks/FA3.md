# FlashAttention 3 interface checks on three GPUs

[中文](FA3.zh-CN.md) · [API](../docs/fa3.md) · [Reproduction commands](FA3-REPRODUCE.md) · [Raw records](results/fa3)

**On a 12 GB TITAN V, Qwen3-8B Q6_K answered a question submitted after a 40,896-token document.** The standalone decoder used a 40,960-slot E4M3FN cache and chunked prefill. It peaked at 9,935 MiB of live PyTorch allocations. Changing exactly one city token changed its answer from Oslo to Rome. [Q4_K_M](results/fa3/context-q4-40960-fp8.json) and [Q6_K](results/fa3/context-q6-40960-fp8.json) both passed. This pair checks capacity and a specific retrieval behavior. Broader long-context accuracy remains open.

[llama.cpp](https://github.com/ggml-org/llama.cpp/tree/f48d38cc2985ac28cab5e6414623ddaedcee496d) also passed both 40K questions with both weights on TITAN V. KUDA's compatibility advantage here is specific to another workload. The default vLLM 0.19.1 AWQ loader rejected this GPU, while KUDA served Qwen2.5-7B-Instruct-AWQ through that engine. The two results address different versions, model formats and APIs.

```bash
# From the checkout, no GPU or third-party Python packages required
python -S benchmarks/verify_fa3.py
python -S benchmarks/fa3_report.py kuda-fa3.html
python -S benchmarks/replay_awq.py --fa3 --output awq-demo.html
```

Open `awq-demo.html` to replay [one minute of the TITAN V experiment](results/awq-fa3). This separate recording includes verification of the checkpoint, the loader message, a live answer, engine traces and GPU readings. Its five-trial results are independent of the [two-launch comparison](#vllm).

The offline report includes both compilers, both languages, all measured shapes, trial distributions and negative results. Use `--show` on the verifier to print medians. The [reproduction guide](FA3-REPRODUCE.md) distinguishes archived evidence, a new CPU reference check and cross-machine tensor replay.

## What ran

| Task | Hardware and software | Boundary |
| --- | --- | --- |
| Six Python entry points | TITAN V, RTX 2080 and RTX 4090, each with NVCC and KVCC images | KUDA implementations with the pinned argument order and defaults. No upstream ABI or device capability changes. |
| Upstream control | RTX 4090, CUDA 12.9 extension, SM8x path | A reduced build from the upstream Hopper directory. No H100 or H200 result. |
| Kernels and numerical replay | PyTorch 2.16.0 source build with CUDA 12.9 on the first two GPUs, 2.16.0+cu132 on RTX 4090 | Same inputs, independent CPU FP64 reference. GPU, driver and host environments differ. |
| Models and standalone KV | Qwen3-8B Q4_K_M and Q6_K, Whisper-small on TITAN V | CUDA graphs, resident weights. Loader and tokenizer overhead excluded unless stated. |
| Serving | Qwen2.5-7B-Instruct-AWQ on TITAN V and RTX 4090, additional 0.5B checks including RTX 2080 | Separate vLLM environments. No comparison of absolute speeds across hosts. |

The [pinned upstream interface](https://github.com/Dao-AILab/flash-attention/blob/0d0376354223f4be5ce48fb373f44753164431f9/hopper/flash_attn_interface.py) supplies the function signatures. The [upstream API guard](https://github.com/Dao-AILab/flash-attention/blob/0d0376354223f4be5ce48fb373f44753164431f9/hopper/flash_api_stable.cpp#L779-L790) rejected all four probes on [Volta](results/fa3/probe-nvcc-70.json) and [Turing](results/fa3/probe-nvcc-75.json). On [Ada](results/fa3/probe-nvcc-89.json) that build accepted FP16 and BF16 and rejected the asymmetric QV and E4M3FN probes. The same KUDA probes passed on all three cards. FP8 was disabled in the control build. [Hopper's asynchronous execution model](https://tridao.me/blog/2024/flash3/) uses hardware facilities absent from the older GPUs.

KUDA implements its own tiled softmax, grouped reads and split merge. On Volta it uses FP16 tensor cores with FP32 accumulation on tiled FP16 and expanded E4M3FN inputs. BF16 storage uses FP32 math where native BF16 is unavailable. The [adapter](../src/kuda/flash_attn_3.py) has its own restrictions on shapes, gradients, graph capture, cache writes and scheduler metadata. The [automatic route](../src/kuda/flash_attn_auto.py) can choose a matching installed upstream module for eligible ordinary dense inference. This policy checks capabilities, with no timing-based selection.

## Numerical comparison

The [reference capture](results/fa3/reference.json) recorded 40 cases on RTX 4090. Each of six KUDA device/compiler pairs replayed all 40 against those outputs and FP64. The 240 replays cover FP16 and BF16, dense, packed, variable length, split, combine, cache, paged and selected first derivatives. The probe and unit tests cover additional features unavailable in the reference. A reused fixture across six builds counts as six executions.

| Maximum absolute difference from the upstream capture | Output | Input gradients | FP32 log-sum-exp |
| --- | ---: | ---: | ---: |
| FP16 | 0.000977 | 0.000977 | 0.00000597 |
| BF16 | 0.007813 | 0.007813 | 0.00000549 |

Values are rounded upward. The elementwise test uses `absolute_error ≤ tolerance × (1 + |reference|)`, with 0.003 for FP16, 0.02 for BF16 and 0.00005 for log-sum-exp. The worst observed fractions of the budget were 19.38% against the upstream capture and 12.99% against CPU FP64. The raw stream is 5,052,096 bytes. Its SHA-256 is recorded in `reference.json`. No upstream library, model weights or tensor payload is embedded in the Git archive.

To [try another card without a model](FA3-REPRODUCE.md#check-another-gpu-without-a-model), build just the two attention modules and compare against CPU FP64. The standalone summary keeps independent observations separate from these three devices.

## Attention in isolation

Median microseconds per call within one 16-call graph, 11 samples, batch 1, FP16 and NVCC images. These results reuse inputs. Individual graph submissions and synchronized eager blocks are available in the report.

| GPU | Shape | Previous KUDA | KUDA FA3 | Upstream control |
| --- | --- | ---: | ---: | ---: |
| [TITAN V](results/fa3/inside-nvcc-70.json) | Causal 1,024, H32/KV8, D128 | 515.01 | 320.19 | Rejected |
| [RTX 2080](results/fa3/inside-nvcc-75.json) | Same | 771.50 | 421.76 | Rejected |
| [RTX 4090](results/fa3/inside-nvcc-89.json) | Same | 151.22 | 109.37 | 75.40 |
| RTX 4090 | Causal 128, H8/KV2, D64 | 15.17 | 5.82 | 15.68 |
| TITAN V | Fixed KV 2,048, H32/KV8, D128 | 60.86 | 31.30 | Rejected |
| RTX 4090 | Same | 21.56 | 10.94 | 20.66 |

On [TITAN V with KVCC](results/fa3/inside-kvcc-70.json), a 1,024-token H8/KV2 D128 E4M3FN call took 274.88 µs versus 7,319.87 µs for the generic row implementation and 161.47 µs for pre-expanded FP16. The last case excludes expansion and uses twice the input bytes. A 64+256 QV call took 309.18 µs versus 4,843.46 µs for generic rows. For ordinary FP16 at D128, the plain, register-prefetch and double-buffer controls took 205.06, 200.26 and 211.52 µs. The specialized path took 161.60 µs. The double-buffer variant stays an experimental control.

## Qwen3 and llama.cpp on TITAN V

Only prompt attention changes between the two KUDA columns. Both use KVCC here. The first table gives median milliseconds to the first greedy decision plus the next 64 fixed-input decisions. Each cell is a median of 12 total times. The [interactive report](fa3_report.py) separates first-token and continuation times and offers NVCC as well.

| Model | Prompt tokens | Prior KUDA | KUDA FA3 | llama.cpp backend greedy | llama.cpp CPU decision |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Q4](results/fa3/model-kvcc-q4.json) | 128 | 710.59 | 710.16 | 804.17 | 808.41 |
| Q4 | 1,024 | 1,201.50 | 1,194.49 | 1,073.50 | 1,075.66 |
| Q4 | 2,048 | 1,742.51 | 1,722.68 | 1,514.28 | 1,506.80 |
| [Q6](results/fa3/model-kvcc-q6.json) | 128 | 866.09 | 864.98 | 940.51 | 943.63 |
| Q6 | 1,024 | 1,302.98 | 1,297.44 | 1,188.78 | 1,195.14 |
| Q6 | 2,048 | 1,795.64 | 1,776.04 | 1,588.73 | 1,584.76 |

The new KUDA path preserved all 65 top choices on each fixed input. The improvement in one attention kernel translates into a much smaller change for the whole model. Compiler choice also matters. At 2,048 prompt tokens the NVCC Q4 total changed from 1,537.88 to 1,523.88 ms. Both llama.cpp controls used GPU inference. Their sampling paths, host threads and cache geometry are documented [here](FA3-REPRODUCE.md#qwen3-8b-and-whisper-on-titan-v).

**Free generation.** For a 49-token request to produce a JSON array of integers 1 through 24, all three paths emitted exactly the same 88 IDs including the stop token. Throughput below uses 87 post-first-token decisions divided by the median decode time. The total includes the first token. This is one short structured task.

| Model | Path | First decision, ms | Decode, tok/s | Total, ms |
| --- | --- | ---: | ---: | ---: |
| [Q4](results/fa3/sampler-q4.json) | Prior KUDA | 53.00 | 101.97 | 906.03 |
| Q4 | KUDA FA3 | 52.79 | 102.22 | 903.87 |
| Q4 | llama.cpp backend greedy | 56.44 | 95.46 | 967.86 |
| [Q6](results/fa3/sampler-q6.json) | Prior KUDA | 94.64 | 81.29 | 1,164.90 |
| Q6 | KUDA FA3 | 94.53 | 81.22 | 1,165.60 |
| Q6 | llama.cpp backend greedy | 57.59 | 77.86 | 1,174.83 |

**Routing.** Both Q4 and Q6 got all 54 tickets correct on the two constrained three-label fixtures with prior KUDA, FA3 and llama.cpp. In the 36-ticket challenge, median Q4 individual request latency over two passes was 136.71, 136.06 and 147.47 ms respectively. The [Q4](results/fa3/llama-q4.json) and [Q6](results/fa3/llama-q6.json) files include every decision. This test does not estimate real ticket accuracy or speculative decoding speed.

### What changes when answers are unconstrained?

We fixed [16 English and Chinese questions](fa3_quality.py) before running the comparison. Each method generated its own answers from identical prompt IDs, with greedy selection and a 48-token limit. Text scoring trims only surrounding whitespace. Structured answers must contain a single JSON value with the expected keys, types and values. An unfinished explanation can therefore fail even if it contains the right number.

| Path | Q4 correct | Q4 same IDs | Q6 correct | Q6 same IDs |
| --- | ---: | ---: | ---: | ---: |
| llama.cpp, backend greedy | 10/16 | 15/16 | 12/16 | 15/16 |
| Prior KUDA prefill and decode | 10/16 | 16/16 | 12/16 | 16/16 |
| FA3 prefill, prior decode (reference) | 10/16 | 16/16 | 12/16 | 16/16 |
| FA3 prefill and FP16 decode | 10/16 | 16/16 | 12/16 | 16/16 |
| FA3 prefill and FP8 decode | 11/16 | 13/16 | 12/16 | 16/16 |

The [Q4](results/fa3/answers-q4.json) and [Q6](results/fa3/answers-q6.json) controls missed the same English arithmetic, routing, string-reversal and sequence prompts. Q4 also missed a Python sum and returned a JSON object where the Chinese sorting question required an array. llama.cpp differed in Q4 JSON spacing and the wording of the unfinished Q6 arithmetic answer. FP8 changed three Q4 answers, fixing the sequence. This small regression set cannot establish a quality gain.

We also fed back the reference continuation, excluding the first decision with shared prompt logits. FP16 agreed on 187/187 [Q4](results/fa3/quality-q4.json) and 183/183 [Q6](results/fa3/quality-q6.json) choices. FP8 agreed on 184/187 and 183/183, with mean forward KL of 0.00942 and 0.00167 nats per position. Both free generation and continuation replay include generated stop tokens.

Separately, [Transformers generation](../examples/fa3_transformers.py) on TITAN V and RTX 2080 produced the same greedy IDs as PyTorch SDPA on the default capital question for Qwen3-0.6B, Qwen2.5-0.5B-Instruct and TinyLlama-1.1B-Chat-v1.0. Transformers 4.57.6 made 84, 48 and 176 KUDA calls respectively per GPU in strict mode. This checks integration for one unpadded FP16 request per model and GPU.

## Whisper-small on TITAN V

[KVCC results](results/fa3/model-kvcc-whisper.json) in milliseconds, 12 warm trials. FA3 changes encoder attention only. The timing scopes overlap. Each waveform produced identical transcript tokens with both paths.

| Waveform | Encoder and cross KV before → after | Waveform to text before → after | Errors |
| --- | ---: | ---: | ---: |
| English, 11.0 s | 14.65 → 13.02 | 88.01 → 87.17 | 0 of 22 words |
| Mandarin, 4.204 s | 14.62 → 13.05 | 67.97 → 65.83 | 0 of 13 characters |

These are two short clips, with no streaming, TTS or production ASR quality claim. See [NVCC results](results/fa3/model-nvcc-whisper.json) and [audio sources](../docs/sources.md).

## KV memory and decode

The three KUDA runs use identical FA3 prompt logits with KVCC images. They vary the cache read path. The [Q4](results/fa3/cache-q4-8192.json) and [Q6](results/fa3/cache-q6-8192.json) llama.cpp controls use the same GGUF bytes and input IDs with their own prefill and GPU greedy sampler. All reserve 8,192 slots. Rates below are 64 fixed decode steps per median elapsed second, excluding prefill and rewind. Each engine ran its variants in forward and reverse order with 12 timed trials per cell. These are separate sessions on one GPU.

| Model | Cached tokens | Prior KUDA | FA3 FP16 | FA3 FP8 | llama.cpp FP16 | llama.cpp Q8_0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Q4](results/fa3/kv-q4-2048.json) | 2,048 | 91.48 | 93.29 | 83.64 | 90.26 | 87.77 |
| [Q4](results/fa3/kv-q4-8128.json) | 8,128 | 68.62 | 75.72 | 65.21 | 80.44 | 80.07 |
| [Q6](results/fa3/kv-q6-2048.json) | 2,048 | 74.43 | 75.52 | 68.87 | 75.03 | 73.07 |
| [Q6](results/fa3/kv-q6-8128.json) | 8,128 | 58.59 | 63.68 | 55.98 | 67.40 | 67.42 |

Units are tok/s. KUDA FA3 FP16 led at 2,048 while llama.cpp led at 8,128. Small gaps such as Q6 at 2,048 may be noise. FP16 KV used 1,152 MiB in both engines. KUDA E4M3FN used 576 MiB and packed the query as well. llama.cpp Q8_0 used 612 MiB including block scales. On these repeated-code inputs all five paths agreed on 64/64 top choices. Within KUDA, the largest absolute logit change was 29.13 for FP8 even though mean KL stayed below 0.000011 nats. Check free-running behavior on representative prompts.

**Capacity.** At 40,960 slots, Q6 uses 6,441.93 MiB of resident model allocations plus 2,880 MiB of FP8 KV. A 1,024-token chunk size bounds projection and attention scratch space. The prompt's hidden states and one layer of FP16 K/V remain live. The question adds 33 tokens after prefill. Each response populated 40,931 slots including the document. The same decoder with full FP16 KV would need at least 12,521 MiB for resident weights, KV and prompt hidden states alone, above the device's 12,288 MiB. This is a lower bound. No FP16 run was attempted at that capacity. Other engines can use different allocations.

[llama.cpp Q4](results/fa3/cache-q4-40960.json) and [Q6](results/fa3/cache-q6-40960.json) kept 37/37 layers on TITAN V and used 3,060 MiB for Q8_0 K/V at the same 40,960 slots. Both returned the expected city on both documents, with identical answer IDs to KUDA. The difference of 180 MiB concerns the cache alone. Allocator accounting across engines is different. The 512-token llama.cpp submissions and 1,024-token KUDA chunks included cooling checks, so this comparison excludes prefill timing.

### Choosing a split count

We tested reads from four independent layers with 32 query heads, eight KV heads and width 128. Three cards, two compilers, two precisions, four lengths and 14 partition counts give 672 combinations. The largest absolute difference from FP64 on the stored values was 0.001904, rounded up. This check excludes the loss from quantizing to FP8.

The table gives the winning split counts by median per-layer read time at 8,128 cached tokens, with 11 trials per combination. At 256 tokens, for example, all four RTX 4090 configurations favored 16 splits.

| GPU | KVCC FP16 | KVCC FP8 | NVCC FP16 | NVCC FP8 |
| --- | ---: | ---: | ---: | ---: |
| TITAN V | [20](results/fa3/splits-kvcc-70.json) | 20 | [30](results/fa3/splits-nvcc-70.json) | 20 |
| RTX 2080 | [10](results/fa3/splits-kvcc-75.json) | 40 | [16](results/fa3/splits-nvcc-75.json) | 40 |
| RTX 4090 | [32](results/fa3/splits-kvcc-89.json) | 32 | [32](results/fa3/splits-nvcc-89.json) | 32 |

**Whole-model check on TITAN V.** For each compiler and precision, we chose the candidate above before timing either model. The automatic policy chose 16. Both sessions used 1,024-token prefill chunks and had identical prompt logits and prefix bytes. We tested 8,128 cached tokens, then rewound to 2,048. The two paths took turns going first, six times each in randomized order. Rates in tok/s use the median of 12 times per path for the same 64 fixed steps. Wins count pairs where the candidate took less time.

| Compiler | Weights | KV | Splits | 2,048 | Wins | 8,128 | Wins |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| KVCC | Q4 | [FP16](results/fa3/paired-kvcc-q4-fp16.json) | 16 → 20 | 93.14 → 94.35 | 11/12 | 75.72 → 79.17 | 12/12 |
| KVCC | Q4 | [FP8](results/fa3/paired-kvcc-q4-fp8.json) | 16 → 20 | 84.00 → 85.55 | 11/12 | 65.32 → 69.59 | 11/12 |
| KVCC | Q6 | [FP16](results/fa3/paired-kvcc-q6-fp16.json) | 16 → 20 | 75.62 → 76.23 | 11/12 | 63.57 → 65.95 | 10/12 |
| KVCC | Q6 | [FP8](results/fa3/paired-kvcc-q6-fp8.json) | 16 → 20 | 69.40 → 70.45 | 11/12 | 56.18 → 59.18 | 12/12 |
| NVCC | Q4 | [FP16](results/fa3/paired-nvcc-q4-fp16.json) | 16 → 30 | 95.02 → 95.88 | 11/12 | 79.99 → 83.57 | 11/12 |
| NVCC | Q4 | [FP8](results/fa3/paired-nvcc-q4-fp8.json) | 16 → 20 | 86.87 → 88.16 | 10/12 | 71.43 → 74.45 | 10/12 |
| NVCC | Q6 | [FP16](results/fa3/paired-nvcc-q6-fp16.json) | 16 → 30 | 76.44 → 76.59 | 8/12 | 66.15 → 68.45 | 10/12 |
| NVCC | Q6 | [FP8](results/fa3/paired-nvcc-q6-fp8.json) | 16 → 20 | 70.37 → 71.10 | 9/12 | 59.83 → 61.77 | 9/12 |

The alternatives won 167 of 192 timed pairs. All 1,024 top-1 choices matched. The largest per-case mean KL was 0.00000611 nat, rounded up, even though one absolute logit difference reached 21.80. This comparison holds the cache precision fixed. The earlier FP8 quality test changes precision and lets the model generate freely.

These timings exclude prefill, graph capture and rewind. The standalone KV table above used different runs with unchunked prefill. The default remains automatic. To try Q4 with NVCC under these settings, use `kuda.console` with `--capacity 8192 --fa3-kv fp16 --fa3-kv-splits 30 --prefill-chunk-size 1024`. Retest with your own prompts.

### Alternating KUDA and llama.cpp

Can launch order explain the gap? On TITAN V we took the 30-split NVCC configuration selected by the FP16 read sweep and alternated it with llama.cpp. Each pair uses fresh processes with just one engine on the GPU. Each engine goes first twice per model. The 8,192 slots use 1,152 MiB of FP16 KV in either engine. Both receive the same GGUF bytes, 8,128 repeated-code prompt tokens and 64 fixed continuation tokens. All eight launches for each model agree on the first prediction and all 64 subsequent top choices.

| Weights | llama.cpp tok/s | KUDA FA3 tok/s | Rate change | Faster KUDA launches | Rate change by pair |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Q4](results/fa3/crossover-q4.json) | 80.31 | 83.49 | +3.97% | 4/4 | +3.37% … +4.79% |
| [Q6](results/fa3/crossover-q6.json) | 67.46 | 68.56 | +1.63% | 4/4 | +1.42% … +1.95% |

Each launch has two warmups and six timed trials. Each pooled rate divides 64 by the median seconds over 24 trials. The last two columns compare the median times of adjacent launches and show the range of rate changes relative to llama.cpp. Percentages use unrounded times.

The loop includes GPU greedy selection and the host reading each choice. Loading, prompt processing, graph capture and cache rewind are outside the clock. KUDA uses 1,024-token chunks and two host threads. llama.cpp uses 512-token chunks and 12 host threads. This [order check](FA3-REPRODUCE.md#alternating-engines) reuses the tuning input. Longer fixed prompts in the earlier end-to-end tests favored llama.cpp. Free generation and first-token latency need separate measurements.

## vLLM

With the same [Qwen2.5-7B-Instruct-AWQ checkpoint](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ/tree/b25037543e9394b818fdfca67ab2a00ecc7dd641), the default vLLM 0.19.1 AWQ loader rejected TITAN V because it requires sm_75. KUDA's AWQ loader and attention plugin completed both schedules. The RTX 4090 vLLM 0.35.0 default logs identified FlashAttention 2. The separately built upstream FA3 control above only participates in operator tests and numerical replay.

| GPU | Backend | Single, tok/s | Four staggered, tok/s |
| --- | --- | ---: | ---: |
| TITAN V | Default AWQ | Rejected | Rejected |
| TITAN V | Prior KUDA | 89.31 | 147.30 |
| TITAN V | KUDA FA3 | 89.50 | 146.31 |
| RTX 4090 | Default | 131.68 | 214.45 |
| RTX 4090 | Prior KUDA | 127.09 | 204.40 |
| RTX 4090 | KUDA FA3 | 129.05 | 201.78 |
| RTX 4090 | KUDA FA3 with engine AWQ | 134.30 | 217.94 |

[Raw serving evidence](results/fa3/vllm.json) includes two independent sessions per configuration in mirrored order, each with two warmups and seven timed samples. Rates use 32 or 78 output tokens divided by the pooled median engine wall time, including prefill and scheduling. Loading, tokenization and HTTP are excluded. The context limit is 256. The four arrivals at steps 0, 4, 8 and 16 generate 32, 10, 20 and 16 tokens. Output sequences match across routes. The small differences do not establish a general speedup. The device samples taken between batches cannot measure energy per token.

With `--fa3` the vLLM plugin switches short paged reads with up to four query positions and head width 64 or 128. Longer prefill chunks use the previous implementation. The 7B service uses FP16 pages. The standalone FP8 cache is separate. All 28 HTTP answers across seven four-request checks returned Paris, including 14 streamed responses. These short loopback checks cover 7B AWQ and 0.5B BF16 and Q4, with the latter two run on RTX 4090 under each compiler. Separately, the 0.5B cold and warm tests reused 432/447 input tokens and retained identical output IDs on three GPUs.

The [8K check](../integration/check_fa3_prefix.py) submits two 8,157-token requests in a controlled order. It changes a single token at zero-based position 2,739. With 16-token pages, the correct reusable prefix after the change is 2,736 tokens. When both requests return in reverse order each can reuse 8,144 tokens. Across four paths on two GPUs, all 20 responses matched the corresponding cold-cache output IDs including the stop token.
