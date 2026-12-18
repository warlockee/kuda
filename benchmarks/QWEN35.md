# What runs on a 12 GB TITAN V?

[Project](../README.md) · [中文概览](../README.zh-CN.md) · [Paired traces](results/targets/qwen35/inference) · [Local decision report](../deploy/README.md#evaluate-a-routing-target)

**An independent build of upstream llama.cpp already runs dense Qwen3.5-9B on this TITAN V.** Both implementations produced the same short Python answer. The practical question is whether changing the implementation improves the task. For this workload the most useful change was a dedicated three-choice router. A different experiment [enables Qwen2.5-7B AWQ in a pinned vLLM environment](../docs/serving.md#replay-the-titan-v-awq-check).

### Scope

* One TITAN V, 12 GiB reported memory, sm_70, driver 560.94, Ryzen 9 5900X, WSL2 Ubuntu 24.04. The only GPU under comparison in the tables below is the TITAN V. Both paths use the exact same GGUF bytes, token IDs and decision count. The comparison includes engine, compiler, operator, memory and scheduling differences.
* Qwen3.5-9B Q4_K_M from Unsloth and Qwen3.5-0.8B Q4_0 from ggml-org. Both tokenizers have the same SHA-256. See [pinned revisions](../docs/sources.md#checkpoints). The tested models are dense, text-only, batch one with a maximum of 4,096 tokens including output. Keep MoE, vision, audio, tool use, long-context scaling and multi-user serving outside these results.
* The reference is a [clean archive of llama.cpp](https://github.com/ggml-org/llama.cpp/tree/f48d38cc2985ac28cab5e6414623ddaedcee496d) with its upstream CUDA backend and independent C++ harnesses. NVIDIA CUDA 12.0.140, GCC 12, native CPU optimizations, CUDA FA and graphs enabled, NCCL disabled. Checks confirmed 33/33 model layers offloaded for 9B and 25/25 for 0.8B. This does not exclude CPU work or host-mapped memory. The 9B loader also reported a 545.62 MiB CPU-mapped buffer.
* KUDA uses the [hybrid source build of PyTorch 2.16](ADA.md#pytorch-2160-from-source) with kvcc-built native cubins. Some prefill shapes use a PyTorch FP16 matrix operation. The standalone C++ reference is launched with a clean environment and no KUDA, Python or PyTorch libraries. Its harness paths are [generation](llama_runner.cpp) and [sequence reuse](llama_route_prefix.cpp). The two builds use different compilers and runtimes.

## Generation

Resident latency, milliseconds. Each cell shows **llama.cpp → KUDA**. First token includes the input pass and host-visible decision. Decode throughput excludes the first token. Total includes the first decision and the subsequent decode steps. Reported statistics are medians of the individual measurements. Each total is calculated before taking a median. P95 uses inclusive interpolation. See the [adaptive traces](results/targets/qwen35/inference/adaptive).

| Model and input | Measured trials per engine | First ms | Decode tok/s | Total ms | Total P95 ms | Matching top-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 9B, fixed 128 + 64 | 18 | 135.32 → 95.23 | 87.51 → 88.66 | 866.63 → 817.22 | 876.52 → 821.57 | 65/65 |
| 9B, fixed 512 + 64 | 10 | 211.53 → 177.15 | 86.98 → 88.30 | 947.18 → 901.84 | 961.11 → 907.26 | 65/65 |
| 9B, short Python function | 18 | 41.79 → 36.31 | 86.46 → 88.82 | 226.84 → 218.04 | 231.58 → 230.48 | 17/17 |
| 0.8B, fixed 128 + 64 | 10 | 28.95 → 21.94 | 302.14 → 442.44 | 245.03 → 166.75 | 280.83 → 192.33 | 64/65 |

For the fixed inputs the [fixture](fixture.py) repeats a piece of code and prose as needed. One prompt decision plus 64 teacher-forced steps gives 65 decisions. Both implementations take the same next input even if the last prediction differs. The 512-token example contains repeated text. The greedy example uses a separate 26-token prompt, feeds back each prediction and stops at the first end marker. Both returned a `square(n)` function with `return n ** 2` and the same 17 decisions including the stop marker. A single function does not establish general coding quality.

The 0.8B disagreement at zero-based position 31 was between token 60 (`]`) and 906 (`].`). The two KUDA scores tied in FP16 at 22.859375. llama.cpp picked 906 by about 0.01145. The untimed [top-five traces](results/targets/qwen35/inference/quality) retain per-token negative log likelihoods. Perplexity on 64 forced tokens is only a consistency measure for this fixture.

### Cost of the adaptive path

The first table used `model.session(adaptive=True)`. In an independent balanced series [without that option](results/targets/qwen35/inference/packed), the same comparison gave the following results. Each entry includes its own independently measured llama.cpp baseline.

| Model and input | First ms | Decode tok/s | Total ms | Total P95 ms |
| --- | ---: | ---: | ---: | ---: |
| 9B, fixed 128 + 64 | 135.40 → 95.28 | 87.40 → 86.68 | 867.58 → 833.86 | 878.98 → 839.05 |
| 9B, fixed 512 + 64 | 211.75 → 314.86 | 86.90 → 81.56 | 948.11 → 1099.39 | 958.63 → 1103.97 |
| 9B, short Python function | 41.84 → 51.20 | 86.62 → 88.63 | 226.56 → 231.78 | 233.71 → 234.05 |
| 0.8B, fixed 128 + 64 | 23.20 → 21.59 | 317.38 → 411.06 | 224.80 → 177.31 | 256.69 → 194.31 |

* On the long prompt, the packed path took about 16% longer than its reference. Adaptive prefill temporarily expands one qualifying weight matrix to FP16 before a PyTorch linear operation. It increased the recorded peak live PyTorch allocations from 5,594 to 5,770 MiB. These peaks are allocator measurements from the second process of each policy. They omit driver, runtime, other process and reserved memory. The policies also differ in attention and short projections. This comparison cannot assign all changes to one kernel.
* Variation matters. On the greedy task, the two adaptive KUDA first-token medians were 48.54 and 31.64 ms versus 41.72 and 41.88 ms for llama.cpp. KUDA lost one of the two process comparisons. The aggregate 3.9% reduction in total time is weak evidence for the next workload. The fixed 128-token run was steadier, with total medians of 817.26 and 817.10 ms versus 869.06 and 864.41 ms.
* For each generation fixture the two engines ran sequentially in the order llama.cpp, KUDA, KUDA, llama.cpp. The 128-token 9B and greedy tasks use three warmups and nine measured trials per process. The remaining two use two warmups and five trials. Timing excludes checkpoint validation, loading, initial graph capture, tokenization, detokenization and network. Process boundaries matter when interpreting a pooled quantile. Two launches cannot establish a general speedup or a population confidence interval.

## Three-way support routing

[Source](hybrid_routes.py) · [Raw observations](results/targets/qwen35/inference/routes) · [Try the decision report](../deploy/README.md#evaluate-a-routing-target)

Each input is one of 24 hand-written tickets, 12 English and 12 Chinese, distinct from the three demonstrations. Both models and all five methods received the same query IDs on their corresponding tokenizer. Both engines choose the largest of three logits for `billing`, `technical` or `sales`. Each table entry is **median / P95 milliseconds**. The timer spans restoration or full prompt evaluation through the host-visible choice. Tokenization, staging the common prefix once per process, graph capture, loading and queueing are excluded. The reference uses its full output logits and CPU selection. The specialized KUDA graph returns only three scores.

| Method | 0.8B Q4_0 | 9B Q4_K_M |
| --- | ---: | ---: |
| llama.cpp, full prompt | 24.28 / 41.71 | 148.71 / 152.45 |
| KUDA, full prompt | 21.08 / 43.45 | 143.31 / 144.03 |
| llama.cpp, copy saved sequence | 13.46 / 17.54 | 37.19 / 44.84 |
| KUDA, restore prefix | 24.37 / 55.60 | 47.28 / 62.90 |
| KUDA, restore, replay graph and project three rows | 5.10 / 5.20 | 29.21 / 29.72 |

The reuse configurations share 130 instruction tokens. The 32-token suffix bucket covered all 24 examples. For longer suffixes the router falls back to ordinary prefix restoration, which was slower than copying the saved llama.cpp sequence on both models. Do not extrapolate the graph results to arbitrary lengths, multi-turn chat, server throughput, or open-ended generation. The graph and output specialization were measured together.

Two independent processes per method ran in opposite method order. Each used one warmup pass and three measured passes through the same 24 items. That yields 144 timings and **24 distinct questions** per model and method. All five methods made the same decisions. 9B got all 24 right. 0.8B got 22 right and missed indices 10 and 20 (zero based). These small synthetic cases are an integration check. Use an independent evaluation set, review low-frequency classes and account for the cost of a false routing decision.

## How the Qwen3.5 path works

1. [The loader](../src/kuda/qwen35.py) checks a dense `qwen35` layout. Three recurrent layers alternate with one full-attention layer. The 0.8B layout has 24 layers and the 9B layout has 32. Compact GGUF codes and coefficients survive repacking, including separate [Q5_K scale and minimum metadata](../docs/operators.md).
2. [Recurrent layers](../src/kuda/csrc/hybrid.cu) keep three convolution-history rows and FP32 Gated DeltaNet state. Full attention uses normalized 256-wide heads, 64 rotated dimensions, a sigmoid output gate and an FP16 KV cache. [Decode partitions](../src/kuda/csrc/hybrid_split.cu) merge FP32 softmax statistics. These are dedicated kernels for the two text layouts.
3. [Short WMMA projections](../src/kuda/csrc/hybrid_mm.cu) handle selected 5–32 row shapes. At 192 or more input rows, adaptive projections with at least 256 output rows can use a temporary FP16 matrix. The default packed mode remains available for tighter memory budgets.
4. [The router](../src/kuda/routing.py) saves the recurrent state, reuses immutable KV prefix storage and verifies the entire prefix at token level. The captured path right-pads a suffix and selects the last real hidden state. Later padded entries cannot affect an earlier causal decision. They do change the final recurrent state, so every replay restores it first. Each session is mutable, single-stream and serial. Do not share it concurrently.

### What happens when tickets get longer?

After the short sample, we wrote [18 additional tickets](fixtures/route-mixed.jsonl) evenly split across the three labels and two languages. Six suffixes were 44–49 tokens long. We used this set during kernel development. We then froze the schedule and wrote a separate [36-ticket challenge](fixtures/route-challenge.jsonl), including multi-issue messages and longer descriptions. No truncation or length filtering. All sets are hand-written, with no evidence about real customer traffic.

The table reports **P50 / P95 in milliseconds** for Qwen3.5-9B Q4_K_M on the same TITAN V. The graph column counts eligible unique requests. The last column is the maximum live allocation reported by PyTorch across the two KUDA processes in MiB. Each row uses a newly measured llama.cpp comparison. All decisions were stable and correct on these two small sets.

| Set and policy | Reused tokens on both sides | Graph coverage | llama.cpp | KUDA | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| [18 standard](results/targets/qwen35/inference/mixed) | 130 | 12/18 | 42.19 / 61.75 | 29.15 / 59.08 | 5,559 |
| 18 tiled | 133 | 18/18 | 37.37 / 53.46 | 26.36 / 32.97 | 7,295 |
| [36 standard](results/targets/qwen35/inference/challenge) | 130 | 12/36 | **52.67** / 131.45 | 56.07 / 87.00 | 5,576 |
| 36 tiled | 133 | 31/36 | 48.23 / 131.13 | 32.81 / 86.71 | 7,304 |

* The extended prefix includes the same three constant user-header tokens on both sides. The full input token IDs, checkpoint and candidate tokens are unchanged. The baseline improves too. Compare within each row. Cross-row differences reflect several changes at once.
* The [tiled schedule](../src/kuda/_routing_tiles.py) retains a second copy of the large Q4_K gate/up projections in 64-weight stripes. The [WMMA kernel](../src/kuda/csrc/router_mm.cu) keeps the exact integer codes and group coefficients. Each suffix uses the smallest fitting bucket of 32, 48 or 64 tokens. Causal evaluation selects the real last token before padding. Each call first restores the saved state. Longer suffixes use ordinary prefix reuse and the full output projection. A complete prompt must fit 512 tokens.
* The tiled mode used about 1.7 GiB more live PyTorch memory. Driver allocations, allocator reservations and other processes can increase the actual requirement. It is opt-in. Budget memory and check peak use before trying it, especially on display GPUs.
* Each pair ran llama.cpp, KUDA, KUDA, llama.cpp with a warmup pass followed by three timed passes in each process. That gives 108 or 216 timed decisions per engine. The thermally gated protocol and timing boundaries are the same as above. The 36-ticket standard median favors llama.cpp. Five extended suffixes still exceed 64 tokens, with a KUDA P95 of 88.87 ms in that subgroup. The 36-ticket tiled result misses a 35 ms target despite a 32.81 ms median.
* The [local assessment](../deploy/README.md#evaluate-a-routing-target) uses each individual process for the P95 limit. At a minimum of 95% correct and a maximum P95 of 35 ms, only tiled KUDA passed on the 18 additional tickets. Neither engine passed the longer challenge. Set a target before measuring your own workload.

To reproduce the additional paired runs after preparing the models and standalone reference, use a new directory. On WSL2 add `--library-dir /usr/lib/wsl/lib` when needed.

```bash
python benchmarks/run_hybrid.py models local/llama70 local/routing-samples --suites mixed challenge
python benchmarks/verify_hybrid.py --root local/routing-samples --suites mixed challenge
```

### Cross-device checks

[Independent device traces](results/targets/qwen35/inference/devices) and the TITAN V packed run cover sm_70, sm_75 and sm_89 using nvcc and kvcc. On 9B, the 65 fixed decisions and 17 greedy decisions matched across the recorded devices. The local TITAN V and RTX 2080 used PyTorch `2.16.0+ku129.multi.kv135`. The RTX 4090 used `2.16.0+cu132`. These compare KUDA outputs in packed mode. They provide no llama.cpp performance comparison on either RTX device. The [target manifests](results/targets/qwen35) record 11 modules × 6 architectures × 2 compiler paths. The three Ampere targets have static checks only. No AMD or physical Kepler execution is included.

## Verify on a CPU

From the repository root with Python 3.10 or newer, no optional packages needed.

```bash
python benchmarks/verify_hybrid.py
python benchmarks/verify_hybrid.py --json
python benchmarks/replay_awq.py --output demo.html
python benchmarks/pilot.py --recorded --variant 9B --min-accuracy 95 --p95-ms 35 --out local/example
```

The verifier checks the published input and native image identities, harness checksums, layer counts, telemetry links, token decisions, per-position scores, run order and medians. It validates the recorded AWQ demo separately from the two serving benchmarks. The interactive replay reconstructs the one-minute experiment from measured events. It starts no engine. These are consistency checks of the supplied observations. A new trial requires physical hardware. An independently linked harness may have a different checksum due to its runpath and toolchain. Treat its data as a new experiment. Never replace a published hash just to pass a replay check.

### Build the independent baseline

Our reference host used `/usr/bin/nvcc` 12.0.140, system GCC and G++ 12, CMake and Ninja. Supply absolute paths to the latter two. The [script](build_hybrid_baseline.sh) archives the pinned revision into a new directory and configures a release build with three compile jobs. `-D_AMXTILEINTRIN_H_INCLUDED` keeps an incompatible GCC 12 AMX intrinsic header out of that old CUDA frontend on this AMD host. This host-specific recipe may require adjustment on another toolchain. The comparison used a separate CUDA 12.9-compatible KUDA setup.

```bash
mkdir -p local
git clone https://github.com/ggml-org/llama.cpp local/llama.cpp
bash benchmarks/build_hybrid_baseline.sh local/llama.cpp local/llama70 \
  "$(command -v cmake)" "$(command -v ninja)" 70
```

The last argument is a single SM number. The baseline includes a [manifest](results/targets/qwen35/baseline.json) of reference binaries, shared libraries, core build flags and the count of checked upstream source files. No third-party source tree or binaries are bundled. For an independent sanity check use the reference's own `build/bin/llama-simple` on the same file after setting the loader paths for its CUDA installation. The in-tree C++ harnesses link unmodified upstream shared libraries and provide matched requests and measurements.

### Reproduce on an idle TITAN V

Use the [KUDA build guide](../docs/build.md) for a compatible PyTorch and native kernels. Use a clean checkout of the reviewed revision, model extras, GGUF and the matching `KUDA_CACHE`. The pinned download is about 6.3 GB in total. Use a private local path, with free memory and adequate cooling. Set the correct physical GPU index. On native Linux omit `--library-dir /usr/lib/wsl/lib`.

```bash
python examples/qwen35_inputs.py 0.8B
python examples/qwen35_inputs.py 9B
python examples/qwen35_inputs.py 9B --offline
python -m kuda.doctor --require 70 --full
python benchmarks/run_hybrid.py models local/llama70 local/replica \
  --gpu 0 --library-dir /usr/lib/wsl/lib
python benchmarks/score_hybrid.py models local/llama70 local/replica \
  --gpu 0 --library-dir /usr/lib/wsl/lib
```

The [timing launcher](run_hybrid.py) uses a fresh directory and process for each comparison arm. It starts a trial at or below 62 °C and samples `nvidia-smi` about twice per second. It aborts on a thermal slowdown flag, 85 °C or timeout. The 52 published arms contain 1,259 sensor samples, with a maximum of 75 °C. These are board observations around entire processes, including setup. Do not use sampled power as per-token energy or as a whole-machine saving. The [second command](score_hybrid.py) collects untimed numerical traces for both policies.

For a shorter check use `--suites routes` on the timing launcher with a new directory. For a decision on local data, use [the pilot](../deploy/README.md#evaluate-a-routing-target). Keep the published traces and new machine results separate. The official AWQ path requires a different environment and its [own launcher](../docs/serving.md#replay-the-titan-v-awq-check).

## 中文结论

原版 llama.cpp 已经能在这张 12 GB TITAN V 上运行 Qwen3.5-9B。相同输入下，KUDA 自适应模式在 128 与 512 个输入 token 的固定任务上分别将总耗时降低约 5.7% 和 4.8%。不展开权重的路径在长输入上落后约 16%。代码任务两次启动的首个预测耗时差异明显，暂不外推。

在 24 个中英文工单上，9B 两边都答对 24 条。两边复用前缀，llama.cpp 的 P95 为 44.84 ms。KUDA 仅恢复前缀时为 62.90 ms，加入图回放和三候选投影后为 29.72 ms。0.8B 的优化路径达到 5.20 ms，但两边都只答对 22 条。复测时先定业务门槛，保留失败样本，区分独立问题与重复计时。
