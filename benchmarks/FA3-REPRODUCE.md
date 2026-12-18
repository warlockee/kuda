# Reproducing the FA3 checks

[Results](FA3.md) · [中文摘要](FA3.zh-CN.md) · [API and limits](../docs/fa3.md) · [Model sources](../docs/sources.md)

## Read the archived measurements

From the root of this checkout, Python 3.10+ can check the 74 records and build the offline report without a GPU, a Python package install or a network connection.

```bash
python -S benchmarks/verify_fa3.py
python -S benchmarks/verify_fa3.py --show
python -S benchmarks/fa3_report.py kuda-fa3.html
python -S benchmarks/replay_awq.py --fa3 --output awq-demo.html
```

The [one-minute AWQ replay](results/awq-fa3) has its own run, timeline and video digest outside the 74 measurements. It can be generated from the checkout without the MP4. To check a local video copy, pass `--video path/to/KUDA-FA3-60s.mp4` to `replay_awq.py --fa3`.

Choose a new output filename. The report embeds the verified measurements. Switching languages, models, input sizes, compilers and devices works offline. The [verifier](verify_fa3.py) compares identities, inputs, sample counts, numerical bounds, traces, generated IDs, memory accounting and a sorted SHA-256 manifest. This checks the consistency of the archive. Only a new run exercises a GPU. The capture and replay commands below also check the reference bytes directly.

## Check another GPU without a model

An independent check takes 40 synthetic FP16 and BF16 cases, including a subset with gradients. It needs a CUDA-enabled PyTorch build for your card, NumPy and an activated [KUDA checkout](../docs/build.md). Use an empty cache and expose one GPU. The two modules build ahead of time. No model, vLLM or upstream FA3 installation is needed.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
work="$(mktemp -d)"
export KUDA_CACHE="$work/kernels"
python -m kuda.build --arch native --only attention fa3
python benchmarks/fa3_replay.py check "$work/check.json"
python -S benchmarks/verify_fa3.py --run "$work/check.json"
```

`check` compares with CPU FP64. If you also have this revision's `reference.json` and `reference.bin` together in `$REF`, use `python benchmarks/fa3_replay.py replay "$REF" "$work/replay.json"` followed by `python -S benchmarks/verify_fa3.py --run "$work/replay.json"`. That summary includes a second, upstream comparison. It requires the exact archived reference digest. For a new upstream capture use the [replay steps below](#build-and-replay-the-upstream-control).

`--run` accepts one independent JSON on a CPU. It checks the benchmark revision, inputs, case coverage, shapes of the statistics and tolerance fractions. A fraction of 1 is the allowed limit. `matches_published_images` compares both recorded cubin hashes with the target manifest. A different toolchain can pass numerically while producing different bytes. `nvcc-volta` uses the NVCC manifest. The original archive check still requires its exact cards, binaries and measurements.

NVCC builds include line information. In fresh `nvcc-volta` builds on TITAN V and RTX 2080 the file hashes differed from the NVCC manifest. Comparing ELF sections showed changes in `.debug_line` and `.rel.debug_line`. All 161 code sections per device matched, as did the output tensor digests. Other hash differences need their own investigation.

To report a result, review the summary first. Include the GPU model, driver version, Git commit and build command. On failure, include the first sanitized error. Omit personal paths, UUIDs and full logs. The summary contains no device name or build suffix. It describes the supplied record and cannot independently attest to a physical GPU. A successful numerical test says nothing about model speed, memory capacity or service compatibility.

## Prepare one GPU

Follow the [build guide](../docs/build.md) for a CUDA-enabled PyTorch build, toolkit and KUDA install. Use an idle GPU supported by that build of PyTorch. The compiler cache must match the SM. The example sets the visible index to 0. Adjust both the physical index and `--smi-index` together. Keep separate caches for each compiler and run one experiment at a time.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export CC_TAG=nvcc
export RUN="$(mktemp -d)"
export KUDA_CACHE="$RUN/$CC_TAG"
python -m kuda.build --arch native --compiler "$CC_TAG"
python -m kuda.doctor --full
python -m pytest -q tests/test_fa3.py tests/test_decoder.py tests/test_paged.py
python benchmarks/fa3_replay.py check "$RUN/fp64.json"
python benchmarks/bench_fa3.py "$RUN/bench.json"
python benchmarks/bench_fa3_device.py "$RUN/inside.json"
python benchmarks/fa3_splits.py "$RUN/splits.json"
```

Use `CC_TAG=kvcc` with the optional compiler suite enabled to exercise that build. The local FA3 calls require no upstream installation. `fa3_replay.py check` uses a CPU FP64 reference. The 20 measurements in `bench_fa3.py` include an eager-only dynamic cache case. The other 19 also run in `bench_fa3_device.py`, which records external CUDA events around 16 calls in one graph. Input reuse can favor the cache.

## Build and replay the upstream control

Use a separate environment with a compatible PyTorch C++ extension toolchain, CUDA 12.9, Python headers, g++ and Ninja. The [build helper](build_fa3_reference.py) verifies both archive hashes before extraction. It expects the exact GitHub tar archives. It does not install packages or modify the checkout. Set `RUN` to a new directory outside the repository. If the active Python has development headers in a separate prefix, add `--python-include /path/to/include/python3.12` pointing to the directory containing its `Python.h`. Use `--prepare-only` for a dry run and then `ninja -C "$RUN/upstream" -j 2` to compile.

```bash
fa=0d0376354223f4be5ce48fb373f44753164431f9
cut=7127592069c2fe01b041e174ba4345ef9b279671
curl -fL "https://codeload.github.com/Dao-AILab/flash-attention/tar.gz/$fa" -o "$RUN/flash.tar.gz"
curl -fL "https://codeload.github.com/NVIDIA/cutlass/tar.gz/$cut" -o "$RUN/cutlass.tar.gz"
python benchmarks/build_fa3_reference.py "$RUN/flash.tar.gz" "$RUN/cutlass.tar.gz" "$RUN/upstream" --jobs 2
export PYTHONPATH="$RUN/upstream/lib${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$RUN/ref"
python benchmarks/fa3_replay.py capture "$RUN/ref"
python benchmarks/fa3_probe.py "$RUN/probe.json"
python benchmarks/bench_fa3.py "$RUN/bench-upstream.json" --upstream
python benchmarks/bench_fa3_device.py "$RUN/inside-upstream.json" --upstream
```

Capture and `--upstream` need a supported card. These measurements used the SM8x path on RTX 4090. The extension was linked against CUDA 12.9. Keep its runtime libraries available to the process. The build emits SM80 and SM90a code. It enables FP16/BF16 at widths 64, 96 and 128, backward, paged KV, append, split, variable length, local attention and soft-capping. The helper omits FP8, cluster launch, widths 192 and 256, asymmetric-width specializations and explicit packed GQA. The [upstream source](https://github.com/Dao-AILab/flash-attention/tree/0d0376354223f4be5ce48fb373f44753164431f9/hopper) and Python interface are unmodified. These results cannot characterize a full upstream build or Hopper performance.

Keep `reference.json` and `reference.bin` together. The raw file is a little-endian stream of outputs, LSE and, for backward fixtures, gradients. It contains no weights or Python objects. Copy both files to each replay machine. The JSON in Git records the expected hash and size of this particular capture. A new capture needs its own JSON and bytes. The probe also requires the upstream extension on each machine, even where an architecture rejection is expected.

```bash
python benchmarks/fa3_replay.py replay "$RUN/ref" "$RUN/replay.json"
# Optional for the archived payload
python -S benchmarks/verify_fa3.py --raw "$RUN/ref/reference.bin"
```

## Qwen3-8B and Whisper on TITAN V

Use the pinned GGUF files and tokenizer. The media check needs the media dependencies and the two local clips. Keep separate outputs per compiler. The controlled cache and llama.cpp experiments here used KUDA built with KVCC. These are long experiments. Check cooling and leave headroom for the OS and CUDA runtime.

```bash
export INPUTS="$RUN/inputs"
python examples/fetch_inputs.py qwen3tokenizer qwen3q4 qwen3q6 asr samples --root "$INPUTS"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for name in q4 q6 whisper
do
  python benchmarks/fa3_models.py "$INPUTS" "$name" "$RUN/model-$CC_TAG-$name.json" --smi-index 0
done
for name in q4 q6
do
  python benchmarks/fa3_quality.py "$INPUTS" "$name" "$RUN/quality-$name.json" --smi-index 0
  for n in 2048 8128
  do
    python benchmarks/fa3_kv.py "$INPUTS" "$name" "$RUN/kv-$name-$n.json" --prompt "$n" --smi-index 0
  done
  for pair in 8192-fp16 8192-fp8 40960-fp8
  do
    python benchmarks/fa3_context.py "$INPUTS" "$name" "$RUN/context-$name-$pair.json" \
      --capacity "${pair%-*}" --mode "${pair#*-}" --smi-index 0
  done
done
```

[Source for llama.cpp](https://github.com/ggml-org/llama.cpp/tree/f48d38cc2985ac28cab5e6414623ddaedcee496d) is pinned, with native CUDA, graphs and Flash Attention enabled. Build an independent executable. The C++ runner offloads 37/37 layers, requests FP16 K/V, uses 12 CPU threads and a 512-token microbatch, and rounds context capacity up to a multiple of 256. KUDA uses two host threads, a separate PyTorch harness and a session sized for the task. Both use the same GGUF bytes and token IDs. Differences include scheduling, memory layout, graph handling and decision placement.

```bash
git clone https://github.com/ggml-org/llama.cpp.git "$RUN/llama.cpp"
git -C "$RUN/llama.cpp" checkout --detach f48d38cc2985ac28cab5e6414623ddaedcee496d
cmake -S "$RUN/llama.cpp" -B "$RUN/llbuild" -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON -DGGML_CUDA_FA=ON -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build "$RUN/llbuild" --target llama -j 2
bash benchmarks/build_runner.sh "$RUN/llama.cpp" "$RUN/llbuild" "$RUN/runner"
bash benchmarks/build_runner.sh "$RUN/llama.cpp" "$RUN/llbuild" "$RUN/cache-runner" --cache
for name in q4 q6
do
  python benchmarks/fa3_baseline.py "$INPUTS" "$name" "$RUN/llama.cpp" "$RUN/runner" \
    "$RUN/llama-$name.json" --smi-index 0
  python benchmarks/fa3_sampler.py "$INPUTS" "$name" "$RUN/llama.cpp" "$RUN/runner" \
    "$RUN/sampler-$name.json" --smi-index 0 --library-dir "$CUDA_HOME/lib64"
  python benchmarks/fa3_answers.py "$INPUTS" "$name" "$RUN/llama.cpp" "$RUN/runner" \
    "$RUN/answers-$name.json" --smi-index 0 --library-dir "$CUDA_HOME/lib64"
done
for capacity in 8192 40960
do
  for name in q4 q6
  do
    python benchmarks/fa3_llama_cache.py "$INPUTS" "$name" "$RUN/llama.cpp" "$RUN/cache-runner" \
      "$RUN/cache-$name-$capacity.json" --smi-index 0 --capacity "$capacity" \
      --library-dir "$CUDA_HOME/lib64"
  done
done
```

The readback baseline picks the top logit on the CPU. The sampler control uses llama.cpp's backend greedy sampler and checks shared-library identities under a clean environment. `--library-dir` is repeatable for required runtime directories. The fixed workload supplies known tokens after prefill. The free-generation test feeds the model's own decisions back into the next step. The routing fixture separately constrains the decision to three label tokens.

For the 16 bilingual questions, `fa3_answers.py` runs a fresh llama.cpp process per prompt with all 37 layers offloaded. It also generates answers with the original KUDA prefill and decode paths. `fa3_quality.py` runs the other three variants using FA3 prefill. All five use the same input IDs, tokenizer, stop IDs and 48-token limit. Compare generated IDs and scores here. These runs do not measure speed.

The [second executable](llama_cache.cpp) runs a single resident sequence with the same GPU greedy sampler and linked libraries. It sets the requested capacity exactly. At 8,192 slots the order is FP16, Q8_0, Q8_0, FP16. It tries both 2,048 and 8,128 prompt tokens, reversing that order on the second pair. Each replay rewinds to the cached prefix and consumes 64 known tokens one by one. The C++ clock includes synchronization and top-1 selection at each step. Setup, pipe I/O, prefill and rewind are outside the interval. Discard two warmups per prefix in each process and pool the remaining six from each pass. KUDA and llama.cpp are timed separately. The CPU thread counts differ as noted above.

The capacity check uses the first session of each format at 8,192 and only Q8_0 at 40,960 for llama.cpp. The two document variants each start with cleared memory. Prefill submissions are 512 tokens or smaller. The 33-token question arrives in groups of at most four, followed by independent greedy generation. Check document hashes, modified position and token IDs against KUDA. The CUDA KV size printed by llama.cpp includes Q8_0 block scales. Its model and compute buffer figures do not measure peak allocations. Cooling pauses are permitted between chunks, so this test does not compare long-prefill speed.

## Cache partition measurements

The [read sweep](fa3_splits.py) uses 32 query heads, eight KV heads, width 128 and one query position. Run it once per device and compiler. At each active length, four independently populated layers form one graph. Every timed trial averages three replays. The harness warms each candidate, shuffles the order and measures 11 trials with CUDA events. For FP8, timing includes query packing and conversion of the BF16 result to FP16. Projection, writes and token selection are outside this graph. The numerical check uses independent FP64 matrix products and softmax on the same stored values. It measures arithmetic error after quantization.

Run the [paired decoder test](fa3_partitions.py) on TITAN V once per compiler. For each run use that compiler's cache and its matching `splits.json`. Keep other workloads off the card while timing.

```bash
for name in q4 q6
do
  for mode in fp16 fp8
  do
    python benchmarks/fa3_partitions.py "$INPUTS" "$name" "$mode" "$RUN/splits.json" \
      "$RUN/paired-$CC_TAG-$name-$mode.json" --smi-index 0
  done
done
```

The control uses the automatic 16-way plan. The alternative is the lowest median among the other 13 counts at 8,128 tokens in the synthetic sweep for that precision. We freeze this choice before measuring either model. Two sessions share weights, prefill the same 8,128 tokens in chunks of 1,024, and check that their prompt logits and cache bytes are identical. A pair times the same 64 known continuation tokens twice, once per session. Each path goes first in six of 12 measured pairs after two warmups. Both sessions then rewind into the common prefix at 2,048 tokens and repeat. Token IDs, KL and maximum logit differences come from separate checks. Compare results within that paired experiment. The earlier KV comparison used independent, unchunked prefills.

## Alternating engines

The [crossover](fa3_crossover.py) is a follow-up to the split-count experiment. It tests whether the 8,128-token result holds across new launches. The setup reuses the NVCC images, the FP16 read sweep, the pinned llama.cpp cache executable and its checked shared libraries. Use the same GGUF and input IDs as before. Keep the machine idle during the serial launches.

```bash
for name in q4 q6
do
  python benchmarks/fa3_crossover.py "$INPUTS" "$name" "$RUN/llama.cpp" \
    "$RUN/cache-runner" "$RUN/splits.json" "$RUN/crossover-$name.json" \
    --smi-index 0 --library-dir "$CUDA_HOME/lib64"
done
```

Each pair loads the engines sequentially on the same card. For Q4 the first engine in the four pairs is KUDA, llama.cpp, llama.cpp, KUDA. Q6 reverses those choices. Each launch starts its work below 68 °C, uses a fresh model, does two warmups and times six 64-step replays. A worker exits before the next one starts. Partial logs stay in a new `.sessions` directory next to each output. Use a fresh destination when retrying.

Each engine receives identical 8,128 prompt and 64 continuation IDs. Each returns its first prediction and all 64 top-1 choices. The clock covers the decode loop, including the host reading each choice, with FP16 KV, 8,192 slots and GPU greedy selection. Loading, prefill, graph capture and rewind are outside timing. The engines keep their own prefill implementations, host threads and graph management. This repeat checks launch order and run-to-run variation on one workload. The input was already used in tuning. It cannot measure generalization to new prompts.

## AWQ serving

Activate the [version-specific vLLM environment](../docs/serving.md) and install KUDA there so the engine discovers the plugin. Use NVIDIA images built with NVCC for this AWQ comparison. Keep a short temporary directory on Linux if the engine uses Unix sockets. Download the pinned model inputs before enabling offline mode.

```bash
python examples/fetch_inputs.py qwen7awq qwen05b --root "$INPUTS"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_PLUGINS=kuda VLLM_HOST_IP=127.0.0.1
export KUDA_TEST_CUDA=1
export VLLM_RPC_BASE_PATH="$(mktemp -d)"
awq="$INPUTS/models/Qwen2.5-7B-Instruct-AWQ"
small="$INPUTS/models/Qwen2.5-0.5B-Instruct"
python -m pytest -q integration/test_vllm.py
python integration/check_server.py "$awq" --fa3 --report --prefix-cache
python integration/check_prefix.py "$small" --fa3 --report --memory 0.65
python -m integration.check_fa3_prefix "$awq" --path fa3
python benchmarks/vllm_decode.py "$awq" "$RUN/resident-fa3.json" \
  --backend kuda --int4 awq --graph --reps 7 --warmup 2 --memory 0.80 --fa3
```

For a shorter, independent repeat on TITAN V with vLLM 0.19.1, run the commands below in the same environment. This runs the default loader and the plugin in separate processes. It expects the specific AWQ device rejection followed by a successful KUDA FA3 trace and two verified output sequences. It uses five trials per load pattern, unlike the two seven-trial runs in the report. Keep the measurements separate.

```bash
python benchmarks/awq_demo.py "$awq" "$RUN/awq-fa3.json" --fa3 --answer
python -S benchmarks/awq_demo.py --check "$RUN/awq-fa3.json" --fa3
```

The HTTP check starts and stops a loopback server. Run it with prefix cache on and off on TITAN V. The 0.5B shared-prefix check also ran on RTX 2080. The 8K test uses `--path prior` and `--path fa3` on TITAN V. On RTX 4090 use `--path default` and `--path fa3`, with `--memory 0.50` on each 7B command. The separate [0.5B Ada checks](ada_serving.py) take `--fa3 --capture` with a kernel manifest and either BF16 weights or Q4 plus the tokenizer.

Use a new process and output file for each resident run. TITAN V uses vLLM 0.19.1. Set `VLLM_PLUGINS=''` and check `--backend default` for the expected AWQ capability rejection. Preserve its log. The timed order is prior, FA3, FA3, prior. RTX 4090 uses vLLM 0.35.0. Run default, prior, FA3 and FA3 with `--engine-projections`, then reverse the order. Prior omits `--fa3`. Default uses `--backend default` without either KUDA option. [The collector](fa3_service.py) strips raw logs down to structured records. It checks the expected model files, loader, attention paths, scheduling, GPU telemetry and token sequences. Keep environment-specific paths and raw server logs private.
