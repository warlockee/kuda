# Reproducing the FA3 checks

[Results](FA3.md) · [中文摘要](FA3.zh-CN.md) · [API and limits](../docs/fa3.md) · [Model sources](../docs/sources.md)

## Read the archived measurements

From the root of this checkout, Python 3.10+ can check the 54 records and build the offline report without a GPU, a Python package install or a network connection.

```bash
python -S benchmarks/verify_fa3.py
python -S benchmarks/verify_fa3.py --show
python -S benchmarks/fa3_report.py kuda-fa3.html
```

Choose a new output filename. The report embeds the verified measurements. Switching languages, models, input sizes, compilers and devices works offline. The [verifier](verify_fa3.py) compares identities, inputs, sample counts, numerical bounds, traces, generated IDs, memory accounting and a sorted SHA-256 manifest. This checks the consistency of the archive. Only a new run exercises a GPU. The capture and replay commands below also check the reference bytes directly.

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
for name in q4 q6
do
  python benchmarks/fa3_baseline.py "$INPUTS" "$name" "$RUN/llama.cpp" "$RUN/runner" \
    "$RUN/llama-$name.json" --smi-index 0
  python benchmarks/fa3_sampler.py "$INPUTS" "$name" "$RUN/llama.cpp" "$RUN/runner" \
    "$RUN/sampler-$name.json" --smi-index 0 --library-dir "$CUDA_HOME/lib64"
  python benchmarks/fa3_answers.py "$INPUTS" "$name" "$RUN/llama.cpp" "$RUN/runner" \
    "$RUN/answers-$name.json" --smi-index 0 --library-dir "$CUDA_HOME/lib64"
done
```

The readback baseline picks the top logit on the CPU. The sampler control uses llama.cpp's backend greedy sampler and checks shared-library identities under a clean environment. `--library-dir` is repeatable for required runtime directories. The fixed workload supplies known tokens after prefill. The free-generation test feeds the model's own decisions back into the next step. The routing fixture separately constrains the decision to three label tokens.

For the 16 bilingual questions, `fa3_answers.py` runs a fresh llama.cpp process per prompt with all 37 layers offloaded. It also generates answers with the original KUDA prefill and decode paths. `fa3_quality.py` runs the other three variants using FA3 prefill. All five use the same input IDs, tokenizer, stop IDs and 48-token limit. Compare generated IDs and scores here. These runs do not measure speed.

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

The HTTP check starts and stops a loopback server. Run it with prefix cache on and off on TITAN V. The 0.5B shared-prefix check also ran on RTX 2080. The 8K test uses `--path prior` and `--path fa3` on TITAN V. On RTX 4090 use `--path default` and `--path fa3`, with `--memory 0.50` on each 7B command. The separate [0.5B Ada checks](ada_serving.py) take `--fa3 --capture` with a kernel manifest and either BF16 weights or Q4 plus the tokenizer.

Use a new process and output file for each resident run. TITAN V uses vLLM 0.19.1. Set `VLLM_PLUGINS=''` and check `--backend default` for the expected AWQ capability rejection. Preserve its log. The timed order is prior, FA3, FA3, prior. RTX 4090 uses vLLM 0.35.0. Run default, prior, FA3 and FA3 with `--engine-projections`, then reverse the order. Prior omits `--fa3`. Default uses `--backend default` without either KUDA option. [The collector](fa3_service.py) strips raw logs down to structured records. It checks the expected model files, loader, attention paths, scheduling, GPU telemetry and token sequences. Keep environment-specific paths and raw server logs private.
