# Reproducing the TITAN V measurements

[Project overview](../README.md) · [Operator details](../docs/operators.md) · [Model sources](../docs/sources.md)

This suite separates resident-model latency, sequential decoding, operator costs and correctness. Most of the baseline observations are relevant to a particular workload. The unfused projection path shows what fusion saves inside a PyTorch implementation. llama.cpp answers the different question of how a mature GGUF engine performs on the same card. Default PyTorch SDPA is the attention baseline a user may already have. CTranslate2 provides an optimized Whisper comparison.

<!-- results:begin -->
Measurements are collected under `benchmarks/results/titan-v`.
<!-- results:end -->

## Test protocol

### Language

[`fixture.py`](fixture.py) tokenizes the same hand-written code example with the matching tokenizer. Tokens 1–128 are the prompt. The remaining 64 are fed one at a time as the known continuation. All backends therefore score identical prefixes even when their predictions diverge. Each attempt returns 65 decisions, including the one after prefill. Rates refer to these sequential, teacher-forced steps. They do not measure free-running generation of 64 unique model-chosen tokens.

All engines use batch one, one visible GPU, an FP16 KV cache with capacity 256 and resident weights. `llama-runner` requests full layer offload, flash attention, 12 CPU threads and logits only at the final input position. Before each attempt it clears the active sequence. KUDA resets the cache position and overwrites the new prefix. Model load, conversion, tokenization and disk access are outside the timer.

- **First decision** is wall time from prefill entry through the first top-1 read on the host. It is a warm in-process metric. Graph construction can make the first call substantially slower. The raw warmup rows have negative iteration IDs.
- **Decode** divides 64 by the seconds from that read to the final host top-1. All 64 sequential steps include a host read. The compiled llama.cpp program builds a batch before each call. KUDA uses Python and PyTorch tensors.
- **Two process orders** are llama.cpp then KUDA, followed by KUDA then llama.cpp. Each process performs three warmups and nine measured requests. The pooled median and inclusive quartiles use 18 measured requests per engine. The summaries also contain the medians of each nine-request session. Single-session controls use three warmups and nine measured requests. Small differences on this one machine can reflect clock, thermal, driver or scheduling effects.
- **Decision extraction** has two separate protocols. The standard matched runner reads logits and performs CPU argmax on llama.cpp, while KUDA uses PyTorch GPU argmax and transfers one ID. The second runner configures llama.cpp's experimental backend greedy sampler and requires it to return a sampled token. See [the pinned runner](llama_runner.cpp). Neither protocol hides a score dump inside the timed loop.
- **Memory** is the peak reported by `torch.cuda.max_memory_allocated` since process start, including load-time allocations. It excludes allocations outside PyTorch and is not comparable to the device-wide memory reading. These tables do not assign a PyTorch peak to llama.cpp.
- **Quality** uses a separate untimed pass. [`quality.py`](quality.py) records the top two tokens and logit margins at disagreements and reports average next-token negative log likelihood and its exponential for 64 known tokens. These are checks on one fixture. They cannot establish corpus-level perplexity, instruction following or application accuracy. Model versions, numerical formats and tie handling all matter.

| Output name | Configuration |
| --- | --- |
| `kuda` | Cached decode and fixed-shape prefill graphs, compact K-block storage, direct FP32 expansion for narrow Q4_K projections |
| `dynamic` | Same weights and decoder, eager variable-length prefill |
| `half` | KUDA with extra FP16 rounding of Q4_K before narrow dot products |
| `kvcc` | KUDA compiled by the staged compiler, in an isolated cache |
| `unfused` | [Ablation](torch_reference.py) using KUDA's packed representation and one-matrix-at-a-time FP16 dequantization, PyTorch `F.linear`, SDPA and separate operations, with graphs. This is an experimental control and does not imply stock PyTorch reads GGUF. |
| `transformers` | Eager Hugging Face Transformers on a matching local safetensors checkpoint where it fits |
| `llama` | The C++ harness with the identical GGUF file and token IDs |
| `standard.json` | Separate official `llama-bench` pp128 and tg64 tests, seven repetitions. Its generation benchmark uses its own synthetic inputs and timing. |

### Speech, synthesis and vision

[`media.py`](media.py) runs one local model at a time. Each method is warmed up three times and measured 11 times using wall time and explicit CUDA synchronization. Audio decoding from disk, input image file I/O, model loading and format conversion are excluded.

- Whisper small uses explicit English or Mandarin, FP16, one beam, no timestamps, no VAD and at most 96 new tokens. We check output IDs against Transformers. English word error uses lowercased alphabetic words. Mandarin character error counts Han characters, ignoring punctuation. Each language has a single sample. The model-only numbers take prepared features. Waveform-to-text includes feature extraction, model, transfer and text decoding. This measures processing of a complete short clip. Streaming latency and accuracy on noisy recordings require separate evaluation.
- The English VITS run fixes the random seed to 99 before each request. It checks the waveform against Transformers, includes a no-graph KUDA control and transcribes two generated clips. Text-to-PCM includes preprocessing and the transfer to CPU memory. The graph numbers apply to repeated shapes. Changing the phrase can change intermediate lengths and force a new capture.
- ViT classifies a COCO image. Transformers eager, Transformers graphed SDPA and KUDA graphed attention share the same model. Model-only timing starts with GPU pixels. Image-to-label includes preprocessing and the final class decision. The graph is also evaluated on a flipped image to detect stale replay.
- Audio real-time factor is elapsed time divided by clip duration. Lower is faster. The returned token and waveform checks are regression tests, not general evaluations of recognition accuracy or naturalness.

### Operators

[`kernels.py`](kernels.py) records CUDA events around graph replay. It reports the median of 11 samples. Effective bandwidth divides packed matrix bytes, including metadata, by operator time. It excludes activation, cache and output traffic. It is a derived throughput metric, not a hardware counter. Attention memory is incremental PyTorch allocation with inputs resident. The forced math and default backends are measured separately.

## Reproduction

Start from the [installation guide](../docs/build.md). Run from the KUDA repository root, using a Linux filesystem with room for model files and the reference build. Reserve extra space if converting the 7B model. Keep the GPU free of competing workloads. The commands assume the TITAN V is device 0 and a complete CUDA 12.9 development toolkit is available under `CUDA_HOME`.

```bash
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
python -m pip install ".[gguf,models,media,bench,test]"
python -m kuda.build --arch 70
python examples/fetch_inputs.py qwen3tokenizer qwen3q4 qwen3q6
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp
git -C llama.cpp checkout --detach f48d38cc2985ac28cab5e6414623ddaedcee496d
cmake -S llama.cpp -B llbuild -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DCUDAToolkit_ROOT="$CUDA_HOME" -DGGML_CUDA_GRAPHS=ON -DGGML_CUDA_FA=ON \
  -DGGML_NATIVE=ON -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_OPENSSL=OFF -DGGML_OPENMP=ON \
  -DCMAKE_CUDA_FLAGS=-Wno-deprecated-gpu-targets
cmake --build llbuild --target llama-quantize llama-bench --parallel 14
bash benchmarks/build_runner.sh llama.cpp llbuild ./llama-runner
```

The example below uses published Qwen3 weights directly. Use a new output directory for each configuration. The two paired runs execute in separate processes. Extra runs, including the official benchmark and score dump, are launched separately.

```bash
model=models/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf
tok=models/Qwen3-8B/tokenizer.json
bash benchmarks/run_language.sh "$model" "$tok" ./llama-runner llbuild/bin/llama-bench local/matched
bash benchmarks/run_sampler.sh "$model" "$tok" ./llama-runner local/backend
python benchmarks/report.py local/matched/runs --reverse local/matched/reverse --json
python benchmarks/report.py local/backend/runs --reverse local/backend/reverse --json
python benchmarks/routes.py "$model" "$tok" ./llama-runner >local/routes.json
python benchmarks/check_gguf.py "$model"
```

For the local Qwen2.5 and TinyLlama conversions install the [converter dependencies](https://github.com/ggml-org/llama.cpp/tree/f48d38cc2985ac28cab5e6414623ddaedcee496d/requirements) appropriate for the pinned revision. Keep the compatible PyTorch build. The following checkpoints are optional.

```bash
python examples/fetch_inputs.py qwen7b qwen05b tinyllama
mkdir -p gguf
for name in Qwen2.5-7B-Instruct Qwen2.5-0.5B-Instruct TinyLlama-1.1B-Chat-v1.0; do
  python llama.cpp/convert_hf_to_gguf.py "models/$name" --outfile "gguf/$name-F16.gguf" --outtype f16
done
name=Qwen2.5-7B-Instruct
for q in Q4_K_M Q6_K Q8_0; do
  llbuild/bin/llama-quantize "gguf/$name-F16.gguf" "gguf/$name-$q.gguf" "$q" 12
done
name=TinyLlama-1.1B-Chat-v1.0
llbuild/bin/llama-quantize "gguf/$name-F16.gguf" "gguf/$name-Q4_K_M.gguf" Q4_K_M 12
```

Run the same harness with each GGUF and its matching tokenizer. Additional controls use the token file created by `run_language.sh`.

```bash
ids=local/matched/Qwen3-8B-Q4_K_M.ids
python benchmarks/language.py "$model" "$ids" --round-q4 >local/matched/runs/Qwen3-8B-Q4_K_M-half.jsonl
(
  export KUDA_CACHE="$HOME/.cache/kuda-volta/kvcc-kernels"
  python -m kuda.build --arch 70 --compiler kvcc
  python benchmarks/language.py "$model" "$ids" >local/matched/runs/Qwen3-8B-Q4_K_M-kvcc.jsonl
)
python benchmarks/kernels.py >local/kernels.json
```

Use `--backend transformers` with `models/Qwen2.5-0.5B-Instruct` and the matching 0.5B fixture for the eager baseline. The router script accepts `--transformers models/Qwen2.5-0.5B-Instruct` for the corresponding comparison. For audio follow the [model terms](../docs/sources.md) before downloading MMS-TTS. The CTranslate2 converter uses the same local Whisper checkpoint.

```bash
python examples/fetch_inputs.py asr tts vision samples
ct2-transformers-converter --model models/whisper-small --output_dir models/whisper-small-ct2 \
  --copy_files tokenizer.json preprocessor_config.json --quantization float16
python benchmarks/media.py --tasks asr asr_zh tts vision --ct2 >local/media.json
```

The benchmark targets engines that can actually run these models on a compute capability 7.0 device. [vLLM's standard CUDA installation](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/index.html) requires a newer GPU. No speed or failure time is assigned to untested systems.
