# vLLM comparison protocol

[Serving guide](../docs/serving.md) · [中文部署指南](../docs/serving.zh-CN.md) · [Existing TITAN V comparisons](README.md)

**Measurement status.** The full set of paired trials is incomplete. This page withholds performance rankings, including speedups over engine defaults. Historical llama.cpp and media results use different workloads. The [Kepler experiment](../docs/kepler.md) has offline and CPU checks only.

这组 vLLM 对比尚未收齐全部成对测试。暂不发布性能排名或加速倍数。已有 llama.cpp 和多媒体数据使用独立的测试方法。Kepler 路径仅完成离线和 CPU 验证。

## Inspect existing engine records without a GPU

```bash
python benchmarks/verify_serving.py --audit /path/to/records
python benchmarks/verify_targets.py --images-only
python benchmarks/verify_kepler.py
```

The audit distinguishes validated measurements, specific engine capability refusals, missing sessions and malformed records. It exits nonzero on a missing or invalid session. It does not create a summary or start an engine. The image checks are independent of the unfinished multi-architecture PyTorch wheel validation.

## Collect a fresh series

Use the [engine setup](../docs/serving.md) with two isolated environments. The protocol targets a TITAN V, vLLM 0.19.1 and 1Cat-vLLM 1.6.1+cu128. Each environment needs a compatible installed KUDA package. Use the same normalized GGUF and tokenizer on every GGUF route. Point AWQ and GPTQ to local Qwen2.5-7B-Instruct checkpoints matching the pinned formats.

```bash
export CUDA_VISIBLE_DEVICES=0
python benchmarks/collect_serving.py \
  --official /path/to/official/bin/python --cat /path/to/1cat/bin/python \
  --q4 /models/normalized.gguf --tokenizer /models/Qwen2.5-7B-Instruct \
  --awq /models/Qwen2.5-7B-Instruct-AWQ \
  --gptq /models/Qwen2.5-7B-Instruct-GPTQ-Int4 /path/to/new-records
python benchmarks/verify_serving.py --audit /path/to/new-records
```

Run one session at a time without competing GPU or compiler loads. The plan has 36 entries. Each engine runs GGUF, AWQ and GPTQ with default kernels, KUDA attention, and KUDA attention plus projections. Two passes reverse the order. Keep unsupported routes visible. A failed launch provides no timing value.

Each successful process keeps the weights resident. It records two warm-ups and five timed repetitions per case. A single request generates 32 tokens. Four staggered requests generate 32, 10, 20 and 16 tokens, arriving at scheduler steps 0, 4, 8 and 16. Timing includes host scheduling. The verifier checks routes, config, thermal samples, token counts, prompt IDs and timing bounds.

Use a fresh directory on a filesystem supporting hard links and directory synchronization. Each record is written to a private file, flushed and linked into place without overwriting a previous result. Keep incomplete runs separate. An unexpected stop can leave a hidden temporary file. Confirm a complete fresh series before drawing performance conclusions. A successful audit covers scheduled engine records only. The full summary also requires standalone and paged measurements. See [the verification code](verify_serving.py) for all required fields.
