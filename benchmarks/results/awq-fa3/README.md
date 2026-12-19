# TITAN V and Qwen2.5-7B-Instruct-AWQ

The default vLLM 0.19.1 AWQ loader rejected compute capability 7.0. A second process used the same wheel with KUDA AWQ projections and KUDA paged FA3 decode. The two processes ran sequentially on one card.

| Evidence | Contents |
| --- | --- |
| [Run](run.json) | Checkpoint hashes, capability check, plugin configuration, execution traces, greedy token IDs and elapsed times. |
| [Timeline](timeline.json) | Python event times, host receipt times, 720 frame timestamps and 128 board readings from one minute. |
| [Video digest](video.json) | SHA-256 and size of the separately distributed 1600 × 900 H.264 recording. |

From the repository root, use Python 3.10 or newer. No GPU is needed for the replay.

```sh
python -S benchmarks/replay_awq.py --fa3 --output demo.html
python -S benchmarks/awq_demo.py --check benchmarks/results/awq-fa3/run.json --fa3
```

Choose an unused output path. The first command checks the timing, answer, path and telemetry data, then embeds the events and GPU readings in a standalone player. To verify a local copy of the original 12 fps recording, add `--video path/to/KUDA-FA3-60s.mp4`. The video shows a live rendering of structured output from the running experiment. The player reconstructs the display from the recorded data. It performs no inference.

After two warmups, the median of five engine timings was **357.48 ms** for a single request producing 32 tokens and **535.17 ms** for four staggered requests producing 78 tokens in total. Those rates are **89.51** and **145.75** tokens/s. Timing includes prefill. The final question, loading, tokenization, file checks, HTTP and rendering are outside the timed workload.

See [live instructions](../../../docs/serving.md#replay-the-titan-v-awq-check) and the [separate multi-launch comparison](../../FA3.md#vllm). The performance claim is limited to the pinned workload. The observed compatibility gap concerns this specific loader, checkpoint and card.

## Watch the replay

[24-second edit](https://github.com/warlockee/kuda/releases/download/v0.3.0-alpha.1/kuda-titan-v-en.mp4) · [中文短片](https://github.com/warlockee/kuda/releases/download/v0.3.0-alpha.1/kuda-titan-v-zh-CN.mp4) · [Interactive HTML](https://github.com/warlockee/kuda/releases/download/v0.3.0-alpha.1/kuda-titan-v-replay.html) · [Checksums](https://github.com/warlockee/kuda/releases/download/v0.3.0-alpha.1/REPLAY-SHA256SUMS)

The current checkout produces a single offline player with English and Chinese controls. The 24-second edit compresses initialization, stretches the brief text response and adds an original score. The silent 60-second mode retains host receipt times and shows every warmup and timed trial. Both modes draw from the same recorded events and board readings. The GPU illustration and its fan motion are decorative. The 30 fps renders have their own checksums. The original video digest and measurement files are unchanged.
