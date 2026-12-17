# Qwen2.5-7B-Instruct on TITAN V

[Protocol and interpretation](../../../SERVING.md) · [Summary](summary.json) · [Raw engine records](raw)

36 engine sessions covered 18 routes in both orders. 16 routes generated tokens. The hottest sample was 76 °C. Thermal slowdown flags appeared in 0 samples.

Throughput counts generated tokens per second including first-token latency. TTFT is time to first token in milliseconds. Each throughput estimate uses the median duration of ten timed batches, five from each pass. The two ratio columns divide throughput by the engine default in the same format. A dash indicates an unavailable comparison.

All single requests generated the same 32 tokens. The four-request workload generated 78 tokens with 3 distinct output sequences across routes. The last column shows the first eight digits of the SHA-256 digest of each four-request output. Different digests mean different generated tokens.

## vLLM 0.19.1

| Format | Route | Single tok/s | Ratio | TTFT | Decode tok/s | Four tok/s | Ratio | Four TTFT | Output digest |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Q4_K_M | Engine | 69.05 | 1.000× | 112.17 | 88.25 | 76.77 | 1.000× | 143.19 | 792f2a8a |
| Q4_K_M | KUDA attention | 68.52 | 0.992× | 113.19 | 87.56 | 76.37 | 0.995× | 143.71 | 792f2a8a |
| Q4_K_M | KUDA attention + projections | 87.90 | 1.273× | 51.42 | 99.31 | 142.24 | 1.853× | 60.43 | daaa673d |
| AWQ | Engine | Requires sm_75 | — | — | — | — | — | — | — |
| AWQ | KUDA attention | Requires sm_75 | — | — | — | — | — | — | — |
| AWQ | KUDA attention + projections | 89.45 | — | 44.63 | 99.16 | 147.26 | — | 54.37 | daaa673d |
| GPTQ | Engine | 86.75 | 1.000× | 68.44 | 103.21 | 138.28 | 1.000× | 76.95 | daaa673d |
| GPTQ | KUDA attention | 85.58 | 0.987× | 69.11 | 101.84 | 136.37 | 0.986× | 77.28 | daaa673d |
| GPTQ | KUDA attention + projections | 89.58 | 1.033× | 44.46 | 99.28 | 147.58 | 1.067× | 54.41 | daaa673d |

## 1Cat-vLLM 1.6.1+cu128

| Format | Route | Single tok/s | Ratio | TTFT | Decode tok/s | Four tok/s | Ratio | Four TTFT | Output digest |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Q4_K_M | Engine | 82.98 | 1.000× | 41.89 | 89.55 | 155.13 | 1.000× | 43.50 | 6b07aac4 |
| Q4_K_M | KUDA attention | 84.44 | 1.018× | 31.87 | 90.04 | 161.28 | 1.040× | 40.19 | 792f2a8a |
| Q4_K_M | KUDA attention + projections | 87.88 | 1.059× | 51.34 | 99.26 | 132.60 | 0.855× | 60.40 | 792f2a8a |
| AWQ | Engine | 86.28 | 1.000× | 28.14 | 90.43 | 172.52 | 1.000× | 34.61 | daaa673d |
| AWQ | KUDA attention | 85.96 | 0.996× | 31.82 | 90.99 | 173.03 | 1.003× | 34.61 | daaa673d |
| AWQ | KUDA attention + projections | 89.70 | 1.040× | 44.55 | 99.37 | 139.25 | 0.807× | 53.12 | daaa673d |
| GPTQ | Engine | 26.34 | 1.000× | 50.02 | 26.62 | 57.36 | 1.000× | 83.97 | daaa673d |
| GPTQ | KUDA attention | 26.46 | 1.005× | 48.77 | 26.71 | 57.49 | 1.002× | 83.93 | daaa673d |
| GPTQ | KUDA attention + projections | 89.81 | 3.410× | 44.46 | 99.42 | 139.07 | 2.424× | 53.09 | daaa673d |

## Standalone GGUF

This separate measurement runs without a server or request scheduler. Both engines generated the same 32 tokens as the single-request serving test.

| Engine | End-to-end tok/s | TTFT | Decode tok/s | Duration (ms) |
| --- | ---: | ---: | ---: | ---: |
| llama.cpp | 92.12 | 50.03 | 104.23 | 347.38 |
| KUDA | 101.62 | 49.01 | 116.66 | 314.90 |

## One paged attention layer

CUDA graph replay over a populated KV cache. Times are medians in microseconds, measured with CUDA events. The ratio divides the fixed schedule time by the automatic schedule time. Values below one indicate a slower automatic schedule.

| GPU | Batch | Cached tokens | Fixed (µs) | Auto (µs) | Ratio | Max abs. error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TITAN V | 1 | 128 | 16.655 | 16.543 | 1.007× | 0.000182 |
| TITAN V | 1 | 1024 | 101.448 | 48.732 | 2.082× | 6.02e-05 |
| TITAN V | 1 | 2048 | 198.446 | 60.652 | 3.272× | 3.05e-05 |
| TITAN V | 1 | 8192 | 1086.408 | 125.327 | 8.669× | 2.86e-05 |
| TITAN V | 2 | 128 | 18.007 | 17.900 | 1.006× | 0.000244 |
| TITAN V | 2 | 1024 | 102.067 | 39.378 | 2.592× | 6.05e-05 |
| TITAN V | 2 | 2048 | 277.642 | 74.061 | 3.749× | 5.85e-05 |
| TITAN V | 2 | 8192 | 1089.956 | 225.034 | 4.843× | 2.87e-05 |
| RTX 2080 | 1 | 128 | 14.390 | 14.513 | 0.992× | 0.000239 |
| RTX 2080 | 1 | 1024 | 88.188 | 36.301 | 2.429× | 6.06e-05 |
| RTX 2080 | 1 | 2048 | 153.017 | 55.324 | 2.766× | 4.75e-05 |
| RTX 2080 | 1 | 8192 | 835.595 | 218.142 | 3.830× | 3.02e-05 |
| RTX 2080 | 2 | 128 | 15.773 | 13.638 | 1.157× | 0.00024 |
| RTX 2080 | 2 | 1024 | 87.327 | 52.640 | 1.659× | 6.08e-05 |
| RTX 2080 | 2 | 2048 | 218.413 | 104.590 | 2.088× | 5.48e-05 |
| RTX 2080 | 2 | 8192 | 874.496 | 369.130 | 2.369× | 3.05e-05 |
