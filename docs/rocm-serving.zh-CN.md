# 在 RX 7600 XT 上用 KUDA 运行 vLLM

[English and complete build recipe](rocm-serving.md) · [独立解码和 llama.cpp](rocm.zh-CN.md) · [原始数据](../benchmarks/results/rocm-serving/) · [离线复核](../benchmarks/verify_rocm_serving.py)

**推荐从 Qwen3-8B Q4_K_M、FP16 激活和图重放开始。** 如果要验证原生 BF16 或调试注意力内核，先用 Qwen2.5-0.5B-Instruct。8B 的 Q4_K_M 和 Q6_K 都已通过 BF16 投影、分页缓存、并发对话和流式响应测试。Q6_K 的 BF16 仍为实验选项。

实测设备是 Windows 11 上通过 WSL2 使用的单张 16 GB Radeon RX 7600 XT，架构为 `gfx1102`，每个执行波有 32 个通道。软件环境为 Ubuntu 24.04、Python 3.12、ROCm 10.2.0、PyTorch 2.15.0+rocm10.2.0、vLLM 0.35.0。其他 Radeon、原生 Windows、跨厂商模型拆分和多卡服务尚未用这套测试验证。选择生产环境时请另行核对 [AMD 的 WSL 支持矩阵](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/wsl/wsl_compatibility.html)。

## 支持到哪一层

| 部分 | 实现和实测范围 |
|---|---|
| vLLM | 通过 V1 的 `CUSTOM` 插件执行分页注意力。可选的 GGUF 投影负责压缩权重。vLLM 负责调度、分词、显存管理和常规稠密矩阵乘法。实测分块预填充、前缀复用、解码图、普通和流式对话。 |
| FlashAttention-3 | KUDA 用 HIP 实现[六个 Python 接口](fa3.zh-CN.md)，沿用当前 PyTorch 流。支持稠密、打包、变长、拆分归并、调度元数据和带缓存的调用。[上游 Hopper 版](https://github.com/Dao-AILab/flash-attention#flashattention-3-beta-release)的二进制文件不能直接用于 Radeon。 |
| 原生 BF16 | 使用 [RDNA 3 WMMA 指令](https://gpuopen.com/learn/wmma_on_rdna3/)计算，FP32 累加。支持 BF16 线性层、RMSNorm、SwiGLU、注意力、梯度和 KV 页。普通稠密层也可继续使用原生 PyTorch。 |
| Q4_K / Q6_K | 压缩块可直接解包到 BF16 寄存器，激活和 KV 保持 BF16。GGUF 中的量化比例本身用 FP16 存储。支持查表、1 至 4 行向量投影、混合 QKV 和分块矩阵乘法。其他量化格式请按原有 FP16 支持范围使用。 |
| FP8 | 独立解码器提供实验性 E4M3 缓存存储，使用软件转换。vLLM 这一路的 KV 页精度必须与查询精度相同。 |

预填充在头宽 64 或 128、值宽相同、至少 16 个查询且单分区等条件下使用 WMMA。其他形状会走通用 HIP 实现。`--short-decode` 适用于常规因果掩码，每个请求最多 4 个查询，最多 8 个请求、32 行，页表容量不超过 2,048 个 token。它保留同一条流上的独立缓存写入，再用一个工作组完成每个头的读取和归并。滑动窗口、特殊分数处理和更长的页表使用通用路径。

## 编译和运行

使用独立的 ROCm Python 环境。需要 `amdclang++`、`libamdhip64.so` 和能看到真实 `gfx1102` 设备的 PyTorch。请不要设置架构伪装变量。按[完整编译步骤](rocm-serving.md#reproduce-the-text-only-vllm-build)配置依赖和 `$work`，并用 [rocm_engine.sh](../deploy/rocm_engine.sh) 依次执行 `fetch`、`configure`、`build`、`install`、`check`。脚本核对 vLLM 源码压缩包的 SHA-256，用 CMake 和 Ninja 只编译该架构，在私有目录导入原版 Python 源码与已编译扩展。中途中断时可在相同构建目录重新执行 `build`。默认并行度为 2。

在仓库根目录、上述虚拟环境和同一个终端内执行以下命令。首次取模型需要网络，可直接替换为已校验的本地目录。视频解码依赖 `torchcodec` 不在这套文本环境中，日志可能出现可选导入警告。部分工作进程退出时会有 nanobind 引用计数警告。验收时检查退出码、工作进程路径和实际 HTTP 响应。

~~~bash
export PYTHONPATH="$PWD/src:$PWD:$work/runtime"
export KUDA_ROCM_CACHE="$work/cache/hip" VLLM_TARGET_DEVICE=rocm
export VLLM_NO_USAGE_STATS=1 VLLM_DO_NOT_TRACK=1 VLLM_GGUF_USE_CUDA=0
python -m pip install --only-binary=:all: --no-deps vllm-gguf-plugin==0.0.5
HF_HUB_OFFLINE=0 python examples/fetch_inputs.py --root "$work" qwen05b qwen3tokenizer qwen3q4 qwen3q6
export HF_HUB_OFFLINE=1
bf="$work/models/Qwen2.5-0.5B-Instruct"
tok="$work/models/Qwen3-8B"
q4="$work/models/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf"
q6="$work/models/Qwen3-8B-GGUF/Qwen3-8B-Q6_K.gguf"

python -m kuda.rocm build
python -m kuda.rocm check --gguf
for group in --serving --packed-bf16 --short-decode; do
    python -m kuda.rocm build "$group" && python -m kuda.rocm check "$group" || break
done
~~~

四组离线镜像各有独立的源码指纹，不会在 KUDA 推理时调用编译器。vLLM 和 Triton 仍可能在启动时预热自己的内核。下列启动命令一次选一条，退出服务用 Ctrl+C。服务仅在该节点的 `http://127.0.0.1:8000/v1` 监听，模型名为 `kuda`。

~~~bash
VLLM_PLUGINS=kuda python -m kuda.serve "$bf" --fa3 --dtype bfloat16 \
  --short-decode --kv-mib 128 --prefix-cache --chunk 256 --context 1024 --trace

VLLM_PLUGINS=kuda,gguf python -m kuda.serve "$q4" --tokenizer "$tok" \
  --gguf-projections --dtype half --fa3 --kv-mib 512 --prefix-cache \
  --chunk 256 --context 1024 --trace
~~~

将第二条命令中的 `"$q4"` 换成 `"$q6"` 可运行 Q6_K 的 FP16 激活。两种权重都可将 `--dtype half` 换成 `--dtype bfloat16 --short-decode`。Q6_K 的 BF16 仍为实验选项，下文记录了预热故障和复测结果。8B 的 512 MiB 缓存池可供 3,632 个 token 共享，四个请求无法同时各用满 1,024 个位置。切换模型前请停止上一个进程。

在单张 gfx1102 和 vLLM 0.35.0 上运行 8K 长文服务，建议将 Q4 的 FP16 命令中对应参数替换为 `--kv-mib 2048 --prefix-cache --chunk 512 --context 8192 --sync-warmup`。下文给出[启动和流式复测](#8k-长文和前缀复用)。请为生成内容和对话模板预留空间。长文合计超出 KV 预算时，建议逐个提交。

在自己的 PyTorch 程序中显式导入接口。ROCm 版 PyTorch 也使用 `cuda` 设备名。

~~~python
import torch
from kuda import flash_attn_3 as fa

q = torch.randn(1, 128, 14, 64, device="cuda", dtype=torch.bfloat16)
k, v = (torch.randn(1, 128, 2, 64, device=q.device, dtype=q.dtype) for _ in range(2))
out = fa.flash_attn_func(q, k, v, causal=True)
assert out.shape == q.shape and out.dtype == torch.bfloat16
~~~

## 在同一张卡上直接对照 vLLM

原版 vLLM 加 GGUF 插件可运行这两份权重。两边使用同一份 vLLM 构建、分词器、量化文件、512 MiB KV 缓存、前缀设置、图大小、输入 ID 和贪心采样配置。原版只启用 GGUF 插件 0.0.5，自动选择 `ROCM_ATTN`，保留插件的 Triton 投影。KUDA 组启用 `CUSTOM` 分页注意力和 HIP 压缩投影。两组都在 ROCm 上设置 `VLLM_GGUF_USE_CUDA=0`。

| Qwen3-8B · FP16 激活 | 原版 vLLM + GGUF | KUDA | 速度比 | 请求耗时降幅 |
|---|---:|---:|---:|---:|
| Q4_K_M | [4,932.98 ms · 12.97 tok/s](../benchmarks/results/rocm-serving/q4-vllm-auto.json) | [1,500.85 ms · 42.64 tok/s](../benchmarks/results/rocm-serving/q4-vllm.json) | 3.29× | 69.6% |
| Q6_K | [7,698.21 ms · 8.31 tok/s](../benchmarks/results/rocm-serving/q6-vllm-auto.json) | [1,770.06 ms · 36.16 tok/s](../benchmarks/results/rocm-serving/q6-vllm.json) | 4.35× | 77.0% |

每一行的两种配置均在 32 条完整对话和 64 个代码续写 token 上完全相同。每个配置在独立进程中预热后连续测量 5 次，输入 128、输出 64。表中的速度比描述整套配置。模型加载阶段的显存读数差异很小，Q4 的[原版](../benchmarks/results/rocm-serving/q4-vllm-auto-route.json)与 [KUDA](../benchmarks/results/rocm-serving/q4-vllm-route.json)分别为 7.50 与 7.52 GiB，Q6 的[原版](../benchmarks/results/rocm-serving/q6-vllm-auto-route.json)与 [KUDA](../benchmarks/results/rocm-serving/q6-vllm-route.json)分别为 9.90 与 9.93 GiB。这些是加载阶段的引擎读数，尚未测量全过程显存峰值和能耗。

### 拆开注意力和投影

保持 Q4_K_M 的 FP16 设置，只改变注意力和量化投影。四组的 32 条完整对话和 64 个续写 token 全部一致。

| 注意力 | 投影 | 中位耗时 | 折合输出速度 |
|---|---|---:|---:|
| ROCM_ATTN | GGUF 插件 | 4,932.98 ms | 12.97 tok/s |
| [KUDA](../benchmarks/results/rocm-serving/q4-attention-route.json) | [GGUF 插件](../benchmarks/results/rocm-serving/q4-attention.json) | 4,935.71 ms | 12.97 tok/s |
| [ROCM_ATTN](../benchmarks/results/rocm-serving/q4-projection-route.json) | [KUDA](../benchmarks/results/rocm-serving/q4-projection.json) | 1,492.34 ms | 42.89 tok/s |
| KUDA | KUDA | 1,500.85 ms | 42.64 tok/s |

这次短请求的提速主要来自压缩投影。保持投影实现不变、只换注意力时，两组中位数变动都小于 1%。因此不能把 3.29 倍归给 FA3，也不能把这个倍率推广到其他模型、上下文长度或推理引擎。

## 实测结果

以下时间为图重放模式，单请求输入 128 个 token，贪心生成 64 个 token，忽略 EOS。每次计时前清空前缀缓存。预热 2 次后取 5 次中位数。计入预填充、采样和引擎返回结果，排除模型启动、分词、网络和 HTTP。表中吞吐为 64 除以总耗时。

| 模型与引擎 | 激活和 KV | 中位耗时 | 折合输出速度 | 首轮与重复请求的参考一致数 |
|---|---|---:|---:|---|
| 0.5B · 原生 vLLM 两次启动 | BF16 | 439.28 / 428.48 ms | 145.69 / 149.36 tok/s | 各 4/5、4/5 |
| 0.5B · KUDA 分段解码两次启动 | BF16 | 448.03 / 446.85 ms | 142.85 / 143.22 tok/s | 首次 4/5、3/5，复测 4/5、4/5 |
| 0.5B · KUDA 短解码 | BF16 | 434.68 ms | 147.23 tok/s | 4/5、4/5 |
| 8B Q4_K_M · KUDA | FP16 | 1,500.85 ms | 42.64 tok/s | 16/16、16/16 |
| 8B Q6_K · KUDA | FP16 | 1,770.06 ms | 36.16 tok/s | 16/16、16/16 |
| 8B Q4_K_M · KUDA 分段解码 | BF16 | 1,830.66 ms | 34.96 tok/s | 16/16、16/16 |
| 8B Q4_K_M · KUDA 短解码 | BF16 | 1,776.60 ms | 36.02 tok/s | 16/16、16/16 |
| 8B Q6_K · KUDA 短解码两次启动 | BF16 | 1,946.53 / 1,945.02 ms | 32.88 / 32.90 tok/s | 均为 15/16、15/16 |

**0.5B 的基准分两层。** 表中参照的是独立 [Transformers 5.25.1 eager 输出](../benchmarks/results/rocm-serving/bf16-reference.json)。两种 vLLM 后端都在一条长提示上与它不同。若直接对照原生 vLLM，短解码在两次对照中都是 10/10 条完整回答相同，代码续写 64/64 个 token 相同。短解码的耗时介于两次原生测量之间，没有证据表明端到端速度稳定领先。

分段解码首次与原生的对话一致数为 9/10，复测为 10/10。代码续写均在第 63 个 token 分开。[原生重放](../benchmarks/results/rocm-serving/diag-default.json)在这个位置有三个最高分并列的候选词。[KUDA 重放](../benchmarks/results/rocm-serving/diag-kuda.json)在重复请求中的质数题有两个候选并列。未启用图重放时，0.5B 在 KUDA 和原生 vLLM 上分别为 3,867.12 和 3,016.46 ms。

**8B 的参考是 TITAN V 上同一量化文件的 KUDA 输出。** 逐词相同也会复现模型本身的错误。原有任务评分中 Q4 为 10/16，Q6 为 12/16。重复 16 条请求各组总计复用了 656 个 token。0.5B 的 5 条请求复用了 512 个 token。

Q4_K_M 的 BF16 [短解码](../benchmarks/results/rocm-serving/q4-vllm-bf16-short.json)相对[分段解码](../benchmarks/results/rocm-serving/q4-vllm-bf16.json)在这次测量中减少约 3.0% 的请求耗时。两条路径在 32 条对话和计时用的 64 个续写 token 上完全一致。六组 [HTTP 实测](../benchmarks/results/rocm-serving/)加上 [Q6 BF16 同步预热复测](../benchmarks/results/rocm-serving/http-q6-guarded.json)，每组并发发出两条普通请求和两条流式请求。合计 28 条均返回 Paris。接口检查使用 256 token 上下文和 32 token 分块。该用例验证协议和工作进程路径，无法据此推算长期吞吐。

### Q4 BF16 和任务正确率

在相同的 BF16 激活和缓存配置下，[原版 Q4](../benchmarks/results/rocm-serving/q4-vllm-auto-bf16.json)耗时 6,952.93 ms，折合 9.20 tok/s。[KUDA 短解码](../benchmarks/results/rocm-serving/q4-vllm-bf16-short.json)耗时 1,776.60 ms，折合 36.02 tok/s。速度比 3.91×，延迟降低 74.4%。代码续写 64/64 个 token 一致，完整对话 30/32 条一致。两处差异都来自中文排序题。原版返回要求的数组，KUDA 返回了含 `sorted_numbers` 字段的对象。数字和顺序都对，但格式不符合要求，按原规则判错。

按[原有 16 道中英文题](../benchmarks/fa3_quality.py)[重新评分](../benchmarks/rocm_answers.py)，Q4 BF16 两轮原版均为 11/16，KUDA 均为 10/16。Q4 FP16 两种配置都是 10/16，Q6 FP16 两种配置和 KUDA Q6 BF16 的两次异步短解码均为 12/16。小题集用于回归检查，难以据此判断通用能力。

[另外六道 JSON 题的实测](../benchmarks/results/rocm-serving/q4-structured.json)保持提示、图和贪心采样相同。用 vLLM 的结构化输出只限定整数数组或对象的字段和类型，未指定答案，Q4 BF16 得分由 **4/6 提至 5/6**。中文排序题的格式得到纠正。英文题要求列出 4 的前八个正倍数，两次都从 8 开始列，仍然判错。上面自由生成的分数未改动。

复现这两项检查时先设置模型路径，与上方启动命令保持一致。重新对照 Q4 BF16 时可在英文指南的 `benchmarks.rocm_vllm` 命令上使用 `--graph --backend AUTO --packed-bf16`。

~~~bash
run=$(mktemp -d)
python -m benchmarks.rocm_context "$q4" "$run/q4-8k-context.json" --tokenizer "$tok"
python -m benchmarks.rocm_schema "$q4" "$run/q4-structured.json" --tokenizer "$tok"
python -m benchmarks.rocm_answers "$tok/tokenizer.json" "$run/reply-text.json"
cmp "$run/reply-text.json" benchmarks/results/rocm-serving/reply-text.json
~~~

### Q6 BF16 的稳定性

Q6_K 的 BF16 分段解码配置有一次在 vLLM 预热期间退出。[脱敏记录](../benchmarks/results/rocm-serving/q6-bf16-warmup-error.json)显示异步队列报错 `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION`。运行时没有给出发生错误的内核，等待同步的 Python 堆栈也无法定位根因。该次没有产生延迟数据。

[原版 Q6 BF16 对照](../benchmarks/results/rocm-serving/q6-auto-bf16-warmup-error.json)使用插件投影和 `ROCM_ATTN`，未调用 KUDA 注意力或压缩投影，也在预热阶段报过同样的 HSA 错误。现有证据无法确定两次故障的根因是否相同。两次均未计时。

随后对单个进程启用 [HIP 的内核与拷贝串行选项](https://rocm.docs.amd.com/projects/HIP/en/latest/reference/env_variables.html)，两者设为 3。[不计时的 eager 诊断](../benchmarks/results/rocm-serving/q6-bf16-diagnostic.json)通过。恢复正常异步执行后，短解码[首次](../benchmarks/results/rocm-serving/q6-vllm-bf16.json)与[复测](../benchmarks/results/rocm-serving/q6-vllm-bf16-repeat.json)各自重新启动，均复现了诊断中的两批输出，计时用的 64 个续写 token 也彼此相同。对照 FP16 参考，首批英文算术题从第 25 个 token 开始偏离，重复批次的英文代码题从第 1 个 token 开始偏离。两批彼此一致 14/16。日常建议选 FP16。

#### 仅在预热时等待 GPU 完成

`--sync-warmup` 通过 [vLLM 的 worker 类选项](https://docs.vllm.ai/en/latest/configuration/engine_args/#worker-cls)加载[可选子类](../src/kuda/_rocm_worker.py)，限定在单卡 gfx1102 和 vLLM 0.35.0 上。它在启动的合成采样步骤前后分别等待 GPU 完成，避免输出还在复制时就释放临时对象。日志显示一次预填充、三步解码。图捕获与正常推理保持原样，无需修改 vLLM 源文件。此选项用于降低预热风险，尚不能保证冷启动故障已经解决。

**两边开启相同预热保护后**，Q6 BF16 完成了独立的成对测量。对照组使用 KUDA 的预热子类，计算仍由原版后端完成。

| Q6_K · BF16 · 同步预热 | 中位耗时 | 折合输出速度 | 两轮各自答对 |
|---|---:|---:|---:|
| [ROCM_ATTN 和 GGUF 插件](../benchmarks/results/rocm-serving/q6-stock-sync.json) | 9,551.29 ms | 6.70 tok/s | 12/16 |
| [KUDA 分段解码和压缩投影](../benchmarks/results/rocm-serving/q6-split-sync.json) | 2,001.61 ms | 31.97 tok/s | 12/16 |
| [KUDA 短解码和压缩投影](../benchmarks/results/rocm-serving/q6-short-sync.json) | 1,946.19 ms | 32.88 tok/s | 12/16 |

KUDA 短解码相对原版算子速度比为 4.91×。两组 **29/32** 条完整对话相同，代码续写前 **51/64** 个 token 相同。两轮英文数学题与重复批次的英文代码题有差异。KUDA 短解码与之前两次常规预热的所有对话和续写 token 相同。分段解码首轮复现 TITAN V 参考 16/16，重复批次为 14/16。它与短解码仅在两轮英文数学题上不同，64 个代码续写 token 都相同。每种配置只测了一次独立启动，无法估算故障率。

复现实验时先确认设备运行正常，发生 GPU 故障后请停止运行并检查设备，勿反复启动同一故障负载。

~~~bash
VLLM_PLUGINS=kuda,gguf python -m kuda.serve "$q6" --tokenizer "$tok" \
  --gguf-projections --dtype bfloat16 --fa3 --short-decode --sync-warmup \
  --kv-mib 512 --prefix-cache --chunk 256 --context 1024 --trace
~~~

### 8K 长文和前缀复用

[实测记录](../benchmarks/results/rocm-serving/q4-8k-context.json)沿用 [TITAN V 的 Q4 FP16 输入](../benchmarks/results/fa3/context-q4-8192-fp16.json)，每次输入 8,161 个 token，正文占 8,128 个。两份文档仅第 2,739 号位置不同，从零开始计数。清空缓存后分别答出 Rome 和 Oslo。将 Oslo 替换为 Rome，命中前 2,736 个 token，恰好停在被修改的 16 token 缓存页之前。换序重提两份文档，各命中 8,160 个 token。5 次返回的完整 token ID 含终止符均与各自参考相同。

[一次未开启同步预热的 8K 服务启动](../benchmarks/results/rocm-serving/q4-8k-start-error.json)在初始化引擎时报告非法内存访问。此时尚未处理请求。日志没有给出具体内核和队列错误码，无法确定与 Q6 BF16 故障有无关联。该次不计入计时。

加入 `--sync-warmup` 后，[流式接口复测](../benchmarks/results/rocm-serving/http-q4-8k.json)确认完成了 4 步同步预热。测试另用两份单行文档，连续发出三次请求。每份正文 7,882 个 token，仅替换第 2,460 号位置的地名，从零开始计数。服务端三次都报告含模板共 7,894 个输入 token，依次回答 Oslo、Rome、Oslo。校验程序检查每次响应的结束标志、用量统计和预填充、解码、投影路径。前文缓存命中数来自引擎测试。此次复测通过，长期稳定性仍待验证。

~~~bash
VLLM_PLUGINS=kuda,gguf VLLM_GGUF_USE_CUDA=0 python -m integration.check_server \
  "$q4" --tokenizer "$tok" --rocm --fa3 --sync-warmup --archive-8k \
  --prefix-cache --kv-mib 2048 --memory 0.72 --dtype half --timeout 760 --report
~~~

### 真实内核和精度

* [六接口重放](../benchmarks/results/rocm-serving/fa3-replay.json)的 40/40 组样例同时通过 CPU FP64 和 [RTX 4090 上游扩展输出](../benchmarks/results/fa3/reference.json)的比较。最大偏差分别用掉原有容差的 12.99% 和 19.16%。包含 64、96、128 三种头宽，以及梯度、打包、变长、局部掩码、分区合并、追加和分页缓存。
* [BF16 投影](../benchmarks/results/rocm-serving/check.json)在超出 FP16 范围的输入上使用 765 个原生 WMMA 块、0 个回退块，FP32 输出相对 FP64 的 L2 误差为 1.96e-7。反汇编中有 BF16 矩阵指令。[压缩投影](../benchmarks/results/rocm-serving/packed-check.json)用 CPU 版 gguf-py 独立解包、权重舍入到 BF16、FP64 乘法为对照，24 组测试的最大逐行相对 L2 为 0.2051%。
* [8B Q4 工作进程](../benchmarks/results/rocm-serving/q4-worker-trace.json)记录到 3,744 次 Q4 和 937 次 Q6 的 BF16 矩阵投影，以及 4,032 次短解码、540 次矩阵预填充。相同的 0.5B 诊断输入下，被跟踪的 KUDA 内核调用从[分段解码的 11,640 次](../benchmarks/results/rocm-serving/worker-trace.json)降到[短解码的 6,360 次](../benchmarks/results/rocm-serving/worker-trace-short.json)。这些次数包含预热。性能表使用独立的无跟踪运行。

### 比较时要区分三种负载

| BF16 预填充，32 个 Q 头、8 个 KV 头、头宽 128、长度 1,024 | PyTorch SDPA | KUDA WMMA | 耗时比 |
|---|---:|---:|---:|
| [默认配置](../benchmarks/results/rocm-serving/attention.json) | 13.9881 ms | 0.7919 ms | 17.66× |
| [打开实验性 AOTriton](../benchmarks/results/rocm-serving/attention-experimental.json) | 0.9236 ms | 0.8471 ms | 1.09× |

两种头配置、两种精度、六个长度共 24 项。对照默认 SDPA 全部更快，几何平均 8.45 倍。对照实验性配置时只有 14 项更快，几何平均 1.19 倍，部分 64 维用例由对照组领先。每项核对 32 行 FP64 结果，按轮换顺序计时 9 轮，每轮重放 3 个算子。这些加速比仅描述预填充内核。

[独立解码器](rocm.zh-CN.md)在同一位置固定喂入 token。Q4 和 Q6 使用 FA3、FP16 KV 时分别为 47.38 和 38.99 tok/s。旧版 KUDA 图重放为 47.50 和 39.25，之前同机的 llama.cpp 为 45.02 和 36.40。两种权重在 FP16 KV 时均保留原有 65/65 个最佳 token。换成 FP8 存储后，分别为 63/65 和 62/65，速度也降到 44.56 和 36.92 tok/s。因此推荐 FP16 KV。这组速度不能直接与上面的 vLLM 请求吞吐相除。

## 复核

在仓库根目录用 Python 3.12 执行前两条命令，无需 GPU 或权重。离线报告可以切换模型、精度、长度、对照组和语言。其余命令在私有 ROCm 环境中运行，开始前需退出其他服务。

~~~bash
python -B -S -m benchmarks.verify_rocm_serving
python -B -S -m benchmarks.rocm_report rx7600.html --lang zh

python -B -m benchmarks.rocm_replay "$work/cpu-check.json"
VLLM_PLUGINS=kuda,gguf KUDA_TEST_CUDA=1 python -m pytest -q integration/test_vllm.py
VLLM_PLUGINS=kuda python integration/check_server.py "$bf" --rocm --fa3 \
  --short-decode --dtype bfloat16 --kv-mib 128 --prefix-cache --report --timeout 480
VLLM_PLUGINS=kuda,gguf python integration/check_server.py "$q4" --tokenizer "$tok" \
  --rocm --fa3 --dtype half --kv-mib 512 --prefix-cache --report --timeout 480
~~~

重放工具默认使用 CPU FP64 作为对照，在 Radeon 上计算实际输出。需要第二套对照时，按[上游采集步骤](../benchmarks/FA3-REPRODUCE.md)取得固定版本的合成张量文件，并传入 `--reference "$REF/reference.bin"`。HTTP 验收会启动临时本机端口、检查模型列表、同时发送两条普通请求和两条流式请求、核对工作进程实际路径，最后停止服务。更多[独立复现实验](rocm-serving.md#repeat-the-measurements)见英文说明。
