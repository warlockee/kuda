# KUDA 使用指南

[回到项目首页](README.zh-CN.md) · [English guide](GUIDE.md) · [实测数据与复现方法](benchmarks/README.md) · [vLLM 与注意力](docs/serving.zh-CN.md) · [算子接口](docs/operators.md) · [编译指南](docs/build.md)

**[Radeon RX 7600 XT 推理服务](docs/rocm-serving.zh-CN.md)** · [独立 GGUF 解码](docs/rocm.zh-CN.md) · [实测记录](benchmarks/results/rocm-serving/)

在 `gfx1102` 上，KUDA 已运行 vLLM 0.35.0，支持 HIP 分页注意力、六个 FlashAttention-3 Python 接口和原生 BF16 矩阵指令。[40 组 FA3 重放](benchmarks/results/rocm-serving/fa3-replay.json)全部通过 CPU FP64 和 RTX 4090 上游输出双重对照。

| 单张 RX 7600 XT · Qwen3-8B | 原版 vLLM + GGUF 插件 0.0.5 | KUDA | 吞吐比 |
|---|---:|---:|---:|
| Q4_K_M · FP16 | 12.97 tok/s | 42.64 tok/s | **3.29×** |
| Q6_K · FP16 | 8.31 tok/s | 36.16 tok/s | **4.35×** |

单请求输入 128 个 token，贪心生成 64 个。计入预填充，取 5 次中位数。两种权重各自的 32 条完整对话和 64 个代码续写 token 均与对照相同。[拆分实测](docs/rocm-serving.zh-CN.md#拆开注意力和投影)显示，这组短请求的主要提速来自压缩投影。另已验证 BF16、[8K 长文前缀复用](benchmarks/results/rocm-serving/q4-8k-context.json)和[启动故障后的流式复测](docs/rocm-serving.zh-CN.md#8k-长文和前缀复用)。[Q6 BF16 仍在实验阶段](docs/rocm-serving.zh-CN.md#q6-bf16-的稳定性)。

**[TITAN V 长前缀命中实测](benchmarks/VOLTA-GQA7.zh-CN.md)。** vLLM 跑 Qwen2.5-7B-AWQ，四条相同请求同时命中 8,112 个缓存词元时，总解码吞吐从原版 KUDA 的 90.39 提到 207.51 tok/s。单条从 75.30 提到 85.89 tok/s。短提示总耗时有所增加，因此保留手动开关。

这个项目让 12 GB 的 NVIDIA TITAN V 可以直接运行量化 Qwen、Llama、短语音识别、单说话人语音合成和图像分类。代码包括离线编译的推理算子、PyTorch 接口、Linux 版 KUDA 驱动桥接层、实验编译器和 PyTorch 2.16.0 实验性源码构建脚本。

**[FlashAttention 3 接口实测](benchmarks/FA3.zh-CN.md)。** [KUDA 自研内核](docs/fa3.zh-CN.md)提供六个 Python 入口，三张卡、两套编译器分别重放了 40 个上游样例。在 TITAN V 上，KUDA 和 llama.cpp 都通过了 Qwen3-8B Q4、Q6 的 40,896 词元文档问答。预留 40,960 个位置，KUDA FP8 缓存占 2,880 MiB，llama.cpp Q8_0 缓存占 3,060 MiB。换成 [vLLM 0.19.1 的 7B AWQ 测试](docs/serving.zh-CN.md)，默认加载器拒绝该卡，接入 KUDA 后可以用 FA3 分页解码提供服务。运行 `python -S benchmarks/fa3_report.py kuda-fa3.html` 即可离线查看。

[不下载模型，复核自己的显卡](benchmarks/FA3-REPRODUCE.md#check-another-gpu-without-a-model) · [重建一分钟的 AWQ 回放](benchmarks/FA3.zh-CN.md) · [与 llama.cpp 轮换复测 8K 解码](benchmarks/FA3.zh-CN.md#轮换启动-kuda-与-llamacpp)

**预览版 1。** 已在 WSL2 的 Ubuntu 24.04 上实测 TITAN V（sm_70）、RTX 2080（sm_75）和 [RTX 4090（sm_89）](benchmarks/ADA.md)。Ampere 的 sm_80、sm_86、sm_87 均通过 NVCC 和 kvcc 交叉编译与[指令检查](benchmarks/results/targets)。Ampere 的数值正确性、性能及 Jetson 主机环境仍待真机验证。源码包不含权重或 GPU 二进制。

**PyTorch 2.16.0 源码版。** [同一对安装包](benchmarks/ADA.md#pytorch-2160-from-source)已在上述三张 GPU 上通过 576 组激活函数前向和梯度检查。混合版嵌入了 15 个由 `kvcc` 编译的 ATen 单元。TITAN V 运行 Qwen3-8B Q4 和 Q6，在测量的所有固定位置与 4090 选出相同的 token。另有[跨卡注意力复核](benchmarks/ADA.md#replay-native-flash-sdpa-across-gpus)，可用 4090 的原生 PyTorch Flash SDPA 作为参照。

**Kepler 请看[独立推理指南](docs/kepler.zh-CN.md)。** 可以独立推理，也可使用 [vLLM CPU 引擎](docs/kepler-vllm.zh-CN.md)调度，显卡缓存由 KUDA 管理。已检查 sm_30、sm_32、sm_35、sm_37 的六份原生二进制，标量实现通过 NumPy 对照。同一批 PTX 在两张较新的卡上重新汇编后通过 [180 次 GPU 检查](benchmarks/results/targets/kepler-replay.json)。TITAN V 上的 [HTTP 回放](docs/kepler-vllm.zh-CN.md#http-验证)与直接解码的 420 个 token 全部一致。尚无 Kepler 真机验证。下文的 CUDA 12.9 安装与功能说明适用于 Volta、Turing、Ampere 和 Ada。

## 先看两个 TITAN V 实验

* **兼容性。** 官方 vLLM 0.19.1 的默认 AWQ 路径拒绝 sm_70。[显式启用 KUDA 插件](docs/serving.zh-CN.md)后，同一份 Qwen2.5-7B AWQ 权重可以完成推理。两轮独立实测中，单次生成 32 个 token，端到端吞吐为 88.37–89.52 tok/s，含预填充。启动失败无法计算加速倍数。
* **分流延迟。** [独立编译的 llama.cpp 也能在 TITAN V 上运行 Qwen3.5-9B](benchmarks/QWEN35.md)。在 24 个中英文合成工单上，两边复用同一前缀，均答对 24 条。llama.cpp 的合并 P95 为 44.84 ms。KUDA 只恢复前缀时为 62.90 ms，加上计算图回放和三个候选词的投影后为 29.72 ms。计时不含分词、加载和网络。

`python -m kuda.probe` 仅清点硬件与环境。用[本地评估工具](deploy/README.md#evaluate-a-routing-target)可以先在 CPU 上复核样例报告，再用自己的标注数据比较两种引擎。[Docker 模板](deploy/README.md)使用本地运行库，每个进程选择一张 CUDA 卡。

用 Python 3.10 及以上版本即可[核对长短请求的差异](benchmarks/QWEN35.md#what-happens-when-tickets-get-longer)。在 18 条开发工单上，可选的 9B 分块路径 P95 为 32.97 毫秒，llama.cpp 为 53.46 毫秒。在未参与调优的 36 条新工单上，KUDA 的 P95 为 86.71 毫秒，没达到同样的 35 毫秒目标。额外权重副本约占用 1.7 GiB 显存。打开两个输出目录中的 `report.html`，可切换至中文。

```bash
python benchmarks/pilot.py --recorded --variant 9B --tiled --example mixed --min-accuracy 95 --p95-ms 35 --out local/mixed
python benchmarks/pilot.py --recorded --variant 9B --tiled --example challenge --min-accuracy 95 --p95-ms 35 --out local/challenge
```

## 能力和限制

| 场景 | 已实现 | 适用范围 |
| --- | --- | --- |
| [稠密 Qwen3.5](benchmarks/QWEN35.md) | Gated DeltaNet、部分 RoPE、带门控的全注意力、紧凑 Q5_K、可选前缀快照和计算图回放 | 独立 GGUF 文本解码器，支持 0.8B Q4_0 和 9B Q4_K_M。单序列，输入加输出最多 4096 个 token。 |
| 本地模型和路由 | 直接读取 GGUF、AWQ GEMM 和 GPTQ INT4，Q4、Q5、Q6、Q8 权重按需解包，FP16 激活，FP32 累加，WMMA 预填充、KV 缓存、CUDA Graph | 稠密 Qwen2、Qwen2.5、Qwen3 和常规 Llama。等长批量 1 到 4，贪心解码。暂不支持 MoE 或缩放 RoPE。 |
| [vLLM 服务](docs/serving.zh-CN.md) | V1 插件、分页 KV 缓存、连续批处理、混合请求长度、滑动窗口、logit 软截断、解码图和可选的 KUDA 投影 | 单卡因果解码器。TITAN V 实测 vLLM 0.19.1 和 1Cat-vLLM 1.6.1，RTX 4090 实测 vLLM 0.35.0。 |
| 低显存注意力 | 在线 softmax、分组查询、局部窗口、分块掩码、软截断及一阶反向传播 | 支持 32、64、80、96、128 维。六个 PyTorch 目标均可使用 FP16 和 BF16 存储。另有 FA2 和 [FA3](docs/fa3.zh-CN.md) 显式接口。 |
| BF16 | Volta 和 Turing 在寄存器中展开 BF16 注意力输入，使用 FP32 计算。Ampere 和 Ada 的普通与分页注意力使用原生 BF16 矩阵指令和 FP32 累加。 | 保持设备能力和自动混合精度策略不变。FA3 还可用 E4M3FN 存储做推理。 |
| [FlashAttention 3 调用](docs/fa3.zh-CN.md) | QV 打分、不同的键值头宽、E4M3FN 缩放、分片合并和缓存调度信息校验 | 六个 Python 入口使用 KUDA 内核。缓存和 FP8 仅用于推理。 |
| 语音和图像 | Whisper 多语种识别、MMS-TTS 英语合成和 ViT 分类 | 每段 ASR 最长 30 秒，无时间戳。合成示例为单说话人。变长输入可能触发重新捕获。 |

## NVIDIA 安装与验证

以下为 NVIDIA 的独立解码和 PyTorch 示例。Radeon 运行 vLLM 请先按[独立的 ROCm 文本环境说明](docs/rocm-serving.zh-CN.md)准备，不要在同一环境混装其他示例的可选依赖。

在 Linux x86-64 或 WSL2 中进入仓库根目录。需要可用的 NVIDIA 驱动、GCC、CUDA 12.9 开发工具包和支持本机显卡的 PyTorch。实测 Python 3.12。安装包保留你选择的 PyTorch 版本。缺少合适的编译器或 PyTorch 时，可使用[工具链](toolchain/README.md)和[源码构建脚本](pytorch-volta/README.md)。

```bash
python -c 'import torch; print(torch.__version__, torch.cuda.get_arch_list(), torch.cuda.get_device_name(0))'
python -m pip install ".[gguf,models,test]"
python -m kuda.build --arch native --jobs 4
python -m kuda.doctor
python -m pytest -q tests
```

`native` 自动选择当前可见且受支持的 GPU。使用 `--arch ampere` 可交叉编译三个 Ampere 目标，`--arch ada` 生成 sm_89，`--arch all` 包含全部六个目标。默认缓存位于 `~/.cache/kuda-volta/kernels`，可通过 `KUDA_CACHE` 更改。每个 CUDA 上下文按需加载离线生成的机器码，KUDA 推理过程中不会调用编译器。

## 运行 Qwen3.5

下列命令下载指定版本并检查文件长度与 SHA-256。已有本地文件时，在第一条命令后加 `--offline` 可以只做校验。

```bash
python examples/qwen35_inputs.py 9B
q=models/Qwen3.5-9B-GGUF
python -m kuda.qwen35 "$q/Qwen3.5-9B-Q4_K_M.gguf" --tokenizer "$q/tokenizer.json" \
  --adaptive --prompt '计算 13 + 29。仅输出数字。'
python examples/router.py "$q/Qwen3.5-9B-Q4_K_M.gguf" --qwen35 --tokenizer "$q/tokenizer.json"
```

用 `python benchmarks/verify_hybrid.py` 在 CPU 上复核提交的实测记录。[对比与复现说明](benchmarks/QWEN35.md)列出了固定输入、自由生成和分流结果及各自的限制。

## 在单卡上跑 8B

下载[官方 Qwen3‑8B Q4_K_M](https://huggingface.co/Qwen/Qwen3-8B-GGUF) 及配套分词器，模型约占 5 GB 磁盘。命令行示例使用 Qwen 对话模板，默认在提示词中关闭思考输出。

```bash
python examples/fetch_inputs.py qwen3tokenizer qwen3q4
python -m kuda.generate models/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf \
  --tokenizer models/Qwen3-8B --prompt '计算 12 加 23 的和，只回复数字。'
python examples/router.py models/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf \
  --tokenizer models/Qwen3-8B/tokenizer.json
```

要让模型常驻显存，执行 `python -m kuda.console models/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf --tokenizer models/Qwen3-8B`。每行是独立请求，输入 `/route 我被重复扣款了` 可进行分类，`/quit` 退出。

使用 Q6 时改用 `qwen3q6` 和 `Qwen3-8B-Q6_K.gguf`。想用更小的模型，可执行 `python examples/fetch_inputs.py qwen05b` 和 `python -m kuda.generate models/Qwen2.5-0.5B-Instruct`。7B 的 FP16 权重超过单卡 12 GB，已验证用 TITAN V 和 RTX 2080 分层运行。[更多示例](docs/models.md)包含双卡、逐 token 调用、路由和草稿验证。

用 `python examples/fetch_inputs.py qwen05b qwen05q4` 可下载小模型的混合量化 GGUF 和分词器。[三张卡的配对实测](benchmarks/ADA.md#mixed-q5_0-and-q8_0-decode)使用相同的 Qwen2.5-0.5B 权重。TITAN V 在单请求、kvcc 编译下，关闭解码融合时为 437.2 token/s，开启后为 526.3 token/s。两组都使用 KUDA。

## 在 PyTorch 里调用

```python
import torch
import torch.nn.functional as F
import kuda

with torch.inference_mode():
    x = torch.randn(1, 1024, device="cuda", dtype=torch.float16)
    layer = torch.nn.Linear(1024, 256, device="cuda", dtype=x.dtype)
    y = kuda.PackedLinear.from_linear(layer, bits=4)(x)
    q = torch.randn(1, 8, 256, 64, device="cuda", dtype=x.dtype)
    with kuda.sdpa_kernel(strict=True) as mode:
        result = F.scaled_dot_product_attention(q, q, q, is_causal=True)
    print(y.shape, result.shape, mode.counts)
```

分发只在当前作用域生效。[算子文档](docs/operators.md)列出了各条路径的精度、梯度支持和回退计数。

## 语音和图像

```bash
python -m pip install ".[media]"
python examples/fetch_inputs.py asr vision samples
python -m kuda.media asr models/whisper-small data/aishell.wav --language zh
python -m kuda.media asr models/whisper-small data/jfk.flac --language en
python -m kuda.media vision models/vit-base-patch16-224 data/cats.png
```

[MMS-TTS 英语模型](https://huggingface.co/facebook/mms-tts-eng)权重采用 **CC BY-NC 4.0** 许可。确认用途符合条款后单独下载。输出文件名必须尚未被占用。

```bash
python examples/fetch_inputs.py tts
python -m kuda.media tts models/mms-tts-eng 'This is a test of local speech synthesis.' --output speech.wav
```

## 实测结果

**[TITAN V 的 Qwen2.5-7B 服务实测](benchmarks/SERVING.md#中文结论)**。在官方 vLLM 0.19.1 中，Q4_K_M 的 32 token 单请求从 69.05 提高到 87.90 tok/s，AWQ 也能在 sm_70 运行。1Cat 的 GPTQ 单请求从 26.34 提高到 89.81 tok/s，Q4 和 AWQ 的交错请求则保留引擎投影更快。[完整表格](benchmarks/results/titan-v/serving/tables.md)同时给出首 token 延迟和输出摘要。

### 独立推理和多媒体

<!-- summary:begin -->
在这台 TITAN V 上，KUDA 对短提示和 Whisper 的改善最明显。两边使用同一份 GGUF，在 GPU 选择下一个 token。下表为 128 token 提示和 64 步固定后续输入，两轮各 9 次请求的中位数。模型已驻留显存，计时不含加载和预热。

| 模型 | KUDA 首个预测 | llama.cpp 首个预测 | KUDA token/s | llama.cpp token/s | 首选 token 一致 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-7B Q4_K_M | 54.6 ms | 141.7 ms | 115.9 | 105.0 | 63/65 |
| Qwen2.5-7B Q6_K | 82.1 ms | 133.0 ms | 85.2 | 83.4 | 65/65 |
| Qwen3-8B Q4_K_M | 78.5 ms | 144.7 ms | 99.4 | 93.4 | 63/65 |
| Qwen3-8B Q6_K | 87.9 ms | 122.0 ms | 79.3 | 76.5 | 65/65 |

- **自主生成**的四组 Q4 测试里，两边每个 token 都相同。7B 的 Python 代码任务共产生 91 个 token（含结束符），KUDA 用时 855 毫秒，llama.cpp 用时 997 毫秒。这里只测耗时，没有执行或评价代码。
- **长提示**下差距缩小，部分项目由 llama.cpp 领先。1,024 token 输入时，8B Q4 分别为 90.6 和 90.7 token/s。持续运行期间曾触发软件热降频，报告另列了冷却后分开复测的结果。
- **Whisper small** 处理 4.2 秒中文和 11 秒英文音频分别用时 57 和 84 毫秒，Transformers 分别用时 191 和 299 毫秒。包含特征提取和文本解码，每个语言只有一个音频样本。
- **图像分类**与已使用 CUDA Graph 的 PyTorch SDPA 耗时接近。**BF16** 采用软件兼容方案。上表语言模型的激活使用 FP16。

[详细对比](benchmarks/README.md) · [逐次测量记录](benchmarks/results/titan-v) · [生成离线中英文报告](benchmarks/README.md#inspect-the-records)
<!-- summary:end -->

## CUDA 版本和许可

默认路径由 CUDA 12.9 NVCC 离线编译。可选的 `kvcc` 使用 Clang、CUDA 13.5.1 设备端头文件、CCCL 和 libdevice，再由 CUDA 12.9 的汇编器生成原生机器码。主机端保留 12.9 运行时。混合版 PyTorch 有 15 个 ATen 激活函数编译单元使用了 `kvcc`，其余部分使用原来的 12.9 工具链。推理包可以独立于混合版 PyTorch 使用。

[NVIDIA 的架构支持说明](https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers/)解释了离线编译支持的变化。本项目不会改变硬件能力、系统驱动或驱动报告的 CUDA 版本，无法直接运行仅支持更新架构的机器码或必须使用 CUDA 13 主机运行时的二进制文件。

本项目基于 [EwokOS 的 KUDA](https://github.com/MisaZhu/ewokos.projects/tree/0505a5c926c9fe1fbe1e385238653e50e0fab3a8/kuda) 进行独立移植。[贡献指南](CONTRIBUTING.md) · [来源与授权](docs/sources.md) · [NOTICE](NOTICE) · [Apache-2.0](LICENSE)。模型、样本与外部依赖分别适用自身条款。
