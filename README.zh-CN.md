# 在 Volta 上使用 KUDA

[English](README.md) · [实测数据与复现方法](benchmarks/README.md) · [算子接口](docs/operators.md) · [编译指南](docs/build.md)

这个项目让 12 GB 的 NVIDIA TITAN V 可以直接运行量化 Qwen、Llama、短语音识别、单说话人语音合成和图像分类。代码包括离线编译的推理算子、PyTorch 接口、Linux 版 KUDA 驱动桥接层、实验编译器和 PyTorch 2.15.0 源码构建脚本。

**实验版 0.2.0。** 已在 WSL2 的 Ubuntu 24.04 上用 TITAN V（`sm_70`）和 RTX 2080（`sm_75`）验证。除标明双卡的测试，性能数据都来自 TITAN V。V100 等其他型号尚未实测。

## 能力和限制

| 场景 | 已实现 | 适用范围 |
| --- | --- | --- |
| 本地模型和路由 | 直接读取 GGUF，Q4、Q6、Q8 权重按需解包，FP16 激活，FP32 累加，WMMA 预填充、KV 缓存、CUDA Graph | 稠密 Qwen2、Qwen2.5、Qwen3 和常规 Llama。等长批量 1 到 4，贪心解码。暂不支持 MoE 或缩放 RoPE。 |
| 低显存注意力 | 在线 softmax、分组查询、因果偏移及一阶反向传播 | FP16 头维度 32、64、80、96、128。超出范围的 FP16 SDPA 调用可交回 PyTorch。 |
| BF16 兼容 | 保留 BF16 存储，矩阵乘按块缩放后检查能否无损转成 FP16，不满足时回退 FP32。注意力使用 FP32 运算。 | Volta 没有原生 BF16 Tensor Core。兼容路径按算子启用，精度和开销需单独验证。 |
| 语音和图像 | Whisper 多语种识别、MMS-TTS 英语合成和 ViT 分类 | 每段 ASR 最长 30 秒，无时间戳。合成示例为单说话人。变长输入可能触发重新捕获。 |

## 安装与验证

在 Linux x86-64 或 WSL2 中进入仓库根目录。需要可用的 NVIDIA 驱动、GCC、CUDA 12.9 开发工具包和支持本机显卡的 PyTorch。实测 Python 3.12。安装包保留你选择的 PyTorch 版本。缺少合适的编译器或 PyTorch 时，可使用[工具链](toolchain/README.md)和[源码构建脚本](pytorch-volta/README.md)。

```bash
python -c 'import torch; print(torch.__version__, torch.cuda.get_arch_list(), torch.cuda.get_device_name(0))'
python -m pip install ".[gguf,models,test]"
python -m kuda.build --arch 70 --jobs 4
python -m pytest -q tests
```

如果两张卡都对测试进程可见，编译时使用 `--arch 70,75`。默认缓存位于 `~/.cache/kuda-volta/kernels`，可通过 `KUDA_CACHE` 更改。每个 CUDA 上下文按需加载离线生成的机器码，KUDA 推理过程中不会调用编译器。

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
