# 把 Radeon RX 7600 XT 用作 KUDA 开发节点

[English and reproduction scripts](rocm.md) · [原始记录](../benchmarks/results/rocm-gfx1102/) · [离线复核程序](../benchmarks/verify_rocm.py)

**可以承担 AMD 算子开发和独立解码器回归。** KUDA 在 RX 7600 XT 上直接加载并生成了 Qwen3-8B Q4_K_M 和 Q6_K。两种权重各跑 16 个中英文用例，各自的输出词元与 TITAN V 上的 KUDA 全部一致。按原题的答案及格式要求评分，Q4 为 10/16，Q6 为 12/16。跨设备一致也会保留模型原有错误。

## 使用范围

* 设备为 `gfx1102`、32 通道，显存可见 16,344 MiB。实测系统为 Windows 11、WSL2、Ubuntu 24.04、Python 3.12、ROCm 10.2.0、PyTorch 2.15.0+rocm10.2.0。PyTorch 提示 WSL 提供的计算单元拓扑不一致，采用了推导值。本文只报告实测数据。选择正式部署平台时另查 [AMD 的 WSL 支持清单](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/wsl/wsl_compatibility.html)。
* [HIP 版本的 PyTorch](https://docs.pytorch.org/docs/main/notes/hip.html) 仍使用 `torch.cuda` 接口。KUDA 只在 ROCm 版 PyTorch 下选择 HIP 路径，拒绝伪造的 GFX 版本、其他架构和 64 通道执行模式。编译使用 `amdclang++`，运行时自动校验代码和二进制摘要，在 PyTorch 当前流加载和调用离线编译的内核。
* 本页记录独立 GGUF 解码、FP16 缓存和图回放。[Radeon 推理服务](rocm-serving.zh-CN.md)单独验证了 vLLM、FA3 接口、分页缓存、原生 BF16 和 HTTP 服务。其他 Radeon 型号及跨厂商拆分模型尚未验证。

## 在已有的 ROCm 环境复测

准备带有 HIP 的 PyTorch、`amdclang++` 和 `libamdhip64.so`，只暴露待测卡。扩展测试和 GGUF 加载还需 NumPy 与 gguf-py 0.19.0。自由文本输入另需 tokenizers 0.22.2。可使用预装了 ROCm PyTorch 的独立环境，进入仓库根目录运行以下命令。缓存目录须由可信用户控制。

~~~bash
# In a ROCm shell at the checkout root
export PYTHONPATH="$PWD/src:$PWD"
export KUDA_ROCM_CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/kuda-rocm"
python -m kuda.rocm build
python -m kuda.rocm check
python -m kuda.rocm check --gguf
~~~

核心检查在非默认流运行，用 CPU 参考值核对打包、查表、投影、SwiGLU 及其梯度、残差 RMSNorm、RoPE、KV 写入和分组查询解码。测试涵盖不完整分块、不同前缀长度和填有 NaN 的未来槽位。`--gguf` 额外对照 gguf-py 解出的六种格式。共 107 项比较，最大绝对误差为 0.001953125。独立的 rocprofv3 记录中，能识别出 [85 个 KUDA 内核、131 次调度](../benchmarks/results/rocm-gfx1102/trace.json)。

[项目的权重下载脚本](../examples/fetch_inputs.py)可按固定版本准备 `qwen3tokenizer`、`qwen3q4` 和 `qwen3q6`。在本地已有相同文件时直接指定路径。自由问答使用分词器，回归测试直接使用存档中的输入词元。命令会在加载前验证指定文件的 SHA-256。

~~~bash
root=/path/to/inputs/models
model="$root/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf"
python -m kuda.generate "$model" --tokenizer "$root/Qwen3-8B/tokenizer.json" \
    --prompt 'What is the capital of Canada? Answer with just the city.' --max-new-tokens 16
out=$(mktemp -d)
python -m benchmarks.rocm_qwen "$model" "$out/answers.json" --mode answers
python -m benchmarks.rocm_qwen "$model" "$out/graph.json" --mode graph
~~~

## 与本机 llama.cpp 对照

**Q4 的首词延迟以 llama.cpp 较低，解码以 KUDA 较快。Q6 的两项指标都是 KUDA 较好。** 这是同一卡、同一 GGUF 文件、同一输入的当前部署对照。已有的 llama.cpp 1.2.0 编译时关闭了 HIP 图和 FlashAttention，KUDA 开启了解码图。这里的差距包含构建配置的影响。

| Qwen3-8B 权重 | 路径 | 首词元 ms | 解码 tok/s | 总耗时 ms | 与 llama.cpp 首选词元一致 |
|---|---|---:|---:|---:|---:|
| Q4_K_M | block4 | 992.34 | 47.55 | 2,338.17 | 64/65 |
| Q4_K_M | wmma | 139.72 | 47.54 | 1,486.12 | 64/65 |
| Q4_K_M | graph | 138.83 | 47.50 | 1,487.21 | 64/65 |
| Q4_K_M | llama.cpp | 112.28 | 45.02 | 1,533.79 | 65/65 |
| Q6_K | block4 | 986.60 | 39.24 | 2,618.22 | 65/65 |
| Q6_K | wmma | 130.48 | 39.26 | 1,760.74 | 65/65 |
| Q6_K | graph | 129.40 | 39.25 | 1,759.91 | 65/65 |
| Q6_K | llama.cpp | 155.72 | 36.40 | 1,914.27 | 65/65 |

`block4` 是每次处理四个提示词元的初版路径。`wmma` 每次处理 128 个，四行以上的投影进入 [RDNA 3 矩阵内核](../src/kuda/csrc/rocm/prefill.hip)，按需在片上解包权重，FP16 输入、FP32 累加。分块在 1 到 256 之间可调。两者使用相同的解码图。切换后 Q4 和 Q6 首词时间分别减少 85.92% 和 86.78%。`graph` 再加入提示词图回放，在这个用例里额外收益很小。矩阵指令的数据布局参考 [AMD GPUOpen](https://gpuopen.com/learn/wmma_on_rdna3/)。

相对表中的 llama.cpp，`graph` 的 Q4 解码快 5.49%，首词多用 26.55 毫秒，整轮少用 3.04%。Q6 解码快 7.82%，首词少用 26.32 毫秒，整轮少用 8.06%。首次捕获有额外开销。权重已加载后，两次独立进程首次使用提示词图的首词时间分别落在 Q4 的 726–810 毫秒、Q6 的 733–791 毫秒范围。不能把热运行结果直接套在一次性请求上。

### 测量方法与差异

* 每行使用两个新进程，第二次启动顺序颠倒。每个进程预热两次，计时五次。首词、解码和总时间分别取十次中位数。解码速率为 64 除以解码秒数。批量为一，缓存容量 256，FP16，未复用前缀。双方都把每一步的首选词元返回主机，均排除模型加载和分词。
* 预填充 128 个词元，再强制输入[相同的 64 个词元](../benchmarks/results/titan-v/fixtures/qwen-128.ids)，含首词共核对 65 个位置。Q6 全部一致。Q4 在从零计数的第 57 个位置，KUDA 选了 ID 198，llama.cpp 选了 ID 374。[未计时的分数复核](../benchmarks/results/rocm-gfx1102/q4-margin.json)重现了两边的选择，前五个候选集合相同，第一、二名分差分别为 0.0625 和约 0.0088。固定回放不能替代自由生成质量评估。
* 16 题问答时 PyTorch 统计的已分配显存峰值为 Q4 约 4,857 MiB、Q6 约 6,486 MiB，未涵盖全部驱动开销。每个进程前后的 AMD SMI 采样均未报降频。短时采样不足以判断连续满载功耗或长时间稳定性。

## 如何复核

在仓库根目录执行 `python -S benchmarks/verify_rocm.py` 即可在 CPU 上核对源码摘要、输入、输出、硬件记录、打分和全部中位数。实机重跑见[完整命令](rocm.md#reproduce)。llama.cpp 的构建没有报告可识别的 Git 提交号，因此存档记录可执行文件及链接库的 SHA-256。无需配置常驻服务或自动 CI。
