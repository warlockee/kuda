# 三张显卡上的 FlashAttention 3 接口实测

[English](FA3.md) · [接口与限制](../docs/fa3.zh-CN.md) · [完整复现步骤](FA3-REPRODUCE.md) · [原始记录](results/fa3)

**12 GB 的 TITAN V 可以用 KUDA 运行 Qwen3-8B Q6_K，读完 40,896 个词元，再回答关于文档的问题。** 实测使用 40,960 个缓存位置、FP8 KV 和 1,024 词元分块。两份文档仅有一个词元不同，目标城市从 Oslo 改成 Rome。[Q4](results/fa3/context-q4-40960-fp8.json) 和 [Q6](results/fa3/context-q6-40960-fp8.json) 都答对了两份文档。这个结果说明该配置可以装进显存并完成这组检索，长文质量还需要更大范围的验证。

[llama.cpp](https://github.com/ggml-org/llama.cpp/tree/f48d38cc2985ac28cab5e6414623ddaedcee496d) 在同一卡上使用相同两份权重也通过了 40K 检索。KUDA 的兼容价值在另一项任务中更明确。vLLM 0.19.1 默认 AWQ 加载器拒绝了 TITAN V，接入 KUDA 后该引擎能提供 Qwen2.5-7B-Instruct-AWQ 服务。两项测试的模型格式和接口不同。

在代码仓库根目录运行以下命令即可检查数据，打开生成的文件后可以切换显卡、编译器、模型、精度和测试输入。核验归档只需要 Python 3.10 或以上版本，无需显卡和模型。

```bash
python -S benchmarks/verify_fa3.py
python -S benchmarks/fa3_report.py kuda-fa3.html
python -S benchmarks/replay_awq.py --fa3 --output awq-demo.html
```

打开 `awq-demo.html` 可回放 [TITAN V 的一分钟实验](results/awq-fa3)。回放包括模型校验、默认加载失败、实时问答、算子路径及显卡读数。该次实录每种负载计时五轮，与后面的 [vLLM 多次启动对照](#vllm)分别统计。

## 兼容范围

[六个 Python 入口](../docs/fa3.zh-CN.md)的参数顺序和默认值对齐[这版上游接口](https://github.com/Dao-AILab/flash-attention/blob/0d0376354223f4be5ce48fb373f44753164431f9/hopper/flash_attn_interface.py)。KUDA 有独立的 CUDA 内核、缓存调度信息及精度限制。Volta 使用 FP16 Tensor Core 和 FP32 累加。BF16 在旧卡上使用 FP32 运算。FP8 是存储格式。旧卡缺少[Hopper 的 TMA 和 WGMMA](https://tridao.me/blog/2024/flash3/)，KUDA 不提供上游二进制 ABI。

- RTX 4090 上从固定版本源码编译了上游扩展，在 SM8x 路径抓取 40 组 FP16、BF16 输出、归一化统计量和部分梯度。实验缩减了编译范围，包括关闭上游 FP8 特化。[编译清单与限制](FA3-REPRODUCE.md#build-and-replay-the-upstream-control)列明了所有选项。
- TITAN V、RTX 2080 和 RTX 4090 分别用 NVCC 和 KVCC 编译的 KUDA 内核重放，共 240 次。每次都通过上游结果和 CPU FP64 两套参考的误差检查。与上游比较时，输出最大绝对误差分别为 FP16 的 0.000977 和 BF16 的 0.007813，均向上取整。
- 同一上游扩展在 TITAN V 和 RTX 2080 触发[架构检查](https://github.com/Dao-AILab/flash-attention/blob/0d0376354223f4be5ce48fb373f44753164431f9/hopper/flash_api_stable.cpp#L779-L790)。在 4090 上，常规 FP16、BF16 调用成功，本次 QV 和 E4M3FN 探针被拒绝。KUDA 的四个探针在三张卡上都通过。Ampere 只做了交叉编译和指令检查，Kepler 请看[单独的实现](../docs/kepler.zh-CN.md)。

要[在其他显卡上复核](FA3-REPRODUCE.md#check-another-gpu-without-a-model)，只需编译两个注意力模块，使用合成输入与 CPU FP64 对照，无需下载模型。单卡摘要与这三张卡的原始记录分开保存。

## 算子速度

以下是 NVCC 版本的 FP16 因果注意力。序列长 1,024，32 个查询头、8 个 KV 头，头宽 128。一次 CUDA Graph 内连续调用 16 次，取 11 组每次调用耗时的中位数，单位为微秒。反复读取相同输入可能有利于缓存。

| GPU | 原 KUDA | KUDA FA3 | 上游对照 |
| --- | ---: | ---: | ---: |
| [TITAN V](results/fa3/inside-nvcc-70.json) | 515.01 | 320.19 | 拒绝加载 |
| [RTX 2080](results/fa3/inside-nvcc-75.json) | 771.50 | 421.76 | 拒绝加载 |
| [RTX 4090](results/fa3/inside-nvcc-89.json) | 151.22 | 109.37 | 75.40 |

在 4090 上换成序列长 128、8 个查询头、2 个 KV 头、头宽 64 时，KUDA FA3 用 5.82 微秒，上游用 15.68 微秒。不同形状的胜负不同。完整报告另列直接调用和单次提交 CUDA Graph 的计时。

TITAN V 上使用 KVCC、序列长 1,024、8 个查询头、2 个 KV 头、头宽 128 时，FP16 的普通加载、寄存器预取、双缓冲分别为 205.06、200.26、211.52 微秒，特化路径为 161.60 微秒。双缓冲保留为对照。E4M3FN 特化路径为 274.88 微秒，预先展开为 FP16 则为 161.47 微秒，后者占用两倍输入空间且不含展开耗时。[算子记录](results/fa3/inside-kvcc-70.json)

## Qwen3 与 llama.cpp

[llama.cpp](https://github.com/ggml-org/llama.cpp/tree/f48d38cc2985ac28cab5e6414623ddaedcee496d) 也能在这张 TITAN V 上运行同一份 Q4 和 Q6 权重。以下 KUDA 使用 KVCC，FA3 只切换预填充。llama.cpp 将 37 层全部放在 GPU 上，开启 Flash Attention、CUDA Graph 和后端贪心采样。两个引擎使用相同 GGUF 和词元输入。主机线程、图管理和缓存容量取整方式有差异。

| 模型 | 输入 | 原 KUDA 总耗时 | KUDA FA3 总耗时 | llama.cpp 总耗时 |
| --- | ---: | ---: | ---: | ---: |
| Q4 | 128 | 710.59 ms | 710.16 ms | 804.17 ms |
| Q4 | 1,024 | 1,201.50 ms | 1,194.49 ms | 1,073.50 ms |
| Q4 | 2,048 | 1,742.51 ms | 1,722.68 ms | 1,514.28 ms |
| Q6 | 128 | 866.09 ms | 864.98 ms | 940.51 ms |
| Q6 | 1,024 | 1,302.98 ms | 1,297.44 ms | 1,188.78 ms |
| Q6 | 2,048 | 1,795.64 ms | 1,776.04 ms | 1,588.73 ms |

每组 12 次热运行，中位总耗时包括首词和随后 64 次决定。续文固定，方便逐位置对照。原 KUDA 与 FA3 在每组的 65 个位置都选出了相同词元。切换到 NVCC 后，Q4 的 2,048 词元总耗时从 1,537.88 降到 1,523.88 ms。完整报告保留了两套编译器，以及 llama.cpp 将分数读回 CPU 再选词的第二组对照。

**自由生成。** 同一条 49 词元的请求要求返回 1 至 24 的整数 JSON 数组。两种量化下，三条路径都生成了相同的 88 个词元，包含停止词元。以下速度只计算首词后的 87 步，括号中为含首词的总耗时。

| 模型 | 原 KUDA | KUDA FA3 | llama.cpp |
| --- | ---: | ---: | ---: |
| [Q4](results/fa3/sampler-q4.json) | 101.97 tok/s（906 ms） | 102.22 tok/s（904 ms） | 95.46 tok/s（968 ms） |
| [Q6](results/fa3/sampler-q6.json) | 81.29 tok/s（1,165 ms） | 81.22 tok/s（1,166 ms） | 77.86 tok/s（1,175 ms） |

**语义路由。** [Q4](results/fa3/llama-q4.json) 与 [Q6](results/fa3/llama-q6.json) 的三条路径在两个三分类集合上分别答对 54/54。在其中 36 条较难工单上，Q4 的单条中位耗时依次为 136.71、136.06、147.47 ms。分类限定在三个标签内，不能据此推断真实工单准确率或推测解码收益。

### 放开标签限制后，回答会变吗？

先固定[中英文各八题](fa3_quality.py)。五条路径接收完全相同的输入词元，分别用贪心解码自由生成，最多 48 个词元。纯文本只去掉首尾空白。结构化答案必须是单一 JSON 值，检查字段、类型和内容。题目要求只给数字时，带解释的回答也算未通过。

| 路径 | Q4 答对 | Q4 整段一致 | Q6 答对 | Q6 整段一致 |
| --- | ---: | ---: | ---: | ---: |
| llama.cpp 后端选词 | 10/16 | 15/16 | 12/16 | 15/16 |
| 原 KUDA 预填充和解码 | 10/16 | 16/16 | 12/16 | 16/16 |
| FA3 预填充、原解码（参照） | 10/16 | 16/16 | 12/16 | 16/16 |
| FA3 预填充、FP16 解码 | 10/16 | 16/16 | 12/16 | 16/16 |
| FA3 预填充、FP8 解码 | 11/16 | 13/16 | 12/16 | 16/16 |

[Q4](results/fa3/answers-q4.json) 和 [Q6](results/fa3/answers-q6.json) 的对照组都没通过英文算术、路由、字符串反转和数列题。Q4 还答错了 Python 求和题，中文排序题要求数组却返回了对象。llama.cpp 与参照仅在 Q4 的 JSON 空格、Q6 未写完的算术解释上有差异。FP8 改变了三条 Q4 回答，其中数列题由错变对。样本太少，无法推断 FP8 会提高准确率。

另将参照生成的词元逐个喂回模型，排除共用预填充分数的首词。FP16 在 [Q4](results/fa3/quality-q4.json) 和 [Q6](results/fa3/quality-q6.json) 上的第一候选分别有 187/187、183/183 次一致。FP8 分别为 184/187、183/183，平均每步 KL 散度为 0.00942 和 0.00167 nat。两项一致性统计都包含模型生成的停止词元。

另用 [Transformers 示例](../examples/fa3_transformers.py)在 TITAN V 与 RTX 2080 分别测试 Qwen3-0.6B、Qwen2.5-0.5B-Instruct 和 TinyLlama-1.1B-Chat-v1.0。Transformers 4.57.6 严格模式下每张卡分别调用 KUDA 84、48、176 次，六组生成词元均与 PyTorch SDPA 一致。每组只用默认首都问题检查一次单条、无填充的 FP16 请求。

## Whisper-small

TITAN V 上使用 KVCC，仅切换编码器注意力。每个样本计时 12 次。两条路径转写词元完全一致。两项时间有重叠。[KVCC 数据](results/fa3/model-kvcc-whisper.json) · [NVCC 数据](results/fa3/model-nvcc-whisper.json)

| 音频 | 编码器和交叉注意力 KV | 波形到文字 | 错误数 |
| --- | ---: | ---: | ---: |
| 英语 11 秒 | 14.65 → 13.02 ms | 88.01 → 87.17 ms | 0/22 词 |
| 普通话 4.204 秒 | 14.62 → 13.05 ms | 67.97 → 65.83 ms | 0/13 字 |

每种语言只测一条录音。此次没有测流式识别延迟、TTS 或真实语音服务并发。

## KV 缓存

前三列均使用 KVCC 内核，预填充固定为 KUDA FA3，改变解码阶段的读取方式。llama.cpp 的 [Q4](results/fa3/cache-q4-8192.json) 和 [Q6](results/fa3/cache-q6-8192.json) 使用相同的 GGUF 和输入词元，自行预填充并在 GPU 上贪心选词。缓存容量均为 8,192。每个引擎内第二轮倒序，每项计时 12 次。只计固定续文的 64 步，排除预填充和缓存回退。

| 模型 | 已缓存词元 | 原解码 | FA3 FP16 | FA3 FP8 | llama.cpp FP16 | llama.cpp Q8_0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4 | 2,048 | 91.48 | 93.29 | 83.64 | 90.26 | 87.77 |
| Q4 | 8,128 | 68.62 | 75.72 | 65.21 | 80.44 | 80.07 |
| Q6 | 2,048 | 74.43 | 75.52 | 68.87 | 75.03 | 73.07 |
| Q6 | 8,128 | 58.59 | 63.68 | 55.98 | 67.40 | 67.42 |

单位为 tok/s。2,048 时 KUDA FA3 FP16 领先，8,128 时 llama.cpp 领先。Q6 在 2,048 时的微小差距可能是测量波动。两个引擎的 FP16 KV 都占 1,152 MiB。KUDA FP8 占 576 MiB，解码时也压缩查询。llama.cpp Q8_0 算上分块缩放因子占 612 MiB。重复代码样本中，五条路径的首选词元 64/64 一致。KUDA 内部平均 KL 低于 0.000011 nat，但 FP8 个别词表分数的绝对差达到 29.13。

**长文容量。** 预留 40,960 个位置时，Q6 常驻模型约 6,442 MiB，FP8 KV 为 2,880 MiB。分块预填充仍需完整的隐藏状态和当前层的 FP16 K/V。实测 PyTorch 峰值分配为 9,935 MiB，Q4 为 8,307 MiB。问题放在预填充之后，回答完成时已写入 40,931 个位置。对同一 Q6 解码器，常驻模型、FP16 KV 和隐藏状态合计至少 12,521 MiB，已超过设备的 12,288 MiB。这是计算下限，未在该容量下运行 FP16。其他引擎可能采用不同的内存布局。

llama.cpp 用 [Q4](results/fa3/cache-q4-40960.json) 和 [Q6](results/fa3/cache-q6-40960.json) 将 37/37 层放在 TITAN V 上。相同的 40,960 个位置，Q8_0 KV 占 3,060 MiB。两份文档都答对，与 KUDA 的回答词元完全一致。180 MiB 的差距只涉及 KV 缓存，两套引擎的内存统计口径不同。llama.cpp 每次提交 512 个词元，KUDA 每块 1,024 个词元，期间都检查温度，因此不比较这组预填充耗时。

### 如何选择分片数

按 Qwen3-8B 的 32 个查询头、8 个 KV 头和 128 维头宽，分别读四层独立缓存。三张卡、两种编译器、两种精度、四种长度和 14 个分片数共 672 种组合。每组拿已存储的数值做 FP64 参考，最大绝对误差为 0.001904（向上取整）。这个检查不衡量 FP8 压缩本身的损失。

每种组合计时 11 次。下表给出已缓存 8,128 个词元时，单层读取中位耗时最短的分片数。短输入可能需要更少的分片，例如 4090 在 256 个词元时四组均为 16。

| GPU | KVCC FP16 | KVCC FP8 | NVCC FP16 | NVCC FP8 |
| --- | ---: | ---: | ---: | ---: |
| TITAN V | [20](results/fa3/splits-kvcc-70.json) | 20 | [30](results/fa3/splits-nvcc-70.json) | 20 |
| RTX 2080 | [10](results/fa3/splits-kvcc-75.json) | 40 | [16](results/fa3/splits-nvcc-75.json) | 40 |
| RTX 4090 | [32](results/fa3/splits-kvcc-89.json) | 32 | [32](results/fa3/splits-nvcc-89.json) | 32 |

**在 TITAN V 上验证整模型。** 先按上表为每种精度和编译器选定一个候选值，再对比自动策略的 16 个分片。两份会话按 1,024 词元分块预填充，核对首个输出分数和缓存字节完全一致。先测 8,128，再回退到 2,048。每对都跑相同的 64 步固定续文，各有六次先跑。速度按各自 12 次耗时的中位数计算，单位为 tok/s。胜场指候选值比自动策略更快的轮数。

| 编译器 | 权重 | KV | 分片 | 2,048 | 胜场 | 8,128 | 胜场 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| KVCC | Q4 | [FP16](results/fa3/paired-kvcc-q4-fp16.json) | 16 → 20 | 93.14 → 94.35 | 11/12 | 75.72 → 79.17 | 12/12 |
| KVCC | Q4 | [FP8](results/fa3/paired-kvcc-q4-fp8.json) | 16 → 20 | 84.00 → 85.55 | 11/12 | 65.32 → 69.59 | 11/12 |
| KVCC | Q6 | [FP16](results/fa3/paired-kvcc-q6-fp16.json) | 16 → 20 | 75.62 → 76.23 | 11/12 | 63.57 → 65.95 | 10/12 |
| KVCC | Q6 | [FP8](results/fa3/paired-kvcc-q6-fp8.json) | 16 → 20 | 69.40 → 70.45 | 11/12 | 56.18 → 59.18 | 12/12 |
| NVCC | Q4 | [FP16](results/fa3/paired-nvcc-q4-fp16.json) | 16 → 30 | 95.02 → 95.88 | 11/12 | 79.99 → 83.57 | 11/12 |
| NVCC | Q4 | [FP8](results/fa3/paired-nvcc-q4-fp8.json) | 16 → 20 | 86.87 → 88.16 | 10/12 | 71.43 → 74.45 | 10/12 |
| NVCC | Q6 | [FP16](results/fa3/paired-nvcc-q6-fp16.json) | 16 → 30 | 76.44 → 76.59 | 8/12 | 66.15 → 68.45 | 10/12 |
| NVCC | Q6 | [FP8](results/fa3/paired-nvcc-q6-fp8.json) | 16 → 20 | 70.37 → 71.10 | 9/12 | 59.83 → 61.77 | 9/12 |

候选值在 192 对计时中有 167 对更快。1,024 个位置的首选词元全部一致。各组平均 KL 的最大值为 0.00000611 nat（向上取整），个别词表分数的绝对差仍达到 21.80。这里只更改分片数，缓存精度保持不变。前面的开放问答则更改精度并让模型自由生成。

计时不含预填充、建图和回退。上面的 KV 表来自独立实验，预填充没有分块。默认仍自动选择。若要复测 NVCC 下的 Q4，可以在 `kuda.console` 中加上 `--capacity 8192 --fa3-kv fp16 --fa3-kv-splits 30 --prefill-chunk-size 1024`，再用实际请求验证。

### 轮换启动 KUDA 与 llama.cpp

先启动哪个引擎，会改变结果吗？我们在 TITAN V 上复测独立读取实验选出的 NVCC、FP16、30 分片配置。每对测试前后各启动一个新进程，同一时间只加载一个模型。每种权重各跑四对，两个引擎各有两次先启动。双方使用同一份 GGUF，均为 8,192 个位置分配 1,152 MiB 的 FP16 KV。预填充 8,128 个重复代码词元，再逐步输入相同的 64 个固定词元。每种权重的八次启动中，首词和随后 64 步的首选词元全部一致。

| 权重 | llama.cpp 词元/秒 | KUDA FA3 词元/秒 | 速度变化 | KUDA 更快的组数 | 各组速度变化范围 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Q4](results/fa3/crossover-q4.json) | 80.31 | 83.49 | +3.97% | 4/4 | +3.37% … +4.79% |
| [Q6](results/fa3/crossover-q6.json) | 67.46 | 68.56 | +1.63% | 4/4 | +1.42% … +1.95% |

每次启动预热两轮、计时六轮。表中速度为 64 除以各自 24 次耗时的中位数。最后两列将相邻两次启动配成一组，分别用六轮耗时的中位数计算速度，再与 llama.cpp 相比。百分比在四舍五入前计算。

计时包括 GPU 贪心选词和主机逐步读取结果，排除加载、预填充、建图和缓存回退。KUDA 每块 1,024 个词元，使用两个主机线程。llama.cpp 每块 512 个词元，使用 12 个线程。本次[轮换实验](FA3-REPRODUCE.md#alternating-engines)复用了调参时的输入。前面较长的固定提示词测试中，llama.cpp 的端到端耗时更短。自由生成和首词延迟需要单独看。

## vLLM

同一份 [Qwen2.5-7B-Instruct-AWQ](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ/tree/b25037543e9394b818fdfca67ab2a00ecc7dd641)，vLLM 0.19.1 默认 AWQ 加载器要求 `sm_75`，在 TITAN V 的 `sm_70` 上拒绝加载。KUDA 的 AWQ 和注意力插件可以运行。4090 上 vLLM 0.35.0 的默认日志显示 FlashAttention 2，和上文独立编译的 FA3 算子对照分开计算。

| GPU | 配置 | 单请求 tok/s | 四请求错峰 tok/s |
| --- | --- | ---: | ---: |
| TITAN V | 默认 AWQ | 拒绝加载 | 拒绝加载 |
| TITAN V | 原 KUDA | 89.31 | 147.30 |
| TITAN V | KUDA FA3 | 89.50 | 146.31 |
| RTX 4090 | 默认 | 131.68 | 214.45 |
| RTX 4090 | 原 KUDA | 127.09 | 204.40 |
| RTX 4090 | KUDA FA3 | 129.05 | 201.78 |
| RTX 4090 | KUDA FA3 + 引擎 AWQ | 134.30 | 217.94 |

[原始记录](results/fa3/vllm.json)包括每种配置两次独立进程启动，每次预热两轮、计时七轮。单请求输出 32 个词元，四请求合计 78 个，均除以合并后的耗时中位数。上下文上限 256，耗时包含预填充和调度，不含加载、分词及 HTTP。所有路径输出一致。小幅变化不足以证明稳定提速。批次间采集的功耗读数无法估算每词元能耗。

vLLM 的 `--fa3` 仅切换头宽 64 或 128、每请求最多 4 个查询位置的分页读取。7B 服务保留 FP16 KV，独立解码器的 FP8 选项单独测试。两张卡的 7 组 HTTP 测试覆盖 7B AWQ 及 0.5B BF16、Q4，共 28 个请求都返回 Paris，其中 14 个为流式。三张卡另测 0.5B 共享前缀，每条命中 432/447 词元，冷、热缓存输出一致。

[8K 前缀检查](../integration/check_fa3_prefix.py)在两张卡的四条路径上分别执行五次请求。每份输入有 8,157 个词元，仅第 2,740 个词元不同。页大小为 16。修改后命中 2,736 个词元，换序再次提交时各命中 8,144 个。全部 20 个回答与各自冷缓存的完整词元序列一致。
