# KUDA

**用手里的显卡运行量化语言模型。** KUDA 为部分 NVIDIA 显卡和 AMD Radeon RX 7600 XT 提供 vLLM 插件、独立 GGUF 解码器和 PyTorch 算子。

[English](README.md) · [下载首个预览版](https://github.com/warlockee/kuda/releases/tag/v0.3.0-alpha.1) · [使用指南](GUIDE.zh-CN.md) · [实测数据](benchmarks/README.md) · [提交复现结果](https://github.com/warlockee/kuda/issues/new?template=reproduction.yml)

[![默认 vLLM 拒绝加载后，TITAN V 启用 KUDA 跑通 Qwen2.5-7B-Instruct-AWQ](docs/assets/titan-v-replay.gif)](https://github.com/warlockee/kuda/releases/download/v0.3.0-alpha.1/kuda-titan-v-zh-CN.mp4)

**24 秒看 TITAN V 跑通 7B** · [下载中文短片](https://github.com/warlockee/kuda/releases/download/v0.3.0-alpha.1/kuda-titan-v-zh-CN.mp4) · [原速 60 秒](https://github.com/warlockee/kuda/releases/download/v0.3.0-alpha.1/kuda-titan-v-60s-zh-CN.mp4) · [双语交互回放](https://github.com/warlockee/kuda/releases/download/v0.3.0-alpha.1/kuda-titan-v-replay.html)

默认 AWQ 加载器在 `sm_70` 上拒绝启动。启用 KUDA 后，同一张 TITAN V、同一份权重，单请求达到 **89.51 tok/s**，四路错峰请求合计 **145.75 tok/s**。两项都包含预填充。[核对原始记录](benchmarks/results/awq-fa3/)。

## 哪些显卡跑过实机测试

| 显卡 | 实测范围 | 从这里开始 |
| --- | --- | --- |
| NVIDIA TITAN V · 12 GB | 在官方 vLLM 0.19.1 安装包上运行 Qwen2.5-7B-Instruct-AWQ。默认 AWQ 路径拒绝 `sm_70`，显式启用 KUDA 注意力和投影后，同一份权重成功生成回答。 | [复现实验](docs/serving.zh-CN.md) |
| AMD RX 7600 XT · 16 GB | 在 vLLM 0.35.0 上运行 Qwen3-8B 的 Q4 和 Q6 权重，支持 HIP 分页注意力以及 FP16、BF16 激活。 | [配置 ROCm](docs/rocm-serving.zh-CN.md) |
| NVIDIA RTX 2080 和 RTX 4090 | 两张卡都做过 FlashAttention 接口测试，4090 还做过模型与推理服务测试。 | [FA3 对照](benchmarks/FA3.zh-CN.md) · [Ada 实测](benchmarks/ADA.md) |

实测环境为 WSL2 中的 Ubuntu 24.04。TITAN V 的结果不能直接推广到 V100。[Ampere](benchmarks/results/targets/) 已检查编译结果和指令，[Kepler](docs/kepler.zh-CN.md) 提供实验性解码器，两者仍待实卡验证。

## 没有显卡也可以复核

下载 [TITAN V 双语回放](https://github.com/warlockee/kuda/releases/download/v0.3.0-alpha.1/kuda-titan-v-replay.html) 或 [Radeon 实测对比](https://github.com/warlockee/kuda/releases/download/v0.3.0-alpha.1/kuda-radeon.html)，在浏览器中打开即可离线查看。

精彩版压缩了启动时间，并放慢了回答。切换到 60 秒原速版可以按原始时间检查每个事件。播放器随 `main` 更新，预览版标签保留早期播放器。两者使用同一份实验记录。

要从原始记录重新生成报告，请在空目录中使用 Git 和 Python 3.12 执行以下命令。它们只复核测量记录，不下载模型，也不会给本机跑分。

```bash
git clone --branch main --depth 1 https://github.com/warlockee/kuda.git
cd kuda
python -B -S benchmarks/replay_awq.py --fa3 --output titan-v.html
python -B -S -m benchmarks.verify_rocm_serving
python -B -S -m benchmarks.rocm_report radeon.html --lang zh
```

在仓库目录打开 `titan-v.html` 和 `radeon.html`。注意力测试可运行 `python -B -S benchmarks/fa3_report.py fa3.html` 复核，也可以下载 [FA3 对比报告](https://github.com/warlockee/kuda/releases/download/v0.3.0-alpha.1/kuda-fa3.html)。

## Radeon 上的提速来自哪里

**单张 RX 7600 XT 运行 Qwen3-8B。** 两组使用同一份模型文件和 FP16 激活，单请求输入 128 个 token，贪心生成 64 个。预热后测量五次，取引擎耗时中位数，含预填充，不含模型加载和 HTTP。

| 权重 | 原版 vLLM + GGUF 插件 | vLLM + KUDA | 吞吐比 | 逐 token 一致的对话 |
| --- | ---: | ---: | ---: | ---: |
| Q4_K_M | 12.97 tok/s | 42.64 tok/s | **3.29×** | 32/32 |
| Q6_K | 8.31 tok/s | 36.16 tok/s | **4.35×** | 32/32 |

[拆分注意力和投影](docs/rocm-serving.zh-CN.md#拆开注意力和投影)后发现，Q4 短请求的主要收益来自直接读取压缩权重的投影。对话一致只表示两组输出相同。[任务答对率](docs/rocm-serving.zh-CN.md#q4-bf16-和任务正确率)另行评分。

**已经在用 llama.cpp？** 同一张 Radeon 在[另一组固定 token 解码测试](docs/rocm-serving.zh-CN.md#比较时要区分三种负载)中使用 Q4，KUDA 为 47.38 tok/s，llama.cpp 为 45.02 tok/s。TITAN V 上也有[部分并发负载](benchmarks/SERVING.md#中文结论)保留引擎原有投影更快。迁移前请按实际负载复测。

## 用自己的显卡运行

- **NVIDIA** · 准备支持本机显卡的 PyTorch，按[编译指南](docs/build.md)生成 CUDA 内核。可尝试 [Qwen3-8B](GUIDE.zh-CN.md#在单卡上跑-8b)、[Qwen3.5 路由](benchmarks/QWEN35.md)或 [vLLM 插件](docs/serving.zh-CN.md)。
- **AMD** · 按[独立解码指南](docs/rocm.zh-CN.md)或 [vLLM 文本服务指南](docs/rocm-serving.zh-CN.md)准备隔离环境。建议从 Q4_K_M 权重和 FP16 激活开始。
- **PyTorch** · 查看[算子示例](docs/operators.md)、[注意力接口](docs/fa3.zh-CN.md)和[语音、图像示例](GUIDE.zh-CN.md#语音和图像)。

预览版提供 Python 代码和内核源码，按选定显卡在本地编译。wheel 不含驱动、PyTorch 运行时、模型权重或编译好的 GPU 镜像。

## 使用边界与反馈

KUDA 使用自身的内核实现[六个 FlashAttention-3 Python 入口](docs/fa3.zh-CN.md)。Volta 和 Turing 的 BF16 注意力采用 FP32 计算，Radeon 路径使用原生 BF16 矩阵指令。部署前请阅读 [Q6 BF16 预热故障](docs/rocm-serving.zh-CN.md#q6-bf16-的稳定性)和 [8K 启动复测](docs/rocm-serving.zh-CN.md#8k-长文和前缀复用)。故障根因尚未定位。

[提交成功或失败的复现结果](https://github.com/warlockee/kuda/issues/new?template=reproduction.yml)时，请说明显卡、软件版本、工作负载、对照方案和第一条脱敏错误。请勿公开凭据、私有路径或客户输入。

[贡献指南](CONTRIBUTING.md) · [Apache 2.0](LICENSE) · [NOTICE](NOTICE) · [来源和模型条款](docs/sources.md)

本项目基于 [EwokOS 的 KUDA](https://github.com/MisaZhu/ewokos.projects/tree/0505a5c926c9fe1fbe1e385238653e50e0fab3a8/kuda) 进行独立移植。仓库许可适用于项目代码，第三方依赖、模型权重与样本各有其许可条款。
