# 在 Volta、Turing、Ampere、Ada 和 RX 7600 XT 上运行 KUDA

[英文版与完整接口说明](serving.md) · [实测与复现](../benchmarks/SERVING.md) · [算子约定](operators.md) · [RX 7600 XT · HIP / BF16](rocm-serving.zh-CN.md)

RX 7600 XT 使用独立的 [ROCm 构建流程](rocm-serving.zh-CN.md)。vLLM 0.35.0 已实测 BF16、Qwen3-8B 的 Q4_K_M 和 Q6_K、共享前缀与流式对话。Q6_K 的 BF16 模式仍处于实验阶段。下文说明 NVIDIA 环境。

[FA3 专项实测](../benchmarks/FA3.zh-CN.md#vllm)包含 TITAN V 与 RTX 4090 的 AWQ 路径和 8K 缓存检查。在仓库根目录运行 `python -m integration.check_fa3_prefix models/Qwen2.5-7B-Instruct-AWQ --path fa3`，可检查只改一个词元时，后续缓存页是否按预期失效。

Kepler 可使用[独立 GGUF 推理路径](kepler.zh-CN.md)或 [vLLM CPU 调度路径](kepler-vllm.zh-CN.md)。下文的 vLLM 插件和 FlashAttention 接口依赖现代 PyTorch 环境。

## 先看自己的显卡

| 架构 | vLLM 的 GPU 路径 | 已验证的范围 |
| --- | --- | --- |
| Volta `sm_70` | FP16 注意力与 KV，FP32 累加 | TITAN V 上跑通 Qwen2.5-7B、官方 vLLM 0.19.1 和 1Cat-vLLM 1.6.1 |
| Turing `sm_75` | FP16 注意力与 KV，FP32 累加 | RTX 2080 上跑通并发聊天、流式响应、分块预填充和共享前缀 |
| Ampere `sm_80/86/87` | FP16 与原生 BF16 注意力和 KV，FP32 累加 | NVCC 和 kvcc 已离线编译，检查了机器码。尚无 Ampere 实机数值或吞吐结果。`sm_87` 仅覆盖设备代码，未测试 Jetson 主机环境 |
| Ada `sm_89` | FP16 与原生 BF16 注意力和 KV，FP32 累加 | [RTX 4090](../benchmarks/ADA.md) 已在 vLLM 0.35.0 验证 BF16 与混合量化 GGUF、分块预填充、共享前缀、普通与流式并发聊天。7B 服务性能数据来自 TITAN V。 |

KUDA 提供 FlashAttention 2 和 3 Python 调用。用 `from kuda import flash_attn as fa2, flash_attn_3 as fa3` 显式导入。[FA3 指南](fa3.zh-CN.md)介绍六个公开入口、QV、FP8 存储、确定性反向和 KUDA 专用调度信息。这里不支持 dropout 和 ALiBi。

## 注意力窗口与缓存

`fa3.flash_attn_func(q, k, v, causal=True, window_size=(127, 0), attention_chunk=512, softcap=30.0)` 让每个查询在当前 512 个 token 的分块内，最多看见含自身在内的 128 个键。窗口与分块、因果掩码取交集。缩放后的分数 `s` 按 `30*tanh(s/30)` 软截断。整行都被遮挡时输出为零，LSE 为负无穷。稠密路径支持一阶梯度。

- FA2 与 FA3 兼容接口均支持 `window_size` 和 `softcap`。FA3 还支持 `attention_chunk`。变长请求可用 `seqused_q`、`seqused_k` 标记各段的实际长度。填充区的输出和梯度为零。
- 缓存接口用 `cache_leftpad` 指定有效前缀起点，`cache_seqlens` 表示追加前的绝对结束位置。FA3 可用 `cu_seqlens_q` 和 `cu_seqlens_k_new` 分别标记各段查询和追加键的边界。`rotary_seqlens` 可单独指定旋转位置。FA2 的 `num_splits=2..32` 要求每个请求最多四个查询。FA3 可显式分为 2 到 256 片，并按需返回归一化后的各个分片。调用者负责更新长度和独占写入页。
- 在 TITAN V 和 RTX 2080 上，显式注意力接口直接读取 BF16 存储，在寄存器中展开为 FP32 计算，无须复制整份 KV 缓存。vLLM 插件在这两种架构上仍要求 FP16。vLLM 传入的滑动窗口长度包含当前 token，插件还支持 `logits_soft_cap`。
- [回归测试](../tests/test_local_attention.py)覆盖跨页、已释放的前缀页、变长请求、图重放和超出 FP16 范围的输入。

## 复现 TITAN V 的 AWQ 实验

先在独立环境按下文安装官方 vLLM 0.19.1、PyTorch 2.10.0+cu128 与 KUDA 插件并编译 sm_70 内核。以下命令先获取权重，再用本地引擎验证，无需开放服务端口。

```bash
python examples/fetch_inputs.py qwen7awq
mkdir -p local
CUDA_VISIBLE_DEVICES=0 python benchmarks/awq_demo.py models/Qwen2.5-7B-Instruct-AWQ local/awq.json --answer
```

要验证 TITAN V 上的 FA3 分页解码，可加 `--fa3` 并换一个输出文件名。默认 vLLM 子进程不加载 KUDA 插件，也不接收 FA3 选项。第二个进程必须记录 `fa3_decode`、`prefill` 和 AWQ 投影。若实际运行的是原解码器，核验会失败。`--check` 可在 CPU 上复核结构化计时和输出，无需安装 torch 或 vLLM。额外的问答不计时。

```bash
CUDA_VISIBLE_DEVICES=0 python benchmarks/awq_demo.py models/Qwen2.5-7B-Instruct-AWQ local/awq-fa3.json --fa3 --answer
python -S benchmarks/awq_demo.py --check local/awq-fa3.json --fa3
```

[启动器](../benchmarks/awq_demo.py)先校验五个文件的 SHA-256，再从同一 Python 环境启动两个独立进程。第一个禁用通用插件，按模型配置选择 AWQ。它必须报告最低要求 75、当前能力 70，其他错误均判为失败。第二个显式启用 `VLLM_PLUGINS=kuda`、KUDA 开关、`attention_backend="CUSTOM"` 和 `quantization="kuda_awq"`。整个过程不预加载动态库或更改设备能力。两组都配置 FP16、256 个 token 的上下文和解码图。`--answer` 在计时后额外输出一个实时回答。

未启用 `--fa3` 的原 KUDA 解码器两次独立实测中，单请求生成 32 个 token 的端到端吞吐为 **88.37–89.52 tok/s**。四个交错请求共生成 78 个 token，合计 **141.55–141.84 tok/s**。每组预热两次，输出数量除以五次计时的中位数。计时包含预填充，排除加载、分词和 HTTP。运行 `python benchmarks/verify_hybrid.py --suites serving` 可在 CPU 上核验[原始记录](../benchmarks/results/targets/qwen35/inference/serving)。

**[另一次 FA3 录制](../benchmarks/results/awq-fa3)分别测得 89.51 和 145.75 tok/s。** 这次单独启动，每种负载先预热两轮再计时五轮。[FA3 服务对照](../benchmarks/FA3.zh-CN.md#vllm)每条路径启动两次，每次计时七轮。小幅差异无法证明稳定提速。解决加载问题还依赖插件提供的 AWQ 投影。

只需 Python 3.10 或更高版本和当前分支的源码。运行 `python -S benchmarks/replay_awq.py --fa3 --output demo.html`，打开新文件，选择 24 秒精彩版或 60 秒原速版。精彩版有原创配乐，右上角保留原始时间。原速版按宿主收到事件的时间显示，支持跳到预热样本、英文问答和成绩。两个版本均为离线重绘。

`--video path/to/KUDA-FA3-60s.mp4` 只校验原始 12 帧/秒录像的大小和 SHA-256。新剪辑和原速重绘版的校验值见 [REPLAY-SHA256SUMS](https://github.com/warlockee/kuda/releases/download/v0.3.0-alpha.1/REPLAY-SHA256SUMS)。

这只证明特定版本的一条路径。[1Cat 的四请求 AWQ 实验](../benchmarks/SERVING.md)中，其原有路径更快。[Qwen3.5 文本解码器](../benchmarks/QWEN35.md)走另一条 GGUF 路径。

### 验收本机 HTTP 接口

在上述固定环境中执行。脚本只在本机回环地址临时启动服务，检查模型清单，再并发发出两个普通请求和两个流式请求，最后检查实际调用的算子并停止服务。

```bash
VLLM_PLUGINS=kuda CUDA_VISIBLE_DEVICES=0 python integration/check_server.py models/Qwen2.5-7B-Instruct-AWQ --report
VLLM_PLUGINS=kuda CUDA_VISIBLE_DEVICES=0 python integration/check_server.py models/Qwen2.5-7B-Instruct-AWQ --report --prefix-cache
```

[两次本机记录](../benchmarks/results/targets/qwen35/http.json)中 8 个请求都返回 Paris，流式请求包含结束标记。两次均确认运行了 KUDA 的分页预填充、解码和 AWQ 投影。第二次启用了前缀缓存，分块预算为 32 个 token。本实验没有测量缓存命中率、持续服务吞吐或公网安全性。

### 用 FA3 读取短请求的分页缓存

```sh
python -m kuda.build --arch native --only attention fa3 quant
python -m kuda.serve models/Qwen2.5-7B-Instruct-AWQ --fa3 --trace --prefix-cache
```

可选的 `--fa3` 会给工作进程设置 `KUDA_VLLM_FA3=1`。嵌入引擎时可在启动前设置这个环境变量。头宽为 64 或 128、同批每个请求最多有四个查询位置时，走分组缓存内核。首次调用的跟踪记录会显示 `paged_fa3_decode executed`。长分块沿用原有分页路径。vLLM 仍负责管理共享页、长度和槽位。TITAN V 和 RTX 2080 上的插件使用 FP16 页，[独立解码器的 FP8 缓存](fa3.zh-CN.md)需要另外选择。

临时目录太深会触发 ZeroMQ 的 IPC 路径长度错误。可在启动服务的终端里执行 `export VLLM_RPC_BASE_PATH="$(mktemp -d /tmp/kuda-XXXXXXXX)"`，用短路径的私有目录承载套接字。服务退出后可删除该空目录。

### 在 Volta 上让七个查询头共用一次 KV 读取

Qwen2.5-7B 有 28 个查询头和 4 个 KV 头，每个 KV 头供 7 个查询头使用。可选内核让同一线程块读取一段 KV 后，同时更新 7 组 FP32 softmax 状态。其他形状继续使用原有内核。

在 TITAN V 上先准备 vLLM 0.19.1 环境和指定版本的 AWQ 权重。基础模块和可选模块应使用同一个 `KUDA_CACHE`。

```sh
python -m kuda.build --compiler nvcc --arch 70 --only attention fa3 quant fa3_gqa7
KUDA_VLLM_FA3_GQA7=1 python -m kuda.serve models/Qwen2.5-7B-Instruct-AWQ \
  --fa3 --prefix-cache --trace --context 8192 --chunk 512 --port 8017 --name kuda-awq
```

嵌入服务时，在工作进程导入 KUDA 前设置环境变量。它只读取一次，保证 CUDA Graph 重放期间的调度稳定。在 `sm_70` 上开启选项后，工作进程会预加载额外的内核文件。缺少文件会在写缓存前报错。去掉环境变量并重启可恢复默认 FA3，同时去掉 `--fa3` 可恢复原 KUDA 分页读取。

该内核只处理 FP16、28 个查询头、4 个 KV 头、头宽 128、每页 16 个词元、页表容量 2,048 到 8,192 的情况。每次 1 到 4 个请求，每个请求一个查询位置，使用完整因果注意力，不限制分数。图按页表容量选择内核，序列的实际长度可以更短。80 个 SM 上按批量分别使用 40、20、13、10 个分片。引擎仍负责页共享和写入位置。公开 FA3 接口、预填充、显式分片数及其他显卡的调度不变。

## 启动本地服务

在仓库根目录使用 Linux x86-64、Python 3.12、GCC 和 CUDA 12.9 开发工具。为 vLLM 单独创建环境，避免与独立推理、语音和图像示例的 Transformers 4 依赖冲突。选择对应的 GPU 序号。下载脚本会联网获取固定版本的模型，已有本地权重可以跳过。

```bash
python3.12 -m venv ~/venvs/kuda-vllm
source ~/venvs/kuda-vllm/bin/activate
python -m pip install 'vllm==0.19.1' 'transformers==5.5.4' 'gguf==0.19.0' pytest
python -m pip install --no-deps .
export CUDA_VISIBLE_DEVICES=0
python -m kuda.build --compiler nvcc --arch native
python -m kuda.doctor
python examples/fetch_inputs.py qwen7awq
python -m kuda.serve models/Qwen2.5-7B-Instruct-AWQ --trace
```

另开终端发送请求。服务只监听本机，按 Ctrl+C 停止。它不会自动随系统启动。

```bash
curl -sS --noproxy '*' http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"kuda","messages":[{"role":"user","content":"请用一句话解释什么是前缀缓存。"}],"temperature":0,"max_tokens":64}'
```

- 默认上下文 2,048 个 token，最多四路并发，占用预算为显存的 80%。`--memory` 可以下调预算。`--eager` 关闭 CUDA Graph。`--prefix-cache --chunk 32` 启用共享前缀，每步预填充预算为 32 个 token。
- AWQ GEMM 和连续分组的 GPTQ INT4 自动启用 KUDA 投影，使用 FP16 激活。GPTQ 排序分组、AWQ GEMV、分片权重和量化输出头尚未支持。7B 的全 FP16 权重已超过 12 GB。
- 对 Qwen2/2.5 GGUF，先用 `python -m kuda.normalize_gguf original.gguf normalized.gguf` 单独生成形状规范化的文件，保留原件。启动 `python -m kuda.serve normalized.gguf --tokenizer models/Qwen2.5-7B-Instruct --gguf-projections --trace`。去掉 `--gguf-projections` 可以只换注意力后端。
- vLLM 负责排队、连续批处理和缓存页分配。KUDA 负责写入 KV、分块预填充、解码和可选的低比特投影。当前限单 GPU、因果自注意力和 32/64/80/96/128 维注意力头。

## RTX 4090 与 vLLM 0.35

4090 实测环境为 Python 3.12、PyTorch 2.14.0+cu130、vLLM 0.35.0、Transformers 5.25.1 和 gguf 0.19.0。请在独立环境用 `python -m pip install --no-deps .` 安装 KUDA 并选择 `sm_89` 缓存。[上游 GGUF 支持](https://docs.vllm.ai/en/v0.35.0/features/quantization/gguf/)已迁至[独立插件](https://github.com/vllm-project/vllm-gguf-plugin)，本次使用 `vllm-gguf-plugin==0.0.5`。如果通过 `VLLM_PLUGINS` 筛选插件，加载 GGUF 时应同时启用 `kuda,gguf`。原来的 vLLM 0.19.1 和 1Cat 路径仍然使用内置加载器。

用 `python examples/fetch_inputs.py qwen05b qwen05q4` 获取官方小模型和分词器。这个 Q4_K_M 直接使用原文件，内部含有 133 个 Q5_0 张量。KUDA 可将 Q5_0 的 Q、K 与 Q8_0 的 V 合并计算。Q5_K 已在独立的 Qwen3.5 GGUF 解码器上验证，vLLM 此处的实测范围未包含它。[验证脚本](../benchmarks/ada_serving.py)会比对冷热缓存下的完整 token 序列，并核对四路并发服务中的实际算子。

## 根据实测选择投影

在这组 [TITAN V 测试](../benchmarks/SERVING.md#中文结论)中，官方 vLLM 的 Q4 适合开启 `--gguf-projections`，官方 AWQ 在 sm_70 上需要 KUDA 投影。使用 1Cat 时，GPTQ 建议保留启动器默认的 KUDA 投影。若有多个交错请求，Q4 可省略 `--gguf-projections`，AWQ 可加 `--engine-projections`。不同上下文长度和到达频率需要单独复测。

## 在 Ampere 实机验收

```bash
python -m kuda.doctor --require ampere
KUDA_TEST_CUDA=1 python -m pytest -q integration/test_vllm.py
python examples/fetch_inputs.py qwen05b
python integration/check_prefix.py models/Qwen2.5-0.5B-Instruct --dtype bfloat16
python integration/check_server.py models/Qwen2.5-0.5B-Instruct --dtype bfloat16
```

第一步必须检测到真实的 Ampere GPU。后两步使用未量化模型，分别检查冷启动与共享前缀的逐 token 一致性，以及四路并发的普通和流式响应。请在汇报结果时注明 GPU、驱动、PyTorch、引擎版本和所用编译器。
