# Kepler 独立推理指南

[English](kepler.md) · [离线检查记录](../benchmarks/results/targets/kepler.json) · [算子源码](../src/kuda/kepler/kernels.cu)

这条实验路径在单张 Kepler 上读取稠密 GGUF，通过 CUDA 驱动接口加载离线编译的机器码，用 FP32 计算。**已完成离线编译、反汇编和 CPU 对照，尚未用 Kepler 真机验证。** 目前没有真机速度、显存峰值或真实模型生成质量结论。

## 先确认卡型

按[英伟达旧款 GPU 列表](https://developer.nvidia.com/cuda/gpus/legacy)核对计算能力。[CUDA 12 已移除 Kepler 支持](https://docs.nvidia.com/cuda/archive/12.0.0/cuda-toolkit-release-notes/index.html)。这里单独使用旧版离线工具，主线的 PyTorch 和 CUDA 12.9 构建流程保持独立。

| 目标 | 示例 | [CUDA 10.2](https://docs.nvidia.com/cuda/archive/10.2/cuda-compiler-driver-nvcc/index.html) | [CUDA 11.8](https://docs.nvidia.com/cuda/archive/11.8.0/cuda-compiler-driver-nvcc/index.html) |
| --- | --- | --- | --- |
| sm_30 | Tesla K10 | 通过 | 不适用 |
| sm_32 | Tegra K1 | 仅设备代码通过 | 不适用 |
| sm_35 | Tesla K20、K40 | 通过 | 通过 |
| sm_37 | Tesla K80 | 通过 | 通过 |

表中“通过”表示检查了 PTX 参数、ELF 架构、7 个入口以及浮点乘加和线程间归约指令。10.2 的 x86-64 NVRTC 包无法加载 compute_32 内建函数，因此 sm_32 先生成通用 compute_30 PTX，再用 `ptxas -arch=sm_32` 汇编。当前驱动绑定要求小端 64 位 Linux，未验证 Tegra K1 的 ARM 主机。

离线编译可以在无 GPU 的 Linux x86-64 或 WSL2 上进行。执行需要兼容驱动和能识别 Kepler 的原生 Linux。[英伟达列出的 WSL2 GPU 支持范围](https://docs.nvidia.com/cuda/archive/12.6.0/wsl-user-guide/index.html)不包含 Kepler。在 WSL 里安装旧工具链无法解决宿主驱动缺少设备支持的问题。

## 单独准备编译器

在源码根目录和独立 Python 3.10+ 环境中操作。若已有旧工具链，可直接将 `TK` 指向它的根目录。下列提取脚本依赖 `dpkg-deb`，从英伟达下载四个指定包，用[固定的长度和 SHA-256](kepler-packages.json)验证后解压到新目录，整个过程不需要管理员权限，不会安装驱动或系统软件。哈希来自英伟达签名的 Ubuntu 18.04 软件源索引。下载前请阅读英伟达的许可条款。已有离线包时用 `--from-directory /path/to/debs` 替换 `--download`。

```bash
python -m pip install '.[kepler,test]'
TK=$(python toolchain/extract_kepler.py 10.2 .local/kepler102 --download)
export KUDA_KEPLER_CACHE="$HOME/.cache/kuda/kepler"
python -m kuda.kepler.build --toolkit "$TK" --arch 35
python benchmarks/verify_kepler.py
python -m pytest -q tests/test_kepler.py
```

`--arch` 按实际显卡填写，省略时会构建该工具支持的全部 Kepler 目标。相同缓存路径中后一次构建会替换同一目标的映像。请只使用可信的缓存。哈希可发现过期或损坏的文件，无法证明来源可信。推理不触发编译或下载。

最后两步默认检查仓库记录并运行 CPU 测试。测试需要支持 `_Float16` 的 G++。同一份 C++ 代码的标量分支分别与 gguf-py 解量化、NumPy 双精度整段重算做对照。驱动替身验证参数、缓冲区边界和上下文清理。线程间同步和真实驱动兼容性仍需真机测试。若要完整复现双版本编译和反汇编，可再运行以下命令。

```bash
TK11=$(python toolchain/extract_kepler.py 11.8 .local/kepler118 --download)
python benchmarks/verify_kepler.py --rebuild "$TK" "$TK11" --record .local/kepler-check.json
diff -u benchmarks/results/targets/kepler.json .local/kepler-check.json
```

## 在其他架构上复核 GPU 逻辑

同一个 CUDA 源文件生成了 5 份不同的 Kepler PTX。sm_30 和 sm_32 共用 compute_30。每份都用对应工具链直接汇编给 TITAN V 和 RTX 2080，核对输入 PTX 与[离线记录](../benchmarks/results/targets/kepler.json)的 SHA-256 一致。两张卡各运行 5 组测试，每组 18 项，涵盖 7 种权重格式、页表、完全遮蔽行、BF16 舍入和三个小型合成模型的逐词分数，合计 [180 次检查通过](../benchmarks/results/targets/kepler-replay.json)。

实际执行的是 sm_70 和 sm_75 机器码。这些数据验证了真实 GPU 的驱动调用和并行计算逻辑，无法判断 sm_3x 机器码在旧硬件上的兼容性和速度。生产入口仍拒绝非 Kepler 设备。以下命令指定一张做复核的卡，结果保存到新文件。

```bash
python benchmarks/verify_replay.py
CUDA_VISIBLE_DEVICES=0 python benchmarks/kepler_replay.py \
  --toolkit "$TK" --compute 30 --sm 70 --record .local/replay-102-30-70.json
```

完整复现时，CUDA 10.2 选择 compute_30、35、37，11.8 选择 compute_35、37。分别针对 sm_70、75 执行，选择对应的显卡编号。把十份 JSON 放在同一个空目录，再用 `python benchmarks/verify_replay.py --merge 目录 --record .local/replay.json` 汇总。每项测试都使用独立 CUDA 上下文。

## 真实权重的逐词对照

在 TITAN V 上执行由 CUDA 10.2 compute_30 PTX 重新汇编的程序。对每个[固定版本的 GGUF](../benchmarks/results/titan-v/manifest.json)，先验证文件大小和 SHA-256，输入同一组 128 个提示 token，之后固定输入 64 个后续 token。取提示词末尾及其后每个位置的首选 token，共 65 个，与[之前的 llama.cpp 和 KUDA 主路径记录](../benchmarks/results/titan-v/runs)对照。[原始结果](../benchmarks/results/targets/kepler-models)还包含对 64 个后续 token 计算的负对数似然（NLL）。

| 模型 | 与 llama.cpp 一致 | 与 KUDA 一致 | 本次平均 NLL | llama.cpp 平均 NLL | KUDA 平均 NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct-F16 | 65/65 | 64/65 | 1.552749 | 1.553003 | 1.552721 |
| Qwen2.5-7B-Instruct-Q4_K_M | 63/65 | 65/65 | 1.032997 | 1.023622 | 1.033622 |
| Qwen2.5-7B-Instruct-Q6_K | 65/65 | 65/65 | 1.046271 | 1.036689 | 1.046111 |
| Qwen2.5-7B-Instruct-Q8_0 | 65/65 | 65/65 | 1.028058 | 1.019658 | 1.028032 |
| Qwen3-8B-Q4_K_M | 63/65 | 65/65 | 1.314406 | 1.312733 | 1.314686 |
| Qwen3-8B-Q6_K | 65/65 | 65/65 | 1.246793 | 1.249111 | 1.246067 |
| TinyLlama-1.1B-Chat-v1.0-Q4_K_M | 64/65 | 65/65 | 0.751289 | 0.751279 | 0.751567 |

合计与 llama.cpp 一致 450/455，与 KUDA 主路径一致 454/455。固定输入的一致率只能反映这些位置的选词，无法推断总体准确率、自由生成质量或 Kepler 的速度。第一条命令在 CPU 上核对现有记录，第二条在 TITAN V 上采集一个新结果。请保留模型的原始文件名。

```bash
python benchmarks/kepler_models.py
CUDA_VISIBLE_DEVICES=0 python benchmarks/kepler_models.py \
  --toolkit "$TK" --model ./Qwen2.5-7B-Instruct-Q4_K_M.gguf --directory .local/replay-models
```

## 先估算显存

```bash
python -m kuda.kepler.generate ./model.gguf --estimate 2048
```

本命令只读取 GGUF 元数据和张量目录，无需 GPU 或分词器。它检查形状和块布局，不验证每个权重的内容。每个请求的 KV 字节数为 `8 × 层数 × KV 头数 × 头维度 × 容量`，容量包含提示词和生成位置。总量还包括权重、归一化向量、偏置和临时缓冲区。下表是各本地文件在 2,048 个位置时的最低需求。还要给 CUDA 上下文、分配开销和其他程序留出显存。同名模型的不同转换版本可能有差异。

| GGUF | 权重 GiB | KV MiB | 合计下限 GiB |
| --- | ---: | ---: | ---: |
| TinyLlama 1.1B Q4_K_M | 0.621 | 88 | 0.707 |
| Qwen2.5 0.5B F16 | 0.920 | 48 | 0.968 |
| Qwen2.5 7B Q4_K_M | 4.356 | 224 | 4.575 |
| Qwen2.5 7B Q6_K | 5.819 | 224 | 6.039 |
| Qwen2.5 7B Q8_0 | 7.537 | 224 | 7.756 |
| Qwen2.5 7B F16 | 14.186 | 224 | 14.405 |
| Qwen3 8B Q4_K_M | 4.677 | 576 | 5.240 |
| Qwen3 8B Q6_K | 6.258 | 576 | 6.822 |

## 在真机上验收

先确定设备编号，再显式启用 GPU 测试。驱动绑定会检查硬件计算能力和机器码。双芯片卡上每个可见设备单独计算显存，推理器不会合并显存。

```bash
nvidia-smi
KUDA_TEST_KEPLER=0 python -m pytest -q -rs tests/test_kepler.py
python -m kuda.kepler.generate ./model.gguf --device 0 \
  --tokenizer ./tokenizer.json --prompt "一加一等于几？" --max-new-tokens 8
```

支持单请求贪心生成，适用稠密 Qwen2、Qwen2.5、Qwen3 和常规 Llama，要求完整且未缩放的旋转位置编码，K 和 V 的头维度相同、为偶数且不超过 128。Qwen 默认用对话模板，Llama 使用分词器配置的特殊 token。`--raw` 禁用这两项。请使用匹配的分词器。每个 `Device` 上下文创建一个模型会话，可用 `reset()` 复用。退出上下文时释放权重及缓存。

权重支持 F32、F16、BF16、Q4_0、Q4_K、Q6_K 和 Q8_0。按需解包后以 FP32 做矩阵向量乘、RMSNorm、RoPE、分组查询在线 softmax 和 SwiGLU。提示词逐 token 输入，推理器使用连续 KV 缓存。单独的 `kuda.kepler.ops.attention` 也支持分页 KV 和 THD 布局查询，NumPy 接口包含主机与显卡间的数据传输。`bf16_bits` 按最近偶数舍入到 BF16 存储格式。Kepler 没有原生 BF16 或 Tensor Core。

需要 OpenAI 兼容本地接口时，可试用 [vLLM CPU 调度路径](kepler-vllm.zh-CN.md)。它将请求排队，一次执行一条序列。[HTTP 验证指南](kepler-vllm.zh-CN.md#http-验证)分别说明 TITAN V 回放和 Kepler 真机测试。

这条路径尚不覆盖 PyTorch CUDA 扩展、上游 FlashAttention-3、训练、滑动窗口、缩放 RoPE、MoE、语音或视觉。提交实机报告时请附设备、驱动、编译器版本、映像哈希、通过与跳过的测试、模型摘要、提示词和输出 token ID。
