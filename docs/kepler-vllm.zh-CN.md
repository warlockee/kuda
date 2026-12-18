# 用 vLLM 的 CPU 引擎调度一块 Kepler 显卡

[English](kepler-vllm.md) · [GGUF 和离线编译](kepler.zh-CN.md) · [Volta 与 Turing 服务](serving.zh-CN.md)

开启 `kuda-kepler` 后，vLLM 负责排队、分词、采样和 OpenAI 兼容接口。KUDA 读取本地 GGUF，管理独立的 FP32 KV 缓存，通过 CUDA 驱动接口执行解码器。机器需要原生 Linux 驱动和与显卡计算能力匹配的离线 cubin。**尚未用 Kepler 实卡验证。**

## 请求怎样执行

1. 启动器仅在服务进程启用 [vLLM 插件](https://docs.vllm.ai/en/stable/design/plugin_system/)，选择[单独注册的模型](https://docs.vllm.ai/en/stable/contributing/model/registration/)和[专用加载器](../src/kuda/kepler/vllm_model.py)。其他模型和注意力后端的注册保持不变。
2. 打开显卡前，加载器检查模型家族、词表大小、层数、各层维度和 KV 容量。必须使用同一检查点的分词器，形状检查无法发现词表重新排序。
3. vLLM 一次只调度一条序列，其他请求排队。位置从零开始时重置缓存，拒绝跳号和交错位置。模型的 `is_attention_free` 标记只表示 vLLM 不需要管理注意力层。每层仍由 KUDA 计算因果注意力。
4. vLLM 在主机上选择隐藏状态。若选中的末行与设备端内容逐字节一致，输出投影直接复用显卡上的数据。其他行也可以传回显卡计算投影，包括提示词对数概率所需的行。CPU 采样器接收 FP32 logits。

主要成本是逐 token 预填充、主机传输和单序列调度。当前不支持前缀共享、分块预填充、推测解码、适配器、嵌入向量输入、多卡、CUDA Graph 或上游 FlashAttention-3 内核。

## 本机启动

在独立的 Linux x86-64 环境安装 [vLLM CPU 版](https://docs.vllm.ai/en/stable/getting_started/installation/cpu/)。实测组合为 Python 3.12、vLLM 0.35.0+cpu、torch 2.14.0+cpu、Triton 3.8.0+cpu、Transformers 5.25.1、tokenizers 0.23.3 和 gguf 0.19.0。主机采样器需要 C++ 编译器及对应的 Python 开发头文件。独立解码器可以脱离这套服务依赖使用。请与现代 GPU 版 vLLM 分开安装。

在仓库根目录操作。`CPU_WHEEL` 指向已下载的 CPU 版 wheel。测试用的 x86-64 包面向 glibc 2.39，请同时核对宿主 CPU 指令集。

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install "$CPU_WHEEL" --torch-backend cpu
uv pip install '.[kepler,test]'
python -c 'import torch, vllm; print(torch.__version__, vllm.__version__); assert torch.version.cuda is None'
KUDA_TEST_VLLM_CPU=1 python -m pytest -q tests/test_kepler_vllm.py
```

先按[独立推理指南](kepler.zh-CN.md)编译对应架构的 cubin，估算显存并试跑独立解码器。`./hf` 应包含 `config.json` 和 `tokenizer.json`。工作进程应使用相同的 `KUDA_KEPLER_CACHE`。64 MiB 的 CPU 缓存设置用于跳过引擎的内存探测，显卡实际占用以模型和上下文为准。

```bash
python -m kuda.kepler.generate ./model.gguf --estimate 512
python -m kuda.kepler.serve ./model.gguf --config ./hf --device 0 --context 512 --port 8000
```

加入 `--dry-run` 可以预览命令。默认只监听 `127.0.0.1`，也可将 `--port` 换成 `--uds /path/to/private/kepler.sock`，使用私有目录中的 Unix 套接字。在另一个终端发送请求。

```bash
curl -fsS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"kuda-kepler","prompt":"The capital of France is","temperature":0,"max_tokens":8}'
```

在 Python 应用中先设置 `KUDA_KEPLER_VLLM=1` 和 `TRITON_DEFAULT_BACKEND=cpu`，再导入 vLLM。启动器已为服务子进程设置这两个变量。机器有可见 NVIDIA 显卡时，Triton 的自动选择可能让 CPU 版 PyTorch 调用 CUDA 而启动失败。请保留 KUDA 驱动对显卡的可见性。向 `vllm.LLM` 传入 `**kuda.kepler.vllm.engine_args("./hf", "./model.gguf", capacity=512)`。插件拒绝同时设置 `KUDA_VLLM=1` 与 `KUDA_KEPLER_VLLM=1`。

## 验证范围

[测试](../tests/test_kepler_vllm.py)先对照 NumPy 检查不同位置的输出投影。可选集成测试启动真正的 vLLM CPU 引擎，用混合格式 Qwen3 小型测试模型和 CUDA 内核的标量版本执行四条排队请求。第四条重复第一条，测试检查输出 token 及提示词、生成词的对数概率。当前没有 Kepler 真机性能数据。

## HTTP 验证

在 TITAN V 上，vLLM 返回的 420 个 token 与同一套内核直接解码的结果全部一致。每个 GGUF 独立启动一次服务，使用私有 Unix 套接字。先在同一批请求中依次处理 128、27、128 个 token，检查请求之间缓存是否重置。再检查聊天模板和重复短输入的流式回复。每次贪心生成 12 个 token，忽略 EOS。工作进程在首次完成 `kp_attention` 后记录显卡和执行映像哈希。独立进程按服务实际收到的 token 直接解码。

| GGUF | 匹配 token 数 | 聊天输入长度 | 流式数据块数 |
| --- | ---: | ---: | ---: |
| [Qwen2.5-0.5B-Instruct-F16](../benchmarks/results/targets/kepler-vllm/Qwen2.5-0.5B-Instruct-F16.json) | 60/60 | 38 | 12 |
| [Qwen2.5-7B-Instruct-Q4_K_M](../benchmarks/results/targets/kepler-vllm/Qwen2.5-7B-Instruct-Q4_K_M.json) | 60/60 | 38 | 12 |
| [Qwen2.5-7B-Instruct-Q6_K](../benchmarks/results/targets/kepler-vllm/Qwen2.5-7B-Instruct-Q6_K.json) | 60/60 | 38 | 12 |
| [Qwen2.5-7B-Instruct-Q8_0](../benchmarks/results/targets/kepler-vllm/Qwen2.5-7B-Instruct-Q8_0.json) | 60/60 | 38 | 12 |
| [Qwen3-8B-Q4_K_M](../benchmarks/results/targets/kepler-vllm/Qwen3-8B-Q4_K_M.json) | 60/60 | 17 | 12 |
| [Qwen3-8B-Q6_K](../benchmarks/results/targets/kepler-vllm/Qwen3-8B-Q6_K.json) | 60/60 | 17 | 12 |
| [TinyLlama-1.1B-Chat-v1.0-Q4_K_M](../benchmarks/results/targets/kepler-vllm/TinyLlama-1.1B-Chat-v1.0-Q4_K_M.json) | 60/60 | 24 | 12 |

本项验证服务链路。两个入口共用 KUDA 内核，跨实现的结果请看 [llama.cpp 固定前缀对照](kepler.zh-CN.md)。测试用 CUDA 10.2 生成 `compute_30` PTX，重新汇编成 `sm_70`。过程可能为降温暂停，不能用来推算 Kepler 的速度或证明 Kepler 驱动兼容性。

在源码仓库运行以下命令即可离线检查七组记录，无需安装 vLLM、加载模型或使用显卡。

```bash
python benchmarks/kepler_vllm.py
```

### Kepler 真机

先按[离线编译指南](kepler.zh-CN.md)准备与真机匹配的 cubin，并在上面的 CPU 版 vLLM 环境中运行。使用[清单](../benchmarks/results/titan-v/manifest.json)中的完整文件名和原始权重。`./hf` 中的 `config.json`、`tokenizer.json` 和 `tokenizer_config.json` 必须与表中对应的哈希一致。第一条 Python 命令要求有可用的 Kepler GPU，使用原生加载器且不允许覆盖已有记录。第二条只检查文件内部一致性，不能鉴定记录来源。

```bash
MODEL=./Qwen2.5-0.5B-Instruct-F16.gguf
python benchmarks/kepler_native.py native.json --device 0 --model "$MODEL" --config ./hf
python benchmarks/kepler_native.py native.json
```

### 在 TITAN V 上复现

`TK` 指向 CUDA 10.2 根目录。沿用上例中的 `MODEL` 和 `./hf`。按机器情况设置可见设备和 `nvidia-smi` 的物理索引。仅此测试会临时注册回放插件。校验针对表中的工具链、执行映像和驱动 API 版本。发布的 KUDA 加载器没有回放选项。

```bash
CUDA_VISIBLE_DEVICES=0 python benchmarks/kepler_vllm.py --model "$MODEL" --config ./hf \
  --toolkit "$TK" --directory ./local-replay --smi-index 0
```
