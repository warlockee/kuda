# 在 KUDA 中调用 FlashAttention 3 接口

[English](fa3.md) · [推理服务](serving.zh-CN.md) · [实测与跨卡重放](../benchmarks/FA3.zh-CN.md) · [RX 7600 XT · HIP / BF16](rocm-serving.zh-CN.md)

使用 `from kuda import flash_attn_3 as fa`。六个公开函数的参数顺序和默认值对齐[这一版上游接口](https://github.com/Dao-AILab/flash-attention/blob/0d0376354223f4be5ce48fb373f44753164431f9/hopper/flash_attn_interface.py)。CUDA 或 HIP 内核和缓存调度信息由 KUDA 实现，沿用 PyTorch 当前流。导入不会修改设备能力、全局分发或其他包。[Hopper 的 FA3 设计](https://tridao.me/blog/2024/flash3/)使用 TMA、WGMMA 等指令，旧卡没有这些硬件。KUDA 不提供上游二进制 ABI。

**Radeon RX 7600 XT** 请用 `python -m kuda.rocm build --serving` 编译 wave32 镜像，再用 `python -m kuda.rocm check --serving` 自检。见 [ROCm 重放方法](rocm-serving.zh-CN.md#复核)。两种后端的缓存分开存放。

## NVIDIA 构建

先激活 KUDA 环境。PyTorch 必须包含目标显卡架构。运行前一次性编译，推理过程中不会触发编译或下载。

```sh
python -m kuda.build --arch native --only attention fa3
python -m pytest -q tests/test_fa3.py tests/test_flash_apis.py tests/test_local_attention.py
```

也可在[不下载模型的情况下验证显卡](../benchmarks/FA3-REPRODUCE.md#check-another-gpu-without-a-model)。只暴露一张卡，安装 NumPy，运行 `python benchmarks/fa3_replay.py check my-run.json`。再用 `python -S benchmarks/verify_fa3.py --run my-run.json` 在 CPU 上汇总 40 个样例。每次用新文件名，结果与发布记录分开保存。摘要中的 `matches_published_images` 表示两个内核文件的哈希是否都匹配已发布的清单。即使哈希不同，数值检查仍可能通过。

## 选择后端

`kuda.flash_attn_3` 固定使用 KUDA。常规 FP16 预填充分块处理序列，计算当前块时预取后续 K/V 到寄存器。矩阵乘使用 FP16 输入、FP32 累加。头宽 64 和 128 的无分片常见场景有专用内核。E4M3FN 在设备上按块展开为 FP16。另有两种 FP16 内核覆盖 64+256 和 64+512，四个 warp 共享分数，支持 QV。这些路径使用在线 softmax，无需分配完整的注意力分数矩阵。BF16 和常规训练在适用时仍使用原有注意力内核。

如需在 Ampere 或 Ada 上自动选择已安装的上游实现，可以显式使用以下模块。在图捕获前先预热，进程运行期间保持环境不变。

```python
from kuda import flash_attn_auto as fa

print(fa.backend_for(q, k, v, causal=True))
y = fa.flash_attn_func(q, k, v, causal=True)
```

分发器核对上游的 Python 接口哈希和[构建选项](../benchmarks/build_fa3_reference.py)。仅连续且对齐的常规 FP16/BF16 稠密推理可选上游路径，要求头宽为 64、96 或 128，查询长度至少 64，键长度不小于查询长度，分片数为 1。复杂掩码、KV 缓存、QV、FP8、训练和另外五个入口仍走 KUDA。分发依据是功能条件，实际速度需要按输入实测。扩展损坏或内核启动失败会直接报错。

完整构建后，`python -m kuda.doctor --full` 会检查 QV、FP8 和分片重组。[回放工具](../benchmarks/fa3_replay.py)可与 CPU FP64 对照，也能回放另一台设备生成的参考张量。

## 用本地模型试跑

模型命令需要编译完整内核集。准备本地权重和配套分词器，去掉 `--fa3` 即可对照原有 KUDA 路径。

```sh
python -m kuda.build --arch native
model=models/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf
python -m kuda.generate "$model" --tokenizer models/Qwen3-8B --fa3
python -m kuda.console "$model" --tokenizer models/Qwen3-8B --fa3
python examples/router.py "$model" --tokenizer models/Qwen3-8B/tokenizer.json --semantic --fa3
python -m kuda.media asr models/whisper-small data/jfk.flac --fa3
```

`Decoder.session(fa3=True)` 在单卡和分层双卡时切换预填充注意力，量化方式、单词元解码和推测解码验证保持原样。`WhisperSession(..., fa3=True)` 和 `SpeechToText(..., fa3=True)` 切换编码器。也可在 `kuda.sdpa_kernel(fa3=True)` 作用域内调用 PyTorch SDPA，符合条件的 FP16 推理会在 `mode.counts` 中记录为 `kuda_fa3`。非方形因果 SDPA 保留 PyTorch 的左上对齐语义。Qwen3.5 仍使用独立的混合注意力实现。

### 检查 Transformers 模型

安装 media 依赖后，选一张可见显卡，用单条无填充的输入运行[本地示例](../examples/fa3_transformers.py)。模型自己的 `generate()` 分别在原生 SDPA 和 `kuda.sdpa_kernel(fa3=True, strict=True)` 下生成。脚本核对每一层的注意力调用次数，输出两组词元序列，并在首次分歧之前和分歧位置比较词表分数。

```sh
python examples/fetch_inputs.py qwen3small
python examples/fa3_transformers.py models/Qwen3-0.6B
```

### 选择 KV 缓存

```sh
python -m kuda.generate "$model" --tokenizer models/Qwen3-8B --fa3-kv fp16
python -m kuda.console "$model" --tokenizer models/Qwen3-8B --capacity 8192 --fa3-kv fp8
python -m kuda.console "$model" --tokenizer models/Qwen3-8B --capacity 8192 --fa3-kv fp16 --fa3-kv-splits 32
```

`Decoder.session(fa3_kv="fp16")` 同时开启 FA3 预填充、单词元解码和短序列推测验证。后两者共用分组缓存读取内核。要求批量为 1 到 4，同批请求等长，头宽为 64 或 128。图重放时位置在显卡上更新，分层双卡各自维护位置。单独使用 `--fa3` 时仍只改预填充。

独立解码器的 `fa3_kv="fp8"` 将常驻 KV 字节数减半。预填充注意力使用未压缩的 FP16 值，各层将 K/V 写入 E4M3FN 缓存。短序列读取时还会压缩查询。转换时裁剪到 ±448，缩放系数为 1。分组内核使用 FP32 归约，再把 BF16 结果转回模型的 FP16。权重、临时张量和运行时开销另计。这种压缩会损失精度，建议先用自己的任务核对输出。

[vLLM](serving.zh-CN.md) 中的 `kuda.serve --fa3` 用于读取调度器分配的分页缓存，保留引擎原本的 KV 精度。

使用 `--fa3-kv` 时，可以加 `--fa3-kv-splits N`，或使用 `model.session(8192, fa3_kv="fp16", fa3_kv_splits=N)`。该设置控制解码和短序列验证时的缓存分片，双卡分层时两张卡都生效。0 保留原有的自动策略，1 关闭分片，最大值 256。允许分片数大于当前有效词元数。分片越多，能同时处理的任务越多，合并耗时和 FP32 工作区也可能增大，浮点舍入次序会改变。请在建立会话时设置，图捕获后不会随长度变化。

仅暴露一张卡，运行 `python benchmarks/fa3_splits.py splits.json`，可按 Qwen3-8B 的 32 个查询头、8 个 KV 头和 128 维头宽比较各分片数。还需使用真实输入测试整模型解码，才能判断吞吐收益。

可参考 TITAN V 上 8,192 个缓存位置的 Qwen3-8B [整模型配对测试](../benchmarks/FA3.zh-CN.md#如何选择分片数)。已缓存 8,128 个词元时，独立的 FP16 读取实验为 KVCC 选出 20 个分片，为 NVCC 选出 30 个分片。RTX 4090 在同长度的读取实验中以 32 个分片最快。默认仍自动选择。

### 长文档

```sh
python -m kuda.generate "$model" --tokenizer models/Qwen3-8B \
  --prompt-file request.txt --prefill-chunk-size 1024 --fa3-kv fp8 --max-new-tokens 32
```

把正文和问题一起保存在 UTF-8 文件里。聊天模板和输出也占用模型的上下文额度。`--raw` 可以去掉模板。交互控制台支持 `--prefill-chunk-size`，并按 `--capacity` 预留空间。

Python 调用示例为 `model.session(8192, fa3_kv="fp8", prefill_chunk_size=1024)`。每层分块投影，在原始位置上做旋转编码，注意力仍能读取完整因果前缀。解码器复用提示词的隐藏状态缓冲区和一层临时 FP16 K/V。只有后续短序列读取会用到压缩缓存。分块减少的是投影和前馈网络的临时空间，显存仍随上下文长度增加，完整因果注意力的计算量仍为平方级。

超过分块大小的提示词采用普通预填充调用。分层双卡各自保留解码和验证图，短提示词沿用原有预填充设置。矩阵形状或分块边界变化可能带来舍入差异。[检索测试](../benchmarks/fa3_context.py)把整个问题放在预填充之后，确保从已写入的缓存中读取信息。

## 接口与边界

| 入口 | 用法 |
| --- | --- |
| `flash_attn_func` | 张量按 BSHD 排列。FP16 和 BF16 支持一阶梯度，包括 QV。`return_attn_probs=True` 返回输出与 BHS 排列的 FP32 对数归一化常数（LSE）。 |
| `flash_attn_qkvpacked_func` | 使用 B×S×3×H×D，或按头拼接后指定 `num_heads_q`。K、V 头数相同。 |
| `flash_attn_varlen_func` | THD 加同设备 int32 累计偏移。`seqused_q/k` 可排除各段尾部填充。填充区的输出和梯度为零。LSE 为 H×T。 |
| `flash_attn_with_kvcache` | 稠密或分页推理，支持变长请求、追加、旋转位置编码、左填充及只读共享前缀。调用者更新长度。写入页必须独占。 |
| `flash_attn_combine` | 仅推理。FP32 归一化分片为 分片数×B×S×H×Dv，LSE 为 分片数×B×S×H。默认输出 FP32，可用 `out_dtype` 指定 FP16 或 BF16。返回的 LSE 为 B×S×H。 |
| `get_scheduler_metadata` | 返回 KUDA 专用的设备端 int32 调度信息。设备、长度、填充、形状、掩码或调度设置变化后要重新生成。混用外部调度信息会在写缓存前报错。 |

- Q 和 K 的头宽相同，范围为 8 到 256。V 的头宽为 8 到 512。两种宽度均须为 8 的倍数。查询头数须为 KV 头数的整数倍。右下对齐的因果掩码、窗口和分块取交集。完全遮挡的行输出零，LSE 为负无穷。
- 设置 `qv` 后，分数为 `q @ k.T + qv @ v.T`，默认缩放为 `1 / sqrt(D + Dv)`，随后可做软截断。反向计算会累加 V 的两条梯度路径。每行使用固定归约顺序。
- FP8 推理使用 `torch.float8_e4m3fn` 存储 Q、K、V。可分别传入形状为 `[批量, KV 头数]` 的 FP32 参数 `q_descale`、`k_descale`、`v_descale`。组内查询头共享缩放系数，结果为 BF16。无需硬件 FP8 指令。QV 路径使用 FP16 或 BF16。
- `num_splits=0` 自动调度，`1` 不分片，`2..256` 显式分片。每个分片需要与查询行数和 V 头宽乘积成正比的 FP32 工作区。`pack_gqa` 控制通用核的行顺序。`sm_margin` 限制并发网格规模，不独占物理 SM。
- 稠密路径和使用固定整数 `cache_seqlens` 的普通只读稠密 KV 查询，预热后可用 CUDA Graph 重放。图捕获时使用默认行映射，不传调度信息或填充。长度变化后重新捕获。变长、追加和需要检查映射的路径会在主机端读取偏移。需要调度器管理的图捕获时可用[分页注意力](serving.zh-CN.md)。vLLM 插件有独立的接口和精度限制。这里不支持 dropout、ALiBi 或高阶梯度。

## 缓存读取性能

当查询长度不超过 4，且 K、V 头宽同为 64 或 128 时，分组内核允许最多 4 个查询头共用一次 K/V 读取。8 个 warp 各自维护在线 softmax 状态，在共享内存中合并。主机端可在一次调用里按顺序发出读取和分片合并。对于默认索引和固定前缀的稠密只读请求，内核直接计算偏移，省去临时元数据张量。快速路径支持 FP16、BF16 和对齐的 E4M3FN。未对齐的 FP8、QV、显式调度限制或其他头宽可以走通用内核。手动指定的分片数优先。

## 重新合并缓存分片

```python
import torch
from kuda import flash_attn_3 as fa

q = torch.randn(2, 3, 4, 64, device="cuda", dtype=torch.float16)
k = torch.randn(2, 256, 2, 64, device="cuda", dtype=q.dtype)
v = torch.randn(2, 256, 2, 256, device="cuda", dtype=q.dtype)
qv = torch.randn(2, 3, 4, 256, device="cuda", dtype=q.dtype)
lengths = torch.tensor([127, 239], device="cuda", dtype=torch.int32)
opts = {"cache_seqlens": lengths, "num_splits": 3, "causal": True}
plan = fa.get_scheduler_metadata(2, 3, 256, 4, 2, 64, qkv_dtype=q.dtype, headdim_v=256, **opts)
y, lse, parts, stats = fa.flash_attn_with_kvcache(
    q, k, v, qv=qv, scheduler_metadata=plan, return_softmax_lse=True, **opts
)
out, logz = fa.flash_attn_combine(parts.transpose(2, 3), stats.transpose(2, 3), out_dtype=q.dtype)
torch.testing.assert_close(y, out, rtol=0, atol=0)
torch.testing.assert_close(lse, logz.transpose(1, 2), rtol=0, atol=0)
```

没有分片时后两项为 `None`。打包请求返回的分片形状为 `[分片数,H,T,Dv]` 和 `[分片数,H,T]`，先在头数之前插入大小为 1 的批量维度，再用上例的两次转置。不同实现可能使用不同的分片边界，比较时使用合并后的输出和 LSE。

[测试](../tests/test_fa3.py)使用独立的 CPU FP64 计算作参考，覆盖 E4M3FN 的有限编码、重复反向、图重放和写入失败后的缓存内容。离线编译成功只说明对应架构可以生成内核。
