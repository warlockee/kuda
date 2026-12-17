# KUDA-Volta 与 PyTorch 2.15 的混合构建

本项目面向仍在使用 TITAN V 的 CUDA C++ 开发者，目标是在 WSL2 中从源码构建 PyTorch、保留原生 `sm_70` 内核，并验证一部分较新的设备端 C++ 代码。也为 `sm_75` 生成了独立机器码。本仓库不含 NVIDIA 二进制、预编译 PyTorch 或本机访问凭据。材料来源见 [SOURCES.md](SOURCES.md)。

## 哪些部分用了新工具链

| 层 | 实际实现 |
| --- | --- |
| 框架基线 | [PyTorch v2.15.0](https://github.com/pytorch/pytorch/releases/tag/v2.15.0)，由 KUDA-Volta 附带的 NVCC 12.9.86 构建 CUDA 部分。默认生成 `sm_70` 和 `sm_75`，五架构配置额外生成 `sm_80`、`sm_86`、`sm_87`。 |
| 混合版本 | `kvcc` 重新编译 ATen 的 15 个 `Activation*Kernel.cu` 文件，含 GELU、SiLU、GLU、Mish、Threshold 等。CMake 在链接 `libtorch_cuda.so` 时将相应原对象换为这些结果。其余 CUDA 文件沿用基线构建。 |
| 设备编译 | Clang 23.1.8 配合 CUDA 13.5.1 的设备端头文件、CCCL 3.5 和 libdevice，先生成 PTX 8.8，再用 12.9 的 ptxas 离线汇编。 |
| 主机运行 | CUDA 12.9.2，cuDNN 9.10.2，NCCL 2.30.7，WSL 注入的 NVIDIA 驱动。运行时 `torch.version.cuda` 应为 `12.9`。 |
| 独立扩展 | `volta_ops` 提供 KUDA 的向量加法、Tensor Core 半精度矩阵乘法和 `kvcc` 编译的 SwiGLU。都在 PyTorch 当前设备和流中读写张量。 |

PyTorch 的 Git 检出不需要改动。Threshold 单元单独使用两份构建时生成的头文件副本。它们只扩大 `c10::guts::apply` 的适用条件，使 Clang 能为仅限设备端的函数对象展开参数。原始和兼容头文件的哈希记录在构建清单中。没有为整套工具链伪造 HIP 宏。

## 五架构构建

默认 `VOLTATORCH_TARGETS=both` 保留 sm_70、sm_75 的构建。设置 `VOLTATORCH_TARGETS=all` 会同时生成 sm_80、sm_86 和 sm_87，在独立目录 `~/.local/opt/pytorch-kuda-2.15.0` 安装。请从独立的干净源码目录开始，避免两个构建共用 CMake 缓存或 ATen 对象。若工具链安装在非默认目录，提前设置 `VOLTATORCH_TOOLCHAIN` 为实际路径。

```bash
VOLTATORCH_TARGETS=all VOLTATORCH_JOBS=12 bash full-build.sh
source ~/.local/opt/pytorch-kuda-2.15.0/env.sh
python -c 'import torch; print(torch.__version__, torch.cuda.get_arch_list())'
```

`audit.py` 检查 15 个 ATen 对象内每个架构的设备符号，并在混合 wheel 的共享库中逐个核对 fatbin。运行测试只能证明实际可见 GPU 上的行为。构建环境仍为 Linux x86-64，sm_87 的离线设备代码不代表已验证 Jetson 主机。

完成两套 wheel 验收后，在构建目录执行下列命令，生成可分享的记录。脚本从每个 wheel 解出 `libtorch_cuda.so`，与安装时记录的哈希逐一比较，再检查每个架构的原生 cubin 数量和混合版本中 15 段设备代码的偏移与哈希。报告中单列了实际跑过数值测试的 GPU。

```bash
source paths.sh
python wheel_evidence.py wheel-evidence.json
```

两个配置均保留 `USE_MEM_EFF_ATTENTION=1` 和 `USE_FLASH_ATTENTION=0`。KUDA 的 [FlashAttention Python 适配器](../docs/serving.zh-CN.md) 需要显式导入，不会替代 PyTorch 进程的全局后端。vLLM 使用独立环境和版本匹配的 PyTorch。

## 构建

目标系统为 x86-64 Ubuntu 24.04、Python 3.12 和 Bash。需要 Git、curl、dpkg-deb、GCC/G++ 13、binutils、python3-venv、libpython3.12、libnuma1、libllvm20，以及可用的 WSL CUDA 驱动。使用普通 Linux 用户，在 Linux 文件系统的独立目录中解压，选择不含空格的目录。默认 16 个并行任务，内存较少时可通过 `VOLTATORCH_JOBS` 降低并行度。

在新环境中进入仓库根目录，在阅读上游条款后运行以下命令。已有匹配的 KUDA-Volta 1.0 时可跳过第一行。

```bash
python3 toolchain/install.py
cd pytorch-volta
VOLTATORCH_JOBS=16 bash full-build.sh
```

脚本联网获取固定提交、子模块和校验过的依赖。安装目标是当前用户的 `~/.local/opt/pytorch-volta-2.15.0`。构建过程不需要 sudo。主机当前的 Python 和 Windows 驱动不会被替换。已有本机安装时请直接激活，避免对正在使用的环境重建。

## 使用

```bash
source ~/.local/opt/pytorch-volta-2.15.0/env.sh
python "$VOLTATORCH_HOME/tests/smoke.py"
titan-python "$VOLTATORCH_HOME/tests/smoke.py"
```

`titan-python` 按名称匹配 TITAN V 的 GPU UUID，并只对该进程设置可见设备。普通 `python` 保留当前可见的 GPU。以下代码展示如何直接使用原生 CUDA 扩展。

```python
import torch
import volta_ops as kv

a = torch.randn(128, 64, device="cuda", dtype=torch.float16, requires_grad=True)
b = torch.randn(64, 256, device="cuda", dtype=torch.float16, requires_grad=True)
gate, up = kv.wmma_mm(a, b).chunk(2, dim=1)
loss = kv.swiglu(gate, up).square().mean()
loss.backward()
print(torch.cuda.get_device_name(), loss.item(), a.grad.norm().item())
```

`wmma_mm` 接受二维 FP16 输入，M、N、K 需为 16 的倍数。它在 Tensor Core 上以 FP32 累加并输出 FP32，反向由 PyTorch 的矩阵运算实现。`swiglu` 计算 `silu(gate) * up`，接受形状相同的 FP16 或 FP32 张量，支持一阶反向。`vec_add` 接受相同形状的 FP32 张量。需要通用广播、特殊布局或高阶梯度时优先选择已经验证过的 PyTorch 内置算子。

## 复核

- `audit.py` 会检查源码、头文件副本、内核入口、目标文件、两份架构镜像和最终安装的库。通过在已安装文件中逐字节查找完整的 GPU 段，区分基线和混合构建。
- `driver_check.py` 在每个可见目标设备上通过驱动载入 15 个模块并查验函数的机器码架构。该检查与数学正确性验证分开。
- `activations.py` 将输出和一阶梯度与 CPU 双精度及本机编译的 NVCC 基线对照。覆盖连续、错开起始地址和跨步张量。BF16 测试只检查算子结果。
- `verify.py` 检查 GPU 矩阵计算、卷积、注意力、频谱变换、线性代数、稀疏运算、AdamW、自动混合精度、KUDA 扩展和库路径。
- `extended.py` 测试运行时编译、强制启用的节省显存 FP16 注意力、CUDA Graph 和 `torch.compile(backend="aot_eager")`。`ddp.py` 在两张可见 GPU 上用单机进程组测试通信和参数同步。
- `python example/extension.py kvcc` 与 `python example/extension.py nvcc` 分别使用两条路径构建同一个原生 LibTorch RMSNorm 推理示例。
- `bench.py result.json` 只在 TITAN V 上计时。它测量固定大小张量的单个前向算子，结果不代表整个模型训练速度。

在两个 wheel 都可用时，可用 `bash select.sh reference` 或 `bash select.sh hybrid` 在独立环境里切换。切换前请退出正在使用该环境的 Python 进程。

## 边界

[NVIDIA 的架构支持说明](https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers/) 解释了 CUDA 13 对旧架构离线编译支持的变化。[cuDNN 发布说明](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/release-notes.html) 说明了 Volta 的支持边界。PyTorch 2.15 自身的 [发布架构表](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/cuda/__init__.py#L387-L409) 仍为 x86-64 的 CUDA 12.6 组合列出计算能力 7.0。

本实验的价值是复现较新设备端工具与 Volta 的兼容范围，保留基于源码的扩展和回归测试。它无法让仅含新架构机器码的程序、依赖 CUDA 13 主机运行库的现成 wheel 或硬件不支持的指令直接运行。构建没有开启 FlashAttention，也没有承诺 Triton 或 Inductor 全部功能可用。上游完整测试套件未运行。
