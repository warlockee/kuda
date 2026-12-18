# KUDA-Volta 与 PyTorch 2.16 的混合构建

本项目面向仍在使用 TITAN V 的 CUDA C++ 开发者，目标是在 WSL2 中从源码构建 PyTorch、保留原生 `sm_70` 内核，并验证一部分较新的设备端 C++ 代码。也为 `sm_75` 生成了独立机器码。本仓库不含 NVIDIA 二进制、预编译 PyTorch 或本机访问凭据。材料来源见 [SOURCES.md](SOURCES.md)。

## 已验证的六架构版本

[两份 wheel 的核验记录](../benchmarks/results/targets/torch.json)和[同一对文件在 4090 上的复核结果](../benchmarks/results/targets/torch-devices/sm_89.json)对应 `2.16.0+ku129.multi` 和 `2.16.0+ku129.multi.kv135`。两份 `libtorch_cuda.so` 在每种架构上各有 324 个原生镜像。混合版包含 15 段 `kvcc` 设备代码，基线为零。实机覆盖 TITAN V、RTX 2080、RTX 4090。三张卡合计 576 组前向和梯度全部通过，1,188 个张量中 1,116 个与 NVCC 逐位一致。

另见[跨卡验证记录](../benchmarks/ADA.md#pytorch-2160-from-source)。其中包括用 4090 原生 Flash SDPA 检查旧卡的 FP16 和 BF16 注意力，以及在 TITAN V 上用混合版运行 Qwen3-8B Q4 和 Q6。Ampere 的三个架构目前只检查了二进制。

## 哪些部分用了新工具链

| 层 | 实际实现 |
| --- | --- |
| 框架基线 | [PyTorch v2.16.0](https://github.com/pytorch/pytorch/releases/tag/v2.16.0)，由 KUDA-Volta 附带的 NVCC 12.9.86 构建 CUDA 部分。默认生成 `sm_70` 和 `sm_75`，六架构配置额外生成 `sm_80`、`sm_86`、`sm_87`、`sm_89`。 |
| 混合版本 | `kvcc` 重新编译 ATen 的 15 个 `Activation*Kernel.cu` 文件，含 GELU、SiLU、GLU、Mish、Threshold 等。CMake 在链接 `libtorch_cuda.so` 时将相应原对象换为这些结果。其余 CUDA 文件沿用基线构建。 |
| 设备编译 | Clang 23.1.8 配合 CUDA 13.5.1 的设备端头文件、CCCL 3.5 和 libdevice，先生成 PTX 8.8，再用 12.9 的 ptxas 离线汇编。 |
| 主机运行 | CUDA 12.9.2，cuDNN 9.10.2，NCCL 2.30.7，WSL 注入的 NVIDIA 驱动。运行时 `torch.version.cuda` 应为 `12.9`。 |
| 独立扩展 | `volta_ops` 提供 KUDA 的向量加法、Tensor Core 半精度矩阵乘法和 `kvcc` 编译的 SwiGLU。都在 PyTorch 当前设备和流中读写张量。 |

PyTorch 的 Git 检出不需要改动。Threshold 单元单独使用两份构建时生成的头文件副本。它们只扩大 `c10::guts::apply` 的适用条件，使 Clang 能为仅限设备端的函数对象展开参数。原始和兼容头文件的哈希记录在构建清单中。没有为整套工具链伪造 HIP 宏。

## 六架构构建

默认 `VOLTATORCH_TARGETS=both` 保留 sm_70、sm_75 的构建。设置 `VOLTATORCH_TARGETS=all` 会同时生成 sm_80、sm_86、sm_87 和 sm_89，在独立目录 `~/.local/opt/pytorch-kuda-2.16.0` 安装。请从独立的干净源码目录开始，避免两个构建共用 CMake 缓存或 ATen 对象。若工具链安装在非默认目录，提前设置 `VOLTATORCH_TOOLCHAIN` 为实际路径。

```bash
VOLTATORCH_TARGETS=all VOLTATORCH_JOBS=4 bash full-build.sh
source ~/.local/opt/pytorch-kuda-2.16.0/env.sh
python -c 'import torch; print(torch.__version__, torch.cuda.get_arch_list())'
```

`audit.py` 检查 15 个 ATen 对象内每个架构的设备符号，并在混合 wheel 的共享库中逐个核对 fatbin。运行测试只能证明实际可见 GPU 上的行为。构建环境仍为 Linux x86-64，sm_87 的离线设备代码不代表已验证 Jetson 主机。

完成两套 wheel 验收后，在构建目录执行下列命令，生成可分享的记录。脚本从每个 wheel 解出 `libtorch_cuda.so`，与安装时记录的哈希逐一比较，再检查每个架构的原生 cubin 数量和混合版本中 15 段设备代码的偏移与哈希。报告中单列了实际跑过数值测试的 GPU。

```bash
source paths.sh
python wheel_evidence.py wheel-evidence.json
```

两个配置均保留 `USE_MEM_EFF_ATTENTION=1` 和 `USE_FLASH_ATTENTION=0`。KUDA 的 [FlashAttention Python 适配器](../docs/serving.zh-CN.md) 需要显式导入，不会替代 PyTorch 进程的全局后端。vLLM 使用独立环境和版本匹配的 PyTorch。

## 从已有备份恢复

从仓库根目录执行 `python3 benchmarks/verify_targets.py --wheels "$WHEEL_BACKUP"`，其中 `WHEEL_BACKUP` 指向备份目录。命令无需 GPU 或 PyTorch。它会核对两个文件及包内 `libtorch_cuda.so` 的 SHA-256。应使用这次构建对应的可信记录，独立重编产生的文件可能有不同摘要。仓库未分发二进制安装包。

新系统仍需匹配的编译器、驱动和依赖。按[恢复步骤](../docs/build.md#restore-a-private-wheel-backup)运行 `bootstrap.sh --deps-only` 和 `select.sh hybrid`，可跳过 PyTorch 源码下载与重编。依赖安装可能需要联网。模型权重另行恢复。

## 在另一台机器上复核相同的 wheel

使用与构建端兼容的 Linux x86-64、Python 3.12、驱动、OpenBLAS 和 CUDA 12.9 用户态依赖。将 `all` 配置的两个 wheel 和 SHA-256 清单放在受控目录，安装前执行 `sha256sum --check --strict SHA256SUMS`。在独立环境中每次只安装其中一个 wheel。无需在验证机重编框架。

1. 只暴露一张目标 GPU。安装参考 wheel，使用同一环境中的 Python 执行 `CUDA_VISIBLE_DEVICES=0 python device_evidence.py "$REFERENCE_WHEEL" --directory ./pair`。`pair` 应为新目录。
2. 关闭使用旧包的进程。改装混合 wheel，再执行 `CUDA_VISIBLE_DEVICES=0 python device_evidence.py "$HYBRID_WHEEL" --directory ./pair`。两次都要使用同一张卡，保持输入和脚本版本不变。
3. 脚本比对实际加载的 `libtorch_cuda.so` 与传入 wheel 内的库，检查相同输入下的前向和梯度。`pair/device.json` 记录可复查的版本、摘要和计数。`reference.pt` 只供本地比对，请勿载入来源不明的快照。

每张卡检查 16 种激活、4 种数据类型和 3 种内存布局，共 192 组前向与梯度。PReLU 有额外的权重梯度，总计 396 个张量。数值比较使用脚本中的容差。逐字节一致的张量数量单独列出。`different_tensors` 按精度、算子、输出或梯度记录差异数量及最大绝对值。每张卡的 24 个差异张量均属于 ELU 或 GELU，峰值为 0.0000152587890625。

## 构建

目标系统为 x86-64 Ubuntu 24.04、Python 3.12 和 Bash。需要 Git、curl、dpkg-deb、GCC/G++ 13、binutils、python3-venv、libpython3.12、libnuma1、libllvm20，以及可用的 WSL CUDA 驱动。使用普通 Linux 用户，在 Linux 文件系统的独立目录中解压，选择不含空格的目录。默认 4 个并行任务，内存较少时可通过 `VOLTATORCH_JOBS` 降低并行度。

在新环境中进入仓库根目录，在阅读上游条款后运行以下命令。已有匹配的 KUDA-Volta 1.0 时可跳过第一行。

```bash
python3 toolchain/install.py
cd pytorch-volta
VOLTATORCH_JOBS=4 bash full-build.sh
```

脚本联网获取固定提交、子模块和校验过的依赖。安装目标是当前用户的 `~/.local/opt/pytorch-volta-2.16.0`。构建过程不需要 sudo。主机当前的 Python 和 Windows 驱动不会被替换。已有本机安装时请直接激活，避免对正在使用的环境重建。

## 使用

```bash
source ~/.local/opt/pytorch-volta-2.16.0/env.sh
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

- `audit.py` 会检查源码、头文件副本、内核入口、目标文件、每个目标的架构镜像和最终安装的库。通过在已安装文件中逐字节查找完整的 GPU 段，区分基线和混合构建。
- `driver_check.py` 在每个可见目标设备上通过驱动载入 15 个模块并查验函数的机器码架构。该检查与数学正确性验证分开。
- `activations.py` 将输出和一阶梯度与 CPU 双精度及本机编译的 NVCC 基线对照。覆盖连续、错开起始地址和跨步张量。BF16 测试只检查算子结果。
- `verify.py` 检查 GPU 矩阵计算、卷积、注意力、频谱变换、线性代数、稀疏运算、AdamW、自动混合精度、KUDA 扩展和库路径。
- `extended.py` 测试运行时编译、强制启用的节省显存 FP16 注意力、CUDA Graph 和 `torch.compile(backend="aot_eager")`。`ddp.py` 在两张可见 GPU 上用单机进程组测试通信和参数同步。
- `python example/extension.py kvcc` 与 `python example/extension.py nvcc` 分别使用两条路径构建同一个原生 LibTorch RMSNorm 推理示例。请先加载对应安装的 `env.sh`，使 `kvcc` 和 NVCC 选中相同的双架构或六架构配置。
- `bench.py result.json` 只在 TITAN V 上计时。它测量固定大小张量的单个前向算子，结果不代表整个模型训练速度。

在两个 wheel 都可用时，可用 `bash select.sh reference` 或 `bash select.sh hybrid` 在独立环境里切换。切换前请退出正在使用该环境的 Python 进程。

## 边界

[NVIDIA 的架构支持说明](https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers/) 解释了 CUDA 13 对旧架构离线编译支持的变化。[cuDNN 发布说明](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/release-notes.html) 说明了 Volta 的支持边界。此处的架构选择仅适用于本项目的源码构建。请在运行时用 `torch.cuda.get_arch_list()` 检查实际安装的 PyTorch。

本实验的价值是复现较新设备端工具与 Volta 的兼容范围，保留基于源码的扩展和回归测试。它无法让仅含新架构机器码的程序、依赖 CUDA 13 主机运行库的现成 wheel 或硬件不支持的指令直接运行。构建没有开启 FlashAttention，也没有承诺 Triton 或 Inductor 全部功能可用。上游完整测试套件未运行。
