# KUDA-Volta 1.0 · TITAN V 的 WSL2 编译工具包

这台机器可以从 CUDA C++ 源码生成 TITAN V 原生的 `sm_70` 机器码。在同一程序中也可以加入 RTX 2080 的 `sm_75`。本项目是一个独立的实验性移植，使用 [EwokOS 的 KUDA](https://github.com/MisaZhu/ewokos.projects/tree/0505a5c926c9fe1fbe1e385238653e50e0fab3a8/kuda) 接口、算子及部分测试，另写了 Linux / WSL2 驱动后端和分阶段编译器。

**适用范围是有源码的 CUDA C++ 程序与本包提供的 KUDA 算子。** GPU 端可使用 CUDA 13.5.1 头文件、CCCL 3.5 和 libdevice。主机 API 和运行时停留在 CUDA 12.9.2。程序不会宣称驱动支持 CUDA 13，也没有更换 Windows 驱动或 WSL 中的系统工具链。

## Ampere 和 Ada 编译目标

`kvcc --arch=sm_80`、`--arch=sm_86` 和 `--arch=sm_87` 分别生成单一 Ampere 目标。`--arch=ampere` 生成包含这三个目标的主机程序，`--arch=ada` 或 `--arch=sm_89` 生成 Ada 目标。`--arch=all` 加入 sm_70、sm_75 和 sm_89。`--arch=both` 保留原来的双卡语义，未指定架构时默认 sm_70。单个 cubin 或 PTX 文件一次只能指定一个目标。六种机器码均经过离线检查，硬件实测为 TITAN V、RTX 2080 和 [RTX 4090](../benchmarks/ADA.md)。

```bash
kvcc -O3 --arch=all "$KUDA_HOME/examples/saxpy.cu" -o saxpy
"$KUDA_HOME/toolchain/12.9.2/bin/cuobjdump" --list-elf saxpy
kuda-check --all --full
```

## 直接在本机使用

在 PowerShell 运行以下命令，以安装工具包的 Linux 用户进入 Ubuntu。

```powershell
wsl.exe -d Ubuntu -u YOUR_LINUX_USER --cd ~
```

在 Ubuntu 的 Bash 里执行以下命令。新开终端时再执行第一行即可。`kuda-check` 默认按名称选择 TITAN V，`--list` 列出当前 CUDA 设备编号。示例的最后一个数字是设备编号。本机验证时 `0` 是 TITAN V，`1` 是 RTX 2080。

```bash
source ~/.local/opt/kuda-volta/env.sh
kuda-check --list
kuda-check
python3 "$KUDA_HOME/examples/add.py" 0
```

从普通 CUDA 源码编译双卡程序。这个例子不依赖 KUDA 的主机 API，使用了模板和标准的内核启动语法。

```bash
cd "$(mktemp -d)"
kvcc -O3 --arch=both "$KUDA_HOME/examples/saxpy.cu" -o saxpy
./saxpy 0
./saxpy 1
```

仅编译给 TITAN V 时用 `kvcc -O3 my_kernel.cu -o my_app`。不加 `--arch` 默认就是 `sm_70`。如果想核对各组件的真实版本，可执行下面的探针。

```bash
kvcc "$KUDA_HOME/examples/probe.cu" -o probe
./probe 0
```

在本机，设备代码返回设备头文件值 `13050`、CCCL 值 `3005000` 和架构 `700`。主机程序从 `cudaRuntimeGetVersion` 读到 `12090`，从 `cudaDriverGetVersion` 读到 `12060`。这几个数字表示不同层的能力。`nvidia-smi` 展示的是驱动能力，安装本工具包后它的版本不会改变。

## 两条编译路径

| 命令 | 适用情形 | 实际编译链 |
|---|---|---|
| `kvcc` | 尝试较新的设备端 C++ 库，或编译本包的 GPU 算子 | Clang 23.1.8 → CUDA 13.5.1 设备头文件 / CCCL 3.5 / libdevice → LLVM NVPTX 的 PTX 8.8 → ptxas 12.9 → 原生机器码。主机端单独用 12.9 头文件和 cudart 编译、链接 |
| `nvcc-volta` | 依赖 NVIDIA 编译器特性、需要更广的 NVCC 参数支持、主机和设备端必须共用同一版头文件 | NVIDIA NVCC 12.9.86，所属 Toolkit 12.9.2。默认目标 `sm_70`，显式传入架构时以参数为准 |

`kvcc` 支持每次输入一个 `.cu` 文件，也可以链接多个目标文件。常用命令如下。

```bash
kvcc --help
kvcc -std=c++20 -O3 -Iinclude -DTEST=1 -c kernels.cu -o kernels.o
kvcc -c main.cu -o main.o
kvcc kernels.o main.o -o app
kvcc --cubin kernel.cu -o kernel.sm_70.cubin
kvcc --fatbin --arch=both kernel.cu -o kernel.fatbin
kvcc --ptx kernel.cu -o kernel.ptx
nvcc-volta -std=c++20 -O3 "$KUDA_HOME/examples/saxpy.cu" -o saxpy12
```

默认可执行文件只嵌入原生 GPU 机器码。`--ptx` 仅用于查看中间表示或离线汇编。560.94 的 JIT 不能保证接受 PTX 8.8。`kvcc -v` 可查看各阶段命令。程序通过 RUNPATH 查找安装目录的 `libcudart.so.12`，移动目录后应重新链接。外部设置的 `LD_LIBRARY_PATH` 可能抢先加载其他版本，遇到异常可用 `ldd ./app` 核对。

如果项目要找工具包根目录，`$KUDA_HOME/toolchain/12.9.2` 是这里的精简版 12.9 工具包。`toolchain/13.5.1` 只装了设备端所需文件。`env.sh` 仅为当前 Bash 增加 `KUDA_HOME`、命令和 Python 模块路径，不重定向 `nvcc`、`CUDA_HOME` 或 `LD_LIBRARY_PATH`。

## 使用 KUDA 库

- `include/kuda.h` 沿用上游头文件，`lib/libkuda.so` 实现其 60 个 `ku*` 导出。它通过 WSL 提供的 `libcuda.so.1` 执行真实 GPU 调用。上下文遵守 NVIDIA 驱动的线程规则，错误消息沿用 NVIDIA 名称。`kuGraphAddKernelNode` 仅支持 `extra == NULL`。
- `share/ops.sm_XX.cubin` 分别覆盖 70、75、80、86、87，每个文件有 86 个入口。`src/ops.txt` 是入口清单，`share/ops.json` 由 PTX 参数表生成。`ops/` 保存 52 个 CUDA 源文件。调度参数、数据排布和尺寸约束见各内核源码，以及 `tests/numerics.py`、`tests/quant.py` 和 `tests/cross.py` 的示例。
- `python/kuda_volta.py` 使用 Python 标准库。`Session` 在当前线程持有独立上下文，退出 `with` 后释放该上下文占用的资源。`run` 会校验参数个数和类型，缓冲区长度、内核的形状及对齐要求由调用方保证。只加载可信的模块。
- C/C++ 调用范例见 `tests/driver.cpp`。使用 `-I"$KUDA_HOME/include" -L"$KUDA_HOME/lib" -Wl,-rpath,"$KUDA_HOME/lib" -lkuda`。上游 `kuda.h` 与 NVIDIA `cuda.h` 重用了类型名，应用应分别放在不同的编译单元中。

```python
from kuda_volta import Session
with Session(0) as gpu:
    x = gpu.floats([1, 2, 3, 4])
    y = gpu.floats([10, 20, 30, 40])
    z = gpu.empty(16)
    gpu.run("vec_add", x, y, z, 4, grid=1)
    print(gpu.name, z.floats())
```

## 硬件与兼容边界

1. NVIDIA 从 CUDA 13.0 起移除了对计算能力低于 7.5 的 GPU 的离线编译支持。CUDA 13.x 原生运行时要求 R580 或更新驱动。这台机器使用 Windows 560.94。保持 Windows 驱动不变即可运行本包的实测程序。参见 [架构支持公告](https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers/)、[版本兼容表](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html) 和 [CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)。
2. Clang 23.1.8 提示其已识别的最高 CUDA 版本为 13.2。`kvcc` 使用明确的头文件路径、编译期版本检查和显式 `+ptx88`，并关闭这一个版本提示。它没有修改 PTX 架构文本或绕过驱动版本判断。通过测试只说明本机已覆盖的功能可用。
3. 将只存在于新版 CCCL 中的类型、头文件和算法放到 `#ifdef __CUDA_ARCH__` 内部。内核形参优先使用原始指针、固定布局标量和两端布局一致的结构体。避免跨版本传递 CCCL 容器、架构相关类型、受条件宏影响的参数或模板签名。`kvcc` 未实现跨文件设备链接、动态并行或完整 NVCC 参数集。
4. 不支持现成的 CUDA 13 二进制、依赖 `libcudart.so.13` 的包，或仅含更高架构机器码的 PyTorch、cuDNN、cuBLAS、TensorRT、FlashAttention 等组件。工具链安装器不包含这些框架。可另行使用仓库中的 [PyTorch 源码构建脚本](../pytorch-volta/README.md)。需要相应版本自身仍包含 Volta 路径，或者获得源码后另行移植。不要将两个大版本的动态库互做软链接。
5. Volta 无原生 TF32、BF16 Tensor Core、FP8、`cp.async` 或 Ampere 整数 MMA。本包的 FP16 WMMA 使用真实的 Volta Tensor Core。Q4_K / Q6_K 路径通过 warp shuffle 和 DP4A 实现所需的整数片段运算。上游 TF32 速率探针未移植。算子对照测试仅验证选定输入的结果，不能保证任意输入正确或达到特定性能。

## 验证和重建

```bash
kuda-check --device 0
kuda-check --all --full
```

快速检查覆盖显存、流、事件、图、模块加载、86 个入口的机器码版本和独立 CPU 数值参考。完整模式还会现编双架构探针，并使用原版 NVIDIA NVCC 12.9 重新编译同一份移植后的算子源码。改编自上游的 `opseq` 使用 86 组正式算子用例和 6 组独立辅助测试，其中有重复形状，覆盖 36 个不同正式入口。另 50 个入口使用带尾部检查区的缓冲区比较两条编译链。部分用例采用固定种子的合成权重和码表，不能作为实际模型精度验证。六个辅助核在 `tests/probes.cu` 里单独构建，不计入 86 个正式算子。

源码包已包含 KUDA 相关代码和 Apache-2.0 许可证。NVIDIA、LLVM 和 Ubuntu 的二进制依赖单独获取，版本、网址、大小及 SHA-256 记录在 `dependencies.json`。NVIDIA 组件取自 [CUDA 13.5.1 清单](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.5.1.json) 和 [CUDA 12.9.2 清单](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.9.2.json)，LLVM 来自 [apt.llvm.org](https://apt.llvm.org/)。构建环境为 Ubuntu 24.04 x86-64、Python 3.12、GCC / G++ 13、binutils、tar、xz、dpkg-deb 和 curl，需要可用的 NVIDIA 驱动接口。

在解压后的源码目录中，使用普通 Linux 用户执行。目标必须是一个新目录。在线安装默认下载约 408 MB，安装后约 629 MiB。旧版 LLVM 仓库文件有轮换可能，本机另保留经校验的依赖缓存，支持离线重建。

```bash
python3 install.py --offline --prefix "$HOME/.local/opt/kuda-volta-rebuild"
source "$HOME/.local/opt/kuda-volta-rebuild/env.sh"
kuda-check --all --full
```

新机器没有缓存时去掉 `--offline`。安装器不会运行 `apt install` 或更改驱动。关闭启用了 `env.sh` 的终端即可恢复原环境。要彻底移除，先确认没有程序依赖安装目录，再删除对应的用户目录及可选缓存 `~/.cache/kuda-volta`。详见 `NOTICE` 和 `LICENSE`。
