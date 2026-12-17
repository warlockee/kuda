# 构建材料及分发范围

| 组件 | 上游与版本 |
| --- | --- |
| KUDA 驱动接口和基础算子 | [EwokOS KUDA](https://github.com/MisaZhu/ewokos.projects/tree/0505a5c926c9fe1fbe1e385238653e50e0fab3a8/kuda)，固定至 `0505a5c926c9fe1fbe1e385238653e50e0fab3a8`。见[移植声明](../toolchain/NOTICE)和[许可证](../toolchain/LICENSE)。 |
| PyTorch | [v2.15.0](https://github.com/pytorch/pytorch/releases/tag/v2.15.0)，提交 `31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457` 及其子模块。见 [PyTorch LICENSE](https://github.com/pytorch/pytorch/blob/v2.15.0/LICENSE)。 |
| CUDA、cuDNN、NCCL | 使用[工具链清单](../toolchain/dependencies.json)及 [NVIDIA Python 依赖](nvidia.lock)中指定的来源和哈希。请核对 [NVIDIA 软件许可](https://docs.nvidia.com/cuda/eula/index.html)及各组件的适用条款。 |
| LLVM、Ubuntu、Python | [工具链清单](../toolchain/dependencies.json)、[补充开发包](debs.lock.json)和 [Python 依赖](python.lock)列出构建材料。 |

本仓库分发构建与验证脚本。PyTorch 完整源码、生成的头文件副本、依赖安装包、编译产物和两个 PyTorch wheel 均留在本地。独立获取的文件仍各自适用上游条款。更多信息见[项目来源](../docs/sources.md)。
