# kuda

Experimental CUDA support for Volta and Turing with an emphasis on NVIDIA TITAN V (SM 7.0). This is a development snapshot. It includes an offline build tool, the KUDA driver port, a reproducible PyTorch source-build recipe and an inference kernel library.

## Local development

Start with a CUDA-enabled PyTorch build containing the GPU's native target. For this tree, use a Linux x86-64 environment, GCC and CUDA Toolkit 12.9. The optional [KUDA-Volta toolchain](toolchain/README.md) contains a staged compiler and a compatible NVCC backend. The [PyTorch build recipe](pytorch-volta/README.md) describes our 2.15.0 build. Derivative work is credited in [NOTICE](NOTICE).

```bash
python -m pip install -e . --no-deps
python -m kuda.build --arch 70,75
python -m pytest -q tests
```

Compile just `--arch 70` for a TITAN V. Operators load native device images into the current PyTorch context through the KUDA bridge. The Python API does not launch a compiler during inference.

```python
import torch
from kuda.quant import quantize

w = torch.randn(256, 1024, device="cuda", dtype=torch.float16) * 0.03
packed = quantize(w, bits=4)
x = torch.randn(1, 1024, device="cuda", dtype=torch.float16)
y = packed(x)
```

Packed projections support 4-, 6- and 8-bit weights, FP16 inputs and FP32 accumulation. One to four rows use a warp-based projection. Larger batches decode weight tiles into shared memory for WMMA. The native symmetric layouts are described by the packing code. Loading third-party quantized checkpoints requires their own format conversion.

### Scope

The new inference API is under active development. Flash-style attention is in bring-up. BF16 hardware instructions cannot be added to Volta by a compiler. A compatibility path needs explicit numerical validation. Model throughput figures will follow validation with reproducible configurations. No weights or NVIDIA redistributables are stored here.

