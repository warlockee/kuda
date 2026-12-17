// One row per block. This example implements inference only on FP32 2-D tensors.
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>

__global__ void rmsnorm_cuda(const float *x, const float *weight, float *out,
                             int width, float eps) {
    __shared__ float sums[256];
    const int t = threadIdx.x;
    const size_t row = size_t(blockIdx.x)*width;
    float acc = 0.f;
    for (int i=t; i<width; i+=256) {
        float v = x[row+i];
        acc = fmaf(v,v,acc);
    }
    sums[t] = acc;
    __syncthreads();
    for (int stride=128; stride>0; stride>>=1) {
        if (t<stride) sums[t] += sums[t+stride];
        __syncthreads();
    }
    float scale = rsqrtf(sums[0]/float(width) + eps);
    for (int i=t; i<width; i+=256)
        out[row+i] = x[row+i] * scale * weight[i];
}

// Do not send the C++ dispatcher interface through the device compiler.
#ifndef __CUDA_ARCH__
#include <ATen/core/Tensor.h>
#include <ATen/ops/empty_like.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>
#include <limits>

at::Tensor kuda_rmsnorm(const at::Tensor& x, const at::Tensor& weight, double eps) {
    TORCH_CHECK(x.is_cuda() && weight.device()==x.device(),"Place both tensors on the same GPU");
    TORCH_CHECK(x.scalar_type()==at::kFloat && weight.scalar_type()==at::kFloat,"Expected float32");
    TORCH_CHECK(x.dim()==2 && weight.dim()==1 && weight.numel()==x.size(1),"Expected [M,N] and [N]");
    TORCH_CHECK(!x.requires_grad() && !weight.requires_grad(),"Inference example only");
    TORCH_CHECK(x.size(0)<=2147483647 && x.size(1)>0 && x.size(1)<2147483392,"Invalid size");
    TORCH_CHECK(float(eps)>0 && std::isfinite(float(eps)), "Invalid epsilon");
    c10::cuda::CUDAGuard guard(x.device());
    auto input = x.contiguous();
    auto w = weight.contiguous();
    auto y = at::empty_like(input);
    if (input.numel()>0) {
        rmsnorm_cuda<<<unsigned(input.size(0)),256,0,c10::cuda::getCurrentCUDAStream().stream()>>>(
            input.const_data_ptr<float>(), w.const_data_ptr<float>(), y.mutable_data_ptr<float>(),
            int(input.size(1)), float(eps));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return y;
}

TORCH_LIBRARY(kv_example, m) {
    m.def("rmsnorm(Tensor x, Tensor weight, float eps) -> Tensor");
}
TORCH_LIBRARY_IMPL(kv_example, CUDA, m) {
    m.impl("rmsnorm",TORCH_FN(kuda_rmsnorm));
}
#endif

