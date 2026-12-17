#include <ATen/Parallel.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/csrc/autograd/autograd.h>
#include <iostream>

int main() {
  at::set_num_threads(1);
  const auto count = at::cuda::device_count();
  if (!count) return 2;
  for (int i=0; i<count; ++i) {
    c10::cuda::CUDAGuard guard(i);
    auto x = at::linspace(-3.5, 3.5, 8192, at::kFloat).reshape({128,64});
    auto d = x.to(c10::Device(c10::DeviceType::CUDA, i));
    x.set_requires_grad(true);
    d.set_requires_grad(true);
    auto op = [](const at::Tensor& z) {
      return at::mm(at::gelu(z),at::silu(z.t()));
    };
    auto cpu = op(x), gpu = op(d);
    TORCH_CHECK(gpu.is_cuda());
    auto gc = torch::autograd::grad({cpu.sum()}, {x})[0];
    auto gg = torch::autograd::grad({gpu.sum()}, {d})[0];
    TORCH_CHECK(at::allclose(gpu.cpu(),cpu,2e-4,2e-4));
    TORCH_CHECK(at::allclose(gg.cpu(),gc,4e-4,3e-4));
    std::cout<<"PASS native LibTorch "<<at::cuda::getDeviceProperties(i)->name
             <<" | GELU, SiLU, matmul + backward"<<std::endl;
  }
}

