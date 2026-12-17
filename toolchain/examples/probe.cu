// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <cuda/std/array>
#include <cuda/std/bit>
#include <cuda/std/span>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#define GPU(expr) do { cudaError_t rc=(expr); if (rc != cudaSuccess) { \
    std::fprintf(stderr,"%s: %s\n",#expr,cudaGetErrorString(rc)); return 2; } } while(0)

// Keep the kernel ABI simple. Use the new CCCL types inside the device body.
extern "C" __global__ void probe(int *meta, float *values, int n) {
#ifdef __CUDA_ARCH__
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 4) {
        cuda::std::span<int> out(meta,4);
        cuda::std::array<int,4> version={__CUDA_ARCH__, CUDART_VERSION,
                                         CCCL_VERSION, cuda::std::popcount(0x99u)};
        out[i] = version[i];
    }
    if (i < n) values[i] = sinf(0.005f * i) + sqrtf(float(i+1));
#endif
}
int main(int argc,char **argv) {
    int device = argc > 1 ? std::atoi(argv[1]) : 0;
    GPU(cudaSetDevice(device));
    cudaDeviceProp prop{};
    GPU(cudaGetDeviceProperties(&prop, device));
    int rt=0, drv=0;
    GPU(cudaRuntimeGetVersion(&rt));
    GPU(cudaDriverGetVersion(&drv));
    constexpr int n = 4099;
    int meta[4]{}, *dmeta=nullptr;
    float values[n]{}, *dvalues=nullptr;
    GPU(cudaMalloc(&dmeta, sizeof(meta)));
    GPU(cudaMalloc(&dvalues, sizeof(values)));
    probe<<<(n+127)/128,128>>>(dmeta,dvalues,n);
    GPU(cudaGetLastError());
    GPU(cudaMemcpy(meta,dmeta,sizeof(meta),cudaMemcpyDeviceToHost));
    GPU(cudaMemcpy(values,dvalues,sizeof(values),cudaMemcpyDeviceToHost));
    GPU(cudaFree(dvalues));
    GPU(cudaFree(dmeta));
    std::printf("%s | sm_%d | device headers=%d CCCL=%d | host headers=%d runtime=%d driver API=%d\n",
                prop.name,meta[0]/10,meta[1],meta[2],CUDART_VERSION,rt,drv);
    if (meta[0] != prop.major*100+prop.minor*10 || meta[3] != 4 ||
        CUDART_VERSION != 12090 || rt != 12090) return 3;
#ifdef KUDA_VOLTA_SPLIT
    if (meta[1] != 13050 || meta[2] != 3005000) return 4;
#endif
    double max_err=0;
    for (int i=0;i<n;i++) {
        double ref=std::sin(double(0.005f*i))+std::sqrt(double(i+1));
        double error=std::abs(values[i]-ref);
        if (!std::isfinite(error) || error > 1e-5) return 5;
        max_err=std::fmax(max_err,error);
    }
    std::printf("PASS header, arch, popcount, libdevice math, n=%d max_abs=%g\n",n,max_err);
    return 0;
}
