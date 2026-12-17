// Two native SASS images, single C ABI. Do not expose CCCL types across host/device.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <cmath>
#ifdef __CUDA_ARCH__
#include <cuda/std/array>
#include <cuda/std/numbers>
#endif

namespace {
constexpr unsigned block_size = 256;
unsigned blocks(size_t n) {
    auto count = 1 + (n - 1) / block_size;
    return count < 4096 ? unsigned(count) : 4096u;
}

__device__ inline float as_float(float x) { return x; }
__device__ inline float as_float(__half x) { return __half2float(x); }
__device__ inline void store(float *p, float x) { *p = x; }
__device__ inline void store(__half *p, float x) { *p = __float2half_rn(x); }

template<class T, bool Backward>
__global__ void swiglu_kernel(
    const T *gate, const T *up, const T *grad,
    T *out, T *dup, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += gridDim.x * blockDim.x) {
        const float g = as_float(gate[i]), u = as_float(up[i]);
        const float z = expf(-fabsf(g));
        const float sig = (g >= 0.f ? 1.f : z) / (1.f + z);
        if constexpr (Backward) {
            const float dy = as_float(grad[i]);
            store(out + i, (dy * u) * (sig * (1.f + g * (1.f - sig))));
            store(dup + i, dy * (g * sig));
        } else {
            store(out + i, (g * sig) * u);
        }
    }
}

template<class T, bool B>
void launch(const void *gate, const void *up, const void *grad,
            void *out, void *dup, size_t n, cudaStream_t stream) {
    swiglu_kernel<T, B><<<blocks(n), block_size, 0, stream>>>(
        static_cast<const T*>(gate), static_cast<const T*>(up),
        static_cast<const T*>(grad), static_cast<T*>(out), static_cast<T*>(dup), n);
}

__global__ void metadata(int *p) {
#ifdef __CUDA_ARCH__
    const cuda::std::array<int,4> m{__CUDA_ARCH__, CUDART_VERSION, CCCL_VERSION,
                                    int(cuda::std::numbers::pi * 1000000)};
    p[threadIdx.x] = m[threadIdx.x];
#endif
}
}

extern "C" int kv_swiglu(const void *gate, const void *up, const void *grad,
                         void *out, void *dup, size_t n, int fp16, cudaStream_t stream) {
    if (!n) return cudaSuccess;
    if (!gate || !up || !out || (!!grad != !!dup)) return cudaErrorInvalidValue;
    if (fp16) {
        if (grad) launch<__half, true>(gate, up, grad, out, dup, n, stream);
        else launch<__half, false>(gate, up, nullptr, out, nullptr, n, stream);
    } else {
        if (grad) launch<float, true>(gate, up, grad, out, dup, n, stream);
        else launch<float, false>(gate, up, nullptr, out, nullptr, n, stream);
    }
    return cudaGetLastError();
}

extern "C" int kv_metadata(int *out, cudaStream_t stream) {
    metadata<<<1, 4, 0, stream>>>(out);
    return cudaGetLastError();
}

extern "C" const char *kv_error(int err) {
    return cudaGetErrorString(static_cast<cudaError_t>(err));
}

