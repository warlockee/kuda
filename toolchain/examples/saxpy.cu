// SPDX-License-Identifier: Apache-2.0
// Compile with kvcc -O3 --arch=both saxpy.cu -o saxpy
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

template<class T>
__global__ void saxpy(T a, const T *x, T *y, unsigned n) {
    for (unsigned i=blockIdx.x*blockDim.x + threadIdx.x; i<n; i+=gridDim.x*blockDim.x)
        y[i] = a*x[i]+y[i];
}

#define GPU(expr) do { auto status=(expr); if (status!=cudaSuccess) { \
    std::fprintf(stderr,"%s: %s\n",#expr,cudaGetErrorString(status)); return 1; } } while (0)

int main(int argc,char**argv) {
    int device=argc>1 ? std::atoi(argv[1]) : 0;
    GPU(cudaSetDevice(device));
    cudaDeviceProp prop{};
    GPU(cudaGetDeviceProperties(&prop,device));
    constexpr unsigned n=10003;
    float x[n], y[n], *dx=nullptr, *dy=nullptr;
    for(unsigned i=0;i<n;++i) { x[i]=float(i); y[i]=1.0f; }
    GPU(cudaMalloc(&dx,sizeof x));
    GPU(cudaMalloc(&dy,sizeof y));
    GPU(cudaMemcpy(dx,x,sizeof x,cudaMemcpyHostToDevice));
    GPU(cudaMemcpy(dy,y,sizeof y,cudaMemcpyHostToDevice));
    saxpy<<<16,128>>>(2.0f,dx,dy,n);
    GPU(cudaGetLastError());
    GPU(cudaMemcpy(y,dy,sizeof y,cudaMemcpyDeviceToHost));
    GPU(cudaFree(dx));
    GPU(cudaFree(dy));
    for(unsigned i=0;i<n;++i) if(y[i]!=2*x[i]+1.0f) return 2;
    std::printf("%s | PASS SAXPY n=%u, y[%u]=%.0f\n",prop.name,n,n-1,y[n-1]);
}
