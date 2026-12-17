#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cudnn.h>
#include <nvrtc.h>
#include <cstdio>
#include <cmath>
#include <vector>
#define CUDA(x) do{cudaError_t r=(x);if(r!=cudaSuccess){fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(r));return 1;}}while(0)
#define NN(x) do{cudnnStatus_t r=(x);if(r!=CUDNN_STATUS_SUCCESS){fprintf(stderr,"%s: %s\n",#x,cudnnGetErrorString(r));return 2;}}while(0)
#define BLAS(x) do{cublasStatus_t r=(x);if(r!=CUBLAS_STATUS_SUCCESS){fprintf(stderr,"%s: %s\n",#x,cublasGetStatusString(r));return 3;}}while(0)
int main(){
  int n=0;
  if(nvrtcGetNumSupportedArchs(&n)!=NVRTC_SUCCESS)return 5;
  std::vector<int> cap(n);
  if(nvrtcGetSupportedArchs(cap.data())!=NVRTC_SUCCESS)return 6;
  printf("cuDNN %zu NVRTC targets",cudnnGetVersion());
  for(auto v:cap)printf(" %d",v);
  puts("");
  int devices=0; CUDA(cudaGetDeviceCount(&devices)); if(!devices)return 7;
  for(int i=0;i<devices;i++){
    CUDA(cudaSetDevice(i));
    cudaDeviceProp p{};CUDA(cudaGetDeviceProperties(&p,i));
    cudnnHandle_t h;NN(cudnnCreate(&h));
    cublasHandle_t b;BLAS(cublasCreate(&b));
    int v;BLAS(cublasGetVersion(b,&v));
    float *x,*y,*z;
    CUDA(cudaMalloc(&x,64));CUDA(cudaMalloc(&y,64));CUDA(cudaMalloc(&z,64));
    float cpu[16],got[16],alpha=1,beta=0;
    for(int j=0;j<16;j++)cpu[j]=float(j+1);
    CUDA(cudaMemcpy(x,cpu,64,cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(y,cpu,64,cudaMemcpyHostToDevice));
    BLAS(cublasSgemm(b,CUBLAS_OP_N,CUBLAS_OP_N,4,4,4,&alpha,x,4,y,4,&beta,z,4));
    CUDA(cudaMemcpy(got,z,64,cudaMemcpyDeviceToHost));
    if(got[0]!=90)return 7;
    cudnnTensorDescriptor_t td,od; cudnnFilterDescriptor_t wd; cudnnConvolutionDescriptor_t cd;
    NN(cudnnCreateTensorDescriptor(&td)); NN(cudnnCreateTensorDescriptor(&od));
    NN(cudnnSetTensor4dDescriptor(td,CUDNN_TENSOR_NCHW,CUDNN_DATA_FLOAT,1,1,4,4));
    NN(cudnnSetTensor4dDescriptor(od,CUDNN_TENSOR_NCHW,CUDNN_DATA_FLOAT,1,1,3,3));
    NN(cudnnCreateFilterDescriptor(&wd));
    NN(cudnnSetFilter4dDescriptor(wd,CUDNN_DATA_FLOAT,CUDNN_TENSOR_NCHW,1,1,2,2));
    NN(cudnnCreateConvolutionDescriptor(&cd));
    NN(cudnnSetConvolution2dDescriptor(cd,0,0,1,1,1,1,CUDNN_CROSS_CORRELATION,CUDNN_DATA_FLOAT));
    NN(cudnnConvolutionForward(h,&alpha,td,x,wd,y,cd,CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM,nullptr,0,&beta,od,z));
    CUDA(cudaMemcpy(got,z,36,cudaMemcpyDeviceToHost));
    for(int j=0;j<9;j++)if(got[j]!=44+10*(j/3*4+j%3))return 8;
    printf("%s | cuBLAS %d SGEMM PASS | cuDNN convolution PASS\n",p.name,v);
    NN(cudnnDestroyTensorDescriptor(td));NN(cudnnDestroyTensorDescriptor(od));
    NN(cudnnDestroyFilterDescriptor(wd));NN(cudnnDestroyConvolutionDescriptor(cd));
    BLAS(cublasDestroy(b));NN(cudnnDestroy(h));CUDA(cudaFree(x));CUDA(cudaFree(y));CUDA(cudaFree(z));
  }
}
