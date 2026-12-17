// SPDX-License-Identifier: Apache-2.0
// Linux x86_64 / WSL2 backend for the EwokOS KUDA driver interface.
// Use the vendor prototypes for versioned calls and the original public KUDA
// declarations for our exports. The opaque pointer tags are compatible. Give
// the two sets of enum tags distinct names in this translation unit.
#include <cuda.h>
#define CUresult KUresult
#define CUdevice_attribute KUdevice_attribute
#define CUfunction_attribute KUfunction_attribute
#define CUoccupancy_flags KUoccupancy_flags
#define CUstreamCaptureMode KUstreamCaptureMode
#define CUstreamCaptureStatus KUstreamCaptureStatus
#define CUgraphNodeType KUgraphNodeType
#define CUdevice_attribute_enum KUdevice_attribute_enum
#define CUfunction_attribute_enum KUfunction_attribute_enum
#define CUoccupancy_flags_enum KUoccupancy_flags_enum
#define CUstreamCaptureMode_enum KUstreamCaptureMode_enum
#define CUstreamCaptureStatus_enum KUstreamCaptureStatus_enum
#define CUgraphNodeType_enum KUgraphNodeType_enum
#include "kuda.h"
#undef CUresult
#undef CUdevice_attribute
#undef CUfunction_attribute
#undef CUoccupancy_flags
#undef CUstreamCaptureMode
#undef CUstreamCaptureStatus
#undef CUgraphNodeType
#undef CUdevice_attribute_enum
#undef CUfunction_attribute_enum
#undef CUoccupancy_flags_enum
#undef CUstreamCaptureMode_enum
#undef CUstreamCaptureStatus_enum
#undef CUgraphNodeType_enum

_Static_assert(sizeof(KUresult) == sizeof(CUresult), "enum ABI");
_Static_assert(sizeof(CUdeviceptr) == 8 && sizeof(void*) == 8, "LP64 required");

// The NVIDIA v2 node descriptor extends the public KUDA struct. Never
// reinterpret the smaller descriptor as a larger one.
static CUDA_KERNEL_NODE_PARAMS kernel_params(const KUDA_KERNEL_NODE_PARAMS *p) {
    return (CUDA_KERNEL_NODE_PARAMS) {
        .func = p->func,
        .gridDimX = p->gridDimX, .gridDimY = p->gridDimY, .gridDimZ = p->gridDimZ,
        .blockDimX = p->blockDimX, .blockDimY = p->blockDimY, .blockDimZ = p->blockDimZ,
        .sharedMemBytes = p->sharedMemBytes, .kernelParams = p->kernelParams
    };
}

KUresult kuInit(unsigned int Flags) {
    return (KUresult)cuInit(Flags);
}

KUresult kuDriverGetVersion(int *driverVersion) {
    return (KUresult)cuDriverGetVersion(driverVersion);
}

KUresult kuDeviceGetCount(int *count) {
    return (KUresult)cuDeviceGetCount(count);
}

KUresult kuDeviceGet(CUdevice *device, int ordinal) {
    return (KUresult)cuDeviceGet(device, ordinal);
}

KUresult kuDeviceGetName(char *name, int len, CUdevice dev) {
    return (KUresult)cuDeviceGetName(name, len, dev);
}

KUresult kuDeviceTotalMem_v2(size_t *bytes, CUdevice dev) {
    return (KUresult)cuDeviceTotalMem_v2(bytes, dev);
}

KUresult kuDeviceGetAttribute(int *pi, KUdevice_attribute attrib, CUdevice dev) {
    return (KUresult)cuDeviceGetAttribute(pi, (CUdevice_attribute)attrib, dev);
}

KUresult kuDeviceComputeCapability(int *major, int *minor, CUdevice dev) {
    if (!major || !minor) return KUDA_ERROR_INVALID_VALUE;
    CUresult r = cuDeviceGetAttribute(major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
    if (r != CUDA_SUCCESS) return (KUresult)r;
    return (KUresult)cuDeviceGetAttribute(minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
}

KUresult kuCtxCreate_v2(CUcontext *pctx, unsigned int flags, CUdevice dev) {
    return (KUresult)cuCtxCreate_v2(pctx, flags, dev);
}

KUresult kuCtxDestroy_v2(CUcontext ctx) {
    return (KUresult)cuCtxDestroy_v2(ctx);
}

KUresult kuCtxSetCurrent(CUcontext ctx) {
    return (KUresult)cuCtxSetCurrent(ctx);
}

KUresult kuCtxGetCurrent(CUcontext *pctx) {
    return (KUresult)cuCtxGetCurrent(pctx);
}

KUresult kuCtxSynchronize(void) {
    return (KUresult)cuCtxSynchronize();
}

KUresult kuCtxGetDevice(CUdevice *device) {
    return (KUresult)cuCtxGetDevice(device);
}

KUresult kuModuleLoad(CUmodule *module, const char *fname) {
    return (KUresult)cuModuleLoad(module, fname);
}

KUresult kuModuleLoadData(CUmodule *module, const void *image) {
    return (KUresult)cuModuleLoadData(module, image);
}

KUresult kuModuleUnload(CUmodule hmod) {
    return (KUresult)cuModuleUnload(hmod);
}

KUresult kuModuleGetFunction(CUfunction *hfunc, CUmodule hmod, const char *name) {
    return (KUresult)cuModuleGetFunction(hfunc, hmod, name);
}

KUresult kuFuncGetAttribute(int *pi, KUfunction_attribute attrib, CUfunction hfunc) {
    return (KUresult)cuFuncGetAttribute(pi, (CUfunction_attribute)attrib, hfunc);
}

KUresult kuFuncSetAttribute(CUfunction hfunc, KUfunction_attribute attrib, int value) {
    return (KUresult)cuFuncSetAttribute(hfunc, (CUfunction_attribute)attrib, value);
}

KUresult kuOccupancyMaxActiveBlocksPerMultiprocessor(int *numBlocks, CUfunction func,
                                                     int blockSize, size_t dynamicSMemSize) {
    return (KUresult)cuOccupancyMaxActiveBlocksPerMultiprocessor(numBlocks, func, blockSize,
        dynamicSMemSize);
}

KUresult kuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int *numBlocks, CUfunction func,
                                                              int blockSize, size_t dynamicSMemSize,
                                                              unsigned int flags) {
    return (KUresult)cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(numBlocks, func,
        blockSize, dynamicSMemSize, flags);
}

KUresult kuOccupancyMaxPotentialBlockSize(int *minGridSize, int *blockSize, CUfunction func,
                                          CUoccupancyB2DSize blockSizeToDynamicSMemSize,
                                          size_t dynamicSMemSize, int blockSizeLimit) {
    return (KUresult)cuOccupancyMaxPotentialBlockSize(minGridSize, blockSize, func,
        blockSizeToDynamicSMemSize, dynamicSMemSize, blockSizeLimit);
}

KUresult kuOccupancyMaxPotentialBlockSizeWithFlags(int *minGridSize, int *blockSize, CUfunction func,
                                                   CUoccupancyB2DSize blockSizeToDynamicSMemSize,
                                                   size_t dynamicSMemSize, int blockSizeLimit,
                                                   unsigned int flags) {
    return (KUresult)cuOccupancyMaxPotentialBlockSizeWithFlags(minGridSize, blockSize, func,
        blockSizeToDynamicSMemSize, dynamicSMemSize, blockSizeLimit, flags);
}

KUresult kuMemAlloc_v2(CUdeviceptr *dptr, size_t bytesize) {
    return (KUresult)cuMemAlloc_v2(dptr, bytesize);
}

KUresult kuMemFree_v2(CUdeviceptr dptr) {
    return (KUresult)cuMemFree_v2(dptr);
}

KUresult kuMemGetInfo_v2(size_t *free, size_t *total) {
    return (KUresult)cuMemGetInfo_v2(free, total);
}

KUresult kuMemcpyHtoD_v2(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount) {
    return (KUresult)cuMemcpyHtoD_v2(dstDevice, srcHost, ByteCount);
}

KUresult kuMemcpyDtoH_v2(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount) {
    return (KUresult)cuMemcpyDtoH_v2(dstHost, srcDevice, ByteCount);
}

KUresult kuMemcpyDtoD_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount) {
    return (KUresult)cuMemcpyDtoD_v2(dstDevice, srcDevice, ByteCount);
}

KUresult kuMemsetD8_v2(CUdeviceptr dstDevice, unsigned char uc, size_t N) {
    return (KUresult)cuMemsetD8_v2(dstDevice, uc, N);
}

KUresult kuMemsetD32_v2(CUdeviceptr dstDevice, unsigned int ui, size_t N) {
    return (KUresult)cuMemsetD32_v2(dstDevice, ui, N);
}

KUresult kuLaunchKernel(CUfunction f,
                        unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                        unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                        unsigned int sharedMemBytes, CUstream hStream,
                        void **kernelParams, void **extra) {
    return (KUresult)cuLaunchKernel(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY,
        blockDimZ, sharedMemBytes, hStream, kernelParams, extra);
}

KUresult kuStreamCreate(CUstream *phStream, unsigned int Flags) {
    return (KUresult)cuStreamCreate(phStream, Flags);
}

KUresult kuStreamDestroy_v2(CUstream hStream) {
    return (KUresult)cuStreamDestroy_v2(hStream);
}

KUresult kuStreamSynchronize(CUstream hStream) {
    return (KUresult)cuStreamSynchronize(hStream);
}

KUresult kuStreamQuery(CUstream hStream) {
    return (KUresult)cuStreamQuery(hStream);
}

KUresult kuStreamWaitEvent(CUstream hStream, CUevent hEvent, unsigned int Flags) {
    return (KUresult)cuStreamWaitEvent(hStream, hEvent, Flags);
}

KUresult kuEventCreate(CUevent *phEvent, unsigned int Flags) {
    return (KUresult)cuEventCreate(phEvent, Flags);
}

KUresult kuEventDestroy_v2(CUevent hEvent) {
    return (KUresult)cuEventDestroy_v2(hEvent);
}

KUresult kuEventRecord(CUevent hEvent, CUstream hStream) {
    return (KUresult)cuEventRecord(hEvent, hStream);
}

KUresult kuEventSynchronize(CUevent hEvent) {
    return (KUresult)cuEventSynchronize(hEvent);
}

KUresult kuEventQuery(CUevent hEvent) {
    return (KUresult)cuEventQuery(hEvent);
}

KUresult kuEventElapsedTime(float *pMilliseconds, CUevent hStart, CUevent hEnd) {
    return (KUresult)cuEventElapsedTime(pMilliseconds, hStart, hEnd);
}

KUresult kuGraphCreate(CUgraph *phGraph, unsigned int flags) {
    return (KUresult)cuGraphCreate(phGraph, flags);
}

KUresult kuGraphDestroy(CUgraph hGraph) {
    return (KUresult)cuGraphDestroy(hGraph);
}

KUresult kuGraphAddKernelNode(CUgraphNode *phNode, CUgraph hGraph,
                              const CUgraphNode *dependencies, size_t numDependencies,
                              const KUDA_KERNEL_NODE_PARAMS *nodeParams) {
    if (!nodeParams || nodeParams->extra) return KUDA_ERROR_INVALID_VALUE;
    CUDA_KERNEL_NODE_PARAMS params = kernel_params(nodeParams);
    return (KUresult)cuGraphAddKernelNode(phNode, hGraph, dependencies, numDependencies, &params);
}

KUresult kuGraphAddEmptyNode(CUgraphNode *phNode, CUgraph hGraph,
                             const CUgraphNode *dependencies, size_t numDependencies) {
    return (KUresult)cuGraphAddEmptyNode(phNode, hGraph, dependencies, numDependencies);
}

KUresult kuGraphAddDependencies(CUgraph hGraph, const CUgraphNode *from,
                                const CUgraphNode *to, size_t numDependencies) {
    return (KUresult)cuGraphAddDependencies(hGraph, from, to, numDependencies);
}

KUresult kuGraphGetNodes(CUgraph hGraph, CUgraphNode *nodes, size_t *numNodes) {
    return (KUresult)cuGraphGetNodes(hGraph, nodes, numNodes);
}

KUresult kuGraphKernelNodeSetParams(CUgraphNode hNode,
                                    const KUDA_KERNEL_NODE_PARAMS *nodeParams) {
    if (!nodeParams || nodeParams->extra) return KUDA_ERROR_INVALID_VALUE;
    CUDA_KERNEL_NODE_PARAMS params = kernel_params(nodeParams);
    return (KUresult)cuGraphKernelNodeSetParams(hNode, &params);
}

KUresult kuGraphInstantiate(CUgraphExec *phGraphExec, CUgraph hGraph,
                            unsigned long long flags) {
    return (KUresult)cuGraphInstantiate(phGraphExec, hGraph, flags);
}

KUresult kuGraphExecDestroy(CUgraphExec hGraphExec) {
    return (KUresult)cuGraphExecDestroy(hGraphExec);
}

KUresult kuGraphLaunch(CUgraphExec hGraphExec, CUstream hStream) {
    return (KUresult)cuGraphLaunch(hGraphExec, hStream);
}

KUresult kuStreamBeginCapture(CUstream hStream, KUstreamCaptureMode mode) {
    return (KUresult)cuStreamBeginCapture(hStream, (CUstreamCaptureMode)mode);
}

KUresult kuStreamEndCapture(CUstream hStream, CUgraph *phGraph) {
    return (KUresult)cuStreamEndCapture(hStream, phGraph);
}

KUresult kuStreamGetCaptureInfo(CUstream hStream, KUstreamCaptureStatus *captureStatus,
                                unsigned long long *id) {
    if (!captureStatus) return KUDA_ERROR_INVALID_VALUE;
    CUstreamCaptureStatus status;
    cuuint64_t stream_id = 0;
    CUresult r = cuStreamGetCaptureInfo(hStream, &status, id ? &stream_id : NULL,
                                        NULL, NULL, NULL);
    if (r == CUDA_SUCCESS && status == CU_STREAM_CAPTURE_STATUS_ACTIVE && id)
        *id = stream_id;
    if (r == CUDA_SUCCESS) *captureStatus = (KUstreamCaptureStatus)status;
    return (KUresult)r;
}

KUresult kuStreamIsCapturing(CUstream hStream, KUstreamCaptureStatus *captureStatus) {
    if (!captureStatus) return KUDA_ERROR_INVALID_VALUE;
    CUstreamCaptureStatus status;
    CUresult r = cuStreamIsCapturing(hStream, &status);
    if (r == CUDA_SUCCESS) *captureStatus = (KUstreamCaptureStatus)status;
    return (KUresult)r;
}

KUresult kuGetErrorString(KUresult error, const char **pStr) {
    return (KUresult)cuGetErrorString((CUresult)error, pStr);
}

KUresult kuGetErrorName(KUresult error, const char **pStr) {
    return (KUresult)cuGetErrorName((CUresult)error, pStr);
}
