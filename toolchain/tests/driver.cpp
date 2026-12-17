// SPDX-License-Identifier: Apache-2.0
// End to end exercise of the 60 KUDA driver entry points.
#include <kuda.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>
#define CHECK(c) do { if (!(c)) throw std::runtime_error(#c); } while(0)
static void check(CUresult r, const char *call) {
    if (r == KUDA_SUCCESS) return;
    const char *name = nullptr, *desc = nullptr;
    kuGetErrorName(r,&name); kuGetErrorString(r,&desc);
    std::fprintf(stderr,"%s returned %d (%s, %s)\n",call,int(r),name?name:"?",desc?desc:"?");
    throw std::runtime_error("driver test failed");
}
#define K(x) check((x),#x)
int main(int argc, char **argv) try {
    if (argc != 5) throw std::runtime_error("usage: driver device-id sm-number module manifest");
    int ordinal = std::stoi(argv[1]), expected = std::stoi(argv[2]);
    K(kuInit(0));
    int count = 0, drv = 0, major = 0, minor = 0, warp = 0;
    CUdevice dev = -1, active = -1;
    K(kuDriverGetVersion(&drv));
    K(kuDeviceGetCount(&count));
    CHECK(ordinal >= 0 && ordinal < count);
    CHECK(kuDeviceGet(&dev,count) == KUDA_ERROR_INVALID_DEVICE);
    const char *s = nullptr;
    K(kuGetErrorName(KUDA_ERROR_INVALID_DEVICE,&s)); CHECK(s && *s);
    K(kuGetErrorString(KUDA_ERROR_INVALID_DEVICE,&s)); CHECK(s && *s);
    K(kuDeviceGet(&dev,ordinal));
    char name[160]{};
    K(kuDeviceGetName(name,sizeof name,dev));
    size_t bytes=0, avail=0, total=0;
    K(kuDeviceTotalMem(&bytes,dev));
    K(kuDeviceComputeCapability(&major,&minor,dev));
    K(kuDeviceGetAttribute(&warp,KU_DEVICE_ATTRIBUTE_WARP_SIZE,dev));
    CHECK(warp == 32 && 10*major + minor == expected);
    std::printf("device %d: %s, sm_%d, memory=%zu MiB, driver API=%d\n",
                ordinal,name,expected,bytes>>20,drv);
    CUcontext ctx = nullptr, current = nullptr;
    K(kuCtxCreate(&ctx,KU_CTX_SCHED_BLOCKING_SYNC,dev));
    K(kuCtxGetCurrent(&current)); CHECK(current == ctx);
    K(kuCtxSetCurrent(nullptr)); K(kuCtxSetCurrent(ctx));
    K(kuCtxGetDevice(&active)); CHECK(active == dev);
    K(kuMemGetInfo(&avail,&total)); CHECK(avail > 0 && avail <= total);

    CUmodule mod = nullptr;
    K(kuModuleLoad(&mod,argv[3]));
    std::ifstream entries(argv[4]);
    CUfunction fn = nullptr;
    int symbols = 0;
    for(std::string n; entries >> n; ++symbols) {
        K(kuModuleGetFunction(&fn,mod,n.c_str()));
        int ver=0; K(kuFuncGetAttribute(&ver,KU_FUNC_ATTRIBUTE_BINARY_VERSION,fn));
        CHECK(ver == expected);
    }
    CHECK(symbols == 86);
    CHECK(kuModuleGetFunction(&fn,mod,"__no_such_kernel__") == KUDA_ERROR_NOT_FOUND);
    K(kuModuleUnload(mod));
    std::ifstream input(argv[3],std::ios::binary);
    std::vector<char> img((std::istreambuf_iterator<char>(input)),{});
    CHECK(!img.empty()); K(kuModuleLoadData(&mod,img.data()));
    K(kuModuleGetFunction(&fn,mod,"vec_add"));
    K(kuFuncSetAttribute(fn,KU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,0));
    int blocks, grid, block;
    K(kuOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,fn,128,0)); CHECK(blocks>0);
    K(kuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(&blocks,fn,128,0,0));
    K(kuOccupancyMaxPotentialBlockSize(&grid,&block,fn,nullptr,0,0));
    K(kuOccupancyMaxPotentialBlockSizeWithFlags(&grid,&block,fn,nullptr,0,0,0));
    CHECK(block>0 && grid>0);
    int n = 10007;
    size_t len=n*sizeof(float);
    std::vector<float> a(n),out(n);
    for(int i=0;i<n;i++) a[i] = float(i-497);
    CUdeviceptr x=0,y=0,z=0;
    K(kuMemAlloc(&x,len)); K(kuMemAlloc(&y,len)); K(kuMemAlloc(&z,len));
    K(kuMemcpyHtoD(x,a.data(),len)); K(kuMemcpyDtoD(y,x,len));
    K(kuMemsetD8(z,0xff,len)); K(kuMemsetD32(z,0,n));
    CUstream stream=nullptr, other=nullptr; CUevent start=nullptr, end=nullptr;
    K(kuStreamCreate(&stream,KU_STREAM_NON_BLOCKING)); K(kuStreamCreate(&other,KU_STREAM_NON_BLOCKING));
    K(kuEventCreate(&start,0)); K(kuEventCreate(&end,0));
    void *args[]={&x,&y,&z,&n};
    auto launch=[&]{ K(kuLaunchKernel(fn,7,1,1,128,1,1,0,stream,args,nullptr)); };
    auto verify=[&]{
        K(kuStreamSynchronize(stream)); K(kuStreamQuery(stream));
        K(kuMemcpyDtoH(out.data(),z,len));
        for(int i=0;i<n;i++) CHECK(out[i]==2*a[i]);
        K(kuMemsetD32(z,0,n)); K(kuCtxSynchronize());
    };
    K(kuCtxSynchronize()); K(kuEventRecord(start,stream)); launch();
    K(kuEventRecord(end,stream)); K(kuStreamWaitEvent(other,end,0));
    K(kuEventSynchronize(end)); K(kuEventQuery(end)); K(kuStreamSynchronize(other));
    float ms=0; K(kuEventElapsedTime(&ms,start,end)); CHECK(ms>=0); verify();
    CUgraph g=nullptr; CUgraphNode empty=nullptr,node=nullptr;
    K(kuGraphCreate(&g,0)); K(kuGraphAddEmptyNode(&empty,g,nullptr,0));
    KUDA_KERNEL_NODE_PARAMS p{fn,1,1,1,64,1,1,0,args,nullptr};
    K(kuGraphAddKernelNode(&node,g,nullptr,0,&p));
    K(kuGraphAddDependencies(g,&empty,&node,1));
    p.gridDimX=7; p.blockDimX=128; K(kuGraphKernelNodeSetParams(node,&p));
    auto run_graph=[&](size_t expected_nodes){
        size_t actual=0; K(kuGraphGetNodes(g,nullptr,&actual)); CHECK(actual==expected_nodes);
        CUgraphExec exec=nullptr;
        K(kuGraphInstantiate(&exec,g,0)); K(kuGraphDestroy(g));
        K(kuGraphLaunch(exec,stream)); verify();
        K(kuGraphLaunch(exec,stream)); verify(); K(kuGraphExecDestroy(exec));
    };
    run_graph(2);
    K(kuStreamBeginCapture(stream,KU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
    CUstreamCaptureStatus st; unsigned long long id = 0;
    K(kuStreamIsCapturing(stream,&st)); CHECK(st==KU_STREAM_CAPTURE_STATUS_ACTIVE);
    K(kuStreamGetCaptureInfo(stream,&st,&id)); CHECK(st==KU_STREAM_CAPTURE_STATUS_ACTIVE);
    launch(); K(kuStreamEndCapture(stream,&g)); run_graph(1);
    K(kuEventDestroy(start)); K(kuEventDestroy(end));
    K(kuStreamDestroy(other)); K(kuStreamDestroy(stream));
    K(kuMemFree(z)); K(kuMemFree(y)); K(kuMemFree(x));
    K(kuModuleUnload(mod)); K(kuCtxDestroy(ctx));
    std::printf("PASS %d binary entries sm_%d, KUDA memory, events, occupancy, explicit and captured graphs\n",symbols,expected);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"FAIL: %s\n",e.what()); return 1;
}
