// SPDX-License-Identifier: Apache-2.0
// Host-only bridge for the scheduler. Both launches consume the caller's
// current stream in order, including during graph capture.
#include "kuda.h"

CUresult kudaLaunchPaged(CUstream stream, CUfunction write, CUfunction attend,
    CUfunction merge, void *parts, int splits,
    void *q, void *k, void *v, void *keys, void *values, void *out,
    void *slots, void *table, void *starts, void *lengths,
    int n, int nwrite, int heads, int groups, int d, int batch,
    int width, int size, int blocks, int stride, int token, int head,
    int kstep, int vstep, int bound, float scale) {
    if (nwrite) {
        void *scatter[] = {&k, &v, &keys, &values, &slots,
            &nwrite, &groups, &d, &size, &blocks, &stride, &token, &head,
            &kstep, &vstep};
        CUresult status = kuLaunchKernel(write, nwrite, 1, 1, 128, 1, 1,
                                         0, stream, scatter, 0);
        if (status != KUDA_SUCCESS) return status;
    }
    void *lse = 0;
    int causal = 1;
    void *args[] = {&q, &keys, &values, &out, &lse, &table, &starts, &lengths,
        &n, &heads, &groups, &width, &size, &blocks, &stride, &token, &head,
        &causal, &scale, &parts, &splits};
    int short_query = bound <= 4;
    int grid = short_query ? bound : 1 + (bound-1)/64;
    CUresult status = kuLaunchKernel(attend, grid * splits, heads, batch,
                                     short_query ? 256 : 128, 1, 1, 0, stream, args, 0);
    if (status != KUDA_SUCCESS || !merge) return status;
    void *reduce[] = {&parts, &out, &lse, &splits, &d};
    return kuLaunchKernel(merge, n, heads, 1, 128, 1, 1, 0, stream, reduce, 0);
}
