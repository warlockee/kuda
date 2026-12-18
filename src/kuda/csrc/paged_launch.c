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

// Checked FA3 decode. Share one host call across the cache read and merge,
// keeping independent split buffers available for return_softmax_lse.
CUresult kudaLaunchFA3Cache(CUstream stream, CUfunction attend, CUfunction merge,
    void *q, void *k, void *v, void *qs, void *ks, void *vs, void *parts, void *stats,
    void *table, void *starts, void *lengths, void *pad, void *out, void *lse,
    int batch, int bound, int heads, int groups, int total, int splits, int d, int pack,
    int left, int right, int chunk, int width, int size, int blocks,
    int kb, int kt, int kh, int vb, int vt, int vh, float scale, float cap) {
    void *args[] = {&q, &k, &v, &qs, &ks, &vs, &parts, &stats,
        &batch, &bound, &heads, &groups, &total, &splits, &scale, &left, &right, &chunk, &cap,
        &table, &starts, &lengths, &pad, &width, &size, &blocks, &kb, &kt, &kh, &vb, &vt, &vh};
    int grid = batch * bound * heads * splits / pack;
    CUresult status = kuLaunchKernel(attend, grid, 1, 1, 256, 1, 1, 0, stream, args, 0);
    if (status != KUDA_SUCCESS) return status;
    void *reduce[] = {&parts, &stats, &out, &lse, &splits, &total, &heads, &d};
    return kuLaunchKernel(merge, total * heads, 1, 1, d, 1, 1, 0, stream, reduce, 0);
}
