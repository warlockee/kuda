// Modified in KUDA-Volta from EwokOS wmma_gemm.cu (Apache-2.0).
// Map 32/128/256 threads to 16/64/128-wide tiles without cp.async or
// ldmatrix. WMMA requires 16-multiple dimensions, aligned base pointers,
// and one complete warp for each active 16x16 output tile.
#include <mma.h>
using namespace nvcuda;
extern "C" __global__ void wmma_gemm(const __half *A, const __half *B, const float *bias,
                                      float *C, int M, int N, int K) {
    const int side = blockDim.x == 256 ? 8 : (blockDim.x == 128 ? 4 : 1);
    const int warps = blockDim.x >> 5;
    if ((blockDim.x != 32 && blockDim.x != 128 && blockDim.x != 256) ||
        blockDim.y != 1 || blockDim.z != 1 || ((M | N | K) & 15)) return;
    for (int tile = threadIdx.x >> 5; tile < side * side; tile += warps) {
        int tileM = (blockIdx.y * side + tile / side) * 16;
        int tileN = (blockIdx.x * side + tile % side) * 16;
        if (tileM >= M || tileN >= N) continue;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
        wmma::fill_fragment(c_frag, 0.0f);
        for (int k = 0; k < K; k += 16) {
            wmma::load_matrix_sync(a_frag, A + tileM * K + k, K);
            wmma::load_matrix_sync(b_frag, B + k * N + tileN, N);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        wmma::store_matrix_sync(C + tileM * N + tileN, c_frag, N,
                                wmma::mem_row_major);
        __syncwarp();
        if (bias) {
            for (int i = (threadIdx.x & 31); i < 256; i += 32) {
                int r = i / 16, c = i % 16;
                C[(tileM + r) * N + tileN + c] += bias[tileN + c];
            }
        }
    }
}
