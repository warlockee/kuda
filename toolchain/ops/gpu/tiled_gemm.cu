// Modified in KUDA-Volta: remove unused Ampere-only header.
/*
 * tiled_gemm.cu - shared-memory tiled GEMM (GPU-only, NOT single-source:
 * __shared__/__syncthreads are unsupported by the CPU sim shim; the sim twin
 * lives in sim_perf.c).  C = A * B + bias, A [M,K], B [K,N] row-major, same
 * ABI as gemm.
 *
 * Modified in KUDA-Volta. Select a 64x64 or 128x128 output tile
 * for blocks of 64 or 256 threads respectively. A scalar tail handles
 * partial tiles and unaligned inputs. The 16x16 block works for all shapes.
 */
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TILE 16
#define RB_BM 64
#define RB_BN 64
#define RB_BK 16
#define RB_APAD 20  /* 16+4 floats: 80B rows, 16B-aligned */
#define RB_BPAD 68  /* 64+4 floats: 272B rows */

__global__ void tiled_gemm(const float *A, const float *B, const float *bias,
                           float *C, int M, int N, int K)
{
    if (blockDim.z != 1) return;
    if (blockDim.y == 1 && (blockDim.x == 64 || blockDim.x == 256)) {
        int side = blockDim.x == 64 ? 64 : 128;
        int r0 = blockIdx.y * side, c0 = blockIdx.x * side;
        if (r0 >= M || c0 >= N) return;
        if (r0 + side > M || c0 + side > N || (K & 15) || (N & 3) ||
            (((uintptr_t)A | (uintptr_t)B | (uintptr_t)bias | (uintptr_t)C) & 15)) {
            for (int id = threadIdx.x; id < side * side; id += blockDim.x) {
                int i = r0 + id / side, j = c0 + id % side;
                if (i >= M || j >= N) continue;
                float acc = 0;
                for (int k = 0; k < K; k++)
                    acc += A[(size_t)i*K+k] * B[(size_t)k*N+j];
                C[(size_t)i*N+j] = acc + (bias ? bias[j] : 0.0f);
            }
            return;
        }
    } else if (blockDim.x != 16 || blockDim.y != 16) return;
    __shared__ float smem[4672]; /* max(128*20+16*132, 64*20+16*68) */
    if (blockDim.x == 64 && blockDim.y == 1) {
        /* 8x8 microtile: 64 FFMA per 16 smem reads (4:1) vs 2:1 for 4x4,
         * breaking the issue-efficiency ceiling; deep ILP hides latency at
         * lower occupancy */
        float (*As)[RB_APAD] = (float (*)[RB_APAD])smem;
        float (*Bs)[RB_BPAD] = (float (*)[RB_BPAD])(smem + 1280);
        int tid = threadIdx.x;
        int ty = tid >> 3, tx = tid & 7;
        int tileM = blockIdx.y * RB_BM, tileN = blockIdx.x * RB_BN;
        float acc[8][8] = {};
        /* BK=16 single-stage (BK=32 variant measured +4.5% but had a
         * partial-sum correctness bug -- reverted, root cause open) */
        for (int k0 = 0; k0 < K; k0 += RB_BK) {
            for (int i = 0; i < 4; i++) {
                int id = tid + 64 * i;
                int ar = id >> 2, ac = (id & 3) * 4;
                int br = id >> 4, bc = (id & 15) * 4;
                *(float4 *)&As[ar][ac] =
                    *(const float4 *)(A + (size_t)(tileM + ar) * K + k0 + ac);
                *(float4 *)&Bs[br][bc] =
                    *(const float4 *)(B + (size_t)(k0 + br) * N + tileN + bc);
            }
            __syncthreads();
            /* kk grouped by 4: ar rows are consecutive along kk (row-major
             * As), so 8 LDS.128 fetch 4 kk-steps of A; br stays per-kk
             * float4.  FFMA:LDS rises 4:1 -> 16:1 (issue ceiling ~91%). */
            for (int kk = 0; kk < RB_BK; kk += 4) {
                float4 a0[8];
                for (int r = 0; r < 8; r++)
                    a0[r] = *(const float4 *)&As[ty * 8 + r][kk];
                for (int j = 0; j < 4; j++) {
                    float4 b0 = *(const float4 *)&Bs[kk + j][tx * 8];
                    float4 b1 = *(const float4 *)&Bs[kk + j][tx * 8 + 4];
                    float br[8] = { b0.x, b0.y, b0.z, b0.w,
                                    b1.x, b1.y, b1.z, b1.w };
                    float av[8] = { (&a0[0].x)[j], (&a0[1].x)[j],
                                    (&a0[2].x)[j], (&a0[3].x)[j],
                                    (&a0[4].x)[j], (&a0[5].x)[j],
                                    (&a0[6].x)[j], (&a0[7].x)[j] };
                    for (int r = 0; r < 8; r++)
                        for (int c = 0; c < 8; c++)
                            acc[r][c] += av[r] * br[c];
                }
            }
            __syncthreads();
        }
        float4 bv0 = bias ? *(const float4 *)(bias + tileN + tx * 8)
                          : make_float4(0.f, 0.f, 0.f, 0.f);
        float4 bv1 = bias ? *(const float4 *)(bias + tileN + tx * 8 + 4)
                          : make_float4(0.f, 0.f, 0.f, 0.f);
        float b[8] = { bv0.x, bv0.y, bv0.z, bv0.w, bv1.x, bv1.y, bv1.z, bv1.w };
        for (int r = 0; r < 8; r++) {
            float *crow = C + (size_t)(tileM + ty * 8 + r) * N + tileN + tx * 8;
            *(float4 *)(crow) = make_float4(acc[r][0] + b[0], acc[r][1] + b[1],
                                            acc[r][2] + b[2], acc[r][3] + b[3]);
            *(float4 *)(crow + 4) = make_float4(acc[r][4] + b[4], acc[r][5] + b[5],
                                                acc[r][6] + b[6], acc[r][7] + b[7]);
        }
        return;
    }
    if (blockDim.x == 256 && blockDim.y == 1) {
        /* 128x128 CTA, 8x8 microtile, single-stage -- VERIFIED OPTIMUM
         * 1213 GF (58% fp32 peak), 19 variants.  Async pipelining is
         * definitively unhelpful on GA10B fp32: a WORKING mbarrier 2-stage
         * pipeline (wait_group + plain arrive) measures 863 GF < 1213, and
         * cp.async.mbarrier.arrive deadlocks on this chip.  FFMA saturates
         * the smem read ports so async copy landing only contends. */
        float (*As)[RB_APAD] = (float (*)[RB_APAD])smem;        /* 128x20 */
        float (*Bs)[132] = (float (*)[132])(smem + 2560);       /* 16x132 */
        int tid = threadIdx.x;
        int ty = tid >> 4, tx = tid & 15;
        int tileM = blockIdx.y * 128, tileN = blockIdx.x * 128;
        float acc[8][8] = {};
        for (int k0 = 0; k0 < K; k0 += RB_BK) {
            for (int i = 0; i < 2; i++) {
                int id = tid + 256 * i;
                int ar = id >> 2, ac = (id & 3) * 4;
                int br = id >> 5, bc = (id & 31) * 4;
                *(float4 *)&As[ar][ac] =
                    *(const float4 *)(A + (size_t)(tileM + ar) * K + k0 + ac);
                *(float4 *)&Bs[br][bc] =
                    *(const float4 *)(B + (size_t)(k0 + br) * N + tileN + bc);
            }
            __syncthreads();
            for (int kk = 0; kk < RB_BK; kk++) {
                float ar[8], br[8];
                for (int r = 0; r < 8; r++)
                    ar[r] = As[ty * 8 + r][kk];
                for (int c = 0; c < 8; c++)
                    br[c] = Bs[kk][tx * 8 + c];
                for (int r = 0; r < 8; r++)
                    for (int c = 0; c < 8; c++)
                        acc[r][c] += ar[r] * br[c];
            }
            __syncthreads();
        }
        float4 bv0 = bias ? *(const float4 *)(bias + tileN + tx * 8)
                          : make_float4(0.f, 0.f, 0.f, 0.f);
        float4 bv1 = bias ? *(const float4 *)(bias + tileN + tx * 8 + 4)
                          : make_float4(0.f, 0.f, 0.f, 0.f);
        float b[8] = { bv0.x, bv0.y, bv0.z, bv0.w, bv1.x, bv1.y, bv1.z, bv1.w };
        for (int r = 0; r < 8; r++) {
            float *crow = C + (size_t)(tileM + ty * 8 + r) * N + tileN + tx * 8;
            *(float4 *)(crow) = make_float4(acc[r][0] + b[0], acc[r][1] + b[1],
                                            acc[r][2] + b[2], acc[r][3] + b[3]);
            *(float4 *)(crow + 4) = make_float4(acc[r][4] + b[4], acc[r][5] + b[5],
                                                acc[r][6] + b[6], acc[r][7] + b[7]);
        }
        return;
    }
    float (*As)[TILE] = (float (*)[TILE])smem;
    float (*Bs)[TILE] = (float (*)[TILE])(smem + 256);
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;
    for (int t = 0; t < K; t += TILE) {
        int ak = t + (int)threadIdx.x;
        int bk = t + (int)threadIdx.y;
        As[threadIdx.y][threadIdx.x] =
            (row < M && ak < K) ? A[row * K + ak] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] =
            (bk < K && col < N) ? B[bk * N + col] : 0.0f;
        __syncthreads();
        for (int i = 0; i < TILE; i++)
            acc += As[threadIdx.y][i] * Bs[i][threadIdx.x];
        __syncthreads();
    }
    if (row < M && col < N)
        C[row * N + col] = acc + (bias ? bias[col] : 0.0f);
}

#ifdef __cplusplus
}
#endif
