// KUDA-Volta adaptation: require a native cubin and optional CUDA ordinal.
/* Run through the KUDA public ABI on a host or in an EwokOS guest. */
#include <kuda.h>
#include <stdio.h>
#include <stdlib.h>
#include "packed_ref.h"

#define KU(call) do { \
    CUresult rc = (call); \
    if (rc != KUDA_SUCCESS) { \
        fprintf(stderr, "%s: KUDA error %d\n", #call, rc); \
        exit(1); \
    } \
} while (0)

static void expect(int ok, const char *kernel, int n, int k, int index)
{
    if (!ok) {
        fprintf(stderr, "%s failed (N=%d K=%d index=%d)\n", kernel, n, k, index);
        exit(1);
    }
}

static void check(CUmodule mod, int type, int n, int k)
{
    const char *gemv = type == REF_Q8_0 ? "q8_0_gemv" : "q5k_gemv";
    const char *lookup = type == REF_Q8_0 ? "q8_0_row" : "q5k_row";
    int width = ref_block_width(type), bytes = ref_block_bytes(type);
    int nb = k / width, ny = n > k ? n : k;
    size_t wsize = (size_t)(n + 1) * nb * bytes;
    uint8_t *w = malloc(wsize);
    float *x = malloc((size_t)k * sizeof(*x));
    float *y = malloc((size_t)(ny + 1) * sizeof(*y));
    expect(w && x && y, "host allocation", n, k, -1);
    uint32_t seed = 0x6293babe;
    ref_fill(type, w, (size_t)(n + 1) * nb, &seed);
    for (int i = 0; i < k; i++)
        x[i] = ref_input(&seed);
    for (int i = 0; i <= ny; i++)
        y[i] = 12345.0f;
    CUdeviceptr dw, dx, dy;
    KU(kuMemAlloc(&dw, wsize));
    KU(kuMemAlloc(&dx, (size_t)k * sizeof(*x)));
    KU(kuMemAlloc(&dy, (size_t)(ny + 1) * sizeof(*y)));
    KU(kuMemcpyHtoD(dw, w, wsize));
    KU(kuMemcpyHtoD(dx, x, (size_t)k * sizeof(*x)));
    KU(kuMemcpyHtoD(dy, y, (size_t)(ny + 1) * sizeof(*y)));

    /* Pass a row slice following a guard row. 34-byte Q8_0 blocks make
     * some test slices aligned to two bytes and straddle a 32-bit word. */
    CUfunction f;
    CUdeviceptr slice = dw + nb * bytes;
    void *params[] = { &slice, &dx, &dy, &n, &k };
    KU(kuModuleGetFunction(&f, mod, gemv));
    KU(kuLaunchKernel(f, (n + 3) / 4, 1, 1, 128, 1, 1, 0, NULL, params, NULL));
    KU(kuMemcpyDtoH(y, dy, (size_t)(n + 1) * sizeof(*y)));
    float unpacked[256];
    for (int r = 0; r < n; r++) {
        double sum = 0, magnitude = 0;
        for (int b = 0; b < nb; b++) {
            ref_unpack(type, w + ((size_t)(r + 1) * nb + b) * bytes, unpacked);
            for (int i = 0; i < width; i++) {
                double product = (double)x[b * width + i] * unpacked[i];
                sum += product;
                magnitude += fabs(product);
            }
        }
        expect(fabs(y[r] - sum) <= 1e-6 + 1e-5 * magnitude, gemv, n, k, r);
    }
    expect(y[n] == 12345.0f, "GEMV output guard", n, k, n);

    y[k] = 12345.0f;
    KU(kuMemcpyHtoD(dy + (size_t)k * sizeof(*y), y + k, sizeof(*y)));
    int row = n;
    int threads = type == REF_Q8_0 ? k : nb;
    void *row_params[] = { &dw, &dy, &row, &k };
    KU(kuModuleGetFunction(&f, mod, lookup));
    KU(kuLaunchKernel(f, (threads + 63) / 64, 1, 1, 64, 1, 1, 0, NULL,
                      row_params, NULL));
    KU(kuMemcpyDtoH(y, dy, (size_t)(k + 1) * sizeof(*y)));
    for (int b = 0; b < nb; b++) {
        ref_unpack(type, w + ((size_t)row * nb + b) * bytes, unpacked);
        for (int i = 0; i < width; i++)
            expect(y[b * width + i] == unpacked[i], lookup, n, k, b * width + i);
    }
    expect(y[k] == 12345.0f, "row output guard", n, k, k);

    KU(kuMemFree(dy));
    KU(kuMemFree(dx));
    KU(kuMemFree(dw));
    free(y);
    free(x);
    free(w);
    printf("PASS %s + %s, N=%d K=%d\n", gemv, lookup, n, k);
}

int main(int argc, char **argv)
{
    CUdevice dev;
    CUcontext ctx;
    CUmodule mod;
    KU(kuInit(0));
    KU(kuDeviceGet(&dev, argc == 3 ? atoi(argv[2]) : 0));
    KU(kuCtxCreate(&ctx, KU_CTX_SCHED_BLOCKING_SYNC, dev));
    if (argc != 2 && argc != 3) return 2;
    KU(kuModuleLoad(&mod, argv[1]));
    check(mod, REF_Q8_0, 1, 32);
    check(mod, REF_Q8_0, 7, 96);
    check(mod, REF_Q8_0, 133, 224);
    check(mod, REF_Q5_K, 1, 256);
    check(mod, REF_Q5_K, 7, 768);
    check(mod, REF_Q5_K, 133, 2048);
    KU(kuModuleUnload(mod));
    KU(kuCtxDestroy(ctx));
    puts("packed KUDA smoke: 6/6");
    return 0;
}
