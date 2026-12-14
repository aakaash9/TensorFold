#include "qwen4_hc.cu"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
static const size_t WIDTH = 16384, CONV = 3 * WIDTH, PW = 24704, MAXR = 16, LAYERS = 30, STEP = CONV + 32 * 128 * 128 * 4, WIDE = LAYERS * STEP + 3 * 3 * 8192 * 2;
static cudaLaunchAttribute g_attr[1];
static void check(cudaError_t e, const char* what) { if (e != cudaSuccess) { fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); exit(2); } }
// cuda_gdn.zig saveConv (last == false) and saveConvLast (last == true), copy for copy.
static void stock(char* dest, const char* projection, const char* prior, size_t rows, size_t stride, bool last) {
    for (size_t r = last ? rows - 1 : 0; r < rows; ++r) for (size_t tap = 0; tap < 3; ++tap) {
        const size_t at = r + tap + 1, frame = last ? 0 : r;
        check(cudaMemcpyAsync(dest + frame * stride + tap * WIDTH, at < 3 ? prior + at * WIDTH : projection + (at - 3) * PW, WIDTH, cudaMemcpyDeviceToDevice, 0), "copy");
    }
}
static void fused(char* dest, const char* projection, const char* prior, size_t rows, size_t stride, bool last, bool pdl) {
    cudaLaunchConfig_t c; memset(&c, 0, sizeof c);
    c.gridDim = dim3(last ? 1 : rows); c.blockDim = dim3(1024); c.stream = 0;
    if (pdl) { c.attrs = g_attr; c.numAttrs = 1; }
    check(cudaLaunchKernelEx(&c, tf_qwen4_gdn_save_conv, reinterpret_cast<uint4*>(dest), reinterpret_cast<const uint4*>(projection), reinterpret_cast<const uint4*>(prior),
        (unsigned long long)(stride / 16), (unsigned long long)(PW / 16), (unsigned int)(WIDTH / 16)), "launch");
}
template <class F> static double us(F&& f, int reps) {
    for (int i = 0; i < 90; ++i) f(); check(cudaDeviceSynchronize(), "time");
    double best = 1e18;
    for (int pass = 0; pass < 7; ++pass) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) f();
        check(cudaDeviceSynchronize(), "time");
        const double sample = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
        printf("pass %d us %.6f\n", pass, sample);
        best = std::min(best, sample);
    }
    return best;
}
int main() {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    g_attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    g_attr[0].val.programmaticStreamSerializationAllowed = 1;
    const size_t dest_bytes = MAXR * WIDE, proj_bytes = MAXR * PW;
    char *prior, *proj, *da, *db;
    check(cudaMalloc(&prior, LAYERS * CONV), "alloc"); check(cudaMalloc(&proj, LAYERS * proj_bytes), "alloc");
    check(cudaMalloc(&da, dest_bytes), "alloc"); check(cudaMalloc(&db, dest_bytes), "alloc");
    {
        std::mt19937_64 rng(20261213);
        std::vector<unsigned long long> a(LAYERS * CONV / 8), b(LAYERS * proj_bytes / 8);
        for (auto& v : a) v = rng(); for (auto& v : b) v = rng();
        cudaMemcpy(prior, a.data(), LAYERS * CONV, cudaMemcpyHostToDevice); cudaMemcpy(proj, b.data(), LAYERS * proj_bytes, cudaMemcpyHostToDevice);
    }
    std::vector<char> ha(dest_bytes), hb(dest_bytes);
    printf("stride=%zu step=%zu\n", WIDE, STEP);
    long long cases = 0, differ = 0, bytes = 0;
    for (size_t rows : {1, 2, 4, 8, 16}) for (int last = 0; last < 1; ++last) for (size_t stride : {WIDE}) for (int pdl = 0; pdl < 1; ++pdl) {
        const size_t layer = (rows + last + pdl) % LAYERS;
        cudaMemset(da, 0xee, dest_bytes); cudaMemset(db, 0xee, dest_bytes);
        stock(da, proj + layer * proj_bytes, prior + layer * CONV, rows, stride, last != 0);
        fused(db, proj + layer * proj_bytes, prior + layer * CONV, rows, stride, last != 0, pdl != 0);
        check(cudaDeviceSynchronize(), "run");
        cudaMemcpy(ha.data(), da, dest_bytes, cudaMemcpyDeviceToHost); cudaMemcpy(hb.data(), db, dest_bytes, cudaMemcpyDeviceToHost);
        differ += memcmp(ha.data(), hb.data(), dest_bytes) != 0; ++cases; bytes += dest_bytes;
    }
    {
        cudaMemset(da, 0xee, dest_bytes); cudaMemset(db, 0xee, dest_bytes);
        stock(da, proj, prior, 4, CONV, false);
        cudaLaunchConfig_t c; memset(&c, 0, sizeof c); c.gridDim = dim3(4); c.blockDim = dim3(1024);
        check(cudaLaunchKernelEx(&c, tf_qwen4_gdn_save_conv, reinterpret_cast<uint4*>(db), reinterpret_cast<const uint4*>(proj), reinterpret_cast<const uint4*>(prior),
            (unsigned long long)(CONV / 16), (unsigned long long)(PW / 16), (unsigned int)(WIDTH / 16 - 1)), "launch");
        check(cudaDeviceSynchronize(), "run");
        cudaMemcpy(ha.data(), da, dest_bytes, cudaMemcpyDeviceToHost); cudaMemcpy(hb.data(), db, dest_bytes, cudaMemcpyDeviceToHost);
        printf("control (width off by one): %s\n", memcmp(ha.data(), hb.data(), dest_bytes) != 0 ? "caught" : "MISSED");
        if (memcmp(ha.data(), hb.data(), dest_bytes) == 0) differ += 1000;
    }
    printf("compared %lld cases, %lld bytes: %lld differ\n", cases, bytes, differ);
    for (size_t rows : {1, 2, 4, 8, 16}) {
        size_t layer = 0;
        auto next = [&] { const size_t l = layer; layer = (layer + 1) % LAYERS; return l; };
        const double a = us([&] { const size_t l = next(); stock(da + l * STEP, proj + l * proj_bytes, prior + l * CONV, rows, WIDE, false); }, 600);
        const double b = us([&] { const size_t l = next(); fused(da + l * STEP, proj + l * proj_bytes, prior + l * CONV, rows, WIDE, false, false); }, 600);
        printf("rows %zu: us a layer  copies %.2f  one plain launch %.2f\n", rows, a, b);
    }
    return differ != 0;
}
