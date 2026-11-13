// Time of one complex FP64 FFT done by a single CTA in shared memory (radix-4 Stockham, as fft_items in
// scripts/classical_optimized.cu), to judge whether a solver with one CTA per GL2 stage would beat the 32-CTA
// four-step transforms and their grid barriers on a GPU with full-rate FP64.
//   nvcc -O3 -std=c++17 -arch=sm_80 scripts/fft64_block_bench.cu -o fft64_block_bench && ./fft64_block_bench
#include <cuda_runtime.h>
#include <cstdio>

__device__ __forceinline__ double2 cmul(double2 a, double2 b) {
    return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

template <int L>
__device__ double2* fft_block(double2* src, double2* dst, const double2* tw) {
    int p = 1;
    for (; 4 * p <= L; p *= 4) {
        constexpr int Q = L / 4;
        const int step = L / (4 * p);
        for (int i = threadIdx.x; i < Q; i += blockDim.x) {
            const int k = i & (p - 1);
            double2 u0 = src[i], u1 = src[i + Q], u2 = src[i + 2 * Q], u3 = src[i + 3 * Q];
            if (p > 1) {
                u1 = cmul(u1, tw[k * step]);
                u2 = cmul(u2, tw[2 * k * step]);
                u3 = cmul(u3, tw[3 * k * step]);
            }
            const double2 a0 = make_double2(u0.x + u2.x, u0.y + u2.y), a1 = make_double2(u0.x - u2.x, u0.y - u2.y);
            const double2 a2 = make_double2(u1.x + u3.x, u1.y + u3.y), a3 = make_double2(u1.y - u3.y, u3.x - u1.x);
            const int j = (i - k) * 4 + k;
            dst[j] = make_double2(a0.x + a2.x, a0.y + a2.y);
            dst[j + p] = make_double2(a1.x + a3.x, a1.y + a3.y);
            dst[j + 2 * p] = make_double2(a0.x - a2.x, a0.y - a2.y);
            dst[j + 3 * p] = make_double2(a1.x - a3.x, a1.y - a3.y);
        }
        __syncthreads();
        double2* t = src; src = dst; dst = t;
    }
    if (p < L) {
        constexpr int H = L / 2;
        const int step = L / (2 * p);
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            const int k = i & (p - 1);
            const double2 u0 = src[i], u1 = cmul(src[i + H], tw[k * step]);
            const int j = (i - k) * 2 + k;
            dst[j] = make_double2(u0.x + u1.x, u0.y + u1.y);
            dst[j + p] = make_double2(u0.x - u1.x, u0.y - u1.y);
        }
        __syncthreads();
        src = dst;
    }
    return src;
}

template <int L>
__global__ void bench(int count, double* check, unsigned long long* ns) {
    extern __shared__ double2 smem[];
    double2 *a = smem, *b = smem + L, *tw = smem + 2 * L;
    for (int m = threadIdx.x; m < L; m += blockDim.x) {
        double s, c;
        sincospi(-2.0 * m / L, &s, &c);
        tw[m] = make_double2(c, s);
        a[m] = make_double2(m % 7, m % 3);
    }
    __syncthreads();
    unsigned long long t0;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t0));
    for (int n = 0; n < count; ++n) {
        double2* out = fft_block<L>(a, b, tw);
        if (out != a) { b = a; a = out; }
        for (int m = threadIdx.x; m < L; m += blockDim.x) a[m] = make_double2(a[m].x * (1.0 / L), a[m].y * (1.0 / L));
        __syncthreads();
    }
    unsigned long long t1;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t1));
    if (threadIdx.x == 0) { *ns = t1 - t0; *check = a[1].x; }
}

template <int L>
void run(int threads) {
    double* check;
    unsigned long long* ns;
    cudaMalloc(&check, 8);
    cudaMalloc(&ns, 8);
    const int smem = 3 * L * sizeof(double2), count = 2000;
    cudaFuncSetAttribute(bench<L>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    bench<L><<<1, threads, smem>>>(count, check, ns);
    bench<L><<<1, threads, smem>>>(count, check, ns);
    unsigned long long host;
    cudaError_t e = cudaMemcpy(&host, ns, 8, cudaMemcpyDeviceToHost);
    std::printf("L = %4d, %4d threads: %s %.0f ns per FFT (with a scaling pass)\n", L, threads,
                e == cudaSuccess ? "" : cudaGetErrorString(e), double(host) / count);
    cudaFree(check);
    cudaFree(ns);
}

int main() {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    std::printf("%s\n", prop.name);
    for (int threads : {256, 512, 1024}) {
        run<1024>(threads);
        run<2048>(threads);
    }
    return 0;
}
