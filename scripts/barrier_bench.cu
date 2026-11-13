// Grid-barrier latency on the current GPU: the cooperative rollout kernels' barrier (scripts/classical_optimized.cu)
// against alternatives, with the other CTAs of a 98-CTA hero grid idle or spinning on a counter in the barrier's
// cache line (the hero's stage and correction counters share it) or on its own line.
//   nvcc -O3 -std=c++17 -arch=sm_80 scripts/barrier_bench.cu -o barrier_bench && ./barrier_bench
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>

namespace cg = cooperative_groups;

__device__ __forceinline__ unsigned load_acquire(const unsigned* a) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
    return v;
}
__device__ __forceinline__ unsigned load_relaxed(const unsigned* a) {
    unsigned v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
    return v;
}
__device__ __forceinline__ void add_release(unsigned* a) {
    asm volatile("red.release.gpu.global.add.u32 [%0], 1;" : : "l"(a) : "memory");
}
__device__ __forceinline__ unsigned add_acq_rel(unsigned* a) {
    unsigned v;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(v) : "l"(a) : "memory");
    return v;
}
__device__ __forceinline__ void store_release(unsigned* a, unsigned v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" : : "l"(a), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned long long now_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    return t;
}

enum Variant { ACQUIRE, RELAXED_FENCE, SLEEP, FLAG, GRID_SYNC, NVARIANTS };
const char* NAMES[] = {"acquire spin (current)", "relaxed spin + fence", "acquire spin + nanosleep(32)",
                       "last arriver sets a flag", "cg grid.sync"};

template <int V>
__global__ void __launch_bounds__(320, 1) bench(unsigned* c, int jobs, int spin, int iters, unsigned long long* out) {
    if (blockIdx.x >= jobs) {  // the other CTAs wait on c[spin], as the network CTAs wait for the stage spectra
        if (threadIdx.x == 0) while (load_acquire(c + spin) == 0) {}
        __syncthreads();
        return;
    }
    unsigned long long start = 0;
    for (int it = 0; it < iters + 100; ++it) {
        if (it == 100) start = now_ns();
        if constexpr (V == GRID_SYNC) {
            cg::this_grid().sync();
        } else {
            __syncthreads();
            if (threadIdx.x == 0) {
                const unsigned target = unsigned(it + 1) * jobs;
                if constexpr (V == FLAG) {
                    if (add_acq_rel(c) == target - 1) store_release(c + 32, it + 1);
                    else while (load_acquire(c + 32) < unsigned(it + 1)) {}
                } else {
                    add_release(c);
                    if constexpr (V == RELAXED_FENCE) {
                        while (load_relaxed(c) < target) {}
                        asm volatile("fence.acq_rel.gpu;" : : : "memory");
                    } else if constexpr (V == SLEEP) {
                        while (load_acquire(c) < target) __nanosleep(32);
                    } else {
                        while (load_acquire(c) < target) {}
                    }
                }
            }
            __syncthreads();
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *out = now_ns() - start;
        if (spin) store_release(c + spin, 1);
    }
}

// Dependent L2 round trips of one thread.
__global__ void round_trip(unsigned* c, int n, unsigned long long* out) {
    unsigned v = 0;
    unsigned long long t = now_ns();
    for (int i = 0; i < n; ++i) v = load_acquire(c + 96 + (v & 1));
    out[0] = now_ns() - t;
    t = now_ns();
    for (int i = 0; i < n; ++i) v = load_relaxed(c + 96 + (v & 1));
    out[1] = now_ns() - t;
    t = now_ns();
    for (int i = 0; i < n; ++i) v = add_acq_rel(c + 96 + (v & 1) * 2) & 0;
    out[2] = now_ns() - t;
}

constexpr int SMEM = 90 * 1024;  // one CTA per SM on Ada (100 KB) and A100 (164 KB), as in the rollout kernel
using Kernel = void (*)(unsigned*, int, int, int, unsigned long long*);
const Kernel KERNELS[] = {bench<ACQUIRE>, bench<RELAXED_FENCE>, bench<SLEEP>, bench<FLAG>, bench<GRID_SYNC>};

int main() {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    std::printf("%s: %d SMs, %.2f GHz\n", prop.name, prop.multiProcessorCount, prop.clockRate / 1e6);
    unsigned* c;
    unsigned long long* out;
    cudaMalloc(&c, 1024);
    cudaMalloc(&out, 64);
    unsigned long long host[3];
    cudaMemset(c, 0, 1024);
    constexpr int N = 4000;
    round_trip<<<1, 1>>>(c, N, out);
    cudaMemcpy(host, out, sizeof(host), cudaMemcpyDeviceToHost);
    std::printf("dependent round trip: ld.acquire %.0f ns, ld.relaxed %.0f ns, atom.acq_rel %.0f ns\n",
                double(host[0]) / N, double(host[1]) / N, double(host[2]) / N);
    for (Kernel k : KERNELS) cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    constexpr int ITERS = 20000, GRID = 98;
    std::printf("%-30s %5s %-26s %9s\n", "variant", "jobs", "other CTAs", "ns/barrier");
    for (int v = 0; v < NVARIANTS; ++v)
        for (int jobs : {32, 64, 98})
            for (int spin : {0, 2, 64}) {
                if ((jobs == GRID || v == GRID_SYNC) && spin) continue;
                int iters = ITERS;
                void* args[] = {&c, &jobs, &spin, &iters, &out};
                double best[3];
                for (double& b : best) {
                    cudaMemset(c, 0, 1024);
                    cudaError_t e = cudaLaunchCooperativeKernel(reinterpret_cast<void*>(KERNELS[v]),
                                                                dim3(spin ? GRID : jobs), dim3(320), args, SMEM);
                    if (e == cudaSuccess) e = cudaDeviceSynchronize();
                    if (e != cudaSuccess) { std::printf("%s\n", cudaGetErrorString(e)); return 1; }
                    unsigned long long ns;
                    cudaMemcpy(&ns, out, sizeof(ns), cudaMemcpyDeviceToHost);
                    b = double(ns) / ITERS;
                }
                std::sort(best, best + 3);
                std::printf("%-30s %5d %-26s %9.0f\n", NAMES[v], jobs,
                            spin == 0 ? "none" : spin == 2 ? "spin on the same line" : "spin on another line", best[1]);
            }
    return 0;
}
