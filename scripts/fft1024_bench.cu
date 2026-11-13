// Time of the hero network's fft1024 (scripts/classical_optimized.cu) alone, one CTA of 320 threads, to separate the
// transform's own cost from the surrounding phases, and its largest error against a double-precision DFT.
// -DDNO_RADIX4_FFT selects the radix-4 Stockham variant (the kernel's sm_80 path), -DDNO_SPLIT16_FFT the lane-pair
// radix-16 passes.
//   nvcc -O3 -std=c++17 -arch=sm_80 scripts/fft1024_bench.cu -o fft1024_bench && ./fft1024_bench
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>

constexpr int NPTS = 1024, THREADS = 320;
__device__ __forceinline__ float2 fadd2(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }
__device__ __forceinline__ float2 fsub2(float2 a, float2 b) { return make_float2(a.x - b.x, a.y - b.y); }
__device__ __forceinline__ float2 fmul2(float2 a, float2 b) {
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
__device__ __forceinline__ float2 fscale(float2 a, float s) { return make_float2(__fmul_rn(a.x, s), __fmul_rn(a.y, s)); }

// Sum of z over the 32 lanes, scattered: lane L ends with element L in z[0].
template <int W>
__device__ __forceinline__ void reduce_scatter(float (&z)[32], int lane) {
    const bool upper = lane & W;
#pragma unroll
    for (int i = 0; i < W; ++i) {
        const float send = upper ? z[i] : z[i + W], keep = upper ? z[i + W] : z[i];
        z[i] = keep + __shfl_xor_sync(0xffffffffu, send, W);
    }
    if constexpr (W > 1) reduce_scatter<W / 2>(z, lane);
}

// In-place X_r = sum_a x_a e^{-+2 pi i a r / 4} (+ when INV).
template <bool INV>
__device__ __forceinline__ void dft4(float2& x0, float2& x1, float2& x2, float2& x3) {
    const float2 s02 = fadd2(x0, x2), d02 = fsub2(x0, x2), s13 = fadd2(x1, x3), d13 = fsub2(x1, x3);
    const float2 jd13 = INV ? make_float2(-d13.y, d13.x) : make_float2(d13.y, -d13.x);
    x0 = fadd2(s02, s13);
    x2 = fsub2(s02, s13);
    x1 = fadd2(d02, jd13);
    x3 = fsub2(d02, jd13);
}

__device__ __forceinline__ float2 twiddle_f(float2 w, bool inverse) { return inverse ? make_float2(w.x, -w.y) : w; }

// In-register 16-point DFT as 4 x 4 (tw: exp(-2 pi i m / 1024)); Y(r0 + 4 r1) lands in c[r1 + 4 r0].
template <bool INV>
__device__ __forceinline__ void dft16(float2 (&c)[16], const float2* tw) {
#pragma unroll
    for (int a0 = 0; a0 < 4; ++a0) dft4<INV>(c[a0], c[4 + a0], c[8 + a0], c[12 + a0]);
#pragma unroll
    for (int a0 = 1; a0 < 4; ++a0)
#pragma unroll
        for (int r0 = 1; r0 < 4; ++r0) c[a0 + 4 * r0] = fmul2(c[a0 + 4 * r0], twiddle_f(tw[64 * a0 * r0], INV));
#pragma unroll
    for (int r0 = 0; r0 < 4; ++r0) dft4<INV>(c[4 * r0], c[4 * r0 + 1], c[4 * r0 + 2], c[4 * r0 + 3]);
}

__device__ __forceinline__ int fft_pad(int j) { return j + (j >> 4); }

// One 1024-point complex FFT by the CTA (unnormalized), Stockham radix 16, 16 (64 threads, in registers) and 4
// (256 threads); the intermediate layouts are padded by one element per 16 so the strided stores are bank-conflict
// free. src and dst hold NPTS + FFT_PAD elements; input and output are in natural order. Returns dst.
#ifdef DNO_SPLIT16_FFT
// One radix-16 pass of 64 DFTs on 128 threads: lanes 2i and 2i + 1 each take two of DFT i's four columns
// (a0 = 2h, 2h + 1), exchange once, and each finish two of its four rows (r0 = 2h, 2h + 1). SECOND selects the
// second pass (padded input with the tw2 twiddles, interleaved output) over the first (natural input).
template <bool INV, bool SECOND>
__device__ __forceinline__ void radix16_pair(const float2* in, float2* out, const float2* tw, const float2 (*tw2)[16]) {
    const int h = threadIdx.x & 1, i = threadIdx.x >> 1, k = i & 15;
    float2 col[2][4];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int a0 = 2 * h + j;
#pragma unroll
        for (int a1 = 0; a1 < 4; ++a1) {
            const int a = a0 + 4 * a1;
            col[j][a1] = SECOND ? in[fft_pad(i + 64 * a)] : in[i + 64 * a];
            if (SECOND && a > 0) col[j][a1] = fmul2(col[j][a1], twiddle_f(tw2[a][k], INV));
        }
        dft4<INV>(col[j][0], col[j][1], col[j][2], col[j][3]);
#pragma unroll
        for (int r0 = 1; r0 < 4; ++r0) col[j][r0] = fmul2(col[j][r0], twiddle_f(tw[64 * a0 * r0], INV));
    }
    float2 row[2][4];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const float2 own = h ? col[j][2 + kk] : col[j][kk], send = h ? col[j][kk] : col[j][2 + kk];
            const float2 got = make_float2(__shfl_xor_sync(0xffffffffu, send.x, 1), __shfl_xor_sync(0xffffffffu, send.y, 1));
            row[kk][j] = h ? got : own;
            row[kk][2 + j] = h ? own : got;
        }
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
        dft4<INV>(row[kk][0], row[kk][1], row[kk][2], row[kk][3]);
        const int r0 = 2 * h + kk;
#pragma unroll
        for (int r1 = 0; r1 < 4; ++r1) {
            const int r = r0 + 4 * r1;
            out[fft_pad(SECOND ? 16 * (i - k) + k + 16 * r : 16 * i + r)] = row[kk][r1];
        }
    }
}

template <bool INV>
__device__ __forceinline__ float2* fft1024(float2* src, float2* dst, const float2* tw, const float2 (*tw2)[16]) {
    const int i = threadIdx.x;
    if (i < 128) radix16_pair<INV, false>(src, dst, tw, tw2);
    __syncthreads();
    if (i < 128) radix16_pair<INV, true>(dst, src, tw, tw2);
    __syncthreads();
    if (i < NPTS / 4) {
        float2 u0 = src[fft_pad(i)], u1 = src[fft_pad(i + 256)], u2 = src[fft_pad(i + 512)], u3 = src[fft_pad(i + 768)];
        u1 = fmul2(u1, twiddle_f(tw[i], INV));
        u2 = fmul2(u2, twiddle_f(tw[2 * i], INV));
        u3 = fmul2(u3, twiddle_f(tw[3 * i], INV));
        dft4<INV>(u0, u1, u2, u3);
        dst[i] = u0;
        dst[i + 256] = u1;
        dst[i + 512] = u2;
        dst[i + 768] = u3;
    }
    __syncthreads();
    return dst;
}
#elif defined(DNO_RADIX4_FFT)
template <bool INV>
__device__ __forceinline__ float2* fft1024(float2* src, float2* dst, const float2* tw, const float2 (*)[16]) {
    int p = 1;
#pragma unroll
    for (int stage = 0; stage < 5; ++stage) {
        const int step = NPTS / (4 * p);
        for (int i = threadIdx.x; i < NPTS / 4; i += blockDim.x) {
            const int k = i & (p - 1);
            float2 u0 = src[i], u1 = src[i + 256], u2 = src[i + 512], u3 = src[i + 768];
            if (p > 1) {
                u1 = fmul2(u1, twiddle_f(tw[k * step], INV));
                u2 = fmul2(u2, twiddle_f(tw[2 * k * step], INV));
                u3 = fmul2(u3, twiddle_f(tw[(3 * k * step) & (NPTS - 1)], INV));
            }
            dft4<INV>(u0, u1, u2, u3);
            const int j = (i - k) * 4 + k;
            dst[j] = u0;
            dst[j + p] = u1;
            dst[j + 2 * p] = u2;
            dst[j + 3 * p] = u3;
        }
        __syncthreads();
        float2* t = src; src = dst; dst = t;
        p *= 4;
    }
    return src;
}
#else
template <bool INV>
__device__ __forceinline__ float2* fft1024(float2* src, float2* dst, const float2* tw, const float2 (*tw2)[16]) {
    const int i = threadIdx.x;
    if (i < 64) {
        float2 c[16];
#pragma unroll
        for (int r = 0; r < 16; ++r) c[r] = src[i + 64 * r];
        dft16<INV>(c, tw);
#pragma unroll
        for (int r = 0; r < 16; ++r) dst[fft_pad(16 * i + r)] = c[(r >> 2) + 4 * (r & 3)];
    }
    __syncthreads();
    if (i < 64) {
        const int k = i & 15;
        float2 c[16];
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            c[r] = dst[fft_pad(i + 64 * r)];
            if (r > 0) c[r] = fmul2(c[r], twiddle_f(tw2[r][k], INV));
        }
        dft16<INV>(c, tw);
#pragma unroll
        for (int r = 0; r < 16; ++r) src[fft_pad(16 * (i - k) + k + 16 * r)] = c[(r >> 2) + 4 * (r & 3)];
    }
    __syncthreads();
    if (i < NPTS / 4) {
        float2 u0 = src[fft_pad(i)], u1 = src[fft_pad(i + 256)], u2 = src[fft_pad(i + 512)], u3 = src[fft_pad(i + 768)];
        u1 = fmul2(u1, twiddle_f(tw[i], INV));
        u2 = fmul2(u2, twiddle_f(tw[2 * i], INV));
        u3 = fmul2(u3, twiddle_f(tw[3 * i], INV));
        dft4<INV>(u0, u1, u2, u3);
        dst[i] = u0;
        dst[i + 256] = u1;
        dst[i + 512] = u2;
        dst[i + 768] = u3;
    }
    __syncthreads();
    return dst;
}
#endif


__device__ void setup(float2* tw, float2 (*tw2)[16]) {
    for (int m = threadIdx.x; m < NPTS; m += blockDim.x) {
        float s, c;
        sincospif(-2.0f * m / NPTS, &s, &c);
        tw[m] = make_float2(c, s);
    }
    for (int m = threadIdx.x; m < 256; m += blockDim.x) {
        float s, c;
        sincospif(-2.0f * float(4 * (m / 16) * (m % 16)) / NPTS, &s, &c);
        tw2[m / 16][m % 16] = make_float2(c, s);
    }
}

__global__ void __launch_bounds__(THREADS, 1) once(const float2* x, float2* forward, float2* inverse) {
    __shared__ float2 tw[NPTS], a[NPTS + NPTS / 16], b[NPTS + NPTS / 16], tw2[16][16];
    setup(tw, tw2);
    for (int m = threadIdx.x; m < NPTS; m += blockDim.x) a[m] = x[m];
    __syncthreads();
    float2* z = fft1024<false>(a, b, tw, tw2);
    for (int m = threadIdx.x; m < NPTS; m += blockDim.x) forward[m] = z[m];
    __syncthreads();
    for (int m = threadIdx.x; m < NPTS; m += blockDim.x) a[m] = x[m];
    __syncthreads();
    z = fft1024<true>(a, b, tw, tw2);
    for (int m = threadIdx.x; m < NPTS; m += blockDim.x) inverse[m] = z[m];
}

__global__ void __launch_bounds__(THREADS, 1) bench(int count, float* check, unsigned long long* out) {
    __shared__ float2 tw[NPTS], a[NPTS + NPTS / 16], b[NPTS + NPTS / 16], tw2[16][16];
    setup(tw, tw2);
    for (int m = threadIdx.x; m < NPTS; m += blockDim.x) a[m] = make_float2(m % 7, m % 3);
    __syncthreads();
    unsigned long long t0, c0 = clock64();
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t0));
    float2 *x = a, *y = b;
    for (int n = 0; n < count; ++n) {
        float2* z = n % 2 ? fft1024<true>(x, y, tw, tw2) : fft1024<false>(x, y, tw, tw2);
        y = z == x ? y : x;
        x = z;
        for (int m = threadIdx.x; m < NPTS; m += blockDim.x) x[m] = make_float2(x[m].x * (1.0f / 32), x[m].y * (1.0f / 32));
        __syncthreads();
    }
    unsigned long long t1, c1 = clock64();
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t1));
    if (threadIdx.x == 0) { out[0] = t1 - t0; out[1] = c1 - c0; *check = x[3].x; }
}

int main() {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    std::vector<float2> x(NPTS), forward(NPTS), inverse(NPTS);
    for (int m = 0; m < NPTS; ++m) x[m] = make_float2(std::sin(0.37 * m * m + 1.0), std::cos(0.11 * m * m * m + 2.0));
    float2 *dx, *df, *di;
    cudaMalloc(&dx, NPTS * 8);
    cudaMalloc(&df, NPTS * 8);
    cudaMalloc(&di, NPTS * 8);
    cudaMemcpy(dx, x.data(), NPTS * 8, cudaMemcpyHostToDevice);
    once<<<1, THREADS>>>(dx, df, di);
    cudaMemcpy(forward.data(), df, NPTS * 8, cudaMemcpyDeviceToHost);
    cudaMemcpy(inverse.data(), di, NPTS * 8, cudaMemcpyDeviceToHost);
    double worst = 0.0, scale = 0.0;
    for (int k = 0; k < NPTS; ++k)
        for (int sign : {-1, 1}) {
            double re = 0.0, im = 0.0;
            for (int m = 0; m < NPTS; ++m) {
                const double angle = sign * 2.0 * M_PI * double((long(k) * m) % NPTS) / NPTS;
                re += x[m].x * std::cos(angle) - x[m].y * std::sin(angle);
                im += x[m].x * std::sin(angle) + x[m].y * std::cos(angle);
            }
            const float2 got = sign < 0 ? forward[k] : inverse[k];
            worst = std::fmax(worst, std::hypot(got.x - re, got.y - im));
            scale = std::fmax(scale, std::hypot(re, im));
        }
    float* check;
    unsigned long long* out;
    cudaMalloc(&check, 4);
    cudaMalloc(&out, 16);
    const int count = 4000;
    bench<<<1, THREADS>>>(count, check, out);
    bench<<<1, THREADS>>>(count, check, out);
    unsigned long long host[2];
    cudaError_t e = cudaMemcpy(host, out, 16, cudaMemcpyDeviceToHost);
    std::printf("%s %s: %.0f ns, %.0f cycles per fft1024 (with a scaling pass); max error / max |X| %.1e %s\n", prop.name,
#if defined(DNO_SPLIT16_FFT)
                "split radix-16",
#elif defined(DNO_RADIX4_FFT)
                "radix-4",
#else
                "radix-16",
#endif
                double(host[0]) / count, double(host[1]) / count, worst / scale, e == cudaSuccess ? "" : cudaGetErrorString(e));
    return 0;
}
