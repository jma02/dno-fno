// Optimized FP64 classical CS-DNO rollout: the whole batch-one GL2 integrating-factor trajectory
// (scripts/benchmark_surrogate_rhs.rollout_if_trial with carry_spectral, local_if, four GL2 iterations,
// interleaved pad-1 M1-M6 recurrence and the 2N Bernoulli term) in one cooperative launch.
//
// 32 CTAs: CTA (stage s, pair p) owns the spectral residues {p, 32-p} mod 32 (p = 0 owns {0, 16}), i.e. the
// half-spectrum modes m <= 512 with m = +-p mod 32, of stage s. Every FFT is a four-step transform whose first
// pass reads residue classes mod 32 and whose second pass writes residue classes, so pointwise work after a
// second pass and the next first pass stay inside one CTA; one grid barrier separates the two passes.
// Physical fields therefore never leave the CTA that produced them. Two real fields share one complex FFT.
//
// hero_optimized_rollout adds a learned CS-DNO correction (width 128 or 160, 8 context channels, 7 ordinary
// blocks and 1 nested block of 4 branches). The solver publishes the rotated stage spectra, then computes M1
// while the network CTAs evaluate the trunk, filters and branch FFTs. The solver adds the filtered spectra
// in branch order before its Bernoulli transform. The feature and context projections use 3xTF32.
// The mix and head retain activation rounding residuals to avoid seeding spurious Stokes sidebands.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include "xla/ffi/api/ffi.h"
#ifdef DNO_CLUSTER
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#endif

namespace ffi = xla::ffi;

namespace {

#ifdef DNO_PHASE_TIMING
// Per-slot nanoseconds of solver CTA 0 (MARK) and the first network CTA (NMARK), accumulated in shared memory by
// thread 0 so that marking adds no global round trips, and flushed once at the end.
__device__ unsigned long long phase_ns[24];
__shared__ unsigned long long phase_local[24];
__device__ __forceinline__ unsigned long long now_ns() {
    unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t;
}
#define MARK_START() unsigned long long mark_ = now_ns(); if (threadIdx.x == 0) for (int i_ = 0; i_ < 24; ++i_) phase_local[i_] = 0
#define MARK(slot) do { if (blockIdx.x == 0 && threadIdx.x == 0) { unsigned long long t_ = now_ns(); phase_local[slot] += t_ - mark_; mark_ = t_; } } while (0)
#define NMARK(slot) do { if (blockIdx.x == JOBS && threadIdx.x == 0) { unsigned long long t_ = now_ns(); phase_local[slot] += t_ - mark_; mark_ = t_; } } while (0)
#define MARK_FLUSH() do { if ((blockIdx.x == 0 || blockIdx.x == JOBS) && threadIdx.x == 0) for (int i_ = 0; i_ < 24; ++i_) phase_ns[i_] += phase_local[i_]; } while (0)
#else
#define MARK_START() do {} while (0)
#define MARK(slot) do {} while (0)
#define NMARK(slot) do {} while (0)
#define MARK_FLUSH() do {} while (0)
#endif

template <int WIDTH>
constexpr int NET_THREADS = 2 * WIDTH;
constexpr int JOBS = 32;
// Hero network shapes; the trunk width WIDTH (128 or 160 channels) is a template parameter of the network.
constexpr int NPTS = 1024, NCTX = 8, NNEST = 4, NORD = 28, NBR = NORD + NNEST, NFEAT = 7;
constexpr int NSURF = 4;  // surface operators of eta among the features
constexpr int NESTED_CTAS = 2 * (NNEST / 2);        // one per stage and nested-branch pair
// The network (or, for M >= 2, the helper CTAs' G_2 + ... + G_M) evaluates sweeps 0-3 of each step; sweep 0 waits
// for its own correction and sweep n >= 1 uses sweep n - 1's, so the correction runs behind the solver. R and bs
// alternate between two buffers.
constexpr int NH = 513;       // half-spectrum modes of the 1024-point grid
constexpr int MAXH = 32;      // owned half modes per CTA; the Nyquist mode 512 is identically zero and unowned
constexpr int BRANCH_SLOTS = NORD / 2 + NNEST;
constexpr int MAXORDER = 6;
constexpr int MAXSLOTS = 2 * MAXORDER + 1;
constexpr int MAXPROD = 8;
constexpr int MAXSYM = 27;
constexpr int SCHED_STRIDE = 3 + 2 * MAXPROD;
constexpr int SCHED_SIZE = 1 + MAXORDER * SCHED_STRIDE;
constexpr int BUF = 512;      // complex entries per FFT work buffer
constexpr int YSTAGE = 4096;  // complex entries per stage and parity in the global transpose buffer

struct Params {
    const double2* raw;      // [2][513] carry spectra (unsymmetrized positive half)
    const double2* sym;      // [2][513] Hermitian-projected carry spectra
    const double* cosv;      // [I][3][513]
    const double* sinv;      // [I][3][513] sin(omega tau) / omega
    const double* dts;       // [I]
    const double* g0;        // [513]
    const double* kk;        // [513]
    const double* mask;      // [513] RHS / step low-pass mask
    const double2* symbols;  // [S][513]
    const int* sched;        // SCHED_SIZE
    const double* weights;   // GL2 a11 a12 a21 a22
    double2* frames;         // [I][2][513]
    double2* Y;              // [2 parity][2 stage][YSTAGE]
    double2* YB;             // [2 stage][2048]
    double2* X;              // [2 stage][513]
    unsigned* counter;       // [0] solver barrier, [1] network barrier, [2] stage spectra ready, [4] helper barrier,
                             // [3,7] correction ready by parity (helpers use 3), [5] hin ready, [6] wf ready
    double2* Yh;             // helpers' transpose buffer, as Y
    double2* hc;             // [2 parity][2 stage][513] helpers' G_2 + ... + G_M
    int intervals, substeps;
    // Hero network (nnet = 0 for the classical solver).
    int nnet;
    const float2* ops;       // [NSURF][513] surface operators
    const float* filters;    // [NBR][513] outer branch filters
    const float* inner;      // [NNEST][513] nested inner filters
    const float* ctxsym;     // [513][NCTX] real context multiplier
    const float* wproj;      // [NFEAT][WIDTH]
    const float* wcin;       // [WIDTH][NCTX]
    const float* wexp;       // [NCTX][WIDTH]
    const uint4* mix16;      // pack_tail_weights fragments of the WIDTH x WIDTH mix
    const uint4* head16;     // and of the WIDTH x 28 head
    const float* consts;     // eta/xi multipliers, 7 feature reciprocals, nested reciprocal, 4 gammas,
                             // mix/head scales, correction scale
    double2* R;              // [2 stage][2 field][513]
    float* fld;              // [2][NORD][NPTS] ordinary filtered xi branches
    float* hin;              // [2][NCTX][NPTS] context FFT inputs
    float* ctxout;           // [2][NCTX][NPTS] filtered context (unnormalized)
    float* wf;               // [2][NORD][NPTS] weighted branch fields
    float2* bs;              // [parity][solver CTA][ordinary pairs then individual nested branches][local mode]
};

template <int WIDTH>
struct NetShared {
    float2 tw[NPTS];         // exp(-2 pi i m / 1024)
    float2 bufA[NPTS + NPTS / 16], bufB[NPTS + NPTS / 16];  // padded for the intermediate FFT layouts
    float2 tw2[16][16];      // exp(-2 pi i 4 r k / 1024), the second radix-16 pass twiddles
    float2 wbr[16][64];             // exp(+2 pi i b (x0 + r) / 1024) for this CTA's x0 = 16 q, [r][b]
    union {
        float2 eta_hat[2][NPTS / 2 + 1];  // stage-packed eta spectrum during N1
        __half low[2][16][WIDTH + 8];     // mix, then head activation residuals during N4
    };
    float2 ops[NSURF][NPTS / 2 + 1];  // surface operator symbols, modes 0..512 (real at 0, zero at 512)
    float part[10][4][32];          // per-warp partials: feature transform ([w][0]), context projection
    float feat[2][1 + NSURF][16];   // [stage][eta, surface operators][point]
    union {
        uint32_t h2[2][16][WIDTH + 4];    // [stage][point][channel] FP32 h1 for the context projection
        __half head_a[2][16][WIDTH + 8];  // N4 head operands; N2 is finished with h2
    };
    __half a16[2][16][WIDTH + 8];   // [stage][point][kslot(channel)] FP16 A operands of the mix
    float consts[32];
};

struct Shared {
    double2 tw[2048];        // exp(-2 pi i m / 2048)
    double2 bufA[BUF], bufB[BUF];
    double phys[MAXSLOTS][64];
    double2 v0[2][MAXH], v0e[2][MAXH], cand[2][MAXH];
    double2 reta[MAXH], rxi[MAXH], gsum[MAXH], etat[MAXH], gm[MAXH];
    double2 prodh[MAXPROD][MAXH];
    double2 f[2][2][MAXH];   // [stage][eta, xi]
    double2 symv[MAXSYM][MAXH];
    double cosv[3][MAXH], sinv[3][MAXH], g0v[MAXH], kv[MAXH], mk[MAXH];
    int modes[MAXH];
    short lidx[NH];
    int sched[SCHED_SIZE];
    int nh, s, p, r2[2], r4[4];
#ifdef DNO_CLUSTER
    // Receive buffers of the stage-local transposes, alternating by barrier: first passes store straight into the CTA
    // that owns the column's residue, whose second pass then transforms in place.
    double2 xin[2][256];
#endif
};

__device__ __forceinline__ double2 cadd(double2 a, double2 b) { return make_double2(a.x + b.x, a.y + b.y); }
__device__ __forceinline__ double2 csub(double2 a, double2 b) { return make_double2(a.x - b.x, a.y - b.y); }
__device__ __forceinline__ double2 cmul(double2 a, double2 b) {
    return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
__device__ __forceinline__ double2 rmul(double a, double2 b) { return make_double2(a * b.x, a * b.y); }
__device__ __forceinline__ double2 conjg(double2 a) { return make_double2(a.x, -a.y); }
__device__ __forceinline__ double2 times_ik(double k, double2 a) {
    return make_double2(0.0 * a.x - k * a.y, 0.0 * a.y + k * a.x);
}
__device__ __forceinline__ double2 twiddle(const Shared& sm, int m, bool inverse) {
    double2 w = sm.tw[m & 2047];
    return inverse ? conjg(w) : w;
}

__device__ __forceinline__ unsigned load_acquire(const unsigned* address) {
    unsigned value;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
    return value;
}

// Release-add after the CTA barrier publishes the whole CTA's writes; the acquire spin before the next CTA barrier
// makes every other CTA's published writes visible to all threads.
__device__ __forceinline__ void add_release(unsigned* address) {
    asm volatile("red.release.gpu.global.add.u32 [%0], 1;" : : "l"(address) : "memory");
}

__device__ __forceinline__ void grid_barrier(unsigned* counter, unsigned& phase, unsigned jobs = JOBS) {
    __syncthreads();
    if (threadIdx.x == 0) {
        add_release(counter);
        unsigned target = (phase + 1) * jobs;
        while (load_acquire(counter) < target) {}
    }
    __syncthreads();
    ++phase;
}

#ifdef DNO_CLUSTER
// DNO_CLUSTER (H100): each stage's 16 solver CTAs form one thread-block cluster, with cluster rank p. A first pass
// stores its value for second-pass column k2 into the receive buffer y of the CTA owning residue k2 mod 32, in the
// order that CTA's second pass reads: slot (c + k2 / 32) * 2 + ki, then the writer's residue r.
__device__ __forceinline__ void put(double2* y, int c, int r, int k2, double2 value) {
    int rho = k2 & 31, ki = rho >> 4;
    cg::this_cluster().map_shared_rank(y, (ki ? -rho : rho) & 15)[((c + (k2 >> 5)) * 2 + ki) * 32 + r] = value;
}
#endif

// Batched natural-order Stockham FFT of `count` contiguous length-L items; returns the buffer holding the result.
template <int L>
__device__ double2* fft_items(double2* src, double2* dst, int count, bool inverse, const Shared& sm) {
    int p = 1;
#pragma unroll
    for (int stage = 0; stage < (L == 64 ? 3 : 2); ++stage) {
        constexpr int T = L / 4;
        int step = 2048 / (4 * p);
        for (int idx = threadIdx.x; idx < count * T; idx += blockDim.x) {
            int item = idx / T, i = idx % T, k = i & (p - 1);
            const double2* x = src + item * L;
            double2 u0 = x[i], u1 = x[i + T], u2 = x[i + 2 * T], u3 = x[i + 3 * T];
            if (p > 1) {
                u1 = cmul(u1, twiddle(sm, k * step, inverse));
                u2 = cmul(u2, twiddle(sm, 2 * k * step, inverse));
                u3 = cmul(u3, twiddle(sm, 3 * k * step, inverse));
            }
            double2 a0 = cadd(u0, u2), a1 = csub(u0, u2), a2 = cadd(u1, u3), a3 = csub(u1, u3);
            double2 ja3 = inverse ? make_double2(-a3.y, a3.x) : make_double2(a3.y, -a3.x);
            double2* y = dst + item * L;
            int j = (i - k) * 4 + k;
            y[j] = cadd(a0, a2);
            y[j + p] = cadd(a1, ja3);
            y[j + 2 * p] = csub(a0, a2);
            y[j + 3 * p] = csub(a1, ja3);
        }
        __syncthreads();
        double2* t = src; src = dst; dst = t;
        p *= 4;
    }
    if constexpr (L == 32) {
        constexpr int T = L / 2;
        int step = 2048 / (2 * p);
        for (int idx = threadIdx.x; idx < count * T; idx += blockDim.x) {
            int item = idx / T, i = idx % T, k = i & (p - 1);
            const double2* x = src + item * L;
            double2 u0 = x[i], u1 = cmul(x[i + T], twiddle(sm, k * step, inverse));
            double2* y = dst + item * L;
            int j = (i - k) * 2 + k;
            y[j] = cadd(u0, u1);
            y[j + p] = csub(u0, u1);
        }
        __syncthreads();
        src = dst;
    }
    return src;
}

// Value of the full N-point spectrum at index k from an owned Hermitian half spectrum (zero-padded for N = 2048).
__device__ __forceinline__ double2 full_value(const Shared& sm, const double2* half, int k, int n) {
    int m = k <= 512 ? k : n - k;
    if (m >= 512) return make_double2(0.0, 0.0);
    double2 v = half[sm.lidx[m]];
    if (m == 0) v.y = 0.0;
    return k <= 512 ? v : conjg(v);
}

// First inverse pass of nf real fields given as owned half spectra; Y[c][r][k2] = twiddled length-N/32 FFTs.
template <int N>
__device__ void inverse_pass1(Shared& sm, const double2* const* fields, int nf, double2* y) {
    constexpr int Q = N / 32;
    int items = 2 * ((nf + 1) / 2);
    for (int idx = threadIdx.x; idx < items * Q; idx += blockDim.x) {
        int item = idx / Q, n2 = idx % Q, c = item >> 1, k = sm.r2[item & 1] + 32 * n2;
        double2 a = full_value(sm, fields[2 * c], k, N);
        double2 b = 2 * c + 1 < nf ? full_value(sm, fields[2 * c + 1], k, N) : make_double2(0.0, 0.0);
        sm.bufA[idx] = make_double2(a.x - b.y, a.y + b.x);
    }
    __syncthreads();
    double2* out = fft_items<Q>(sm.bufA, sm.bufB, items, true, sm);
    for (int idx = threadIdx.x; idx < items * Q; idx += blockDim.x) {
        int item = idx / Q, k2 = idx % Q, c = item >> 1, r = sm.r2[item & 1];
#ifdef DNO_CLUSTER
        put(y, c, r, k2, cmul(out[idx], twiddle(sm, r * k2 * (2048 / N), true)));
#else
        __stcg(y + c * N + r * Q + k2, cmul(out[idx], twiddle(sm, r * k2 * (2048 / N), true)));
#endif
    }
    __syncthreads();
}

// Second inverse 1024 pass: physical values at n = r2[ki] + 32 k1 into the target slots.
__device__ void inverse_pass2_1024(Shared& sm, double2* y, const int* targets, int nf) {
    int items = 2 * ((nf + 1) / 2);
#ifdef DNO_CLUSTER
    double2* out = fft_items<32>(y, sm.bufB, items, true, sm);
#else
    for (int idx = threadIdx.x; idx < items * 32; idx += blockDim.x) {
        int item = idx / 32, r = idx % 32, c = item >> 1, k2 = sm.r2[item & 1];
        sm.bufA[idx] = __ldcg(y + c * 1024 + r * 32 + k2);
    }
    __syncthreads();
    double2* out = fft_items<32>(sm.bufA, sm.bufB, items, true, sm);
#endif
    for (int idx = threadIdx.x; idx < items * 32; idx += blockDim.x) {
        int item = idx / 32, k1 = idx % 32, c = item >> 1, ki = item & 1;
        double2 z = out[idx];
        sm.phys[targets[2 * c]][ki * 32 + k1] = z.x * (1.0 / 1024.0);
        if (2 * c + 1 < nf) sm.phys[targets[2 * c + 1]][ki * 32 + k1] = z.y * (1.0 / 1024.0);
    }
    __syncthreads();
}

// First forward 1024 pass of products of slot pairs.
__device__ void forward_pass1_1024(Shared& sm, const int* pairs, int np, double2* y) {
    int items = 2 * ((np + 1) / 2);
    for (int idx = threadIdx.x; idx < items * 32; idx += blockDim.x) {
        int item = idx / 32, n2 = idx % 32, c = item >> 1, point = (item & 1) * 32 + n2;
        double a = sm.phys[pairs[4 * c]][point] * sm.phys[pairs[4 * c + 1]][point];
        double b = 2 * c + 1 < np ? sm.phys[pairs[4 * c + 2]][point] * sm.phys[pairs[4 * c + 3]][point] : 0.0;
        sm.bufA[idx] = make_double2(a, b);
    }
    __syncthreads();
    double2* out = fft_items<32>(sm.bufA, sm.bufB, items, false, sm);
    for (int idx = threadIdx.x; idx < items * 32; idx += blockDim.x) {
        int item = idx / 32, k2 = idx % 32, c = item >> 1, r = sm.r2[item & 1];
#ifdef DNO_CLUSTER
        put(y, c, r, k2, cmul(out[idx], twiddle(sm, 2 * r * k2, false)));
#else
        __stcg(y + c * 1024 + r * 32 + k2, cmul(out[idx], twiddle(sm, 2 * r * k2, false)));
#endif
    }
    __syncthreads();
}

// Second forward 1024 pass; separates packed real pairs into owned half spectra prodh[0..np).
__device__ void forward_pass2_1024(Shared& sm, double2* y, int np) {
    int items = 2 * ((np + 1) / 2);
#ifdef DNO_CLUSTER
    double2* out = fft_items<32>(y, sm.bufB, items, false, sm);
#else
    for (int idx = threadIdx.x; idx < items * 32; idx += blockDim.x) {
        int item = idx / 32, r = idx % 32, c = item >> 1, k2 = sm.r2[item & 1];
        sm.bufA[idx] = __ldcg(y + c * 1024 + r * 32 + k2);
    }
    __syncthreads();
    double2* out = fft_items<32>(sm.bufA, sm.bufB, items, false, sm);
#endif
    for (int idx = threadIdx.x; idx < (items / 2) * sm.nh; idx += blockDim.x) {
        int c = idx / sm.nh, i = idx % sm.nh, m = sm.modes[i], neg = (1024 - m) & 1023;
        double2 zk = out[(2 * c + ((m & 31) == sm.r2[0] ? 0 : 1)) * 32 + (m >> 5)];
        double2 zn = out[(2 * c + ((neg & 31) == sm.r2[0] ? 0 : 1)) * 32 + (neg >> 5)];
        double2 a = make_double2(0.5 * (zk.x + zn.x), 0.5 * (zk.y - zn.y));
        double2 b = make_double2(0.5 * (zk.y + zn.y), -0.5 * (zk.x - zn.x));
        sm.prodh[2 * c][i] = a;
        if (2 * c + 1 < np) sm.prodh[2 * c + 1][i] = b;
    }
    __syncthreads();
}

__device__ __forceinline__ void signal_count(unsigned* counter) {
    __syncthreads();
    if (threadIdx.x == 0) add_release(counter);
}

__device__ __forceinline__ void wait_count(const unsigned* counter, unsigned target) {
    if (threadIdx.x == 0) {
        while (load_acquire(counter) < target) {}
    }
    __syncthreads();
}

// ---- Hero network (FP32) ----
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

#if __CUDA_ARCH__ == 800
// One 1024-point complex FFT by the CTA (unnormalized), five radix-4 Stockham passes on 256 threads. Alone it is
// slower than the radix-16 transform below, but on an A100 dropping the radix-16 passes'
// 16-element register arrays cuts the kernel's spills from 108 to 28 bytes, and the rollout is 0.5 us per
// right-hand side faster. Input and output are in natural order. Returns dst.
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
// One 1024-point complex FFT by the CTA (unnormalized), Stockham radix 16, 16 (64 threads, in registers) and 4
// (256 threads); the intermediate layouts are padded by one element per 16 so the strided stores are bank-conflict
// free. src and dst hold NPTS + FFT_PAD elements; input and output are in natural order. Returns dst.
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

// Real-pair separation of a forward transform Z = FFT(a + i b): A[k], B[k] for k <= 512.
__device__ __forceinline__ void separate(const float2* z, int k, float2& a, float2& b) {
    float2 zk = z[k], zn = z[(NPTS - k) & (NPTS - 1)];
    a = make_float2(0.5f * (zk.x + zn.x), 0.5f * (zk.y - zn.y));
    b = make_float2(0.5f * (zk.y + zn.y), -0.5f * (zk.x - zn.x));
}

// Invert the solver's ascending mode lists: each owner alternates residues p and 32-p (0 and 16 for owner 0).
__device__ __forceinline__ int branch_mode(int idx) {
    const int p = idx / MAXH, i = idx % MAXH;
    return (i / 2) * 32 + ((i & 1) ? (p ? 32 - p : 16) : p);
}

__device__ __forceinline__ float2* branch_slot(const Params& P, unsigned rhs, int owner, int slot) {
    return P.bs + (((rhs & 1) * JOBS + owner) * BRANCH_SLOTS + slot) * MAXH;
}

// XLA's Triton GEMMs round each operand with cvt.rna before the tensor-core MMA.
__device__ __forceinline__ uint32_t tf32(float x) {
    uint32_t y;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(y) : "f"(x));
    return y;
}

// Multiply both parts by the same packed weights and undo the power-of-two scale in FP32.
// Scaling keeps small residuals in range when stored in FP16.
__device__ __forceinline__ void split_activation(float value, __half& hi, __half& lo) {
    hi = __float2half_rn(__uint_as_float(tf32(value)));
    lo = __float2half_rn(0x1p12f * __fsub_rn(value, __half2float(hi)));
}

// FP16 inputs, FP32 accumulation.
__device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// The packed FP16 weights hold, per lane t of a k16 step, channels t, t+4, t+8, t+12 in the B fragment's k slots
// 2t, 2t+1, 2t+8, 2t+9; activations are stored in that slot order.
__device__ __forceinline__ int kslot(int c) { return (c & ~15) + (c & 8) + 2 * (c & 3) + ((c >> 2) & 1); }

__device__ __forceinline__ void mma_tf32(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// FP32-accurate products on TF32 tensor cores: x = hi + lo with both parts TF32, and
// d += a_lo b_hi + a_hi b_lo + a_hi b_hi (the dropped a_lo b_lo is ~2^-22 relative). Plain TF32 here let the
// rounding error reach the size of the model's own Tanaka error (experiments-2026-12-04.md, 22:32 and 23:04).
__device__ __forceinline__ uint32_t tf32_lo(float x, uint32_t hi) { return tf32(__fsub_rn(x, __uint_as_float(hi))); }

__device__ __forceinline__ void mma_tf32x3(float (&d)[4], const uint32_t (&ah)[4], const uint32_t (&al)[4],
                                           uint32_t bh0, uint32_t bh1, uint32_t bl0, uint32_t bl1) {
    mma_tf32(d, al, bh0, bh1);
    mma_tf32(d, ah, bl0, bl1);
    mma_tf32(d, ah, bh0, bh1);
}

// XLA's fast F32 tanh, as emitted inside its GELU fusions (scripts/dno_trunk_head.cu).
// The denominator lies in [0.0049, 1], where div.approx (n * rcp(d)) equals XLA's div.full bit for bit.
__device__ __forceinline__ float xla_tanh(float x) {
    float y;
    asm("{ .reg .f32 c, s, n, d; .reg .pred p0, p1;\n\t"
        "setp.ge.f32 p0, %1, 0f40FFF644;\n\t"
        "selp.f32 c, 0f40FFF644, %1, p0;\n\t"
        "setp.le.f32 p0, c, 0fC0FFF644;\n\t"
        "selp.f32 c, 0fC0FFF644, c, p0;\n\t"
        "abs.f32 s, %1;\n\t"
        "setp.lt.f32 p1, s, 0f39D1B717;\n\t"
        "mul.rn.f32 s, c, c;\n\t"
        "fma.rn.f32 n, s, 0fA59F25C0, 0f2A61337E;\n\t"
        "fma.rn.f32 n, s, n, 0fAEBD37FF;\n\t"
        "fma.rn.f32 n, s, n, 0f335C0041;\n\t"
        "fma.rn.f32 n, s, n, 0f3779434A;\n\t"
        "fma.rn.f32 n, s, n, 0f3A270DED;\n\t"
        "fma.rn.f32 n, s, n, 0f3BA059DC;\n\t"
        "mul.rn.f32 n, c, n;\n\t"
        "fma.rn.f32 d, s, 0f35A0D3D8, 0f38F895D6;\n\t"
        "fma.rn.f32 d, s, d, 0f3B14AA05;\n\t"
        "fma.rn.f32 d, s, d, 0f3BA059DD;\n\t"
        "div.approx.f32 n, n, d;\n\t"
        "selp.f32 %0, c, n, p1; }"
        : "=f"(y) : "f"(x));
    return y;
}

// jax.nn.gelu (tanh approximation) in XLA's operation order.
__device__ __forceinline__ float xla_gelu(float x) {
    float z = __fmul_rn(x, x);
    z = __fmul_rn(x, z);
    z = __fmul_rn(z, __uint_as_float(0x3D372713u));
    z = __fadd_rn(x, z);
    z = __fmul_rn(z, __uint_as_float(0x3F4C422Au));
    float t = __fadd_rn(xla_tanh(z), 1.0f);
    t = __fmul_rn(t, 0.5f);
    return __fmul_rn(x, t);
}

__device__ __forceinline__ float xla_gelu_lift(float x) {
    float g = xla_gelu(x);
    return __fmul_rn(g, xla_tanh(g));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&a)[4], const uint32_t* address) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(address))));
}

// TF32 hi and lo A fragments of the scaled surface features of 16 points of a stage: rows g, g+8; columns t, t+4.
template <class Net>
__device__ __forceinline__ void feature_fragment(const Params& P, const Net& sn, int s, int x0,
                                                 uint32_t (&a)[4], uint32_t (&al)[4]) {
    const int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    for (int i = 0; i < 4; ++i) {
        const int x = x0 + g + 8 * (i % 2), k = t + 4 * (i / 2);
        float value = 0.0f;
        if (k < NFEAT) {
            if (k < 3) {
                const float e = sn.feat[s][0][x - x0];
                const float square = __fmul_rn(e, e);
                value = k == 0 ? e : k == 1 ? square : __fmul_rn(square, e);
            } else {
                value = sn.feat[s][k - 2][x - x0];
            }
            value = __fmul_rn(value, sn.consts[2 + k]);
        }
        a[i] = tf32(value);
        al[i] = tf32_lo(value, a[i]);
    }
}

// Two real rows as one complex row, all L2 loads of a thread issued before any shared store.
template <int THREADS>
__device__ __forceinline__ void load_rows(float2* dst, const float* a, const float* b) {
    constexpr int ITER = (NPTS + THREADS - 1) / THREADS;
    float2 v[ITER];
#pragma unroll
    for (int i = 0; i < ITER; ++i) {
        const int x = threadIdx.x + i * THREADS;
        if (x < NPTS) v[i] = make_float2(__ldcg(a + x), __ldcg(b + x));
    }
#pragma unroll
    for (int i = 0; i < ITER; ++i) {
        const int x = threadIdx.x + i * THREADS;
        if (x < NPTS) dst[x] = v[i];
    }
}

template <int WIDTH>
__device__ void network(const Params& P, NetShared<WIDTH>& sn) {
    constexpr int THREADS = NET_THREADS<WIDTH>;
    const int tid = threadIdx.x, q = blockIdx.x - JOBS, warp = tid / 32, lane = tid % 32, gi = lane / 4, t = lane % 4;
    const int lr = lane % 8 + 8 * (lane / 8 % 2), lc = 4 * (lane / 16), lc16 = 8 * (lane / 16);
    for (int m = tid; m < NPTS; m += blockDim.x) {
        float s, c;
        sincospif(-2.0f * m / NPTS, &s, &c);
        sn.tw[m] = make_float2(c, s);
        sincospif(2.0f * float((m % 64) * (16 * q + m / 64) % NPTS) / NPTS, &s, &c);
        sn.wbr[m / 64][m % 64] = make_float2(c, s);
    }
    for (int m = tid; m < 256; m += blockDim.x) {
        float s, c;
        sincospif(-2.0f * float(4 * (m / 16) * (m % 16)) / NPTS, &s, &c);
        sn.tw2[m / 16][m % 16] = make_float2(c, s);
    }
    for (int m = tid; m < NSURF * NH; m += blockDim.x) {
        const int i = m % NH;
        const float2 op = __ldg(P.ops + m);
        sn.ops[m / NH][i] = i == NPTS / 2 ? make_float2(0.0f, 0.0f) : make_float2(op.x, i ? op.y : 0.0f);
    }
    if (tid < 32) sn.consts[tid] = P.consts[tid];
    __syncthreads();
    const float eta_mult = sn.consts[0], xi_mult = sn.consts[1], nested_recip = sn.consts[9];
    const int nnet = P.nnet;
    const unsigned total = unsigned(P.intervals) * P.substeps * 4;
    if (q >= nnet) {
        // Nested branches need only eta and their filtered xi, never the trunk, so they run on their own CTAs
        // outside the trunk barriers: inverse FFTs of (F_j, F_j+1) and eta, then forward, inner filter,
        // inverse / N, gamma * surface, forward.
        const int s = (q - nnet) / (NNEST / 2), j = 2 * ((q - nnet) % (NNEST / 2));
        float* surface = reinterpret_cast<float*>(&sn.h2[0][0][0]);
        float2* branch = reinterpret_cast<float2*>(surface + NPTS);
        for (unsigned rhs = 0; rhs < total; ++rhs) {
            const double2* R = P.R + (rhs & 1) * 4 * NH + s * 2 * NH;
            wait_count(P.counter + 2, JOBS * (rhs + 1));
            for (int k = tid; k < NPTS; k += blockDim.x) {
                const int m = k <= NPTS / 2 ? k : NPTS - k;
                float2 a = make_float2(0.0f, 0.0f), b = a, e = a;
                if (m != NPTS / 2) {
                    const double2 ve = __ldcg(R + m), vx = __ldcg(R + NH + m);
                    const float2 x = make_float2(float(vx.x), float(vx.y));
                    e = make_float2(float(ve.x), float(ve.y));
                    a = fscale(x, __ldg(P.filters + (NORD + j) * NH + m));
                    b = fscale(x, __ldg(P.filters + (NORD + j + 1) * NH + m));
                    if (m == 0) { a.y = 0.0f; b.y = 0.0f; e.y = 0.0f; }
                }
                if (k > NPTS / 2) { a.y = -a.y; b.y = -b.y; e.y = -e.y; }
                sn.bufA[k] = make_float2(a.x - b.y, a.y + b.x);
                branch[k] = e;
            }
            __syncthreads();
            const float2* z = fft1024<true>(sn.bufA, sn.bufB, sn.tw, sn.tw2);
            for (int x = tid; x < NPTS; x += blockDim.x) {
                const float2 f = make_float2(__fmul_rn(z[x].x, xi_mult), __fmul_rn(z[x].y, xi_mult));
                sn.bufA[x] = branch[x];
                branch[x] = f;
            }
            __syncthreads();
            z = fft1024<true>(sn.bufA, sn.bufB, sn.tw, sn.tw2);
            for (int x = tid; x < NPTS; x += blockDim.x) {
                const float eta = __fmul_rn(__fmul_rn(z[x].x, eta_mult), nested_recip);
                surface[x] = eta;
            }
            __syncthreads();
            for (int x = tid; x < NPTS; x += blockDim.x)
                sn.bufA[x] = make_float2(__fmul_rn(surface[x], branch[x].x), __fmul_rn(surface[x], branch[x].y));
            __syncthreads();
            float2* y = fft1024<false>(sn.bufA, sn.bufB, sn.tw, sn.tw2);
            float2* other = y == sn.bufA ? sn.bufB : sn.bufA;
            for (int k = tid; k <= NPTS / 2; k += blockDim.x) {
                float2 a, b;
                separate(y, k, a, b);
                a = fscale(a, __ldg(P.inner + j * NH + k));
                b = fscale(b, __ldg(P.inner + (j + 1) * NH + k));
                if (k == 0 || k == NPTS / 2) { a.y = 0.0f; b.y = 0.0f; }
                other[k] = make_float2(a.x - b.y, a.y + b.x);
                if (k > 0 && k < NPTS / 2) other[NPTS - k] = make_float2(a.x + b.y, -a.y + b.x);
            }
            __syncthreads();
            y = fft1024<true>(other, y, sn.tw, sn.tw2);
            other = y == sn.bufA ? sn.bufB : sn.bufA;
            const float gamma_a = sn.consts[10 + j], gamma_b = sn.consts[11 + j];
            for (int x = tid; x < NPTS; x += blockDim.x)
                other[x] = make_float2(__fmul_rn(__fmul_rn(y[x].x, 1.0f / NPTS), __fmul_rn(gamma_a, surface[x])),
                                       __fmul_rn(__fmul_rn(y[x].y, 1.0f / NPTS), __fmul_rn(gamma_b, surface[x])));
            __syncthreads();
            y = fft1024<false>(other, y, sn.tw, sn.tw2);
            for (int idx = tid; idx < NPTS / 2; idx += blockDim.x) {
                const int k = branch_mode(idx);
                float2 a, b;
                separate(y, k, a, b);
                if (k == 0) { a.y = 0.0f; b.y = 0.0f; }
                float2* dst = branch_slot(P, rhs, s * (JOBS / 2) + idx / MAXH, NORD / 2 + j) + idx % MAXH;
                __stcg(dst, fscale(a, __ldg(P.filters + (NORD + j) * NH + k)));
                __stcg(dst + MAXH, fscale(b, __ldg(P.filters + (NORD + j + 1) * NH + k)));
            }
            signal_count(P.counter + 3 + 4 * (rhs & 1));
        }
        return;
    }
    // Optimized per-warp weight fragments: all TILE_WARPS warps (ten at 160 channels, eight at 128) own
    // mix tiles warp and warp + TILE_WARPS, warps 0-7 head tile warp % 4. KC 32-channel chunks per stage.
    constexpr int TILE_WARPS = WIDTH / 16, KC = WIDTH / 32;
    uint4 mix_raw[2][KC], head_raw[KC];
    uint32_t wp[2][2], we[2][2], wc[4][2], wpl[2][2], wel[2][2], wcl[4][2];  // TF32 hi and lo parts
    for (int tt = 0; tt < 2; ++tt) {
        const int tile = warp + TILE_WARPS * tt, n = 8 * tile + gi;
        for (int c = 0; c < KC; ++c) mix_raw[tt][c] = __ldg(P.mix16 + (tile * KC + c) * 32 + lane);
        const float p0 = __ldg(P.wproj + t * WIDTH + n), p1 = t + 4 < NFEAT ? __ldg(P.wproj + (t + 4) * WIDTH + n) : 0.0f;
        const float e0 = __ldg(P.wexp + t * WIDTH + n), e1 = __ldg(P.wexp + (t + 4) * WIDTH + n);
        wp[tt][0] = tf32(p0);
        wp[tt][1] = tf32(p1);
        we[tt][0] = tf32(e0);
        we[tt][1] = tf32(e1);
        wpl[tt][0] = tf32_lo(p0, wp[tt][0]);
        wpl[tt][1] = tf32_lo(p1, wp[tt][1]);
        wel[tt][0] = tf32_lo(e0, we[tt][0]);
        wel[tt][1] = tf32_lo(e1, we[tt][1]);
    }
    for (int st = 0; st < 4; ++st) {
        const int k = 32 * (warp % KC) + 8 * st;
        const float c0 = __ldg(P.wcin + (k + t) * NCTX + gi), c1 = __ldg(P.wcin + (k + t + 4) * NCTX + gi);
        wc[st][0] = tf32(c0);
        wc[st][1] = tf32(c1);
        wcl[st][0] = tf32_lo(c0, wc[st][0]);
        wcl[st][1] = tf32_lo(c1, wc[st][1]);
    }
    if (warp < 8)
        for (int c = 0; c < KC; ++c) head_raw[c] = __ldg(P.head16 + (warp % 4 * KC + c) * 32 + lane);
    __syncthreads();
    const uint32_t* mix_w0 = reinterpret_cast<const uint32_t*>(mix_raw[0]);
    const uint32_t* mix_w1 = reinterpret_cast<const uint32_t*>(mix_raw[1]);
    const uint32_t* head_w = reinterpret_cast<const uint32_t*>(head_raw);
    const float mix_scale = sn.consts[14], head_scale = sn.consts[15];
    unsigned phase = 0;
    float h1[2][2][4];  // [stage][mix tile][fragment]
    MARK_START();
    for (unsigned rhs = 0; rhs < total; ++rhs) {
        const double2* R = P.R + (rhs & 1) * 4 * NH;
        wait_count(P.counter + 2, JOBS * (rhs + 1));
        NMARK(8);
        // N2: trunk head on 16 points of both stages: features, h1 = GELU(features Wproj), context = h1 Wcin.
        // nnet >= 64: each CTA owns at most one 16-point block, so h1 stays in registers until N4.
        const int x0 = 16 * q;
        if (x0 < NPTS) {
            for (int m = tid; m <= NPTS / 2; m += blockDim.x) {
                float2 u = make_float2(0.0f, 0.0f), v = u;
                if (m < NPTS / 2) {
                    const double2 a = __ldcg(R + m), b = __ldcg(R + 2 * NH + m);
                    u = make_float2(float(a.x), m ? float(a.y) : 0.0f);
                    v = make_float2(float(b.x), m ? float(b.y) : 0.0f);
                }
                sn.eta_hat[0][m] = make_float2(u.x - v.y, u.y + v.x);
                sn.eta_hat[1][m] = make_float2(u.x + v.y, v.x - u.y);
            }
            __syncthreads();
            for (int job = tid; job < 64 * (1 + NSURF); job += THREADS) {
                // Feature f of both stages at x0 + r without a full inverse FFT: with c = (stage 0) + i (stage 1)
                // spectrum, f(x0 + r) = sum_b w^{b (x0 + r)} sum_a c[64 a + b] w16^{a r}, since w^{64 a x0} = 1.
                // Thread (f, b) does the 16-point transform over a; the b sum is a reduce-scatter over lanes.
                // c[k] = op[k] (u + i v)[k] for k <= 512 and conj(op[m]) (conj(u) + i conj(v))[m], m = 1024 - k.
                const int f = job / 64, b = job % 64;
                float2 c[16];
                if (f == 0) {
#pragma unroll
                    for (int a = 0; a < 16; ++a)
                        c[a] = a < 8 ? sn.eta_hat[0][64 * a + b] : sn.eta_hat[1][NPTS - 64 * a - b];
                } else {
#pragma unroll
                    for (int a = 0; a < 16; ++a) {
                        if (a < 8) {
                            c[a] = fmul2(sn.eta_hat[0][64 * a + b], sn.ops[f - 1][64 * a + b]);
                        } else {
                            const int m = NPTS - 64 * a - b;
                            const float2 op = sn.ops[f - 1][m];
                            c[a] = fmul2(sn.eta_hat[1][m], make_float2(op.x, -op.y));
                        }
                    }
                }
                dft16<true>(c, sn.tw);
                float z[32];
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    const float2 y = fmul2(c[(r >> 2) + 4 * (r & 3)], sn.wbr[r][b]);
                    z[2 * r] = y.x;
                    z[2 * r + 1] = y.y;
                }
                reduce_scatter<16>(z, lane);
                sn.part[job / 32][0][lane] = z[0];
            }
            __syncthreads();
            if (tid < 2 * (1 + NSURF) * 16) {
                const int s = tid / ((1 + NSURF) * 16), f = tid / 16 % (1 + NSURF), r = tid % 16;
                sn.feat[s][f][r] = __fmul_rn(sn.part[2 * f][0][2 * r + s] + sn.part[2 * f + 1][0][2 * r + s], eta_mult);
            }
            __syncthreads();
            for (int s = 0; s < 2; ++s) {
                uint32_t a[4], al[4];
                feature_fragment(P, sn, s, x0, a, al);
                for (int tt = 0; tt < 2; ++tt) {
                    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    mma_tf32x3(d, a, al, wp[tt][0], wp[tt][1], wpl[tt][0], wpl[tt][1]);
                    const int c0 = 8 * (warp + TILE_WARPS * tt) + 2 * t;
                    for (int i = 0; i < 4; ++i) {
                        h1[s][tt][i] = xla_gelu(d[i]);
                        sn.h2[s][gi + 8 * (i / 2)][c0 + i % 2] = __float_as_uint(h1[s][tt][i]);
                    }
                }
            }
            __syncthreads();
            {
                // Context projection split over K: warp (stage warp / KC) sums channels [32 kc, 32 kc + 32).
                const int s = warp / KC, kc = warp % KC;
                float context[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int st = 0; st < 4; ++st) {
                    uint32_t ah[4], al[4];
                    ldmatrix_x4(ah, &sn.h2[s][lr][32 * kc + 8 * st + lc]);
                    for (int i = 0; i < 4; ++i) {
                        const float value = __uint_as_float(ah[i]);
                        ah[i] = tf32(value);
                        al[i] = tf32_lo(value, ah[i]);
                    }
                    mma_tf32x3(context, ah, al, wc[st][0], wc[st][1], wcl[st][0], wcl[st][1]);
                }
                for (int i = 0; i < 4; ++i) sn.part[warp][i][lane] = context[i];
            }
            __syncthreads();
            if (tid < 2 * 16 * NCTX) {
                const int s = tid / (16 * NCTX), row = tid / NCTX % 16, col = tid % NCTX;
                const int i = 2 * (row / 8) + col % 2, l = 4 * (row % 8) + col / 2;
                float context = 0.0f;
                for (int kc = 0; kc < KC; ++kc) context += sn.part[KC * s + kc][i][l];
                __stcg(P.hin + (s * NCTX + col) * NPTS + x0 + row, context);
            }
        }
        signal_count(P.counter + 5);
        NMARK(10);
        // N3: only the context FFTs need hin. The fld writers also own N5, so they cannot overwrite fld on
        // the next RHS before all N4 readers have published wf on this one.
        if (q < NORD) {
            const int s = q / (NORD / 2), c0 = 2 * (q % (NORD / 2));
            const double2* X = R + (s * 2 + 1) * NH;
            for (int k = tid; k < NPTS; k += blockDim.x) {
                const int m = k <= NPTS / 2 ? k : NPTS - k;
                float2 a = make_float2(0.0f, 0.0f), b = a;
                if (m != NPTS / 2) {
                    const double2 v = __ldcg(X + m);
                    const float2 x = make_float2(float(v.x), float(v.y));
                    a = fscale(x, __ldg(P.filters + c0 * NH + m));
                    b = fscale(x, __ldg(P.filters + (c0 + 1) * NH + m));
                    if (m == 0) { a.y = 0.0f; b.y = 0.0f; }
                }
                if (k > NPTS / 2) { a.y = -a.y; b.y = -b.y; }
                sn.bufA[k] = make_float2(a.x - b.y, a.y + b.x);
            }
            __syncthreads();
            const float2* z = fft1024<true>(sn.bufA, sn.bufB, sn.tw, sn.tw2);
            for (int x = tid; x < NPTS; x += blockDim.x) {
                __stcg(P.fld + (s * NORD + c0) * NPTS + x, __fmul_rn(z[x].x, xi_mult));
                __stcg(P.fld + (s * NORD + c0 + 1) * NPTS + x, __fmul_rn(z[x].y, xi_mult));
            }
            __syncthreads();
        }
        if (q >= NORD && q < NORD + NCTX) {
            wait_count(P.counter + 5, nnet * (rhs + 1));
            const int s = (q - NORD) / (NCTX / 2), r0 = 2 * ((q - NORD) % (NCTX / 2));
            load_rows<THREADS>(sn.bufA, P.hin + (s * NCTX + r0) * NPTS, P.hin + (s * NCTX + r0 + 1) * NPTS);
            __syncthreads();
            float2* z = fft1024<false>(sn.bufA, sn.bufB, sn.tw, sn.tw2);
            float2* other = z == sn.bufA ? sn.bufB : sn.bufA;
            for (int k = tid; k <= NPTS / 2; k += blockDim.x) {
                float2 a, b;
                separate(z, k, a, b);
                a = fscale(a, __ldg(P.ctxsym + k * NCTX + r0));
                b = fscale(b, __ldg(P.ctxsym + k * NCTX + r0 + 1));
                if (k == 0 || k == NPTS / 2) { a.y = 0.0f; b.y = 0.0f; }
                other[k] = make_float2(a.x - b.y, a.y + b.x);
                if (k > 0 && k < NPTS / 2) other[NPTS - k] = make_float2(a.x + b.y, -a.y + b.x);
            }
            __syncthreads();
            z = fft1024<true>(other, z, sn.tw, sn.tw2);
            for (int x = tid; x < NPTS; x += blockDim.x) {
                __stcg(P.ctxout + (s * NCTX + r0) * NPTS + x, z[x].x);
                __stcg(P.ctxout + (s * NCTX + r0 + 1) * NPTS + x, z[x].y);
            }
            __syncthreads();
        }
        grid_barrier(P.counter + 1, phase, nnet);
        NMARK(11);
        // N4: trunk tail on 16-point tiles: h2 = h1 + (context / N) We, GELU-lifted mix, head weights, and the
        // weighted ordinary branch fields.
        if (x0 < NPTS) {
            // The head's branch fields, issued now so the L2 latency hides behind the mix.
            float fv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (warp < 8)
                for (int i = 0; i < 4; ++i) {
                    const int column = 8 * (warp % 4) + 2 * t + i % 2;
                    if (column < NORD) fv[i] = __ldcg(P.fld + ((warp / 4) * NORD + column) * NPTS + x0 + gi + 8 * (i / 2));
                }
            for (int s = 0; s < 2; ++s) {
                uint32_t ac[4], acl[4];
                for (int i = 0; i < 4; ++i) {
                    const float value = __fmul_rn(
                        __ldcg(P.ctxout + (s * NCTX + t + 4 * (i / 2)) * NPTS + x0 + gi + 8 * (i % 2)), 1.0f / NPTS);
                    ac[i] = tf32(value);
                    acl[i] = tf32_lo(value, ac[i]);
                }
                for (int tt = 0; tt < 2; ++tt) {
                    const int c0 = 8 * (warp + TILE_WARPS * tt) + 2 * t;
                    float de[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    mma_tf32x3(de, ac, acl, we[tt][0], we[tt][1], wel[tt][0], wel[tt][1]);
                    for (int i = 0; i < 4; ++i) {
                        const int row = gi + 8 * (i / 2), col = kslot(c0 + i % 2);
                        split_activation(__fadd_rn(h1[s][tt][i], de[i]), sn.a16[s][row][col], sn.low[s][row][col]);
                    }
                }
            }
            __syncthreads();
            float mix[2][2][4] = {}, mix_lo[2][2][4] = {};
#pragma unroll
            for (int u = 0; u < WIDTH / 16; ++u)
                for (int s = 0; s < 2; ++s) {
                    uint32_t ah[4];
                    ldmatrix_x4(ah, reinterpret_cast<const uint32_t*>(&sn.a16[s][lr][16 * u + lc16]));
                    mma_f16(mix[s][0], ah, mix_w0[2 * u], mix_w0[2 * u + 1]);
                    mma_f16(mix[s][1], ah, mix_w1[2 * u], mix_w1[2 * u + 1]);
                    uint32_t low[4];
                    ldmatrix_x4(low, reinterpret_cast<const uint32_t*>(&sn.low[s][lr][16 * u + lc16]));
                    mma_f16(mix_lo[s][0], low, mix_w0[2 * u], mix_w0[2 * u + 1]);
                    mma_f16(mix_lo[s][1], low, mix_w1[2 * u], mix_w1[2 * u + 1]);
                }
            __syncthreads();  // Finish reading the mix residuals before storing the head residuals.
            for (int s = 0; s < 2; ++s)
                for (int tt = 0; tt < 2; ++tt) {
                    const int c0 = 8 * (warp + TILE_WARPS * tt) + 2 * t;
                    for (int i = 0; i < 4; ++i) {
                        const int row = gi + 8 * (i / 2), col = kslot(c0 + i % 2);
                        const float corrected = __fmaf_rn(0x1p-12f, mix_lo[s][tt][i], mix[s][tt][i]);
                        split_activation(xla_gelu_lift(__fmul_rn(corrected, mix_scale)),
                                         sn.head_a[s][row][col], sn.low[s][row][col]);
                    }
                }
            __syncthreads();
            if (warp < 8) {
                constexpr int half = WIDTH / 32;
                const int s = warp / 4, hw = warp % 4;
                float first[4] = {0.0f, 0.0f, 0.0f, 0.0f}, second[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float first_lo[4] = {}, second_lo[4] = {};
#pragma unroll
                for (int u = 0; u < half; ++u) {
                    const int u1 = u + half;
                    uint32_t a0[4], a1[4];
                    ldmatrix_x4(a0, reinterpret_cast<const uint32_t*>(&sn.head_a[s][lr][16 * u + lc16]));
                    ldmatrix_x4(a1, reinterpret_cast<const uint32_t*>(&sn.head_a[s][lr][16 * u1 + lc16]));
                    uint32_t low0[4], low1[4];
                    ldmatrix_x4(low0, reinterpret_cast<const uint32_t*>(&sn.low[s][lr][16 * u + lc16]));
                    ldmatrix_x4(low1, reinterpret_cast<const uint32_t*>(&sn.low[s][lr][16 * u1 + lc16]));
                    mma_f16(first, a0, head_w[2 * u], head_w[2 * u + 1]);
                    mma_f16(second, a1, head_w[2 * u1], head_w[2 * u1 + 1]);
                    mma_f16(first_lo, low0, head_w[2 * u], head_w[2 * u + 1]);
                    mma_f16(second_lo, low1, head_w[2 * u1], head_w[2 * u1 + 1]);
                }
                for (int i = 0; i < 4; ++i) {
                    first[i] = __fmaf_rn(0x1p-12f, first_lo[i], first[i]);
                    second[i] = __fmaf_rn(0x1p-12f, second_lo[i], second[i]);
                    const int column = 8 * hw + 2 * t + i % 2, x = x0 + gi + 8 * (i / 2);
                    if (column < NORD)
                        __stcg(P.wf + (s * NORD + column) * NPTS + x,
                               __fmul_rn(__fmul_rn(__fadd_rn(first[i], second[i]), head_scale), fv[i]));
                }
            }
            __syncthreads();  // Release the shared storage for the next eta spectrum.
        }
        signal_count(P.counter + 6);
        NMARK(12);
        // N5: forward FFTs of the weighted ordinary fields, outer filters, and the per-pair branch spectra.
        if (q < NORD) {
            wait_count(P.counter + 6, nnet * (rhs + 1));
            const int s = q / (NORD / 2), b0 = 2 * (q % (NORD / 2));
            load_rows<THREADS>(sn.bufA, P.wf + (s * NORD + b0) * NPTS, P.wf + (s * NORD + b0 + 1) * NPTS);
            __syncthreads();
            const float2* z = fft1024<false>(sn.bufA, sn.bufB, sn.tw, sn.tw2);
            for (int idx = tid; idx < NPTS / 2; idx += blockDim.x) {
                const int k = branch_mode(idx);
                float2 a, b;
                separate(z, k, a, b);
                __stcg(branch_slot(P, rhs, s * (JOBS / 2) + idx / MAXH, b0 / 2) + idx % MAXH,
                       fadd2(fscale(a, __ldg(P.filters + b0 * NH + k)), fscale(b, __ldg(P.filters + (b0 + 1) * NH + k))));
            }
            signal_count(P.counter + 3 + 4 * (rhs & 1));
        }
        NMARK(13);
    }
    MARK_FLUSH();
}

__device__ void rotate(const Shared& sm, int i, double c, double s, double2 eta, double2 xi,
                       double2& out_eta, double2& out_xi) {
    double sg0 = s * sm.g0v[i];
    out_eta = cadd(rmul(c, eta), rmul(sg0, xi));
    out_xi = csub(rmul(c, xi), rmul(s * 1.0, eta));
}

template <int WIDTH>
__global__ void __launch_bounds__(NET_THREADS<WIDTH>, 1) rollout_kernel(Params P) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    if (blockIdx.x >= JOBS && P.nnet) {
        if (blockIdx.x < JOBS + P.nnet + NESTED_CTAS) network(P, *reinterpret_cast<NetShared<WIDTH>*>(smem_raw));
        return;
    }
    Shared& sm = *reinterpret_cast<Shared*>(smem_raw);
    const int tid = threadIdx.x;
    if (tid == 0) {
        sm.s = blockIdx.x % JOBS / 16;
        sm.p = blockIdx.x % 16;
        sm.r2[0] = sm.p == 0 ? 0 : sm.p;
        sm.r2[1] = sm.p == 0 ? 16 : 32 - sm.p;
        sm.r4[0] = sm.r2[0]; sm.r4[1] = sm.r2[1]; sm.r4[2] = sm.r2[0] + 32; sm.r4[3] = sm.r2[1] + 32;
        int n = 0;
        for (int m = 0; m < NH; ++m) {
            int r = m & 31;
            bool own = m != 512 && (r == sm.r2[0] || r == sm.r2[1]);
            sm.lidx[m] = own ? n : -1;
            if (own) sm.modes[n++] = m;
        }
        sm.nh = n;
    }
    for (int m = tid; m < 2048; m += blockDim.x) {
        double s, c;
        sincospi(-2.0 * m / 2048.0, &s, &c);
        sm.tw[m] = make_double2(c, s);
    }
    for (int i = tid; i < SCHED_SIZE; i += blockDim.x) sm.sched[i] = P.sched[i];
    __syncthreads();
    const int s = sm.s, nh = sm.nh, order = sm.sched[0];
    int nsym_total = 0;
    for (int m = 1; m <= order; ++m) nsym_total += sm.sched[1 + (m - 1) * SCHED_STRIDE + 1];
    for (int idx = tid; idx < nh; idx += blockDim.x) {
        int m = sm.modes[idx];
        sm.g0v[idx] = P.g0[m];
        sm.kv[idx] = P.kk[m];
        sm.mk[idx] = P.mask[m];
        for (int f = 0; f < 2; ++f) {
            sm.v0[f][idx] = P.raw[f * NH + m];
            sm.v0e[f][idx] = P.sym[f * NH + m];
        }
    }
    for (int idx = tid; idx < nsym_total * nh; idx += blockDim.x)
        sm.symv[idx / nh][idx % nh] = P.symbols[(idx / nh) * NH + sm.modes[idx % nh]];
    const double w[2][2] = {{P.weights[0], P.weights[1]}, {P.weights[2], P.weights[3]}};
    __syncthreads();
#ifdef DNO_CLUSTER
    cg::this_cluster().sync();  // the whole cluster runs before the first shared-memory store
#endif

    unsigned phase = 0, rhs = 0;
    MARK_START();
    // M >= 2: CTAs JOBS.. are helpers with their own barrier and transpose buffer.
    const bool lagseries = !P.nnet && order >= 2, helper = blockIdx.x >= JOBS;
    if (helper && !lagseries) return;
#ifdef DNO_CLUSTER
    // Stage-local transposes go through the cluster's shared memory, separated by cluster barriers. Only phase D's
    // Bernoulli spectra cross stages, through P.Y and P.X alternating by RHS and one grid barrier.
    auto ywrite = [&](int) { return sm.xin[phase & 1]; };
    auto yread = [&](int) { return sm.xin[(phase & 1) ^ 1]; };
    auto barrier = [&] { cg::this_cluster().sync(); ++phase; };
#else
    unsigned* const bar = P.counter + (helper ? 4 : 0);
    double2* const ybase = helper ? P.Yh : P.Y;
    auto ywrite = [&](int stage) { return ybase + ((phase & 1) * 2 + stage) * YSTAGE; };
    auto yread = [&](int stage) { return ybase + (((phase & 1) ^ 1) * 2 + stage) * YSTAGE; };
    auto barrier = [&] { grid_barrier(bar, phase); };
#endif
    // Orders 1..oe of the recurrence for evaluation e. The solver's last order adds the network's or the helpers'
    // correction and starts G xi's 2N inverse transform; a helper stores G_2 + ... + G_oe instead.
    auto series = [&](int oe, unsigned e) {
        for (int m = 1; m <= oe; ++m) {
            const int* row = sm.sched + 1 + (m - 1) * SCHED_STRIDE;
            // Truncating below the schedule's order drops the power product row m appends for order m + 1.
            const int np = row[0] - (m == oe && oe < order), nsym = row[1], symoff = row[2];
            // Phase B_m: finish the previous inverse transform and start the products' forward transform.
            if (m == 1) {
                const int targets[3] = {0, 1, 2};
                inverse_pass2_1024(sm, yread(s), targets, 3);
            } else {
                const int targets[2] = {m == 1 ? 2 : 1 + m, order + m};
                inverse_pass2_1024(sm, yread(s), targets, 2);
            }
            forward_pass1_1024(sm, row + 3, np, ywrite(s));
            MARK(1);
            barrier();
            MARK(7);
            // Phase C_m: product spectra, G_m, and the next inverse transform.
            forward_pass2_1024(sm, yread(s), np);
            if (!helper && m == oe) {
                // A producer may already have finished e+1 while another is still writing e.
                if (P.nnet) wait_count(P.counter + 3 + 4 * (e & 1), (NORD + NESTED_CTAS) * (e / 2 + 1));
                else if (lagseries) wait_count(P.counter + 3, JOBS * (e + 1));
            }
            for (int i = tid; i < nh; i += blockDim.x) {
                double2 total = make_double2(0.0, 0.0);
                for (int j = 0; j < nsym; ++j) total = cadd(total, cmul(sm.symv[symoff + j][i], sm.prodh[j][i]));
                sm.gm[i] = make_double2(-total.x, -total.y);
                sm.gsum[i] = cadd(sm.gsum[i], sm.gm[i]);
                if (helper && m == 1) sm.f[0][0][i] = sm.gsum[i];  // G0 xi + G1 xi
                if (P.nnet && m == oe && sm.modes[i] != 0) {
                    const float2* terms = branch_slot(P, e, blockIdx.x, 0) + i;
                    float2 correction = make_float2(0.0f, 0.0f);
                    // The loads coalesce across modes; FP32 adds must stay in the original branch order.
#pragma unroll
                    for (int b = 0; b < BRANCH_SLOTS; ++b) correction = fadd2(correction, __ldcg(terms + b * MAXH));
                    correction = fscale(correction, __ldg(P.consts + 16));
                    sm.gsum[i] = cadd(sm.gsum[i], make_double2(correction.x, correction.y));
                }
                if (lagseries && !helper && m == oe)
                    sm.gsum[i] = cadd(sm.gsum[i], __ldcg(P.hc + ((e & 1) * 2 + s) * NH + sm.modes[i]));
                if (m < oe) {
                    double2 power = sm.prodh[np - 1][i];
                    sm.prodh[np - 1][i] = make_double2(power.x / (m + 1), power.y / (m + 1));
                } else if (helper) {
                    __stcg(P.hc + ((e & 1) * 2 + s) * NH + sm.modes[i], csub(sm.gsum[i], sm.f[0][0][i]));
                } else {
                    sm.etat[i] = csub(sm.gsum[i], rmul(sm.g0v[i], sm.rxi[i]));
                    __stcg(P.X + ((rhs & 1) * 2 + s) * NH + sm.modes[i], sm.etat[i]);
                }
            }
            __syncthreads();
            if (m < oe) {
                const double2* fields[2] = {sm.gm, sm.prodh[np - 1]};
                inverse_pass1<1024>(sm, fields, 2, ywrite(s));
            } else if (!helper) {
                const double2* fields[1] = {sm.gsum};
                inverse_pass1<2048>(sm, fields, 1, ywrite(s));
            }
            if (helper && m == oe) break;
            MARK(2);
            barrier();
            MARK(7);
        }
    };

    if (helper) {
        // Helpers: G_2 + ... + G_M of each published stage state, which the solver's next sweep adds.
        for (unsigned e = 0; e < unsigned(P.intervals) * P.substeps * 4; ++e) {
            wait_count(P.counter + 2, JOBS * (e + 1));
            for (int i = tid; i < nh; i += blockDim.x) {
                const double2* R = P.R + ((e & 1) * 2 + s) * 2 * NH + sm.modes[i];
                sm.reta[i] = __ldcg(R);
                sm.rxi[i] = __ldcg(R + NH);
                sm.gsum[i] = rmul(sm.g0v[i], sm.rxi[i]);
                sm.etat[i] = times_ik(sm.kv[i], sm.rxi[i]);
            }
            __syncthreads();
            const double2* fields[3] = {sm.reta, sm.etat, sm.gsum};
            inverse_pass1<1024>(sm, fields, 3, ywrite(s));
            barrier();
            series(order, e);
            signal_count(P.counter + 3);
        }
        return;
    }

    for (int interval = 0; interval < P.intervals; ++interval) {
        for (int idx = tid; idx < 3 * nh; idx += blockDim.x) {
            int j = idx / nh, i = idx % nh;
            sm.cosv[j][i] = P.cosv[(interval * 3 + j) * NH + sm.modes[i]];
            sm.sinv[j][i] = P.sinv[(interval * 3 + j) * NH + sm.modes[i]];
        }
        const double dt = P.dts[interval];
        __syncthreads();
        for (int sub = 0; sub < P.substeps; ++sub) {
            for (int i = tid; i < nh; i += blockDim.x) {
                sm.cand[0][i] = sm.v0[0][i];
                sm.cand[1][i] = sm.v0[1][i];
            }
            __syncthreads();
            for (int iteration = 0; iteration < 5; ++iteration) {
                // Network or helper evaluation this sweep publishes, and the one whose correction it adds.
                const unsigned epub = 4 * (rhs / 5) + iteration;
                const unsigned euse = iteration ? epub - 1 : epub;
                const bool publish = (P.nnet || lagseries) && iteration < 4;
                // Phase A: rotate the stage, transform eta, xi_x, G0 xi (DNO grid) and eta_x, xi_x (2N grid).
                for (int i = tid; i < nh; i += blockDim.x) {
                    rotate(sm, i, sm.cosv[s][i], sm.sinv[s][i], sm.cand[0][i], sm.cand[1][i], sm.reta[i], sm.rxi[i]);
                    sm.gsum[i] = rmul(sm.g0v[i], sm.rxi[i]);
                    sm.etat[i] = times_ik(sm.kv[i], sm.rxi[i]);   // temporarily i k xi
                    sm.gm[i] = times_ik(sm.kv[i], sm.reta[i]);    // temporarily i k eta
                    if (publish) {
                        __stcg(P.R + (epub & 1) * 4 * NH + (s * 2) * NH + sm.modes[i], sm.reta[i]);
                        __stcg(P.R + (epub & 1) * 4 * NH + (s * 2 + 1) * NH + sm.modes[i], sm.rxi[i]);
                    }
                }
                if (publish) signal_count(P.counter + 2);
                __syncthreads();
                {
                    const double2* fields[3] = {sm.reta, sm.etat, sm.gsum};
                    inverse_pass1<1024>(sm, fields, 3, ywrite(s));
                    const double2* bern[2] = {sm.gm, sm.etat};
#ifdef DNO_CLUSTER
                    // Slots 4-7 of this parity: until phase D, the barriers of this parity store slots 0-3 only.
                    inverse_pass1<2048>(sm, bern, 2, ywrite(s) + 128);
#else
                    inverse_pass1<2048>(sm, bern, 2, P.YB + s * 2048);
#endif
                }
                MARK(0);
                barrier();
                MARK(7);
                series(lagseries ? 1 : order, euse);
                // Phase D: 2N physical eta_x, xi_x, G xi -> Bernoulli term -> first forward pass.
                {
#ifdef DNO_CLUSTER
                    double2* out = fft_items<32>(yread(s), sm.bufB, 8, true, sm);
                    double2* y = P.Y + ((rhs & 1) * 2 + s) * YSTAGE;
                    constexpr int slopes = 4 * 32;  // items 0-3 hold G xi, 4-7 eta_x and xi_x
#else
                    const double2* yb = P.YB + s * 2048;
                    const double2* yg = yread(s);
                    for (int idx = tid; idx < 8 * 32; idx += blockDim.x) {
                        int item = idx / 32, r = idx % 32, k2 = sm.r4[item & 3];
                        sm.bufA[idx] = __ldcg((item < 4 ? yb : yg) + r * 64 + k2);
                    }
                    __syncthreads();
                    double2* out = fft_items<32>(sm.bufA, sm.bufB, 8, true, sm);
                    double2* y = ywrite(s);
                    constexpr int slopes = 0;
#endif
                    double2* next = out == sm.bufA ? sm.bufB : sm.bufA;
                    for (int idx = tid; idx < 4 * 32; idx += blockDim.x) {
                        double2 z1 = out[slopes + idx], z2 = out[(4 * 32 ^ slopes) + idx];
                        double eta_x = 2.0 * (z1.x * (1.0 / 2048.0));
                        double xi_x = 2.0 * (z1.y * (1.0 / 2048.0));
                        double gxi = 2.0 * (z2.x * (1.0 / 2048.0));
                        double numerator = gxi + eta_x * xi_x;
                        double xi_t = -0.5 * (xi_x * xi_x) + 0.5 * (numerator * numerator) / (1.0 + eta_x * eta_x);
                        next[idx] = make_double2(xi_t, 0.0);
                    }
                    __syncthreads();
                    double2* spectrum = fft_items<32>(next, out, 4, false, sm);
                    for (int idx = tid; idx < 4 * 32; idx += blockDim.x) {
                        int r = sm.r4[idx / 32], k2 = idx % 32;
                        __stcg(y + r * 32 + k2, cmul(spectrum[idx], twiddle(sm, r * k2, false)));
                    }
                }
                MARK(3);
#ifdef DNO_CLUSTER
                unsigned rounds = rhs;
                grid_barrier(P.counter, rounds);
                const double2* y0 = P.Y + (rhs & 1) * 2 * YSTAGE;
                const double2* y1 = y0 + YSTAGE;
#else
                grid_barrier(P.counter, phase);
                const double2* y0 = yread(0);
                const double2* y1 = yread(1);
#endif
                MARK(7);
                // Phase E: both stages' Bernoulli spectra, nonlinear fields and the GL2 update (no barrier).
                {
                    for (int idx = tid; idx < 2 * 64; idx += blockDim.x) {
                        int ki = idx / 64, r = idx % 64, k2 = sm.r2[ki];
                        double2 a = __ldcg(y0 + r * 32 + k2), b = __ldcg(y1 + r * 32 + k2);
                        sm.bufA[idx] = make_double2(a.x - b.y, a.y + b.x);
                    }
                    __syncthreads();
                    double2* out = fft_items<64>(sm.bufA, sm.bufB, 2, false, sm);
                    for (int i = tid; i < nh; i += blockDim.x) {
                        int m = sm.modes[i], neg = (2048 - m) & 2047;
                        double2 zk = out[((m & 31) == sm.r2[0] ? 0 : 64) + (m >> 5)];
                        double2 zn = out[((neg & 31) == sm.r2[0] ? 0 : 64) + (neg >> 5)];
                        double2 xt[2] = {make_double2(0.5 * (zk.x + zn.x), 0.5 * (zk.y - zn.y)),
                                         make_double2(0.5 * (zk.y + zn.y), -0.5 * (zk.x - zn.x))};
                        for (int st = 0; st < 2; ++st) {
                            double2 xi_t = rmul(0.5, xt[st]);
                            double2 eta_t = st == s ? sm.etat[i] : __ldcg(P.X + ((rhs & 1) * 2 + st) * NH + m);
                            double mask = sm.mk[i];
                            rotate(sm, i, sm.cosv[st][i], -sm.sinv[st][i], rmul(mask, eta_t), rmul(mask, xi_t),
                                   sm.f[st][0][i], sm.f[st][1][i]);
                        }
                        if (iteration < 4) {
                            for (int fld = 0; fld < 2; ++fld)
                                sm.cand[fld][i] = cadd(sm.v0[fld][i], rmul(dt, cadd(rmul(w[s][0], sm.f[0][fld][i]),
                                                                                  rmul(w[s][1], sm.f[1][fld][i]))));
                        } else {
                            double2 v1[2];
                            for (int fld = 0; fld < 2; ++fld)
                                v1[fld] = cadd(sm.v0e[fld][i], rmul(0.5 * dt, cadd(sm.f[0][fld][i], sm.f[1][fld][i])));
                            double2 eta, xi;
                            rotate(sm, i, sm.cosv[2][i], sm.sinv[2][i], v1[0], v1[1], eta, xi);
                            eta = rmul(sm.mk[i], eta);
                            xi = rmul(sm.mk[i], xi);
                            if (m == 0) { eta.y = 0.0; xi = make_double2(0.0, 0.0); }
                            sm.v0[0][i] = sm.v0e[0][i] = eta;
                            sm.v0[1][i] = sm.v0e[1][i] = xi;
                        }
                    }
                    __syncthreads();
                }
                MARK(4);
                ++rhs;
            }
        }
        if (s == 0) {
            for (int idx = tid; idx < 2 * nh; idx += blockDim.x) {
                int fld = idx / nh, i = idx % nh;
                P.frames[(interval * 2 + fld) * NH + sm.modes[i]] = sm.v0[fld][i];
            }
            if (sm.p == 0 && tid < 2) P.frames[(interval * 2 + tid) * NH + 512] = make_double2(0.0, 0.0);
        }
    }
    MARK_FLUSH();
}

// Workspace: counters, then the solver's Y, YB and X, then (hero only) the network buffers.
size_t workspace_layout(Params& P, unsigned char* base, bool hero) {
    size_t offset = 256;
    auto take = [&](size_t bytes) { unsigned char* p = base + offset; offset += (bytes + 255) / 256 * 256; return p; };
    P.counter = reinterpret_cast<unsigned*>(base);
    P.Y = reinterpret_cast<double2*>(take(sizeof(double2) * 2 * 2 * YSTAGE));
    P.YB = reinterpret_cast<double2*>(take(sizeof(double2) * 2 * 2048));
    P.X = reinterpret_cast<double2*>(take(sizeof(double2) * 2 * 2 * NH));
    if (hero) {
        P.R = reinterpret_cast<double2*>(take(sizeof(double2) * 2 * 2 * NH * 2));
        P.fld = reinterpret_cast<float*>(take(sizeof(float) * 2 * NORD * NPTS));
        P.hin = reinterpret_cast<float*>(take(sizeof(float) * 2 * NCTX * NPTS));
        P.ctxout = reinterpret_cast<float*>(take(sizeof(float) * 2 * NCTX * NPTS));
        P.wf = reinterpret_cast<float*>(take(sizeof(float) * 2 * NORD * NPTS));
        P.bs = reinterpret_cast<float2*>(take(sizeof(float2) * 2 * JOBS * BRANCH_SLOTS * MAXH));
    } else {
        P.R = reinterpret_cast<double2*>(take(sizeof(double2) * 2 * 2 * NH * 2));
        P.Yh = reinterpret_cast<double2*>(take(sizeof(double2) * 2 * 2 * YSTAGE));
        P.hc = reinterpret_cast<double2*>(take(sizeof(double2) * 2 * 2 * NH));
    }
    return offset;
}

template <int WIDTH>
ffi::Error launch(cudaStream_t stream, Params& P, ffi::AnyBuffer sched, ffi::AnyBuffer dts,
                  ffi::Result<ffi::AnyBuffer>& workspace, int64_t substeps, int nnet) {
    P.nnet = nnet;
    P.intervals = static_cast<int>(dts.element_count());
    P.substeps = static_cast<int>(substeps);
    size_t needed = workspace_layout(P, static_cast<unsigned char*>(workspace->untyped_data()), nnet > 0);
    if (workspace->size_bytes() < needed || sched.element_count() != SCHED_SIZE)
        return ffi::Error::InvalidArgument("optimized rollout: bad workspace or schedule size");
    int smem = sizeof(Shared) > sizeof(NetShared<WIDTH>) ? sizeof(Shared) : sizeof(NetShared<WIDTH>);
    cudaError_t error = cudaFuncSetAttribute(rollout_kernel<WIDTH>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (error == cudaSuccess) error = cudaMemsetAsync(P.counter, 0, 8 * sizeof(unsigned), stream);
    const int grid = JOBS + (nnet ? nnet + NESTED_CTAS : JOBS);
#ifdef DNO_CLUSTER
    // Clusters of 16 CTAs, the grid rounded up to whole clusters (the spare network CTAs return at once).
    if (error == cudaSuccess) error = cudaFuncSetAttribute(rollout_kernel<WIDTH>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchAttribute attributes[2];
    attributes[0].id = cudaLaunchAttributeClusterDimension;
    attributes[0].val.clusterDim.x = 16; attributes[0].val.clusterDim.y = 1; attributes[0].val.clusterDim.z = 1;
    attributes[1].id = cudaLaunchAttributeCooperative;
    attributes[1].val.cooperative = 1;
    cudaLaunchConfig_t config = {dim3((grid + 15) / 16 * 16), dim3(nnet ? NET_THREADS<WIDTH> : 256), size_t(smem), stream, attributes, 2};
    if (error == cudaSuccess) error = cudaLaunchKernelEx(&config, rollout_kernel<WIDTH>, P);
#else
    void* args[] = {&P};
    if (error == cudaSuccess)
        error = cudaLaunchCooperativeKernel(reinterpret_cast<void*>(rollout_kernel<WIDTH>), dim3(grid), dim3(nnet ? NET_THREADS<WIDTH> : 256),
                                            args, smem, stream);
#endif
    return error == cudaSuccess ? ffi::Error::Success() : ffi::Error::Internal(cudaGetErrorString(error));
}

void solver_params(Params& P, ffi::AnyBuffer raw, ffi::AnyBuffer sym, ffi::AnyBuffer cosv, ffi::AnyBuffer sinv,
                   ffi::AnyBuffer dts, ffi::AnyBuffer g0, ffi::AnyBuffer kk, ffi::AnyBuffer mask,
                   ffi::AnyBuffer symbols, ffi::AnyBuffer sched, ffi::AnyBuffer weights,
                   ffi::Result<ffi::AnyBuffer>& frames) {
    P = Params{};
    P.raw = static_cast<const double2*>(raw.untyped_data());
    P.sym = static_cast<const double2*>(sym.untyped_data());
    P.cosv = static_cast<const double*>(cosv.untyped_data());
    P.sinv = static_cast<const double*>(sinv.untyped_data());
    P.dts = static_cast<const double*>(dts.untyped_data());
    P.g0 = static_cast<const double*>(g0.untyped_data());
    P.kk = static_cast<const double*>(kk.untyped_data());
    P.mask = static_cast<const double*>(mask.untyped_data());
    P.symbols = static_cast<const double2*>(symbols.untyped_data());
    P.sched = static_cast<const int*>(sched.untyped_data());
    P.weights = static_cast<const double*>(weights.untyped_data());
    P.frames = static_cast<double2*>(frames->untyped_data());
}

ffi::Error execute(cudaStream_t stream, ffi::AnyBuffer raw, ffi::AnyBuffer sym, ffi::AnyBuffer cosv,
                   ffi::AnyBuffer sinv, ffi::AnyBuffer dts, ffi::AnyBuffer g0, ffi::AnyBuffer kk,
                   ffi::AnyBuffer mask, ffi::AnyBuffer symbols, ffi::AnyBuffer sched, ffi::AnyBuffer weights,
                   ffi::Result<ffi::AnyBuffer> frames, ffi::Result<ffi::AnyBuffer> workspace, int64_t substeps) {
    Params P;
    solver_params(P, raw, sym, cosv, sinv, dts, g0, kk, mask, symbols, sched, weights, frames);
    return launch<160>(stream, P, sched, dts, workspace, substeps, 0);
}

ffi::Error execute_hero(cudaStream_t stream, ffi::AnyBuffer raw, ffi::AnyBuffer sym, ffi::AnyBuffer cosv,
                        ffi::AnyBuffer sinv, ffi::AnyBuffer dts, ffi::AnyBuffer g0, ffi::AnyBuffer kk,
                        ffi::AnyBuffer mask, ffi::AnyBuffer symbols, ffi::AnyBuffer sched, ffi::AnyBuffer weights,
                        ffi::AnyBuffer ops, ffi::AnyBuffer filters, ffi::AnyBuffer inner, ffi::AnyBuffer ctxsym,
                        ffi::AnyBuffer wproj, ffi::AnyBuffer wcin, ffi::AnyBuffer wexp, ffi::AnyBuffer mix16,
                        ffi::AnyBuffer head16, ffi::AnyBuffer consts,
                        ffi::Result<ffi::AnyBuffer> frames, ffi::Result<ffi::AnyBuffer> workspace, int64_t substeps,
                        int64_t nnet) {
    Params P;
    solver_params(P, raw, sym, cosv, sinv, dts, g0, kk, mask, symbols, sched, weights, frames);
    P.ops = static_cast<const float2*>(ops.untyped_data());
    P.filters = static_cast<const float*>(filters.untyped_data());
    P.inner = static_cast<const float*>(inner.untyped_data());
    P.ctxsym = static_cast<const float*>(ctxsym.untyped_data());
    P.wproj = static_cast<const float*>(wproj.untyped_data());
    P.wcin = static_cast<const float*>(wcin.untyped_data());
    P.wexp = static_cast<const float*>(wexp.untyped_data());
    P.mix16 = static_cast<const uint4*>(mix16.untyped_data());
    P.head16 = static_cast<const uint4*>(head16.untyped_data());
    P.consts = static_cast<const float*>(consts.untyped_data());
    const int64_t width = head16.element_count() / 32;  // trunk channels
    if (filters.element_count() != NBR * NH || (width != 128 && width != 160)
            || mix16.element_count() != width * width || consts.element_count() != 32 || nnet < NPTS / 16)
        return ffi::Error::InvalidArgument("hero optimized rollout: unexpected network shapes");
    return (width == 128 ? launch<128> : launch<160>)(stream, P, sched, dts, workspace, substeps, static_cast<int>(nnet));
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(classical_optimized_rollout, execute,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>().Attr<int64_t>("substeps"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(hero_optimized_rollout, execute_hero,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>().Attr<int64_t>("substeps").Attr<int64_t>("nnet"));

#ifdef DNO_PHASE_TIMING
extern "C" int classical_optimized_phase_ns(unsigned long long* host) {
    return cudaMemcpyFromSymbol(host, phase_ns, sizeof(phase_ns)) == cudaSuccess ? 0 : 1;
}
#endif
