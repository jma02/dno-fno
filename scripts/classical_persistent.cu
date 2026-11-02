// Persistent FP64 classical CS-DNO rollout: the whole batch-one GL2 integrating-factor trajectory
// (scripts/benchmark_surrogate_rhs.rollout_if_trial with carry_spectral, local_if, four GL2 iterations,
// interleaved pad-1 M1-M6 recurrence and the 2N Bernoulli term) in one cooperative launch.
//
// 32 CTAs: CTA (stage s, pair p) owns the spectral residues {p, 32-p} mod 32 (p = 0 owns {0, 16}), i.e. the
// half-spectrum modes m <= 512 with m = +-p mod 32, of stage s. Every FFT is a four-step transform whose first
// pass reads residue classes mod 32 and whose second pass writes residue classes, so pointwise work after a
// second pass and the next first pass stay inside one CTA; one grid barrier separates the two passes.
// Physical fields therefore never leave the CTA that produced them. Two real fields share one complex FFT.
#include <cuda_runtime.h>
#include <cstdint>
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

#ifdef DNO_PHASE_TIMING
__device__ unsigned long long phase_ns[8];
__device__ __forceinline__ unsigned long long now_ns() {
    unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t;
}
#define MARK(slot) do { if (blockIdx.x == 0 && threadIdx.x == 0) { unsigned long long t_ = now_ns(); phase_ns[slot] += t_ - mark_; mark_ = t_; } } while (0)
#else
#define MARK(slot) do {} while (0)
#endif

constexpr int THREADS = 256;
constexpr int JOBS = 32;
constexpr int NH = 513;       // half-spectrum modes of the 1024-point grid
constexpr int MAXH = 32;      // owned half modes per CTA; the Nyquist mode 512 is identically zero and unowned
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
    unsigned* counter;
    int intervals, substeps;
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

__device__ __forceinline__ void grid_barrier(unsigned* counter, unsigned& phase) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(counter, 1u);
        unsigned target = (phase + 1) * JOBS;
        while (load_acquire(counter) < target) {}
        __threadfence();
    }
    __syncthreads();
    ++phase;
}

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
        __stcg(y + c * N + r * Q + k2, cmul(out[idx], twiddle(sm, r * k2 * (2048 / N), true)));
    }
    __syncthreads();
}

// Second inverse 1024 pass: physical values at n = r2[ki] + 32 k1 into the target slots.
__device__ void inverse_pass2_1024(Shared& sm, const double2* y, const int* targets, int nf) {
    int items = 2 * ((nf + 1) / 2);
    for (int idx = threadIdx.x; idx < items * 32; idx += blockDim.x) {
        int item = idx / 32, r = idx % 32, c = item >> 1, k2 = sm.r2[item & 1];
        sm.bufA[idx] = __ldcg(y + c * 1024 + r * 32 + k2);
    }
    __syncthreads();
    double2* out = fft_items<32>(sm.bufA, sm.bufB, items, true, sm);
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
        __stcg(y + c * 1024 + r * 32 + k2, cmul(out[idx], twiddle(sm, 2 * r * k2, false)));
    }
    __syncthreads();
}

// Second forward 1024 pass; separates packed real pairs into owned half spectra prodh[0..np).
__device__ void forward_pass2_1024(Shared& sm, const double2* y, int np) {
    int items = 2 * ((np + 1) / 2);
    for (int idx = threadIdx.x; idx < items * 32; idx += blockDim.x) {
        int item = idx / 32, r = idx % 32, c = item >> 1, k2 = sm.r2[item & 1];
        sm.bufA[idx] = __ldcg(y + c * 1024 + r * 32 + k2);
    }
    __syncthreads();
    double2* out = fft_items<32>(sm.bufA, sm.bufB, items, false, sm);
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

__device__ void rotate(const Shared& sm, int i, double c, double s, double2 eta, double2 xi,
                       double2& out_eta, double2& out_xi) {
    double sg0 = s * sm.g0v[i];
    out_eta = cadd(rmul(c, eta), rmul(sg0, xi));
    out_xi = csub(rmul(c, xi), rmul(s * 1.0, eta));
}

__global__ void __launch_bounds__(THREADS, 1) rollout_kernel(Params P) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Shared& sm = *reinterpret_cast<Shared*>(smem_raw);
    const int tid = threadIdx.x;
    if (tid == 0) {
        sm.s = blockIdx.x / 16;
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

    unsigned phase = 0;
#ifdef DNO_PHASE_TIMING
    unsigned long long mark_ = now_ns();
#endif
    auto ywrite = [&](int stage) { return P.Y + ((phase & 1) * 2 + stage) * YSTAGE; };
    auto yread = [&](int stage) { return P.Y + (((phase & 1) ^ 1) * 2 + stage) * YSTAGE; };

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
                // Phase A: rotate the stage, transform eta, xi_x, G0 xi (DNO grid) and eta_x, xi_x (2N grid).
                for (int i = tid; i < nh; i += blockDim.x) {
                    rotate(sm, i, sm.cosv[s][i], sm.sinv[s][i], sm.cand[0][i], sm.cand[1][i], sm.reta[i], sm.rxi[i]);
                    sm.gsum[i] = rmul(sm.g0v[i], sm.rxi[i]);
                    sm.etat[i] = times_ik(sm.kv[i], sm.rxi[i]);   // temporarily i k xi
                    sm.gm[i] = times_ik(sm.kv[i], sm.reta[i]);    // temporarily i k eta
                }
                __syncthreads();
                {
                    const double2* fields[3] = {sm.reta, sm.etat, sm.gsum};
                    inverse_pass1<1024>(sm, fields, 3, ywrite(s));
                    const double2* bern[2] = {sm.gm, sm.etat};
                    inverse_pass1<2048>(sm, bern, 2, P.YB + s * 2048);
                }
                MARK(0);
                grid_barrier(P.counter, phase);
                MARK(7);
                for (int m = 1; m <= order; ++m) {
                    const int* row = sm.sched + 1 + (m - 1) * SCHED_STRIDE;
                    const int np = row[0], nsym = row[1], symoff = row[2];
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
                    grid_barrier(P.counter, phase);
                    MARK(7);
                    // Phase C_m: product spectra, G_m, and the next inverse transform.
                    forward_pass2_1024(sm, yread(s), np);
                    for (int i = tid; i < nh; i += blockDim.x) {
                        double2 total = make_double2(0.0, 0.0);
                        for (int j = 0; j < nsym; ++j) total = cadd(total, cmul(sm.symv[symoff + j][i], sm.prodh[j][i]));
                        sm.gm[i] = make_double2(-total.x, -total.y);
                        sm.gsum[i] = cadd(sm.gsum[i], sm.gm[i]);
                        if (m < order) {
                            double2 power = sm.prodh[np - 1][i];
                            sm.prodh[np - 1][i] = make_double2(power.x / (m + 1), power.y / (m + 1));
                        } else {
                            sm.etat[i] = csub(sm.gsum[i], rmul(sm.g0v[i], sm.rxi[i]));
                            __stcg(P.X + s * NH + sm.modes[i], sm.etat[i]);
                        }
                    }
                    __syncthreads();
                    if (m < order) {
                        const double2* fields[2] = {sm.gm, sm.prodh[np - 1]};
                        inverse_pass1<1024>(sm, fields, 2, ywrite(s));
                    } else {
                        const double2* fields[1] = {sm.gsum};
                        inverse_pass1<2048>(sm, fields, 1, ywrite(s));
                    }
                    MARK(2);
                    grid_barrier(P.counter, phase);
                    MARK(7);
                }
                // Phase D: 2N physical eta_x, xi_x, G xi -> Bernoulli term -> first forward pass.
                {
                    const double2* yb = P.YB + s * 2048;
                    const double2* yg = yread(s);
                    for (int idx = tid; idx < 8 * 32; idx += blockDim.x) {
                        int item = idx / 32, r = idx % 32, k2 = sm.r4[item & 3];
                        sm.bufA[idx] = __ldcg((item < 4 ? yb : yg) + r * 64 + k2);
                    }
                    __syncthreads();
                    double2* out = fft_items<32>(sm.bufA, sm.bufB, 8, true, sm);
                    double2* next = out == sm.bufA ? sm.bufB : sm.bufA;
                    for (int idx = tid; idx < 4 * 32; idx += blockDim.x) {
                        double2 z1 = out[idx], z2 = out[4 * 32 + idx];
                        double eta_x = 2.0 * (z1.x * (1.0 / 2048.0));
                        double xi_x = 2.0 * (z1.y * (1.0 / 2048.0));
                        double gxi = 2.0 * (z2.x * (1.0 / 2048.0));
                        double numerator = gxi + eta_x * xi_x;
                        double xi_t = -0.5 * (xi_x * xi_x) + 0.5 * (numerator * numerator) / (1.0 + eta_x * eta_x);
                        next[idx] = make_double2(xi_t, 0.0);
                    }
                    __syncthreads();
                    double2* spectrum = fft_items<32>(next, out, 4, false, sm);
                    double2* y = ywrite(s);
                    for (int idx = tid; idx < 4 * 32; idx += blockDim.x) {
                        int r = sm.r4[idx / 32], k2 = idx % 32;
                        __stcg(y + r * 32 + k2, cmul(spectrum[idx], twiddle(sm, r * k2, false)));
                    }
                }
                MARK(3);
                grid_barrier(P.counter, phase);
                MARK(7);
                // Phase E: both stages' Bernoulli spectra, nonlinear fields and the GL2 update (no barrier).
                {
                    const double2* y0 = yread(0);
                    const double2* y1 = yread(1);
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
                            double2 eta_t = st == s ? sm.etat[i] : __ldcg(P.X + st * NH + m);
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
}

ffi::Error execute(cudaStream_t stream, ffi::AnyBuffer raw, ffi::AnyBuffer sym, ffi::AnyBuffer cosv,
                   ffi::AnyBuffer sinv, ffi::AnyBuffer dts, ffi::AnyBuffer g0, ffi::AnyBuffer kk,
                   ffi::AnyBuffer mask, ffi::AnyBuffer symbols, ffi::AnyBuffer sched, ffi::AnyBuffer weights,
                   ffi::Result<ffi::AnyBuffer> frames, ffi::Result<ffi::AnyBuffer> workspace, int64_t substeps) {
    Params P;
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
    auto* base = static_cast<unsigned char*>(workspace->untyped_data());
    P.counter = reinterpret_cast<unsigned*>(base);
    P.Y = reinterpret_cast<double2*>(base + 256);
    P.YB = P.Y + 2 * 2 * YSTAGE;
    P.X = P.YB + 2 * 2048;
    P.intervals = static_cast<int>(dts.element_count());
    P.substeps = static_cast<int>(substeps);
    size_t needed = 256 + sizeof(double2) * (2 * 2 * YSTAGE + 2 * 2048 + 2 * NH);
    if (workspace->size_bytes() < needed || sched.element_count() != SCHED_SIZE)
        return ffi::Error::InvalidArgument("classical persistent rollout: bad workspace or schedule size");
    int smem = sizeof(Shared);
    cudaError_t error = cudaFuncSetAttribute(rollout_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (error == cudaSuccess) error = cudaMemsetAsync(P.counter, 0, sizeof(unsigned), stream);
    void* args[] = {&P};
    if (error == cudaSuccess)
        error = cudaLaunchCooperativeKernel(reinterpret_cast<void*>(rollout_kernel), dim3(JOBS), dim3(THREADS),
                                            args, smem, stream);
    return error == cudaSuccess ? ffi::Error::Success() : ffi::Error::Internal(cudaGetErrorString(error));
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(classical_persistent_rollout, execute,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>().Attr<int64_t>("substeps"));

#ifdef DNO_PHASE_TIMING
extern "C" int classical_persistent_phase_ns(unsigned long long* host) {
    return cudaMemcpyFromSymbol(host, phase_ns, sizeof(phase_ns)) == cudaSuccess ? 0 : 1;
}
#endif
