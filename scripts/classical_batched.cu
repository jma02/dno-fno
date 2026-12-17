// Throughput FP64 classical CS-DNO rollout: one CTA integrates one simulation, all B simulations in one launch,
// no grid barriers. Scheme: scripts/benchmark_surrogate_rhs.rollout_if_trial with carry_spectral, local_if, four
// GL2 fixed-point iterations, the interleaved M1-M6 recurrence and the 2N Bernoulli grid. The unpadded
// paper comparison uses classical_optimized.cu's lagged correction. Reference and data runs are synchronous.
//
// Every transform is a natural-order radix-4 Stockham 1024-point FFT over the CTA's 256 threads (one butterfly per
// thread and stage) between two shared buffers. Both GL2 stages are evaluated together and each complex transform
// carries one real field of each stage, so the packed fields have similar magnitudes (packing unrelated fields lets
// the larger one's roundoff swamp the smaller, which the high-order symbols then amplify at high k).
// At pad 1 the projected power eta * P_m only loses its Nyquist mode, so P_2..P_M are formed without transforms.
// At pad 2 the powers and recurrence products use the same two shifted grids as the Bernoulli term.
// The 2048-point Bernoulli grid is its even and odd points: for spectra without the Nyquist mode, the odd points are
// the 1024-point inverse of the spectrum times exp(i pi k / 1024), and the forward 2048 modes 0..511 are
// E_k + exp(-i pi k / 1024) O_k. Physical fields are kept unnormalized (N times the field) in a per-simulation global
// workspace; the scales are folded into the symbol factors (sigma), the powers and the Bernoulli constants.
#include <cuda_runtime.h>
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

#ifndef DNO_PAD_FACTOR
#define DNO_PAD_FACTOR 1
#endif
static_assert(DNO_PAD_FACTOR == 1 || DNO_PAD_FACTOR == 2);

constexpr int N = 1024, H = 512, THREADS = 256, WARPS = THREADS / 32;
constexpr int MAXORDER = 6, MAXPROD = 8, SCHED_STRIDE = 3 + 2 * MAXPROD, SCHED_SIZE = 1 + MAXORDER * SCHED_STRIDE;
// Physical slots per stage: schedule()'s E, X, Q0..Q_{M-1}, P2..P_M, then the Bernoulli grid's eta_x (even, odd),
// xi_x (odd; its even points are X) and G xi (even, odd).
constexpr int EXE = 2 * MAXORDER + 1, EXO = EXE + 1, XXO = EXE + 2, GE = EXE + 3, GO = EXE + 4;
constexpr int ODD = EXE + 5, SLOTS = ODD + (DNO_PAD_FACTOR - 1) * EXE;
// Per-simulation workspace in doubles: slots [stage][slot][N], then complex v0 [field][H], cand, f and the rotated
// stages rs, each [stage][field][H], then rot [tau][cos, sin / omega][H].
constexpr size_t WORK = 2 * SLOTS * N + 2 * (2 + 4 + 4 + 4) * H + 3 * 2 * H;

struct Params {
    const double* eta0;    // [B][N] initial fields, xi with zero mean
    const double* xi0;
    const double2* init;   // [B][field][H] their rfft modes 0..511
    const double* g0;      // [B][H]
    const double* sigma;   // [B][S][H] real symbol factors times -1 / (2 N^2) (the i k factor of each order's first)
    const double* dts;     // [I]
    const double* starts;  // [I] interval start times
    const double* ramp;    // [B] nonlinear ramp time; 0 turns the ramp off
    const double2* tw;     // [N] exp(-2 pi i m / N)
    const double2* shift;  // [H] exp(i pi k / N)
    const double* kk;      // [H]
    const double* mask;    // [H] low-pass mask
    const double* consts;  // c1, c2, a11, a12, a21, a22
    const int* sched;      // SCHED_SIZE
    double* eta;           // [I + 1][B][N]
    double* xi;
    double* work;          // [B][WORK]
    int batch, intervals, substeps, nsym, ramp_order;
};

struct Shared {
    double2 a[N], b[N];    // FFT ping-pong buffers
    double2 sa[H], sb[H];  // stage 0 and stage 1 half spectra feeding inverse transforms
    double red[2][WARPS];
    int sched[SCHED_SIZE];
};

__device__ __forceinline__ double2 cadd(double2 a, double2 b) { return make_double2(a.x + b.x, a.y + b.y); }
__device__ __forceinline__ double2 csub(double2 a, double2 b) { return make_double2(a.x - b.x, a.y - b.y); }
__device__ __forceinline__ double2 cmul(double2 a, double2 b) {
    return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
__device__ __forceinline__ double2 rmul(double a, double2 b) { return make_double2(a * b.x, a * b.y); }
__device__ __forceinline__ double2 times_ik(double k, double2 a) { return make_double2(-k * a.y, k * a.x); }

template <bool INV>
__device__ __forceinline__ void radix4(double2 (&u)[4]) {
    const double2 a0 = cadd(u[0], u[2]), a1 = csub(u[0], u[2]), a2 = cadd(u[1], u[3]), a3 = csub(u[1], u[3]);
    const double2 ja3 = INV ? make_double2(-a3.y, a3.x) : make_double2(a3.y, -a3.x);
    u[0] = cadd(a0, a2);
    u[1] = cadd(a1, ja3);
    u[2] = csub(a0, a2);
    u[3] = csub(a1, ja3);
}

// Unnormalized natural-order N-point transform (INV: exp(+2 pi i k n / N)) of load(0..N-1). The five stages write
// x, y, x, y, x, so the result is in x and the next transform may start (writing y) while x is still being read.
template <bool INV, class Load>
__device__ __forceinline__ double2* fft(const Load& load, double2* x, double2* y, const double2* __restrict__ tw) {
    const int i = threadIdx.x;
    double2 u[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) u[j] = load(i + 256 * j);
    radix4<INV>(u);
#pragma unroll
    for (int q = 0; q < 4; ++q) x[4 * i + q] = u[q];
    __syncthreads();
    double2 *src = x, *dst = y;
#pragma unroll
    for (int p = 4; p < N; p *= 4) {
        const int k = i & (p - 1), step = 256 / p;
#pragma unroll
        for (int j = 0; j < 4; ++j) u[j] = src[i + 256 * j];
#pragma unroll
        for (int j = 1; j < 4; ++j) {
            double2 w = __ldg(tw + j * k * step);
            if (INV) w.y = -w.y;
            u[j] = cmul(u[j], w);
        }
        radix4<INV>(u);
        const int j0 = 4 * i - 3 * k;
#pragma unroll
        for (int q = 0; q < 4; ++q) dst[j0 + q * p] = u[q];
        __syncthreads();
        double2* t = src; src = dst; dst = t;
    }
    return src;
}

// Full-spectrum entry n of A + iB for real fields with half spectra a(m), b(m) (m < H; Nyquist zero, DC real).
template <class A, class B>
__device__ __forceinline__ double2 packed(int n, const A& a, const B& b) {
    if (n == H) return make_double2(0.0, 0.0);
    const int m = n < H ? n : N - n;
    const double2 u = a(m), v = b(m);
    if (m == 0) return make_double2(u.x, v.x);
    return n < H ? make_double2(u.x - v.y, u.y + v.x) : make_double2(u.x + v.y, v.x - u.y);
}

// 2 N^2 xi_t from the unnormalized eta_x, xi_x and G xi.
__device__ __forceinline__ double bernoulli(double ex, double xx, double gx) {
    const double e = ex * (1.0 / N), numerator = fma(e, xx, gx), denominator = fma(e, e, 1.0);
    return numerator * numerator / denominator - xx * xx;
}

template <bool Lagged>
__global__ void __launch_bounds__(THREADS, 2) batched_kernel(Params P) {
    extern __shared__ __align__(16) unsigned char smem[];
    Shared& sm = *reinterpret_cast<Shared*>(smem);
    const int tid = threadIdx.x, sim = blockIdx.x;
    double* const phys = P.work + sim * WORK;
    double2* const v0 = reinterpret_cast<double2*>(phys + 2 * SLOTS * N);
    double2* const cand = v0 + 2 * H;
    double2* const f = cand + 4 * H;
    double2* const rs = f + 4 * H;
    double* const rot = reinterpret_cast<double*>(rs + 4 * H);
    const double* const g0 = P.g0 + sim * H;
    const double* const sigma = P.sigma + size_t(sim) * P.nsym * H;
    const double c[3] = {P.consts[0], P.consts[1], 1.0};
    const double w[2][2] = {{P.consts[2], P.consts[3]}, {P.consts[4], P.consts[5]}};
    const size_t frame = size_t(P.batch) * N;
    for (int i = tid; i < SCHED_SIZE; i += THREADS) sm.sched[i] = P.sched[i];
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int k = tid + THREADS * q;
        v0[k] = P.init[sim * 2 * H + k];
        v0[H + k] = P.init[sim * 2 * H + H + k];
    }
    for (int n = tid; n < N; n += THREADS) {
        P.eta[sim * N + n] = P.eta0[sim * N + n];
        P.xi[sim * N + n] = P.xi0[sim * N + n];
    }
    __syncthreads();
    const int order = sm.sched[0];

    auto slot = [&](int stage, int s) { return phys + (stage * SLOTS + s) * N; };
    int flip = 0;
    auto forward = [&](const auto& load) {
        double2* out = fft<false>(load, flip ? sm.b : sm.a, flip ? sm.a : sm.b, P.tw);
        flip ^= 1;
        return out;
    };
    // Inverse transform of stage 0's a and stage 1's b into slot s of each stage, visible to the CTA on return.
    auto inverse = [&](const auto& a, const auto& b, int s) {
        const double2* z = fft<true>([&](int n) { return packed(n, a, b); }, flip ? sm.b : sm.a,
                                     flip ? sm.a : sm.b, P.tw);
        flip ^= 1;
        double *x = slot(0, s), *y = slot(1, s);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = tid + THREADS * j;
            x[n] = z[n].x;
            y[n] = z[n].y;
        }
        __syncthreads();
    };
    // 2 A_k and 2 B_k of a forward transform z of a + i b.
    auto split = [&](const double2* z, int k, double2& a, double2& b) {
        const double2 zk = z[k], zn = z[(N - k) & (N - 1)];
        a = make_double2(zk.x + zn.x, zk.y - zn.y);
        b = make_double2(zk.y + zn.y, zn.x - zk.x);
    };
    // Rotated stage s, field fld (0 eta, 1 xi), at mode m.
    auto r = [&](int s, int fld) { return [=](int m) { return rs[(2 * s + fld) * H + m]; }; };
    auto ikr = [&](int s, int fld) { return [=, &P](int m) { return times_ik(P.kk[m], rs[(2 * s + fld) * H + m]); }; };
    auto ikrs = [&](int s, int fld) {
        return [=, &P](int m) { return cmul(times_ik(P.kk[m], rs[(2 * s + fld) * H + m]), P.shift[m]); };
    };

    // Step start time and size, read by rhs for the ramp.
    double t_step = 0.0, dt_step = 0.0;
    // Each thread owns the same two modes of both GL2 stages throughout the step.
    double2 previous[2][2];
    // f = the rotated-back, low-passed (and ramped) nonlinear RHS at both stages cand.
    auto rhs = [&](int iteration) {
        // The final evaluation consumes sweep 3's correction without computing another.
        const int last = Lagged && iteration == 4 ? 1 : order;
        // Dommermuth factor 1 - exp(-(t / T)^p) at each stage time, as time_integrator.nonlinear_ramp_factor.
        double ramp[2] = {1.0, 1.0};
        if (P.ramp[sim] > 0.0)
            for (int s = 0; s < 2; ++s) {
                const double x = fmax(t_step + dt_step * c[s], 0.0) / P.ramp[sim];
                double power = 1.0;
                for (int p = 0; p < P.ramp_order; ++p) power *= x;
                ramp[s] = 1.0 - exp(-power);
            }
        double2 gsum[2][2], base[2][2];
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int k = tid + THREADS * q;
            for (int s = 0; s < 2; ++s) {
                const double cs = rot[2 * s * H + k], sn = rot[(2 * s + 1) * H + k];
                const double2 e = cand[2 * s * H + k], x = cand[(2 * s + 1) * H + k];
                rs[2 * s * H + k] = cadd(rmul(cs, e), rmul(sn * g0[k], x));
                rs[(2 * s + 1) * H + k] = csub(rmul(cs, x), rmul(sn, e));
                gsum[s][q] = Lagged ? rmul(g0[k], rs[(2 * s + 1) * H + k]) : make_double2(0.0, 0.0);
            }
        }
        __syncthreads();
        inverse(r(0, 0), r(1, 0), 0);
        inverse(ikr(0, 1), ikr(1, 1), 1);
        inverse([&](int m) { return rmul(g0[m], rs[H + m]); }, [&](int m) { return rmul(g0[m], rs[3 * H + m]); }, 2);
        inverse(ikr(0, 0), ikr(1, 0), EXE);
        inverse(ikrs(0, 0), ikrs(1, 0), EXO);
        inverse(ikrs(0, 1), ikrs(1, 1), XXO);
#if DNO_PAD_FACTOR == 2
        inverse([&](int m) { return cmul(rs[m], P.shift[m]); },
                [&](int m) { return cmul(rs[2 * H + m], P.shift[m]); }, ODD);
        inverse([&](int m) { return cmul(rmul(g0[m], rs[H + m]), P.shift[m]); },
                [&](int m) { return cmul(rmul(g0[m], rs[3 * H + m]), P.shift[m]); }, ODD + 2);
        // Average the even and dephased odd spectra to cancel aliases. Slot 1 is xi_x,
        // whose odd samples already occupy XXO on the Bernoulli grid.
        auto product = [&](int left, int right, double2 (&value)[2][2]) {
            for (int phase = 0; phase < 2; ++phase) {
                const int l = phase == 0 ? left : (left == 1 ? XXO : ODD + left);
                const int r = phase == 0 ? right : (right == 1 ? XXO : ODD + right);
                const double *l0 = slot(0, l), *r0 = slot(0, r), *l1 = slot(1, l), *r1 = slot(1, r);
                const double2* z = forward([&](int n) { return make_double2(l0[n] * r0[n], l1[n] * r1[n]); });
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const int k = tid + THREADS * q;
                    double2 v[2];
                    split(z, k, v[0], v[1]);
#pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        if (phase == 0) value[s][q] = v[s];
                        else {
                            const double2 sh = make_double2(P.shift[k].x, -P.shift[k].y);
                            value[s][q] = rmul(0.5, cadd(value[s][q], cmul(sh, v[s])));
                        }
                    }
                }
            }
        };
        auto expand = [&](int target) {
            __syncthreads();
            inverse([&](int m) { return sm.sa[m]; }, [&](int m) { return sm.sb[m]; }, target);
            inverse([&](int m) { return cmul(sm.sa[m], P.shift[m]); },
                    [&](int m) { return cmul(sm.sb[m], P.shift[m]); }, ODD + target);
        };
        for (int m = 2; m <= last; ++m) {
            double2 value[2][2];
            product(0, m == 2 ? 0 : order + m - 1, value);
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int k = tid + THREADS * q;
                sm.sa[k] = rmul(0.5 / (N * N * m), value[0][q]);
                sm.sb[k] = rmul(0.5 / (N * N * m), value[1][q]);
            }
            expand(order + m);
        }
#else
        // P_m = (eta P_{m-1} minus its Nyquist mode) / m.
        for (int m = 2; m <= last; ++m) {
            double y[2][4], part[2] = {0.0, 0.0};
#pragma unroll
            for (int s = 0; s < 2; ++s)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int n = tid + THREADS * j;
                    y[s][j] = slot(s, 0)[n] * slot(s, m == 2 ? 0 : order + m - 1)[n];
                    part[s] += y[s][j];
                }
            const double sign = tid & 1 ? -1.0 : 1.0;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                part[s] *= sign;
                for (int o = 16; o > 0; o >>= 1) part[s] += __shfl_xor_sync(0xffffffffu, part[s], o);
                if ((tid & 31) == 0) sm.red[s][tid >> 5] = part[s];
            }
            __syncthreads();
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                double nyquist = 0.0;
                for (int wp = 0; wp < WARPS; ++wp) nyquist += sm.red[s][wp];
                nyquist *= sign * (1.0 / N);
                const double scale = 1.0 / (double(N) * m);
#pragma unroll
                for (int j = 0; j < 4; ++j) slot(s, order + m)[tid + THREADS * j] = (y[s][j] - nyquist) * scale;
            }
            __syncthreads();
        }
#endif
        for (int m = 1; m <= last; ++m) {
            const int* row = sm.sched + 1 + (m - 1) * SCHED_STRIDE;
            const int nsym = row[1];
            const double* sym = sigma + row[2] * H;
            double2 acc[2][2] = {};
            for (int j = 0; j < nsym; ++j) {
                const int left = row[3 + 2 * j], right = row[4 + 2 * j];
#if DNO_PAD_FACTOR == 2
                double2 parts[2][2];
                product(left, right, parts);
#else
                const double *l0 = slot(0, left), *r0 = slot(0, right), *l1 = slot(1, left), *r1 = slot(1, right);
                const double2* z = forward([&](int n) { return make_double2(l0[n] * r0[n], l1[n] * r1[n]); });
#endif
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const int k = tid + THREADS * q;
                    const double t = sym[j * H + k];
#if DNO_PAD_FACTOR == 1
                    double2 parts[2];
                    split(z, k, parts[0], parts[1]);
#endif
#pragma unroll
                    for (int s = 0; s < 2; ++s) {
#if DNO_PAD_FACTOR == 2
                        const double2 v = parts[s][q];
#else
                        const double2 v = parts[s];
#endif
                        acc[s][q] = j == 0 ? make_double2(acc[s][q].x - t * v.y, acc[s][q].y + t * v.x)
                                           : make_double2(acc[s][q].x + t * v.x, acc[s][q].y + t * v.y);
                    }
                }
            }
#pragma unroll
            for (int q = 0; q < 2; ++q)
                for (int s = 0; s < 2; ++s) {
                    gsum[s][q] = cadd(gsum[s][q], acc[s][q]);
                    if (Lagged && m == 1) base[s][q] = gsum[s][q];
                }
            if (m < last) {
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    sm.sa[tid + THREADS * q] = acc[0][q];
                    sm.sb[tid + THREADS * q] = acc[1][q];
                }
#if DNO_PAD_FACTOR == 2
                expand(2 + m);
#else
                __syncthreads();
                inverse([&](int m) { return sm.sa[m]; }, [&](int m) { return sm.sb[m]; }, 2 + m);
#endif
            }
        }
        // G xi on the even and odd Bernoulli points, then xi_t's 2048-point modes 0..511.
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int k = tid + THREADS * q;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const double2 linear = rmul(g0[k], rs[(2 * s + 1) * H + k]);
                double2& velocity = s == 0 ? sm.sa[k] : sm.sb[k];
                if constexpr (Lagged) {
                    // As in the single-wave solver, form G2+...+GM by subtracting G0+G1.
                    // Sweep zero always uses its own correction, resetting the lag each step.
                    const double2 correction = csub(gsum[s][q], base[s][q]);
                    velocity = cadd(base[s][q], iteration == 0 ? correction : previous[s][q]);
                    previous[s][q] = correction;
                    gsum[s][q] = csub(velocity, linear);
                } else {
                    velocity = cadd(linear, gsum[s][q]);
                }
            }
        }
        __syncthreads();
        inverse([&](int m) { return sm.sa[m]; }, [&](int m) { return sm.sb[m]; }, GE);
        inverse([&](int m) { return cmul(sm.sa[m], P.shift[m]); }, [&](int m) { return cmul(sm.sb[m], P.shift[m]); },
                GO);
        double2 even[2][2];
        const double2* z = forward([&](int n) {
            return make_double2(bernoulli(slot(0, EXE)[n], slot(0, 1)[n], slot(0, GE)[n]),
                                bernoulli(slot(1, EXE)[n], slot(1, 1)[n], slot(1, GE)[n]));
        });
#pragma unroll
        for (int q = 0; q < 2; ++q) split(z, tid + THREADS * q, even[0][q], even[1][q]);
        z = forward([&](int n) {
            return make_double2(bernoulli(slot(0, EXO)[n], slot(0, XXO)[n], slot(0, GO)[n]),
                                bernoulli(slot(1, EXO)[n], slot(1, XXO)[n], slot(1, GO)[n]));
        });
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int k = tid + THREADS * q;
            double2 odd[2];
            split(z, k, odd[0], odd[1]);
            const double2 sh = make_double2(P.shift[k].x, -P.shift[k].y);
            const double mk = P.mask[k];
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const double2 xi_t = rmul(1.0 / (8.0 * N * N), cadd(even[s][q], cmul(sh, odd[s])));
                const double2 et = rmul(mk * ramp[s], gsum[s][q]), xt = rmul(mk * ramp[s], xi_t);
                const double cs = rot[2 * s * H + k], sn = -rot[(2 * s + 1) * H + k];
                f[2 * s * H + k] = cadd(rmul(cs, et), rmul(sn * g0[k], xt));
                f[(2 * s + 1) * H + k] = csub(rmul(cs, xt), rmul(sn, et));
            }
        }
    };

    for (int interval = 0; interval < P.intervals; ++interval) {
        const double dt = P.dts[interval];
        dt_step = dt;
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int k = tid + THREADS * q;
            const double omega = sqrt(g0[k]);
            for (int j = 0; j < 3; ++j) {
                const double tau = dt * c[j];
                rot[2 * j * H + k] = cos(omega * tau);
                rot[(2 * j + 1) * H + k] = omega > 0.0 ? sin(omega * tau) / omega : 0.0;
            }
        }
        for (int sub = 0; sub < P.substeps; ++sub) {
            t_step = P.starts[interval] + dt * sub;
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int k = tid + THREADS * q;
                for (int s = 0; s < 2; ++s)
                    for (int fld = 0; fld < 2; ++fld) cand[(2 * s + fld) * H + k] = v0[fld * H + k];
            }
            for (int iteration = 0; iteration < 5; ++iteration) {
                rhs(iteration);
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const int k = tid + THREADS * q;
                    double2 v1[2];
                    for (int fld = 0; fld < 2; ++fld) {
                        const double2 f0 = f[fld * H + k], f1 = f[(2 + fld) * H + k], base = v0[fld * H + k];
                        if (iteration < 4) {
                            for (int s = 0; s < 2; ++s)
                                cand[(2 * s + fld) * H + k] = cadd(base, rmul(dt, cadd(rmul(w[s][0], f0), rmul(w[s][1], f1))));
                        } else {
                            v1[fld] = cadd(base, rmul(0.5 * dt, cadd(f0, f1)));
                        }
                    }
                    if (iteration == 4) {
                        const double cs = rot[4 * H + k], sn = rot[5 * H + k], mk = P.mask[k];
                        double2 eta = rmul(mk, cadd(rmul(cs, v1[0]), rmul(sn * g0[k], v1[1])));
                        double2 xi = rmul(mk, csub(rmul(cs, v1[1]), rmul(sn, v1[0])));
                        if (k == 0) {
                            eta.y = 0.0;
                            xi = make_double2(0.0, 0.0);
                        }
                        v0[k] = eta;
                        v0[H + k] = xi;
                    }
                }
            }
        }
        __syncthreads();
        const double2* z = fft<true>([&](int n) {
            return packed(n, [&](int m) { return v0[m]; }, [&](int m) { return v0[H + m]; });
        }, flip ? sm.b : sm.a, flip ? sm.a : sm.b, P.tw);
        flip ^= 1;
        double* const eta = P.eta + (interval + 1) * frame + sim * N;
        double* const xi = P.xi + (interval + 1) * frame + sim * N;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = tid + THREADS * j;
            eta[n] = z[n].x * (1.0 / N);
            xi[n] = z[n].y * (1.0 / N);
        }
    }
}

template <bool Lagged>
ffi::Error execute(cudaStream_t stream, ffi::AnyBuffer eta0, ffi::AnyBuffer xi0, ffi::AnyBuffer init,
                   ffi::AnyBuffer g0, ffi::AnyBuffer sigma, ffi::AnyBuffer dts, ffi::AnyBuffer starts,
                   ffi::AnyBuffer ramp, ffi::AnyBuffer tw,
                   ffi::AnyBuffer shift, ffi::AnyBuffer kk, ffi::AnyBuffer mask, ffi::AnyBuffer consts,
                   ffi::AnyBuffer sched, ffi::Result<ffi::AnyBuffer> eta, ffi::Result<ffi::AnyBuffer> xi,
                   ffi::Result<ffi::AnyBuffer> work, int64_t substeps, int64_t ramp_order) {
    Params P;
    P.eta0 = static_cast<const double*>(eta0.untyped_data());
    P.xi0 = static_cast<const double*>(xi0.untyped_data());
    P.init = static_cast<const double2*>(init.untyped_data());
    P.g0 = static_cast<const double*>(g0.untyped_data());
    P.sigma = static_cast<const double*>(sigma.untyped_data());
    P.dts = static_cast<const double*>(dts.untyped_data());
    P.starts = static_cast<const double*>(starts.untyped_data());
    P.ramp = static_cast<const double*>(ramp.untyped_data());
    P.ramp_order = static_cast<int>(ramp_order);
    P.tw = static_cast<const double2*>(tw.untyped_data());
    P.shift = static_cast<const double2*>(shift.untyped_data());
    P.kk = static_cast<const double*>(kk.untyped_data());
    P.mask = static_cast<const double*>(mask.untyped_data());
    P.consts = static_cast<const double*>(consts.untyped_data());
    P.sched = static_cast<const int*>(sched.untyped_data());
    P.eta = static_cast<double*>(eta->untyped_data());
    P.xi = static_cast<double*>(xi->untyped_data());
    P.work = static_cast<double*>(work->untyped_data());
    P.batch = static_cast<int>(g0.element_count() / H);
    P.intervals = static_cast<int>(dts.element_count());
    P.substeps = static_cast<int>(substeps);
    P.nsym = static_cast<int>(sigma.element_count() / g0.element_count());
    cudaError_t error = cudaFuncSetAttribute(batched_kernel<Lagged>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             sizeof(Shared));
    if (error == cudaSuccess) {
        batched_kernel<Lagged><<<P.batch, THREADS, sizeof(Shared), stream>>>(P);
        error = cudaGetLastError();
    }
    return error == cudaSuccess ? ffi::Error::Success() : ffi::Error::Internal(cudaGetErrorString(error));
}

auto binding() {
    return ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>().Attr<int64_t>("substeps")
        .Attr<int64_t>("ramp_order");
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(classical_batched_rollout, execute<false>, binding());
#if DNO_PAD_FACTOR == 1
XLA_FFI_DEFINE_HANDLER_SYMBOL(classical_batched_lagged_rollout, execute<true>, binding());
#endif
