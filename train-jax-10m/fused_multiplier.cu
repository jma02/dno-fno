// Fused passes of CraigSulemDNO's stacked depth-multiplier MLPs (4 features -> tanh 320 -> residual tanh 320 layers
// -> 4 branches), in float32 FMA. The forward and reverse-chain kernels run one 64-row tile of one MLP through every
// layer. Threads hold 8 x 10 slices in registers and share the weights for each 32-column reduction.
// A split-K kernel forms the residual layers' weight and bias gradients.
// Every kernel reads valid (a device scalar): rows at or past it are padding with zero cotangent, so tiles that lie
// wholly past it write zeros to out, end_grads and dx and skip the math.
#include <cuda_pipeline.h>
#include <cuda_runtime.h>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

constexpr int HIDDEN = 320, FEATURES = 4, OUTPUTS = 4, ROWS = 64, THREADS = 256;
constexpr int ROWS_PER_THREAD = ROWS / (THREADS / 32);  // each warp owns 8 rows
constexpr int COLS = HIDDEN / 32;                       // each lane owns 5 adjacent pairs of columns
constexpr int STRIDE = ROWS + 4;                        // conflict-free float4 stores of 4 rows
constexpr size_t SMEM = sizeof(float) * 64 * (HIDDEN + STRIDE);
using Slice = float[ROWS_PER_THREAD][COLS];

// Hidden unit of a lane's slice column c: pairs 2 lane + 64 j, + 1 (c = 2 j, 2 j + 1), so a lane reads and writes
// its columns of a row-major matrix row as 5 float2.
__device__ __forceinline__ int unit(int lane, int c) { return 2 * lane + 64 * (c >> 1) + (c & 1); }

template <bool SHARED = false>
__device__ __forceinline__ float2 pair_of(const float* row, int lane, int j) {
    if constexpr (SHARED) return reinterpret_cast<const float2*>(row)[lane + 32 * j];
    return __ldg(reinterpret_cast<const float2*>(row) + lane + 32 * j);
}

// Store / load a row's slice of 10 columns as 5 float2.
__device__ __forceinline__ void store_row(float* row, int lane, const float (&v)[COLS]) {
#pragma unroll
    for (int j = 0; j < COLS / 2; ++j) reinterpret_cast<float2*>(row)[lane + 32 * j] = make_float2(v[2 * j], v[2 * j + 1]);
}

__device__ __forceinline__ void load_row(const float* row, int lane, float (&v)[COLS]) {
#pragma unroll
    for (int j = 0; j < COLS / 2; ++j) {
        const float2 p = pair_of(row, lane, j);
        v[2 * j] = p.x;
        v[2 * j + 1] = p.y;
    }
}

// acc[i][c] += a[i] * b[c] over a warp's 8 rows and a lane's 10 columns, b holding the lane's columns of one row of B.
__device__ __forceinline__ void rank1(const float* a_k, const float* b_row, int lane, Slice& acc) {
    const float4 lo = reinterpret_cast<const float4*>(a_k)[0], hi = reinterpret_cast<const float4*>(a_k)[1];
    const float a[ROWS_PER_THREAD] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
    for (int j = 0; j < COLS / 2; ++j) {
        const float2 bw = pair_of<true>(b_row, lane, j);
#pragma unroll
        for (int i = 0; i < ROWS_PER_THREAD; ++i) {
            acc[i][2 * j] = fmaf(a[i], bw.x, acc[i][2 * j]);
            acc[i][2 * j + 1] = fmaf(a[i], bw.y, acc[i][2 * j + 1]);
        }
    }
}

// Stream one 32-row strip of B through a double buffer while staging the matching input columns.
template <bool BWD = false>
__device__ __forceinline__ void tile_gemm(float* tile, const float* __restrict__ bmat, int r0, int lane,
                                          const Slice& x, Slice& acc, const float* t = nullptr,
                                          float* dz = nullptr, int rows = 0) {
    float* weights = tile + 64 * STRIDE;
    auto load = [&](int c) {
        float* dst = weights + (c & 1) * 32 * HIDDEN;
#pragma unroll
        for (int j = 0; j < COLS; ++j) {
            const int col = (threadIdx.x % 16) * 4 + (j % 5) * 64;
            const int row = threadIdx.x / 16 + 16 * (j / 5);
            __pipeline_memcpy_async(dst + row * HIDDEN + col, bmat + unit(row, c) * HIDDEN + col, 16);
        }
        __pipeline_commit();
    };
    load(0);
#pragma unroll
    for (int i = 0; i < ROWS_PER_THREAD; ++i)
#pragma unroll
        for (int c = 0; c < COLS; ++c) acc[i][c] = 0.0f;
#pragma unroll 1
    for (int pair = 0; pair < COLS / 2; ++pair) {
        load(2 * pair + 1);
        float4* dst_a = reinterpret_cast<float4*>(tile + lane * STRIDE + r0);
        float4* dst_b = reinterpret_cast<float4*>(tile + (lane + 32) * STRIDE + r0);
        // The unrolled selection keeps x in registers even though pair is dynamic.
        float a[ROWS_PER_THREAD], b[ROWS_PER_THREAD];
#pragma unroll
        for (int j = 0; j < COLS / 2; ++j) {
            if (pair == j) {
#pragma unroll
                for (int i = 0; i < ROWS_PER_THREAD; ++i) {
                    a[i] = x[i][2 * j];
                    b[i] = x[i][2 * j + 1];
                }
            }
        }
        // Form just this pair of tanh derivatives to avoid keeping a third full slice live.
        if constexpr (BWD) {
#pragma unroll
            for (int i = 0; i < ROWS_PER_THREAD; ++i) {
                if (r0 + i < rows) {
                    const int index = (r0 + i) * HIDDEN / 2 + lane + 32 * pair;
                    const float2 v = __ldg(reinterpret_cast<const float2*>(t) + index);
                    a[i] *= 1.0f - v.x * v.x;
                    b[i] *= 1.0f - v.y * v.y;
                    reinterpret_cast<float2*>(dz)[index] = make_float2(a[i], b[i]);
                }
            }
        }
        dst_a[0] = make_float4(a[0], a[1], a[2], a[3]);
        dst_a[1] = make_float4(a[4], a[5], a[6], a[7]);
        dst_b[0] = make_float4(b[0], b[1], b[2], b[3]);
        dst_b[1] = make_float4(b[4], b[5], b[6], b[7]);
        __pipeline_wait_prior(1);
        __syncthreads();
#pragma unroll 16
        for (int l = 0; l < 32; ++l) rank1(tile + l * STRIDE + r0, weights + l * HIDDEN, lane, acc);
        __syncthreads();
        if (pair + 1 < COLS / 2) load(2 * pair + 2); else __pipeline_commit();
        __pipeline_wait_prior(1);
        __syncthreads();
#pragma unroll 16
        for (int l = 32; l < 64; ++l) rank1(tile + l * STRIDE + r0, weights + l * HIDDEN, lane, acc);
        __syncthreads();
    }
}

// Sum each of the 32 per-lane partials over the warp; lane j returns sum j.
__device__ __forceinline__ float warp_sums(float (&partial)[ROWS_PER_THREAD * OUTPUTS], int lane) {
#pragma unroll
    for (int j = 0; j < ROWS_PER_THREAD * OUTPUTS; ++j)
#pragma unroll
        for (int offset = 16; offset; offset >>= 1) partial[j] += __shfl_xor_sync(0xffffffffu, partial[j], offset);
    float mine = 0.0f;
#pragma unroll
    for (int j = 0; j < ROWS_PER_THREAD * OUTPUTS; ++j) mine = lane == j ? partial[j] : mine;
    return mine;
}

// Layouts: x [rows, 4]; w0 [mlps, 4, H]; b0 [mlps, H]; w [layers, mlps, H, H]; b [layers, mlps, H]; wo [mlps, H, 4];
// bo [mlps, 4]; out [rows, mlps, 4]; h_in [layers, mlps, rows, H] holds each residual layer's input and
// saved_t [layers, mlps, rows, H] each residual layer's tanh output.
template <bool SAVE>
__global__ __launch_bounds__(THREADS, 1) void forward_kernel(
    const float* __restrict__ x, const float* __restrict__ w0, const float* __restrict__ b0,
    const float* __restrict__ w, const float* __restrict__ b, const float* __restrict__ wo,
    const float* __restrict__ bo, const int* __restrict__ valid, float* __restrict__ out, float* __restrict__ h_in,
    float* __restrict__ saved_t, int rows, int mlps, int layers) {
    extern __shared__ float4 shared[];
    float* tile = reinterpret_cast<float*>(shared);
    const int m = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int r0 = warp * ROWS_PER_THREAD, row0 = blockIdx.x * ROWS + r0;
    if (blockIdx.x * ROWS >= *valid) {
#pragma unroll
        for (int i = 0; i < ROWS_PER_THREAD; ++i) {
            if (row0 + i >= rows) continue;
            if (lane < OUTPUTS) out[((row0 + i) * mlps + m) * OUTPUTS + lane] = 0.0f;
        }
        return;
    }

    Slice h, t;
    {
        float xi[ROWS_PER_THREAD][FEATURES];
#pragma unroll
        for (int i = 0; i < ROWS_PER_THREAD; ++i)
#pragma unroll
            for (int f = 0; f < FEATURES; ++f) xi[i][f] = row0 + i < rows ? x[(row0 + i) * FEATURES + f] : 0.0f;
#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            const int n = unit(lane, c);
            float wf[FEATURES];
#pragma unroll
            for (int f = 0; f < FEATURES; ++f) wf[f] = w0[(m * FEATURES + f) * HIDDEN + n];
            const float bias = b0[m * HIDDEN + n];
#pragma unroll
            for (int i = 0; i < ROWS_PER_THREAD; ++i) {
                float z = bias;
#pragma unroll
                for (int f = 0; f < FEATURES; ++f) z = fmaf(xi[i][f], wf[f], z);
                h[i][c] = tanhf(z);
            }
        }
    }
    for (int layer = 0;; ++layer) {
        if (SAVE) {
#pragma unroll
            for (int i = 0; i < ROWS_PER_THREAD; ++i) {
                if (row0 + i >= rows) continue;
                if (layer < layers) store_row(h_in + ((size_t(layer) * mlps + m) * rows + row0 + i) * HIDDEN, lane, h[i]);
                if (layer) store_row(saved_t + ((size_t(layer - 1) * mlps + m) * rows + row0 + i) * HIDDEN, lane, t[i]);
            }
        }
        if (layer == layers) break;
        tile_gemm(tile, w + (size_t(layer) * mlps + m) * HIDDEN * HIDDEN, r0, lane, h, t);
#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            const float bias = b[(layer * mlps + m) * HIDDEN + unit(lane, c)];
#pragma unroll
            for (int i = 0; i < ROWS_PER_THREAD; ++i) {
                t[i][c] = tanhf(t[i][c] + bias);
                h[i][c] += t[i][c];
            }
        }
    }

    // Output layer: per-lane partial dot products over the lane's 10 columns, then a sum over the warp.
    float partial[ROWS_PER_THREAD * OUTPUTS] = {};
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
        const int n = unit(lane, c);
#pragma unroll
        for (int o = 0; o < OUTPUTS; ++o) {
            const float wv = wo[(m * HIDDEN + n) * OUTPUTS + o];
#pragma unroll
            for (int i = 0; i < ROWS_PER_THREAD; ++i)
                partial[i * OUTPUTS + o] = fmaf(h[i][c], wv, partial[i * OUTPUTS + o]);
        }
    }
    const float mine = warp_sums(partial, lane);
    const int i = lane / OUTPUTS, o = lane % OUTPUTS;
    if (row0 + i < rows) out[((row0 + i) * mlps + m) * OUTPUTS + o] = mine + bo[m * OUTPUTS + o];
}

// Reduce a warp's contributions to an end-layer gradient over the eight warps of the row tile.
template <int N>
__device__ __forceinline__ void reduce_end(float* tile, float* out, const float (&v)[N][COLS]) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
#pragma unroll
    for (int j = 0; j < N; ++j) store_row(tile + (warp * N + j) * HIDDEN, lane, v[j]);
    __syncthreads();
    for (int u = threadIdx.x; u < N * HIDDEN; u += THREADS) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < THREADS / 32; ++w) sum += tile[w * N * HIDDEN + u];
        out[u] = sum;
    }
    __syncthreads();
}

// Reverse chain. gout [rows, mlps, 4]; wt [layers, mlps, H, H] holds each hidden kernel transposed. Pre-activation
// gradients go to dz_res [layers, mlps, rows, H]. end_grads stores partial dW0, db0, dWo^T by tile and MLP.
__global__ __launch_bounds__(THREADS, 1) void backward_kernel(
    const float* __restrict__ gout, const float* __restrict__ x, const float* __restrict__ w0, const float* __restrict__ wt,
    const float* __restrict__ wo, const float* __restrict__ h_in, const float* __restrict__ saved_t,
    const int* __restrict__ valid, float* __restrict__ dz_res, float* __restrict__ end_grads, float* __restrict__ dx,
    int rows, int mlps, int layers) {
    extern __shared__ float4 shared[];
    float* tile = reinterpret_cast<float*>(shared);
    const int m = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int r0 = warp * ROWS_PER_THREAD, row0 = blockIdx.x * ROWS + r0;
    constexpr int END_SIZE = (FEATURES + 1 + OUTPUTS) * HIDDEN;
    float* end = end_grads + (blockIdx.x * mlps + m) * END_SIZE;
    if (blockIdx.x * ROWS >= *valid) {
        for (int u = threadIdx.x; u < END_SIZE; u += THREADS) end[u] = 0.0f;
#pragma unroll
        for (int i = 0; i < ROWS_PER_THREAD; ++i) {
            if (row0 + i >= rows) continue;
            if (lane < FEATURES) dx[(size_t(m) * rows + row0 + i) * FEATURES + lane] = 0.0f;
        }
        return;
    }

    Slice g;
    {
        float go[ROWS_PER_THREAD][OUTPUTS];
#pragma unroll
        for (int i = 0; i < ROWS_PER_THREAD; ++i)
#pragma unroll
            for (int o = 0; o < OUTPUTS; ++o)
                go[i][o] = row0 + i < rows ? gout[((row0 + i) * mlps + m) * OUTPUTS + o] : 0.0f;
#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            float wv[OUTPUTS];
#pragma unroll
            for (int o = 0; o < OUTPUTS; ++o) wv[o] = wo[(m * HIDDEN + unit(lane, c)) * OUTPUTS + o];
#pragma unroll
            for (int i = 0; i < ROWS_PER_THREAD; ++i) {
                float s = 0.0f;
#pragma unroll
                for (int o = 0; o < OUTPUTS; ++o) s = fmaf(go[i][o], wv[o], s);
                g[i][c] = s;
            }
        }
    }
    // The final hidden state is the last residual input plus its tanh output.
    float dw_out[OUTPUTS][COLS] = {};
#pragma unroll
    for (int i = 0; i < ROWS_PER_THREAD; ++i) {
        if (row0 + i >= rows) continue;
        const size_t off = ((size_t(layers - 1) * mlps + m) * rows + row0 + i) * HIDDEN;
        float h[COLS], tv[COLS];
        load_row(h_in + off, lane, h);
        load_row(saved_t + off, lane, tv);
#pragma unroll
        for (int o = 0; o < OUTPUTS; ++o) {
            const float go = gout[((row0 + i) * mlps + m) * OUTPUTS + o];
#pragma unroll
            for (int c = 0; c < COLS; ++c) dw_out[o][c] = fmaf(h[c] + tv[c], go, dw_out[o][c]);
        }
    }
    reduce_end(tile, end + (FEATURES + 1) * HIDDEN, dw_out);
    for (int layer = layers; layer > 0; --layer) {
        const size_t index = size_t(layer - 1) * mlps + m;
        const size_t off = (index * rows + blockIdx.x * ROWS) * HIDDEN;
        Slice acc;
        tile_gemm<true>(tile, wt + index * HIDDEN * HIDDEN, r0, lane, g, acc, saved_t + off, dz_res + off,
                        rows - int(blockIdx.x) * ROWS);
#pragma unroll
        for (int i = 0; i < ROWS_PER_THREAD; ++i)
#pragma unroll
            for (int c = 0; c < COLS; ++c) g[i][c] += acc[i][c];
    }

    Slice d;
#pragma unroll
    for (int i = 0; i < ROWS_PER_THREAD; ++i) {
        float tv[COLS] = {};
        if (row0 + i < rows) load_row(h_in + (size_t(m) * rows + row0 + i) * HIDDEN, lane, tv);
#pragma unroll
        for (int c = 0; c < COLS; ++c) d[i][c] = g[i][c] * (1.0f - tv[c] * tv[c]);
    }

    float dw_in[FEATURES + 1][COLS] = {};
#pragma unroll
    for (int i = 0; i < ROWS_PER_THREAD; ++i) {
        if (row0 + i >= rows) continue;
#pragma unroll
        for (int f = 0; f < FEATURES; ++f) {
            const float xf = x[(row0 + i) * FEATURES + f];
#pragma unroll
            for (int c = 0; c < COLS; ++c) dw_in[f][c] = fmaf(xf, d[i][c], dw_in[f][c]);
        }
#pragma unroll
        for (int c = 0; c < COLS; ++c) dw_in[FEATURES][c] += d[i][c];
    }
    reduce_end(tile, end, dw_in);

    float partial[ROWS_PER_THREAD * FEATURES] = {};
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
#pragma unroll
        for (int f = 0; f < FEATURES; ++f) {
            const float wv = w0[(m * FEATURES + f) * HIDDEN + unit(lane, c)];
#pragma unroll
            for (int i = 0; i < ROWS_PER_THREAD; ++i)
                partial[i * FEATURES + f] = fmaf(d[i][c], wv, partial[i * FEATURES + f]);
        }
    }
    const float mine = warp_sums(partial, lane);
    const int i = lane / FEATURES, f = lane % FEATURES;
    if (row0 + i < rows) dx[(size_t(m) * rows + row0 + i) * FEATURES + f] = mine;
}


// Weight gradient of every residual layer: partial[split, pair] = h_in[pair, chunk rows]^T @ dz_res[pair, chunk rows],
// pair = layer * mlps + m, over the valid rows split into gridDim.y chunks. A block owns 64 input units (an i tile) of
// one pair and one chunk of rows. Stage 64 values of h_in and all 320 dz values per row for reuse across warps.
// Keep the split boundaries on 32-row multiples so each partial has the same accumulation order.
constexpr int KC = 16, I_TILES = HIDDEN / ROWS, W_STRIDE = ROWS + HIDDEN, SPLIT_ALIGN = 32;
constexpr size_t WGRAD_SMEM = sizeof(float) * 2 * KC * W_STRIDE;

__global__ __launch_bounds__(THREADS, 1) void wgrad_kernel(
    const float* __restrict__ h_in, const float* __restrict__ dz, const int* __restrict__ valid,
    float* __restrict__ partial, float* __restrict__ bias_partial, int rows, int pairs) {
    extern __shared__ float4 shared[];
    float* stages = reinterpret_cast<float*>(shared);
    const int i0 = blockIdx.x * ROWS, split = blockIdx.y, pair = blockIdx.z;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, r0 = warp * ROWS_PER_THREAD;
    const int n = min(rows, *valid), chunk = ((n + gridDim.y - 1) / gridDim.y + SPLIT_ALIGN - 1) / SPLIT_ALIGN * SPLIT_ALIGN;
    const int r_begin = split * chunk, r_end = min(n, r_begin + chunk);
    const bool bias_block = blockIdx.x == 0;
    const float* a = h_in + size_t(pair) * rows * HIDDEN + i0;
    const float* bmat = dz + size_t(pair) * rows * HIDDEN;
    const int load_row = threadIdx.x / 16, load_col = (threadIdx.x % 16) * 4;

    auto load = [&](int start, int buffer) {
        const int row = start + load_row;
        if (row < r_end) {
            float* dst = stages + (buffer * KC + load_row) * W_STRIDE + load_col;
            const size_t offset = size_t(row) * HIDDEN + load_col;
            __pipeline_memcpy_async(dst, a + offset, 16);
#pragma unroll
            for (int j = 0; j < I_TILES; ++j)
                __pipeline_memcpy_async(dst + ROWS + j * ROWS, bmat + offset + j * ROWS, 16);
        }
        __pipeline_commit();
    };

    Slice acc;
    float bias[COLS] = {};
#pragma unroll
    for (int i = 0; i < ROWS_PER_THREAD; ++i)
#pragma unroll
        for (int c = 0; c < COLS; ++c) acc[i][c] = 0.0f;
    if (r_begin < r_end) load(r_begin, 0);
    for (int start = r_begin, buffer = 0; start < r_end; start += KC, buffer ^= 1) {
        if (start + KC < r_end) load(start + KC, buffer ^ 1); else __pipeline_commit();
        __pipeline_wait_prior(1);
        __syncthreads();
        const float* tile = stages + buffer * KC * W_STRIDE;
        const int count = min(KC, r_end - start);
#pragma unroll 16
        for (int k = 0; k < count; ++k)
            rank1(tile + k * W_STRIDE + r0, tile + k * W_STRIDE + ROWS, lane, acc);
        if (bias_block)
            for (int k = warp; k < count; k += THREADS / 32)
#pragma unroll
                for (int j = 0; j < COLS / 2; ++j) {
                    const float2 p = pair_of<true>(tile + k * W_STRIDE + ROWS, lane, j);
                    bias[2 * j] += p.x;
                    bias[2 * j + 1] += p.y;
                }
        __syncthreads();
    }
    float* out = partial + ((size_t(split) * pairs + pair) * HIDDEN + i0 + r0) * HIDDEN;
#pragma unroll
    for (int i = 0; i < ROWS_PER_THREAD; ++i) store_row(out + i * HIDDEN, lane, acc[i]);
    if (bias_block) {  // the warps' sums meet in the free staging buffer
        store_row(stages + warp * HIDDEN, lane, bias);
        __syncthreads();
        for (int u = threadIdx.x; u < HIDDEN; u += THREADS) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < THREADS / 32; ++w) sum += stages[w * HIDDEN + u];
            bias_partial[(size_t(split) * pairs + pair) * HIDDEN + u] = sum;
        }
    }
}

static ffi::Error launched() {
    const cudaError_t error = cudaGetLastError();
    return error == cudaSuccess ? ffi::Error::Success() : ffi::Error::Internal(cudaGetErrorString(error));
}

template <bool SAVE>
ffi::Error forward(cudaStream_t stream, ffi::Buffer<ffi::F32> x, ffi::Buffer<ffi::F32> w0, ffi::Buffer<ffi::F32> b0,
                   ffi::Buffer<ffi::F32> w, ffi::Buffer<ffi::F32> b, ffi::Buffer<ffi::F32> wo,
                   ffi::Buffer<ffi::F32> bo, ffi::Buffer<ffi::S32> valid, ffi::Result<ffi::Buffer<ffi::F32>> out,
                   float* h_in, float* saved_t) {
    const auto wd = w.dimensions();
    if (x.dimensions().back() != FEATURES || wd.size() != 4 || wd[2] != HIDDEN || wd[3] != HIDDEN)
        return ffi::Error::InvalidArgument("fused multiplier expects 4 features and width 320");
    const int rows = x.dimensions()[0], layers = wd[0], mlps = wd[1];
    auto kernel = forward_kernel<SAVE>;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    kernel<<<dim3((rows + ROWS - 1) / ROWS, mlps), THREADS, SMEM, stream>>>(
        x.typed_data(), w0.typed_data(), b0.typed_data(), w.typed_data(), b.typed_data(), wo.typed_data(),
        bo.typed_data(), valid.typed_data(), out->typed_data(), h_in, saved_t, rows, mlps, layers);
    return launched();
}

ffi::Error forward_only(cudaStream_t stream, ffi::Buffer<ffi::F32> x, ffi::Buffer<ffi::F32> w0,
                        ffi::Buffer<ffi::F32> b0, ffi::Buffer<ffi::F32> w, ffi::Buffer<ffi::F32> b,
                        ffi::Buffer<ffi::F32> wo, ffi::Buffer<ffi::F32> bo, ffi::Buffer<ffi::S32> valid,
                        ffi::Result<ffi::Buffer<ffi::F32>> out) {
    return forward<false>(stream, x, w0, b0, w, b, wo, bo, valid, out, nullptr, nullptr);
}

ffi::Error forward_saving(cudaStream_t stream, ffi::Buffer<ffi::F32> x, ffi::Buffer<ffi::F32> w0,
                          ffi::Buffer<ffi::F32> b0, ffi::Buffer<ffi::F32> w, ffi::Buffer<ffi::F32> b,
                          ffi::Buffer<ffi::F32> wo, ffi::Buffer<ffi::F32> bo, ffi::Buffer<ffi::S32> valid,
                          ffi::Result<ffi::Buffer<ffi::F32>> out, ffi::Result<ffi::Buffer<ffi::F32>> h_in,
                          ffi::Result<ffi::Buffer<ffi::F32>> saved_t) {
    return forward<true>(stream, x, w0, b0, w, b, wo, bo, valid, out, h_in->typed_data(),
                         saved_t->typed_data());
}

ffi::Error backward(cudaStream_t stream, ffi::Buffer<ffi::F32> gout, ffi::Buffer<ffi::F32> x, ffi::Buffer<ffi::F32> w0,
                    ffi::Buffer<ffi::F32> wt, ffi::Buffer<ffi::F32> wo, ffi::Buffer<ffi::F32> h_in,
                    ffi::Buffer<ffi::F32> saved_t, ffi::Buffer<ffi::S32> valid,
                    ffi::Result<ffi::Buffer<ffi::F32>> dz_res, ffi::Result<ffi::Buffer<ffi::F32>> end_grads,
                    ffi::Result<ffi::Buffer<ffi::F32>> dx) {
    const auto wd = wt.dimensions();
    const int rows = gout.dimensions()[0], layers = wd[0], mlps = wd[1];
    cudaFuncSetAttribute(backward_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    backward_kernel<<<dim3((rows + ROWS - 1) / ROWS, mlps), THREADS, SMEM, stream>>>(
        gout.typed_data(), x.typed_data(), w0.typed_data(), wt.typed_data(), wo.typed_data(), h_in.typed_data(),
        saved_t.typed_data(), valid.typed_data(), dz_res->typed_data(), end_grads->typed_data(), dx->typed_data(),
        rows, mlps, layers);
    return launched();
}


ffi::Error wgrad(cudaStream_t stream, ffi::Buffer<ffi::F32> h_in, ffi::Buffer<ffi::F32> dz,
                 ffi::Buffer<ffi::S32> valid, ffi::Result<ffi::Buffer<ffi::F32>> partial,
                 ffi::Result<ffi::Buffer<ffi::F32>> bias_partial) {
    const auto hd = h_in.dimensions();
    const int pairs = hd[0] * hd[1], rows = hd[2], splits = partial->dimensions()[0];
    cudaFuncSetAttribute(wgrad_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, WGRAD_SMEM);
    wgrad_kernel<<<dim3(I_TILES, splits, pairs), THREADS, WGRAD_SMEM, stream>>>(
        h_in.typed_data(), dz.typed_data(), valid.typed_data(), partial->typed_data(), bias_partial->typed_data(),
        rows, pairs);
    return launched();
}

#define F32_ARG Arg<ffi::Buffer<ffi::F32>>()
#define S32_ARG Arg<ffi::Buffer<ffi::S32>>()
#define F32_RET Ret<ffi::Buffer<ffi::F32>>()
#define BIND ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
#define FORWARD_ARGS BIND.F32_ARG.F32_ARG.F32_ARG.F32_ARG.F32_ARG.F32_ARG.F32_ARG.S32_ARG.F32_RET

XLA_FFI_DEFINE_HANDLER_SYMBOL(dno_mlp_forward, forward_only, FORWARD_ARGS, {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(dno_mlp_forward_saving, forward_saving, FORWARD_ARGS.F32_RET.F32_RET,
                              {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(dno_mlp_backward, backward,
                              BIND.F32_ARG.F32_ARG.F32_ARG.F32_ARG.F32_ARG.F32_ARG.F32_ARG.S32_ARG.F32_RET.F32_RET.F32_RET,
                              {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(dno_mlp_wgrad, wgrad, BIND.F32_ARG.F32_ARG.S32_ARG.F32_RET.F32_RET,
                              {ffi::Traits::kCmdBufferCompatible});
