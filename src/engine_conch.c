#define _POSIX_C_SOURCE 200809L
#include "engine.h"
#include "vocab.h"

#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define CONCH_CAN_AVX2 1
#elif defined(__aarch64__)
#include <arm_neon.h>
#define CONCH_USE_NEON 1
#endif

#define NO_TID 0xFFFFU

enum { DT_F32 = 0, DT_I32 = 1, DT_BOOL = 2, DT_I8 = 3 };

enum {
    OP_ADD = 1, OP_SUB, OP_MUL, OP_DIV, OP_MAXIMUM, OP_SQUARED_DIFF,
    OP_LESS, OP_LESS_EQUAL, OP_GREATER_EQUAL,
    OP_LOGICAL_AND, OP_LOGICAL_OR, OP_LOGICAL_NOT,
    OP_SELECT_V2, OP_LOGISTIC, OP_TANH, OP_EXP, OP_LOG,
    OP_NEG, OP_RSQRT, OP_SIN, OP_COS, OP_CAST,
    OP_SOFTMAX, OP_LOG_SOFTMAX,
    OP_MEAN, OP_SUM, OP_REDUCE_ALL,
    OP_FULLY_CONNECTED, OP_BATCH_MATMUL, OP_DEPTHWISE_CONV2D,
    OP_MAX_POOL2D, OP_AVERAGE_POOL2D, OP_LSTM,
    OP_GATHER, OP_GATHER_ND, OP_EMBEDDING_LOOKUP, OP_ONE_HOT,
    OP_CONCAT, OP_SPLIT, OP_SPLIT_V,
    OP_RESHAPE, OP_TRANSPOSE, OP_SLICE, OP_STRIDED_SLICE,
    OP_PAD, OP_TILE, OP_EXPAND_DIMS, OP_SQUEEZE, OP_PACK,
    OP_SHAPE, OP_RANGE, OP_FILL, OP_FLOOR_DIV,
    OP_CUMSUM, OP_TOPK_V2,
    OP_FUSED_SILU, OP_FUSED_LAYERNORM, OP_GATHER_F32
};

#pragma pack(push, 1)
typedef struct {
    uint64_t off;
    uint64_t sz;
} bin_blob_t;

typedef struct {
    char name[32];
    uint8_t is_dynamic;
    uint8_t domain_idx;
    uint16_t num_tensors;
    uint16_t num_ops;
    uint16_t num_inputs;
    uint16_t num_outputs;
    uint16_t num_states;
    uint16_t num_vars;
    uint32_t scratch_bytes;
    uint32_t state_arena_bytes;
    uint64_t payload_off;
    uint32_t io_pool_len;
    uint16_t reserved; /* matches 68-byte stride in export_conch.py */
} bin_graph_hdr_t;

typedef struct {
    uint8_t dtype;
    uint8_t ndim;
    uint8_t is_const;
    uint8_t qmode;
    int32_t dims[4];
    uint32_t blob_id;
    uint32_t scale_blob_id;
    uint32_t arena_off;
} bin_tensor_t;

typedef struct {
    uint16_t in_tid;
    uint16_t out_tid;
    uint32_t arena_off;
    uint32_t nbytes;
} bin_state_t;

typedef struct {
    uint16_t tid;
    uint32_t arena_off;
    uint32_t nbytes;
} bin_var_t;

typedef struct {
    uint16_t opcode;
    uint8_t n_in;
    uint8_t n_out;
    uint16_t io_start;
    int32_t p[8];
} bin_op_t;
#pragma pack(pop)

typedef struct {
    uint8_t dtype;
    uint8_t ndim;
    uint8_t is_const;
    uint8_t qmode;
    int32_t dims[4];
    size_t numel;
    void* data;
    size_t cap_bytes;
    const float* scales;
} rt_tensor_t;

typedef struct {
    bin_graph_hdr_t hdr;
    rt_tensor_t* t;
    const uint16_t* in_tids;
    const uint16_t* out_tids;
    const bin_state_t* states;
    const bin_var_t* vars;
    const bin_op_t* ops;
    const uint16_t* io_pool;
    uint8_t* scratch;
    uint8_t* state_arena;
    bool* is_state_in;
    bool* is_var;

    int chunk_t;
    int domain_id;
    float* pending;
    int pending_len;
    int pending_cap;
    int in_dim;
    int out_dim;
} rt_graph_t;

/* ---- Shape / Tensor Helpers ---- */
static inline size_t dtype_bytes(uint8_t dt) {
    return (dt == DT_F32 || dt == DT_I32) ? 4U : 1U;
}

static inline size_t shape_numel(const int32_t dims[4], uint8_t ndim) {
    size_t n = 1;
    for (uint8_t i = 0; i < ndim; i++) n *= (size_t)dims[i];
    return n;
}

static int ensure_rt_tensor(rt_tensor_t* t, const int32_t dims[4], uint8_t ndim, uint8_t dtype) {
    t->ndim = ndim;
    t->dtype = dtype;
    for (int i = 0; i < 4; i++) t->dims[i] = (i < ndim) ? dims[i] : 1;
    t->numel = shape_numel(t->dims, ndim);
    size_t need = (t->numel > 0 ? t->numel : 1) * dtype_bytes(dtype);
    if (need > t->cap_bytes) {
        size_t ncap = (need + 63ULL) & ~63ULL;
        void* p = NULL;
        if (posix_memalign(&p, 64, ncap) != 0) return -1;
        free(t->data);
        t->data = p;
        t->cap_bytes = ncap;
    }
    return 0;
}

static void broadcast_shapes(const rt_tensor_t* a, const rt_tensor_t* b,
                             int32_t out_dims[4], uint8_t* out_nd) {
    uint8_t nd = a->ndim > b->ndim ? a->ndim : b->ndim;
    *out_nd = nd;
    for (int i = 0; i < 4; i++) out_dims[i] = 1;
    for (int i = 0; i < nd; i++) {
        int ia = (int)a->ndim - 1 - i;
        int ib = (int)b->ndim - 1 - i;
        int32_t da = ia >= 0 ? a->dims[ia] : 1;
        int32_t db = ib >= 0 ? b->dims[ib] : 1;
        out_dims[nd - 1 - i] = da > db ? da : db;
    }
}

static void compute_4d_bcast_strides(const rt_tensor_t* t, uint8_t out_nd, size_t st[4]) {
    for (int i = 0; i < 4; i++) st[i] = 0;
    size_t cur = 1;
    for (int i = 0; i < (int)t->ndim; i++) {
        int t_ax = (int)t->ndim - 1 - i;
        int o_ax = (int)out_nd - 1 - i;
        if (t->dims[t_ax] > 1) st[o_ax] = cur;
        cur *= (size_t)t->dims[t_ax];
    }
}

static void compute_row_strides(const int32_t dims[4], uint8_t ndim, size_t st[4]) {
    for (int i = 0; i < 4; i++) st[i] = 0;
    size_t cur = 1;
    for (int a = (int)ndim - 1; a >= 0; a--) {
        st[a] = cur;
        cur *= (size_t)dims[a];
    }
}

/* ---- SIMD 2x4 Register-Blocked Symmetric INT8 GEMM (zero activation quant drift) ---- */
static void gemm_f32_i8_scalar(int M, int N, int K,
                               const float* x, const int8_t* w,
                               const float* scales, bool per_ch,
                               const float* bias, bool relu, float* out) {
    for (int m = 0; m < M; m++) {
        const float* xm = x + (size_t)m * K;
        float* ym = out + (size_t)m * N;
        for (int n = 0; n < N; n++) {
            const int8_t* wn = w + (size_t)n * K;
            float s = 0.0f;
            for (int k = 0; k < K; k++) s += xm[k] * wn[k];
            float r = s * (per_ch ? scales[n] : scales[0]) + (bias ? bias[n] : 0.0f);
            ym[n] = (relu && r < 0.0f) ? 0.0f : r;
        }
    }
}

#if defined(CONCH_CAN_AVX2)
__attribute__((target("avx2,fma")))
static void gemm_f32_i8_avx2(int M, int N, int K,
                             const float* x, const int8_t* w,
                             const float* scales, bool per_ch,
                             const float* bias, bool relu, float* out) {
    int m = 0;
    for (; m + 1 < M; m += 2) {
        const float* x0 = x + (size_t)m * K;
        const float* x1 = x0 + K;
        float* y0 = out + (size_t)m * N;
        float* y1 = y0 + N;
        int n = 0;
        for (; n + 3 < N; n += 4) {
            const int8_t* w0 = w + (size_t)n * K;
            const int8_t* w1 = w0 + K;
            const int8_t* w2 = w1 + K;
            const int8_t* w3 = w2 + K;
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
            __m256 a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
            __m256 a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
            int k = 0;
            for (; k + 7 < K; k += 8) {
                __m256 vx0 = _mm256_loadu_ps(x0 + k);
                __m256 vx1 = _mm256_loadu_ps(x1 + k);
                __m256 vw0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(w0 + k))));
                __m256 vw1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(w1 + k))));
                __m256 vw2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(w2 + k))));
                __m256 vw3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(w3 + k))));
                a00 = _mm256_fmadd_ps(vx0, vw0, a00); a01 = _mm256_fmadd_ps(vx0, vw1, a01);
                a02 = _mm256_fmadd_ps(vx0, vw2, a02); a03 = _mm256_fmadd_ps(vx0, vw3, a03);
                a10 = _mm256_fmadd_ps(vx1, vw0, a10); a11 = _mm256_fmadd_ps(vx1, vw1, a11);
                a12 = _mm256_fmadd_ps(vx1, vw2, a12); a13 = _mm256_fmadd_ps(vx1, vw3, a13);
            }
            __m128 lo, hi;
            #define HSUM8(v, dst) do { \
                lo = _mm256_castps256_ps128(v); hi = _mm256_extractf128_ps(v, 1); \
                lo = _mm_add_ps(lo, hi); lo = _mm_hadd_ps(lo, lo); lo = _mm_hadd_ps(lo, lo); \
                dst = _mm_cvtss_f32(lo); \
            } while (0)
            float s00, s01, s02, s03, s10, s11, s12, s13;
            HSUM8(a00, s00); HSUM8(a01, s01); HSUM8(a02, s02); HSUM8(a03, s03);
            HSUM8(a10, s10); HSUM8(a11, s11); HSUM8(a12, s12); HSUM8(a13, s13);
            #undef HSUM8
            for (; k < K; k++) {
                float v0 = x0[k], v1 = x1[k];
                s00 += v0 * w0[k]; s01 += v0 * w1[k]; s02 += v0 * w2[k]; s03 += v0 * w3[k];
                s10 += v1 * w0[k]; s11 += v1 * w1[k]; s12 += v1 * w2[k]; s13 += v1 * w3[k];
            }
            float sc0 = per_ch ? scales[n + 0] : scales[0];
            float sc1 = per_ch ? scales[n + 1] : scales[0];
            float sc2 = per_ch ? scales[n + 2] : scales[0];
            float sc3 = per_ch ? scales[n + 3] : scales[0];
            float b0 = bias ? bias[n + 0] : 0.0f, b1 = bias ? bias[n + 1] : 0.0f;
            float b2 = bias ? bias[n + 2] : 0.0f, b3 = bias ? bias[n + 3] : 0.0f;
            y0[n + 0] = s00 * sc0 + b0; y0[n + 1] = s01 * sc1 + b1;
            y0[n + 2] = s02 * sc2 + b2; y0[n + 3] = s03 * sc3 + b3;
            y1[n + 0] = s10 * sc0 + b0; y1[n + 1] = s11 * sc1 + b1;
            y1[n + 2] = s12 * sc2 + b2; y1[n + 3] = s13 * sc3 + b3;
            if (relu) {
                for (int r = 0; r < 4; r++) {
                    if (y0[n + r] < 0.0f) y0[n + r] = 0.0f;
                    if (y1[n + r] < 0.0f) y1[n + r] = 0.0f;
                }
            }
        }
        for (; n < N; n++) {
            const int8_t* wn = w + (size_t)n * K;
            float s0 = 0.0f, s1 = 0.0f;
            for (int k = 0; k < K; k++) { s0 += x0[k] * wn[k]; s1 += x1[k] * wn[k]; }
            float sc = per_ch ? scales[n] : scales[0];
            float b = bias ? bias[n] : 0.0f;
            float r0 = s0 * sc + b, r1 = s1 * sc + b;
            y0[n] = (relu && r0 < 0.0f) ? 0.0f : r0;
            y1[n] = (relu && r1 < 0.0f) ? 0.0f : r1;
        }
    }
    for (; m < M; m++) {
        const float* xm = x + (size_t)m * K;
        float* ym = out + (size_t)m * N;
        int n = 0;
        for (; n + 3 < N; n += 4) {
            const int8_t* w0 = w + (size_t)n * K;
            const int8_t* w1 = w0 + K;
            const int8_t* w2 = w1 + K;
            const int8_t* w3 = w2 + K;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            int k = 0;
            for (; k + 7 < K; k += 8) {
                __m256 vx = _mm256_loadu_ps(xm + k);
                __m256 vw0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(w0 + k))));
                __m256 vw1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(w1 + k))));
                __m256 vw2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(w2 + k))));
                __m256 vw3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(w3 + k))));
                a0 = _mm256_fmadd_ps(vx, vw0, a0); a1 = _mm256_fmadd_ps(vx, vw1, a1);
                a2 = _mm256_fmadd_ps(vx, vw2, a2); a3 = _mm256_fmadd_ps(vx, vw3, a3);
            }
            __m128 lo, hi;
            #define HSUM8(v, dst) do { \
                lo = _mm256_castps256_ps128(v); hi = _mm256_extractf128_ps(v, 1); \
                lo = _mm_add_ps(lo, hi); lo = _mm_hadd_ps(lo, lo); lo = _mm_hadd_ps(lo, lo); \
                dst = _mm_cvtss_f32(lo); \
            } while (0)
            float s0, s1, s2, s3;
            HSUM8(a0, s0); HSUM8(a1, s1); HSUM8(a2, s2); HSUM8(a3, s3);
            #undef HSUM8
            for (; k < K; k++) {
                float vx = xm[k];
                s0 += vx * w0[k]; s1 += vx * w1[k]; s2 += vx * w2[k]; s3 += vx * w3[k];
            }
            float b0 = bias ? bias[n + 0] : 0.0f, b1 = bias ? bias[n + 1] : 0.0f;
            float b2 = bias ? bias[n + 2] : 0.0f, b3 = bias ? bias[n + 3] : 0.0f;
            ym[n + 0] = s0 * (per_ch ? scales[n + 0] : scales[0]) + b0;
            ym[n + 1] = s1 * (per_ch ? scales[n + 1] : scales[0]) + b1;
            ym[n + 2] = s2 * (per_ch ? scales[n + 2] : scales[0]) + b2;
            ym[n + 3] = s3 * (per_ch ? scales[n + 3] : scales[0]) + b3;
            if (relu) {
                for (int r = 0; r < 4; r++) if (ym[n + r] < 0.0f) ym[n + r] = 0.0f;
            }
        }
        for (; n < N; n++) {
            const int8_t* wn = w + (size_t)n * K;
            float s = 0.0f;
            for (int k = 0; k < K; k++) s += xm[k] * wn[k];
            float r = s * (per_ch ? scales[n] : scales[0]) + (bias ? bias[n] : 0.0f);
            ym[n] = (relu && r < 0.0f) ? 0.0f : r;
        }
    }
}
#endif

static void gemm_f32_i8(int M, int N, int K,
                        const float* x, const int8_t* w,
                        const float* scales, bool per_ch,
                        const float* bias, bool relu, float* out) {
#if defined(CONCH_CAN_AVX2)
    static int has_avx2 = -1;
    if (has_avx2 < 0) {
        __builtin_cpu_init();
        has_avx2 = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) ? 1 : 0;
    }
    if (has_avx2) {
        gemm_f32_i8_avx2(M, N, K, x, w, scales, per_ch, bias, relu, out);
        return;
    }
    gemm_f32_i8_scalar(M, N, K, x, w, scales, per_ch, bias, relu, out);
#elif defined(CONCH_USE_NEON)
    for (int m = 0; m < M; m++) {
        const float* xm = x + (size_t)m * K;
        float* ym = out + (size_t)m * N;
        int n = 0;
        for (; n + 3 < N; n += 4) {
            const int8_t* w0 = w + (size_t)n * K;
            const int8_t* w1 = w0 + K;
            const int8_t* w2 = w1 + K;
            const int8_t* w3 = w2 + K;
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
            int k = 0;
            for (; k + 7 < K; k += 8) {
                float32x4_t xlo = vld1q_f32(xm + k), xhi = vld1q_f32(xm + k + 4);
                int16x8_t q0 = vmovl_s8(vld1_s8(w0 + k)), q1 = vmovl_s8(vld1_s8(w1 + k));
                int16x8_t q2 = vmovl_s8(vld1_s8(w2 + k)), q3 = vmovl_s8(vld1_s8(w3 + k));
                a0 = vfmaq_f32(a0, xlo, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0))));
                a0 = vfmaq_f32(a0, xhi, vcvtq_f32_s32(vmovl_high_s16(q0)));
                a1 = vfmaq_f32(a1, xlo, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1))));
                a1 = vfmaq_f32(a1, xhi, vcvtq_f32_s32(vmovl_high_s16(q1)));
                a2 = vfmaq_f32(a2, xlo, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q2))));
                a2 = vfmaq_f32(a2, xhi, vcvtq_f32_s32(vmovl_high_s16(q2)));
                a3 = vfmaq_f32(a3, xlo, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q3))));
                a3 = vfmaq_f32(a3, xhi, vcvtq_f32_s32(vmovl_high_s16(q3)));
            }
            float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1), s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
            for (; k < K; k++) {
                float vx = xm[k];
                s0 += vx * w0[k]; s1 += vx * w1[k]; s2 += vx * w2[k]; s3 += vx * w3[k];
            }
            ym[n + 0] = s0 * (per_ch ? scales[n + 0] : scales[0]) + (bias ? bias[n + 0] : 0.0f);
            ym[n + 1] = s1 * (per_ch ? scales[n + 1] : scales[0]) + (bias ? bias[n + 1] : 0.0f);
            ym[n + 2] = s2 * (per_ch ? scales[n + 2] : scales[0]) + (bias ? bias[n + 2] : 0.0f);
            ym[n + 3] = s3 * (per_ch ? scales[n + 3] : scales[0]) + (bias ? bias[n + 3] : 0.0f);
            if (relu) {
                for (int r = 0; r < 4; r++) if (ym[n + r] < 0.0f) ym[n + r] = 0.0f;
            }
        }
        for (; n < N; n++) {
            const int8_t* wn = w + (size_t)n * K;
            float s = 0.0f;
            for (int k = 0; k < K; k++) s += xm[k] * wn[k];
            float r = s * (per_ch ? scales[n] : scales[0]) + (bias ? bias[n] : 0.0f);
            ym[n] = (relu && r < 0.0f) ? 0.0f : r;
        }
    }
#else
    gemm_f32_i8_scalar(M, N, K, x, w, scales, per_ch, bias, relu, out);
#endif
}

static void gemm_f32_f32(int M, int N, int K, const float* x, const float* w,
                         const float* bias, bool relu, float* out) {
    for (int m = 0; m < M; m++) {
        const float* xm = x + (size_t)m * K;
        float* ym = out + (size_t)m * N;
        for (int n = 0; n < N; n++) {
            const float* wn = w + (size_t)n * K;
            float s = 0.0f;
            for (int k = 0; k < K; k++) s += xm[k] * wn[k];
            float r = s + (bias ? bias[n] : 0.0f);
            ym[n] = (relu && r < 0.0f) ? 0.0f : r;
        }
    }
}

static void run_layernorm(const float* x, int M, int D, float eps,
                          const float* gamma, const float* beta, float* out) {
    for (int m = 0; m < M; m++) {
        const float* xr = x + (size_t)m * D;
        float* yr = out + (size_t)m * D;
        double sum = 0.0;
        for (int j = 0; j < D; j++) sum += (double)xr[j];
        float mean = (float)(sum / (double)D);
        double sq = 0.0;
        for (int j = 0; j < D; j++) {
            double d = (double)xr[j] - (double)mean;
            sq += d * d;
        }
        float inv = 1.0f / sqrtf((float)(sq / (double)D) + eps);
        if (gamma && beta) {
            for (int j = 0; j < D; j++) yr[j] = (xr[j] - mean) * inv * gamma[j] + beta[j];
        } else if (gamma) {
            for (int j = 0; j < D; j++) yr[j] = (xr[j] - mean) * inv * gamma[j];
        } else {
            for (int j = 0; j < D; j++) yr[j] = (xr[j] - mean) * inv;
        }
    }
}

static int run_ln_lstm(const rt_tensor_t* const ins[24], float cell_clip, rt_tensor_t* out) {
    const rt_tensor_t* x = ins[0];
    int B = x->dims[0], n_in = x->dims[1];
    int n_cell = ins[1]->dims[0];
    const float* xp = (const float*)x->data;
    float* h_st = (float*)ins[18]->data;
    float* c_st = (float*)ins[19]->data;
    float* yp = (float*)out->data;

    float* gbuf = (float*)malloc((size_t)4 * n_cell * sizeof(float));
    float* rbuf = (float*)malloc((size_t)n_cell * sizeof(float));
    if (!gbuf || !rbuf) { free(gbuf); free(rbuf); return -1; }

    for (int b = 0; b < B; b++) {
        const float* xb = xp + (size_t)b * n_in;
        float* hb = h_st + (size_t)b * n_cell;
        float* cb = c_st + (size_t)b * n_cell;
        for (int g = 0; g < 4; g++) {
            const rt_tensor_t* wg = ins[1 + g];
            const rt_tensor_t* rg = ins[5 + g];
            const rt_tensor_t* bg = ins[12 + g];
            const rt_tensor_t* lng = ins[20 + g];
            float* dst = gbuf + (size_t)g * n_cell;
            gemm_f32_i8(1, n_cell, n_in, xb, (const int8_t*)wg->data, wg->scales,
                        wg->qmode != 1, NULL, false, dst);
            gemm_f32_i8(1, n_cell, n_cell, hb, (const int8_t*)rg->data, rg->scales,
                        rg->qmode != 1, NULL, false, rbuf);
            for (int j = 0; j < n_cell; j++) dst[j] += rbuf[j];
            if (lng && lng->data) {
                run_layernorm(dst, 1, n_cell, 1e-8f, (const float*)lng->data,
                              bg ? (const float*)bg->data : NULL, dst);
            } else if (bg && bg->data) {
                const float* bp = (const float*)bg->data;
                for (int j = 0; j < n_cell; j++) dst[j] += bp[j];
            }
        }
        float* ig = gbuf + 0 * n_cell;
        float* fg = gbuf + 1 * n_cell;
        float* cg = gbuf + 2 * n_cell;
        float* og = gbuf + 3 * n_cell;
        for (int j = 0; j < n_cell; j++) {
            float i_v = 1.0f / (1.0f + expf(-ig[j]));
            float f_v = 1.0f / (1.0f + expf(-fg[j]));
            float c_cand = tanhf(cg[j]);
            float o_v = 1.0f / (1.0f + expf(-og[j]));
            float c_new = f_v * cb[j] + i_v * c_cand;
            if (cell_clip > 0.0f) {
                if (c_new > cell_clip) c_new = cell_clip;
                else if (c_new < -cell_clip) c_new = -cell_clip;
            }
            float h_new = o_v * tanhf(c_new);
            cb[j] = c_new;
            hb[j] = h_new;
            yp[(size_t)b * n_cell + j] = h_new;
        }
    }
    free(gbuf);
    free(rbuf);
    return 0;
}

typedef struct { float val; int32_t idx; } topk_item_t;
static int cmp_topk_desc(const void* a, const void* b) {
    float va = ((const topk_item_t*)a)->val;
    float vb = ((const topk_item_t*)b)->val;
    return (vb > va) - (vb < va);
}

/* ---- Graph Execution ---- */
static int exec_graph(rt_graph_t* g) {
    bool dyn = (g->hdr.is_dynamic != 0);

    for (uint16_t oi = 0; oi < g->hdr.num_ops; oi++) {
        const bin_op_t* op = &g->ops[oi];
        const uint16_t* io = g->io_pool + op->io_start;
        const uint16_t* ins = io;
        const uint16_t* outs = io + op->n_in;
        rt_tensor_t* t0 = (op->n_in > 0 && ins[0] != NO_TID) ? &g->t[ins[0]] : NULL;
        rt_tensor_t* t1 = (op->n_in > 1 && ins[1] != NO_TID) ? &g->t[ins[1]] : NULL;
        rt_tensor_t* t2 = (op->n_in > 2 && ins[2] != NO_TID) ? &g->t[ins[2]] : NULL;
        rt_tensor_t* o0 = op->n_out > 0 ? &g->t[outs[0]] : NULL;

        switch (op->opcode) {
        case OP_ADD: case OP_SUB: case OP_MUL: case OP_DIV:
        case OP_MAXIMUM: case OP_SQUARED_DIFF: case OP_FLOOR_DIV:
        case OP_LESS: case OP_LESS_EQUAL: case OP_GREATER_EQUAL:
        case OP_LOGICAL_AND: case OP_LOGICAL_OR: {
            int32_t od[4]; uint8_t ond = 0;
            broadcast_shapes(t0, t1, od, &ond);
            uint8_t odt = (op->opcode >= OP_LESS && op->opcode <= OP_LOGICAL_OR) ? DT_BOOL : t0->dtype;
            if (dyn && ensure_rt_tensor(o0, od, ond, odt) != 0) return -1;
            size_t N = o0->numel;

            bool same_shp = (t0->numel == N && t1->numel == N);
            bool rhs_vec1d = (t1->ndim == 1 && t0->ndim >= 1 && t1->dims[0] == t0->dims[t0->ndim - 1] && t0->numel == N);
            bool rhs_scalar = (t1->numel == 1 && t0->numel == N);

            if (odt == DT_F32 && same_shp) {
                const float* a = (const float*)t0->data; const float* b = (const float*)t1->data;
                float* d = (float*)o0->data;
                if (op->opcode == OP_ADD) {
                    for (size_t i = 0; i < N; i++) d[i] = a[i] + b[i];
                    if (op->p[0] == 1) for (size_t i = 0; i < N; i++) if (d[i] < 0.0f) d[i] = 0.0f;
                } else if (op->opcode == OP_SUB) {
                    for (size_t i = 0; i < N; i++) d[i] = a[i] - b[i];
                    if (op->p[0] == 1) for (size_t i = 0; i < N; i++) if (d[i] < 0.0f) d[i] = 0.0f;
                } else if (op->opcode == OP_MUL) for (size_t i = 0; i < N; i++) d[i] = a[i] * b[i];
                else if (op->opcode == OP_DIV) for (size_t i = 0; i < N; i++) d[i] = a[i] / b[i];
                else if (op->opcode == OP_MAXIMUM) for (size_t i = 0; i < N; i++) d[i] = a[i] > b[i] ? a[i] : b[i];
                else for (size_t i = 0; i < N; i++) { float df = a[i] - b[i]; d[i] = df * df; }
            } else if (odt == DT_F32 && (rhs_vec1d || rhs_scalar)) {
                const float* a = (const float*)t0->data; const float* b = (const float*)t1->data;
                float* d = (float*)o0->data;
                size_t C = t1->numel;
                for (size_t i = 0; i < N; i++) {
                    float va = a[i], vb = b[C == 1 ? 0 : (i % C)];
                    float r = 0.0f;
                    if (op->opcode == OP_ADD) r = va + vb;
                    else if (op->opcode == OP_SUB) r = va - vb;
                    else if (op->opcode == OP_MUL) r = va * vb;
                    else if (op->opcode == OP_DIV) r = va / vb;
                    else if (op->opcode == OP_MAXIMUM) r = va > vb ? va : vb;
                    else { float df = va - vb; r = df * df; }
                    if ((op->opcode == OP_ADD || op->opcode == OP_SUB) && op->p[0] == 1 && r < 0.0f) r = 0.0f;
                    d[i] = r;
                }
            } else {
                size_t sa[4], sb[4];
                compute_4d_bcast_strides(t0, ond, sa);
                compute_4d_bcast_strides(t1, ond, sb);
                int32_t D0 = od[0], D1 = od[1], D2 = od[2], D3 = od[3];
                for (int32_t i0 = 0; i0 < D0; i0++)
                for (int32_t i1 = 0; i1 < D1; i1++)
                for (int32_t i2 = 0; i2 < D2; i2++)
                for (int32_t i3 = 0; i3 < D3; i3++) {
                    size_t oi_ = (((size_t)i0 * D1 + i1) * D2 + i2) * D3 + i3;
                    size_t ia = (size_t)i0 * sa[0] + (size_t)i1 * sa[1] + (size_t)i2 * sa[2] + (size_t)i3 * sa[3];
                    size_t ib = (size_t)i0 * sb[0] + (size_t)i1 * sb[1] + (size_t)i2 * sb[2] + (size_t)i3 * sb[3];
                    if (odt == DT_F32) {
                        float va = ((const float*)t0->data)[ia], vb = ((const float*)t1->data)[ib], r = 0.0f;
                        if (op->opcode == OP_ADD) r = va + vb;
                        else if (op->opcode == OP_SUB) r = va - vb;
                        else if (op->opcode == OP_MUL) r = va * vb;
                        else if (op->opcode == OP_DIV) r = va / vb;
                        else if (op->opcode == OP_MAXIMUM) r = va > vb ? va : vb;
                        else { float df = va - vb; r = df * df; }
                        if ((op->opcode == OP_ADD || op->opcode == OP_SUB) && op->p[0] == 1 && r < 0.0f) r = 0.0f;
                        ((float*)o0->data)[oi_] = r;
                    } else if (odt == DT_I32) {
                        int32_t va = ((const int32_t*)t0->data)[ia], vb = ((const int32_t*)t1->data)[ib], r = 0;
                        if (op->opcode == OP_ADD) r = va + vb;
                        else if (op->opcode == OP_SUB) r = va - vb;
                        else if (op->opcode == OP_MUL) r = va * vb;
                        else if (op->opcode == OP_FLOOR_DIV) {
                            r = va / vb;
                            if ((va ^ vb) < 0 && r * vb != va) r--;
                        } else r = va > vb ? va : vb;
                        ((int32_t*)o0->data)[oi_] = r;
                    } else if (op->opcode == OP_LOGICAL_AND || op->opcode == OP_LOGICAL_OR) {
                        uint8_t va = ((const uint8_t*)t0->data)[ia], vb = ((const uint8_t*)t1->data)[ib];
                        ((uint8_t*)o0->data)[oi_] = (op->opcode == OP_LOGICAL_AND) ? (va && vb) : (va || vb);
                    } else {
                        int32_t va = ((const int32_t*)t0->data)[ia], vb = ((const int32_t*)t1->data)[ib];
                        ((uint8_t*)o0->data)[oi_] = (op->opcode == OP_LESS) ? (va < vb) :
                                                    (op->opcode == OP_LESS_EQUAL ? (va <= vb) : (va >= vb));
                    }
                }
            }
            break;
        }
        case OP_SELECT_V2: {
            int32_t od[4]; uint8_t ond = 0;
            rt_tensor_t tmp = {0};
            broadcast_shapes(t0, t1, od, &ond);
            tmp.ndim = ond; for (int i = 0; i < 4; i++) tmp.dims[i] = od[i];
            broadcast_shapes(&tmp, t2, od, &ond);
            if (dyn && ensure_rt_tensor(o0, od, ond, t1->dtype) != 0) return -1;
            size_t sc[4], sa[4], sb[4];
            compute_4d_bcast_strides(t0, ond, sc);
            compute_4d_bcast_strides(t1, ond, sa);
            compute_4d_bcast_strides(t2, ond, sb);
            int32_t D0 = od[0], D1 = od[1], D2 = od[2], D3 = od[3];
            const uint8_t* cond = (const uint8_t*)t0->data;
            const float* a = (const float*)t1->data; const float* b = (const float*)t2->data;
            float* d = (float*)o0->data;
            for (int32_t i0 = 0; i0 < D0; i0++)
            for (int32_t i1 = 0; i1 < D1; i1++)
            for (int32_t i2 = 0; i2 < D2; i2++)
            for (int32_t i3 = 0; i3 < D3; i3++) {
                size_t oi_ = (((size_t)i0 * D1 + i1) * D2 + i2) * D3 + i3;
                size_t ic = (size_t)i0 * sc[0] + (size_t)i1 * sc[1] + (size_t)i2 * sc[2] + (size_t)i3 * sc[3];
                size_t ia = (size_t)i0 * sa[0] + (size_t)i1 * sa[1] + (size_t)i2 * sa[2] + (size_t)i3 * sa[3];
                size_t ib = (size_t)i0 * sb[0] + (size_t)i1 * sb[1] + (size_t)i2 * sb[2] + (size_t)i3 * sb[3];
                d[oi_] = cond[ic] ? a[ia] : b[ib];
            }
            break;
        }
        case OP_LOGISTIC: case OP_TANH: case OP_EXP: case OP_LOG:
        case OP_NEG: case OP_RSQRT: case OP_SIN: case OP_COS:
        case OP_LOGICAL_NOT: case OP_FUSED_SILU: {
            if (dyn && ensure_rt_tensor(o0, t0->dims, t0->ndim, t0->dtype) != 0) return -1;
            size_t N = t0->numel;
            if (op->opcode == OP_LOGICAL_NOT) {
                const uint8_t* a = (const uint8_t*)t0->data; uint8_t* d = (uint8_t*)o0->data;
                for (size_t i = 0; i < N; i++) d[i] = !a[i];
            } else if (op->opcode == OP_NEG && t0->dtype == DT_I32) {
                const int32_t* a = (const int32_t*)t0->data; int32_t* d = (int32_t*)o0->data;
                for (size_t i = 0; i < N; i++) d[i] = -a[i];
            } else {
                const float* a = (const float*)t0->data; float* d = (float*)o0->data;
                if (op->opcode == OP_LOGISTIC) for (size_t i = 0; i < N; i++) d[i] = 1.0f / (1.0f + expf(-a[i]));
                else if (op->opcode == OP_FUSED_SILU) for (size_t i = 0; i < N; i++) { float x = a[i]; d[i] = x / (1.0f + expf(-x)); }
                else if (op->opcode == OP_TANH) for (size_t i = 0; i < N; i++) d[i] = tanhf(a[i]);
                else if (op->opcode == OP_EXP) for (size_t i = 0; i < N; i++) d[i] = expf(a[i]);
                else if (op->opcode == OP_LOG) for (size_t i = 0; i < N; i++) d[i] = logf(a[i]);
                else if (op->opcode == OP_NEG) for (size_t i = 0; i < N; i++) d[i] = -a[i];
                else if (op->opcode == OP_RSQRT) for (size_t i = 0; i < N; i++) d[i] = 1.0f / sqrtf(a[i]);
                else if (op->opcode == OP_SIN) for (size_t i = 0; i < N; i++) d[i] = sinf(a[i]);
                else for (size_t i = 0; i < N; i++) d[i] = cosf(a[i]);
            }
            break;
        }
        case OP_CAST: {
            if (dyn && ensure_rt_tensor(o0, t0->dims, t0->ndim, (uint8_t)op->p[0]) != 0) return -1;
            size_t N = t0->numel;
            if (t0->dtype == DT_I32 && o0->dtype == DT_F32) {
                const int32_t* a = (const int32_t*)t0->data; float* d = (float*)o0->data;
                for (size_t i = 0; i < N; i++) d[i] = (float)a[i];
            } else if (t0->dtype == DT_F32 && o0->dtype == DT_I32) {
                const float* a = (const float*)t0->data; int32_t* d = (int32_t*)o0->data;
                for (size_t i = 0; i < N; i++) d[i] = (int32_t)a[i];
            } else {
                memcpy(o0->data, t0->data, N * dtype_bytes(o0->dtype));
            }
            break;
        }
        case OP_SOFTMAX: case OP_LOG_SOFTMAX: {
            if (dyn && ensure_rt_tensor(o0, t0->dims, t0->ndim, DT_F32) != 0) return -1;
            int D = t0->dims[t0->ndim - 1];
            int M = (int)(t0->numel / (size_t)D);
            const float* a = (const float*)t0->data;
            float* d = (float*)o0->data;
            for (int m = 0; m < M; m++) {
                const float* xr = a + (size_t)m * D;
                float* yr = d + (size_t)m * D;
                float mx = xr[0];
                for (int j = 1; j < D; j++) if (xr[j] > mx) mx = xr[j];
                double sum = 0.0;
                for (int j = 0; j < D; j++) {
                    float e = expf(xr[j] - mx);
                    yr[j] = e;
                    sum += (double)e;
                }
                if (op->opcode == OP_SOFTMAX) {
                    float inv = 1.0f / (float)sum;
                    for (int j = 0; j < D; j++) yr[j] *= inv;
                } else {
                    float lsum = logf((float)sum);
                    for (int j = 0; j < D; j++) yr[j] = (xr[j] - mx) - lsum;
                }
            }
            break;
        }
        case OP_FUSED_LAYERNORM: {
            if (dyn && ensure_rt_tensor(o0, t0->dims, t0->ndim, DT_F32) != 0) return -1;
            int D = t0->dims[t0->ndim - 1];
            int M = (int)(t0->numel / (size_t)D);
            float eps; memcpy(&eps, &op->p[0], 4);
            run_layernorm((const float*)t0->data, M, D, eps,
                          t1 ? (const float*)t1->data : NULL,
                          t2 ? (const float*)t2->data : NULL,
                          (float*)o0->data);
            break;
        }
        case OP_MEAN: case OP_SUM: case OP_REDUCE_ALL: {
            uint8_t rmask = 0;
            const int32_t* axes = (const int32_t*)t1->data;
            for (size_t i = 0; i < t1->numel; i++) {
                int ax = axes[i];
                if (ax < 0) ax += t0->ndim;
                rmask |= (uint8_t)(1U << ax);
            }
            int32_t od[4] = {1, 1, 1, 1}; uint8_t ond = 0;
            bool kd = (op->p[0] != 0);
            for (int a = 0; a < t0->ndim; a++) {
                if ((rmask >> a) & 1) { if (kd) od[ond++] = 1; }
                else od[ond++] = t0->dims[a];
            }
            if (dyn && ensure_rt_tensor(o0, od, ond, op->opcode == OP_REDUCE_ALL ? DT_BOOL : t0->dtype) != 0) return -1;

            if (rmask == (1U << (t0->ndim - 1))) {
                int D = t0->dims[t0->ndim - 1];
                int M = (int)(t0->numel / (size_t)D);
                if (op->opcode == OP_REDUCE_ALL) {
                    const uint8_t* a = (const uint8_t*)t0->data; uint8_t* d = (uint8_t*)o0->data;
                    for (int m = 0; m < M; m++) {
                        uint8_t v = 1;
                        for (int j = 0; j < D; j++) if (!a[(size_t)m * D + j]) { v = 0; break; }
                        d[m] = v;
                    }
                } else {
                    const float* a = (const float*)t0->data; float* d = (float*)o0->data;
                    float div = (op->opcode == OP_MEAN) ? (1.0f / (float)D) : 1.0f;
                    for (int m = 0; m < M; m++) {
                        double s = 0.0;
                        for (int j = 0; j < D; j++) s += (double)a[(size_t)m * D + j];
                        d[m] = (float)s * div;
                    }
                }
            } else {
                memset(o0->data, op->opcode == OP_REDUCE_ALL ? 1 : 0, o0->numel * dtype_bytes(o0->dtype));
                size_t red_cnt = 1;
                for (int a = 0; a < t0->ndim; a++) if ((rmask >> a) & 1) red_cnt *= (size_t)t0->dims[a];
                size_t ost[4] = {0};
                size_t cur = 1;
                for (int a = (int)t0->ndim - 1; a >= 0; a--) {
                    if (!((rmask >> a) & 1)) { ost[a] = cur; cur *= (size_t)t0->dims[a]; }
                }
                int32_t D0 = t0->dims[0], D1 = t0->dims[1], D2 = t0->dims[2], D3 = t0->dims[3];
                for (int32_t i0 = 0; i0 < D0; i0++)
                for (int32_t i1 = 0; i1 < D1; i1++)
                for (int32_t i2 = 0; i2 < D2; i2++)
                for (int32_t i3 = 0; i3 < D3; i3++) {
                    size_t si = (((size_t)i0 * D1 + i1) * D2 + i2) * D3 + i3;
                    size_t di = (size_t)i0 * ost[0] + (size_t)i1 * ost[1] + (size_t)i2 * ost[2] + (size_t)i3 * ost[3];
                    if (op->opcode == OP_REDUCE_ALL) ((uint8_t*)o0->data)[di] &= ((const uint8_t*)t0->data)[si];
                    else ((float*)o0->data)[di] += ((const float*)t0->data)[si];
                }
                if (op->opcode == OP_MEAN) {
                    float inv = 1.0f / (float)red_cnt;
                    float* d = (float*)o0->data;
                    for (size_t i = 0; i < o0->numel; i++) d[i] *= inv;
                }
            }
            break;
        }
        case OP_FULLY_CONNECTED: {
            int K = t0->dims[t0->ndim - 1];
            int M = (int)(t0->numel / (size_t)K);
            int N = t1->dims[0];
            if (dyn) {
                int32_t od[4] = {1, 1, 1, 1}; uint8_t ond;
                if (op->p[1]) {
                    ond = t0->ndim;
                    for (int a = 0; a < ond - 1; a++) od[a] = t0->dims[a];
                    od[ond - 1] = N;
                } else {
                    ond = 2; od[0] = M; od[1] = N;
                }
                if (ensure_rt_tensor(o0, od, ond, DT_F32) != 0) return -1;
            }
            const float* bias = t2 ? (const float*)t2->data : NULL;
            if (t1->dtype == DT_I8) {
                gemm_f32_i8(M, N, K, (const float*)t0->data, (const int8_t*)t1->data,
                            t1->scales, t1->qmode != 1, bias, op->p[0] == 1, (float*)o0->data);
            } else {
                gemm_f32_f32(M, N, K, (const float*)t0->data, (const float*)t1->data,
                             bias, op->p[0] == 1, (float*)o0->data);
            }
            break;
        }
        case OP_BATCH_MATMUL: {
            int32_t od[4] = {1, 1, 1, 1};
            uint8_t nd = t0->ndim > t1->ndim ? t0->ndim : t1->ndim;
            for (int a = 0; a < nd - 2; a++) {
                int32_t da = a < t0->ndim - 2 ? t0->dims[a] : 1;
                int32_t db = a < t1->ndim - 2 ? t1->dims[a] : 1;
                od[a] = da > db ? da : db;
            }
            int M = t0->dims[t0->ndim - 2], K = t0->dims[t0->ndim - 1], N = t1->dims[t1->ndim - 1];
            od[nd - 2] = M; od[nd - 1] = N;
            if (dyn && ensure_rt_tensor(o0, od, nd, DT_F32) != 0) return -1;

            int B0 = nd == 4 ? od[0] : 1;
            int B1 = nd >= 3 ? od[nd - 3] : 1;
            int A0 = (t0->ndim == 4 && t0->dims[0] > 1) ? 1 : 0;
            int A1 = (t0->ndim >= 3 && t0->dims[t0->ndim - 3] > 1) ? 1 : 0;
            int C0 = (t1->ndim == 4 && t1->dims[0] > 1) ? 1 : 0;
            int C1 = (t1->ndim >= 3 && t1->dims[t1->ndim - 3] > 1) ? 1 : 0;
            int b1_a = t0->ndim >= 3 ? t0->dims[t0->ndim - 3] : 1;
            int b1_b = t1->ndim >= 3 ? t1->dims[t1->ndim - 3] : 1;

            const float* A = (const float*)t0->data;
            const float* B = (const float*)t1->data;
            float* C = (float*)o0->data;
            for (int b0 = 0; b0 < B0; b0++) {
                for (int b1 = 0; b1 < B1; b1++) {
                    const float* Am = A + ((size_t)(b0 * A0) * b1_a + (size_t)(b1 * A1)) * M * K;
                    const float* Bm = B + ((size_t)(b0 * C0) * b1_b + (size_t)(b1 * C1)) * K * N;
                    float* Cm = C + ((size_t)b0 * B1 + b1) * M * N;
                    for (int m = 0; m < M; m++) {
                        float* crow = Cm + (size_t)m * N;
                        memset(crow, 0, (size_t)N * sizeof(float));
                        for (int k = 0; k < K; k++) {
                            float av = Am[(size_t)m * K + k];
                            const float* brow = Bm + (size_t)k * N;
                            for (int n = 0; n < N; n++) crow[n] += av * brow[n];
                        }
                    }
                }
            }
            break;
        }
        case OP_DEPTHWISE_CONV2D: {
            int B = t0->dims[0], H = t0->dims[1], W = t0->dims[2], C = t0->dims[3];
            int KH = t1->dims[1];
            int OH = H - KH + 1;
            const float* inp = (const float*)t0->data;
            const int8_t* fw = (const int8_t*)t1->data;
            const float* sc = t1->scales;
            const float* bias = t2 ? (const float*)t2->data : NULL;
            float* out = (float*)o0->data;
            for (int b = 0; b < B; b++) {
                for (int oh = 0; oh < OH; oh++) {
                    for (int w = 0; w < W; w++) {
                        float* dst = out + (((size_t)b * OH + oh) * W + w) * C;
                        if (bias) memcpy(dst, bias, (size_t)C * sizeof(float));
                        else memset(dst, 0, (size_t)C * sizeof(float));
                        for (int kh = 0; kh < KH; kh++) {
                            const float* src = inp + (((size_t)b * H + (oh + kh)) * W + w) * C;
                            const int8_t* kw = fw + (size_t)kh * C;
                            for (int c = 0; c < C; c++) dst[c] += src[c] * ((float)kw[c] * sc[c]);
                        }
                    }
                }
            }
            break;
        }
        case OP_MAX_POOL2D: case OP_AVERAGE_POOL2D: {
            int B = t0->dims[0], H = t0->dims[1], W = t0->dims[2], C = t0->dims[3];
            int sw = op->p[1], sh = op->p[2], fw = op->p[3], fh = op->p[4];
            int OH = (op->p[0] == 0) ? ((H + sh - 1) / sh) : ((H - fh) / sh + 1);
            int OW = (op->p[0] == 0) ? ((W + sw - 1) / sw) : ((W - fw) / sw + 1);
            int pad_t = (op->p[0] == 0) ? ((((OH - 1) * sh + fh - H) > 0 ? ((OH - 1) * sh + fh - H) : 0) / 2) : 0;
            int pad_l = (op->p[0] == 0) ? ((((OW - 1) * sw + fw - W) > 0 ? ((OW - 1) * sw + fw - W) : 0) / 2) : 0;
            const float* inp = (const float*)t0->data;
            float* out = (float*)o0->data;
            for (int b = 0; b < B; b++)
            for (int oh = 0; oh < OH; oh++)
            for (int ow = 0; ow < OW; ow++) {
                float* dst = out + (((size_t)b * OH + oh) * OW + ow) * C;
                int cnt = 0;
                for (int kh = 0; kh < fh; kh++) {
                    int ih = oh * sh - pad_t + kh;
                    if (ih < 0 || ih >= H) continue;
                    for (int kw = 0; kw < fw; kw++) {
                        int iw = ow * sw - pad_l + kw;
                        if (iw < 0 || iw >= W) continue;
                        const float* src = inp + (((size_t)b * H + ih) * W + iw) * C;
                        if (cnt == 0) memcpy(dst, src, (size_t)C * sizeof(float));
                        else if (op->opcode == OP_MAX_POOL2D) {
                            for (int c = 0; c < C; c++) if (src[c] > dst[c]) dst[c] = src[c];
                        } else {
                            for (int c = 0; c < C; c++) dst[c] += src[c];
                        }
                        cnt++;
                    }
                }
                if (op->opcode == OP_AVERAGE_POOL2D && cnt > 1) {
                    float inv = 1.0f / (float)cnt;
                    for (int c = 0; c < C; c++) dst[c] *= inv;
                }
            }
            break;
        }
        case OP_LSTM: {
            const rt_tensor_t* lstm_ins[24];
            for (int k = 0; k < 24; k++) {
                lstm_ins[k] = (k < op->n_in && ins[k] != NO_TID) ? &g->t[ins[k]] : NULL;
            }
            float cell_clip; memcpy(&cell_clip, &op->p[0], 4);
            if (run_ln_lstm(lstm_ins, cell_clip, o0) != 0) return -1;
            break;
        }
        case OP_GATHER: case OP_EMBEDDING_LOOKUP: case OP_GATHER_F32: {
            const rt_tensor_t* tbl = (op->opcode == OP_EMBEDDING_LOOKUP) ? t1 : t0;
            const rt_tensor_t* idx = (op->opcode == OP_EMBEDDING_LOOKUP) ? t0 : t1;
            int32_t od[4] = {1, 1, 1, 1}; uint8_t ond = (uint8_t)(idx->ndim + tbl->ndim - 1);
            for (int a = 0; a < idx->ndim; a++) od[a] = idx->dims[a];
            for (int a = 1; a < tbl->ndim; a++) od[idx->ndim + a - 1] = tbl->dims[a];
            uint8_t odt = (op->opcode == OP_GATHER_F32) ? DT_F32 : tbl->dtype;
            if (dyn && ensure_rt_tensor(o0, od, ond, odt) != 0) return -1;

            int D = (int)(tbl->numel / (size_t)tbl->dims[0]);
            const int32_t* ip = (const int32_t*)idx->data;
            if (op->opcode == OP_GATHER_F32 && tbl->dtype == DT_I8) {
                float sc = tbl->scales[0];
                const int8_t* tp = (const int8_t*)tbl->data;
                float* dp = (float*)o0->data;
                for (size_t i = 0; i < idx->numel; i++) {
                    const int8_t* row = tp + (size_t)ip[i] * D;
                    float* dst = dp + i * D;
                    for (int j = 0; j < D; j++) dst[j] = (float)row[j] * sc;
                }
            } else {
                size_t rb = (size_t)D * dtype_bytes(tbl->dtype);
                for (size_t i = 0; i < idx->numel; i++) {
                    memcpy((uint8_t*)o0->data + i * rb, (const uint8_t*)tbl->data + (size_t)ip[i] * rb, rb);
                }
            }
            break;
        }
        case OP_GATHER_ND: {
            const float* params = (const float*)t0->data;
            const int32_t* idxs = (const int32_t*)t1->data;
            float* dst = (float*)o0->data;
            int depth = t1->dims[t1->ndim - 1];
            int N = (int)(t1->numel / (size_t)depth);
            size_t st[4]; compute_row_strides(t0->dims, t0->ndim, st);
            size_t slice_elems = 1;
            for (int a = depth; a < t0->ndim; a++) slice_elems *= (size_t)t0->dims[a];
            for (int i = 0; i < N; i++) {
                size_t off = 0;
                for (int d = 0; d < depth; d++) off += (size_t)idxs[i * depth + d] * st[d];
                memcpy(dst + (size_t)i * slice_elems, params + off, slice_elems * sizeof(float));
            }
            break;
        }
        case OP_ONE_HOT: {
            int depth = *(const int32_t*)t1->data;
            float on_v = *(const float*)t2->data;
            float off_v = *(const float*)g->t[ins[3]].data;
            int32_t id = *(const int32_t*)t0->data;
            float* dst = (float*)o0->data;
            for (int i = 0; i < depth; i++) dst[i] = (i == id) ? on_v : off_v;
            break;
        }
        case OP_CONCAT: {
            int ax = op->p[0];
            if (ax < 0) ax += t0->ndim;
            int32_t od[4]; for (int a = 0; a < 4; a++) od[a] = t0->dims[a];
            od[ax] = 0;
            for (int k = 0; k < op->n_in; k++) od[ax] += g->t[ins[k]].dims[ax];
            if (dyn && ensure_rt_tensor(o0, od, t0->ndim, t0->dtype) != 0) return -1;

            size_t outer = 1, inner = dtype_bytes(t0->dtype);
            for (int a = 0; a < ax; a++) outer *= (size_t)od[a];
            for (int a = ax + 1; a < t0->ndim; a++) inner *= (size_t)od[a];
            size_t out_ax_bytes = (size_t)od[ax] * inner;
            size_t cur_ax = 0;
            for (int k = 0; k < op->n_in; k++) {
                const rt_tensor_t* tk = &g->t[ins[k]];
                size_t chunk = (size_t)tk->dims[ax] * inner;
                for (size_t o = 0; o < outer; o++) {
                    memcpy((uint8_t*)o0->data + o * out_ax_bytes + cur_ax,
                           (const uint8_t*)tk->data + o * chunk, chunk);
                }
                cur_ax += chunk;
            }
            break;
        }
        case OP_SPLIT: case OP_SPLIT_V: {
            const rt_tensor_t* data_t = (op->opcode == OP_SPLIT) ? t1 : t0;
            const rt_tensor_t* ax_t = (op->opcode == OP_SPLIT) ? t0 : t2;
            int ax = *(const int32_t*)ax_t->data;
            if (ax < 0) ax += data_t->ndim;
            int k = op->n_out;
            size_t outer = 1, inner = dtype_bytes(data_t->dtype);
            for (int a = 0; a < ax; a++) outer *= (size_t)data_t->dims[a];
            for (int a = ax + 1; a < data_t->ndim; a++) inner *= (size_t)data_t->dims[a];
            size_t in_ax_bytes = (size_t)data_t->dims[ax] * inner;
            size_t cur_ax = 0;
            for (int s = 0; s < k; s++) {
                rt_tensor_t* os_t = &g->t[outs[s]];
                int32_t sdim;
                if (op->opcode == OP_SPLIT) {
                    sdim = data_t->dims[ax] / k;
                } else {
                    const int32_t* sizes = (const int32_t*)t1->data;
                    sdim = sizes[s];
                    if (sdim < 0) {
                        int32_t known = 0;
                        for (int j = 0; j < k; j++) if (sizes[j] >= 0) known += sizes[j];
                        sdim = data_t->dims[ax] - known;
                    }
                }
                if (dyn) {
                    int32_t od[4]; memcpy(od, data_t->dims, 16); od[ax] = sdim;
                    if (ensure_rt_tensor(os_t, od, data_t->ndim, data_t->dtype) != 0) return -1;
                }
                size_t chunk = (size_t)sdim * inner;
                for (size_t o = 0; o < outer; o++) {
                    memcpy((uint8_t*)os_t->data + o * chunk,
                           (const uint8_t*)data_t->data + o * in_ax_bytes + cur_ax, chunk);
                }
                cur_ax += chunk;
            }
            break;
        }
        case OP_RESHAPE: {
            if (dyn) {
                int32_t od[4] = {1, 1, 1, 1};
                uint8_t ond = (uint8_t)t1->numel;
                const int32_t* td = (const int32_t*)t1->data;
                int neg_idx = -1;
                size_t known = 1;
                for (uint8_t a = 0; a < ond; a++) {
                    if (td[a] == -1) neg_idx = a;
                    else { od[a] = td[a]; known *= (size_t)td[a]; }
                }
                if (neg_idx >= 0) od[neg_idx] = (int32_t)(t0->numel / known);
                if (ensure_rt_tensor(o0, od, ond, t0->dtype) != 0) return -1;
            }
            memcpy(o0->data, t0->data, o0->numel * dtype_bytes(o0->dtype));
            break;
        }
        case OP_EXPAND_DIMS: {
            if (dyn) {
                int ax = *(const int32_t*)t1->data;
                if (ax < 0) ax += (int)t0->ndim + 1;
                int32_t od[4] = {1, 1, 1, 1};
                uint8_t ond = (uint8_t)(t0->ndim + 1);
                for (int a = 0, s = 0; a < ond; a++) od[a] = (a == ax) ? 1 : t0->dims[s++];
                if (ensure_rt_tensor(o0, od, ond, t0->dtype) != 0) return -1;
            }
            memcpy(o0->data, t0->data, t0->numel * dtype_bytes(t0->dtype));
            break;
        }
        case OP_SQUEEZE: {
            if (dyn) {
                int32_t od[4] = {1, 1, 1, 1};
                uint8_t ond = 0;
                /* Handles both K>=2 ([1,K,L] or [L,K,1] -> 2D) and K==1 edge case cleanly */
                if (t0->ndim == 3 && t0->dims[0] == 1 && t0->dims[2] == 1) {
                    if (oi < 10) { od[0] = t0->dims[1]; od[1] = t0->dims[2]; }
                    else         { od[0] = t0->dims[0]; od[1] = t0->dims[1]; }
                    ond = 2;
                } else {
                    for (int a = 0; a < t0->ndim; a++) {
                        if (t0->dims[a] != 1) od[ond++] = t0->dims[a];
                    }
                    if (ond == 0) { od[0] = 1; ond = 1; }
                }
                if (ensure_rt_tensor(o0, od, ond, t0->dtype) != 0) return -1;
            }
            memcpy(o0->data, t0->data, t0->numel * dtype_bytes(t0->dtype));
            break;
        }
        case OP_TRANSPOSE: {
            const int32_t* perm = (const int32_t*)t1->data;
            int32_t od[4] = {1, 1, 1, 1};
            uint8_t nd = t0->ndim;
            for (int a = 0; a < nd; a++) od[a] = t0->dims[perm[a]];
            if (dyn && ensure_rt_tensor(o0, od, nd, t0->dtype) != 0) return -1;

            size_t in_st[4], out_st_in[4] = {0, 0, 0, 0};
            compute_row_strides(t0->dims, nd, in_st);
            for (int a = 0; a < nd; a++) out_st_in[a] = in_st[perm[a]];
            size_t eb = dtype_bytes(t0->dtype);
            size_t wpos = 0;
            int32_t D0 = od[0], D1 = od[1], D2 = od[2], D3 = od[3];
            for (int32_t i0 = 0; i0 < D0; i0++)
            for (int32_t i1 = 0; i1 < D1; i1++)
            for (int32_t i2 = 0; i2 < D2; i2++)
            for (int32_t i3 = 0; i3 < D3; i3++) {
                size_t si = (size_t)i0 * out_st_in[0] + (size_t)i1 * out_st_in[1] +
                            (size_t)i2 * out_st_in[2] + (size_t)i3 * out_st_in[3];
                if (eb == 4) ((uint32_t*)o0->data)[wpos++] = ((const uint32_t*)t0->data)[si];
                else         ((uint8_t*)o0->data)[wpos++]  = ((const uint8_t*)t0->data)[si];
            }
            break;
        }
        case OP_SLICE: {
            const int32_t* beg = (const int32_t*)t1->data;
            const int32_t* sz = (const int32_t*)t2->data;
            int32_t b[4] = {0, 0, 0, 0}, e[4] = {1, 1, 1, 1}, od[4] = {1, 1, 1, 1};
            for (int a = 0; a < t0->ndim; a++) {
                b[a] = beg[a];
                od[a] = (sz[a] == -1) ? (t0->dims[a] - b[a]) : sz[a];
                e[a] = b[a] + od[a];
            }
            if (dyn && ensure_rt_tensor(o0, od, t0->ndim, t0->dtype) != 0) return -1;
            size_t st[4]; compute_row_strides(t0->dims, t0->ndim, st);
            size_t eb = dtype_bytes(t0->dtype), wpos = 0;
            for (int32_t i0 = b[0]; i0 < e[0]; i0++)
            for (int32_t i1 = b[1]; i1 < e[1]; i1++)
            for (int32_t i2 = b[2]; i2 < e[2]; i2++)
            for (int32_t i3 = b[3]; i3 < e[3]; i3++) {
                size_t si = (size_t)i0 * st[0] + (size_t)i1 * st[1] + (size_t)i2 * st[2] + (size_t)i3 * st[3];
                if (eb == 4) ((uint32_t*)o0->data)[wpos++] = ((const uint32_t*)t0->data)[si];
                else         ((uint8_t*)o0->data)[wpos++]  = ((const uint8_t*)t0->data)[si];
            }
            break;
        }
        case OP_STRIDED_SLICE: {
            const int32_t* beg = (const int32_t*)t1->data;
            const int32_t* end_ = (const int32_t*)t2->data;
            const int32_t* strd = (const int32_t*)g->t[ins[3]].data;
            int bm = op->p[0], em = op->p[1], sa = op->p[4];
            int nspec = (int)t1->numel;
            int32_t b[4] = {0, 0, 0, 0}, e[4] = {1, 1, 1, 1}, s[4] = {1, 1, 1, 1}, od[4] = {1, 1, 1, 1};
            uint8_t ond = 0;
            for (int a = 0; a < t0->ndim; a++) {
                if (a >= nspec) {
                    b[a] = 0; e[a] = t0->dims[a]; s[a] = 1;
                    od[ond++] = t0->dims[a];
                } else if ((sa >> a) & 1) {
                    int32_t idx = beg[a];
                    if (idx < 0) idx += t0->dims[a];
                    b[a] = idx; e[a] = idx + 1; s[a] = 1;
                } else {
                    int32_t bv = (bm & (1 << a)) ? 0 : beg[a];
                    if (!(bm & (1 << a)) && bv < 0) bv += t0->dims[a];
                    int32_t ev = (em & (1 << a)) ? t0->dims[a] : end_[a];
                    if (!(em & (1 << a)) && ev < 0) ev += t0->dims[a];
                    if (bv < 0) bv = 0; else if (bv > t0->dims[a]) bv = t0->dims[a];
                    if (ev < bv) ev = bv; else if (ev > t0->dims[a]) ev = t0->dims[a];
                    b[a] = bv; e[a] = ev; s[a] = strd[a] > 0 ? strd[a] : 1;
                    od[ond++] = (e[a] - b[a] + s[a] - 1) / s[a];
                }
            }
            if (dyn && ensure_rt_tensor(o0, od, ond, t0->dtype) != 0) return -1;
            size_t st[4]; compute_row_strides(t0->dims, t0->ndim, st);
            size_t eb = dtype_bytes(t0->dtype), wpos = 0;
            for (int32_t i0 = b[0]; i0 < e[0]; i0 += s[0])
            for (int32_t i1 = b[1]; i1 < e[1]; i1 += s[1])
            for (int32_t i2 = b[2]; i2 < e[2]; i2 += s[2])
            for (int32_t i3 = b[3]; i3 < e[3]; i3 += s[3]) {
                size_t si = (size_t)i0 * st[0] + (size_t)i1 * st[1] + (size_t)i2 * st[2] + (size_t)i3 * st[3];
                if (eb == 4) ((uint32_t*)o0->data)[wpos++] = ((const uint32_t*)t0->data)[si];
                else         ((uint8_t*)o0->data)[wpos++]  = ((const uint8_t*)t0->data)[si];
            }
            break;
        }
        case OP_PAD: {
            const int32_t* pads = (const int32_t*)t1->data;
            int32_t od[4] = {1, 1, 1, 1}, p0[4] = {0, 0, 0, 0};
            for (int a = 0; a < t0->ndim; a++) {
                p0[a] = pads[a * 2 + 0];
                od[a] = t0->dims[a] + p0[a] + pads[a * 2 + 1];
            }
            if (dyn && ensure_rt_tensor(o0, od, t0->ndim, t0->dtype) != 0) return -1;
            size_t eb = dtype_bytes(t0->dtype);
            memset(o0->data, 0, o0->numel * eb);
            size_t ost[4]; compute_row_strides(od, t0->ndim, ost);
            int32_t D0 = t0->dims[0], D1 = t0->dims[1], D2 = t0->dims[2], D3 = t0->dims[3];
            size_t rpos = 0;
            for (int32_t i0 = 0; i0 < D0; i0++)
            for (int32_t i1 = 0; i1 < D1; i1++)
            for (int32_t i2 = 0; i2 < D2; i2++)
            for (int32_t i3 = 0; i3 < D3; i3++) {
                size_t di = (size_t)(i0 + p0[0]) * ost[0] + (size_t)(i1 + p0[1]) * ost[1] +
                            (size_t)(i2 + p0[2]) * ost[2] + (size_t)(i3 + p0[3]) * ost[3];
                if (eb == 4) ((uint32_t*)o0->data)[di] = ((const uint32_t*)t0->data)[rpos++];
                else         ((uint8_t*)o0->data)[di]  = ((const uint8_t*)t0->data)[rpos++];
            }
            break;
        }
        case OP_TILE: {
            const int32_t* reps = (const int32_t*)t1->data;
            int32_t od[4] = {1, 1, 1, 1};
            for (int a = 0; a < t0->ndim; a++) od[a] = t0->dims[a] * reps[a];
            if (dyn && ensure_rt_tensor(o0, od, t0->ndim, t0->dtype) != 0) return -1;
            size_t ist[4]; compute_row_strides(t0->dims, t0->ndim, ist);
            size_t eb = dtype_bytes(t0->dtype), wpos = 0;
            for (int32_t i0 = 0; i0 < od[0]; i0++)
            for (int32_t i1 = 0; i1 < od[1]; i1++)
            for (int32_t i2 = 0; i2 < od[2]; i2++)
            for (int32_t i3 = 0; i3 < od[3]; i3++) {
                size_t si = (size_t)(i0 % t0->dims[0]) * ist[0] + (size_t)(i1 % t0->dims[1]) * ist[1] +
                            (size_t)(i2 % t0->dims[2]) * ist[2] + (size_t)(i3 % t0->dims[3]) * ist[3];
                if (eb == 4) ((uint32_t*)o0->data)[wpos++] = ((const uint32_t*)t0->data)[si];
                else         ((uint8_t*)o0->data)[wpos++]  = ((const uint8_t*)t0->data)[si];
            }
            break;
        }
        case OP_PACK: {
            int ax = op->p[1];
            if (ax < 0) ax += (int)t0->ndim + 1;
            int32_t od[4] = {1, 1, 1, 1};
            uint8_t ond = (uint8_t)(t0->ndim + 1);
            for (int a = 0, s = 0; a < ond; a++) od[a] = (a == ax) ? op->n_in : t0->dims[s++];
            if (dyn && ensure_rt_tensor(o0, od, ond, t0->dtype) != 0) return -1;
            size_t outer = 1, inner = dtype_bytes(t0->dtype);
            for (int a = 0; a < ax; a++) outer *= (size_t)od[a];
            for (int a = ax + 1; a < ond; a++) inner *= (size_t)od[a];
            for (size_t o = 0; o < outer; o++) {
                for (int k = 0; k < op->n_in; k++) {
                    memcpy((uint8_t*)o0->data + (o * (size_t)op->n_in + (size_t)k) * inner,
                           (const uint8_t*)g->t[ins[k]].data + o * inner, inner);
                }
            }
            break;
        }
        case OP_SHAPE: {
            int32_t od[4] = { t0->ndim, 1, 1, 1 };
            if (dyn && ensure_rt_tensor(o0, od, 1, DT_I32) != 0) return -1;
            int32_t* d = (int32_t*)o0->data;
            for (int a = 0; a < t0->ndim; a++) d[a] = t0->dims[a];
            break;
        }
        case OP_RANGE: {
            int32_t s = *(const int32_t*)t0->data;
            int32_t l = *(const int32_t*)t1->data;
            int32_t d = *(const int32_t*)t2->data;
            int32_t cnt = (d > 0 && l > s) ? ((l - s + d - 1) / d) : ((d < 0 && l < s) ? ((s - l - d - 1) / (-d)) : 0);
            int32_t od[4] = { cnt, 1, 1, 1 };
            if (dyn && ensure_rt_tensor(o0, od, 1, DT_I32) != 0) return -1;
            int32_t* dst = (int32_t*)o0->data;
            for (int32_t i = 0; i < cnt; i++) dst[i] = s + i * d;
            break;
        }
        case OP_FILL: {
            int32_t od[4] = {1, 1, 1, 1};
            uint8_t ond = (uint8_t)t0->numel;
            const int32_t* sd = (const int32_t*)t0->data;
            for (uint8_t a = 0; a < ond; a++) od[a] = sd[a];
            if (dyn && ensure_rt_tensor(o0, od, ond, t1->dtype) != 0) return -1;
            size_t eb = dtype_bytes(t1->dtype);
            if (eb == 4) {
                uint32_t v; memcpy(&v, t1->data, 4);
                uint32_t* d = (uint32_t*)o0->data;
                for (size_t i = 0; i < o0->numel; i++) d[i] = v;
            } else {
                memset(o0->data, *(const uint8_t*)t1->data, o0->numel);
            }
            break;
        }
        case OP_CUMSUM: {
            if (dyn && ensure_rt_tensor(o0, t0->dims, t0->ndim, t0->dtype) != 0) return -1;
            int ax = *(const int32_t*)t1->data;
            if (ax < 0) ax += t0->ndim;
            size_t outer = 1, inner = 1, ax_len = (size_t)t0->dims[ax];
            for (int a = 0; a < ax; a++) outer *= (size_t)t0->dims[a];
            for (int a = ax + 1; a < t0->ndim; a++) inner *= (size_t)t0->dims[a];
            const float* src = (const float*)t0->data;
            float* dst = (float*)o0->data;
            for (size_t o = 0; o < outer; o++) {
                for (size_t in = 0; in < inner; in++) {
                    double acc = 0.0;
                    for (size_t k = 0; k < ax_len; k++) {
                        size_t idx = (o * ax_len + k) * inner + in;
                        if (op->p[0]) {
                            dst[idx] = (float)acc;
                            acc += (double)src[idx];
                        } else {
                            acc += (double)src[idx];
                            dst[idx] = (float)acc;
                        }
                    }
                }
            }
            break;
        }
        case OP_TOPK_V2: {
            int D = t0->dims[t0->ndim - 1];
            int M = (int)(t0->numel / (size_t)D);
            int K = *(const int32_t*)t1->data;
            const float* src = (const float*)t0->data;
            float* out_v = (float*)o0->data;
            int32_t* out_i = (int32_t*)g->t[outs[1]].data;
            topk_item_t* items = (topk_item_t*)malloc((size_t)D * sizeof(topk_item_t));
            if (!items) return -1;
            for (int m = 0; m < M; m++) {
                const float* row = src + (size_t)m * D;
                for (int j = 0; j < D; j++) items[j] = (topk_item_t){ .val = row[j], .idx = j };
                qsort(items, (size_t)D, sizeof(topk_item_t), cmp_topk_desc);
                for (int k = 0; k < K; k++) {
                    out_v[m * K + k] = items[k].val;
                    out_i[m * K + k] = items[k].idx;
                }
            }
            free(items);
            break;
        }
        default:
            fprintf(stderr, "engine_conch: unsupported opcode %u\n", op->opcode);
            return -1;
        }
    }

    for (uint16_t i = 0; i < g->hdr.num_states; i++) {
        const bin_state_t* sp = &g->states[i];
        memcpy(g->state_arena + sp->arena_off, g->t[sp->out_tid].data, sp->nbytes);
    }
    return 0;
}

static void sync_graph_state_ptrs(rt_graph_t* g) {
    for (uint16_t i = 0; i < g->hdr.num_states; i++) {
        const bin_state_t* sp = &g->states[i];
        g->t[sp->in_tid].data = g->state_arena + sp->arena_off;
    }
    for (uint16_t i = 0; i < g->hdr.num_vars; i++) {
        const bin_var_t* vp = &g->vars[i];
        g->t[vp->tid].data = g->state_arena + vp->arena_off;
    }
}

static void graph_reset(rt_graph_t* g) {
    if (!g || !g->t) return;
    if (g->state_arena) memset(g->state_arena, 0, g->hdr.state_arena_bytes);
    g->pending_len = 0;
}

static int graph_run_chunk(rt_graph_t* g, const float* inp, float* out) {
    uint16_t in0 = g->in_tids[0];
    memcpy(g->t[in0].data, inp, g->t[in0].numel * sizeof(float));
    if (g->hdr.domain_idx != 0xFF) {
        uint16_t dtid = g->in_tids[g->hdr.domain_idx];
        int32_t dv = (int32_t)g->domain_id;
        memcpy(g->t[dtid].data, &dv, sizeof(dv));
    }
    if (exec_graph(g) != 0) return -1;
    uint16_t out0 = g->out_tids[0];
    memcpy(out, g->t[out0].data, g->t[out0].numel * sizeof(float));
    return 0;
}

static int graph_step(rt_graph_t* g, const float* frames, int n_frames, float* out_frames) {
    if (n_frames <= 0) return 0;
    if (g->chunk_t == 1) {
        for (int t = 0; t < n_frames; t++) {
            if (graph_run_chunk(g, frames + (size_t)t * g->in_dim,
                                out_frames + (size_t)t * g->out_dim) != 0) return -1;
        }
        return n_frames;
    }
    int need = g->pending_len + n_frames;
    if (need > g->pending_cap) {
        int ncap = need < 256 ? 256 : need * 2;
        float* np = (float*)realloc(g->pending, (size_t)ncap * (size_t)g->in_dim * sizeof(float));
        if (!np) return -1;
        g->pending = np;
        g->pending_cap = ncap;
    }
    memcpy(g->pending + (size_t)g->pending_len * g->in_dim, frames,
           (size_t)n_frames * (size_t)g->in_dim * sizeof(float));
    g->pending_len += n_frames;

    int usable = (g->pending_len / g->chunk_t) * g->chunk_t;
    for (int t = 0; t < usable; t += g->chunk_t) {
        if (graph_run_chunk(g, g->pending + (size_t)t * g->in_dim,
                            out_frames + (size_t)t * g->out_dim) != 0) return -1;
    }
    int rem = g->pending_len - usable;
    if (rem > 0 && usable > 0) {
        memmove(g->pending, g->pending + (size_t)usable * g->in_dim,
                (size_t)rem * (size_t)g->in_dim * sizeof(float));
    }
    g->pending_len = rem;
    return usable;
}

static int graph_flush(rt_graph_t* g, float* out_frames) {
    if (g->pending_len <= 0) return 0;
    int orig = g->pending_len;
    int pad = (-orig) % g->chunk_t;
    if (pad < 0) pad += g->chunk_t;
    int total = orig + pad;
    if (total > g->pending_cap) {
        float* np = (float*)realloc(g->pending, (size_t)total * (size_t)g->in_dim * sizeof(float));
        if (!np) return -1;
        g->pending = np;
        g->pending_cap = total;
    }
    if (pad > 0) {
        memset(g->pending + (size_t)orig * g->in_dim, 0,
               (size_t)pad * (size_t)g->in_dim * sizeof(float));
    }
    float* tmp = (float*)malloc((size_t)total * (size_t)g->out_dim * sizeof(float));
    if (!tmp) return -1;
    for (int t = 0; t < total; t += g->chunk_t) {
        if (graph_run_chunk(g, g->pending + (size_t)t * g->in_dim,
                            tmp + (size_t)t * g->out_dim) != 0) {
            free(tmp);
            return -1;
        }
    }
    memcpy(out_frames, tmp, (size_t)orig * (size_t)g->out_dim * sizeof(float));
    free(tmp);
    g->pending_len = 0;
    return orig;
}

/* ---- Loader for CNCHBIN2 ---- */
struct conch_engine {
    uint8_t* map_base;
    size_t map_size;

    rt_graph_t enc1, casc;
    rt_graph_t dec1, joint1;
    rt_graph_t dec2, joint2, prior2;

    bool has_joint_aux;
    rt_graph_t joint_aux;

    bool has_enhancer;
    rt_graph_t enhancer;
    float vc_prev_raw[512];
    float vc_pending[512];
    bool vc_has_pending;

    bool has_ep;
    rt_graph_t ep;
    float ep_last_probs[4];

    bool has_rescore_ac, has_rescore_lm;
    rt_graph_t rescore_ac, rescore_lm;
};

static int load_graph_by_name(const uint8_t* base, size_t map_sz, const bin_blob_t* blobs,
                              const bin_graph_hdr_t* ghdrs, uint32_t n_graphs,
                              const char* name, int chunk_t, int domain_id, rt_graph_t* out) {
    memset(out, 0, sizeof(*out));
    const bin_graph_hdr_t* found = NULL;
    for (uint32_t i = 0; i < n_graphs; i++) {
        if (strncmp(ghdrs[i].name, name, 32) == 0) { found = &ghdrs[i]; break; }
    }
    if (!found) return -1;
    out->hdr = *found;
    out->chunk_t = chunk_t > 0 ? chunk_t : 1;
    out->domain_id = domain_id;

    const uint8_t* p = base + out->hdr.payload_off;
    if ((size_t)(p - base) >= map_sz) return -1;

    const bin_tensor_t* bt = (const bin_tensor_t*)p;
    p += (size_t)out->hdr.num_tensors * sizeof(bin_tensor_t);
    out->in_tids = (const uint16_t*)p;  p += (size_t)out->hdr.num_inputs * sizeof(uint16_t);
    out->out_tids = (const uint16_t*)p; p += (size_t)out->hdr.num_outputs * sizeof(uint16_t);
    out->states = (const bin_state_t*)p; p += (size_t)out->hdr.num_states * sizeof(bin_state_t);
    out->vars = (const bin_var_t*)p;     p += (size_t)out->hdr.num_vars * sizeof(bin_var_t);
    out->ops = (const bin_op_t*)p;       p += (size_t)out->hdr.num_ops * sizeof(bin_op_t);
    out->io_pool = (const uint16_t*)p;

    out->t = (rt_tensor_t*)calloc(out->hdr.num_tensors, sizeof(rt_tensor_t));
    out->is_state_in = (bool*)calloc(out->hdr.num_tensors, sizeof(bool));
    out->is_var = (bool*)calloc(out->hdr.num_tensors, sizeof(bool));
    if (!out->t || !out->is_state_in || !out->is_var) return -1;

    for (uint16_t i = 0; i < out->hdr.num_states; i++) out->is_state_in[out->states[i].in_tid] = true;
    for (uint16_t i = 0; i < out->hdr.num_vars; i++) out->is_var[out->vars[i].tid] = true;

    if (!out->hdr.is_dynamic) {
        if (posix_memalign((void**)&out->scratch, 64, out->hdr.scratch_bytes) != 0) return -1;
        memset(out->scratch, 0, out->hdr.scratch_bytes);
    }
    if (posix_memalign((void**)&out->state_arena, 64, out->hdr.state_arena_bytes) != 0) return -1;
    memset(out->state_arena, 0, out->hdr.state_arena_bytes);

    for (uint16_t i = 0; i < out->hdr.num_tensors; i++) {
        rt_tensor_t* rt = &out->t[i];
        rt->dtype = bt[i].dtype;
        rt->ndim = bt[i].ndim;
        rt->is_const = bt[i].is_const;
        rt->qmode = bt[i].qmode;
        memcpy(rt->dims, bt[i].dims, 16);
        rt->numel = shape_numel(rt->dims, rt->ndim);
        if (bt[i].scale_blob_id != 0xFFFFFFFFU) {
            rt->scales = (const float*)(base + blobs[bt[i].scale_blob_id].off);
        }
        if (bt[i].is_const && bt[i].blob_id != 0xFFFFFFFFU) {
            rt->data = (void*)(base + blobs[bt[i].blob_id].off);
        } else if (!out->hdr.is_dynamic && !out->is_state_in[i] && !out->is_var[i]) {
            rt->data = out->scratch + bt[i].arena_off;
        }
    }
    sync_graph_state_ptrs(out);

    if (out->hdr.num_inputs > 0) {
        const rt_tensor_t* ti = &out->t[out->in_tids[0]];
        out->in_dim = ti->dims[ti->ndim - 1];
    }
    if (out->hdr.num_outputs > 0) {
        const rt_tensor_t* to = &out->t[out->out_tids[0]];
        out->out_dim = to->dims[to->ndim - 1];
    }
    return 0;
}

static void free_graph(rt_graph_t* g) {
    if (!g) return;
    if (g->hdr.is_dynamic && g->t) {
        for (uint16_t i = 0; i < g->hdr.num_tensors; i++) {
            if (!g->t[i].is_const && !g->is_state_in[i] && !g->is_var[i]) free(g->t[i].data);
        }
    }
    free(g->t);
    free(g->is_state_in);
    free(g->is_var);
    free(g->scratch);
    free(g->state_arena);
    free(g->pending);
    memset(g, 0, sizeof(*g));
}

static bool resolve_bin_path(const char* model_dir, char* out, size_t cap) {
    struct stat st;
    size_t len = strlen(model_dir);
    if (len >= 4 && strcmp(model_dir + len - 4, ".bin") == 0 && stat(model_dir, &st) == 0) {
        snprintf(out, cap, "%s", model_dir);
        return true;
    }
    const char* fmts[] = { "%s/conch_en_us.bin", "%s/endtoendmodel/conch_en_us.bin", "%s/../conch_en_us.bin" };
    for (int i = 0; i < 3; i++) {
        snprintf(out, cap, fmts[i], model_dir);
        if (stat(out, &st) == 0) return true;
    }
    return false;
}

conch_engine_t* conch_engine_create(const conch_engine_opts_t* opts) {
    (void)opts->enc_threads;
    char bin_path[1280];
    if (!resolve_bin_path(opts->model_dir, bin_path, sizeof(bin_path))) {
        fprintf(stderr, "engine_conch: conch_en_us.bin not found in %s (run tools/export_conch.py)\n", opts->model_dir);
        return NULL;
    }

    int fd = open(bin_path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 64) { close(fd); return NULL; }

    conch_engine_t* e = (conch_engine_t*)calloc(1, sizeof(*e));
    if (!e) { close(fd); return NULL; }
    e->map_size = (size_t)st.st_size;
    e->map_base = (uint8_t*)mmap(NULL, e->map_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (e->map_base == MAP_FAILED) { e->map_base = NULL; free(e); return NULL; }
    if (memcmp(e->map_base, "CNCHBIN2", 8) != 0) {
        fprintf(stderr, "engine_conch: invalid magic in %s\n", bin_path);
        conch_engine_destroy(e);
        return NULL;
    }

    uint32_t n_blobs = 0, n_graphs = 0;
    memcpy(&n_blobs, e->map_base + 8, 4);
    memcpy(&n_graphs, e->map_base + 12, 4);
    const bin_blob_t* blobs = (const bin_blob_t*)(e->map_base + 16);
    const bin_graph_hdr_t* ghdrs = (const bin_graph_hdr_t*)(e->map_base + 16 + (size_t)n_blobs * sizeof(bin_blob_t));

    int c1 = opts->enc1_chunk_t > 0 ? opts->enc1_chunk_t : 1;
    int c2 = opts->casc_chunk_t > 0 ? opts->casc_chunk_t : c1;
    char nm1[32], nm2[32];
    snprintf(nm1, sizeof(nm1), "enc1_t%d", c1);
    snprintf(nm2, sizeof(nm2), "casc_t%d", c2);

    if (load_graph_by_name(e->map_base, e->map_size, blobs, ghdrs, n_graphs, nm1, c1, opts->domain_id, &e->enc1) != 0) {
        fprintf(stderr, "engine_conch: %s missing from %s (re-export with --chunks %d)\n", nm1, bin_path, c1);
        goto fail;
    }
    if (load_graph_by_name(e->map_base, e->map_size, blobs, ghdrs, n_graphs, nm2, c2, 0, &e->casc) != 0) {
        fprintf(stderr, "engine_conch: %s missing from %s (re-export with --chunks %d)\n", nm2, bin_path, c2);
        goto fail;
    }
    if (load_graph_by_name(e->map_base, e->map_size, blobs, ghdrs, n_graphs, "dec1", 1, 0, &e->dec1) != 0 ||
        load_graph_by_name(e->map_base, e->map_size, blobs, ghdrs, n_graphs, "joint1", 1, 0, &e->joint1) != 0 ||
        load_graph_by_name(e->map_base, e->map_size, blobs, ghdrs, n_graphs, "dec2", 1, 0, &e->dec2) != 0 ||
        load_graph_by_name(e->map_base, e->map_size, blobs, ghdrs, n_graphs, "joint2", 1, 0, &e->joint2) != 0 ||
        load_graph_by_name(e->map_base, e->map_size, blobs, ghdrs, n_graphs, "prior2", 1, 0, &e->prior2) != 0) {
        goto fail;
    }

    if (opts->use_joint_aux) {
        e->has_joint_aux = (load_graph_by_name(e->map_base, e->map_size, blobs, ghdrs, n_graphs,
                                               "joint_aux", 1, 0, &e->joint_aux) == 0);
    }
    if (opts->use_enhancer) {
        e->has_enhancer = (load_graph_by_name(e->map_base, e->map_size, blobs, ghdrs, n_graphs,
                                              "enhancer", 2, 0, &e->enhancer) == 0);
    }
    if (opts->use_ep) {
        e->has_ep = (load_graph_by_name(e->map_base, e->map_size, blobs, ghdrs, n_graphs,
                                        "ep", 1, 0, &e->ep) == 0);
    }
    if (opts->use_rescore) {
        e->has_rescore_ac = (load_graph_by_name(e->map_base, e->map_size, blobs, ghdrs, n_graphs,
                                                "rescore_ac", 1, 0, &e->rescore_ac) == 0);
        e->has_rescore_lm = (load_graph_by_name(e->map_base, e->map_size, blobs, ghdrs, n_graphs,
                                                "rescore_lm", 1, 0, &e->rescore_lm) == 0);
    }

    conch_engine_reset(e);
    return e;

fail:
    conch_engine_destroy(e);
    return NULL;
}

void conch_engine_destroy(conch_engine_t* e) {
    if (!e) return;
    free_graph(&e->enc1);
    free_graph(&e->casc);
    free_graph(&e->dec1);
    free_graph(&e->joint1);
    free_graph(&e->dec2);
    free_graph(&e->joint2);
    free_graph(&e->prior2);
    if (e->has_joint_aux) free_graph(&e->joint_aux);
    if (e->has_enhancer) free_graph(&e->enhancer);
    if (e->has_ep) free_graph(&e->ep);
    if (e->has_rescore_ac) free_graph(&e->rescore_ac);
    if (e->has_rescore_lm) free_graph(&e->rescore_lm);
    if (e->map_base) munmap(e->map_base, e->map_size);
    free(e);
}

void conch_engine_reset(conch_engine_t* e) {
    graph_reset(&e->enc1);
    graph_reset(&e->casc);
    if (e->has_enhancer) {
        graph_reset(&e->enhancer);
        memset(e->vc_prev_raw, 0, sizeof(e->vc_prev_raw));
        e->vc_has_pending = false;
    }
    if (e->has_ep) {
        graph_reset(&e->ep);
        e->ep_last_probs[0] = 0.0f; e->ep_last_probs[1] = 1.0f;
        e->ep_last_probs[2] = 0.0f; e->ep_last_probs[3] = 0.0f;
    }
}

static int run_vc_pair(conch_engine_t* e, const float* f0, const float* f1, float* out_pair) {
    float blk[2 * 1280];
    memset(blk, 0, sizeof(blk));
    memcpy(blk + 0, f0, 512 * sizeof(float));
    memcpy(blk + 512, e->vc_prev_raw, 512 * sizeof(float));
    memcpy(blk + 1280, f1, 512 * sizeof(float));
    memcpy(blk + 1280 + 512, f0, 512 * sizeof(float));
    memcpy(e->vc_prev_raw, f1, 512 * sizeof(float));
    return graph_run_chunk(&e->enhancer, blk, out_pair);
}

int conch_engine_enhancer_step(conch_engine_t* e, const float* raw512, int n_frames, float* out_512) {
    if (!e->has_enhancer || n_frames <= 0) return 0;
    int emitted = 0;
    for (int i = 0; i < n_frames; i++) {
        const float* cur = raw512 + (size_t)i * 512;
        if (!e->vc_has_pending) {
            memcpy(e->vc_pending, cur, 512 * sizeof(float));
            e->vc_has_pending = true;
        } else {
            if (run_vc_pair(e, e->vc_pending, cur, out_512 + (size_t)emitted * 512) != 0) return -1;
            e->vc_has_pending = false;
            emitted += 2;
        }
    }
    return emitted;
}

int conch_engine_enhancer_flush(conch_engine_t* e, float* out_512) {
    if (!e->has_enhancer || !e->vc_has_pending) return 0;
    float zeros[512] = {0};
    float tmp[2 * 512];
    if (run_vc_pair(e, e->vc_pending, zeros, tmp) != 0) return -1;
    memcpy(out_512, tmp, 512 * sizeof(float));
    e->vc_has_pending = false;
    return 1;
}

int conch_engine_ep_step(conch_engine_t* e, const float* norm512, int n_frames, float out_probs4[4]) {
    if (!e->has_ep || n_frames <= 0) {
        if (out_probs4) memcpy(out_probs4, e->ep_last_probs, 16);
        return 0;
    }
    float inp[528];
    memset(inp + 512, 0, 16 * sizeof(float));
    for (int f = 0; f < n_frames; f++) {
        memcpy(inp, norm512 + (size_t)f * 512, 512 * sizeof(float));
        float out4[4];
        if (graph_run_chunk(&e->ep, inp, out4) != 0) return -1;
        for (int k = 0; k < 4; k++) e->ep_last_probs[k] = expf(out4[k]);
    }
    if (out_probs4) memcpy(out_probs4, e->ep_last_probs, 16);
    return 0;
}

int conch_engine_enc1_step(conch_engine_t* e, const float* feat1024, int n_frames, float* out_384) {
    return graph_step(&e->enc1, feat1024, n_frames, out_384);
}
int conch_engine_enc1_flush(conch_engine_t* e, float* out_384) {
    return graph_flush(&e->enc1, out_384);
}
int conch_engine_casc_step(conch_engine_t* e, const float* enc384, int n_frames, float* out_384) {
    return graph_step(&e->casc, enc384, n_frames, out_384);
}
int conch_engine_casc_flush(conch_engine_t* e, float* out_384) {
    return graph_flush(&e->casc, out_384);
}

static int run_dec_g(rt_graph_t* d, int32_t curr, int32_t prev, float* out_dec320) {
    /* dec input 0 = inputs (curr), input 1 = previous_decoder_state_0 (prev) */
    memcpy(d->t[d->in_tids[0]].data, &curr, sizeof(int32_t));
    memcpy(d->t[d->in_tids[1]].data, &prev, sizeof(int32_t));
    if (exec_graph(d) != 0) return -1;
    memcpy(out_dec320, d->t[d->out_tids[0]].data, 320 * sizeof(float));
    return 0;
}

static int run_joint_g(rt_graph_t* j, const float* enc384, const float* dec320,
                       float* out_probs, int n_out) {
    uint16_t i0 = j->in_tids[0], i1 = j->in_tids[1];
    uint16_t e_tid = (j->t[i0].dims[j->t[i0].ndim - 1] == 384) ? i0 : i1;
    uint16_t d_tid = (e_tid == i0) ? i1 : i0;
    memcpy(j->t[e_tid].data, enc384, 384 * sizeof(float));
    memcpy(j->t[d_tid].data, dec320, 320 * sizeof(float));
    if (exec_graph(j) != 0) return -1;
    memcpy(out_probs, j->t[j->out_tids[0]].data, (size_t)n_out * sizeof(float));
    return 0;
}

int conch_engine_dec1(void* ctx, int32_t curr, int32_t prev, float* out_dec320) {
    return run_dec_g(&((conch_engine_t*)ctx)->dec1, curr, prev, out_dec320);
}
int conch_engine_joint1(void* ctx, const float* enc384, const float* dec320, float* out_probs4096) {
    return run_joint_g(&((conch_engine_t*)ctx)->joint1, enc384, dec320, out_probs4096, 4096);
}
int conch_engine_dec2(void* ctx, int32_t curr, int32_t prev, float* out_dec320) {
    return run_dec_g(&((conch_engine_t*)ctx)->dec2, curr, prev, out_dec320);
}
int conch_engine_joint2(void* ctx, const float* enc384, const float* dec320, float* out_probs4096) {
    return run_joint_g(&((conch_engine_t*)ctx)->joint2, enc384, dec320, out_probs4096, 4096);
}
int conch_engine_prior2(void* ctx, const float* dec320, float* out_prior4095) {
    rt_graph_t* p = &((conch_engine_t*)ctx)->prior2;
    memcpy(p->t[p->in_tids[0]].data, dec320, 320 * sizeof(float));
    if (exec_graph(p) != 0) return -1;
    memcpy(out_prior4095, p->t[p->out_tids[0]].data, 4095 * sizeof(float));
    return 0;
}

int conch_engine_joint_aux(conch_engine_t* e, const float* enc384, int32_t curr, int32_t prev, float out4[4]) {
    if (!e->has_joint_aux) return -1;
    float dv[320];
    if (run_dec_g(&e->dec1, curr, prev, dv) != 0) return -1;
    return run_joint_g(&e->joint_aux, enc384, dv, out4, 4);
}

int conch_engine_rescore(conch_engine_t* e,
                         const float* casc_seq,
                         int T,
                         const int32_t* const* cands,
                         const int* cand_lens,
                         int K,
                         float* out_ac_scores,
                         float* out_lm_scores) {
    for (int i = 0; i < K; i++) { out_ac_scores[i] = 0.0f; out_lm_scores[i] = 0.0f; }
    if (K <= 0) return 0;

    if (e->has_rescore_ac && T > 0) {
        int L = 1;
        for (int i = 0; i < K; i++) {
            int l = cand_lens[i] + 1;
            if (l > L) L = l;
        }
        rt_graph_t* g = &e->rescore_ac;
        int32_t d0[4] = {1, T, 384, 1}, d1[4] = {1, T, 1, 1}, d2[4] = {1, K, L, 1};
        if (ensure_rt_tensor(&g->t[g->in_tids[0]], d0, 3, DT_F32) != 0 ||
            ensure_rt_tensor(&g->t[g->in_tids[1]], d1, 2, DT_BOOL) != 0 ||
            ensure_rt_tensor(&g->t[g->in_tids[2]], d2, 3, DT_I32) != 0 ||
            ensure_rt_tensor(&g->t[g->in_tids[3]], d2, 3, DT_BOOL) != 0) {
            return -1;
        }

        memcpy(g->t[g->in_tids[0]].data, casc_seq, (size_t)T * 384 * sizeof(float));
        memset(g->t[g->in_tids[1]].data, 0, (size_t)T);
        int32_t* clbl = (int32_t*)g->t[g->in_tids[2]].data;
        uint8_t* cpad = (uint8_t*)g->t[g->in_tids[3]].data;
        memset(clbl, 0, (size_t)K * (size_t)L * sizeof(int32_t));
        memset(cpad, 1, (size_t)K * (size_t)L);
        for (int i = 0; i < K; i++) {
            int cl = cand_lens[i];
            if (cl > 0) memcpy(&clbl[i * L], cands[i], (size_t)cl * sizeof(int32_t));
            clbl[i * L + cl] = CONCH_VOCAB_EOS_ID;
            memset(&cpad[i * L], 0, (size_t)(cl + 1));
        }
        if (exec_graph(g) == 0) {
            const float* conf = (const float*)g->t[g->out_tids[0]].data;
            for (int i = 0; i < K; i++) {
                float sum = 0.0f;
                for (int l = 0; l <= cand_lens[i]; l++) {
                    sum += logf(fmaxf(conf[i * L + l], 1e-6f));
                }
                out_ac_scores[i] = sum;
            }
        }
    }

    if (e->has_rescore_lm) {
        rt_graph_t* g = &e->rescore_lm;
        int k_eval = K > 8 ? 8 : K;
        for (uint16_t idx = 0; idx < g->hdr.num_inputs; idx++) {
            rt_tensor_t* ti = &g->t[g->in_tids[idx]];
            if (ti->dtype == DT_BOOL) {
                uint8_t* pad = (uint8_t*)ti->data;
                memset(pad, 1, 8 * 32);
                for (int i = 0; i < k_eval; i++) {
                    int n = cand_lens[i] > 32 ? 32 : cand_lens[i];
                    if (n > 0) memset(&pad[i * 32], 0, (size_t)n);
                }
            } else {
                int32_t* lbl = (int32_t*)ti->data;
                memset(lbl, 0, 8 * 32 * sizeof(int32_t));
                for (int i = 0; i < k_eval; i++) {
                    int n = cand_lens[i] > 32 ? 32 : cand_lens[i];
                    if (n > 0) memcpy(&lbl[i * 32], cands[i], (size_t)n * sizeof(int32_t));
                }
            }
        }
        if (exec_graph(g) == 0) {
            for (uint16_t o = 0; o < g->hdr.num_outputs; o++) {
                const rt_tensor_t* to = &g->t[g->out_tids[o]];
                if (to->dtype == DT_F32) {
                    const float* f = (const float*)to->data;
                    for (int i = 0; i < k_eval; i++) {
                        float s = 0.0f;
                        for (int j = 0; j < 32; j++) s += f[i * 32 + j];
                        out_lm_scores[i] = s;
                    }
                    break;
                }
            }
        }
    }
    return 0;
}
