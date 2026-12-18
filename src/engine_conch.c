#define _POSIX_C_SOURCE 200809L
#include "engine.h"
#include "vocab.h"

#include <fcntl.h>
#include <math.h>
#include <pthread.h>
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

#define CONCH_MAX_DIMS 6

enum { DT_F32 = 0, DT_I32 = 1, DT_BOOL = 2, DT_I8 = 3, DT_I4 = 4, DT_I64 = 5, DT_U8 = 6 };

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
    OP_FUSED_SILU, OP_FUSED_LAYERNORM, OP_GATHER_F32,
    OP_L2_NORM, OP_UNPACK,
    OP_BROADCAST_TO, OP_SQUARE, OP_SQRT, OP_MINIMUM,
    OP_EQUAL, OP_REVERSE_SEQUENCE, OP_SELECT, OP_UNIDIR_LSTM, OP_DEQUANTIZE
};

#pragma pack(push, 1)
typedef struct { uint64_t off, sz; } bin_blob_t;

typedef struct {
    char name[32];
    uint8_t is_dynamic, domain_idx;
    uint16_t num_tensors, num_ops, num_inputs, num_outputs, num_states, num_vars;
    uint32_t scratch_bytes, state_arena_bytes;
    uint64_t payload_off;
    uint32_t io_pool_len;
    uint16_t reserved;
} bin_graph_hdr_t;

typedef struct {
    uint8_t dtype, ndim, is_const, qmode;
    int32_t dims[CONCH_MAX_DIMS];
    uint32_t blob_id, scale_blob_id, arena_off;
} bin_tensor_t;

typedef struct { uint16_t in_tid, out_tid; uint32_t arena_off, nbytes; } bin_state_t;
typedef struct { uint16_t tid; uint32_t arena_off, nbytes; } bin_var_t;
typedef struct { uint16_t opcode; uint8_t n_in, n_out; uint16_t io_start; int32_t p[8]; } bin_op_t;
#pragma pack(pop)

typedef struct {
    uint8_t dtype, ndim, is_const, qmode;
    int32_t dims[CONCH_MAX_DIMS];
    size_t numel;
    void* data;
    size_t cap_bytes;
    const float* scales;
} rt_tensor_t;

/* ---- Lightweight Thread Pool for --threads > 1 ---- */
typedef void (*gemm_task_fn)(int n_start, int n_end, void* arg);

typedef struct {
    int n_threads;
    pthread_t* threads;
    pthread_mutex_t mu;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;
    gemm_task_fn fn;
    void* arg;
    int total_n;
    int gran;
    uint64_t gen;
    int done_cnt;
    bool stop;
} conch_pool_t;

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
    conch_pool_t* pool;

    int chunk_t, domain_id;
    float* pending;
    int pending_len, pending_cap, in_dim, out_dim;
} rt_graph_t;

enum { FJ_LM_SLOTS = 256, FJ_MAX_BATCH = 64 };
typedef struct {
    uint64_t stamp;
    uint8_t valid;
    float dec[320];
    float proj[512];
} fj_lm_slot_t;

typedef struct {
    bool valid;
    const rt_tensor_t* w_am;
    const rt_tensor_t* w_lm;
    const float* b_512;
    const rt_tensor_t* w_out;
    const float* b_out;
    bool has_last_enc;
    float last_enc[384];
    float am_proj[512];
    fj_lm_slot_t* lm_cache;
    float* batch_h;
    uint64_t clock;
    conch_pool_t* pool;
} fast_joint_t;

static inline size_t dtype_bytes(uint8_t dt) {
    if (dt == DT_I64) return 8U;
    return (dt == DT_F32 || dt == DT_I32) ? 4U : 1U;
}

static inline size_t shape_numel(const int32_t dims[CONCH_MAX_DIMS], uint8_t ndim) {
    size_t n = 1;
    for (uint8_t i = 0; i < ndim; i++) n *= (size_t)dims[i];
    return n;
}

static int ensure_rt_tensor(rt_tensor_t* t, const int32_t dims[CONCH_MAX_DIMS], uint8_t ndim, uint8_t dtype) {
    t->ndim = ndim;
    t->dtype = dtype;
    for (int i = 0; i < CONCH_MAX_DIMS; i++) t->dims[i] = (i < ndim) ? dims[i] : 1;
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
                             int32_t out_dims[CONCH_MAX_DIMS], uint8_t* out_nd) {
    uint8_t nd = a->ndim > b->ndim ? a->ndim : b->ndim;
    *out_nd = nd;
    for (int i = 0; i < CONCH_MAX_DIMS; i++) out_dims[i] = 1;
    for (int i = 0; i < nd; i++) {
        int ia = (int)a->ndim - 1 - i, ib = (int)b->ndim - 1 - i;
        int32_t da = ia >= 0 ? a->dims[ia] : 1, db = ib >= 0 ? b->dims[ib] : 1;
        out_dims[nd - 1 - i] = da > db ? da : db;
    }
}

static void compute_6d_bcast_strides(const rt_tensor_t* t, uint8_t out_nd, size_t st[CONCH_MAX_DIMS]) {
    for (int i = 0; i < CONCH_MAX_DIMS; i++) st[i] = 0;
    size_t cur = 1;
    for (int i = 0; i < (int)t->ndim; i++) {
        int t_ax = (int)t->ndim - 1 - i, o_ax = (int)out_nd - 1 - i;
        if (t->dims[t_ax] > 1) st[o_ax] = cur;
        cur *= (size_t)t->dims[t_ax];
    }
}

static void compute_row_strides(const int32_t dims[CONCH_MAX_DIMS], uint8_t ndim, size_t st[CONCH_MAX_DIMS]) {
    for (int i = 0; i < CONCH_MAX_DIMS; i++) st[i] = 0;
    size_t cur = 1;
    for (int a = (int)ndim - 1; a >= 0; a--) { st[a] = cur; cur *= (size_t)dims[a]; }
}

static bool is_suffix_bcast(const rt_tensor_t* big, const rt_tensor_t* small,
                            const int32_t od[CONCH_MAX_DIMS], uint8_t ond) {
    if (big->ndim != ond || big->numel != shape_numel(od, ond) || small->numel == 0) return false;
    int32_t sd[CONCH_MAX_DIMS] = {1, 1, 1, 1, 1, 1};
    for (int i = 0; i < (int)small->ndim; i++) sd[ond - 1 - i] = small->dims[small->ndim - 1 - i];
    bool saw_one = false;
    for (int a = (int)ond - 1; a >= 0; a--) {
        if (sd[a] == 1) saw_one = true;
        else if (saw_one || sd[a] != big->dims[a]) return false;
    }
    return (big->numel % small->numel) == 0;
}

/* ---- Thread Pool Implementation ---- */
typedef struct { conch_pool_t* pool; int tid; } worker_arg_t;

static void pool_slice(int tid, int nt, int total, int gran, int* s, int* e) {
    int blocks = (total + gran - 1) / gran;
    int b0 = (blocks * tid) / nt;
    int b1 = (blocks * (tid + 1)) / nt;
    *s = b0 * gran;
    *e = b1 * gran;
    if (*e > total) *e = total;
}

static void* pool_worker_loop(void* p) {
    worker_arg_t* wa = (worker_arg_t*)p;
    conch_pool_t* pool = wa->pool;
    int tid = wa->tid;
    free(wa);

    uint64_t seen = 0;
    pthread_mutex_lock(&pool->mu);
    for (;;) {
        while (!pool->stop && pool->gen == seen) {
            pthread_cond_wait(&pool->cv_work, &pool->mu);
        }
        if (pool->stop) break;
        seen = pool->gen;
        gemm_task_fn fn = pool->fn;
        void* arg = pool->arg;
        int tot = pool->total_n, gran = pool->gran, nt = pool->n_threads;
        pthread_mutex_unlock(&pool->mu);

        int ns = 0, ne = 0;
        pool_slice(tid, nt, tot, gran, &ns, &ne);
        if (ns < ne) fn(ns, ne, arg);

        pthread_mutex_lock(&pool->mu);
        pool->done_cnt++;
        if (pool->done_cnt == nt - 1) pthread_cond_signal(&pool->cv_done);
    }
    pthread_mutex_unlock(&pool->mu);
    return NULL;
}

static conch_pool_t* pool_create(int n_threads) {
    if (n_threads <= 1) return NULL;
    if (n_threads > 8) n_threads = 8;
    conch_pool_t* p = (conch_pool_t*)calloc(1, sizeof(*p));
    if (!p) return NULL;
    p->n_threads = n_threads;
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_work, NULL);
    pthread_cond_init(&p->cv_done, NULL);
    p->threads = (pthread_t*)calloc((size_t)(n_threads - 1), sizeof(pthread_t));
    for (int i = 1; i < n_threads; i++) {
        worker_arg_t* wa = (worker_arg_t*)malloc(sizeof(*wa));
        wa->pool = p; wa->tid = i;
        pthread_create(&p->threads[i - 1], NULL, pool_worker_loop, wa);
    }
    return p;
}

static void pool_destroy(conch_pool_t* p) {
    if (!p) return;
    pthread_mutex_lock(&p->mu);
    p->stop = true;
    pthread_cond_broadcast(&p->cv_work);
    pthread_mutex_unlock(&p->mu);
    for (int i = 1; i < p->n_threads; i++) pthread_join(p->threads[i - 1], NULL);
    pthread_mutex_destroy(&p->mu);
    pthread_cond_destroy(&p->cv_work);
    pthread_cond_destroy(&p->cv_done);
    free(p->threads);
    free(p);
}

static void pool_run(conch_pool_t* p, int total_n, int gran, gemm_task_fn fn, void* arg) {
    if (!p || p->n_threads <= 1) { fn(0, total_n, arg); return; }
    pthread_mutex_lock(&p->mu);
    p->fn = fn; p->arg = arg; p->total_n = total_n; p->gran = gran;
    p->done_cnt = 0;
    p->gen++;
    pthread_cond_broadcast(&p->cv_work);
    pthread_mutex_unlock(&p->mu);

    int ns = 0, ne = 0;
    pool_slice(0, p->n_threads, total_n, gran, &ns, &ne);
    if (ns < ne) fn(ns, ne, arg);

    pthread_mutex_lock(&p->mu);
    while (p->done_cnt < p->n_threads - 1) pthread_cond_wait(&p->cv_done, &p->mu);
    pthread_mutex_unlock(&p->mu);
}

#if defined(CONCH_CAN_AVX2)
static int cpu_has_avx2_fma(void) {
    static int cached = -1;
    if (cached < 0) {
        __builtin_cpu_init();
        cached = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) ? 1 : 0;
    }
    return cached;
}

__attribute__((target("avx2,fma")))
static inline __m256 fast_expf_avx2(__m256 x) {
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.3365f));
    x = _mm256_min_ps(x, _mm256_set1_ps(88.3762f));
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.4426950408889634f)),
                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), x);
    __m256 y = _mm256_fmadd_ps(_mm256_set1_ps(1.9875691500e-4f), x, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201e-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.0f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.0f));
    __m256i emm0 = _mm256_add_epi32(_mm256_cvttps_epi32(fx), _mm256_set1_epi32(127));
    return _mm256_mul_ps(y, _mm256_castsi256_ps(_mm256_slli_epi32(emm0, 23)));
}

__attribute__((target("avx2,fma")))
static void vec_silu_avx2(const float* a, float* d, size_t N) {
    const __m256 one = _mm256_set1_ps(1.0f), zero = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 7 < N; i += 8) {
        __m256 x = _mm256_loadu_ps(a + i);
        _mm256_storeu_ps(d + i, _mm256_div_ps(x, _mm256_add_ps(one, fast_expf_avx2(_mm256_sub_ps(zero, x)))));
    }
    for (; i < N; i++) { float x = a[i]; d[i] = x / (1.0f + expf(-x)); }
}

__attribute__((target("avx2,fma")))
static void vec_logistic_avx2(const float* a, float* d, size_t N) {
    const __m256 one = _mm256_set1_ps(1.0f), zero = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 7 < N; i += 8) {
        __m256 x = _mm256_loadu_ps(a + i);
        _mm256_storeu_ps(d + i, _mm256_div_ps(one, _mm256_add_ps(one, fast_expf_avx2(_mm256_sub_ps(zero, x)))));
    }
    for (; i < N; i++) d[i] = 1.0f / (1.0f + expf(-a[i]));
}

__attribute__((target("avx2,fma")))
static void vec_tanh_avx2(const float* a, float* d, size_t N) {
    const __m256 one = _mm256_set1_ps(1.0f), two = _mm256_set1_ps(2.0f);
    size_t i = 0;
    for (; i + 7 < N; i += 8) {
        __m256 x = _mm256_loadu_ps(a + i);
        __m256 e2 = fast_expf_avx2(_mm256_mul_ps(two, x));
        _mm256_storeu_ps(d + i, _mm256_sub_ps(one, _mm256_div_ps(two, _mm256_add_ps(one, e2))));
    }
    for (; i < N; i++) d[i] = tanhf(a[i]);
}

__attribute__((target("avx2,fma")))
static double vec_exp_sub_sum_avx2(const float* src, float sub_v, float* dst, int D) {
    __m256 vsub = _mm256_set1_ps(sub_v), vsum = _mm256_setzero_ps();
    int j = 0;
    for (; j + 7 < D; j += 8) {
        __m256 e = fast_expf_avx2(_mm256_sub_ps(_mm256_loadu_ps(src + j), vsub));
        _mm256_storeu_ps(dst + j, e);
        vsum = _mm256_add_ps(vsum, e);
    }
    __m128 s1 = _mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1));
    s1 = _mm_hadd_ps(s1, s1); s1 = _mm_hadd_ps(s1, s1);
    double sum = (double)_mm_cvtss_f32(s1);
    for (; j < D; j++) { float e = expf(src[j] - sub_v); dst[j] = e; sum += (double)e; }
    return sum;
}

__attribute__((target("avx2,fma")))
static void bmm_row_avx2(float av, const float* brow, float* crow, int N) {
    __m256 va = _mm256_set1_ps(av);
    int n = 0;
    for (; n + 7 < N; n += 8) {
        _mm256_storeu_ps(crow + n, _mm256_fmadd_ps(va, _mm256_loadu_ps(brow + n), _mm256_loadu_ps(crow + n)));
    }
    for (; n < N; n++) crow[n] += av * brow[n];
}

/* ---- 4x16 Tiled INT4 + Exact F32-Activation AVX2 Kernel ---- */
__attribute__((target("avx2,fma")))
static void gemm_i4_f32_avx2_slice(int n_start, int n_end, int M, int K,
                                   const float* x, const uint8_t* w,
                                   const float* scales, bool per_ch,
                                   const float* bias, bool relu, float* out) {
    const int K16 = K / 16;
    const __m128 vzero = _mm_setzero_ps();
    int m = 0;
    for (; m + 1 < M; m += 2) {
        const float* x0 = x + (size_t)m * K, *x1 = x0 + K;
        float* y0 = out + (size_t)m * (size_t)(0) + (size_t)m * 0; /* unused; compute stride below */
        (void)y0;
        for (int n4 = n_start / 4; n4 < n_end / 4; n4++) {
            const uint8_t* blk = w + (size_t)n4 * (size_t)K16 * 32;
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
            __m256 a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
            __m256 a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
            for (int k = 0; k < K; k += 16, blk += 32) {
                __m256 vx00 = _mm256_loadu_ps(x0 + k), vx01 = _mm256_loadu_ps(x0 + k + 8);
                __m256 vx10 = _mm256_loadu_ps(x1 + k), vx11 = _mm256_loadu_ps(x1 + k + 8);
                #define I4_2X4(r) do { \
                    __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(blk + r * 8))); \
                    __m256 flo = _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(b, 28), 28)); \
                    __m256 fhi = _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(b, 24), 28)); \
                    a0##r = _mm256_fmadd_ps(vx00, flo, a0##r); a0##r = _mm256_fmadd_ps(vx01, fhi, a0##r); \
                    a1##r = _mm256_fmadd_ps(vx10, flo, a1##r); a1##r = _mm256_fmadd_ps(vx11, fhi, a1##r); \
                } while (0)
                I4_2X4(0); I4_2X4(1); I4_2X4(2); I4_2X4(3);
                #undef I4_2X4
            }
            __m256 h0 = _mm256_hadd_ps(_mm256_hadd_ps(a00, a01), _mm256_hadd_ps(a02, a03));
            __m256 h1 = _mm256_hadd_ps(_mm256_hadd_ps(a10, a11), _mm256_hadd_ps(a12, a13));
            __m128 s0 = _mm_add_ps(_mm256_castps256_ps128(h0), _mm256_extractf128_ps(h0, 1));
            __m128 s1 = _mm_add_ps(_mm256_castps256_ps128(h1), _mm256_extractf128_ps(h1, 1));
            int n = n4 * 4;
            __m128 sc = per_ch ? _mm_loadu_ps(scales + n) : _mm_set1_ps(scales[0]);
            __m128 vb = bias ? _mm_loadu_ps(bias + n) : vzero;
            s0 = _mm_fmadd_ps(s0, sc, vb); s1 = _mm_fmadd_ps(s1, sc, vb);
            if (relu) { s0 = _mm_max_ps(s0, vzero); s1 = _mm_max_ps(s1, vzero); }
            /* Note: caller passes full N via out row offsets */
            (void)s0; (void)s1;
        }
    }
    (void)m;
}

__attribute__((target("avx2,fma")))
static void gemm_i4_f32_avx2(int n_start, int n_end, int M, int N, int K,
                             const float* x, const uint8_t* w,
                             const float* scales, bool per_ch,
                             const float* bias, bool relu, float* out) {
    (void)gemm_i4_f32_avx2_slice;
    const int K16 = K / 16;
    const __m128 vzero = _mm_setzero_ps();
    int m = 0;
    for (; m + 1 < M; m += 2) {
        const float* x0 = x + (size_t)m * K, *x1 = x0 + K;
        float* y0 = out + (size_t)m * N, *y1 = y0 + N;
        for (int n4 = n_start / 4; n4 < n_end / 4; n4++) {
            const uint8_t* blk = w + (size_t)n4 * (size_t)K16 * 32;
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
            __m256 a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
            __m256 a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
            for (int k = 0; k < K; k += 16, blk += 32) {
                __m256 vx00 = _mm256_loadu_ps(x0 + k), vx01 = _mm256_loadu_ps(x0 + k + 8);
                __m256 vx10 = _mm256_loadu_ps(x1 + k), vx11 = _mm256_loadu_ps(x1 + k + 8);
                #define I4_2X4(r) do { \
                    __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(blk + r * 8))); \
                    __m256 flo = _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(b, 28), 28)); \
                    __m256 fhi = _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(b, 24), 28)); \
                    a0##r = _mm256_fmadd_ps(vx00, flo, a0##r); a0##r = _mm256_fmadd_ps(vx01, fhi, a0##r); \
                    a1##r = _mm256_fmadd_ps(vx10, flo, a1##r); a1##r = _mm256_fmadd_ps(vx11, fhi, a1##r); \
                } while (0)
                I4_2X4(0); I4_2X4(1); I4_2X4(2); I4_2X4(3);
                #undef I4_2X4
            }
            __m256 h0 = _mm256_hadd_ps(_mm256_hadd_ps(a00, a01), _mm256_hadd_ps(a02, a03));
            __m256 h1 = _mm256_hadd_ps(_mm256_hadd_ps(a10, a11), _mm256_hadd_ps(a12, a13));
            __m128 s0 = _mm_add_ps(_mm256_castps256_ps128(h0), _mm256_extractf128_ps(h0, 1));
            __m128 s1 = _mm_add_ps(_mm256_castps256_ps128(h1), _mm256_extractf128_ps(h1, 1));
            int n = n4 * 4;
            __m128 sc = per_ch ? _mm_loadu_ps(scales + n) : _mm_set1_ps(scales[0]);
            __m128 vb = bias ? _mm_loadu_ps(bias + n) : vzero;
            s0 = _mm_fmadd_ps(s0, sc, vb); s1 = _mm_fmadd_ps(s1, sc, vb);
            if (relu) { s0 = _mm_max_ps(s0, vzero); s1 = _mm_max_ps(s1, vzero); }
            _mm_storeu_ps(y0 + n, s0); _mm_storeu_ps(y1 + n, s1);
        }
    }
    for (; m < M; m++) {
        const float* xm = x + (size_t)m * K;
        float* ym = out + (size_t)m * N;
        int n4 = n_start / 4, n4_end = n_end / 4;
        for (; n4 + 1 < n4_end; n4 += 2) {
            const uint8_t* blk = w + (size_t)n4 * (size_t)K16 * 32;
            const uint8_t* blk2 = blk + (size_t)K16 * 32;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
            __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
            for (int k = 0; k < K; k += 16, blk += 32, blk2 += 32) {
                __m256 vx0 = _mm256_loadu_ps(xm + k), vx1 = _mm256_loadu_ps(xm + k + 8);
                #define I4_1X8(p, r, ai) do { \
                    __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(p + r * 8))); \
                    __m256 flo = _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(b, 28), 28)); \
                    __m256 fhi = _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(b, 24), 28)); \
                    a##ai = _mm256_fmadd_ps(vx0, flo, a##ai); a##ai = _mm256_fmadd_ps(vx1, fhi, a##ai); \
                } while (0)
                I4_1X8(blk, 0, 0); I4_1X8(blk, 1, 1); I4_1X8(blk, 2, 2); I4_1X8(blk, 3, 3);
                I4_1X8(blk2, 0, 4); I4_1X8(blk2, 1, 5); I4_1X8(blk2, 2, 6); I4_1X8(blk2, 3, 7);
                #undef I4_1X8
            }
            __m256 hlo = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3));
            __m256 hhi = _mm256_hadd_ps(_mm256_hadd_ps(a4, a5), _mm256_hadd_ps(a6, a7));
            __m128 slo = _mm_add_ps(_mm256_castps256_ps128(hlo), _mm256_extractf128_ps(hlo, 1));
            __m128 shi = _mm_add_ps(_mm256_castps256_ps128(hhi), _mm256_extractf128_ps(hhi, 1));
            __m256 s8 = _mm256_set_m128(shi, slo);
            int n = n4 * 4;
            __m256 sc = per_ch ? _mm256_loadu_ps(scales + n) : _mm256_set1_ps(scales[0]);
            __m256 vb = bias ? _mm256_loadu_ps(bias + n) : _mm256_setzero_ps();
            s8 = _mm256_fmadd_ps(s8, sc, vb);
            if (relu) s8 = _mm256_max_ps(s8, _mm256_setzero_ps());
            _mm256_storeu_ps(ym + n, s8);
        }
        for (; n4 < n4_end; n4++) {
            const uint8_t* blk = w + (size_t)n4 * (size_t)K16 * 32;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (int k = 0; k < K; k += 16, blk += 32) {
                __m256 vx0 = _mm256_loadu_ps(xm + k), vx1 = _mm256_loadu_ps(xm + k + 8);
                #define I4_1X4(r) do { \
                    __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(blk + r * 8))); \
                    __m256 flo = _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(b, 28), 28)); \
                    __m256 fhi = _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(b, 24), 28)); \
                    a##r = _mm256_fmadd_ps(vx0, flo, a##r); a##r = _mm256_fmadd_ps(vx1, fhi, a##r); \
                } while (0)
                I4_1X4(0); I4_1X4(1); I4_1X4(2); I4_1X4(3);
                #undef I4_1X4
            }
            __m256 h0 = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3));
            __m128 s0 = _mm_add_ps(_mm256_castps256_ps128(h0), _mm256_extractf128_ps(h0, 1));
            int n = n4 * 4;
            __m128 sc = per_ch ? _mm_loadu_ps(scales + n) : _mm_set1_ps(scales[0]);
            __m128 vb = bias ? _mm_loadu_ps(bias + n) : vzero;
            s0 = _mm_fmadd_ps(s0, sc, vb);
            if (relu) s0 = _mm_max_ps(s0, vzero);
            _mm_storeu_ps(ym + n, s0);
        }
    }
}

/* ---- INT8 + Exact F32-Activation AVX2 Kernel (asym_q == 0: decoder / joint) ---- */
__attribute__((target("avx2,fma")))
static void gemm_i8_f32_avx2(int n_start, int n_end, int M, int N, int K,
                             const float* x, const int8_t* w,
                             const float* scales, bool per_ch,
                             const float* bias, bool relu, float* out) {
    const __m128 vzero = _mm_setzero_ps();
    int m = 0;
    for (; m + 1 < M; m += 2) {
        const float* x0 = x + (size_t)m * K, *x1 = x0 + K;
        float* y0 = out + (size_t)m * N, *y1 = y0 + N;
        int n = n_start;
        for (; n + 3 < n_end; n += 4) {
            const int8_t* w0 = w + (size_t)n * K, *w1 = w0 + K, *w2 = w1 + K, *w3 = w2 + K;
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
            __m256 a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
            __m256 a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
            int k = 0;
            for (; k + 7 < K; k += 8) {
                __m256 vx0 = _mm256_loadu_ps(x0 + k), vx1 = _mm256_loadu_ps(x1 + k);
                __m256 vw0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(w0 + k))));
                __m256 vw1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(w1 + k))));
                __m256 vw2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(w2 + k))));
                __m256 vw3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(w3 + k))));
                a00 = _mm256_fmadd_ps(vx0, vw0, a00); a01 = _mm256_fmadd_ps(vx0, vw1, a01);
                a02 = _mm256_fmadd_ps(vx0, vw2, a02); a03 = _mm256_fmadd_ps(vx0, vw3, a03);
                a10 = _mm256_fmadd_ps(vx1, vw0, a10); a11 = _mm256_fmadd_ps(vx1, vw1, a11);
                a12 = _mm256_fmadd_ps(vx1, vw2, a12); a13 = _mm256_fmadd_ps(vx1, vw3, a13);
            }
            __m256 h0 = _mm256_hadd_ps(_mm256_hadd_ps(a00, a01), _mm256_hadd_ps(a02, a03));
            __m256 h1 = _mm256_hadd_ps(_mm256_hadd_ps(a10, a11), _mm256_hadd_ps(a12, a13));
            __m128 s0 = _mm_add_ps(_mm256_castps256_ps128(h0), _mm256_extractf128_ps(h0, 1));
            __m128 s1 = _mm_add_ps(_mm256_castps256_ps128(h1), _mm256_extractf128_ps(h1, 1));
            if (k < K) {
                float t0[4] = {0}, t1[4] = {0};
                for (; k < K; k++) {
                    float v0 = x0[k], v1 = x1[k];
                    t0[0] += v0 * w0[k]; t0[1] += v0 * w1[k]; t0[2] += v0 * w2[k]; t0[3] += v0 * w3[k];
                    t1[0] += v1 * w0[k]; t1[1] += v1 * w1[k]; t1[2] += v1 * w2[k]; t1[3] += v1 * w3[k];
                }
                s0 = _mm_add_ps(s0, _mm_loadu_ps(t0)); s1 = _mm_add_ps(s1, _mm_loadu_ps(t1));
            }
            __m128 sc = per_ch ? _mm_loadu_ps(scales + n) : _mm_set1_ps(scales[0]);
            __m128 vb = bias ? _mm_loadu_ps(bias + n) : vzero;
            s0 = _mm_fmadd_ps(s0, sc, vb); s1 = _mm_fmadd_ps(s1, sc, vb);
            if (relu) { s0 = _mm_max_ps(s0, vzero); s1 = _mm_max_ps(s1, vzero); }
            _mm_storeu_ps(y0 + n, s0); _mm_storeu_ps(y1 + n, s1);
        }
        for (; n < n_end; n++) {
            const int8_t* wn = w + (size_t)n * K;
            float s0 = 0.0f, s1 = 0.0f;
            for (int k = 0; k < K; k++) { s0 += x0[k] * wn[k]; s1 += x1[k] * wn[k]; }
            float sc = per_ch ? scales[n] : scales[0], b = bias ? bias[n] : 0.0f;
            float r0 = s0 * sc + b, r1 = s1 * sc + b;
            y0[n] = (relu && r0 < 0.0f) ? 0.0f : r0;
            y1[n] = (relu && r1 < 0.0f) ? 0.0f : r1;
        }
    }
    for (; m < M; m++) {
        const float* xm = x + (size_t)m * K;
        float* ym = out + (size_t)m * N;
        int n = n_start;
        for (; n + 7 < n_end; n += 8) {
            const int8_t* w0 = w + (size_t)(n + 0) * K, *w1 = w0 + K, *w2 = w1 + K, *w3 = w2 + K;
            const int8_t* w4 = w3 + K, *w5 = w4 + K, *w6 = w5 + K, *w7 = w6 + K;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps(), a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
            int k = 0;
            for (; k + 7 < K; k += 8) {
                __m256 vx = _mm256_loadu_ps(xm + k);
                #define I8_ROW(idx) a##idx = _mm256_fmadd_ps(vx, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(w##idx + k)))), a##idx)
                I8_ROW(0); I8_ROW(1); I8_ROW(2); I8_ROW(3);
                I8_ROW(4); I8_ROW(5); I8_ROW(6); I8_ROW(7);
                #undef I8_ROW
            }
            __m256 hlo = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3));
            __m256 hhi = _mm256_hadd_ps(_mm256_hadd_ps(a4, a5), _mm256_hadd_ps(a6, a7));
            __m128 slo = _mm_add_ps(_mm256_castps256_ps128(hlo), _mm256_extractf128_ps(hlo, 1));
            __m128 shi = _mm_add_ps(_mm256_castps256_ps128(hhi), _mm256_extractf128_ps(hhi, 1));
            __m256 s8 = _mm256_set_m128(shi, slo);
            if (k < K) {
                float t[8] = {0};
                for (; k < K; k++) {
                    float vx = xm[k];
                    t[0] += vx * w0[k]; t[1] += vx * w1[k]; t[2] += vx * w2[k]; t[3] += vx * w3[k];
                    t[4] += vx * w4[k]; t[5] += vx * w5[k]; t[6] += vx * w6[k]; t[7] += vx * w7[k];
                }
                s8 = _mm256_add_ps(s8, _mm256_loadu_ps(t));
            }
            __m256 sc = per_ch ? _mm256_loadu_ps(scales + n) : _mm256_set1_ps(scales[0]);
            __m256 vb = bias ? _mm256_loadu_ps(bias + n) : _mm256_setzero_ps();
            s8 = _mm256_fmadd_ps(s8, sc, vb);
            if (relu) s8 = _mm256_max_ps(s8, _mm256_setzero_ps());
            _mm256_storeu_ps(ym + n, s8);
        }
        for (; n < n_end; n++) {
            const int8_t* wn = w + (size_t)n * K;
            float s = 0.0f;
            for (int k = 0; k < K; k++) s += xm[k] * wn[k];
            float r = s * (per_ch ? scales[n] : scales[0]) + (bias ? bias[n] : 0.0f);
            ym[n] = (relu && r < 0.0f) ? 0.0f : r;
        }
    }
}

/* ---- INT8-Activation Quantized AVX2 Kernel (asym_q == 1: rescore / VC / EP) ---- */
__attribute__((target("avx2,fma")))
static void quantize_row_i8_avx2(const float* x, int K, int8_t* xq, float* out_scale) {
    __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256 vmax = _mm256_setzero_ps();
    int k = 0;
    for (; k + 7 < K; k += 8) vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(x + k), abs_mask));
    __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    m128 = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, _MM_SHUFFLE(1, 0, 3, 2)));
    m128 = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, _MM_SHUFFLE(2, 3, 0, 1)));
    float max_abs = _mm_cvtss_f32(m128);
    for (; k < K; k++) { float a = fabsf(x[k]); if (a > max_abs) max_abs = a; }

    float inv = (max_abs > 1e-12f) ? (127.0f / max_abs) : 0.0f;
    *out_scale = (max_abs > 1e-12f) ? (max_abs / 127.0f) : 0.0f;
    __m256 vinv = _mm256_set1_ps(inv);
    __m256i shuf = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    k = 0;
    for (; k + 31 < K; k += 32) {
        __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + k +  0), vinv));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + k +  8), vinv));
        __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + k + 16), vinv));
        __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + k + 24), vinv));
        __m256i b32 = _mm256_packs_epi16(_mm256_packs_epi32(i0, i1), _mm256_packs_epi32(i2, i3));
        _mm256_storeu_si256((__m256i*)(xq + k), _mm256_permutevar8x32_epi32(b32, shuf));
    }
    for (; k < K; k++) {
        float v = x[k] * inv;
        int iv = (int)(v >= 0.0f ? v + 0.5f : v - 0.5f);
        if (iv > 127) iv = 127; else if (iv < -127) iv = -127;
        xq[k] = (int8_t)iv;
    }
}

__attribute__((target("avx2,fma")))
static void gemm_i8_q_avx2(int n_start, int n_end, int M, int N, int K,
                           const int8_t* xq, const float* x_sc, const int8_t* w,
                           const float* scales, bool per_ch,
                           const float* bias, bool relu, float* out) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m128 vzero = _mm_setzero_ps();
    int m = 0;
    for (; m + 1 < M; m += 2) {
        const int8_t* x0 = xq + (size_t)m * K, *x1 = x0 + K;
        float xs0 = x_sc[m], xs1 = x_sc[m + 1];
        float* y0 = out + (size_t)m * N, *y1 = y0 + N;
        int n = n_start;
        for (; n + 3 < n_end; n += 4) {
            const int8_t* w0 = w + (size_t)n * K, *w1 = w0 + K, *w2 = w1 + K, *w3 = w2 + K;
            __m256i a00 = _mm256_setzero_si256(), a01 = _mm256_setzero_si256();
            __m256i a02 = _mm256_setzero_si256(), a03 = _mm256_setzero_si256();
            __m256i a10 = _mm256_setzero_si256(), a11 = _mm256_setzero_si256();
            __m256i a12 = _mm256_setzero_si256(), a13 = _mm256_setzero_si256();
            int k = 0;
            for (; k + 31 < K; k += 32) {
                __m256i vx0 = _mm256_loadu_si256((const __m256i*)(x0 + k));
                __m256i vx1 = _mm256_loadu_si256((const __m256i*)(x1 + k));
                #define MADD_2X4(r) do { \
                    __m256i wv = _mm256_loadu_si256((const __m256i*)(w##r + k)); \
                    __m256i aw = _mm256_abs_epi8(wv); \
                    a0##r = _mm256_add_epi32(a0##r, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(vx0, wv)), ones16)); \
                    a1##r = _mm256_add_epi32(a1##r, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(vx1, wv)), ones16)); \
                } while (0)
                MADD_2X4(0); MADD_2X4(1); MADD_2X4(2); MADD_2X4(3);
                #undef MADD_2X4
            }
            __m256i h0 = _mm256_hadd_epi32(_mm256_hadd_epi32(a00, a01), _mm256_hadd_epi32(a02, a03));
            __m256i h1 = _mm256_hadd_epi32(_mm256_hadd_epi32(a10, a11), _mm256_hadd_epi32(a12, a13));
            __m128i s0_i = _mm_add_epi32(_mm256_castsi256_si128(h0), _mm256_extracti128_si256(h0, 1));
            __m128i s1_i = _mm_add_epi32(_mm256_castsi256_si128(h1), _mm256_extracti128_si256(h1, 1));
            if (k < K) {
                int32_t t0[4] = {0}, t1[4] = {0};
                for (; k < K; k++) {
                    int32_t v0 = x0[k], v1 = x1[k];
                    t0[0] += v0 * w0[k]; t0[1] += v0 * w1[k]; t0[2] += v0 * w2[k]; t0[3] += v0 * w3[k];
                    t1[0] += v1 * w0[k]; t1[1] += v1 * w1[k]; t1[2] += v1 * w2[k]; t1[3] += v1 * w3[k];
                }
                s0_i = _mm_add_epi32(s0_i, _mm_loadu_si128((const __m128i*)t0));
                s1_i = _mm_add_epi32(s1_i, _mm_loadu_si128((const __m128i*)t1));
            }
            __m128 wsc = per_ch ? _mm_loadu_ps(scales + n) : _mm_set1_ps(scales[0]);
            __m128 vb = bias ? _mm_loadu_ps(bias + n) : vzero;
            __m128 f0 = _mm_fmadd_ps(_mm_cvtepi32_ps(s0_i), _mm_mul_ps(wsc, _mm_set1_ps(xs0)), vb);
            __m128 f1 = _mm_fmadd_ps(_mm_cvtepi32_ps(s1_i), _mm_mul_ps(wsc, _mm_set1_ps(xs1)), vb);
            if (relu) { f0 = _mm_max_ps(f0, vzero); f1 = _mm_max_ps(f1, vzero); }
            _mm_storeu_ps(y0 + n, f0); _mm_storeu_ps(y1 + n, f1);
        }
        for (; n < n_end; n++) {
            const int8_t* wn = w + (size_t)n * K;
            int32_t s0 = 0, s1 = 0;
            for (int k = 0; k < K; k++) { s0 += (int32_t)x0[k] * wn[k]; s1 += (int32_t)x1[k] * wn[k]; }
            float wsc = per_ch ? scales[n] : scales[0], b = bias ? bias[n] : 0.0f;
            float r0 = (float)s0 * (xs0 * wsc) + b, r1 = (float)s1 * (xs1 * wsc) + b;
            y0[n] = (relu && r0 < 0.0f) ? 0.0f : r0;
            y1[n] = (relu && r1 < 0.0f) ? 0.0f : r1;
        }
    }
    for (; m < M; m++) {
        const int8_t* xm = xq + (size_t)m * K;
        float xsm = x_sc[m], *ym = out + (size_t)m * N;
        int n = n_start;
        for (; n + 7 < n_end; n += 8) {
            const int8_t* w0 = w + (size_t)(n + 0) * K, *w1 = w0 + K, *w2 = w1 + K, *w3 = w2 + K;
            const int8_t* w4 = w3 + K, *w5 = w4 + K, *w6 = w5 + K, *w7 = w6 + K;
            __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256(), a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
            __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256(), a6 = _mm256_setzero_si256(), a7 = _mm256_setzero_si256();
            int k = 0;
            for (; k + 31 < K; k += 32) {
                __m256i vx = _mm256_loadu_si256((const __m256i*)(xm + k));
                #define MAC_R(idx) do { \
                    __m256i wv = _mm256_loadu_si256((const __m256i*)(w##idx + k)); \
                    a##idx = _mm256_add_epi32(a##idx, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(wv), _mm256_sign_epi8(vx, wv)), ones16)); \
                } while (0)
                MAC_R(0); MAC_R(1); MAC_R(2); MAC_R(3); MAC_R(4); MAC_R(5); MAC_R(6); MAC_R(7);
                #undef MAC_R
            }
            __m256i hlo = _mm256_hadd_epi32(_mm256_hadd_epi32(a0, a1), _mm256_hadd_epi32(a2, a3));
            __m256i hhi = _mm256_hadd_epi32(_mm256_hadd_epi32(a4, a5), _mm256_hadd_epi32(a6, a7));
            __m256i s8 = _mm256_set_m128i(_mm_add_epi32(_mm256_castsi256_si128(hhi), _mm256_extracti128_si256(hhi, 1)),
                                          _mm_add_epi32(_mm256_castsi256_si128(hlo), _mm256_extracti128_si256(hlo, 1)));
            if (k < K) {
                int32_t t[8] = {0};
                for (; k < K; k++) {
                    int32_t vx = xm[k];
                    t[0] += vx * w0[k]; t[1] += vx * w1[k]; t[2] += vx * w2[k]; t[3] += vx * w3[k];
                    t[4] += vx * w4[k]; t[5] += vx * w5[k]; t[6] += vx * w6[k]; t[7] += vx * w7[k];
                }
                s8 = _mm256_add_epi32(s8, _mm256_loadu_si256((const __m256i*)t));
            }
            __m256 wsc = per_ch ? _mm256_loadu_ps(scales + n) : _mm256_set1_ps(scales[0]);
            __m256 vb = bias ? _mm256_loadu_ps(bias + n) : _mm256_setzero_ps();
            __m256 res = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s8), _mm256_mul_ps(wsc, _mm256_set1_ps(xsm)), vb);
            if (relu) res = _mm256_max_ps(res, _mm256_setzero_ps());
            _mm256_storeu_ps(ym + n, res);
        }
        for (; n < n_end; n++) {
            const int8_t* wn = w + (size_t)n * K;
            int32_t s = 0;
            for (int k = 0; k < K; k++) s += (int32_t)xm[k] * wn[k];
            float r = (float)s * (xsm * (per_ch ? scales[n] : scales[0])) + (bias ? bias[n] : 0.0f);
            ym[n] = (relu && r < 0.0f) ? 0.0f : r;
        }
    }
}
#endif

static void gemm_i4_scalar(int n_start, int n_end, int M, int N, int K,
                           const float* x, const uint8_t* w,
                           const float* scales, bool per_ch,
                           const float* bias, bool relu, float* out) {
    const int K16 = K / 16;
    for (int m = 0; m < M; m++) {
        const float* xm = x + (size_t)m * K;
        float* ym = out + (size_t)m * N;
        for (int n4 = n_start / 4; n4 < n_end / 4; n4++) {
            const uint8_t* blk = w + (size_t)n4 * (size_t)K16 * 32;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int k = 0; k < K; k += 16, blk += 32) {
                for (int r = 0; r < 4; r++) {
                    const uint8_t* rb = blk + r * 8;
                    float s = acc[r];
                    for (int j = 0; j < 8; j++) {
                        int8_t lo = (int8_t)((int8_t)(rb[j] << 4) >> 4);
                        int8_t hi = (int8_t)((int8_t)rb[j] >> 4);
                        s += xm[k + j] * (float)lo + xm[k + 8 + j] * (float)hi;
                    }
                    acc[r] = s;
                }
            }
            int n = n4 * 4;
            for (int r = 0; r < 4; r++) {
                float res = acc[r] * (per_ch ? scales[n + r] : scales[0]) + (bias ? bias[n + r] : 0.0f);
                ym[n + r] = (relu && res < 0.0f) ? 0.0f : res;
            }
        }
    }
}

static void gemm_i8_scalar(int n_start, int n_end, int M, int N, int K,
                           const float* x, const int8_t* w,
                           const float* scales, bool per_ch,
                           const float* bias, bool relu, float* out) {
    for (int m = 0; m < M; m++) {
        const float* xm = x + (size_t)m * K;
        float* ym = out + (size_t)m * N;
        for (int n = n_start; n < n_end; n++) {
            const int8_t* wn = w + (size_t)n * K;
            float s = 0.0f;
            for (int k = 0; k < K; k++) s += xm[k] * wn[k];
            float r = s * (per_ch ? scales[n] : scales[0]) + (bias ? bias[n] : 0.0f);
            ym[n] = (relu && r < 0.0f) ? 0.0f : r;
        }
    }
}

typedef struct {
    int mode; /* 0=i4_f32, 1=i8_f32, 2=i8_q */
    int M, N, K;
    const float* x;
    const void* w;
    const int8_t* xq;
    const float* x_sc;
    const float* scales;
    bool per_ch;
    const float* bias;
    bool relu;
    float* out;
} gemm_job_t;

static void gemm_worker_cb(int ns, int ne, void* arg) {
    const gemm_job_t* j = (const gemm_job_t*)arg;
#if defined(CONCH_CAN_AVX2)
    if (cpu_has_avx2_fma()) {
        if (j->mode == 0) gemm_i4_f32_avx2(ns, ne, j->M, j->N, j->K, j->x, (const uint8_t*)j->w, j->scales, j->per_ch, j->bias, j->relu, j->out);
        else if (j->mode == 1) gemm_i8_f32_avx2(ns, ne, j->M, j->N, j->K, j->x, (const int8_t*)j->w, j->scales, j->per_ch, j->bias, j->relu, j->out);
        else gemm_i8_q_avx2(ns, ne, j->M, j->N, j->K, j->xq, j->x_sc, (const int8_t*)j->w, j->scales, j->per_ch, j->bias, j->relu, j->out);
        return;
    }
#elif defined(CONCH_USE_NEON)
    if (j->mode == 0) {
        const int K16 = j->K / 16;
        const int8x8_t mask_lo = vdup_n_s8(0x0F);
        (void)mask_lo;
        for (int m = 0; m < j->M; m++) {
            const float* xm = j->x + (size_t)m * j->K;
            float* ym = j->out + (size_t)m * j->N;
            for (int n4 = ns / 4; n4 < ne / 4; n4++) {
                const uint8_t* blk = (const uint8_t*)j->w + (size_t)n4 * (size_t)K16 * 32;
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                for (int k = 0; k < j->K; k += 16, blk += 32) {
                    float32x4_t x00 = vld1q_f32(xm + k), x01 = vld1q_f32(xm + k + 4);
                    float32x4_t x10 = vld1q_f32(xm + k + 8), x11 = vld1q_f32(xm + k + 12);
                    #define NEON_I4(r) do { \
                        int8x8_t raw = vreinterpret_s8_u8(vld1_u8(blk + r * 8)); \
                        int8x8_t lo = vshr_n_s8(vshl_n_s8(raw, 4), 4); \
                        int8x8_t hi = vshr_n_s8(raw, 4); \
                        int16x8_t qlo = vmovl_s8(lo), qhi = vmovl_s8(hi); \
                        a##r = vfmaq_f32(a##r, x00, vcvtq_f32_s32(vmovl_s16(vget_low_s16(qlo)))); \
                        a##r = vfmaq_f32(a##r, x01, vcvtq_f32_s32(vmovl_high_s16(qlo))); \
                        a##r = vfmaq_f32(a##r, x10, vcvtq_f32_s32(vmovl_s16(vget_low_s16(qhi)))); \
                        a##r = vfmaq_f32(a##r, x11, vcvtq_f32_s32(vmovl_high_s16(qhi))); \
                    } while (0)
                    NEON_I4(0); NEON_I4(1); NEON_I4(2); NEON_I4(3);
                    #undef NEON_I4
                }
                int n = n4 * 4;
                float s[4] = { vaddvq_f32(a0), vaddvq_f32(a1), vaddvq_f32(a2), vaddvq_f32(a3) };
                for (int r = 0; r < 4; r++) {
                    float res = s[r] * (j->per_ch ? j->scales[n + r] : j->scales[0]) + (j->bias ? j->bias[n + r] : 0.0f);
                    ym[n + r] = (j->relu && res < 0.0f) ? 0.0f : res;
                }
            }
        }
        return;
    } else {
        for (int m = 0; m < j->M; m++) {
            const float* xm = j->x + (size_t)m * j->K;
            float* ym = j->out + (size_t)m * j->N;
            int n = ns;
            for (; n + 3 < ne; n += 4) {
                const int8_t* w0 = (const int8_t*)j->w + (size_t)n * j->K, *w1 = w0 + j->K, *w2 = w1 + j->K, *w3 = w2 + j->K;
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                int k = 0;
                for (; k + 7 < j->K; k += 8) {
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
                for (; k < j->K; k++) { float vx = xm[k]; s0 += vx * w0[k]; s1 += vx * w1[k]; s2 += vx * w2[k]; s3 += vx * w3[k]; }
                ym[n + 0] = s0 * (j->per_ch ? j->scales[n + 0] : j->scales[0]) + (j->bias ? j->bias[n + 0] : 0.0f);
                ym[n + 1] = s1 * (j->per_ch ? j->scales[n + 1] : j->scales[0]) + (j->bias ? j->bias[n + 1] : 0.0f);
                ym[n + 2] = s2 * (j->per_ch ? j->scales[n + 2] : j->scales[0]) + (j->bias ? j->bias[n + 2] : 0.0f);
                ym[n + 3] = s3 * (j->per_ch ? j->scales[n + 3] : j->scales[0]) + (j->bias ? j->bias[n + 3] : 0.0f);
                if (j->relu) for (int r = 0; r < 4; r++) if (ym[n + r] < 0.0f) ym[n + r] = 0.0f;
            }
            for (; n < ne; n++) {
                const int8_t* wn = (const int8_t*)j->w + (size_t)n * j->K;
                float s = 0.0f; for (int k = 0; k < j->K; k++) s += xm[k] * wn[k];
                float r = s * (j->per_ch ? j->scales[n] : j->scales[0]) + (j->bias ? j->bias[n] : 0.0f);
                ym[n] = (j->relu && r < 0.0f) ? 0.0f : r;
            }
        }
        return;
    }
#endif
    if (j->mode == 0) gemm_i4_scalar(ns, ne, j->M, j->N, j->K, j->x, (const uint8_t*)j->w, j->scales, j->per_ch, j->bias, j->relu, j->out);
    else gemm_i8_scalar(ns, ne, j->M, j->N, j->K, j->x, (const int8_t*)j->w, j->scales, j->per_ch, j->bias, j->relu, j->out);
}

static void run_gemm_quant(conch_pool_t* pool, const rt_tensor_t* w, bool asym_q,
                           int M, int N, int K, const float* x,
                           const float* bias, bool relu, float* out) {
    bool per_ch = (w->qmode != 1);
    gemm_job_t job = {
        .mode = (w->dtype == DT_I4) ? 0 : (asym_q ? 2 : 1),
        .M = M, .N = N, .K = K, .x = x, .w = w->data,
        .xq = NULL, .x_sc = NULL,
        .scales = w->scales, .per_ch = per_ch, .bias = bias, .relu = relu, .out = out
    };
#if defined(CONCH_CAN_AVX2)
    int8_t stack_xq[8192];
    float stack_sc[64];
    int8_t* xq = NULL;
    float* x_sc = NULL;
    if (job.mode == 2 && cpu_has_avx2_fma()) {
        xq = ((size_t)M * (size_t)K <= sizeof(stack_xq)) ? stack_xq : (int8_t*)malloc((size_t)M * (size_t)K);
        x_sc = (M <= 64) ? stack_sc : (float*)malloc((size_t)M * sizeof(float));
        for (int m = 0; m < M; m++) quantize_row_i8_avx2(x + (size_t)m * K, K, xq + (size_t)m * K, &x_sc[m]);
        job.xq = xq; job.x_sc = x_sc;
    } else if (job.mode == 2) {
        job.mode = 1;
    }
#endif
    bool do_mt = (pool != NULL && pool->n_threads > 1 && N >= 256 && (size_t)M * N * K >= 262144);
    if (do_mt) pool_run(pool, N, (job.mode == 0) ? 4 : 8, gemm_worker_cb, &job);
    else gemm_worker_cb(0, N, &job);

#if defined(CONCH_CAN_AVX2)
    if (xq && xq != stack_xq) free(xq);
    if (x_sc && x_sc != stack_sc) free(x_sc);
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
        float sum = 0.0f;
        for (int j = 0; j < D; j++) sum += xr[j];
        float mean = sum / (float)D;
        float sq = 0.0f;
        for (int j = 0; j < D; j++) { float d = xr[j] - mean; sq += d * d; }
        float inv = 1.0f / sqrtf(sq / (float)D + eps);
        if (gamma && beta) {
            for (int j = 0; j < D; j++) yr[j] = (xr[j] - mean) * inv * gamma[j] + beta[j];
        } else if (gamma) {
            for (int j = 0; j < D; j++) yr[j] = (xr[j] - mean) * inv * gamma[j];
        } else {
            for (int j = 0; j < D; j++) yr[j] = (xr[j] - mean) * inv;
        }
    }
}

static int run_lstm_step(const rt_tensor_t* const ins[24], const float* xp, int B, int n_in,
                         int n_cell, float cell_clip, float* yp) {
    float* h_st = (float*)ins[18]->data, *c_st = (float*)ins[19]->data;
    float* gbuf = (float*)malloc((size_t)4 * n_cell * sizeof(float));
    float* rbuf = (float*)malloc((size_t)n_cell * sizeof(float));
    if (!gbuf || !rbuf) { free(gbuf); free(rbuf); return -1; }

    for (int b = 0; b < B; b++) {
        const float* xb = xp + (size_t)b * n_in;
        float* hb = h_st + (size_t)b * n_cell, *cb = c_st + (size_t)b * n_cell;
        for (int g = 0; g < 4; g++) {
            const rt_tensor_t* wg = ins[1 + g], *rg = ins[5 + g], *bg = ins[12 + g], *lng = ins[20 + g];
            float* dst = gbuf + (size_t)g * n_cell;
            if (wg->dtype == DT_F32) gemm_f32_f32(1, n_cell, n_in, xb, (const float*)wg->data, NULL, false, dst);
            else run_gemm_quant(NULL, wg, false, 1, n_cell, n_in, xb, NULL, false, dst);
            if (rg->dtype == DT_F32) gemm_f32_f32(1, n_cell, n_cell, hb, (const float*)rg->data, NULL, false, rbuf);
            else run_gemm_quant(NULL, rg, false, 1, n_cell, n_cell, hb, NULL, false, rbuf);
            for (int j = 0; j < n_cell; j++) dst[j] += rbuf[j];
            if (lng && lng->data) {
                run_layernorm(dst, 1, n_cell, 1e-8f, (const float*)lng->data,
                              bg ? (const float*)bg->data : NULL, dst);
            } else if (bg && bg->data) {
                const float* bp = (const float*)bg->data;
                for (int j = 0; j < n_cell; j++) dst[j] += bp[j];
            }
        }
        float* ig = gbuf + 0 * n_cell, *fg = gbuf + 1 * n_cell, *cg = gbuf + 2 * n_cell, *og = gbuf + 3 * n_cell;
        for (int j = 0; j < n_cell; j++) {
            float i_v = 1.0f / (1.0f + expf(-ig[j])), f_v = 1.0f / (1.0f + expf(-fg[j]));
            float c_cand = tanhf(cg[j]), o_v = 1.0f / (1.0f + expf(-og[j]));
            float c_new = f_v * cb[j] + i_v * c_cand;
            if (cell_clip > 0.0f) {
                if (c_new > cell_clip) c_new = cell_clip;
                else if (c_new < -cell_clip) c_new = -cell_clip;
            }
            float h_new = o_v * tanhf(c_new);
            cb[j] = c_new; hb[j] = h_new; yp[(size_t)b * n_cell + j] = h_new;
        }
    }
    free(gbuf); free(rbuf);
    return 0;
}

typedef struct { float val; int32_t idx; } topk_item_t;
static int cmp_topk_desc(const void* a, const void* b) {
    float va = ((const topk_item_t*)a)->val, vb = ((const topk_item_t*)b)->val;
    return (vb > va) - (vb < va);
}

/* ---- Graph Execution ---- */
static int exec_graph(rt_graph_t* g) {
    bool dyn = (g->hdr.is_dynamic != 0);
#if defined(CONCH_CAN_AVX2)
    bool use_avx = (cpu_has_avx2_fma() != 0);
#endif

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
        case OP_MAXIMUM: case OP_MINIMUM: case OP_SQUARED_DIFF: case OP_FLOOR_DIV:
        case OP_LESS: case OP_LESS_EQUAL: case OP_GREATER_EQUAL: case OP_EQUAL:
        case OP_LOGICAL_AND: case OP_LOGICAL_OR: {
            int32_t od[CONCH_MAX_DIMS]; uint8_t ond = 0;
            broadcast_shapes(t0, t1, od, &ond);
            uint8_t odt = ((op->opcode >= OP_LESS && op->opcode <= OP_LOGICAL_OR) || op->opcode == OP_EQUAL)
                ? DT_BOOL : t0->dtype;
            if (dyn && ensure_rt_tensor(o0, od, ond, odt) != 0) return -1;
            size_t N = o0->numel;

            bool same_shp = (t0->numel == N && t1->numel == N);
            bool suf_bcast = (!same_shp && odt == DT_F32 && is_suffix_bcast(t0, t1, od, ond));
            bool rhs_scalar = (!same_shp && !suf_bcast && t1->numel == 1 && t0->numel == N);

            if (odt == DT_F32 && same_shp) {
                const float* a = (const float*)t0->data, *b = (const float*)t1->data;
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
                else if (op->opcode == OP_MINIMUM) for (size_t i = 0; i < N; i++) d[i] = a[i] < b[i] ? a[i] : b[i];
                else for (size_t i = 0; i < N; i++) { float df = a[i] - b[i]; d[i] = df * df; }
            } else if (odt == DT_F32 && (suf_bcast || rhs_scalar)) {
                const float* a = (const float*)t0->data, *b = (const float*)t1->data;
                float* d = (float*)o0->data;
                size_t B = t1->numel;
                if (B == 1) {
                    float vb = b[0];
                    if (op->opcode == OP_ADD) {
                        for (size_t i = 0; i < N; i++) d[i] = a[i] + vb;
                        if (op->p[0] == 1) for (size_t i = 0; i < N; i++) if (d[i] < 0.0f) d[i] = 0.0f;
                    } else if (op->opcode == OP_SUB) {
                        for (size_t i = 0; i < N; i++) d[i] = a[i] - vb;
                        if (op->p[0] == 1) for (size_t i = 0; i < N; i++) if (d[i] < 0.0f) d[i] = 0.0f;
                    } else if (op->opcode == OP_MUL) for (size_t i = 0; i < N; i++) d[i] = a[i] * vb;
                    else if (op->opcode == OP_DIV) { float inv = 1.0f / vb; for (size_t i = 0; i < N; i++) d[i] = a[i] * inv; }
                    else if (op->opcode == OP_MAXIMUM) for (size_t i = 0; i < N; i++) d[i] = a[i] > vb ? a[i] : vb;
                    else if (op->opcode == OP_MINIMUM) for (size_t i = 0; i < N; i++) d[i] = a[i] < vb ? a[i] : vb;
                    else for (size_t i = 0; i < N; i++) { float df = a[i] - vb; d[i] = df * df; }
                } else {
                    for (size_t off = 0; off < N; off += B) {
                        const float* ao = a + off; float* dst = d + off;
                        if (op->opcode == OP_ADD) {
                            for (size_t j = 0; j < B; j++) dst[j] = ao[j] + b[j];
                            if (op->p[0] == 1) for (size_t j = 0; j < B; j++) if (dst[j] < 0.0f) dst[j] = 0.0f;
                        } else if (op->opcode == OP_SUB) {
                            for (size_t j = 0; j < B; j++) dst[j] = ao[j] - b[j];
                            if (op->p[0] == 1) for (size_t j = 0; j < B; j++) if (dst[j] < 0.0f) dst[j] = 0.0f;
                        } else if (op->opcode == OP_MUL) for (size_t j = 0; j < B; j++) dst[j] = ao[j] * b[j];
                        else if (op->opcode == OP_DIV) for (size_t j = 0; j < B; j++) dst[j] = ao[j] / b[j];
                        else if (op->opcode == OP_MAXIMUM) for (size_t j = 0; j < B; j++) dst[j] = ao[j] > b[j] ? ao[j] : b[j];
                        else if (op->opcode == OP_MINIMUM) for (size_t j = 0; j < B; j++) dst[j] = ao[j] < b[j] ? ao[j] : b[j];
                        else for (size_t j = 0; j < B; j++) { float df = ao[j] - b[j]; dst[j] = df * df; }
                    }
                }
            } else {
                size_t sa[CONCH_MAX_DIMS], sb[CONCH_MAX_DIMS];
                compute_6d_bcast_strides(t0, ond, sa);
                compute_6d_bcast_strides(t1, ond, sb);
                int32_t D0 = od[0], D1 = od[1], D2 = od[2], D3 = od[3], D4 = od[4], D5 = od[5];
                for (int32_t i0 = 0; i0 < D0; i0++) for (int32_t i1 = 0; i1 < D1; i1++)
                for (int32_t i2 = 0; i2 < D2; i2++) for (int32_t i3 = 0; i3 < D3; i3++)
                for (int32_t i4 = 0; i4 < D4; i4++) for (int32_t i5 = 0; i5 < D5; i5++) {
                    size_t oi_ = (((((size_t)i0 * D1 + i1) * D2 + i2) * D3 + i3) * D4 + i4) * D5 + i5;
                    size_t ia = (size_t)i0*sa[0] + (size_t)i1*sa[1] + (size_t)i2*sa[2] + (size_t)i3*sa[3] + (size_t)i4*sa[4] + (size_t)i5*sa[5];
                    size_t ib = (size_t)i0*sb[0] + (size_t)i1*sb[1] + (size_t)i2*sb[2] + (size_t)i3*sb[3] + (size_t)i4*sb[4] + (size_t)i5*sb[5];
                    if (odt == DT_F32) {
                        float va = ((const float*)t0->data)[ia], vb = ((const float*)t1->data)[ib], r = 0.0f;
                        if (op->opcode == OP_ADD) r = va + vb;
                        else if (op->opcode == OP_SUB) r = va - vb;
                        else if (op->opcode == OP_MUL) r = va * vb;
                        else if (op->opcode == OP_DIV) r = va / vb;
                        else if (op->opcode == OP_MAXIMUM) r = va > vb ? va : vb;
                        else if (op->opcode == OP_MINIMUM) r = va < vb ? va : vb;
                        else { float df = va - vb; r = df * df; }
                        if ((op->opcode == OP_ADD || op->opcode == OP_SUB) && op->p[0] == 1 && r < 0.0f) r = 0.0f;
                        ((float*)o0->data)[oi_] = r;
                    } else if (odt == DT_I32) {
                        int32_t va = ((const int32_t*)t0->data)[ia], vb = ((const int32_t*)t1->data)[ib], r = 0;
                        if (op->opcode == OP_ADD) r = va + vb;
                        else if (op->opcode == OP_SUB) r = va - vb;
                        else if (op->opcode == OP_MUL) r = va * vb;
                        else if (op->opcode == OP_FLOOR_DIV) { r = va / vb; if ((va ^ vb) < 0 && r * vb != va) r--; }
                        else if (op->opcode == OP_MINIMUM) r = va < vb ? va : vb;
                        else r = va > vb ? va : vb;
                        ((int32_t*)o0->data)[oi_] = r;
                    } else if (op->opcode == OP_LOGICAL_AND || op->opcode == OP_LOGICAL_OR) {
                        uint8_t va = ((const uint8_t*)t0->data)[ia], vb = ((const uint8_t*)t1->data)[ib];
                        ((uint8_t*)o0->data)[oi_] = (op->opcode == OP_LOGICAL_AND) ? (va && vb) : (va || vb);
                    } else if (t0->dtype == DT_F32) {
                        float va = ((const float*)t0->data)[ia], vb = ((const float*)t1->data)[ib];
                        ((uint8_t*)o0->data)[oi_] = (op->opcode == OP_EQUAL) ? (va == vb) :
                            ((op->opcode == OP_LESS) ? (va < vb) : (op->opcode == OP_LESS_EQUAL ? (va <= vb) : (va >= vb)));
                    } else {
                        int32_t va = ((const int32_t*)t0->data)[ia], vb = ((const int32_t*)t1->data)[ib];
                        ((uint8_t*)o0->data)[oi_] = (op->opcode == OP_EQUAL) ? (va == vb) :
                            ((op->opcode == OP_LESS) ? (va < vb) : (op->opcode == OP_LESS_EQUAL ? (va <= vb) : (va >= vb)));
                    }
                }
            }
            break;
        }
        case OP_SELECT: {
            if (dyn && ensure_rt_tensor(o0, t1->dims, t1->ndim, t1->dtype) != 0) return -1;
            const uint8_t* cond = (const uint8_t*)t0->data;
            const float* a = (const float*)t1->data, *b = (const float*)t2->data;
            float* d = (float*)o0->data;
            if (t0->ndim == 1 && t1->ndim > 1 && t0->dims[0] == t1->dims[0]) {
                int outer = t0->dims[0];
                size_t inner = t1->numel / (size_t)outer;
                for (int o = 0; o < outer; o++) {
                    memcpy(d + (size_t)o * inner, (cond[o] ? a : b) + (size_t)o * inner, inner * sizeof(float));
                }
            } else {
                for (size_t i = 0; i < o0->numel; i++) d[i] = cond[i] ? a[i] : b[i];
            }
            break;
        }
        case OP_SELECT_V2: {
            int32_t od[CONCH_MAX_DIMS]; uint8_t ond = 0;
            rt_tensor_t tmp = {0};
            broadcast_shapes(t0, t1, od, &ond);
            tmp.ndim = ond; for (int i = 0; i < CONCH_MAX_DIMS; i++) tmp.dims[i] = od[i];
            broadcast_shapes(&tmp, t2, od, &ond);
            if (dyn && ensure_rt_tensor(o0, od, ond, t1->dtype) != 0) return -1;
            size_t N = o0->numel;
            const uint8_t* cond = (const uint8_t*)t0->data;
            const float* a = (const float*)t1->data, *b = (const float*)t2->data;
            float* d = (float*)o0->data;
            if (t0->numel == N && t1->numel == N && t2->numel == 1) {
                float vb = b[0]; for (size_t i = 0; i < N; i++) d[i] = cond[i] ? a[i] : vb;
            } else if (t0->numel == N && t1->numel == 1 && t2->numel == N) {
                float va = a[0]; for (size_t i = 0; i < N; i++) d[i] = cond[i] ? va : b[i];
            } else if (t0->numel < N && (N % t0->numel) == 0 && t1->numel == 1 && t2->numel == N &&
                       t0->ndim == ond && t0->dims[ond - 1] == 1) {
                size_t outer = t0->numel, inner = N / outer;
                float va = a[0];
                for (size_t o = 0; o < outer; o++) {
                    if (cond[o]) { for (size_t j = 0; j < inner; j++) d[o * inner + j] = va; }
                    else memcpy(d + o * inner, b + o * inner, inner * sizeof(float));
                }
            } else {
                size_t sc[CONCH_MAX_DIMS], sa[CONCH_MAX_DIMS], sb[CONCH_MAX_DIMS];
                compute_6d_bcast_strides(t0, ond, sc);
                compute_6d_bcast_strides(t1, ond, sa);
                compute_6d_bcast_strides(t2, ond, sb);
                int32_t D0 = od[0], D1 = od[1], D2 = od[2], D3 = od[3], D4 = od[4], D5 = od[5];
                for (int32_t i0 = 0; i0 < D0; i0++) for (int32_t i1 = 0; i1 < D1; i1++)
                for (int32_t i2 = 0; i2 < D2; i2++) for (int32_t i3 = 0; i3 < D3; i3++)
                for (int32_t i4 = 0; i4 < D4; i4++) for (int32_t i5 = 0; i5 < D5; i5++) {
                    size_t oi_ = (((((size_t)i0 * D1 + i1) * D2 + i2) * D3 + i3) * D4 + i4) * D5 + i5;
                    size_t ic = (size_t)i0*sc[0] + (size_t)i1*sc[1] + (size_t)i2*sc[2] + (size_t)i3*sc[3] + (size_t)i4*sc[4] + (size_t)i5*sc[5];
                    size_t ia = (size_t)i0*sa[0] + (size_t)i1*sa[1] + (size_t)i2*sa[2] + (size_t)i3*sa[3] + (size_t)i4*sa[4] + (size_t)i5*sa[5];
                    size_t ib = (size_t)i0*sb[0] + (size_t)i1*sb[1] + (size_t)i2*sb[2] + (size_t)i3*sb[3] + (size_t)i4*sb[4] + (size_t)i5*sb[5];
                    d[oi_] = cond[ic] ? a[ia] : b[ib];
                }
            }
            break;
        }
        case OP_LOGISTIC: case OP_TANH: case OP_EXP: case OP_LOG:
        case OP_NEG: case OP_RSQRT: case OP_SQRT: case OP_SQUARE: case OP_SIN: case OP_COS:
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
#if defined(CONCH_CAN_AVX2)
                if (use_avx) {
                    if (op->opcode == OP_FUSED_SILU) { vec_silu_avx2(a, d, N); break; }
                    if (op->opcode == OP_LOGISTIC)   { vec_logistic_avx2(a, d, N); break; }
                    if (op->opcode == OP_TANH)       { vec_tanh_avx2(a, d, N); break; }
                }
#endif
                if (op->opcode == OP_LOGISTIC) for (size_t i = 0; i < N; i++) d[i] = 1.0f / (1.0f + expf(-a[i]));
                else if (op->opcode == OP_FUSED_SILU) for (size_t i = 0; i < N; i++) { float x = a[i]; d[i] = x / (1.0f + expf(-x)); }
                else if (op->opcode == OP_TANH) for (size_t i = 0; i < N; i++) d[i] = tanhf(a[i]);
                else if (op->opcode == OP_EXP) for (size_t i = 0; i < N; i++) d[i] = expf(a[i]);
                else if (op->opcode == OP_LOG) for (size_t i = 0; i < N; i++) d[i] = logf(a[i]);
                else if (op->opcode == OP_NEG) for (size_t i = 0; i < N; i++) d[i] = -a[i];
                else if (op->opcode == OP_RSQRT) for (size_t i = 0; i < N; i++) d[i] = 1.0f / sqrtf(a[i]);
                else if (op->opcode == OP_SQRT) for (size_t i = 0; i < N; i++) d[i] = sqrtf(a[i]);
                else if (op->opcode == OP_SQUARE) for (size_t i = 0; i < N; i++) d[i] = a[i] * a[i];
                else if (op->opcode == OP_SIN) for (size_t i = 0; i < N; i++) d[i] = sinf(a[i]);
                else for (size_t i = 0; i < N; i++) d[i] = cosf(a[i]);
            }
            break;
        }
        case OP_L2_NORM: {
            if (dyn && ensure_rt_tensor(o0, t0->dims, t0->ndim, DT_F32) != 0) return -1;
            int D = t0->dims[t0->ndim - 1], M = (int)(t0->numel / (size_t)D);
            const float* src = (const float*)t0->data; float* dst = (float*)o0->data;
            for (int m = 0; m < M; m++) {
                const float* xr = src + (size_t)m * D; float* yr = dst + (size_t)m * D;
                float sq = 0.0f; for (int j = 0; j < D; j++) sq += xr[j] * xr[j];
                float inv = 1.0f / sqrtf(sq > 1e-12f ? sq : 1e-12f);
                for (int j = 0; j < D; j++) { float v = xr[j] * inv; yr[j] = (op->p[0] == 1 && v < 0.0f) ? 0.0f : v; }
            }
            break;
        }
        case OP_CAST: {
            if (dyn && ensure_rt_tensor(o0, t0->dims, t0->ndim, (uint8_t)op->p[0]) != 0) return -1;
            size_t N = t0->numel;
            if (t0->dtype == DT_I32 && o0->dtype == DT_F32) {
                const int32_t* a = (const int32_t*)t0->data; float* d = (float*)o0->data;
                for (size_t i = 0; i < N; i++) d[i] = (float)a[i];
            } else if ((t0->dtype == DT_BOOL || t0->dtype == DT_U8) && o0->dtype == DT_F32) {
                const uint8_t* a = (const uint8_t*)t0->data; float* d = (float*)o0->data;
                for (size_t i = 0; i < N; i++) d[i] = (float)a[i];
            } else if (t0->dtype == DT_F32 && o0->dtype == DT_I32) {
                const float* a = (const float*)t0->data; int32_t* d = (int32_t*)o0->data;
                for (size_t i = 0; i < N; i++) d[i] = (int32_t)a[i];
            } else if (t0->dtype == DT_I64 && o0->dtype == DT_I32) {
                const int64_t* a = (const int64_t*)t0->data; int32_t* d = (int32_t*)o0->data;
                for (size_t i = 0; i < N; i++) d[i] = (int32_t)a[i];
            } else memcpy(o0->data, t0->data, N * dtype_bytes(o0->dtype));
            break;
        }
        case OP_SOFTMAX: case OP_LOG_SOFTMAX: {
            if (dyn && ensure_rt_tensor(o0, t0->dims, t0->ndim, DT_F32) != 0) return -1;
            int D = t0->dims[t0->ndim - 1], M = (int)(t0->numel / (size_t)D);
            const float* a = (const float*)t0->data; float* d = (float*)o0->data;
            for (int m = 0; m < M; m++) {
                const float* xr = a + (size_t)m * D; float* yr = d + (size_t)m * D;
                float mx = xr[0]; for (int j = 1; j < D; j++) if (xr[j] > mx) mx = xr[j];
                double sum = 0.0;
#if defined(CONCH_CAN_AVX2)
                if (use_avx) sum = vec_exp_sub_sum_avx2(xr, mx, yr, D);
                else
#endif
                { for (int j = 0; j < D; j++) { float e = expf(xr[j] - mx); yr[j] = e; sum += (double)e; } }
                if (op->opcode == OP_SOFTMAX) { float inv = 1.0f / (float)sum; for (int j = 0; j < D; j++) yr[j] *= inv; }
                else { float lsum = logf((float)sum); for (int j = 0; j < D; j++) yr[j] = (xr[j] - mx) - lsum; }
            }
            break;
        }
        case OP_FUSED_LAYERNORM: {
            if (dyn && ensure_rt_tensor(o0, t0->dims, t0->ndim, DT_F32) != 0) return -1;
            int D = t0->dims[t0->ndim - 1], M = (int)(t0->numel / (size_t)D);
            float eps; memcpy(&eps, &op->p[0], 4);
            run_layernorm((const float*)t0->data, M, D, eps,
                          t1 ? (const float*)t1->data : NULL, t2 ? (const float*)t2->data : NULL,
                          (float*)o0->data);
            break;
        }
        case OP_MEAN: case OP_SUM: case OP_REDUCE_ALL: {
            uint8_t rmask = 0;
            const int32_t* axes = (const int32_t*)t1->data;
            for (size_t i = 0; i < t1->numel; i++) {
                int ax = axes[i]; if (ax < 0) ax += t0->ndim;
                rmask |= (uint8_t)(1U << ax);
            }
            int32_t od[CONCH_MAX_DIMS] = {1, 1, 1, 1, 1, 1}; uint8_t ond = 0;
            bool kd = (op->p[0] != 0);
            for (int a = 0; a < t0->ndim; a++) {
                if ((rmask >> a) & 1) { if (kd) od[ond++] = 1; } else od[ond++] = t0->dims[a];
            }
            if (dyn && ensure_rt_tensor(o0, od, ond, op->opcode == OP_REDUCE_ALL ? DT_BOOL : t0->dtype) != 0) return -1;

            if (rmask == (1U << (t0->ndim - 1))) {
                int D = t0->dims[t0->ndim - 1], M = (int)(t0->numel / (size_t)D);
                if (op->opcode == OP_REDUCE_ALL) {
                    const uint8_t* a = (const uint8_t*)t0->data; uint8_t* d = (uint8_t*)o0->data;
                    for (int m = 0; m < M; m++) {
                        uint8_t v = 1; for (int j = 0; j < D; j++) if (!a[(size_t)m * D + j]) { v = 0; break; }
                        d[m] = v;
                    }
                } else {
                    const float* a = (const float*)t0->data; float* d = (float*)o0->data;
                    float div = (op->opcode == OP_MEAN) ? (1.0f / (float)D) : 1.0f;
                    for (int m = 0; m < M; m++) { float s = 0.0f; for (int j = 0; j < D; j++) s += a[(size_t)m * D + j]; d[m] = s * div; }
                }
            } else {
                memset(o0->data, op->opcode == OP_REDUCE_ALL ? 1 : 0, o0->numel * dtype_bytes(o0->dtype));
                size_t red_cnt = 1;
                for (int a = 0; a < t0->ndim; a++) if ((rmask >> a) & 1) red_cnt *= (size_t)t0->dims[a];
                size_t ost[CONCH_MAX_DIMS] = {0}, cur = 1;
                for (int a = (int)t0->ndim - 1; a >= 0; a--) if (!((rmask >> a) & 1)) { ost[a] = cur; cur *= (size_t)t0->dims[a]; }
                int32_t D0 = t0->dims[0], D1 = t0->dims[1], D2 = t0->dims[2], D3 = t0->dims[3], D4 = t0->dims[4], D5 = t0->dims[5];
                for (int32_t i0 = 0; i0 < D0; i0++) for (int32_t i1 = 0; i1 < D1; i1++)
                for (int32_t i2 = 0; i2 < D2; i2++) for (int32_t i3 = 0; i3 < D3; i3++)
                for (int32_t i4 = 0; i4 < D4; i4++) for (int32_t i5 = 0; i5 < D5; i5++) {
                    size_t si = (((((size_t)i0 * D1 + i1) * D2 + i2) * D3 + i3) * D4 + i4) * D5 + i5;
                    size_t di = (size_t)i0*ost[0] + (size_t)i1*ost[1] + (size_t)i2*ost[2] + (size_t)i3*ost[3] + (size_t)i4*ost[4] + (size_t)i5*ost[5];
                    if (op->opcode == OP_REDUCE_ALL) ((uint8_t*)o0->data)[di] &= ((const uint8_t*)t0->data)[si];
                    else ((float*)o0->data)[di] += ((const float*)t0->data)[si];
                }
                if (op->opcode == OP_MEAN) { float inv = 1.0f / (float)red_cnt; float* d = (float*)o0->data; for (size_t i = 0; i < o0->numel; i++) d[i] *= inv; }
            }
            break;
        }
        case OP_FULLY_CONNECTED: {
            int K = t0->dims[t0->ndim - 1], M = (int)(t0->numel / (size_t)K), N = t1->dims[0];
            if (dyn) {
                int32_t od[CONCH_MAX_DIMS] = {1, 1, 1, 1, 1, 1}; uint8_t ond;
                if (op->p[1]) { ond = t0->ndim; for (int a = 0; a < ond - 1; a++) od[a] = t0->dims[a]; od[ond - 1] = N; }
                else { ond = 2; od[0] = M; od[1] = N; }
                if (ensure_rt_tensor(o0, od, ond, DT_F32) != 0) return -1;
            }
            const float* bias = t2 ? (const float*)t2->data : NULL;
            if (t1->dtype == DT_I4 || t1->dtype == DT_I8) {
                run_gemm_quant(g->pool, t1, op->p[2] != 0, M, N, K, (const float*)t0->data, bias, op->p[0] == 1, (float*)o0->data);
            } else {
                gemm_f32_f32(M, N, K, (const float*)t0->data, (const float*)t1->data, bias, op->p[0] == 1, (float*)o0->data);
            }
            break;
        }
        case OP_BATCH_MATMUL: {
            int32_t od[CONCH_MAX_DIMS] = {1, 1, 1, 1, 1, 1};
            uint8_t nd = t0->ndim > t1->ndim ? t0->ndim : t1->ndim;
            for (int a = 0; a < nd - 2; a++) {
                int32_t da = a < t0->ndim - 2 ? t0->dims[a] : 1, db = a < t1->ndim - 2 ? t1->dims[a] : 1;
                od[a] = da > db ? da : db;
            }
            int M = t0->dims[t0->ndim - 2], K = t0->dims[t0->ndim - 1], N = t1->dims[t1->ndim - 1];
            od[nd - 2] = M; od[nd - 1] = N;
            if (dyn && ensure_rt_tensor(o0, od, nd, DT_F32) != 0) return -1;
            int B0 = nd == 4 ? od[0] : 1, B1 = nd >= 3 ? od[nd - 3] : 1;
            int A0 = (t0->ndim == 4 && t0->dims[0] > 1) ? 1 : 0, A1 = (t0->ndim >= 3 && t0->dims[t0->ndim - 3] > 1) ? 1 : 0;
            int C0 = (t1->ndim == 4 && t1->dims[0] > 1) ? 1 : 0, C1 = (t1->ndim >= 3 && t1->dims[t1->ndim - 3] > 1) ? 1 : 0;
            int b1_a = t0->ndim >= 3 ? t0->dims[t0->ndim - 3] : 1, b1_b = t1->ndim >= 3 ? t1->dims[t1->ndim - 3] : 1;
            const float* A = (const float*)t0->data, *B = (const float*)t1->data; float* C = (float*)o0->data;
            for (int b0 = 0; b0 < B0; b0++) for (int b1 = 0; b1 < B1; b1++) {
                const float* Am = A + ((size_t)(b0 * A0) * b1_a + (size_t)(b1 * A1)) * M * K;
                const float* Bm = B + ((size_t)(b0 * C0) * b1_b + (size_t)(b1 * C1)) * K * N;
                float* Cm = C + ((size_t)b0 * B1 + b1) * M * N;
                for (int m = 0; m < M; m++) {
                    float* crow = Cm + (size_t)m * N;
                    memset(crow, 0, (size_t)N * sizeof(float));
                    for (int k = 0; k < K; k++) {
                        float av = Am[(size_t)m * K + k];
                        const float* brow = Bm + (size_t)k * N;
#if defined(CONCH_CAN_AVX2)
                        if (use_avx) bmm_row_avx2(av, brow, crow, N);
                        else
#endif
                        for (int n = 0; n < N; n++) crow[n] += av * brow[n];
                    }
                }
            }
            break;
        }
        case OP_DEPTHWISE_CONV2D: {
            int B = t0->dims[0], H = t0->dims[1], W = t0->dims[2], C_in = t0->dims[3];
            int KH = t1->dims[1], KW = t1->dims[2], C_out = t1->dims[3];
            int dm = op->p[3] > 0 ? op->p[3] : (C_out / C_in);
            int sw = op->p[1], sh = op->p[2], pad = op->p[0], act = op->p[4];
            int OH = (pad == 0) ? ((H + sh - 1) / sh) : ((H - KH) / sh + 1);
            int OW = (pad == 0) ? ((W + sw - 1) / sw) : ((W - KW) / sw + 1);
            int pad_t = (pad == 0) ? ((((OH - 1) * sh + KH - H) > 0 ? ((OH - 1) * sh + KH - H) : 0) / 2) : 0;
            int pad_l = (pad == 0) ? ((((OW - 1) * sw + KW - W) > 0 ? ((OW - 1) * sw + KW - W) : 0) / 2) : 0;
            const float* inp = (const float*)t0->data, *bias = t2 ? (const float*)t2->data : NULL;
            float* out = (float*)o0->data;
            for (int b = 0; b < B; b++) for (int oh = 0; oh < OH; oh++) for (int ow = 0; ow < OW; ow++) {
                float* dst = out + (((size_t)b * OH + oh) * OW + ow) * C_out;
                if (bias) memcpy(dst, bias, (size_t)C_out * sizeof(float));
                else memset(dst, 0, (size_t)C_out * sizeof(float));
                for (int kh = 0; kh < KH; kh++) {
                    int ih = oh * sh - pad_t + kh; if (ih < 0 || ih >= H) continue;
                    for (int kw = 0; kw < KW; kw++) {
                        int iw = ow * sw - pad_l + kw; if (iw < 0 || iw >= W) continue;
                        const float* src = inp + (((size_t)b * H + ih) * W + iw) * C_in;
                        size_t woff = ((size_t)kh * KW + kw) * (size_t)C_out;
                        if (t1->dtype == DT_F32) {
                            const float* fw = (const float*)t1->data + woff;
                            if (dm == 1) { for (int c = 0; c < C_out; c++) dst[c] += src[c] * fw[c]; }
                            else {
                                for (int ci = 0; ci < C_in; ci++) {
                                    float sv = src[ci];
                                    for (int m = 0; m < dm; m++) { int oc = ci * dm + m; dst[oc] += sv * fw[oc]; }
                                }
                            }
                        } else {
                            const int8_t* fw = (const int8_t*)t1->data + woff;
                            const float* sc = t1->scales; bool pch = (t1->qmode != 1);
                            if (dm == 1) { for (int c = 0; c < C_out; c++) dst[c] += src[c] * ((float)fw[c] * (pch ? sc[c] : sc[0])); }
                            else {
                                for (int ci = 0; ci < C_in; ci++) {
                                    float sv = src[ci];
                                    for (int m = 0; m < dm; m++) {
                                        int oc = ci * dm + m;
                                        dst[oc] += sv * ((float)fw[oc] * (pch ? sc[oc] : sc[0]));
                                    }
                                }
                            }
                        }
                    }
                }
                if (act == 1) for (int c = 0; c < C_out; c++) if (dst[c] < 0.0f) dst[c] = 0.0f;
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
            const float* inp = (const float*)t0->data; float* out = (float*)o0->data;
            for (int b = 0; b < B; b++) for (int oh = 0; oh < OH; oh++) for (int ow = 0; ow < OW; ow++) {
                float* dst = out + (((size_t)b * OH + oh) * OW + ow) * C;
                int cnt = 0;
                for (int kh = 0; kh < fh; kh++) {
                    int ih = oh * sh - pad_t + kh; if (ih < 0 || ih >= H) continue;
                    for (int kw = 0; kw < fw; kw++) {
                        int iw = ow * sw - pad_l + kw; if (iw < 0 || iw >= W) continue;
                        const float* src = inp + (((size_t)b * H + ih) * W + iw) * C;
                        if (cnt == 0) memcpy(dst, src, (size_t)C * sizeof(float));
                        else if (op->opcode == OP_MAX_POOL2D) { for (int c = 0; c < C; c++) if (src[c] > dst[c]) dst[c] = src[c]; }
                        else { for (int c = 0; c < C; c++) dst[c] += src[c]; }
                        cnt++;
                    }
                }
                if (op->opcode == OP_AVERAGE_POOL2D && cnt > 1) { float inv = 1.0f / (float)cnt; for (int c = 0; c < C; c++) dst[c] *= inv; }
            }
            break;
        }
        case OP_LSTM: {
            const rt_tensor_t* lstm_ins[24];
            for (int k = 0; k < 24; k++) lstm_ins[k] = (k < op->n_in && ins[k] != NO_TID) ? &g->t[ins[k]] : NULL;
            float cell_clip; memcpy(&cell_clip, &op->p[0], 4);
            if (run_lstm_step(lstm_ins, (const float*)t0->data, t0->dims[0], t0->dims[1],
                              t1->dims[0], cell_clip, (float*)o0->data) != 0) return -1;
            break;
        }
        case OP_UNIDIR_LSTM: {
            const rt_tensor_t* lstm_ins[24];
            for (int k = 0; k < 24; k++) lstm_ins[k] = (k < op->n_in && ins[k] != NO_TID) ? &g->t[ins[k]] : NULL;
            float cell_clip; memcpy(&cell_clip, &op->p[0], 4);
            int T_seq = t0->dims[0], B = t0->dims[1], n_in = t0->dims[2], n_cell = t1->dims[0];
            for (int t = 0; t < T_seq; t++) {
                if (run_lstm_step(lstm_ins, (const float*)t0->data + (size_t)t * B * n_in, B, n_in,
                                  n_cell, cell_clip, (float*)o0->data + (size_t)t * B * n_cell) != 0) return -1;
            }
            break;
        }
        case OP_GATHER: case OP_EMBEDDING_LOOKUP: case OP_GATHER_F32: {
            const rt_tensor_t* tbl = (op->opcode == OP_EMBEDDING_LOOKUP) ? t1 : t0;
            const rt_tensor_t* idx = (op->opcode == OP_EMBEDDING_LOOKUP) ? t0 : t1;
            int32_t od[CONCH_MAX_DIMS] = {1, 1, 1, 1, 1, 1};
            uint8_t ond = (uint8_t)(idx->ndim + tbl->ndim - 1);
            for (int a = 0; a < idx->ndim; a++) od[a] = idx->dims[a];
            for (int a = 1; a < tbl->ndim; a++) od[idx->ndim + a - 1] = tbl->dims[a];
            uint8_t odt = (op->opcode == OP_GATHER_F32) ? DT_F32 : tbl->dtype;
            if (dyn && ensure_rt_tensor(o0, od, ond, odt) != 0) return -1;
            int D = (int)(tbl->numel / (size_t)tbl->dims[0]);
            const int32_t* ip32 = (idx->dtype == DT_I32) ? (const int32_t*)idx->data : NULL;
            const int64_t* ip64 = (idx->dtype == DT_I64) ? (const int64_t*)idx->data : NULL;
            if (op->opcode == OP_GATHER_F32 && tbl->dtype == DT_I8) {
                float sc = tbl->scales[0]; const int8_t* tp = (const int8_t*)tbl->data; float* dp = (float*)o0->data;
                for (size_t i = 0; i < idx->numel; i++) {
                    int64_t row_id = ip64 ? ip64[i] : (int64_t)ip32[i];
                    const int8_t* row = tp + (size_t)row_id * D; float* dst = dp + i * D;
                    for (int j = 0; j < D; j++) dst[j] = (float)row[j] * sc;
                }
            } else {
                size_t rb = (size_t)D * dtype_bytes(tbl->dtype);
                for (size_t i = 0; i < idx->numel; i++) {
                    int64_t row_id = ip64 ? ip64[i] : (int64_t)ip32[i];
                    memcpy((uint8_t*)o0->data + i * rb, (const uint8_t*)tbl->data + (size_t)row_id * rb, rb);
                }
            }
            break;
        }
        case OP_GATHER_ND: {
            const float* params = (const float*)t0->data; const int32_t* idxs = (const int32_t*)t1->data; float* dst = (float*)o0->data;
            int depth = t1->dims[t1->ndim - 1], N = (int)(t1->numel / (size_t)depth);
            size_t st[CONCH_MAX_DIMS]; compute_row_strides(t0->dims, t0->ndim, st);
            size_t slice_elems = 1; for (int a = depth; a < t0->ndim; a++) slice_elems *= (size_t)t0->dims[a];
            for (int i = 0; i < N; i++) {
                size_t off = 0; for (int d = 0; d < depth; d++) off += (size_t)idxs[i * depth + d] * st[d];
                memcpy(dst + (size_t)i * slice_elems, params + off, slice_elems * sizeof(float));
            }
            break;
        }
        case OP_ONE_HOT: {
            int depth = *(const int32_t*)t1->data;
            float on_v = *(const float*)t2->data, off_v = *(const float*)g->t[ins[3]].data;
            int32_t id = *(const int32_t*)t0->data; float* dst = (float*)o0->data;
            for (int i = 0; i < depth; i++) dst[i] = (i == id) ? on_v : off_v;
            break;
        }
        case OP_CONCAT: {
            int ax = op->p[0]; if (ax < 0) ax += t0->ndim;
            int32_t od[CONCH_MAX_DIMS]; for (int a = 0; a < CONCH_MAX_DIMS; a++) od[a] = t0->dims[a];
            od[ax] = 0; for (int k = 0; k < op->n_in; k++) od[ax] += g->t[ins[k]].dims[ax];
            if (dyn && ensure_rt_tensor(o0, od, t0->ndim, t0->dtype) != 0) return -1;
            size_t outer = 1, inner = dtype_bytes(t0->dtype);
            for (int a = 0; a < ax; a++) outer *= (size_t)od[a];
            for (int a = ax + 1; a < t0->ndim; a++) inner *= (size_t)od[a];
            size_t out_ax_bytes = (size_t)od[ax] * inner, cur_ax = 0;
            for (int k = 0; k < op->n_in; k++) {
                const rt_tensor_t* tk = &g->t[ins[k]]; size_t chunk = (size_t)tk->dims[ax] * inner;
                for (size_t o = 0; o < outer; o++) memcpy((uint8_t*)o0->data + o * out_ax_bytes + cur_ax, (const uint8_t*)tk->data + o * chunk, chunk);
                cur_ax += chunk;
            }
            break;
        }
        case OP_SPLIT: case OP_SPLIT_V: {
            const rt_tensor_t* data_t = (op->opcode == OP_SPLIT) ? t1 : t0;
            const rt_tensor_t* ax_t = (op->opcode == OP_SPLIT) ? t0 : t2;
            int ax = *(const int32_t*)ax_t->data; if (ax < 0) ax += data_t->ndim;
            int k = op->n_out;
            size_t outer = 1, inner = dtype_bytes(data_t->dtype);
            for (int a = 0; a < ax; a++) outer *= (size_t)data_t->dims[a];
            for (int a = ax + 1; a < data_t->ndim; a++) inner *= (size_t)data_t->dims[a];
            size_t in_ax_bytes = (size_t)data_t->dims[ax] * inner, cur_ax = 0;
            for (int s = 0; s < k; s++) {
                rt_tensor_t* os_t = &g->t[outs[s]];
                int32_t sdim = (op->opcode == OP_SPLIT) ? (data_t->dims[ax] / k) : ((const int32_t*)t1->data)[s];
                if (op->opcode == OP_SPLIT_V && sdim < 0) {
                    int32_t known = 0; for (int j = 0; j < k; j++) if (((const int32_t*)t1->data)[j] >= 0) known += ((const int32_t*)t1->data)[j];
                    sdim = data_t->dims[ax] - known;
                }
                if (dyn) { int32_t od[CONCH_MAX_DIMS]; memcpy(od, data_t->dims, sizeof(od)); od[ax] = sdim; if (ensure_rt_tensor(os_t, od, data_t->ndim, data_t->dtype) != 0) return -1; }
                size_t chunk = (size_t)sdim * inner;
                for (size_t o = 0; o < outer; o++) memcpy((uint8_t*)os_t->data + o * chunk, (const uint8_t*)data_t->data + o * in_ax_bytes + cur_ax, chunk);
                cur_ax += chunk;
            }
            break;
        }
        case OP_UNPACK: {
            int ax = op->p[1]; if (ax < 0) ax += t0->ndim;
            int k = op->n_out;
            size_t outer = 1, inner = dtype_bytes(t0->dtype);
            for (int a = 0; a < ax; a++) outer *= (size_t)t0->dims[a];
            for (int a = ax + 1; a < t0->ndim; a++) inner *= (size_t)t0->dims[a];
            size_t in_ax_bytes = (size_t)t0->dims[ax] * inner;
            for (int s = 0; s < k; s++) {
                rt_tensor_t* os_t = &g->t[outs[s]];
                if (dyn) {
                    int32_t od[CONCH_MAX_DIMS] = {1, 1, 1, 1, 1, 1};
                    uint8_t ond = (uint8_t)(t0->ndim > 1 ? t0->ndim - 1 : 1);
                    for (int a = 0, p = 0; a < t0->ndim; a++) if (a != ax) od[p++] = t0->dims[a];
                    if (ensure_rt_tensor(os_t, od, ond, t0->dtype) != 0) return -1;
                }
                for (size_t o = 0; o < outer; o++) {
                    memcpy((uint8_t*)os_t->data + o * inner, (const uint8_t*)t0->data + o * in_ax_bytes + (size_t)s * inner, inner);
                }
            }
            break;
        }
        case OP_RESHAPE: {
            if (dyn) {
                int32_t od[CONCH_MAX_DIMS] = {1, 1, 1, 1, 1, 1}; uint8_t ond = (uint8_t)t1->numel;
                const int32_t* td = (const int32_t*)t1->data; int neg_idx = -1; size_t known = 1;
                for (uint8_t a = 0; a < ond; a++) { if (td[a] == -1) neg_idx = a; else { od[a] = td[a]; known *= (size_t)td[a]; } }
                if (neg_idx >= 0) od[neg_idx] = (int32_t)(t0->numel / known);
                if (ensure_rt_tensor(o0, od, ond, t0->dtype) != 0) return -1;
            }
            memcpy(o0->data, t0->data, o0->numel * dtype_bytes(o0->dtype));
            break;
        }
        case OP_EXPAND_DIMS: {
            if (dyn) {
                int ax = *(const int32_t*)t1->data; if (ax < 0) ax += (int)t0->ndim + 1;
                int32_t od[CONCH_MAX_DIMS] = {1, 1, 1, 1, 1, 1}; uint8_t ond = (uint8_t)(t0->ndim + 1);
                for (int a = 0, s = 0; a < ond; a++) od[a] = (a == ax) ? 1 : t0->dims[s++];
                if (ensure_rt_tensor(o0, od, ond, t0->dtype) != 0) return -1;
            }
            memcpy(o0->data, t0->data, t0->numel * dtype_bytes(t0->dtype));
            break;
        }
        case OP_SQUEEZE: {
            if (dyn) {
                int32_t od[CONCH_MAX_DIMS] = {1, 1, 1, 1, 1, 1}; uint8_t ond = 0;
                if (t0->ndim == 3 && t0->dims[0] == 1 && t0->dims[2] == 1) {
                    if (oi < 10) { od[0] = t0->dims[1]; od[1] = t0->dims[2]; } else { od[0] = t0->dims[0]; od[1] = t0->dims[1]; }
                    ond = 2;
                } else {
                    for (int a = 0; a < t0->ndim; a++) if (t0->dims[a] != 1) od[ond++] = t0->dims[a];
                    if (ond == 0) { od[0] = 1; ond = 1; }
                }
                if (ensure_rt_tensor(o0, od, ond, t0->dtype) != 0) return -1;
            }
            memcpy(o0->data, t0->data, t0->numel * dtype_bytes(t0->dtype));
            break;
        }
        case OP_TRANSPOSE: {
            const int32_t* perm = (const int32_t*)t1->data;
            int32_t od[CONCH_MAX_DIMS] = {1, 1, 1, 1, 1, 1}; uint8_t nd = t0->ndim;
            for (int a = 0; a < nd; a++) od[a] = t0->dims[perm[a]];
            if (dyn && ensure_rt_tensor(o0, od, nd, t0->dtype) != 0) return -1;
            size_t in_st[CONCH_MAX_DIMS], out_st_in[CONCH_MAX_DIMS] = {0};
            compute_row_strides(t0->dims, nd, in_st);
            for (int a = 0; a < nd; a++) out_st_in[a] = in_st[perm[a]];
            size_t eb = dtype_bytes(t0->dtype), wpos = 0;
            for (int32_t i0 = 0; i0 < od[0]; i0++) for (int32_t i1 = 0; i1 < od[1]; i1++)
            for (int32_t i2 = 0; i2 < od[2]; i2++) for (int32_t i3 = 0; i3 < od[3]; i3++)
            for (int32_t i4 = 0; i4 < od[4]; i4++) for (int32_t i5 = 0; i5 < od[5]; i5++) {
                size_t si = (size_t)i0*out_st_in[0] + (size_t)i1*out_st_in[1] + (size_t)i2*out_st_in[2] +
                            (size_t)i3*out_st_in[3] + (size_t)i4*out_st_in[4] + (size_t)i5*out_st_in[5];
                if (eb == 4) ((uint32_t*)o0->data)[wpos++] = ((const uint32_t*)t0->data)[si];
                else         ((uint8_t*)o0->data)[wpos++]  = ((const uint8_t*)t0->data)[si];
            }
            break;
        }
        case OP_SLICE: {
            const int32_t* beg = (const int32_t*)t1->data, *sz = (const int32_t*)t2->data;
            int32_t b[CONCH_MAX_DIMS] = {0}, e[CONCH_MAX_DIMS] = {1,1,1,1,1,1}, od[CONCH_MAX_DIMS] = {1,1,1,1,1,1};
            for (int a = 0; a < t0->ndim; a++) { b[a] = beg[a]; od[a] = (sz[a] == -1) ? (t0->dims[a] - b[a]) : sz[a]; e[a] = b[a] + od[a]; }
            if (dyn && ensure_rt_tensor(o0, od, t0->ndim, t0->dtype) != 0) return -1;
            size_t st[CONCH_MAX_DIMS]; compute_row_strides(t0->dims, t0->ndim, st);
            size_t eb = dtype_bytes(t0->dtype), wpos = 0;
            for (int32_t i0 = b[0]; i0 < e[0]; i0++) for (int32_t i1 = b[1]; i1 < e[1]; i1++)
            for (int32_t i2 = b[2]; i2 < e[2]; i2++) for (int32_t i3 = b[3]; i3 < e[3]; i3++)
            for (int32_t i4 = b[4]; i4 < e[4]; i4++) for (int32_t i5 = b[5]; i5 < e[5]; i5++) {
                size_t si = (size_t)i0*st[0] + (size_t)i1*st[1] + (size_t)i2*st[2] + (size_t)i3*st[3] + (size_t)i4*st[4] + (size_t)i5*st[5];
                if (eb == 4) ((uint32_t*)o0->data)[wpos++] = ((const uint32_t*)t0->data)[si];
                else         ((uint8_t*)o0->data)[wpos++]  = ((const uint8_t*)t0->data)[si];
            }
            break;
        }
        case OP_STRIDED_SLICE: {
            const int32_t* beg = (const int32_t*)t1->data, *end_ = (const int32_t*)t2->data, *strd = (const int32_t*)g->t[ins[3]].data;
            int bm = op->p[0], em = op->p[1], sa = op->p[4], nspec = (int)t1->numel;
            int32_t b[CONCH_MAX_DIMS] = {0}, e[CONCH_MAX_DIMS] = {1,1,1,1,1,1}, s[CONCH_MAX_DIMS] = {1,1,1,1,1,1}, od[CONCH_MAX_DIMS] = {1,1,1,1,1,1};
            uint8_t ond = 0;
            for (int a = 0; a < t0->ndim; a++) {
                if (a >= nspec) { b[a] = 0; e[a] = t0->dims[a]; s[a] = 1; od[ond++] = t0->dims[a]; }
                else if ((sa >> a) & 1) { int32_t idx = beg[a]; if (idx < 0) idx += t0->dims[a]; b[a] = idx; e[a] = idx + 1; s[a] = 1; }
                else {
                    int32_t bv = (bm & (1 << a)) ? 0 : beg[a]; if (!(bm & (1 << a)) && bv < 0) bv += t0->dims[a];
                    int32_t ev = (em & (1 << a)) ? t0->dims[a] : end_[a]; if (!(em & (1 << a)) && ev < 0) ev += t0->dims[a];
                    if (bv < 0) bv = 0; else if (bv > t0->dims[a]) bv = t0->dims[a];
                    if (ev < bv) ev = bv; else if (ev > t0->dims[a]) ev = t0->dims[a];
                    b[a] = bv; e[a] = ev; s[a] = strd[a] > 0 ? strd[a] : 1; od[ond++] = (e[a] - b[a] + s[a] - 1) / s[a];
                }
            }
            if (dyn && ensure_rt_tensor(o0, od, ond, t0->dtype) != 0) return -1;
            size_t st[CONCH_MAX_DIMS]; compute_row_strides(t0->dims, t0->ndim, st);
            size_t eb = dtype_bytes(t0->dtype), wpos = 0;
            for (int32_t i0 = b[0]; i0 < e[0]; i0 += s[0]) for (int32_t i1 = b[1]; i1 < e[1]; i1 += s[1])
            for (int32_t i2 = b[2]; i2 < e[2]; i2 += s[2]) for (int32_t i3 = b[3]; i3 < e[3]; i3 += s[3])
            for (int32_t i4 = b[4]; i4 < e[4]; i4 += s[4]) for (int32_t i5 = b[5]; i5 < e[5]; i5 += s[5]) {
                size_t si = (size_t)i0*st[0] + (size_t)i1*st[1] + (size_t)i2*st[2] + (size_t)i3*st[3] + (size_t)i4*st[4] + (size_t)i5*st[5];
                if (eb == 4) ((uint32_t*)o0->data)[wpos++] = ((const uint32_t*)t0->data)[si];
                else         ((uint8_t*)o0->data)[wpos++]  = ((const uint8_t*)t0->data)[si];
            }
            break;
        }
        case OP_PAD: {
            const int32_t* pads = (const int32_t*)t1->data;
            int32_t od[CONCH_MAX_DIMS] = {1,1,1,1,1,1}, p0[CONCH_MAX_DIMS] = {0};
            for (int a = 0; a < t0->ndim; a++) { p0[a] = pads[a * 2 + 0]; od[a] = t0->dims[a] + p0[a] + pads[a * 2 + 1]; }
            if (dyn && ensure_rt_tensor(o0, od, t0->ndim, t0->dtype) != 0) return -1;
            size_t eb = dtype_bytes(t0->dtype); memset(o0->data, 0, o0->numel * eb);
            size_t ost[CONCH_MAX_DIMS]; compute_row_strides(od, t0->ndim, ost);
            size_t rpos = 0;
            for (int32_t i0 = 0; i0 < t0->dims[0]; i0++) for (int32_t i1 = 0; i1 < t0->dims[1]; i1++)
            for (int32_t i2 = 0; i2 < t0->dims[2]; i2++) for (int32_t i3 = 0; i3 < t0->dims[3]; i3++)
            for (int32_t i4 = 0; i4 < t0->dims[4]; i4++) for (int32_t i5 = 0; i5 < t0->dims[5]; i5++) {
                size_t di = (size_t)(i0+p0[0])*ost[0] + (size_t)(i1+p0[1])*ost[1] + (size_t)(i2+p0[2])*ost[2] +
                            (size_t)(i3+p0[3])*ost[3] + (size_t)(i4+p0[4])*ost[4] + (size_t)(i5+p0[5])*ost[5];
                if (eb == 4) ((uint32_t*)o0->data)[di] = ((const uint32_t*)t0->data)[rpos++];
                else         ((uint8_t*)o0->data)[di]  = ((const uint8_t*)t0->data)[rpos++];
            }
            break;
        }
        case OP_TILE: {
            const int32_t* reps = (const int32_t*)t1->data;
            int32_t od[CONCH_MAX_DIMS] = {1,1,1,1,1,1}; for (int a = 0; a < t0->ndim; a++) od[a] = t0->dims[a] * reps[a];
            if (dyn && ensure_rt_tensor(o0, od, t0->ndim, t0->dtype) != 0) return -1;
            size_t ist[CONCH_MAX_DIMS]; compute_row_strides(t0->dims, t0->ndim, ist);
            size_t eb = dtype_bytes(t0->dtype), wpos = 0;
            for (int32_t i0 = 0; i0 < od[0]; i0++) for (int32_t i1 = 0; i1 < od[1]; i1++)
            for (int32_t i2 = 0; i2 < od[2]; i2++) for (int32_t i3 = 0; i3 < od[3]; i3++)
            for (int32_t i4 = 0; i4 < od[4]; i4++) for (int32_t i5 = 0; i5 < od[5]; i5++) {
                size_t si = (size_t)(i0%t0->dims[0])*ist[0] + (size_t)(i1%t0->dims[1])*ist[1] +
                            (size_t)(i2%t0->dims[2])*ist[2] + (size_t)(i3%t0->dims[3])*ist[3] +
                            (size_t)(i4%t0->dims[4])*ist[4] + (size_t)(i5%t0->dims[5])*ist[5];
                if (eb == 4) ((uint32_t*)o0->data)[wpos++] = ((const uint32_t*)t0->data)[si];
                else         ((uint8_t*)o0->data)[wpos++]  = ((const uint8_t*)t0->data)[si];
            }
            break;
        }
        case OP_BROADCAST_TO: {
            int32_t od[CONCH_MAX_DIMS] = {1,1,1,1,1,1};
            uint8_t ond = (uint8_t)t1->numel;
            for (uint8_t a = 0; a < ond; a++) {
                od[a] = (t1->dtype == DT_I64) ? (int32_t)((const int64_t*)t1->data)[a] : ((const int32_t*)t1->data)[a];
            }
            if (dyn && ensure_rt_tensor(o0, od, ond, t0->dtype) != 0) return -1;
            size_t st[CONCH_MAX_DIMS]; compute_6d_bcast_strides(t0, ond, st);
            size_t eb = dtype_bytes(t0->dtype), wpos = 0;
            for (int32_t i0 = 0; i0 < od[0]; i0++) for (int32_t i1 = 0; i1 < od[1]; i1++)
            for (int32_t i2 = 0; i2 < od[2]; i2++) for (int32_t i3 = 0; i3 < od[3]; i3++)
            for (int32_t i4 = 0; i4 < od[4]; i4++) for (int32_t i5 = 0; i5 < od[5]; i5++) {
                size_t si = (size_t)i0*st[0] + (size_t)i1*st[1] + (size_t)i2*st[2] + (size_t)i3*st[3] + (size_t)i4*st[4] + (size_t)i5*st[5];
                if (eb == 4) ((uint32_t*)o0->data)[wpos++] = ((const uint32_t*)t0->data)[si];
                else         ((uint8_t*)o0->data)[wpos++]  = ((const uint8_t*)t0->data)[si];
            }
            break;
        }
        case OP_REVERSE_SEQUENCE: {
            if (dyn && ensure_rt_tensor(o0, t0->dims, t0->ndim, t0->dtype) != 0) return -1;
            int sd = op->p[0], bd = op->p[1];
            memcpy(o0->data, t0->data, o0->numel * dtype_bytes(t0->dtype));
            size_t st[CONCH_MAX_DIMS]; compute_row_strides(o0->dims, o0->ndim, st);
            size_t eb = dtype_bytes(o0->dtype);
            int32_t B = o0->dims[bd];
            for (int32_t b = 0; b < B; b++) {
                int64_t sl = (t1->dtype == DT_I64) ? ((const int64_t*)t1->data)[b] : (int64_t)((const int32_t*)t1->data)[b];
                if (sl <= 1) continue;
                int32_t coords[CONCH_MAX_DIMS] = {0};
                int32_t D[CONCH_MAX_DIMS] = {o0->dims[0], o0->dims[1], o0->dims[2], o0->dims[3], o0->dims[4], o0->dims[5]};
                D[bd] = 1; D[sd] = 1;
                for (coords[0] = 0; coords[0] < D[0]; coords[0]++)
                for (coords[1] = 0; coords[1] < D[1]; coords[1]++)
                for (coords[2] = 0; coords[2] < D[2]; coords[2]++)
                for (coords[3] = 0; coords[3] < D[3]; coords[3]++)
                for (coords[4] = 0; coords[4] < D[4]; coords[4]++)
                for (coords[5] = 0; coords[5] < D[5]; coords[5]++) {
                    size_t base = (size_t)b * st[bd];
                    for (int a = 0; a < o0->ndim; a++) if (a != bd && a != sd) base += (size_t)coords[a] * st[a];
                    for (int64_t s0 = 0, s1 = sl - 1; s0 < s1; s0++, s1--) {
                        size_t ia = base + (size_t)s0 * st[sd], ib = base + (size_t)s1 * st[sd];
                        if (eb == 4) { uint32_t tmp = ((uint32_t*)o0->data)[ia]; ((uint32_t*)o0->data)[ia] = ((uint32_t*)o0->data)[ib]; ((uint32_t*)o0->data)[ib] = tmp; }
                        else         { uint8_t tmp  = ((uint8_t*)o0->data)[ia];  ((uint8_t*)o0->data)[ia]  = ((uint8_t*)o0->data)[ib];  ((uint8_t*)o0->data)[ib]  = tmp; }
                    }
                }
            }
            break;
        }
        case OP_PACK: {
            int ax = op->p[1]; if (ax < 0) ax += (int)t0->ndim + 1;
            int32_t od[CONCH_MAX_DIMS] = {1,1,1,1,1,1}; uint8_t ond = (uint8_t)(t0->ndim + 1);
            for (int a = 0, s = 0; a < ond; a++) od[a] = (a == ax) ? op->n_in : t0->dims[s++];
            if (dyn && ensure_rt_tensor(o0, od, ond, t0->dtype) != 0) return -1;
            size_t outer = 1, inner = dtype_bytes(t0->dtype);
            for (int a = 0; a < ax; a++) outer *= (size_t)od[a];
            for (int a = ax + 1; a < ond; a++) inner *= (size_t)od[a];
            for (size_t o = 0; o < outer; o++) for (int k = 0; k < op->n_in; k++) {
                memcpy((uint8_t*)o0->data + (o * (size_t)op->n_in + (size_t)k) * inner,
                       (const uint8_t*)g->t[ins[k]].data + o * inner, inner);
            }
            break;
        }
        case OP_SHAPE: {
            int32_t od[CONCH_MAX_DIMS] = { t0->ndim, 1, 1, 1, 1, 1 };
            if (dyn && ensure_rt_tensor(o0, od, 1, DT_I32) != 0) return -1;
            int32_t* d = (int32_t*)o0->data; for (int a = 0; a < t0->ndim; a++) d[a] = t0->dims[a];
            break;
        }
        case OP_RANGE: {
            int32_t s = *(const int32_t*)t0->data, l = *(const int32_t*)t1->data, d = *(const int32_t*)t2->data;
            int32_t cnt = (d > 0 && l > s) ? ((l - s + d - 1) / d) : ((d < 0 && l < s) ? ((s - l - d - 1) / (-d)) : 0);
            int32_t od[CONCH_MAX_DIMS] = { cnt, 1, 1, 1, 1, 1 };
            if (dyn && ensure_rt_tensor(o0, od, 1, DT_I32) != 0) return -1;
            int32_t* dst = (int32_t*)o0->data; for (int32_t i = 0; i < cnt; i++) dst[i] = s + i * d;
            break;
        }
        case OP_FILL: {
            int32_t od[CONCH_MAX_DIMS] = {1,1,1,1,1,1}; uint8_t ond = (uint8_t)t0->numel;
            const int32_t* sd = (const int32_t*)t0->data; for (uint8_t a = 0; a < ond; a++) od[a] = sd[a];
            if (dyn && ensure_rt_tensor(o0, od, ond, t1->dtype) != 0) return -1;
            size_t eb = dtype_bytes(t1->dtype);
            if (eb == 4) { uint32_t v; memcpy(&v, t1->data, 4); uint32_t* d = (uint32_t*)o0->data; for (size_t i = 0; i < o0->numel; i++) d[i] = v; }
            else memset(o0->data, *(const uint8_t*)t1->data, o0->numel);
            break;
        }
        case OP_CUMSUM: {
            if (dyn && ensure_rt_tensor(o0, t0->dims, t0->ndim, t0->dtype) != 0) return -1;
            int ax = *(const int32_t*)t1->data; if (ax < 0) ax += t0->ndim;
            size_t outer = 1, inner = 1, ax_len = (size_t)t0->dims[ax];
            for (int a = 0; a < ax; a++) outer *= (size_t)t0->dims[a];
            for (int a = ax + 1; a < t0->ndim; a++) inner *= (size_t)t0->dims[a];
            const float* src = (const float*)t0->data; float* dst = (float*)o0->data;
            for (size_t o = 0; o < outer; o++) for (size_t in = 0; in < inner; in++) {
                float acc = 0.0f;
                for (size_t k = 0; k < ax_len; k++) {
                    size_t idx = (o * ax_len + k) * inner + in;
                    if (op->p[0]) { dst[idx] = acc; acc += src[idx]; }
                    else          { acc += src[idx]; dst[idx] = acc; }
                }
            }
            break;
        }
        case OP_TOPK_V2: {
            int D = t0->dims[t0->ndim - 1], M = (int)(t0->numel / (size_t)D), K = *(const int32_t*)t1->data;
            const float* src = (const float*)t0->data;
            float* out_v = (float*)o0->data; int32_t* out_i = (int32_t*)g->t[outs[1]].data;
            topk_item_t* items = (topk_item_t*)malloc((size_t)D * sizeof(topk_item_t));
            if (!items) return -1;
            for (int m = 0; m < M; m++) {
                const float* row = src + (size_t)m * D;
                for (int j = 0; j < D; j++) items[j] = (topk_item_t){ .val = row[j], .idx = j };
                qsort(items, (size_t)D, sizeof(topk_item_t), cmp_topk_desc);
                for (int k = 0; k < K; k++) { out_v[m * K + k] = items[k].val; out_i[m * K + k] = items[k].idx; }
            }
            free(items);
            break;
        }
        case OP_DEQUANTIZE: {
            if (dyn && ensure_rt_tensor(o0, t0->dims, t0->ndim, DT_F32) != 0) return -1;
            const float* sc = t0->scales;
            float s0 = sc ? sc[0] : 1.0f;
            if (t0->dtype == DT_I8) {
                const int8_t* a = (const int8_t*)t0->data; float* d = (float*)o0->data;
                for (size_t i = 0; i < t0->numel; i++) d[i] = (float)a[i] * s0;
            } else if (t0->dtype == DT_U8) {
                const uint8_t* a = (const uint8_t*)t0->data; float* d = (float*)o0->data;
                for (size_t i = 0; i < t0->numel; i++) d[i] = (float)a[i] * s0;
            }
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
    if (pad > 0) memset(g->pending + (size_t)orig * g->in_dim, 0, (size_t)pad * (size_t)g->in_dim * sizeof(float));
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

/* ---- Hoisted Batched Fast HAT Joint ---- */
static void fast_joint_init(fast_joint_t* fj, const rt_graph_t* g, conch_pool_t* pool) {
    memset(fj, 0, sizeof(*fj));
    const rt_tensor_t *w_am = NULL, *w_lm = NULL, *w_out = NULL;
    const float *b_512 = NULL, *b_out = NULL;

    for (uint16_t oi = 0; oi < g->hdr.num_ops; oi++) {
        const bin_op_t* op = &g->ops[oi];
        const uint16_t* io = g->io_pool + op->io_start;
        if (op->opcode == OP_FULLY_CONNECTED) {
            const rt_tensor_t* w = &g->t[io[1]];
            if (w->dtype == DT_I8 && w->dims[0] == 512 && w->dims[1] == 384) w_am = w;
            else if (w->dtype == DT_I8 && w->dims[0] == 512 && w->dims[1] == 320) w_lm = w;
            else if (w->dtype == DT_I8 && w->dims[0] == 4100 && w->dims[1] == 512 && io[2] != NO_TID) {
                w_out = w;
                b_out = (const float*)g->t[io[2]].data;
            }
        } else if (op->opcode == OP_ADD) {
            for (int k = 0; k < 2; k++) {
                const rt_tensor_t* cand = &g->t[io[k]];
                if (cand->is_const && cand->dtype == DT_F32 && cand->numel == 512) b_512 = (const float*)cand->data;
            }
        }
    }
    if (!w_am || !w_lm || !b_512 || !w_out || !b_out) return;
    fj->lm_cache = (fj_lm_slot_t*)calloc(FJ_LM_SLOTS, sizeof(fj_lm_slot_t));
    fj->batch_h = (float*)malloc((size_t)FJ_MAX_BATCH * 512 * sizeof(float));
    if (!fj->lm_cache || !fj->batch_h) {
        free(fj->lm_cache); free(fj->batch_h);
        memset(fj, 0, sizeof(*fj));
        return;
    }
    fj->w_am = w_am; fj->w_lm = w_lm; fj->b_512 = b_512;
    fj->w_out = w_out; fj->b_out = b_out; fj->pool = pool;
    fj->valid = true;
}

static void fast_joint_free(fast_joint_t* fj) {
    free(fj->lm_cache);
    free(fj->batch_h);
    memset(fj, 0, sizeof(*fj));
}

static int fast_joint_batch(fast_joint_t* fj, const float* enc384,
                            const float* const* dec_vecs, int n_batch,
                            float* out_logp_flat) {
    if (n_batch <= 0) return 0;
    if (n_batch > FJ_MAX_BATCH) return -1;

    if (!fj->has_last_enc || memcmp(fj->last_enc, enc384, 384 * sizeof(float)) != 0) {
        run_gemm_quant(NULL, fj->w_am, false, 1, 512, 384, enc384, NULL, false, fj->am_proj);
        memcpy(fj->last_enc, enc384, 384 * sizeof(float));
        fj->has_last_enc = true;
    }

    const float* am_p = fj->am_proj;
    const float* b5 = fj->b_512;
    for (int m = 0; m < n_batch; m++) {
        const float* dec320 = dec_vecs[m];
        uint32_t h0, h1, h2;
        memcpy(&h0, &dec320[0], 4); memcpy(&h1, &dec320[7], 4); memcpy(&h2, &dec320[19], 4);
        uint64_t hv = ((uint64_t)h0 * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)h1 * 0xbf58476d1ce4e5b9ULL) ^ h2;
        int base = (int)((hv & (FJ_LM_SLOTS / 2 - 1)) * 2);
        const float* lm_p = NULL;
        for (int w = 0; w < 2; w++) {
            fj_lm_slot_t* s = &fj->lm_cache[base + w];
            if (s->valid && memcmp(s->dec, dec320, 320 * sizeof(float)) == 0) {
                s->stamp = ++fj->clock; lm_p = s->proj; break;
            }
        }
        if (!lm_p) {
            int vic = 0;
            if (fj->lm_cache[base].valid && (!fj->lm_cache[base + 1].valid ||
                fj->lm_cache[base + 1].stamp < fj->lm_cache[base].stamp)) vic = 1;
            fj_lm_slot_t* dst = &fj->lm_cache[base + vic];
            run_gemm_quant(NULL, fj->w_lm, false, 1, 512, 320, dec320, NULL, false, dst->proj);
            memcpy(dst->dec, dec320, 320 * sizeof(float));
            dst->stamp = ++fj->clock; dst->valid = 1;
            lm_p = dst->proj;
        }
        float* hm = fj->batch_h + (size_t)m * 512;
        for (int i = 0; i < 512; i++) hm[i] = am_p[i] + lm_p[i] + b5[i];
    }

    size_t h_elems = (size_t)n_batch * 512;
#if defined(CONCH_CAN_AVX2)
    if (cpu_has_avx2_fma()) vec_tanh_avx2(fj->batch_h, fj->batch_h, h_elems);
    else
#endif
    for (size_t i = 0; i < h_elems; i++) fj->batch_h[i] = tanhf(fj->batch_h[i]);

    /* Read W_out once across all n_batch active hypotheses */
    run_gemm_quant(fj->pool, fj->w_out, false, n_batch, 4096, 512, fj->batch_h, fj->b_out, false, out_logp_flat);

    float tmp_exp[4095];
    for (int m = 0; m < n_batch; m++) {
        float* row = out_logp_flat + (size_t)m * 4096;
        float b = row[0];
        float sp_neg_b = (b < -20.0f) ? (-b + log1pf(expf(b))) : log1pf(expf(-b));
        row[0] = -sp_neg_b;

        float mx = row[1];
        for (int k = 2; k < 4096; k++) if (row[k] > mx) mx = row[k];
        double sum_exp = 0.0;
#if defined(CONCH_CAN_AVX2)
        if (cpu_has_avx2_fma()) sum_exp = vec_exp_sub_sum_avx2(row + 1, mx, tmp_exp, 4095);
        else
#endif
        { for (int k = 0; k < 4095; k++) sum_exp += (double)expf(row[1 + k] - mx); }
        (void)tmp_exp;
        float shift = b + sp_neg_b + mx + logf((float)sum_exp);
        for (int k = 1; k < 4096; k++) row[k] -= shift;
    }
    return 0;
}

typedef struct {
    float score;
    int32_t tok;
    float c[128];
    float h[128];
    int len;
    char seq[4096];
} scd_hyp_t;

/* ---- Loader for CNCHBIN4 ---- */
struct conch_engine {
    uint8_t* map_base;
    size_t map_size;
    conch_pool_t* pool;

    rt_graph_t enc1, casc;
    rt_graph_t dec1, joint1, prior1;
    bool has_prior1;
    rt_graph_t dec2, joint2, prior2;
    fast_joint_t fjoint1, fjoint2;

    bool has_joint_aux;
    rt_graph_t joint_aux;

    bool has_enhancer;
    rt_graph_t enhancer;
    float vc_prev_raw[512], vc_pending[512];
    bool vc_has_pending;

    bool has_ep;
    rt_graph_t ep;
    float ep_last_probs[4];

    bool has_speakerid;
    rt_graph_t speakerid;
    float spk_last_emb[256];
    bool has_spk_emb;

    bool has_langid;
    rt_graph_t langid;
    float lid_pending[512];
    bool lid_has_pending;
    float lid_probs[79];
    bool has_lid_probs;
    const char* lid_names[79];

    bool has_diarize;
    rt_graph_t diar_spk;
    float diar_pending[512];
    bool diar_has_pending;
    float diar_emb[256];
    bool has_diar_emb;
    int diar_win_frames;

    bool has_scd;
    rt_graph_t scd_enc, scd_dec, scd_joint;
    const float* scd_mean;
    const float* scd_inv_std;
    const char* scd_syms[80];
    int scd_n_syms;
    scd_hyp_t scd_hyps[4];
    int scd_n_hyps;
    scd_hyp_t* scd_work; /* 24 entries: A[4], next_A[4], B[16] */

    bool has_mm;
    rt_graph_t mm_ac, mm_comb;
    const float* mm_stats; /* 40 mean + 40 inv_std */
    const char* mm_words;
    const int32_t* mm_offs;
    const int64_t* mm_ids;
    int mm_n_words;
    float mm_ac_state[64];

    bool has_rescore_ac, has_rescore_lm;
    rt_graph_t rescore_ac, rescore_lm;
};

static int load_graph_by_name(const uint8_t* base, size_t map_sz, const bin_blob_t* blobs,
                              const bin_graph_hdr_t* ghdrs, uint32_t n_graphs,
                              const char* name, int chunk_t, int domain_id,
                              conch_pool_t* pool, rt_graph_t* out) {
    memset(out, 0, sizeof(*out));
    const bin_graph_hdr_t* found = NULL;
    for (uint32_t i = 0; i < n_graphs; i++) {
        if (strncmp(ghdrs[i].name, name, 32) == 0) { found = &ghdrs[i]; break; }
    }
    if (!found) return -1;
    out->hdr = *found;
    out->chunk_t = chunk_t > 0 ? chunk_t : 1;
    out->domain_id = domain_id;
    out->pool = pool;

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
        rt->dtype = bt[i].dtype; rt->ndim = bt[i].ndim;
        rt->is_const = bt[i].is_const; rt->qmode = bt[i].qmode;
        memcpy(rt->dims, bt[i].dims, sizeof(rt->dims));
        rt->numel = shape_numel(rt->dims, rt->ndim);
        if (bt[i].scale_blob_id != 0xFFFFFFFFU) rt->scales = (const float*)(base + blobs[bt[i].scale_blob_id].off);
        if (bt[i].is_const && bt[i].blob_id != 0xFFFFFFFFU) rt->data = (void*)(base + blobs[bt[i].blob_id].off);
        else if (!out->hdr.is_dynamic && !out->is_state_in[i] && !out->is_var[i]) rt->data = out->scratch + bt[i].arena_off;
    }
    sync_graph_state_ptrs(out);

    if (out->hdr.num_inputs > 0) out->in_dim = out->t[out->in_tids[0]].dims[out->t[out->in_tids[0]].ndim - 1];
    if (out->hdr.num_outputs > 0) out->out_dim = out->t[out->out_tids[0]].dims[out->t[out->out_tids[0]].ndim - 1];
    return 0;
}

static bool load_meta_graph(const uint8_t* base, size_t map_sz, const bin_blob_t* blobs,
                            const bin_graph_hdr_t* ghdrs, uint32_t n_graphs,
                            const char* name, rt_graph_t* tmp_out) {
    return load_graph_by_name(base, map_sz, blobs, ghdrs, n_graphs, name, 1, 0, NULL, tmp_out) == 0;
}

static void free_graph(rt_graph_t* g) {
    if (!g) return;
    if (g->hdr.is_dynamic && g->t) {
        for (uint16_t i = 0; i < g->hdr.num_tensors; i++) {
            if (!g->t[i].is_const && !g->is_state_in[i] && !g->is_var[i]) free(g->t[i].data);
        }
    }
    free(g->t); free(g->is_state_in); free(g->is_var);
    free(g->scratch); free(g->state_arena); free(g->pending);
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
    if (memcmp(e->map_base, "CNCHBIN4", 8) != 0) {
        fprintf(stderr, "engine_conch: invalid/outdated binary format in %s (re-run tools/export_conch.py)\n", bin_path);
        conch_engine_destroy(e);
        return NULL;
    }

    e->pool = pool_create(opts->enc_threads);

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

    if (load_graph_by_name(e->map_base, e->map_size, blobs, ghdrs, n_graphs, nm1, c1, opts->domain_id, e->pool, &e->enc1) != 0 ||
        load_graph_by_name(e->map_base, e->map_size, blobs, ghdrs, n_graphs, nm2, c2, 0, e->pool, &e->casc) != 0 ||
        load_graph_by_name(e->map_base, e->map_size, blobs, ghdrs, n_graphs, "dec1", 1, 0, NULL, &e->dec1) != 0 ||
        load_graph_by_name(e->map_base, e->map_size, blobs, ghdrs, n_graphs, "joint1", 1, 0, NULL, &e->joint1) != 0 ||
        load_graph_by_name(e->map_base, e->map_size, blobs, ghdrs, n_graphs, "dec2", 1, 0, NULL, &e->dec2) != 0 ||
        load_graph_by_name(e->map_base, e->map_size, blobs, ghdrs, n_graphs, "joint2", 1, 0, NULL, &e->joint2) != 0 ||
        load_graph_by_name(e->map_base, e->map_size, blobs, ghdrs, n_graphs, "prior2", 1, 0, NULL, &e->prior2) != 0) {
        goto fail;
    }

    fast_joint_init(&e->fjoint1, &e->joint1, e->pool);
    fast_joint_init(&e->fjoint2, &e->joint2, e->pool);
    e->has_prior1 = (load_graph_by_name(e->map_base, e->map_size, blobs, ghdrs, n_graphs,
                                        "prior1", 1, 0, NULL, &e->prior1) == 0);

    if (opts->use_joint_aux) {
        e->has_joint_aux = (load_graph_by_name(e->map_base, e->map_size, blobs, ghdrs, n_graphs,
                                               "joint_aux", 1, 0, NULL, &e->joint_aux) == 0);
    }
    if (opts->use_enhancer) {
        e->has_enhancer = (load_graph_by_name(e->map_base, e->map_size, blobs, ghdrs, n_graphs,
                                              "enhancer", 2, 0, NULL, &e->enhancer) == 0);
    }
    if (opts->use_ep) {
        e->has_ep = (load_graph_by_name(e->map_base, e->map_size, blobs, ghdrs, n_graphs,
                                        "ep", 1, 0, NULL, &e->ep) == 0);
    }
    if (opts->use_speakerid) {
        e->has_speakerid = (load_graph_by_name(e->map_base, e->map_size, blobs, ghdrs, n_graphs,
                                               "speakerid", 1, 0, NULL, &e->speakerid) == 0);
    }
    if (opts->use_langid) {
        e->has_langid = (load_graph_by_name(e->map_base, e->map_size, blobs, ghdrs, n_graphs,
                                            "langid", 2, 0, NULL, &e->langid) == 0);
        rt_graph_t mg;
        if (e->has_langid && load_meta_graph(e->map_base, e->map_size, blobs, ghdrs, n_graphs, "meta_langid", &mg)) {
            const char* p = (const char*)mg.t[0].data;
            const char* end = p + mg.t[0].numel;
            for (int i = 0; i < 79 && p < end; i++) {
                e->lid_names[i] = p;
                p += strlen(p) + 1;
            }
            free_graph(&mg);
        }
    }
    if (opts->use_diarize) {
        e->has_diarize = (load_graph_by_name(e->map_base, e->map_size, blobs, ghdrs, n_graphs,
                                             "diar_spk", 2, 0, NULL, &e->diar_spk) == 0);
    }
    if (opts->use_scd) {
        rt_graph_t mg;
        if (load_graph_by_name(e->map_base, e->map_size, blobs, ghdrs, n_graphs, "scd_enc", 3, 0, NULL, &e->scd_enc) == 0 &&
            load_graph_by_name(e->map_base, e->map_size, blobs, ghdrs, n_graphs, "scd_dec", 1, 0, NULL, &e->scd_dec) == 0 &&
            load_graph_by_name(e->map_base, e->map_size, blobs, ghdrs, n_graphs, "scd_joint", 1, 0, NULL, &e->scd_joint) == 0 &&
            load_meta_graph(e->map_base, e->map_size, blobs, ghdrs, n_graphs, "meta_scd", &mg) && mg.hdr.num_tensors >= 2) {
            e->scd_mean = (const float*)mg.t[0].data;
            e->scd_inv_std = e->scd_mean + 512;
            const char* p = (const char*)mg.t[1].data;
            const char* end = p + mg.t[1].numel;
            while (e->scd_n_syms < 80 && p < end) {
                e->scd_syms[e->scd_n_syms++] = p;
                p += strlen(p) + 1;
            }
            e->scd_work = (scd_hyp_t*)calloc(24, sizeof(scd_hyp_t));
            e->has_scd = (e->scd_work != NULL);
            free_graph(&mg);
        }
    }
    if (opts->use_magic_mic) {
        rt_graph_t mg;
        if (load_graph_by_name(e->map_base, e->map_size, blobs, ghdrs, n_graphs, "mm_ac", 1, 0, NULL, &e->mm_ac) == 0 &&
            load_graph_by_name(e->map_base, e->map_size, blobs, ghdrs, n_graphs, "mm_comb", 1, 0, NULL, &e->mm_comb) == 0 &&
            load_meta_graph(e->map_base, e->map_size, blobs, ghdrs, n_graphs, "meta_mm", &mg) && mg.hdr.num_tensors >= 4) {
            e->mm_stats = (const float*)mg.t[0].data;
            e->mm_words = (const char*)mg.t[1].data;
            e->mm_offs  = (const int32_t*)mg.t[2].data;
            e->mm_ids   = (const int64_t*)mg.t[3].data;
            e->mm_n_words = (int)mg.t[2].numel;
            e->has_mm = true;
            free_graph(&mg);
        }
    }
    if (opts->use_rescore) {
        e->has_rescore_ac = (load_graph_by_name(e->map_base, e->map_size, blobs, ghdrs, n_graphs,
                                                "rescore_ac", 1, 0, NULL, &e->rescore_ac) == 0);
        e->has_rescore_lm = (load_graph_by_name(e->map_base, e->map_size, blobs, ghdrs, n_graphs,
                                                "rescore_lm", 1, 0, e->pool, &e->rescore_lm) == 0);
    }

    conch_engine_reset(e);
    return e;

fail:
    conch_engine_destroy(e);
    return NULL;
}

void conch_engine_destroy(conch_engine_t* e) {
    if (!e) return;
    fast_joint_free(&e->fjoint1);
    fast_joint_free(&e->fjoint2);
    free_graph(&e->enc1); free_graph(&e->casc);
    free_graph(&e->dec1); free_graph(&e->joint1);
    if (e->has_prior1) free_graph(&e->prior1);
    free_graph(&e->dec2); free_graph(&e->joint2); free_graph(&e->prior2);
    if (e->has_joint_aux) free_graph(&e->joint_aux);
    if (e->has_enhancer) free_graph(&e->enhancer);
    if (e->has_ep) free_graph(&e->ep);
    if (e->has_speakerid) free_graph(&e->speakerid);
    if (e->has_langid) free_graph(&e->langid);
    if (e->has_diarize) free_graph(&e->diar_spk);
    if (e->has_scd) {
        free_graph(&e->scd_enc); free_graph(&e->scd_dec); free_graph(&e->scd_joint); free(e->scd_work);
    }
    if (e->has_mm) {
        free_graph(&e->mm_ac); free_graph(&e->mm_comb);
    }
    if (e->has_rescore_ac) free_graph(&e->rescore_ac);
    if (e->has_rescore_lm) free_graph(&e->rescore_lm);
    pool_destroy(e->pool);
    if (e->map_base) munmap(e->map_base, e->map_size);
    free(e);
}

void conch_engine_reset(conch_engine_t* e) {
    graph_reset(&e->enc1);
    graph_reset(&e->casc);
    e->fjoint1.has_last_enc = false;
    e->fjoint2.has_last_enc = false;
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
    if (e->has_speakerid) {
        graph_reset(&e->speakerid);
        memset(e->spk_last_emb, 0, sizeof(e->spk_last_emb));
        e->has_spk_emb = false;
    }
    if (e->has_langid) {
        graph_reset(&e->langid);
        e->lid_has_pending = false;
        e->has_lid_probs = false;
        memset(e->lid_probs, 0, sizeof(e->lid_probs));
    }
    if (e->has_diarize) {
        graph_reset(&e->diar_spk);
        e->diar_has_pending = false;
        e->has_diar_emb = false;
        e->diar_win_frames = 0;
        memset(e->diar_emb, 0, sizeof(e->diar_emb));
    }
    if (e->has_scd) {
        graph_reset(&e->scd_enc);
        memset(e->scd_hyps, 0, sizeof(e->scd_hyps));
        e->scd_hyps[0].tok = 1;
        e->scd_n_hyps = 1;
    }
    if (e->has_mm) {
        graph_reset(&e->mm_ac);
        graph_reset(&e->mm_comb);
        memset(e->mm_ac_state, 0, sizeof(e->mm_ac_state));
    }
}

static int run_vc_pair(conch_engine_t* e, const float* f0, const float* f1,
                       const float* spk_emb256, float* out_pair) {
    float blk[2 * 1280];
    memset(blk, 0, sizeof(blk));
    memcpy(blk + 0, f0, 512 * sizeof(float));
    memcpy(blk + 512, e->vc_prev_raw, 512 * sizeof(float));
    memcpy(blk + 1280, f1, 512 * sizeof(float));
    memcpy(blk + 1280 + 512, f0, 512 * sizeof(float));
    if (spk_emb256) {
        memcpy(blk + 1024, spk_emb256, 256 * sizeof(float));
        memcpy(blk + 1280 + 1024, spk_emb256, 256 * sizeof(float));
    }
    memcpy(e->vc_prev_raw, f1, 512 * sizeof(float));
    return graph_run_chunk(&e->enhancer, blk, out_pair);
}

int conch_engine_enhancer_step(conch_engine_t* e, const float* raw512, int n_frames,
                               const float* spk_emb256, float* out_512) {
    if (!e->has_enhancer || n_frames <= 0) return 0;
    int emitted = 0;
    for (int i = 0; i < n_frames; i++) {
        const float* cur = raw512 + (size_t)i * 512;
        if (!e->vc_has_pending) {
            memcpy(e->vc_pending, cur, 512 * sizeof(float));
            e->vc_has_pending = true;
        } else {
            if (run_vc_pair(e, e->vc_pending, cur, spk_emb256, out_512 + (size_t)emitted * 512) != 0) return -1;
            e->vc_has_pending = false;
            emitted += 2;
        }
    }
    return emitted;
}

int conch_engine_enhancer_flush(conch_engine_t* e, const float* spk_emb256, float* out_512) {
    if (!e->has_enhancer || !e->vc_has_pending) return 0;
    float zeros[512] = {0}, tmp[2 * 512];
    if (run_vc_pair(e, e->vc_pending, zeros, spk_emb256, tmp) != 0) return -1;
    memcpy(out_512, tmp, 512 * sizeof(float));
    e->vc_has_pending = false;
    return 1;
}

bool conch_engine_has_speakerid(const conch_engine_t* e) { return e->has_speakerid; }

int conch_engine_speaker_step(conch_engine_t* e, const float* raw512, int n_frames, float out_emb256[256]) {
    if (!e->has_speakerid || n_frames <= 0) {
        if (out_emb256 && e->has_spk_emb) memcpy(out_emb256, e->spk_last_emb, sizeof(e->spk_last_emb));
        return e->has_spk_emb ? 1 : 0;
    }
    for (int f = 0; f < n_frames; f++) {
        if (graph_run_chunk(&e->speakerid, raw512 + (size_t)f * 512, e->spk_last_emb) != 0) return -1;
        e->has_spk_emb = true;
    }
    if (out_emb256) memcpy(out_emb256, e->spk_last_emb, sizeof(e->spk_last_emb));
    return 1;
}

bool conch_engine_has_langid(const conch_engine_t* e) { return e->has_langid; }

int conch_engine_langid_step(conch_engine_t* e, const float* raw512, int n_frames, float out_probs79[79]) {
    if (!e->has_langid || n_frames <= 0) {
        if (out_probs79 && e->has_lid_probs) memcpy(out_probs79, e->lid_probs, sizeof(e->lid_probs));
        return e->has_lid_probs ? 1 : 0;
    }
    float blk[2 * 512];
    for (int i = 0; i < n_frames; i++) {
        const float* cur = raw512 + (size_t)i * 512;
        if (!e->lid_has_pending) {
            memcpy(e->lid_pending, cur, 512 * sizeof(float));
            e->lid_has_pending = true;
        } else {
            memcpy(blk, e->lid_pending, 512 * sizeof(float));
            memcpy(blk + 512, cur, 512 * sizeof(float));
            e->lid_has_pending = false;
            if (graph_run_chunk(&e->langid, blk, e->lid_probs) != 0) return -1;
            e->has_lid_probs = true;
        }
    }
    if (out_probs79 && e->has_lid_probs) memcpy(out_probs79, e->lid_probs, sizeof(e->lid_probs));
    return e->has_lid_probs ? 1 : 0;
}

int conch_engine_langid_flush(conch_engine_t* e, float out_probs79[79]) {
    if (!e->has_langid) return 0;
    if (e->lid_has_pending) {
        float blk[2 * 512];
        memcpy(blk, e->lid_pending, 512 * sizeof(float));
        memcpy(blk + 512, e->lid_pending, 512 * sizeof(float));
        e->lid_has_pending = false;
        if (graph_run_chunk(&e->langid, blk, e->lid_probs) != 0) return -1;
        e->has_lid_probs = true;
    }
    if (out_probs79 && e->has_lid_probs) memcpy(out_probs79, e->lid_probs, sizeof(e->lid_probs));
    return e->has_lid_probs ? 1 : 0;
}

const char* conch_engine_langid_name(const conch_engine_t* e, int id) {
    if (!e || id < 0 || id >= 79 || !e->lid_names[id]) return "unknown";
    return e->lid_names[id];
}

bool conch_engine_has_diarize(const conch_engine_t* e) { return e->has_diarize; }

int conch_engine_diar_step(conch_engine_t* e, const float* raw512, int n_frames,
                           conch_diar_snap_fn snap_cb, void* snap_ctx, float out_emb256[256]) {
    if (!e->has_diarize || n_frames <= 0) {
        if (out_emb256 && e->has_diar_emb) memcpy(out_emb256, e->diar_emb, sizeof(e->diar_emb));
        return e->has_diar_emb ? 1 : 0;
    }
    float blk[2 * 512];
    for (int i = 0; i < n_frames; i++) {
        const float* cur = raw512 + (size_t)i * 512;
        if (!e->diar_has_pending) {
            memcpy(e->diar_pending, cur, 512 * sizeof(float));
            e->diar_has_pending = true;
        } else {
            memcpy(blk, e->diar_pending, 512 * sizeof(float));
            memcpy(blk + 512, cur, 512 * sizeof(float));
            e->diar_has_pending = false;
            if (graph_run_chunk(&e->diar_spk, blk, e->diar_emb) != 0) return -1;
            e->has_diar_emb = true;
            e->diar_win_frames += 2;
            if (e->diar_win_frames >= 40) {
                if (snap_cb) snap_cb(snap_ctx, e->diar_emb);
                e->diar_win_frames = 0;
            }
        }
    }
    if (out_emb256 && e->has_diar_emb) memcpy(out_emb256, e->diar_emb, sizeof(e->diar_emb));
    return e->has_diar_emb ? 1 : 0;
}

bool conch_engine_has_scd(const conch_engine_t* e) { return e->has_scd; }

static int cmp_scd_desc(const void* a, const void* b) {
    float sa = ((const scd_hyp_t*)a)->score, sb = ((const scd_hyp_t*)b)->score;
    return (sb > sa) - (sb < sa);
}

static void scd_upsert(scd_hyp_t* arr, int* cnt, int cap, const scd_hyp_t* item) {
    for (int i = 0; i < *cnt; i++) {
        if (arr[i].len == item->len && memcmp(arr[i].seq, item->seq, (size_t)item->len) == 0) {
            if (item->score > arr[i].score) arr[i] = *item;
            return;
        }
    }
    if (*cnt < cap) { arr[(*cnt)++] = *item; return; }
    int min_i = 0;
    for (int i = 1; i < cap; i++) if (arr[i].score < arr[min_i].score) min_i = i;
    if (item->score > arr[min_i].score) arr[min_i] = *item;
}

static int scd_decode_frames(conch_engine_t* e, const float* ef_seq, int n_frames) {
    scd_hyp_t* A = e->scd_work;
    scd_hyp_t* next_A = e->scd_work + 4;
    scd_hyp_t* B = e->scd_work + 8;

    for (int f = 0; f < n_frames; f++) {
        const float* ef = ef_seq + (size_t)f * 256;
        int nA = e->scd_n_hyps;
        memcpy(A, e->scd_hyps, (size_t)nA * sizeof(scd_hyp_t));
        int nB = 0;
        float best_b = -1e30f;

        for (int step = 0; step < 4 && nA > 0; step++) {
            qsort(A, (size_t)nA, sizeof(scd_hyp_t), cmp_scd_desc);
            int32_t tok_arr[4] = {0};
            float c_in[4 * 128] = {0}, h_in[4 * 128] = {0};
            for (int i = 0; i < nA; i++) {
                tok_arr[i] = A[i].tok;
                memcpy(c_in + i * 128, A[i].c, 128 * sizeof(float));
                memcpy(h_in + i * 128, A[i].h, 128 * sizeof(float));
            }

            memcpy(e->scd_dec.t[e->scd_dec.in_tids[0]].data, tok_arr, sizeof(tok_arr));
            memcpy(e->scd_dec.t[e->scd_dec.in_tids[1]].data, c_in, sizeof(c_in));
            memcpy(e->scd_dec.t[e->scd_dec.in_tids[2]].data, h_in, sizeof(h_in));
            if (exec_graph(&e->scd_dec) != 0) return -1;

            const float* nc = (const float*)e->scd_dec.t[e->scd_dec.out_tids[1]].data; /* c_new */
            const float* nh = (const float*)e->scd_dec.t[e->scd_dec.out_tids[2]].data; /* h_new */

            uint16_t j0 = e->scd_joint.in_tids[0], j1 = e->scd_joint.in_tids[1];
            int d0 = e->scd_joint.t[j0].dims[e->scd_joint.t[j0].ndim - 1];
            uint16_t je = (d0 == 256) ? j0 : j1;
            uint16_t jd = (je == j0) ? j1 : j0;
            memcpy(e->scd_joint.t[je].data, ef, 256 * sizeof(float));
            memcpy(e->scd_joint.t[jd].data, nh, 4 * 128 * sizeof(float));
            if (exec_graph(&e->scd_joint) != 0) return -1;

            const float* all_logits = (const float*)e->scd_joint.t[e->scd_joint.out_tids[0]].data;
            float best_a = A[0].score;
            float cutoff = fmaxf(best_a, best_b) - 5.0f;
            int nNextA = 0;

            for (int i = 0; i < nA; i++) {
                if (A[i].score < cutoff) break;
                const float* row = all_logits + i * 75;
                float mx = row[0];
                for (int k = 1; k < e->scd_n_syms; k++) if (row[k] > mx) mx = row[k];
                float se = 0.0f;
                for (int k = 0; k < e->scd_n_syms; k++) se += expf(row[k] - mx);
                float lse = mx + logf(se);

                float bsc = A[i].score + (row[0] - lse);
                if (bsc > best_b) best_b = bsc;
                scd_hyp_t bh = A[i];
                bh.score = bsc;
                scd_upsert(B, &nB, 16, &bh);

                float nb_cut = fmaxf(best_a, best_b) - 5.0f;
                for (int k = 1; k < e->scd_n_syms; k++) {
                    float nsc = A[i].score + (row[k] - lse);
                    if (nsc < nb_cut) continue;
                    const char* piece = e->scd_syms[k];
                    if (strcmp(piece, "<space>") == 0) piece = " ";
                    size_t pl = strlen(piece);
                    scd_hyp_t nhyp = A[i];
                    nhyp.score = nsc;
                    nhyp.tok = k;
                    memcpy(nhyp.c, nc + i * 128, 128 * sizeof(float));
                    memcpy(nhyp.h, nh + i * 128, 128 * sizeof(float));
                    if ((size_t)nhyp.len + pl + 1 < sizeof(nhyp.seq)) {
                        memcpy(nhyp.seq + nhyp.len, piece, pl);
                        nhyp.len += (int)pl;
                        nhyp.seq[nhyp.len] = '\0';
                    }
                    scd_upsert(next_A, &nNextA, 4, &nhyp);
                }
            }
            nA = nNextA;
            if (nA > 0) memcpy(A, next_A, (size_t)nA * sizeof(scd_hyp_t));
        }

        if (nB > 0) {
            qsort(B, (size_t)nB, sizeof(scd_hyp_t), cmp_scd_desc);
            int keep = nB > 4 ? 4 : nB;
            memcpy(e->scd_hyps, B, (size_t)keep * sizeof(scd_hyp_t));
            e->scd_n_hyps = keep;
        }
    }
    return 0;
}

int conch_engine_scd_step(conch_engine_t* e, const float* raw512, int n_frames) {
    if (!e->has_scd || n_frames <= 0) return 0;
    float* norm = (float*)malloc((size_t)n_frames * 512 * sizeof(float));
    float* ef = (float*)malloc((size_t)(n_frames + 4) * 256 * sizeof(float));
    if (!norm || !ef) { free(norm); free(ef); return -1; }
    for (int f = 0; f < n_frames; f++) {
        const float* src = raw512 + (size_t)f * 512;
        float* dst = norm + (size_t)f * 512;
        for (int i = 0; i < 512; i++) dst[i] = (src[i] - e->scd_mean[i]) * e->scd_inv_std[i];
    }
    int n_ef = graph_step(&e->scd_enc, norm, n_frames, ef);
    int rc = (n_ef < 0) ? -1 : scd_decode_frames(e, ef, n_ef);
    free(norm); free(ef);
    return rc;
}

int conch_engine_scd_flush(conch_engine_t* e, char* out_text, int cap) {
    if (!e->has_scd) { if (out_text && cap > 0) out_text[0] = '\0'; return 0; }
    float ef[8 * 256];
    int n_ef = graph_flush(&e->scd_enc, ef);
    if (n_ef < 0 || (n_ef > 0 && scd_decode_frames(e, ef, n_ef) != 0)) return -1;
    if (out_text && cap > 0) {
        const char* src = e->scd_hyps[0].seq;
        int s = 0, end = e->scd_hyps[0].len;
        while (s < end && src[s] == ' ') s++;
        while (end > s && src[end - 1] == ' ') end--;
        int ln = end - s;
        if (ln >= cap) ln = cap - 1;
        memcpy(out_text, src + s, (size_t)ln);
        out_text[ln] = '\0';
    }
    return 0;
}

bool conch_engine_has_magic_mic(const conch_engine_t* e) { return e->has_mm; }

int conch_engine_mm_stats(const conch_engine_t* e, float out_mean[40], float out_inv_std[40]) {
    if (!e->has_mm) return -1;
    memcpy(out_mean, e->mm_stats, 40 * sizeof(float));
    memcpy(out_inv_std, e->mm_stats + 40, 40 * sizeof(float));
    return 0;
}

int conch_engine_mm_step(conch_engine_t* e, const float* mel40, int n_frames) {
    if (!e->has_mm || n_frames <= 0) return 0;
    for (int f = 0; f < n_frames; f++) {
        if (graph_run_chunk(&e->mm_ac, mel40 + (size_t)f * 40, e->mm_ac_state) != 0) return -1;
    }
    return 0;
}

static int64_t mm_lookup_word(const conch_engine_t* e, const char* w) {
    int lo = 0, hi = e->mm_n_words - 1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        int cmp = strcmp(w, e->mm_words + e->mm_offs[mid]);
        if (cmp == 0) return e->mm_ids[mid];
        if (cmp < 0) hi = mid - 1;
        else lo = mid + 1;
    }
    return 0;
}

int conch_engine_mm_predict(conch_engine_t* e, const char* text, float* out_ac_pred, float* out_comb_pred) {
    *out_ac_pred = 0.0f; *out_comb_pred = 0.0f;
    if (!e->has_mm) return -1;

    int64_t ids[64];
    int n_ids = 0;
    const char* p = text ? text : "";
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
        if (!*p) break;
        const char* start = p;
        while (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') p++;
        const char* end = p;
        while (start < end && (*start == '.' || *start == ',' || *start == '?' || *start == '!')) start++;
        while (end > start && (end[-1] == '.' || end[-1] == ',' || end[-1] == '?' || end[-1] == '!')) end--;
        if (end > start) {
            char wbuf[128];
            int ln = (int)(end - start);
            if (ln >= (int)sizeof(wbuf)) ln = (int)sizeof(wbuf) - 1;
            for (int i = 0; i < ln; i++) {
                char c = start[i];
                wbuf[i] = (c >= 'A' && c <= 'Z') ? (char)(c + 32) : c;
            }
            wbuf[ln] = '\0';
            if (n_ids < 64) ids[n_ids++] = mm_lookup_word(e, wbuf);
        }
    }

    int64_t tok_arr[10] = {0};
    int take = n_ids > 10 ? 10 : n_ids;
    for (int i = 0; i < take; i++) tok_arr[10 - take + i] = ids[n_ids - take + i];

    uint16_t i0 = e->mm_comb.in_tids[0], i1 = e->mm_comb.in_tids[1];
    uint16_t ac_tid = (e->mm_comb.t[i0].dtype == DT_F32) ? i0 : i1;
    uint16_t tk_tid = (ac_tid == i0) ? i1 : i0;
    memcpy(e->mm_comb.t[ac_tid].data, e->mm_ac_state, 64 * sizeof(float));
    memcpy(e->mm_comb.t[tk_tid].data, tok_arr, sizeof(tok_arr));
    if (exec_graph(&e->mm_comb) != 0) return -1;

    *out_ac_pred = *(const float*)e->mm_comb.t[e->mm_comb.out_tids[0]].data;
    *out_comb_pred = *(const float*)e->mm_comb.t[e->mm_comb.out_tids[1]].data;
    return 0;
}

int conch_engine_ep_step(conch_engine_t* e, const float* norm512, int n_frames, float out_probs4[4]) {
    if (!e->has_ep || n_frames <= 0) {
        if (out_probs4) memcpy(out_probs4, e->ep_last_probs, 16);
        return 0;
    }
    float inp[528]; memset(inp + 512, 0, 16 * sizeof(float));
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

size_t conch_engine_casc_state_bytes(const conch_engine_t* e) {
    return e ? (size_t)e->casc.hdr.state_arena_bytes : 0;
}

int conch_engine_casc_save(const conch_engine_t* e, void* state_buf, float* pend_buf, int* out_pend_len) {
    if (!e || !state_buf) return -1;
    memcpy(state_buf, e->casc.state_arena, e->casc.hdr.state_arena_bytes);
    if (out_pend_len) *out_pend_len = e->casc.pending_len;
    if (pend_buf && e->casc.pending_len > 0 && e->casc.pending) {
        memcpy(pend_buf, e->casc.pending, (size_t)e->casc.pending_len * (size_t)e->casc.in_dim * sizeof(float));
    }
    return 0;
}

int conch_engine_casc_restore(conch_engine_t* e, const void* state_buf, const float* pend_buf, int pend_len) {
    if (!e || !state_buf) return -1;
    memcpy(e->casc.state_arena, state_buf, e->casc.hdr.state_arena_bytes);
    e->casc.pending_len = pend_len;
    if (pend_len > 0 && pend_buf && e->casc.pending) {
        memcpy(e->casc.pending, pend_buf, (size_t)pend_len * (size_t)e->casc.in_dim * sizeof(float));
    }
    e->fjoint2.has_last_enc = false;
    return 0;
}

void conch_engine_reset_asr(conch_engine_t* e) {
    if (!e) return;
    graph_reset(&e->enc1);
    graph_reset(&e->casc);
    e->fjoint1.has_last_enc = false;
    e->fjoint2.has_last_enc = false;
}

static int run_dec_g(rt_graph_t* d, int32_t curr, int32_t prev, float* out_dec320) {
    memcpy(d->t[d->in_tids[0]].data, &curr, sizeof(int32_t));
    memcpy(d->t[d->in_tids[1]].data, &prev, sizeof(int32_t));
    if (exec_graph(d) != 0) return -1;
    memcpy(out_dec320, d->t[d->out_tids[0]].data, 320 * sizeof(float));
    return 0;
}

static int run_joint_g(rt_graph_t* j, const float* enc384, const float* dec320, float* out_probs, int n_out) {
    uint16_t i0 = j->in_tids[0], i1 = j->in_tids[1];
    uint16_t e_tid = (j->t[i0].dims[j->t[i0].ndim - 1] == 384) ? i0 : i1;
    uint16_t d_tid = (e_tid == i0) ? i1 : i0;
    memcpy(j->t[e_tid].data, enc384, 384 * sizeof(float));
    memcpy(j->t[d_tid].data, dec320, 320 * sizeof(float));
    if (exec_graph(j) != 0) return -1;
    memcpy(out_probs, j->t[j->out_tids[0]].data, (size_t)n_out * sizeof(float));
    return 0;
}

bool conch_engine_joint_returns_log(const conch_engine_t* e) {
    return e->fjoint1.valid && e->fjoint2.valid;
}

int conch_engine_dec1(void* ctx, int32_t curr, int32_t prev, float* out_dec320) {
    return run_dec_g(&((conch_engine_t*)ctx)->dec1, curr, prev, out_dec320);
}
int conch_engine_joint1(void* ctx, const float* enc384, const float* dec320, float* out_probs4096) {
    conch_engine_t* e = (conch_engine_t*)ctx;
    if (e->fjoint1.valid && e->fjoint2.valid) return fast_joint_batch(&e->fjoint1, enc384, &dec320, 1, out_probs4096);
    return run_joint_g(&e->joint1, enc384, dec320, out_probs4096, 4096);
}
int conch_engine_joint1_batch(void* ctx, const float* enc384, const float* const* dec_vecs, int n_batch, float* out_probs_flat) {
    conch_engine_t* e = (conch_engine_t*)ctx;
    if (e->fjoint1.valid && e->fjoint2.valid) return fast_joint_batch(&e->fjoint1, enc384, dec_vecs, n_batch, out_probs_flat);
    for (int i = 0; i < n_batch; i++) {
        if (run_joint_g(&e->joint1, enc384, dec_vecs[i], out_probs_flat + (size_t)i * 4096, 4096) != 0) return -1;
    }
    return 0;
}

int conch_engine_dec2(void* ctx, int32_t curr, int32_t prev, float* out_dec320) {
    return run_dec_g(&((conch_engine_t*)ctx)->dec2, curr, prev, out_dec320);
}
int conch_engine_joint2(void* ctx, const float* enc384, const float* dec320, float* out_probs4096) {
    conch_engine_t* e = (conch_engine_t*)ctx;
    if (e->fjoint1.valid && e->fjoint2.valid) return fast_joint_batch(&e->fjoint2, enc384, &dec320, 1, out_probs4096);
    return run_joint_g(&e->joint2, enc384, dec320, out_probs4096, 4096);
}
int conch_engine_joint2_batch(void* ctx, const float* enc384, const float* const* dec_vecs, int n_batch, float* out_probs_flat) {
    conch_engine_t* e = (conch_engine_t*)ctx;
    if (e->fjoint1.valid && e->fjoint2.valid) return fast_joint_batch(&e->fjoint2, enc384, dec_vecs, n_batch, out_probs_flat);
    for (int i = 0; i < n_batch; i++) {
        if (run_joint_g(&e->joint2, enc384, dec_vecs[i], out_probs_flat + (size_t)i * 4096, 4096) != 0) return -1;
    }
    return 0;
}

bool conch_engine_has_prior1(const conch_engine_t* e) { return e && e->has_prior1; }

int conch_engine_prior1(void* ctx, const float* dec320, float* out_prior4095) {
    conch_engine_t* e = (conch_engine_t*)ctx;
    if (!e->has_prior1) return -1;
    rt_graph_t* p = &e->prior1;
    memcpy(p->t[p->in_tids[0]].data, dec320, 320 * sizeof(float));
    if (exec_graph(p) != 0) return -1;
    memcpy(out_prior4095, p->t[p->out_tids[0]].data, 4095 * sizeof(float));
    return 0;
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

int conch_engine_rescore_opts(conch_engine_t* e, const float* casc_seq, int T,
                              const int32_t* const* cands, const int* cand_lens, int K,
                              bool use_ac, bool use_lm,
                              float* out_ac_scores, float* out_lm_scores) {
    for (int i = 0; i < K; i++) { out_ac_scores[i] = 0.0f; out_lm_scores[i] = 0.0f; }
    if (K <= 0) return 0;

    if (use_ac && e->has_rescore_ac && T > 0 && T <= 500) {
        int L = 1;
        for (int i = 0; i < K; i++) { int l = cand_lens[i] + 1; if (l > L) L = l; }
        rt_graph_t* g = &e->rescore_ac;
        int32_t d0[CONCH_MAX_DIMS] = {1, T, 384, 1, 1, 1}, d1[CONCH_MAX_DIMS] = {1, T, 1, 1, 1, 1}, d2[CONCH_MAX_DIMS] = {1, K, L, 1, 1, 1};
        if (ensure_rt_tensor(&g->t[g->in_tids[0]], d0, 3, DT_F32) != 0 ||
            ensure_rt_tensor(&g->t[g->in_tids[1]], d1, 2, DT_BOOL) != 0 ||
            ensure_rt_tensor(&g->t[g->in_tids[2]], d2, 3, DT_I32) != 0 ||
            ensure_rt_tensor(&g->t[g->in_tids[3]], d2, 3, DT_BOOL) != 0) return -1;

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
                for (int l = 0; l <= cand_lens[i]; l++) sum += logf(fmaxf(conf[i * L + l], 1e-6f));
                out_ac_scores[i] = sum;
            }
        }
    }

    if (use_lm && e->has_rescore_lm) {
        rt_graph_t* g = &e->rescore_lm;
        int k_eval = K > 8 ? 8 : K;
        int max_len = 0;
        for (int i = 0; i < k_eval; i++) if (cand_lens[i] > max_len) max_len = cand_lens[i];
        int win_start = (max_len > 31) ? (max_len - 31) : 0;
        for (uint16_t idx = 0; idx < g->hdr.num_inputs; idx++) {
            rt_tensor_t* ti = &g->t[g->in_tids[idx]];
            if (ti->dtype == DT_BOOL) {
                uint8_t* pad = (uint8_t*)ti->data;
                memset(pad, 1, 8 * 32);
                for (int i = 0; i < k_eval; i++) {
                    int off = (cand_lens[i] > win_start) ? win_start : 0;
                    int n = cand_lens[i] - off;
                    if (n > 31) n = 31;
                    if (n > 0) memset(&pad[i * 32], 0, (size_t)n);
                }
            } else {
                int32_t* lbl = (int32_t*)ti->data;
                memset(lbl, 0, 8 * 32 * sizeof(int32_t));
                for (int i = 0; i < k_eval; i++) {
                    int off = (cand_lens[i] > win_start) ? win_start : 0;
                    int n = cand_lens[i] - off;
                    if (n > 31) { off += (n - 31); n = 31; }
                    if (n > 0) memcpy(&lbl[i * 32], cands[i] + off, (size_t)n * sizeof(int32_t));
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

int conch_engine_rescore(conch_engine_t* e, const float* casc_seq, int T,
                         const int32_t* const* cands, const int* cand_lens, int K,
                         float* out_ac_scores, float* out_lm_scores) {
    return conch_engine_rescore_opts(e, casc_seq, T, cands, cand_lens, K, true, true, out_ac_scores, out_lm_scores);
}
