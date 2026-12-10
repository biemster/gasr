#define _POSIX_C_SOURCE 200809L
#include "engine.h"
#include "tflite_c_api.h"
#include "vocab.h"

#include <ctype.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* ---- Mapped / Unmasked TFLite Model Wrapper ---- */
typedef struct {
    void* buf;
    size_t size;
    bool is_mmap;
    TfLiteModel* model;
} tfl_blob_t;

static void quiet_err_reporter(void* user_data, const char* fmt, va_list args) {
    (void)user_data; (void)fmt; (void)args;
}

static int tfl_blob_load(tfl_blob_t* b, const char* path, uint8_t xor_key) {
    memset(b, 0, sizeof(*b));
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 16) { close(fd); return -1; }
    b->size = (size_t)st.st_size;

    if (xor_key == 0) {
        b->buf = mmap(NULL, b->size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (b->buf == MAP_FAILED) { b->buf = NULL; return -1; }
        b->is_mmap = true;
    } else {
        uint8_t* mem = (uint8_t*)malloc(b->size);
        if (!mem) { close(fd); return -1; }
        size_t got = 0;
        while (got < b->size) {
            ssize_t r = read(fd, mem + got, b->size - got);
            if (r <= 0) { free(mem); close(fd); return -1; }
            got += (size_t)r;
        }
        close(fd);
        for (size_t i = 0; i < b->size; i++) mem[i] ^= xor_key;
        if (memcmp(mem + 4, "TFL3", 4) != 0) { free(mem); return -1; }
        b->buf = mem;
        b->is_mmap = false;
    }

    b->model = TfLiteModelCreate(b->buf, b->size);
    if (!b->model) {
        if (b->is_mmap) munmap(b->buf, b->size); else free(b->buf);
        memset(b, 0, sizeof(*b));
        return -1;
    }
    return 0;
}

static void tfl_blob_free(tfl_blob_t* b) {
    if (b->model) TfLiteModelDelete(b->model);
    if (b->buf) {
        if (b->is_mmap) munmap(b->buf, b->size);
        else free(b->buf);
    }
    memset(b, 0, sizeof(*b));
}

/* ---- Read-only FlatBuffer Graph Walker for Exact State Pairing ---- */
static inline uint16_t rd_u16(const uint8_t* p, size_t off) { uint16_t v; memcpy(&v, p + off, 2); return v; }
static inline uint32_t rd_u32(const uint8_t* p, size_t off) { uint32_t v; memcpy(&v, p + off, 4); return v; }
static inline int32_t rd_i32(const uint8_t* p, size_t off) { int32_t v; memcpy(&v, p + off, 4); return v; }

static uint32_t fbs_field(const uint8_t* buf, size_t sz, uint32_t tbl, int fidx) {
    if ((size_t)tbl + 4 > sz) return 0;
    int32_t soff = rd_i32(buf, tbl);
    int64_t vtbl64 = (int64_t)tbl - (int64_t)soff;
    if (vtbl64 < 0 || (size_t)vtbl64 + 4 > sz) return 0;
    uint32_t vtbl = (uint32_t)vtbl64;
    uint16_t vlen = rd_u16(buf, vtbl);
    uint32_t slot = 4U + 2U * (uint32_t)fidx;
    if (slot + 2U > vlen) return 0;
    uint16_t foff = rd_u16(buf, vtbl + slot);
    if (foff == 0 || (size_t)tbl + foff + 4 > sz) return 0;
    return tbl + foff;
}

static uint32_t fbs_vec(const uint8_t* buf, size_t sz, uint32_t faddr, uint32_t* count) {
    *count = 0;
    if (faddr == 0 || (size_t)faddr + 4 > sz) return 0;
    uint32_t vec = faddr + rd_u32(buf, faddr);
    if ((size_t)vec + 4 > sz) return 0;
    uint32_t n = rd_u32(buf, vec);
    if ((size_t)vec + 4 + (size_t)n * 4ULL > sz) return 0;
    *count = n;
    return vec + 4U;
}

static const char* fbs_tensor_name(const uint8_t* buf, size_t sz, uint32_t tvec, uint32_t n_tensors, int32_t tid) {
    if (tid < 0 || (uint32_t)tid >= n_tensors) return "";
    uint32_t slot = tvec + (uint32_t)tid * 4U;
    uint32_t ttbl = slot + rd_u32(buf, slot);
    uint32_t nf = fbs_field(buf, sz, ttbl, 3);
    if (!nf) return "";
    uint32_t s = nf + rd_u32(buf, nf);
    if ((size_t)s + 4 > sz) return "";
    uint32_t slen = rd_u32(buf, s);
    if ((size_t)s + 4 + slen >= sz) return "";
    return (const char*)(buf + s + 4);
}

static int extract_conf_tag(const char* name) {
    const char* p = strstr(name, "conf_");
    if (!p) return -1;
    p += 5;
    if (!isdigit((unsigned char)*p)) return -1;
    return atoi(p);
}

static int fbs_bfs_pair_states(const uint8_t* buf, size_t sz, TfLiteInterpreter* interp,
                               const int* in_idxs, int n_states, const int* out_idxs,
                               int* out_match_pos) {
    if (sz < 16) return -1;
    uint32_t root = rd_u32(buf, 0), n_sg = 0;
    uint32_t sg_vec = fbs_vec(buf, sz, fbs_field(buf, sz, root, 2), &n_sg);
    if (n_sg == 0) return -1;
    uint32_t sg0 = sg_vec + rd_u32(buf, sg_vec);

    uint32_t n_tensors = 0, n_in = 0, n_out = 0, n_ops = 0;
    uint32_t t_vec = fbs_vec(buf, sz, fbs_field(buf, sz, sg0, 0), &n_tensors);
    uint32_t sg_in_vec = fbs_vec(buf, sz, fbs_field(buf, sz, sg0, 1), &n_in);
    uint32_t sg_out_vec = fbs_vec(buf, sz, fbs_field(buf, sz, sg0, 2), &n_out);
    uint32_t op_vec = fbs_vec(buf, sz, fbs_field(buf, sz, sg0, 3), &n_ops);
    if (n_tensors == 0 || n_ops == 0) return -1;

    uint32_t* head = (uint32_t*)calloc((size_t)n_tensors + 1, sizeof(uint32_t));
    int* out_pos_of_tid = (int*)malloc((size_t)n_tensors * sizeof(int));
    int* vis = (int*)calloc(n_tensors, sizeof(int));
    int* queue = (int*)malloc((size_t)n_tensors * sizeof(int));
    int* qdepth = (int*)malloc((size_t)n_tensors * sizeof(int));
    if (!head || !out_pos_of_tid || !vis || !queue || !qdepth) {
        free(head); free(out_pos_of_tid); free(vis); free(queue); free(qdepth);
        return -1;
    }
    for (uint32_t t = 0; t < n_tensors; t++) out_pos_of_tid[t] = -1;
    for (int j = 0; j < n_states; j++) {
        int oi = out_idxs[j];
        if ((uint32_t)oi < n_out) {
            int32_t tid = rd_i32(buf, sg_out_vec + (uint32_t)oi * 4U);
            if (tid >= 0 && (uint32_t)tid < n_tensors) out_pos_of_tid[tid] = j;
        }
    }

    for (uint32_t op = 0; op < n_ops; op++) {
        uint32_t os = op_vec + op * 4U, ot = os + rd_u32(buf, os), noi = 0;
        uint32_t oiv = fbs_vec(buf, sz, fbs_field(buf, sz, ot, 1), &noi);
        for (uint32_t k = 0; k < noi; k++) {
            int32_t tid = rd_i32(buf, oiv + k * 4U);
            if (tid >= 0 && (uint32_t)tid < n_tensors) head[tid + 1]++;
        }
    }
    for (uint32_t t = 0; t < n_tensors; t++) head[t + 1] += head[t];
    uint32_t total_edges = head[n_tensors];
    uint32_t* edges = (uint32_t*)malloc((size_t)(total_edges ? total_edges : 1) * sizeof(uint32_t));
    uint32_t* cur_pos = (uint32_t*)malloc((size_t)n_tensors * sizeof(uint32_t));
    if (!edges || !cur_pos) {
        free(edges); free(cur_pos); free(head); free(out_pos_of_tid); free(vis); free(queue); free(qdepth);
        return -1;
    }
    memcpy(cur_pos, head, (size_t)n_tensors * sizeof(uint32_t));
    for (uint32_t op = 0; op < n_ops; op++) {
        uint32_t os = op_vec + op * 4U, ot = os + rd_u32(buf, os), noi = 0;
        uint32_t oiv = fbs_vec(buf, sz, fbs_field(buf, sz, ot, 1), &noi);
        for (uint32_t k = 0; k < noi; k++) {
            int32_t tid = rd_i32(buf, oiv + k * 4U);
            if (tid >= 0 && (uint32_t)tid < n_tensors) edges[cur_pos[tid]++] = op;
        }
    }

    int* cands = (int*)malloc((size_t)n_states * (size_t)n_states * sizeof(int));
    int* cdepths = (int*)malloc((size_t)n_states * (size_t)n_states * sizeof(int));
    int* cand_cnt = (int*)calloc((size_t)n_states, sizeof(int));
    int* used_out = (int*)calloc((size_t)n_states, sizeof(int));
    if (!cands || !cdepths || !cand_cnt || !used_out) {
        free(cands); free(cdepths); free(cand_cnt); free(used_out);
        free(edges); free(cur_pos); free(head); free(out_pos_of_tid); free(vis); free(queue); free(qdepth);
        return -1;
    }

    for (int i = 0; i < n_states; i++) {
        int ii = in_idxs[i];
        if ((uint32_t)ii >= n_in) continue;
        int32_t in_tid = rd_i32(buf, sg_in_vec + (uint32_t)ii * 4U);
        if (in_tid < 0 || (uint32_t)in_tid >= n_tensors) continue;

        const TfLiteTensor* ti = TfLiteInterpreterGetInputTensor(interp, ii);
        TfLiteType ttype = TfLiteTensorType(ti);
        size_t tbytes = TfLiteTensorByteSize(ti);

        int in_tag = -1, epoch = i + 1;
        vis[in_tid] = epoch;
        int qh = 0, qt = 0;
        queue[qt] = in_tid; qdepth[qt++] = 0;

        while (qh < qt) {
            int tid = queue[qh], depth = qdepth[qh++];
            if (depth >= 16) continue;
            for (uint32_t e = head[tid]; e < head[tid + 1]; e++) {
                uint32_t op = edges[e], ot = (op_vec + op * 4U) + rd_u32(buf, op_vec + op * 4U), noo = 0;
                uint32_t oov = fbs_vec(buf, sz, fbs_field(buf, sz, ot, 2), &noo);
                for (uint32_t k = 0; k < noo; k++) {
                    int32_t otid = rd_i32(buf, oov + k * 4U);
                    if (otid < 0 || (uint32_t)otid >= n_tensors || vis[otid] == epoch) continue;
                    vis[otid] = epoch;
                    if (in_tag < 0 && depth < 5) {
                        int tg = extract_conf_tag(fbs_tensor_name(buf, sz, t_vec, n_tensors, otid));
                        if (tg >= 0) in_tag = tg;
                    }
                    int opos = out_pos_of_tid[otid];
                    if (opos >= 0) {
                        const TfLiteTensor* to = TfLiteInterpreterGetOutputTensor(interp, out_idxs[opos]);
                        if (TfLiteTensorType(to) == ttype && TfLiteTensorByteSize(to) == tbytes) {
                            int idx = i * n_states + cand_cnt[i];
                            cands[idx] = opos; cdepths[idx] = depth + 1;
                            cand_cnt[i]++;
                        }
                    } else {
                        queue[qt] = otid; qdepth[qt++] = depth + 1;
                    }
                }
            }
        }

        if (in_tag >= 0 && cand_cnt[i] > 1) {
            int filtered = 0;
            for (int c = 0; c < cand_cnt[i]; c++) {
                int opos = cands[i * n_states + c];
                const TfLiteTensor* to = TfLiteInterpreterGetOutputTensor(interp, out_idxs[opos]);
                if (extract_conf_tag(TfLiteTensorName(to)) == in_tag) {
                    cands[i * n_states + filtered] = opos;
                    cdepths[i * n_states + filtered] = cdepths[i * n_states + c];
                    filtered++;
                }
            }
            if (filtered > 0) cand_cnt[i] = filtered;
        }
        for (int a = 0; a < cand_cnt[i]; a++) {
            for (int b = a + 1; b < cand_cnt[i]; b++) {
                int ia = i * n_states + a, ib = i * n_states + b;
                if (cdepths[ib] < cdepths[ia] || (cdepths[ib] == cdepths[ia] && cands[ib] < cands[ia])) {
                    int tc = cands[ia], td = cdepths[ia];
                    cands[ia] = cands[ib]; cdepths[ia] = cdepths[ib];
                    cands[ib] = tc; cdepths[ib] = td;
                }
            }
        }
    }

    int err = 0;
    for (int i = 0; i < n_states; i++) out_match_pos[i] = -1;
    for (int step = 0; step < n_states; step++) {
        int best_i = -1, best_c = 1 << 30;
        for (int i = 0; i < n_states; i++) {
            if (out_match_pos[i] < 0 && cand_cnt[i] < best_c) { best_c = cand_cnt[i]; best_i = i; }
        }
        if (best_i < 0) break;
        int picked = -1;
        for (int c = 0; c < cand_cnt[best_i]; c++) {
            int p = cands[best_i * n_states + c];
            if (!used_out[p]) { picked = p; break; }
        }
        if (picked < 0) { err = -1; break; }
        out_match_pos[best_i] = picked;
        used_out[picked] = 1;
    }

    free(cands); free(cdepths); free(cand_cnt); free(used_out);
    free(edges); free(cur_pos); free(head); free(out_pos_of_tid); free(vis); free(queue); free(qdepth);
    return err;
}

/* ---- State Arena Wrapper ---- */
typedef struct { int in_idx, out_idx; size_t nbytes, arena_off; } state_pair_t;

typedef struct {
    tfl_blob_t blob;
    TfLiteInterpreter* interp;
    int in_main, in_domain, out_main, main_in_dim, main_out_dim, main_is_3d, chunk_t, domain_id;
    state_pair_t* pairs;
    int n_pairs;
    uint8_t* state_arena;
    size_t arena_bytes;
    float* pending;
    int pending_len, pending_cap;
} stateful_tfl_t;

static TfLiteInterpreter* create_interp(const TfLiteModel* m, int num_threads) {
    TfLiteInterpreterOptions* opt = TfLiteInterpreterOptionsCreate();
    if (!opt) return NULL;
    TfLiteInterpreterOptionsSetNumThreads(opt, num_threads);
    TfLiteInterpreterOptionsSetErrorReporter(opt, quiet_err_reporter, NULL);
    TfLiteInterpreter* interp = TfLiteInterpreterCreate(m, opt);
    TfLiteInterpreterOptionsDelete(opt);
    return interp;
}

static const char* trailing_dot_digits(const char* name) {
    const char* dot = strrchr(name, '.');
    if (!dot || dot[1] == '\0') return NULL;
    for (const char* p = dot + 1; *p; p++) if (!isdigit((unsigned char)*p)) return NULL;
    return dot;
}

static int bind_states(stateful_tfl_t* s, const int* in_idxs, int n_in, const int* out_idxs, int n_out) {
    if (n_in != n_out) return -1;
    s->n_pairs = n_in;
    if (n_in == 0) return 0;

    s->pairs = (state_pair_t*)calloc((size_t)n_in, sizeof(state_pair_t));
    int* match_pos = (int*)malloc((size_t)n_in * sizeof(int));
    if (!s->pairs || !match_pos) { free(match_pos); return -1; }

    bool dot_ok = true;
    for (int i = 0; i < n_in; i++) {
        const TfLiteTensor* ti = TfLiteInterpreterGetInputTensor(s->interp, in_idxs[i]);
        const char* in_name = TfLiteTensorName(ti);
        const char* suf = in_name ? trailing_dot_digits(in_name) : NULL;
        if (!suf || strstr(in_name, "Placeholder") != NULL) { dot_ok = false; break; }
        size_t slen = strlen(suf);
        int found = -1;
        for (int j = 0; j < n_out; j++) {
            const TfLiteTensor* to = TfLiteInterpreterGetOutputTensor(s->interp, out_idxs[j]);
            const char* oname = TfLiteTensorName(to);
            if (!oname) continue;
            size_t olen = strlen(oname);
            if (olen >= slen && strcmp(oname + olen - slen, suf) == 0 &&
                TfLiteTensorType(ti) == TfLiteTensorType(to) &&
                TfLiteTensorByteSize(ti) == TfLiteTensorByteSize(to)) {
                found = j; break;
            }
        }
        if (found < 0) { dot_ok = false; break; }
        match_pos[i] = found;
    }

    if (!dot_ok) {
        if (fbs_bfs_pair_states((const uint8_t*)s->blob.buf, s->blob.size, s->interp,
                                in_idxs, n_in, out_idxs, match_pos) != 0) {
            for (int i = 0; i < n_in; i++) match_pos[i] = i;
        }
    }

    size_t total = 0;
    for (int i = 0; i < n_in; i++) {
        int ii = in_idxs[i], oi = out_idxs[match_pos[i]];
        size_t nb = TfLiteTensorByteSize(TfLiteInterpreterGetInputTensor(s->interp, ii));
        total = (total + 63ULL) & ~63ULL;
        s->pairs[i] = (state_pair_t){ .in_idx = ii, .out_idx = oi, .nbytes = nb, .arena_off = total };
        total += nb;
    }
    free(match_pos);

    s->arena_bytes = total > 0 ? total : 64;
    if (posix_memalign((void**)&s->state_arena, 64, s->arena_bytes) != 0) return -1;
    memset(s->state_arena, 0, s->arena_bytes);
    return 0;
}

static int stateful_init(stateful_tfl_t* s, const char* path, uint8_t xor_key,
                         int chunk_t, int domain_id, int threads) {
    memset(s, 0, sizeof(*s));
    s->chunk_t = chunk_t > 0 ? chunk_t : 1;
    s->domain_id = domain_id;
    s->in_domain = -1;

    if (tfl_blob_load(&s->blob, path, xor_key) != 0) return -1;
    s->interp = create_interp(s->blob.model, threads);
    if (!s->interp) { tfl_blob_free(&s->blob); return -1; }

    int n_in = TfLiteInterpreterGetInputTensorCount(s->interp);
    int n_out = TfLiteInterpreterGetOutputTensorCount(s->interp);
    if (n_in < 1 || n_out < 1) return -1;

    s->in_main = 0; s->out_main = 0;
    const TfLiteTensor* t0 = TfLiteInterpreterGetInputTensor(s->interp, 0);
    int nd = TfLiteTensorNumDims(t0);
    s->main_is_3d = (nd == 3);
    s->main_in_dim = TfLiteTensorDim(t0, nd - 1);

    if (s->chunk_t != 1 && s->main_is_3d) {
        int dims[3] = { TfLiteTensorDim(t0, 0), s->chunk_t, s->main_in_dim };
        if (TfLiteInterpreterResizeInputTensor(s->interp, 0, dims, 3) != kTfLiteOk) return -1;
    }
    if (TfLiteInterpreterAllocateTensors(s->interp) != kTfLiteOk) return -1;

    const TfLiteTensor* to0 = TfLiteInterpreterGetOutputTensor(s->interp, 0);
    s->main_out_dim = TfLiteTensorDim(to0, TfLiteTensorNumDims(to0) - 1);

    int* st_in = (int*)malloc((size_t)n_in * sizeof(int));
    int* st_out = (int*)malloc((size_t)n_out * sizeof(int));
    int n_si = 0, n_so = 0;
    for (int i = 1; i < n_in; i++) {
        const char* nm = TfLiteTensorName(TfLiteInterpreterGetInputTensor(s->interp, i));
        if (nm && strcmp(nm, "domain_id") == 0) s->in_domain = i;
        else st_in[n_si++] = i;
    }
    for (int j = 1; j < n_out; j++) st_out[n_so++] = j;

    int rc = bind_states(s, st_in, n_si, st_out, n_so);
    free(st_in); free(st_out);
    return rc;
}

static void stateful_free(stateful_tfl_t* s) {
    if (s->interp) TfLiteInterpreterDelete(s->interp);
    tfl_blob_free(&s->blob);
    free(s->pairs); free(s->state_arena); free(s->pending);
    memset(s, 0, sizeof(*s));
}

static void stateful_reset(stateful_tfl_t* s) {
    if (s->state_arena) memset(s->state_arena, 0, s->arena_bytes);
    s->pending_len = 0;
}

static int stateful_run_chunk(stateful_tfl_t* s, const float* inp_chunk, float* out_chunk) {
    TfLiteTensor* t_in = TfLiteInterpreterGetInputTensor(s->interp, s->in_main);
    memcpy(TfLiteTensorData(t_in), inp_chunk, TfLiteTensorByteSize(t_in));

    if (s->in_domain >= 0) {
        TfLiteTensor* td = TfLiteInterpreterGetInputTensor(s->interp, s->in_domain);
        int32_t dval = (int32_t)s->domain_id;
        memcpy(TfLiteTensorData(td), &dval, sizeof(dval));
    }

    for (int i = 0; i < s->n_pairs; i++) {
        TfLiteTensor* ts = TfLiteInterpreterGetInputTensor(s->interp, s->pairs[i].in_idx);
        memcpy(TfLiteTensorData(ts), s->state_arena + s->pairs[i].arena_off, s->pairs[i].nbytes);
    }

    if (TfLiteInterpreterInvoke(s->interp) != kTfLiteOk) return -1;

    const TfLiteTensor* t_out = TfLiteInterpreterGetOutputTensor(s->interp, s->out_main);
    memcpy(out_chunk, TfLiteTensorData(t_out), TfLiteTensorByteSize(t_out));

    for (int i = 0; i < s->n_pairs; i++) {
        const TfLiteTensor* ts = TfLiteInterpreterGetOutputTensor(s->interp, s->pairs[i].out_idx);
        memcpy(s->state_arena + s->pairs[i].arena_off, TfLiteTensorData(ts), s->pairs[i].nbytes);
    }
    return 0;
}

static int stateful_step(stateful_tfl_t* s, const float* frames, int n_frames, float* out_frames) {
    if (n_frames <= 0) return 0;
    if (s->chunk_t == 1) {
        for (int t = 0; t < n_frames; t++) {
            if (stateful_run_chunk(s, frames + (size_t)t * s->main_in_dim,
                                   out_frames + (size_t)t * s->main_out_dim) != 0) return -1;
        }
        return n_frames;
    }
    int need = s->pending_len + n_frames;
    if (need > s->pending_cap) {
        int ncap = need < 256 ? 256 : need * 2;
        float* np = (float*)realloc(s->pending, (size_t)ncap * (size_t)s->main_in_dim * sizeof(float));
        if (!np) return -1;
        s->pending = np; s->pending_cap = ncap;
    }
    memcpy(s->pending + (size_t)s->pending_len * s->main_in_dim, frames,
           (size_t)n_frames * (size_t)s->main_in_dim * sizeof(float));
    s->pending_len += n_frames;

    int usable = (s->pending_len / s->chunk_t) * s->chunk_t;
    for (int t = 0; t < usable; t += s->chunk_t) {
        if (stateful_run_chunk(s, s->pending + (size_t)t * s->main_in_dim,
                               out_frames + (size_t)t * s->main_out_dim) != 0) return -1;
    }
    int rem = s->pending_len - usable;
    if (rem > 0 && usable > 0) {
        memmove(s->pending, s->pending + (size_t)usable * s->main_in_dim,
                (size_t)rem * (size_t)s->main_in_dim * sizeof(float));
    }
    s->pending_len = rem;
    return usable;
}

static int stateful_flush(stateful_tfl_t* s, float* out_frames) {
    if (s->pending_len <= 0) return 0;
    int orig = s->pending_len;
    int pad = (-orig) % s->chunk_t; if (pad < 0) pad += s->chunk_t;
    int total = orig + pad;
    if (total > s->pending_cap) {
        float* np = (float*)realloc(s->pending, (size_t)total * (size_t)s->main_in_dim * sizeof(float));
        if (!np) return -1;
        s->pending = np; s->pending_cap = total;
    }
    if (pad > 0) memset(s->pending + (size_t)orig * s->main_in_dim, 0, (size_t)pad * (size_t)s->main_in_dim * sizeof(float));
    float* tmp = (float*)malloc((size_t)total * (size_t)s->main_out_dim * sizeof(float));
    if (!tmp) return -1;
    for (int t = 0; t < total; t += s->chunk_t) {
        if (stateful_run_chunk(s, s->pending + (size_t)t * s->main_in_dim,
                               tmp + (size_t)t * s->main_out_dim) != 0) { free(tmp); return -1; }
    }
    memcpy(out_frames, tmp, (size_t)orig * (size_t)s->main_out_dim * sizeof(float));
    free(tmp);
    s->pending_len = 0;
    return orig;
}

/* ---- Stateless Decoder / Joint / Prior ---- */
typedef struct { tfl_blob_t blob; TfLiteInterpreter* interp; int in_curr, in_prev, out_vec; } stateless_dec_t;
typedef struct { tfl_blob_t blob; TfLiteInterpreter* interp; int in_enc, in_dec, out_prob; } stateless_joint_t;
typedef struct { tfl_blob_t blob; TfLiteInterpreter* interp; int in_dec, out_prob; } stateless_prior_t;

static int dec_load(stateless_dec_t* d, const char* path) {
    memset(d, 0, sizeof(*d));
    if (tfl_blob_load(&d->blob, path, 0) != 0) return -1;
    d->interp = create_interp(d->blob.model, 1);
    if (!d->interp || TfLiteInterpreterAllocateTensors(d->interp) != kTfLiteOk) return -1;
    d->in_curr = 0; d->in_prev = 1; d->out_vec = 0;
    int nin = TfLiteInterpreterGetInputTensorCount(d->interp);
    for (int i = 0; i < nin; i++) {
        const char* nm = TfLiteTensorName(TfLiteInterpreterGetInputTensor(d->interp, i));
        if (nm && strstr(nm, "input")) d->in_curr = i;
        else if (nm && strstr(nm, "prev")) d->in_prev = i;
    }
    int nout = TfLiteInterpreterGetOutputTensorCount(d->interp);
    for (int j = 0; j < nout; j++) {
        const TfLiteTensor* t = TfLiteInterpreterGetOutputTensor(d->interp, j);
        if (TfLiteTensorDim(t, TfLiteTensorNumDims(t) - 1) == 320) { d->out_vec = j; break; }
    }
    return 0;
}

static int joint_load(stateless_joint_t* j, const char* path) {
    memset(j, 0, sizeof(*j));
    if (tfl_blob_load(&j->blob, path, 0) != 0) return -1;
    j->interp = create_interp(j->blob.model, 1);
    if (!j->interp || TfLiteInterpreterAllocateTensors(j->interp) != kTfLiteOk) return -1;
    int nin = TfLiteInterpreterGetInputTensorCount(j->interp);
    for (int i = 0; i < nin; i++) {
        const TfLiteTensor* t = TfLiteInterpreterGetInputTensor(j->interp, i);
        int d = TfLiteTensorDim(t, TfLiteTensorNumDims(t) - 1);
        if (d == 384) j->in_enc = i; else if (d == 320) j->in_dec = i;
    }
    j->out_prob = 0;
    return 0;
}

static int prior_load(stateless_prior_t* p, const char* path) {
    memset(p, 0, sizeof(*p));
    if (tfl_blob_load(&p->blob, path, 0) != 0) return -1;
    p->interp = create_interp(p->blob.model, 1);
    if (!p->interp || TfLiteInterpreterAllocateTensors(p->interp) != kTfLiteOk) return -1;
    p->in_dec = 0; p->out_prob = 0;
    return 0;
}

typedef struct { char* word; int64_t id; } tfl_mm_word_t;
static int cmp_mm_word(const void* a, const void* b) {
    return strcmp(((const tfl_mm_word_t*)a)->word, ((const tfl_mm_word_t*)b)->word);
}

typedef struct {
    float score;
    int32_t tok;
    float c[128];
    float h[128];
    int len;
    char seq[4096];
} scd_hyp_t;

struct conch_engine {
    bool has_enhancer;
    stateful_tfl_t enhancer;
    float vc_prev_raw[512], vc_pending[512];
    bool vc_has_pending;

    bool has_ep;
    stateful_tfl_t ep;
    float ep_last_probs[4];

    bool has_speakerid;
    stateful_tfl_t speakerid;
    float spk_last_emb[256];
    bool has_spk_emb;

    bool has_langid;
    stateful_tfl_t langid;
    float lid_pending[512];
    bool lid_has_pending;
    float lid_probs[79];
    bool has_lid_probs;
    char* lid_names[79];

    bool has_diarize;
    stateful_tfl_t diar_spk;
    float diar_pending[512];
    bool diar_has_pending;
    float diar_emb[256];
    bool has_diar_emb;
    int diar_win_frames;

    bool has_scd;
    stateful_tfl_t scd_enc;
    tfl_blob_t scd_dec_blob, scd_jnt_blob;
    TfLiteInterpreter *scd_dec, *scd_jnt;
    float scd_mean[512], scd_inv_std[512];
    char* scd_syms[80];
    int scd_n_syms;
    scd_hyp_t scd_hyps[4];
    int scd_n_hyps;
    scd_hyp_t* scd_work; /* 24 entries: A[4], next_A[4], B[16] */

    bool has_mm;
    tfl_blob_t mm_ac_blob, mm_comb_blob;
    TfLiteInterpreter *mm_ac, *mm_comb;
    float mm_mean[40], mm_inv_std[40];
    tfl_mm_word_t* mm_vocab;
    int mm_n_words;
    float mm_ac_state[64];

    stateful_tfl_t enc1, casc;
    stateless_dec_t dec1, dec2;
    stateless_joint_t joint1, joint2;
    stateless_prior_t prior2;
    bool has_joint_aux;
    stateless_joint_t joint_aux;

    bool has_rescore;
    tfl_blob_t ac_blob, lm_blob;
    TfLiteInterpreter *ac_interp, *lm_interp;
    int ac_last_T, ac_last_K, ac_last_L;
};

static int build_path(char* dst, size_t cap, const char* base, const char* rel) {
    int n = snprintf(dst, cap, "%s/%s", base, rel);
    return (n > 0 && (size_t)n < cap) ? 0 : -1;
}

static bool file_exists(const char* p) {
    struct stat st;
    return stat(p, &st) == 0;
}

static int pb_varint(const uint8_t* b, size_t n, size_t* p, uint64_t* out) {
    uint64_t v = 0; int sh = 0;
    while (*p < n) {
        uint8_t c = b[(*p)++];
        v |= (uint64_t)(c & 0x7fU) << sh;
        if (!(c & 0x80U)) { *out = v; return 0; }
        sh += 7; if (sh >= 64) return -1;
    }
    return -1;
}

static int load_pb_stats_tfl(const char* path, int dim, float* mean, float* inv_std) {
    FILE* f = fopen(path, "rb"); if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long sz = ftell(f);
    if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return -1; }
    uint8_t* b = (uint8_t*)malloc((size_t)sz);
    if (!b || fread(b, 1, (size_t)sz, f) != (size_t)sz) { free(b); fclose(f); return -1; }
    fclose(f);

    size_t cap_b = (size_t)dim * 4 + 256;
    uint8_t *mb = (uint8_t*)malloc(cap_b), *sb = (uint8_t*)malloc(cap_b);
    if (!mb || !sb) { free(mb); free(sb); free(b); return -1; }
    size_t pos = 0, len = (size_t)sz, msz = 0, ssz = 0;
    while (pos < len) {
        uint64_t tag = 0; if (pb_varint(b, len, &pos, &tag) != 0) break;
        uint32_t fn = (uint32_t)(tag >> 3), wt = (uint32_t)(tag & 7U);
        if (wt == 0) { uint64_t d; pb_varint(b, len, &pos, &d); }
        else if (wt == 2) {
            uint64_t ln = 0; if (pb_varint(b, len, &pos, &ln) != 0 || pos + ln > len) break;
            if (fn == 1 && msz + ln <= cap_b) { memcpy(mb + msz, b + pos, (size_t)ln); msz += (size_t)ln; }
            else if (fn == 2 && ssz + ln <= cap_b) { memcpy(sb + ssz, b + pos, (size_t)ln); ssz += (size_t)ln; }
            pos += (size_t)ln;
        } else if (wt == 1) pos += 8;
        else if (wt == 5) pos += 4;
        else break;
    }
    int rc = -1;
    if (msz >= (size_t)dim * 4 && ssz >= (size_t)dim * 4) {
        float std[528]; memcpy(mean, mb, (size_t)dim * 4); memcpy(std, sb, (size_t)dim * 4);
        for (int i = 0; i < dim; i++) inv_std[i] = std[i] != 0.0f ? (1.0f / std[i]) : 1.0f;
        rc = 0;
    }
    free(mb); free(sb); free(b);
    return rc;
}

static void load_langid_map_tfl(const char* path, char* out_names[79]) {
    FILE* f = fopen(path, "rb"); if (!f) return;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return; }
    long sz = ftell(f);
    if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return; }
    uint8_t* b = (uint8_t*)malloc((size_t)sz);
    if (!b || fread(b, 1, (size_t)sz, f) != (size_t)sz) { free(b); fclose(f); return; }
    fclose(f);
    size_t pos = 0, len = (size_t)sz;
    while (pos < len) {
        uint64_t tag = 0; if (pb_varint(b, len, &pos, &tag) != 0) break;
        uint32_t fn = (uint32_t)(tag >> 3), wt = (uint32_t)(tag & 7U);
        if (wt == 0) { uint64_t d; pb_varint(b, len, &pos, &d); }
        else if (wt == 2) {
            uint64_t ln = 0; if (pb_varint(b, len, &pos, &ln) != 0 || pos + ln > len) break;
            if (fn == 2) {
                size_t sp = pos, send = pos + (size_t)ln;
                char code[64] = ""; int idx = -1;
                while (sp < send) {
                    uint64_t stag = 0; if (pb_varint(b, send, &sp, &stag) != 0) break;
                    uint32_t sfn = (uint32_t)(stag >> 3), swt = (uint32_t)(stag & 7U);
                    if (swt == 0) { uint64_t sv = 0; pb_varint(b, send, &sp, &sv); if (sfn == 2) idx = (int)sv; }
                    else if (swt == 2) {
                        uint64_t sl = 0; if (pb_varint(b, send, &sp, &sl) != 0 || sp + sl > send) break;
                        if (sfn == 1) { size_t c = sl < 63 ? (size_t)sl : 63; memcpy(code, b + sp, c); code[c] = '\0'; }
                        sp += (size_t)sl;
                    } else if (swt == 1) sp += 8; else if (swt == 5) sp += 4; else break;
                }
                if (idx >= 0 && idx < 79 && code[0]) { free(out_names[idx]); out_names[idx] = strdup(code); }
            }
            pos += (size_t)ln;
        } else if (wt == 1) pos += 8; else if (wt == 5) pos += 4; else break;
    }
    free(b);
}

static int load_mm_vocab_tfl(const char* path, tfl_mm_word_t** out_v, int* out_n) {
    FILE* f = fopen(path, "rb"); if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long sz = ftell(f);
    if (sz < 24 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return -1; }
    uint8_t* d = (uint8_t*)malloc((size_t)sz);
    if (!d || fread(d, 1, (size_t)sz, f) != (size_t)sz) { free(d); fclose(f); return -1; }
    fclose(f);
    int32_t magic = 0; memcpy(&magic, d, 4);
    if (magic != 2125658996) { free(d); return -1; }
    int32_t sl0 = 0; memcpy(&sl0, d + 4, 4);
    size_t off = (size_t)(8 + sl0);
    if (off + 16 > (size_t)sz) { free(d); return -1; }
    int64_t nsyms = 0; memcpy(&nsyms, d + off + 8, 8); off += 16;
    tfl_mm_word_t* arr = (tfl_mm_word_t*)calloc((size_t)nsyms, sizeof(tfl_mm_word_t));
    if (!arr) { free(d); return -1; }
    for (int64_t i = 0; i < nsyms && off + 12 <= (size_t)sz; i++) {
        int32_t sl = 0; memcpy(&sl, d + off, 4); off += 4;
        arr[i].word = (char*)malloc((size_t)sl + 1);
        memcpy(arr[i].word, d + off, (size_t)sl); arr[i].word[sl] = '\0';
        off += (size_t)sl;
        memcpy(&arr[i].id, d + off, 8); off += 8;
    }
    free(d);
    qsort(arr, (size_t)nsyms, sizeof(tfl_mm_word_t), cmp_mm_word);
    *out_v = arr; *out_n = (int)nsyms;
    return 0;
}

conch_engine_t* conch_engine_create(const conch_engine_opts_t* opts) {
    conch_engine_t* e = (conch_engine_t*)calloc(1, sizeof(*e));
    if (!e) return NULL;

    char root_dir[1024], e2e_dir[1024], p[1280];
    snprintf(e2e_dir, sizeof(e2e_dir), "%s/endtoendmodel", opts->model_dir);
    if (file_exists(e2e_dir)) {
        snprintf(root_dir, sizeof(root_dir), "%s", opts->model_dir);
    } else {
        snprintf(e2e_dir, sizeof(e2e_dir), "%s", opts->model_dir);
        snprintf(root_dir, sizeof(root_dir), "%s/..", opts->model_dir);
    }

    int th = opts->enc_threads > 0 ? opts->enc_threads : 1;
    int c1 = opts->enc1_chunk_t > 0 ? opts->enc1_chunk_t : 1;
    int c2 = opts->casc_chunk_t > 0 ? opts->casc_chunk_t : c1;

    if (build_path(p, sizeof(p), e2e_dir, "large-encoder.tflite") != 0 ||
        stateful_init(&e->enc1, p, 0, c1, opts->domain_id, th) != 0) goto fail;
    if (build_path(p, sizeof(p), e2e_dir, "large-cascaded_encoder.tflite") != 0 ||
        stateful_init(&e->casc, p, 0, c2, 0, th) != 0) goto fail;
    if (build_path(p, sizeof(p), e2e_dir, "large-decoder.tflite") != 0 || dec_load(&e->dec1, p) != 0) goto fail;
    if (build_path(p, sizeof(p), e2e_dir, "large-joint_posterior.tflite") != 0 || joint_load(&e->joint1, p) != 0) goto fail;
    if (build_path(p, sizeof(p), e2e_dir, "large-decoder_1.tflite") != 0 || dec_load(&e->dec2, p) != 0) goto fail;
    if (build_path(p, sizeof(p), e2e_dir, "large-joint_posterior_1.tflite") != 0 || joint_load(&e->joint2, p) != 0) goto fail;
    if (build_path(p, sizeof(p), e2e_dir, "large-joint_prior_1.tflite") != 0 || prior_load(&e->prior2, p) != 0) goto fail;

    if (opts->use_enhancer) {
        build_path(p, sizeof(p), root_dir, "enhancer/VOICE_CLEANER_20230925_VOICE_CLEANER.tflite");
        if (file_exists(p)) {
            if (stateful_init(&e->enhancer, p, 0, 1, 0, 1) != 0) goto fail;
            e->enhancer.chunk_t = 2;
            e->has_enhancer = true;
        }
    }
    if (opts->use_ep) {
        build_path(p, sizeof(p), root_dir, "acousticmodel/SODA_LARGE_DICTATION_EP_UNIFIED_FRONTEND.endpointer_portable_lstm_model");
        if (file_exists(p)) {
            if (stateful_init(&e->ep, p, 0x1AU, 1, 0, 1) != 0) goto fail;
            e->has_ep = true;
        }
    }
    if (opts->use_speakerid) {
        build_path(p, sizeof(p), root_dir, "voice_match/SODA_speakerid.tflite");
        if (file_exists(p)) {
            if (stateful_init(&e->speakerid, p, 0, 1, 0, 1) != 0) goto fail;
            e->has_speakerid = true;
        }
    }
    if (opts->use_langid) {
        build_path(p, sizeof(p), root_dir, "langid/ONDEVICE_langid.tflite");
        if (file_exists(p) && stateful_init(&e->langid, p, 0, 1, 0, 1) == 0) {
            e->langid.chunk_t = 2;
            e->has_langid = true;
            build_path(p, sizeof(p), root_dir, "langid/application_params_langid_stream_multiclass_ONDEVICE");
            load_langid_map_tfl(p, e->lid_names);
        }
    }
    if (opts->use_diarize) {
        build_path(p, sizeof(p), root_dir, "voice_match/DIARIZATION_speakerid.tflite");
        if (file_exists(p) && stateful_init(&e->diar_spk, p, 0, 1, 0, 1) == 0) {
            e->diar_spk.chunk_t = 2;
            e->has_diarize = true;
        }
    }
    if (opts->use_scd) {
        build_path(p, sizeof(p), root_dir, "diarization/SODA_SPEAKER_TURN.scd.encoder");
        if (file_exists(p) && stateful_init(&e->scd_enc, p, 0, 1, 0, 1) == 0) {
            e->scd_enc.chunk_t = 3;
            build_path(p, sizeof(p), root_dir, "diarization/SODA_SPEAKER_TURN.scd.decoder");
            if (tfl_blob_load(&e->scd_dec_blob, p, 0) == 0) {
                e->scd_dec = create_interp(e->scd_dec_blob.model, 1);
                if (e->scd_dec) TfLiteInterpreterAllocateTensors(e->scd_dec);
            }
            build_path(p, sizeof(p), root_dir, "diarization/SODA_SPEAKER_TURN.scd.joint_model");
            if (tfl_blob_load(&e->scd_jnt_blob, p, 0) == 0) {
                e->scd_jnt = create_interp(e->scd_jnt_blob.model, 1);
                if (e->scd_jnt) TfLiteInterpreterAllocateTensors(e->scd_jnt);
            }
            build_path(p, sizeof(p), root_dir, "diarization/SODA_SPEAKER_TURN.scd.mean_stddev");
            load_pb_stats_tfl(p, 512, e->scd_mean, e->scd_inv_std);
            build_path(p, sizeof(p), root_dir, "diarization/SODA_SPEAKER_TURN.scd.syms");
            FILE* sf = fopen(p, "r");
            if (sf) {
                char ln[256];
                while (fgets(ln, sizeof(ln), sf)) {
                    char* tb = strchr(ln, '\t');
                    if (!tb) continue;
                    *tb = '\0';
                    int id = atoi(tb + 1);
                    if (id >= 0 && id < 80) {
                        e->scd_syms[id] = strdup(ln);
                        if (id + 1 > e->scd_n_syms) e->scd_n_syms = id + 1;
                    }
                }
                fclose(sf);
            }
            e->scd_work = (scd_hyp_t*)calloc(24, sizeof(scd_hyp_t));
            e->has_scd = (e->scd_dec && e->scd_jnt && e->scd_n_syms > 0 && e->scd_work != NULL);
        }
    }
    if (opts->use_magic_mic) {
        build_path(p, sizeof(p), root_dir, "magic_mic/SODA_V2_acoustic_model.int8.tflite");
        if (file_exists(p) && tfl_blob_load(&e->mm_ac_blob, p, 0x1AU) == 0) {
            e->mm_ac = create_interp(e->mm_ac_blob.model, 1);
            if (e->mm_ac) TfLiteInterpreterAllocateTensors(e->mm_ac);
            build_path(p, sizeof(p), root_dir, "magic_mic/SODA_V2_model.int8.tflite");
            if (tfl_blob_load(&e->mm_comb_blob, p, 0x1AU) == 0) {
                e->mm_comb = create_interp(e->mm_comb_blob.model, 1);
                if (e->mm_comb) TfLiteInterpreterAllocateTensors(e->mm_comb);
            }
            build_path(p, sizeof(p), root_dir, "magic_mic/SODA_V2_acoustic_meanstddev_vector");
            load_pb_stats_tfl(p, 40, e->mm_mean, e->mm_inv_std);
            build_path(p, sizeof(p), root_dir, "magic_mic/SODA_V2_vocabulary.syms");
            load_mm_vocab_tfl(p, &e->mm_vocab, &e->mm_n_words);
            e->has_mm = (e->mm_ac && e->mm_comb && e->mm_n_words > 0);
        }
    }
    if (opts->use_joint_aux) {
        build_path(p, sizeof(p), e2e_dir, "large-joint_aux.tflite");
        if (file_exists(p) && joint_load(&e->joint_aux, p) == 0) e->has_joint_aux = true;
    }
    if (opts->use_rescore) {
        build_path(p, sizeof(p), e2e_dir, "large-rank_candidates_acoustic.tflite");
        if (file_exists(p) && tfl_blob_load(&e->ac_blob, p, 0) == 0) {
            e->ac_interp = create_interp(e->ac_blob.model, 1);
            e->has_rescore = (e->ac_interp != NULL);
        }
        build_path(p, sizeof(p), e2e_dir, "large-rank_candidates.tflite");
        if (file_exists(p) && tfl_blob_load(&e->lm_blob, p, 0) == 0) {
            e->lm_interp = create_interp(e->lm_blob.model, 1);
            if (!e->lm_interp || TfLiteInterpreterAllocateTensors(e->lm_interp) != kTfLiteOk) {
                if (e->lm_interp) TfLiteInterpreterDelete(e->lm_interp);
                e->lm_interp = NULL;
            }
        }
    }

    conch_engine_reset(e);
    return e;
fail:
    conch_engine_destroy(e);
    return NULL;
}

void conch_engine_destroy(conch_engine_t* e) {
    if (!e) return;
    if (e->has_enhancer) stateful_free(&e->enhancer);
    if (e->has_ep) stateful_free(&e->ep);
    if (e->has_speakerid) stateful_free(&e->speakerid);
    if (e->has_langid) stateful_free(&e->langid);
    for (int i = 0; i < 79; i++) free(e->lid_names[i]);
    if (e->has_diarize) stateful_free(&e->diar_spk);
    stateful_free(&e->scd_enc);
    if (e->scd_dec) TfLiteInterpreterDelete(e->scd_dec);
    tfl_blob_free(&e->scd_dec_blob);
    if (e->scd_jnt) TfLiteInterpreterDelete(e->scd_jnt);
    tfl_blob_free(&e->scd_jnt_blob);
    for (int i = 0; i < 80; i++) free(e->scd_syms[i]);
    if (e->has_scd) free(e->scd_work);
    if (e->mm_ac) TfLiteInterpreterDelete(e->mm_ac);
    tfl_blob_free(&e->mm_ac_blob);
    if (e->mm_comb) TfLiteInterpreterDelete(e->mm_comb);
    tfl_blob_free(&e->mm_comb_blob);
    for (int i = 0; i < e->mm_n_words; i++) free(e->mm_vocab[i].word);
    free(e->mm_vocab);
    stateful_free(&e->enc1);
    stateful_free(&e->casc);
    if (e->dec1.interp) TfLiteInterpreterDelete(e->dec1.interp);
    tfl_blob_free(&e->dec1.blob);
    if (e->joint1.interp) TfLiteInterpreterDelete(e->joint1.interp);
    tfl_blob_free(&e->joint1.blob);
    if (e->dec2.interp) TfLiteInterpreterDelete(e->dec2.interp);
    tfl_blob_free(&e->dec2.blob);
    if (e->joint2.interp) TfLiteInterpreterDelete(e->joint2.interp);
    tfl_blob_free(&e->joint2.blob);
    if (e->prior2.interp) TfLiteInterpreterDelete(e->prior2.interp);
    tfl_blob_free(&e->prior2.blob);
    if (e->has_joint_aux) {
        if (e->joint_aux.interp) TfLiteInterpreterDelete(e->joint_aux.interp);
        tfl_blob_free(&e->joint_aux.blob);
    }
    if (e->ac_interp) TfLiteInterpreterDelete(e->ac_interp);
    tfl_blob_free(&e->ac_blob);
    if (e->lm_interp) TfLiteInterpreterDelete(e->lm_interp);
    tfl_blob_free(&e->lm_blob);
    free(e);
}

void conch_engine_reset(conch_engine_t* e) {
    if (e->has_enhancer) {
        stateful_reset(&e->enhancer);
        memset(e->vc_prev_raw, 0, sizeof(e->vc_prev_raw));
        e->vc_has_pending = false;
    }
    if (e->has_ep) {
        stateful_reset(&e->ep);
        e->ep_last_probs[0] = 0.0f; e->ep_last_probs[1] = 1.0f;
        e->ep_last_probs[2] = 0.0f; e->ep_last_probs[3] = 0.0f;
    }
    if (e->has_speakerid) {
        stateful_reset(&e->speakerid);
        memset(e->spk_last_emb, 0, sizeof(e->spk_last_emb));
        e->has_spk_emb = false;
    }
    if (e->has_langid) {
        stateful_reset(&e->langid);
        e->lid_has_pending = false; e->has_lid_probs = false;
        memset(e->lid_probs, 0, sizeof(e->lid_probs));
    }
    if (e->has_diarize) {
        stateful_reset(&e->diar_spk);
        e->diar_has_pending = false; e->has_diar_emb = false; e->diar_win_frames = 0;
        memset(e->diar_emb, 0, sizeof(e->diar_emb));
    }
    if (e->has_scd) {
        stateful_reset(&e->scd_enc);
        memset(e->scd_hyps, 0, sizeof(e->scd_hyps));
        e->scd_hyps[0].tok = 1;
        e->scd_n_hyps = 1;
    }
    if (e->has_mm) {
        if (e->mm_ac) {
            TfLiteInterpreterDelete(e->mm_ac);
            e->mm_ac = create_interp(e->mm_ac_blob.model, 1);
            if (e->mm_ac) TfLiteInterpreterAllocateTensors(e->mm_ac);
        }
        memset(e->mm_ac_state, 0, sizeof(e->mm_ac_state));
    }
    stateful_reset(&e->enc1);
    stateful_reset(&e->casc);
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

    TfLiteTensor* tin = TfLiteInterpreterGetInputTensor(e->enhancer.interp, e->enhancer.in_main);
    memcpy(TfLiteTensorData(tin), blk, sizeof(blk));
    for (int i = 0; i < e->enhancer.n_pairs; i++) {
        TfLiteTensor* ts = TfLiteInterpreterGetInputTensor(e->enhancer.interp, e->enhancer.pairs[i].in_idx);
        memcpy(TfLiteTensorData(ts), e->enhancer.state_arena + e->enhancer.pairs[i].arena_off,
               e->enhancer.pairs[i].nbytes);
    }
    if (TfLiteInterpreterInvoke(e->enhancer.interp) != kTfLiteOk) return -1;

    const TfLiteTensor* tout = TfLiteInterpreterGetOutputTensor(e->enhancer.interp, e->enhancer.out_main);
    memcpy(out_pair, TfLiteTensorData(tout), 2 * 512 * sizeof(float));
    for (int i = 0; i < e->enhancer.n_pairs; i++) {
        const TfLiteTensor* ts = TfLiteInterpreterGetOutputTensor(e->enhancer.interp, e->enhancer.pairs[i].out_idx);
        memcpy(e->enhancer.state_arena + e->enhancer.pairs[i].arena_off, TfLiteTensorData(ts),
               e->enhancer.pairs[i].nbytes);
    }
    return 0;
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
        if (stateful_run_chunk(&e->speakerid, raw512 + (size_t)f * 512, e->spk_last_emb) != 0) return -1;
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
        if (!e->lid_has_pending) { memcpy(e->lid_pending, cur, 512 * sizeof(float)); e->lid_has_pending = true; }
        else {
            memcpy(blk, e->lid_pending, 512 * sizeof(float)); memcpy(blk + 512, cur, 512 * sizeof(float));
            e->lid_has_pending = false;
            if (stateful_run_chunk(&e->langid, blk, e->lid_probs) != 0) return -1;
            e->has_lid_probs = true;
        }
    }
    if (out_probs79 && e->has_lid_probs) memcpy(out_probs79, e->lid_probs, sizeof(e->lid_probs));
    return e->has_lid_probs ? 1 : 0;
}
int conch_engine_langid_flush(conch_engine_t* e, float out_probs79[79]) {
    if (!e->has_langid) return 0;
    if (e->lid_has_pending) {
        float blk[2 * 512]; memcpy(blk, e->lid_pending, 512 * sizeof(float)); memcpy(blk + 512, e->lid_pending, 512 * sizeof(float));
        e->lid_has_pending = false;
        if (stateful_run_chunk(&e->langid, blk, e->lid_probs) != 0) return -1;
        e->has_lid_probs = true;
    }
    if (out_probs79 && e->has_lid_probs) memcpy(out_probs79, e->lid_probs, sizeof(e->lid_probs));
    return e->has_lid_probs ? 1 : 0;
}
const char* conch_engine_langid_name(const conch_engine_t* e, int id) {
    return (e && id >= 0 && id < 79 && e->lid_names[id]) ? e->lid_names[id] : "unknown";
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
        if (!e->diar_has_pending) { memcpy(e->diar_pending, cur, 512 * sizeof(float)); e->diar_has_pending = true; }
        else {
            memcpy(blk, e->diar_pending, 512 * sizeof(float)); memcpy(blk + 512, cur, 512 * sizeof(float));
            e->diar_has_pending = false;
            if (stateful_run_chunk(&e->diar_spk, blk, e->diar_emb) != 0) return -1;
            e->has_diar_emb = true; e->diar_win_frames += 2;
            if (e->diar_win_frames >= 40) { if (snap_cb) snap_cb(snap_ctx, e->diar_emb); e->diar_win_frames = 0; }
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

static int tfl_scd_decode(conch_engine_t* e, const float* ef_seq, int n_frames) {
    int j_enc = 0, j_dec = 1;
    const TfLiteTensor* jt0 = TfLiteInterpreterGetInputTensor(e->scd_jnt, 0);
    if (TfLiteTensorDim(jt0, TfLiteTensorNumDims(jt0) - 1) != 256) { j_enc = 1; j_dec = 0; }

    scd_hyp_t* A = e->scd_work;
    scd_hyp_t* next_A = e->scd_work + 4;
    scd_hyp_t* B = e->scd_work + 8;

    for (int f = 0; f < n_frames; f++) {
        const float* ef = ef_seq + (size_t)f * 256;
        int nA = e->scd_n_hyps;
        memcpy(A, e->scd_hyps, (size_t)nA * sizeof(scd_hyp_t));
        int nB = 0;
        float best_b = -1e30f;

        for (int s = 0; s < 4 && nA > 0; s++) {
            qsort(A, (size_t)nA, sizeof(scd_hyp_t), cmp_scd_desc);
            int32_t tok[4] = {0};
            float c_in[4 * 128] = {0}, h_in[4 * 128] = {0};
            for (int i = 0; i < nA; i++) {
                tok[i] = A[i].tok;
                memcpy(c_in + i * 128, A[i].c, 128 * sizeof(float));
                memcpy(h_in + i * 128, A[i].h, 128 * sizeof(float));
            }
            memcpy(TfLiteTensorData(TfLiteInterpreterGetInputTensor(e->scd_dec, 0)), tok, sizeof(tok));
            memcpy(TfLiteTensorData(TfLiteInterpreterGetInputTensor(e->scd_dec, 1)), c_in, sizeof(c_in));
            memcpy(TfLiteTensorData(TfLiteInterpreterGetInputTensor(e->scd_dec, 2)), h_in, sizeof(h_in));
            if (TfLiteInterpreterInvoke(e->scd_dec) != kTfLiteOk) return -1;

            const float* nc = (const float*)TfLiteTensorData(TfLiteInterpreterGetOutputTensor(e->scd_dec, 1));
            const float* nh = (const float*)TfLiteTensorData(TfLiteInterpreterGetOutputTensor(e->scd_dec, 2));
            memcpy(TfLiteTensorData(TfLiteInterpreterGetInputTensor(e->scd_jnt, j_enc)), ef, 256 * sizeof(float));
            memcpy(TfLiteTensorData(TfLiteInterpreterGetInputTensor(e->scd_jnt, j_dec)), nh, 4 * 128 * sizeof(float));
            if (TfLiteInterpreterInvoke(e->scd_jnt) != kTfLiteOk) return -1;

            const float* all_logits = (const float*)TfLiteTensorData(TfLiteInterpreterGetOutputTensor(e->scd_jnt, 0));
            float best_a = A[0].score, cutoff = fmaxf(best_a, best_b) - 5.0f;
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
                scd_hyp_t bh = A[i]; bh.score = bsc;
                scd_upsert(B, &nB, 16, &bh);

                float nb_cut = fmaxf(best_a, best_b) - 5.0f;
                for (int k = 1; k < e->scd_n_syms; k++) {
                    float nsc = A[i].score + (row[k] - lse);
                    if (nsc < nb_cut) continue;
                    const char* pc = e->scd_syms[k];
                    if (strcmp(pc, "<space>") == 0) pc = " ";
                    size_t pl = strlen(pc);
                    scd_hyp_t nhyp = A[i];
                    nhyp.score = nsc; nhyp.tok = k;
                    memcpy(nhyp.c, nc + i * 128, 128 * sizeof(float));
                    memcpy(nhyp.h, nh + i * 128, 128 * sizeof(float));
                    if ((size_t)nhyp.len + pl + 1 < sizeof(nhyp.seq)) {
                        memcpy(nhyp.seq + nhyp.len, pc, pl);
                        nhyp.len += (int)pl; nhyp.seq[nhyp.len] = '\0';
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
    for (int f = 0; f < n_frames; f++) for (int i = 0; i < 512; i++) norm[(size_t)f * 512 + i] = (raw512[(size_t)f * 512 + i] - e->scd_mean[i]) * e->scd_inv_std[i];
    int n_ef = stateful_step(&e->scd_enc, norm, n_frames, ef);
    int rc = (n_ef < 0) ? -1 : tfl_scd_decode(e, ef, n_ef);
    free(norm); free(ef); return rc;
}

int conch_engine_scd_flush(conch_engine_t* e, char* out_text, int cap) {
    if (!e->has_scd) { if (out_text && cap > 0) out_text[0] = '\0'; return 0; }
    float ef[8 * 256]; int n_ef = stateful_flush(&e->scd_enc, ef);
    if (n_ef < 0 || (n_ef > 0 && tfl_scd_decode(e, ef, n_ef) != 0)) return -1;
    if (out_text && cap > 0) {
        const char* src = e->scd_hyps[0].seq;
        int s = 0, end = e->scd_hyps[0].len;
        while (s < end && src[s] == ' ') s++;
        while (end > s && src[end - 1] == ' ') end--;
        int ln = end - s; if (ln >= cap) ln = cap - 1;
        memcpy(out_text, src + s, (size_t)ln); out_text[ln] = '\0';
    }
    return 0;
}

bool conch_engine_has_magic_mic(const conch_engine_t* e) { return e->has_mm; }
int conch_engine_mm_stats(const conch_engine_t* e, float out_mean[40], float out_inv_std[40]) {
    if (!e->has_mm) return -1;
    memcpy(out_mean, e->mm_mean, sizeof(e->mm_mean)); memcpy(out_inv_std, e->mm_inv_std, sizeof(e->mm_inv_std));
    return 0;
}
int conch_engine_mm_step(conch_engine_t* e, const float* mel40, int n_frames) {
    if (!e->has_mm || n_frames <= 0) return 0;
    for (int f = 0; f < n_frames; f++) {
        memcpy(TfLiteTensorData(TfLiteInterpreterGetInputTensor(e->mm_ac, 0)), mel40 + (size_t)f * 40, 40 * sizeof(float));
        if (TfLiteInterpreterInvoke(e->mm_ac) != kTfLiteOk) return -1;
        memcpy(e->mm_ac_state, TfLiteTensorData(TfLiteInterpreterGetOutputTensor(e->mm_ac, 0)), 64 * sizeof(float));
    }
    return 0;
}
int conch_engine_mm_predict(conch_engine_t* e, const char* text, float* out_ac_pred, float* out_comb_pred) {
    *out_ac_pred = 0.0f; *out_comb_pred = 0.0f;
    if (!e->has_mm) return -1;
    int64_t ids[64]; int n_ids = 0;
    const char* p = text ? text : "";
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
        if (!*p) break;
        const char* st = p; while (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') p++;
        const char* en = p;
        while (st < en && (*st == '.' || *st == ',' || *st == '?' || *st == '!')) st++;
        while (en > st && (en[-1] == '.' || en[-1] == ',' || en[-1] == '?' || en[-1] == '!')) en--;
        if (en > st) {
            char wb[128]; int ln = (int)(en - st); if (ln >= 127) ln = 127;
            for (int i = 0; i < ln; i++) wb[i] = (st[i] >= 'A' && st[i] <= 'Z') ? (char)(st[i] + 32) : st[i];
            wb[ln] = '\0';
            tfl_mm_word_t key = { .word = wb, .id = 0 };
            tfl_mm_word_t* hit = (tfl_mm_word_t*)bsearch(&key, e->mm_vocab, (size_t)e->mm_n_words, sizeof(tfl_mm_word_t), cmp_mm_word);
            if (n_ids < 64) ids[n_ids++] = hit ? hit->id : 0;
        }
    }
    int64_t tok[10] = {0}; int take = n_ids > 10 ? 10 : n_ids;
    for (int i = 0; i < take; i++) tok[10 - take + i] = ids[n_ids - take + i];
    int ac_i = 0, tk_i = 1;
    if (TfLiteTensorType(TfLiteInterpreterGetInputTensor(e->mm_comb, 0)) != kTfLiteFloat32) { ac_i = 1; tk_i = 0; }
    memcpy(TfLiteTensorData(TfLiteInterpreterGetInputTensor(e->mm_comb, ac_i)), e->mm_ac_state, 64 * sizeof(float));
    memcpy(TfLiteTensorData(TfLiteInterpreterGetInputTensor(e->mm_comb, tk_i)), tok, sizeof(tok));
    if (TfLiteInterpreterInvoke(e->mm_comb) != kTfLiteOk) return -1;
    *out_ac_pred = *(const float*)TfLiteTensorData(TfLiteInterpreterGetOutputTensor(e->mm_comb, 0));
    *out_comb_pred = *(const float*)TfLiteTensorData(TfLiteInterpreterGetOutputTensor(e->mm_comb, 1));
    return 0;
}

int conch_engine_ep_step(conch_engine_t* e, const float* norm512, int n_frames, float out_probs4[4]) {
    if (!e->has_ep || n_frames <= 0) { if (out_probs4) memcpy(out_probs4, e->ep_last_probs, 16); return 0; }
    float inp[528]; memset(inp + 512, 0, 16 * sizeof(float));
    for (int f = 0; f < n_frames; f++) {
        memcpy(inp, norm512 + (size_t)f * 512, 512 * sizeof(float));
        float out4[4];
        if (stateful_run_chunk(&e->ep, inp, out4) != 0) return -1;
        for (int k = 0; k < 4; k++) e->ep_last_probs[k] = expf(out4[k]);
    }
    if (out_probs4) memcpy(out_probs4, e->ep_last_probs, 16);
    return 0;
}

int conch_engine_enc1_step(conch_engine_t* e, const float* feat1024, int n_frames, float* out_384) {
    return stateful_step(&e->enc1, feat1024, n_frames, out_384);
}
int conch_engine_enc1_flush(conch_engine_t* e, float* out_384) { return stateful_flush(&e->enc1, out_384); }
int conch_engine_casc_step(conch_engine_t* e, const float* enc384, int n_frames, float* out_384) {
    return stateful_step(&e->casc, enc384, n_frames, out_384);
}
int conch_engine_casc_flush(conch_engine_t* e, float* out_384) { return stateful_flush(&e->casc, out_384); }

static int run_dec(const stateless_dec_t* d, int32_t curr, int32_t prev, float* out_dec320) {
    memcpy(TfLiteTensorData(TfLiteInterpreterGetInputTensor(d->interp, d->in_curr)), &curr, sizeof(int32_t));
    memcpy(TfLiteTensorData(TfLiteInterpreterGetInputTensor(d->interp, d->in_prev)), &prev, sizeof(int32_t));
    if (TfLiteInterpreterInvoke(d->interp) != kTfLiteOk) return -1;
    memcpy(out_dec320, TfLiteTensorData(TfLiteInterpreterGetOutputTensor(d->interp, d->out_vec)), 320 * sizeof(float));
    return 0;
}

static int run_joint(const stateless_joint_t* j, const float* enc384, const float* dec320, float* out_probs, int n_out) {
    memcpy(TfLiteTensorData(TfLiteInterpreterGetInputTensor(j->interp, j->in_enc)), enc384, 384 * sizeof(float));
    memcpy(TfLiteTensorData(TfLiteInterpreterGetInputTensor(j->interp, j->in_dec)), dec320, 320 * sizeof(float));
    if (TfLiteInterpreterInvoke(j->interp) != kTfLiteOk) return -1;
    memcpy(out_probs, TfLiteTensorData(TfLiteInterpreterGetOutputTensor(j->interp, j->out_prob)), (size_t)n_out * sizeof(float));
    return 0;
}

bool conch_engine_joint_returns_log(const conch_engine_t* e) { (void)e; return false; }
int conch_engine_dec1(void* ctx, int32_t curr, int32_t prev, float* out_dec320) {
    return run_dec(&((conch_engine_t*)ctx)->dec1, curr, prev, out_dec320);
}
int conch_engine_joint1(void* ctx, const float* enc384, const float* dec320, float* out_probs4096) {
    return run_joint(&((conch_engine_t*)ctx)->joint1, enc384, dec320, out_probs4096, 4096);
}
int conch_engine_joint1_batch(void* ctx, const float* enc384, const float* const* dec_vecs, int n_batch, float* out_probs_flat) {
    for (int i = 0; i < n_batch; i++) {
        if (conch_engine_joint1(ctx, enc384, dec_vecs[i], out_probs_flat + (size_t)i * 4096) != 0) return -1;
    }
    return 0;
}
int conch_engine_dec2(void* ctx, int32_t curr, int32_t prev, float* out_dec320) {
    return run_dec(&((conch_engine_t*)ctx)->dec2, curr, prev, out_dec320);
}
int conch_engine_joint2(void* ctx, const float* enc384, const float* dec320, float* out_probs4096) {
    return run_joint(&((conch_engine_t*)ctx)->joint2, enc384, dec320, out_probs4096, 4096);
}
int conch_engine_joint2_batch(void* ctx, const float* enc384, const float* const* dec_vecs, int n_batch, float* out_probs_flat) {
    for (int i = 0; i < n_batch; i++) {
        if (conch_engine_joint2(ctx, enc384, dec_vecs[i], out_probs_flat + (size_t)i * 4096) != 0) return -1;
    }
    return 0;
}
int conch_engine_prior2(void* ctx, const float* dec320, float* out_prior4095) {
    const stateless_prior_t* p = &((conch_engine_t*)ctx)->prior2;
    memcpy(TfLiteTensorData(TfLiteInterpreterGetInputTensor(p->interp, p->in_dec)), dec320, 320 * sizeof(float));
    if (TfLiteInterpreterInvoke(p->interp) != kTfLiteOk) return -1;
    memcpy(out_prior4095, TfLiteTensorData(TfLiteInterpreterGetOutputTensor(p->interp, p->out_prob)), 4095 * sizeof(float));
    return 0;
}
int conch_engine_joint_aux(conch_engine_t* e, const float* enc384, int32_t curr, int32_t prev, float out4[4]) {
    if (!e->has_joint_aux) return -1;
    float dv[320];
    if (run_dec(&e->dec1, curr, prev, dv) != 0) return -1;
    return run_joint(&e->joint_aux, enc384, dv, out4, 4);
}
int conch_engine_rescore(conch_engine_t* e, const float* casc_seq, int T,
                         const int32_t* const* cands, const int* cand_lens, int K,
                         float* out_ac_scores, float* out_lm_scores) {
    for (int i = 0; i < K; i++) { out_ac_scores[i] = 0.0f; out_lm_scores[i] = 0.0f; }
    if (!e->has_rescore || K <= 0) return 0;

    if (e->ac_interp && T > 0) {
        int L = 1;
        for (int i = 0; i < K; i++) { int l = cand_lens[i] + 1; if (l > L) L = l; }
        if (e->ac_last_T != T || e->ac_last_K != K || e->ac_last_L != L) {
            int d0[3] = {1, T, 384}, d1[2] = {1, T}, d2[3] = {1, K, L};
            if (TfLiteInterpreterResizeInputTensor(e->ac_interp, 0, d0, 3) != kTfLiteOk ||
                TfLiteInterpreterResizeInputTensor(e->ac_interp, 1, d1, 2) != kTfLiteOk ||
                TfLiteInterpreterResizeInputTensor(e->ac_interp, 2, d2, 3) != kTfLiteOk ||
                TfLiteInterpreterResizeInputTensor(e->ac_interp, 3, d2, 3) != kTfLiteOk ||
                TfLiteInterpreterAllocateTensors(e->ac_interp) != kTfLiteOk) return -1;
            e->ac_last_T = T; e->ac_last_K = K; e->ac_last_L = L;
        }
        memcpy(TfLiteTensorData(TfLiteInterpreterGetInputTensor(e->ac_interp, 0)), casc_seq, (size_t)T * 384 * sizeof(float));
        memset(TfLiteTensorData(TfLiteInterpreterGetInputTensor(e->ac_interp, 1)), 0, (size_t)T);
        int32_t* clbl = (int32_t*)TfLiteTensorData(TfLiteInterpreterGetInputTensor(e->ac_interp, 2));
        uint8_t* cpad = (uint8_t*)TfLiteTensorData(TfLiteInterpreterGetInputTensor(e->ac_interp, 3));
        memset(clbl, 0, (size_t)K * (size_t)L * sizeof(int32_t));
        memset(cpad, 1, (size_t)K * (size_t)L);
        for (int i = 0; i < K; i++) {
            int cl = cand_lens[i];
            if (cl > 0) memcpy(&clbl[i * L], cands[i], (size_t)cl * sizeof(int32_t));
            clbl[i * L + cl] = CONCH_VOCAB_EOS_ID;
            memset(&cpad[i * L], 0, (size_t)(cl + 1));
        }
        if (TfLiteInterpreterInvoke(e->ac_interp) == kTfLiteOk) {
            const float* conf = (const float*)TfLiteTensorData(TfLiteInterpreterGetOutputTensor(e->ac_interp, 0));
            for (int i = 0; i < K; i++) {
                float sum = 0.0f;
                for (int l = 0; l <= cand_lens[i]; l++) sum += logf(fmaxf(conf[i * L + l], 1e-6f));
                out_ac_scores[i] = sum;
            }
        }
    }

    if (e->lm_interp) {
        int k_eval = K > 8 ? 8 : K;
        int nin = TfLiteInterpreterGetInputTensorCount(e->lm_interp);
        for (int idx = 0; idx < nin; idx++) {
            TfLiteTensor* tin = TfLiteInterpreterGetInputTensor(e->lm_interp, idx);
            if (TfLiteTensorType(tin) == kTfLiteBool) {
                uint8_t* pad = (uint8_t*)TfLiteTensorData(tin);
                memset(pad, 1, 8 * 32);
                for (int i = 0; i < k_eval; i++) { int n = cand_lens[i] > 32 ? 32 : cand_lens[i]; if (n > 0) memset(&pad[i * 32], 0, (size_t)n); }
            } else {
                int32_t* lbl = (int32_t*)TfLiteTensorData(tin);
                memset(lbl, 0, 8 * 32 * sizeof(int32_t));
                for (int i = 0; i < k_eval; i++) { int n = cand_lens[i] > 32 ? 32 : cand_lens[i]; if (n > 0) memcpy(&lbl[i * 32], cands[i], (size_t)n * sizeof(int32_t)); }
            }
        }
        if (TfLiteInterpreterInvoke(e->lm_interp) == kTfLiteOk) {
            int nout = TfLiteInterpreterGetOutputTensorCount(e->lm_interp);
            for (int o = 0; o < nout; o++) {
                const TfLiteTensor* to = TfLiteInterpreterGetOutputTensor(e->lm_interp, o);
                if (TfLiteTensorType(to) == kTfLiteFloat32) {
                    const float* f = (const float*)TfLiteTensorData(to);
                    for (int i = 0; i < k_eval; i++) { float s = 0.0f; for (int j = 0; j < 32; j++) s += f[i * 32 + j]; out_lm_scores[i] = s; }
                    break;
                }
            }
        }
    }
    return 0;
}
