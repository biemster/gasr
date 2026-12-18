#include "beam.h"
#include "vocab.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define POOL_INIT_CAP   8192
#define INTERN_INIT_SZ  32768
#define NEG_INF_SCORE   (-1e30f)

static inline uint64_t hash_pair(int32_t parent, int32_t tok) {
    uint64_t x = ((uint64_t)(uint32_t)parent << 32) | (uint32_t)tok;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static void intern_clear(conch_beam_t* b) {
    memset(b->intern_ht, 0xff, (size_t)(b->intern_mask + 1) * sizeof(int32_t));
}

static int32_t intern_seq_f(conch_beam_t* b, int32_t parent, int32_t tok, int32_t frame) {
    uint32_t mask = (uint32_t)b->intern_mask;
    uint32_t idx = (uint32_t)hash_pair(parent, tok) & mask;
    while (b->intern_ht[idx] >= 0) {
        int32_t nid = b->intern_ht[idx];
        if (b->nodes[nid].parent == parent && b->nodes[nid].tok == tok) {
            return nid;
        }
        idx = (idx + 1U) & mask;
    }
    if (b->node_count >= b->node_cap) {
        int new_cap = b->node_cap * 2;
        beam_node_t* nn = (beam_node_t*)realloc(b->nodes, (size_t)new_cap * sizeof(beam_node_t));
        if (!nn) return -1;
        b->nodes = nn;
        b->node_cap = new_cap;
        if (new_cap * 2 > (b->intern_mask + 1)) {
            int new_ht_sz = (b->intern_mask + 1) * 2;
            int32_t* nht = (int32_t*)malloc((size_t)new_ht_sz * sizeof(int32_t));
            if (!nht) return -1;
            free(b->intern_ht);
            b->intern_ht = nht;
            b->intern_mask = new_ht_sz - 1;
            intern_clear(b);
            for (int i = 1; i < b->node_count; i++) {
                uint32_t slot = (uint32_t)hash_pair(b->nodes[i].parent, b->nodes[i].tok) & (uint32_t)b->intern_mask;
                while (b->intern_ht[slot] >= 0) slot = (slot + 1U) & (uint32_t)b->intern_mask;
                b->intern_ht[slot] = i;
            }
            return intern_seq_f(b, parent, tok, frame);
        }
    }
    int32_t nid = b->node_count++;
    b->nodes[nid].parent = parent;
    b->nodes[nid].tok = tok;
    b->nodes[nid].len = (parent >= 0) ? (b->nodes[parent].len + 1) : 0;
    b->nodes[nid].frame = frame;
    b->intern_ht[idx] = nid;
    return nid;
}

static int compact_pool(conch_beam_t* b) {
    if (b->node_count < 4096) return 0;

    int32_t* tmp_seqs[CONCH_BEAM_MAX_K];
    int32_t* tmp_frms[CONCH_BEAM_MAX_K];
    int tmp_lens[CONCH_BEAM_MAX_K];
    for (int i = 0; i < b->n_hyps; i++) {
        int len = b->nodes[b->hyps[i].node_id].len;
        tmp_lens[i] = len;
        tmp_seqs[i] = len > 0 ? (int32_t*)malloc((size_t)len * sizeof(int32_t)) : NULL;
        tmp_frms[i] = len > 0 ? (int32_t*)malloc((size_t)len * sizeof(int32_t)) : NULL;
        if (len > 0 && (!tmp_seqs[i] || !tmp_frms[i])) {
            free(tmp_seqs[i]); free(tmp_frms[i]);
            for (int j = 0; j < i; j++) { free(tmp_seqs[j]); free(tmp_frms[j]); }
            return -1;
        }
        int32_t cur = b->hyps[i].node_id;
        for (int p = len - 1; p >= 0; p--) {
            tmp_seqs[i][p] = b->nodes[cur].tok;
            tmp_frms[i][p] = b->nodes[cur].frame;
            cur = b->nodes[cur].parent;
        }
    }

    b->node_count = 1;
    b->nodes[0] = (beam_node_t){ .parent = -1, .tok = 0, .len = 0, .frame = -1 };
    intern_clear(b);

    for (int i = 0; i < b->n_hyps; i++) {
        int32_t nid = 0;
        for (int p = 0; p < tmp_lens[i]; p++) {
            nid = intern_seq_f(b, nid, tmp_seqs[i][p], tmp_frms[i][p]);
            if (nid < 0) nid = 0;
        }
        b->hyps[i].node_id = nid;
        free(tmp_seqs[i]);
        free(tmp_frms[i]);
    }
    return 0;
}

int conch_beam_init(conch_beam_t* b,
                    int beam_size,
                    float beam_width,
                    int max_sym,
                    float prior_weight,
                    void* eng_ctx,
                    conch_dec_fn dec_fn,
                    conch_prior_fn prior_fn,
                    conch_joint_fn joint_fn) {
    memset(b, 0, sizeof(*b));
    b->beam_size = beam_size > CONCH_BEAM_MAX_K ? CONCH_BEAM_MAX_K : beam_size;
    b->beam_width = beam_width;
    b->max_sym = max_sym;
    b->prior_weight = prior_weight;
    b->eng_ctx = eng_ctx;
    b->dec_fn = dec_fn;
    b->prior_fn = prior_fn;
    b->joint_fn = joint_fn;

    b->node_cap = POOL_INIT_CAP;
    b->nodes = (beam_node_t*)malloc((size_t)b->node_cap * sizeof(beam_node_t));
    b->intern_mask = INTERN_INIT_SZ - 1;
    b->intern_ht = (int32_t*)malloc(INTERN_INIT_SZ * sizeof(int32_t));
    if (!b->nodes || !b->intern_ht) {
        conch_beam_free(b);
        return -1;
    }

    b->probs_batch = (float*)malloc((size_t)(CONCH_BEAM_MAX_K * 4) * CONCH_VOCAB_N * sizeof(float));
    if (!b->nodes || !b->intern_ht || !b->probs_batch) {
        conch_beam_free(b);
        return -1;
    }

    if (prior_weight > 0.0f && prior_fn != NULL) {
        b->prior_slab = (float*)malloc((size_t)CONCH_PRED_SLOTS * CONCH_PRIOR_N * sizeof(float));
        if (!b->prior_slab) {
            conch_beam_free(b);
            return -1;
        }
        for (int i = 0; i < CONCH_PRED_SLOTS; i++) {
            b->cache[i].log_prior = b->prior_slab + (size_t)i * CONCH_PRIOR_N;
        }
    }

    conch_beam_reset(b);
    return 0;
}

void conch_beam_free(conch_beam_t* b) {
    free(b->nodes);
    free(b->intern_ht);
    free(b->probs_batch);
    free(b->prior_slab);
    memset(b, 0, sizeof(*b));
}

void conch_beam_reset(conch_beam_t* b) {
    b->node_count = 1;
    b->nodes[0] = (beam_node_t){ .parent = -1, .tok = 0, .len = 0, .frame = -1 };
    b->frame_idx = 0;
    intern_clear(b);
    b->n_hyps = 1;
    b->hyps[0] = (beam_hyp_t){
        .node_id = 0,
        .score = 0.0f,
        .curr_tok = CONCH_VOCAB_BOS_ID,
        .prev_tok = CONCH_VOCAB_BOS_ID
    };
}

static const pred_cache_slot_t* get_pred(conch_beam_t* b, int32_t curr, int32_t prev) {
    uint64_t key = ((uint64_t)(uint32_t)curr << 32) | (uint32_t)prev;
    uint32_t set = (uint32_t)hash_pair(curr, prev) & (CONCH_PRED_SETS - 1U);
    int base = (int)(set * CONCH_PRED_WAYS);

    for (int w = 0; w < CONCH_PRED_WAYS; w++) {
        pred_cache_slot_t* s = &b->cache[base + w];
        if (s->valid && s->key == key) {
            s->stamp = ++b->cache_clock;
            return s;
        }
    }

    int vic = 0;
    if (b->cache[base].valid) {
        if (!b->cache[base + 1].valid || b->cache[base + 1].stamp < b->cache[base].stamp) vic = 1;
    }
    pred_cache_slot_t* dst = &b->cache[base + vic];
    if (b->dec_fn(b->eng_ctx, curr, prev, dst->dec_vec) != 0) return NULL;

    dst->min_pr = 0.0f;
    if (b->prior_slab && b->prior_fn) {
        float raw_pr[CONCH_PRIOR_N];
        if (b->prior_fn(b->eng_ctx, dst->dec_vec, raw_pr) != 0) return NULL;
        float mn = 0.0f;
        for (int i = 0; i < CONCH_PRIOR_N; i++) {
            float lp = logf(fmaxf(raw_pr[i], 1e-30f));
            dst->log_prior[i] = lp;
            if (lp < mn) mn = lp;
        }
        dst->min_pr = mn;
    }

    dst->key = key;
    dst->stamp = ++b->cache_clock;
    dst->valid = 1;
    return dst;
}

static int cmp_hyp_desc(const void* a, const void* b) {
    float sa = ((const beam_hyp_t*)a)->score;
    float sb = ((const beam_hyp_t*)b)->score;
    return (sb > sa) - (sb < sa);
}

static void upsert_hyp(beam_hyp_t* arr, int* cnt, int cap, const beam_hyp_t* item) {
    for (int i = 0; i < *cnt; i++) {
        if (arr[i].node_id == item->node_id) {
            if (item->score > arr[i].score) arr[i] = *item;
            return;
        }
    }
    if (*cnt < cap) {
        arr[(*cnt)++] = *item;
        return;
    }
    int min_i = 0;
    for (int i = 1; i < *cnt; i++) {
        if (arr[i].score < arr[min_i].score) min_i = i;
    }
    if (item->score > arr[min_i].score) arr[min_i] = *item;
}

typedef struct {
    int32_t tok;
    float score;
} tok_cand_t;

void conch_beam_set_log_joint(conch_beam_t* b, bool is_log) {
    b->joint_is_log = is_log;
}

void conch_beam_set_joint_batch(conch_beam_t* b, conch_joint_batch_fn fn) {
    b->joint_batch_fn = fn;
}

int conch_beam_step_frames(conch_beam_t* b, const float* enc_frames, int n_frames) {
    enum { MAX_B = 64, MAX_A = CONCH_BEAM_MAX_K * 4 };
    beam_hyp_t A[MAX_A], next_A[MAX_A], B[MAX_B];
    const int K = b->beam_size;
    const float pw = b->prior_weight;

    for (int t = 0; t < n_frames; t++) {
        const float* ef = enc_frames + (size_t)t * CONCH_ENC_DIM;
        int nA = b->n_hyps;
        memcpy(A, b->hyps, (size_t)nA * sizeof(beam_hyp_t));
        int nB = 0;
        float best_b = NEG_INF_SCORE;

        for (int sym = 0; sym < b->max_sym && nA > 0; sym++) {
            qsort(A, (size_t)nA, sizeof(beam_hyp_t), cmp_hyp_desc);
            int limitA = nA > (K * 2) ? (K * 2) : nA;
            float best_a = A[0].score;
            float cutoff = fmaxf(best_a, best_b) - b->beam_width;
            int nNextA = 0;

            const pred_cache_slot_t* preds[MAX_A];
            const float* dec_ptrs[MAX_A];
            int eval_idx[MAX_A];
            int n_eval = 0;
            for (int i = 0; i < limitA; i++) {
                if (A[i].score < cutoff) break;
                const pred_cache_slot_t* pred = get_pred(b, A[i].curr_tok, A[i].prev_tok);
                if (!pred) return -1;
                preds[n_eval] = pred;
                dec_ptrs[n_eval] = pred->dec_vec;
                eval_idx[n_eval] = i;
                n_eval++;
            }
            if (n_eval == 0) break;

            if (b->joint_batch_fn) {
                if (b->joint_batch_fn(b->eng_ctx, ef, dec_ptrs, n_eval, b->probs_batch) != 0) return -1;
            } else {
                for (int ei = 0; ei < n_eval; ei++) {
                    if (b->joint_fn(b->eng_ctx, ef, dec_ptrs[ei],
                                    b->probs_batch + (size_t)ei * CONCH_VOCAB_N) != 0) return -1;
                }
            }

            for (int ei = 0; ei < n_eval; ei++) {
                const beam_hyp_t h = A[eval_idx[ei]];
                const pred_cache_slot_t* pred = preds[ei];
                const float* probs = b->probs_batch + (size_t)ei * CONCH_VOCAB_N;

                const bool is_log = b->joint_is_log;
                float lp0 = is_log ? probs[0] : logf(fmaxf(probs[0], 1e-30f));
                float bsc = h.score + lp0;
                if (bsc > best_b) best_b = bsc;
                beam_hyp_t bh = { .node_id = h.node_id, .score = bsc, .curr_tok = h.curr_tok, .prev_tok = h.prev_tok };
                upsert_hyp(B, &nB, MAX_B, &bh);

                float nb_cutoff = fmaxf(best_a, best_b) - b->beam_width;
                float p0_lin = is_log ? expf(lp0) : probs[0];
                float rem_prob = fmaxf(1.0f - p0_lin, 2e-7f);
                if (h.score + logf(rem_prob) - pw * pred->min_pr < nb_cutoff) {
                    continue;
                }

                tok_cand_t topk[CONCH_BEAM_MAX_K];
                int n_top = 0;
                int min_pos = 0;
                float min_sc = NEG_INF_SCORE;

                if (is_log) {
                    float min_lp = nb_cutoff - h.score + pw * pred->min_pr;
                    const float* lpr = pred->log_prior;
                    for (int k = 1; k < CONCH_VOCAB_N; k++) {
                        float lpk = probs[k];
                        if (lpk < min_lp) continue;
                        float nsc = h.score + lpk - (pw != 0.0f ? pw * lpr[k - 1] : 0.0f);
                        if (nsc < nb_cutoff) continue;
                        if (n_top < K) {
                            topk[n_top++] = (tok_cand_t){ .tok = k, .score = nsc };
                            if (n_top == K) {
                                min_pos = 0;
                                for (int j = 1; j < K; j++) if (topk[j].score < topk[min_pos].score) min_pos = j;
                                min_sc = topk[min_pos].score;
                            }
                        } else if (nsc > min_sc) {
                            topk[min_pos] = (tok_cand_t){ .tok = k, .score = nsc };
                            min_pos = 0;
                            for (int j = 1; j < K; j++) if (topk[j].score < topk[min_pos].score) min_pos = j;
                            min_sc = topk[min_pos].score;
                        }
                    }
                } else if (pw == 0.0f) {
                    float p_floor = expf(nb_cutoff - h.score);
                    float min_p = p_floor;
                    for (int k = 1; k < CONCH_VOCAB_N; k++) {
                        float pk = probs[k];
                        if (pk < min_p) continue;
                        if (n_top < K) {
                            topk[n_top++] = (tok_cand_t){ .tok = k, .score = pk };
                            if (n_top == K) {
                                min_pos = 0;
                                for (int j = 1; j < K; j++) if (topk[j].score < topk[min_pos].score) min_pos = j;
                                min_p = topk[min_pos].score;
                            }
                        } else {
                            topk[min_pos] = (tok_cand_t){ .tok = k, .score = pk };
                            min_pos = 0;
                            for (int j = 1; j < K; j++) if (topk[j].score < topk[min_pos].score) min_pos = j;
                            min_p = topk[min_pos].score;
                        }
                    }
                    for (int j = 0; j < n_top; j++) {
                        topk[j].score = h.score + logf(fmaxf(topk[j].score, 1e-30f));
                    }
                } else {
                    float p_floor = expf(nb_cutoff - h.score + pw * pred->min_pr);
                    const float* lpr = pred->log_prior;
                    for (int k = 1; k < CONCH_VOCAB_N; k++) {
                        float pk = probs[k];
                        if (pk < p_floor) continue;
                        float nsc = h.score + logf(fmaxf(pk, 1e-30f)) - pw * lpr[k - 1];
                        if (nsc < nb_cutoff) continue;
                        if (n_top < K) {
                            topk[n_top++] = (tok_cand_t){ .tok = k, .score = nsc };
                            if (n_top == K) {
                                min_pos = 0;
                                for (int j = 1; j < K; j++) if (topk[j].score < topk[min_pos].score) min_pos = j;
                                min_sc = topk[min_pos].score;
                            }
                        } else if (nsc > min_sc) {
                            topk[min_pos] = (tok_cand_t){ .tok = k, .score = nsc };
                            min_pos = 0;
                            for (int j = 1; j < K; j++) if (topk[j].score < topk[min_pos].score) min_pos = j;
                            min_sc = topk[min_pos].score;
                        }
                    }
                }

                for (int j = 0; j < n_top; j++) {
                    if (topk[j].score < nb_cutoff) continue;
                    int32_t nnid = intern_seq_f(b, h.node_id, topk[j].tok, b->frame_idx);
                    if (nnid < 0) return -1;
                    beam_hyp_t nh = {
                        .node_id = nnid,
                        .score = topk[j].score,
                        .curr_tok = topk[j].tok,
                        .prev_tok = h.curr_tok
                    };
                    upsert_hyp(next_A, &nNextA, MAX_A, &nh);
                }
            }

            nA = nNextA;
            if (nA > 0) memcpy(A, next_A, (size_t)nA * sizeof(beam_hyp_t));
        }

        if (nB > 0) {
            qsort(B, (size_t)nB, sizeof(beam_hyp_t), cmp_hyp_desc);
            float keep_thr = best_b - b->beam_width;
            int kept = 0;
            for (int i = 0; i < nB && kept < K; i++) {
                if (B[i].score < keep_thr) break;
                b->hyps[kept++] = B[i];
            }
            if (kept > 0) b->n_hyps = kept;
        }
        if (compact_pool(b) != 0) return -1;
        b->frame_idx++;
    }
    return 0;
}

int conch_beam_node_len(const conch_beam_t* b, int hyp_idx) {
    if (!b || hyp_idx < 0 || hyp_idx >= b->n_hyps) return 0;
    return b->nodes[b->hyps[hyp_idx].node_id].len;
}

int conch_beam_get_tokens_timed(const conch_beam_t* b, int hyp_idx,
                                int32_t* out_ids, int32_t* out_frames, int max_ids) {
    if (!b || hyp_idx < 0 || hyp_idx >= b->n_hyps) return 0;
    int32_t nid = b->hyps[hyp_idx].node_id;
    int len = b->nodes[nid].len;
    if (len > max_ids) len = max_ids;
    int skip = b->nodes[nid].len - len;
    int32_t cur = nid;
    while (skip-- > 0) cur = b->nodes[cur].parent;
    for (int p = len - 1; p >= 0; p--) {
        if (out_ids) out_ids[p] = b->nodes[cur].tok;
        if (out_frames) out_frames[p] = b->nodes[cur].frame;
        cur = b->nodes[cur].parent;
    }
    return len;
}

int conch_beam_get_tokens(const conch_beam_t* b, int hyp_idx, int32_t* out_ids, int max_ids) {
    return conch_beam_get_tokens_timed(b, hyp_idx, out_ids, NULL, max_ids);
}

int conch_beam_save(const conch_beam_t* b, conch_beam_snap_t* snap) {
    if (!b || !snap) return -1;
    if (snap->node_cap < b->node_count) {
        beam_node_t* nn = (beam_node_t*)realloc(snap->nodes, (size_t)b->node_cap * sizeof(beam_node_t));
        if (!nn) return -1;
        snap->nodes = nn;
        snap->node_cap = b->node_cap;
    }
    int ht_sz = b->intern_mask + 1;
    if (snap->intern_cap < ht_sz) {
        int32_t* nht = (int32_t*)realloc(snap->intern_ht, (size_t)ht_sz * sizeof(int32_t));
        if (!nht) return -1;
        snap->intern_ht = nht;
        snap->intern_cap = ht_sz;
    }
    memcpy(snap->nodes, b->nodes, (size_t)b->node_count * sizeof(beam_node_t));
    memcpy(snap->intern_ht, b->intern_ht, (size_t)ht_sz * sizeof(int32_t));
    snap->node_count = b->node_count;
    snap->intern_mask = b->intern_mask;
    memcpy(snap->hyps, b->hyps, sizeof(snap->hyps));
    snap->n_hyps = b->n_hyps;
    snap->frame_idx = b->frame_idx;
    return 0;
}

int conch_beam_restore(conch_beam_t* b, const conch_beam_snap_t* snap) {
    if (!b || !snap || !snap->nodes) return -1;
    if (b->node_cap < snap->node_count) {
        beam_node_t* nn = (beam_node_t*)realloc(b->nodes, (size_t)snap->node_cap * sizeof(beam_node_t));
        if (!nn) return -1;
        b->nodes = nn;
        b->node_cap = snap->node_cap;
    }
    memcpy(b->nodes, snap->nodes, (size_t)snap->node_count * sizeof(beam_node_t));
    b->node_count = snap->node_count;
    memcpy(b->hyps, snap->hyps, sizeof(b->hyps));
    b->n_hyps = snap->n_hyps;
    b->frame_idx = snap->frame_idx;
    if (b->intern_mask == snap->intern_mask) {
        memcpy(b->intern_ht, snap->intern_ht, (size_t)(b->intern_mask + 1) * sizeof(int32_t));
    } else {
        intern_clear(b);
        for (int i = 1; i < b->node_count; i++) {
            uint32_t slot = (uint32_t)hash_pair(b->nodes[i].parent, b->nodes[i].tok) & (uint32_t)b->intern_mask;
            while (b->intern_ht[slot] >= 0) slot = (slot + 1U) & (uint32_t)b->intern_mask;
            b->intern_ht[slot] = i;
        }
    }
    return 0;
}

void conch_beam_snap_free(conch_beam_snap_t* snap) {
    if (!snap) return;
    free(snap->nodes);
    free(snap->intern_ht);
    memset(snap, 0, sizeof(*snap));
}

void conch_beam_best_state(const conch_beam_t* b, int32_t* out_curr, int32_t* out_prev) {
    if (b->n_hyps <= 0) {
        *out_curr = CONCH_VOCAB_BOS_ID;
        *out_prev = CONCH_VOCAB_BOS_ID;
        return;
    }
    *out_curr = b->hyps[0].curr_tok;
    *out_prev = b->hyps[0].prev_tok;
}
