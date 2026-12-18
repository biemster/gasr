#ifndef CONCH_BEAM_H
#define CONCH_BEAM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define CONCH_BEAM_MAX_K     16
#define CONCH_VOCAB_N        4096
#define CONCH_PRIOR_N        4095
#define CONCH_ENC_DIM        384
#define CONCH_DEC_DIM        320
#define CONCH_PRED_SETS      512
#define CONCH_PRED_WAYS      2
#define CONCH_PRED_SLOTS     (CONCH_PRED_SETS * CONCH_PRED_WAYS)

/* Callback signatures implemented by engine_tflite.c (or Phase 2 engine_conch.c) */
typedef int (*conch_dec_fn)(void* ctx, int32_t curr, int32_t prev, float* out_dec320);
typedef int (*conch_prior_fn)(void* ctx, const float* dec320, float* out_prior4095);
typedef int (*conch_joint_fn)(void* ctx, const float* enc384, const float* dec320, float* out_probs4096);
typedef int (*conch_joint_batch_fn)(void* ctx, const float* enc384,
                                    const float* const* dec_vecs, int n_batch,
                                    float* out_probs_flat);

typedef struct {
    int32_t parent;
    int32_t tok;
    int32_t len;
    int32_t frame;
} beam_node_t;

typedef struct {
    int32_t node_id;
    float score;
    int32_t curr_tok;
    int32_t prev_tok;
} beam_hyp_t;

typedef struct {
    uint64_t key;
    uint32_t stamp;
    uint8_t valid;
    float min_pr;
    float dec_vec[CONCH_DEC_DIM];
    float* log_prior;
} pred_cache_slot_t;

typedef struct {
    int beam_size;
    float beam_width;
    int max_sym;
    float prior_weight;
    bool joint_is_log;
    conch_joint_batch_fn joint_batch_fn;
    float* probs_batch;

    void* eng_ctx;
    conch_dec_fn dec_fn;
    conch_prior_fn prior_fn;
    conch_joint_fn joint_fn;

    beam_node_t* nodes;
    int node_count;
    int node_cap;
    int32_t* intern_ht;
    int intern_mask;

    beam_hyp_t hyps[CONCH_BEAM_MAX_K];
    int n_hyps;

    pred_cache_slot_t cache[CONCH_PRED_SLOTS];
    float* prior_slab;
    uint32_t cache_clock;
    int32_t frame_idx;
} conch_beam_t;

typedef struct {
    beam_node_t* nodes;
    int node_count;
    int node_cap;
    int32_t* intern_ht;
    int intern_cap;
    int intern_mask;
    beam_hyp_t hyps[CONCH_BEAM_MAX_K];
    int n_hyps;
    int32_t frame_idx;
} conch_beam_snap_t;

int conch_beam_init(conch_beam_t* b,
                    int beam_size,
                    float beam_width,
                    int max_sym,
                    float prior_weight,
                    void* eng_ctx,
                    conch_dec_fn dec_fn,
                    conch_prior_fn prior_fn,
                    conch_joint_fn joint_fn);

void conch_beam_free(conch_beam_t* b);
void conch_beam_reset(conch_beam_t* b);

void conch_beam_set_log_joint(conch_beam_t* b, bool is_log);
void conch_beam_set_joint_batch(conch_beam_t* b, conch_joint_batch_fn fn);
int conch_beam_step_frames(conch_beam_t* b, const float* enc_frames, int n_frames);

/* Copies tokens of hypothesis idx (0 = best) into out_ids. Returns token length. */
int conch_beam_node_len(const conch_beam_t* b, int hyp_idx);
int conch_beam_get_tokens(const conch_beam_t* b, int hyp_idx, int32_t* out_ids, int max_ids);
int conch_beam_get_tokens_timed(const conch_beam_t* b, int hyp_idx,
                                int32_t* out_ids, int32_t* out_frames, int max_ids);
void conch_beam_best_state(const conch_beam_t* b, int32_t* out_curr, int32_t* out_prev);

int conch_beam_save(const conch_beam_t* b, conch_beam_snap_t* snap);
int conch_beam_restore(conch_beam_t* b, const conch_beam_snap_t* snap);
void conch_beam_snap_free(conch_beam_snap_t* snap);

#endif
