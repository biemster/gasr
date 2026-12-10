#ifndef CONCH_ENGINE_H
#define CONCH_ENGINE_H

#include <stdbool.h>
#include <stdint.h>

typedef struct conch_engine conch_engine_t;

typedef struct {
    const char* model_dir;
    int domain_id;
    int enc1_chunk_t;
    int casc_chunk_t;
    int enc_threads;
    bool use_enhancer;
    bool use_rescore;
    bool use_ep;
    bool use_joint_aux;
    bool use_speakerid;
} conch_engine_opts_t;

conch_engine_t* conch_engine_create(const conch_engine_opts_t* opts);
void conch_engine_destroy(conch_engine_t* e);
void conch_engine_reset(conch_engine_t* e);

/* Voice Cleaner: raw_512 -> clean_512 (spk_emb256 optional, NULL = zeros). Returns emitted frame count. */
int conch_engine_enhancer_step(conch_engine_t* e, const float* raw512, int n_frames,
                               const float* spk_emb256, float* out_512);
int conch_engine_enhancer_flush(conch_engine_t* e, const float* spk_emb256, float* out_512);

/* Voice Match Speaker ID: raw_512 -> L2-normalized 256-dim embedding. */
bool conch_engine_has_speakerid(const conch_engine_t* e);
int conch_engine_speaker_step(conch_engine_t* e, const float* raw512, int n_frames, float out_emb256[256]);

/* Unified Endpointer: feeds norm_512 frames; updates latest 4 probs [speech, init_sil, pause, eos]. */
int conch_engine_ep_step(conch_engine_t* e, const float* norm512, int n_frames, float out_probs4[4]);

/* Stateful Encoders (Pass-1 1024->384, Pass-2 Cascaded 384->384). Return emitted frames. */
int conch_engine_enc1_step(conch_engine_t* e, const float* feat1024, int n_frames, float* out_384);
int conch_engine_enc1_flush(conch_engine_t* e, float* out_384);
int conch_engine_casc_step(conch_engine_t* e, const float* enc384, int n_frames, float* out_384);
int conch_engine_casc_flush(conch_engine_t* e, float* out_384);

/* Decoder / Joint / Prior callbacks for beam.c */
int conch_engine_dec1(void* ctx, int32_t curr, int32_t prev, float* out_dec320);
int conch_engine_joint1(void* ctx, const float* enc384, const float* dec320, float* out_probs4096);
int conch_engine_dec2(void* ctx, int32_t curr, int32_t prev, float* out_dec320);
int conch_engine_prior2(void* ctx, const float* dec320, float* out_prior4095);
int conch_engine_joint2(void* ctx, const float* enc384, const float* dec320, float* out_probs4096);

/* Optional joint_aux in natcon mode */
int conch_engine_joint_aux(conch_engine_t* e, const float* enc384, int32_t curr, int32_t prev, float out4[4]);

/* Acoustic + Text LM Rescoring */
int conch_engine_rescore(conch_engine_t* e,
                         const float* casc_seq,
                         int T,
                         const int32_t* const* cands,
                         const int* cand_lens,
                         int K,
                         float* out_ac_scores,
                         float* out_lm_scores);

bool conch_engine_joint_returns_log(const conch_engine_t* e);
int conch_engine_joint1_batch(void* ctx, const float* enc384, const float* const* dec_vecs, int n_batch, float* out_probs_flat);
int conch_engine_joint2_batch(void* ctx, const float* enc384, const float* const* dec_vecs, int n_batch, float* out_probs_flat);

#endif
