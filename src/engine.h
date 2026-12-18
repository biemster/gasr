#ifndef CONCH_ENGINE_H
#define CONCH_ENGINE_H

#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>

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
    bool use_langid;
    bool use_diarize;
    bool use_scd;
    bool use_magic_mic;
} conch_engine_opts_t;

conch_engine_t* conch_engine_create(const conch_engine_opts_t* opts);
void conch_engine_destroy(conch_engine_t* e);
void conch_engine_reset(conch_engine_t* e);

/* Voice Cleaner: raw_512 -> clean_512 (spk_emb256 optional, NULL = zeros). */
int conch_engine_enhancer_step(conch_engine_t* e, const float* raw512, int n_frames,
                               const float* spk_emb256, float* out_512);
int conch_engine_enhancer_flush(conch_engine_t* e, const float* spk_emb256, float* out_512);

/* Voice Match Speaker ID */
bool conch_engine_has_speakerid(const conch_engine_t* e);
int conch_engine_speaker_step(conch_engine_t* e, const float* raw512, int n_frames, float out_emb256[256]);

/* Language ID (speech-gated [2, 512] -> [79] probs) */
bool conch_engine_has_langid(const conch_engine_t* e);
int conch_engine_langid_step(conch_engine_t* e, const float* raw512, int n_frames, float out_probs79[79]);
int conch_engine_langid_flush(conch_engine_t* e, float out_probs79[79]);
const char* conch_engine_langid_name(const conch_engine_t* e, int id);

/* Online Diarization embeddings ([2, 512] -> [256] L2-norm, snap callback optional) */
bool conch_engine_has_diarize(const conch_engine_t* e);
typedef void (*conch_diar_snap_fn)(void* ctx, const float emb256[256]);
int conch_engine_diar_step(conch_engine_t* e, const float* raw512, int n_frames,
                           conch_diar_snap_fn snap_cb, void* snap_ctx, float out_emb256[256]);

/* Speaker Turn Detector (SCD char RNN-T) */
bool conch_engine_has_scd(const conch_engine_t* e);
int conch_engine_scd_step(conch_engine_t* e, const float* raw512, int n_frames);
int conch_engine_scd_flush(conch_engine_t* e, char* out_text, int cap);

/* Magic Mic Multimodal EOS Predictor */
bool conch_engine_has_magic_mic(const conch_engine_t* e);
int conch_engine_mm_stats(const conch_engine_t* e, float out_mean[40], float out_inv_std[40]);
int conch_engine_mm_step(conch_engine_t* e, const float* mel40, int n_frames);
int conch_engine_mm_predict(conch_engine_t* e, const char* text, float* out_ac_pred, float* out_comb_pred);

/* Unified Endpointer */
int conch_engine_ep_step(conch_engine_t* e, const float* norm512, int n_frames, float out_probs4[4]);

/* Stateful Encoders */
int conch_engine_enc1_step(conch_engine_t* e, const float* feat1024, int n_frames, float* out_384);
int conch_engine_enc1_flush(conch_engine_t* e, float* out_384);
int conch_engine_casc_step(conch_engine_t* e, const float* enc384, int n_frames, float* out_384);
int conch_engine_casc_flush(conch_engine_t* e, float* out_384);
size_t conch_engine_casc_state_bytes(const conch_engine_t* e);
int conch_engine_casc_save(const conch_engine_t* e, void* state_buf, float* pend_buf, int* out_pend_len);
int conch_engine_casc_restore(conch_engine_t* e, const void* state_buf, const float* pend_buf, int pend_len);
void conch_engine_reset_asr(conch_engine_t* e);

/* HAT Beam Decoder / Joint / Prior */
bool conch_engine_joint_returns_log(const conch_engine_t* e);
int conch_engine_dec1(void* ctx, int32_t curr, int32_t prev, float* out_dec320);
int conch_engine_joint1(void* ctx, const float* enc384, const float* dec320, float* out_probs4096);
int conch_engine_joint1_batch(void* ctx, const float* enc384, const float* const* dec_vecs, int n_batch, float* out_probs_flat);
int conch_engine_dec2(void* ctx, int32_t curr, int32_t prev, float* out_dec320);
int conch_engine_joint2(void* ctx, const float* enc384, const float* dec320, float* out_probs4096);
int conch_engine_joint2_batch(void* ctx, const float* enc384, const float* const* dec_vecs, int n_batch, float* out_probs_flat);
bool conch_engine_has_prior1(const conch_engine_t* e);
int conch_engine_prior1(void* ctx, const float* dec320, float* out_prior4095);
int conch_engine_prior2(void* ctx, const float* dec320, float* out_prior4095);

/* Auxiliary Joint + Rescorers */
int conch_engine_joint_aux(conch_engine_t* e, const float* enc384, int32_t curr, int32_t prev, float out4[4]);
int conch_engine_rescore(conch_engine_t* e, const float* casc_seq, int T,
                         const int32_t* const* cands, const int* cand_lens, int K,
                         float* out_ac_scores, float* out_lm_scores);
int conch_engine_rescore_opts(conch_engine_t* e, const float* casc_seq, int T,
                              const int32_t* const* cands, const int* cand_lens, int K,
                              bool use_ac, bool use_lm,
                              float* out_ac_scores, float* out_lm_scores);

#endif
