#ifndef CONCH_H
#define CONCH_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define CONCH_SPK_DIM 256

typedef enum {
    CONCH_MODE_CONTINUOUS = 0,
    CONCH_MODE_SHORT      = 1,
    CONCH_MODE_NATCON     = 2
} conch_mode_t;

typedef struct {
    char* name;
    float emb[CONCH_SPK_DIM];
} conch_speaker_entry_t;

typedef struct {
    conch_speaker_entry_t* items;
    int count;
    int cap;
} conch_speaker_db_t;

int conch_speaker_db_load(conch_speaker_db_t* db, const char* path);
int conch_speaker_db_save(const conch_speaker_db_t* db, const char* path);
int conch_speaker_db_upsert(conch_speaker_db_t* db, const char* name, const float emb[CONCH_SPK_DIM]);
int conch_speaker_db_delete(conch_speaker_db_t* db, const char* name);
const float* conch_speaker_db_find(const conch_speaker_db_t* db, const char* name);
const char* conch_speaker_db_match(const conch_speaker_db_t* db, const float emb[CONCH_SPK_DIM],
                                   float thresh, float* out_cos);
void conch_speaker_db_free(conch_speaker_db_t* db);

typedef void (*conch_word_fn)(void* ctx, const char* word, bool is_pass2);

typedef struct {
    const char* model_dir;
    const char* vocab_path;
    conch_mode_t mode;
    int domain_id;
    int enc1_chunk_t;
    int casc_chunk_t;
    int enc_threads;
    int use_enhancer;
    bool use_rescore;
    bool use_ep;
    bool spoken_punct;
    float prior_w_pass1;      /* <0 = auto (0.26 in short if prior1 available, else 0.0) */
    float prior_w_pass2;
    float ac_weight;
    float lm_weight;
    bool word_stream;         /* low-latency single-word-per-line mode */
    int word_pass;            /* 0=auto(1), 1=Pass-1 (~120ms, fastest), 2=Pass-2 (900ms, highest acc) */
    bool word_lm_rescore;     /* also run 50MB Conformer LM live during --words (slower) */
    int word_lookahead;       /* lookahead frames before commit (-1=auto: 1 for pass1, 15 for pass2) */
    conch_word_fn word_cb;
    void* word_ctx;

    bool use_voice_match;
    bool enroll_only;
    const char* speaker_db_path;
    const char* target_speaker;
    float vm_thresh;

    bool use_langid;
    bool use_diarize;
    bool use_scd;
    bool use_magic_mic;
} conch_config_t;

typedef struct {
    char code[32];
    float prob;
} conch_lang_prob_t;

typedef struct {
    char label[64];
    float score;
} conch_diar_seg_t;

typedef struct {
    char* pass1;
    char* pass2;
    char* final_text;
    float ep_probs[4];
    bool has_ep;
    float joint_aux[4];
    bool has_joint_aux;

    bool has_speaker;
    char* speaker_name;
    float speaker_cos;
    bool has_speaker_emb;
    float speaker_emb[CONCH_SPK_DIM];

    conch_lang_prob_t langid_top[3];
    int langid_count;

    conch_diar_seg_t* diar_segs;
    int diar_count;

    bool has_scd;
    char* scd_text;

    bool has_magic_mic;
    float mm_acoustic;
    float mm_combined;
} conch_result_t;

typedef struct conch conch_t;

conch_config_t conch_config_default(const char* model_dir);
conch_t* conch_create(const conch_config_t* cfg);
void conch_destroy(conch_t* c);
void conch_reset(conch_t* c);

/* speech_gate: -1 = auto RMS gate (WAV / no-VAD), 0 = silence, 1 = speech */
int conch_accept_pcm_f32_gated(conch_t* c, const float* pcm, int n_samples, bool run_pass2, int speech_gate,
                               char* out_p1, size_t p1_cap, char* out_p2, size_t p2_cap);
int conch_accept_pcm_f32(conch_t* c, const float* pcm, int n_samples, bool run_pass2,
                         char* out_p1, size_t p1_cap, char* out_p2, size_t p2_cap);
int conch_accept_pcm_s16(conch_t* c, const int16_t* pcm, int n_samples, bool run_pass2,
                         char* out_p1, size_t p1_cap, char* out_p2, size_t p2_cap);

int conch_flush(conch_t* c, conch_result_t* out);
void conch_result_free(conch_result_t* res);
void conch_ep_probs(const conch_t* c, float out_probs4[4]);
int conch_pause_burst(conch_t* c);
bool conch_has_uncommitted(const conch_t* c);
bool conch_can_soft_reset(const conch_t* c, int min_blank_frames, int min_hist_frames);
void conch_soft_reset(conch_t* c);

#endif
