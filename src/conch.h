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
    const char* model_dir;
    const char* vocab_path;    /* NULL -> auto-resolve *.vocab.bin inside model_dir */
    conch_mode_t mode;
    int domain_id;             /* <=0 -> auto (2 continuous, 1 short/natcon) */
    int enc1_chunk_t;          /* 1, 2, 4, 8 (default 1) */
    int casc_chunk_t;          /* 1, 2, 4, 8 (0 -> same as enc1_chunk_t) */
    int enc_threads;           /* encoder threads (default 1) */
    int use_enhancer;          /* -1 = auto (on for short/natcon), 0 = off, 1 = on */
    bool use_rescore;
    bool use_ep;
    bool spoken_punct;
    float prior_w_pass2;       /* default 0.26 */
    float ac_weight;           /* default 1.0 */
    float lm_weight;           /* default 0.15 */
    bool use_voice_match;
    bool enroll_only;
    const char* speaker_db_path;
    const char* target_speaker;
    float vm_thresh;
} conch_config_t;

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
} conch_result_t;

typedef struct {
    char* name;
    float emb[CONCH_SPK_DIM];
} conch_speaker_entry_t;

typedef struct {
    conch_speaker_entry_t* items;
    int count;
    int cap;
} conch_speaker_db_t;

typedef struct conch conch_t;

conch_config_t conch_config_default(const char* model_dir);
conch_t* conch_create(const conch_config_t* cfg);
void conch_destroy(conch_t* c);
void conch_reset(conch_t* c);

/* Feed 16kHz mono PCM float32 in [-32768, 32767] (or int16).
 * Returns 1 if encoder emitted frames and live partials updated, 0 otherwise, -1 on error. */
int conch_accept_pcm_f32(conch_t* c, const float* pcm, int n_samples, bool run_pass2,
                         char* out_p1, size_t p1_cap, char* out_p2, size_t p2_cap);
int conch_accept_pcm_s16(conch_t* c, const int16_t* pcm, int n_samples, bool run_pass2,
                         char* out_p1, size_t p1_cap, char* out_p2, size_t p2_cap);

/* Flush trailing audio + 15-frame cascaded lookahead + acoustic/LM rescoring. */
int conch_flush(conch_t* c, conch_result_t* out);
void conch_result_free(conch_result_t* res);

/* Latest Unified Endpointer probabilities [speech, init_sil, pause, eos] (if enabled). */
void conch_ep_probs(const conch_t* c, float out_probs4[4]);

/* speaker id */
int conch_speaker_db_load(conch_speaker_db_t* db, const char* path);
int conch_speaker_db_save(const conch_speaker_db_t* db, const char* path);
int conch_speaker_db_upsert(conch_speaker_db_t* db, const char* name, const float emb[CONCH_SPK_DIM]);
int conch_speaker_db_delete(conch_speaker_db_t* db, const char* name);
const float* conch_speaker_db_find(const conch_speaker_db_t* db, const char* name);
const char* conch_speaker_db_match(const conch_speaker_db_t* db, const float emb[CONCH_SPK_DIM],
                                   float thresh, float* out_cos);
void conch_speaker_db_free(conch_speaker_db_t* db);

#endif
