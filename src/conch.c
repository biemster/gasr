#define _POSIX_C_SOURCE 200809L
#include "conch.h"
#include "beam.h"
#include "dsp.h"
#include "engine.h"
#include "vocab.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#define LOOKAHEAD_FRAMES 15
#define TEXT_BUF_CAP     8192

typedef struct { float* data; int rows, cap, dim; } fmat_buf_t;
typedef struct { char name[64]; float emb[CONCH_SPK_DIM]; int count; } diar_cluster_t;

static int fmat_append(fmat_buf_t* m, const float* src, int n_rows) {
    if (n_rows <= 0) return 0;
    if (m->rows + n_rows > m->cap) {
        int ncap = m->cap ? m->cap * 2 : 256;
        while (ncap < m->rows + n_rows) ncap *= 2;
        float* nd = (float*)realloc(m->data, (size_t)ncap * (size_t)m->dim * sizeof(float));
        if (!nd) return -1;
        m->data = nd; m->cap = ncap;
    }
    memcpy(m->data + (size_t)m->rows * m->dim, src, (size_t)n_rows * (size_t)m->dim * sizeof(float));
    m->rows += n_rows;
    return 0;
}

static void l2_norm_256(float emb[CONCH_SPK_DIM]) {
    double sq = 0.0;
    for (int i = 0; i < CONCH_SPK_DIM; i++) sq += (double)emb[i] * (double)emb[i];
    float inv = (sq > 1e-24) ? (float)(1.0 / sqrt(sq)) : 0.0f;
    for (int i = 0; i < CONCH_SPK_DIM; i++) emb[i] *= inv;
}

int conch_speaker_db_load(conch_speaker_db_t* db, const char* path) {
    memset(db, 0, sizeof(*db));
    FILE* f = fopen(path, "r");
    if (!f) return 0;
    char line[8192];
    while (fgets(line, sizeof(line), f)) {
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
        char* tab = strchr(line, '\t');
        if (!tab) continue;
        *tab = '\0';
        float emb[CONCH_SPK_DIM];
        char* p = tab + 1;
        int ok = 1;
        for (int i = 0; i < CONCH_SPK_DIM; i++) {
            char* endp = NULL;
            emb[i] = strtof(p, &endp);
            if (endp == p) { ok = 0; break; }
            p = endp;
        }
        if (ok) conch_speaker_db_upsert(db, line, emb);
    }
    fclose(f);
    return 0;
}

int conch_speaker_db_save(const conch_speaker_db_t* db, const char* path) {
    char tmp[1280];
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    FILE* f = fopen(tmp, "w");
    if (!f) return -1;
    fputs("# gasr speaker profiles v1 (dim=256)\n", f);
    for (int i = 0; i < db->count; i++) {
        fprintf(f, "%s\t", db->items[i].name);
        for (int j = 0; j < CONCH_SPK_DIM; j++) fprintf(f, "%s%.7g", j ? " " : "", db->items[i].emb[j]);
        fputc('\n', f);
    }
    if (fclose(f) != 0) return -1;
    return rename(tmp, path);
}

int conch_speaker_db_upsert(conch_speaker_db_t* db, const char* name, const float emb[CONCH_SPK_DIM]) {
    float norm_e[CONCH_SPK_DIM];
    memcpy(norm_e, emb, sizeof(norm_e));
    l2_norm_256(norm_e);
    for (int i = 0; i < db->count; i++) {
        if (strcmp(db->items[i].name, name) == 0) {
            memcpy(db->items[i].emb, norm_e, sizeof(norm_e));
            return 0;
        }
    }
    if (db->count >= db->cap) {
        int ncap = db->cap ? db->cap * 2 : 8;
        conch_speaker_entry_t* ni = (conch_speaker_entry_t*)realloc(db->items, (size_t)ncap * sizeof(conch_speaker_entry_t));
        if (!ni) return -1;
        db->items = ni; db->cap = ncap;
    }
    db->items[db->count].name = strdup(name);
    memcpy(db->items[db->count].emb, norm_e, sizeof(norm_e));
    db->count++;
    return 0;
}

int conch_speaker_db_delete(conch_speaker_db_t* db, const char* name) {
    for (int i = 0; i < db->count; i++) {
        if (strcmp(db->items[i].name, name) == 0) {
            free(db->items[i].name);
            if (i < db->count - 1) db->items[i] = db->items[db->count - 1];
            db->count--;
            return 0;
        }
    }
    return -1;
}

const float* conch_speaker_db_find(const conch_speaker_db_t* db, const char* name) {
    if (!db || !name) return NULL;
    for (int i = 0; i < db->count; i++) if (strcmp(db->items[i].name, name) == 0) return db->items[i].emb;
    return NULL;
}

const char* conch_speaker_db_match(const conch_speaker_db_t* db, const float emb[CONCH_SPK_DIM],
                                   float thresh, float* out_cos) {
    if (out_cos) *out_cos = 0.0f;
    if (!db || db->count == 0) return NULL;
    const char* best_name = NULL;
    float best_cos = -2.0f;
    for (int i = 0; i < db->count; i++) {
        double d = 0.0;
        for (int j = 0; j < CONCH_SPK_DIM; j++) d += (double)emb[j] * (double)db->items[i].emb[j];
        if ((float)d > best_cos) { best_cos = (float)d; best_name = db->items[i].name; }
    }
    if (out_cos) *out_cos = best_cos;
    return (best_cos >= thresh) ? best_name : NULL;
}

void conch_speaker_db_free(conch_speaker_db_t* db) {
    if (!db) return;
    for (int i = 0; i < db->count; i++) free(db->items[i].name);
    free(db->items);
    memset(db, 0, sizeof(*db));
}

struct conch {
    conch_config_t cfg;
    conch_dsp_t dsp;
    conch_mm_dsp_t mm_dsp;
    bool has_mm_dsp;
    conch_vocab_t vocab;
    conch_engine_t* eng;
    conch_beam_t beam1, beam2;

    bool pass2_ran_live;
    int casc_seen;
    fmat_buf_t ef1_hist, casc_frames;

    float ep_probs[4], last_aux[4];
    bool has_aux;

    conch_speaker_db_t spk_db;
    float vm_emb[CONCH_SPK_DIM], target_emb[CONCH_SPK_DIM];
    bool has_vm_emb, has_target_emb;

    float lid_peak_rms;
    fmat_buf_t diar_snaps;
    diar_cluster_t* diar_clusters;
    int diar_cluster_cnt, diar_cluster_cap;

    float *scratch_raw512, *scratch_clean512, *scratch_norm512, *scratch_feat1024;
    float *scratch_ef1, *scratch_cf, *scratch_frm_rms, *scratch_lid_raw512;
    int scratch_frame_cap;

    float* scratch_mm_mel40;
    int mm_mel_cap;

    void* snap_casc_state;
    size_t snap_casc_state_bytes;
    float* snap_casc_pend;
    conch_beam_snap_t snap_beam2;

    char** committed_words;
    int32_t* committed_frames;
    int n_committed;
    int cap_committed;

    int32_t p1_last_node_len;
    int p1_blank_run;
    int32_t p2_last_node_len;
    int p2_blank_run;
    int last_eval_ef1_rows;
    int last_eval_casc_rows;
    int last_burst_p1_nw;
    int p1_frames;
    bool has_uncommitted_tail;
};

static void on_diar_snap(void* ctx, const float emb256[256]) {
    conch_t* c = (conch_t*)ctx;
    fmat_append(&c->diar_snaps, emb256, 1);
}

static bool file_exists(const char* p) { struct stat st; return stat(p, &st) == 0; }

static int ensure_scratch(conch_t* c, int n_raw_frames) {
    int need = n_raw_frames + 32;
    if (need <= c->scratch_frame_cap) return 0;
    int ncap = need < 256 ? 256 : need;
    free(c->scratch_raw512); free(c->scratch_clean512); free(c->scratch_norm512);
    free(c->scratch_feat1024); free(c->scratch_ef1); free(c->scratch_cf);
    free(c->scratch_frm_rms); free(c->scratch_lid_raw512);
    c->scratch_raw512     = (float*)malloc((size_t)ncap * 512 * sizeof(float));
    c->scratch_clean512   = (float*)malloc((size_t)ncap * 512 * sizeof(float));
    c->scratch_norm512    = (float*)malloc((size_t)ncap * 512 * sizeof(float));
    c->scratch_feat1024   = (float*)malloc((size_t)ncap * 1024 * sizeof(float));
    c->scratch_ef1        = (float*)malloc((size_t)ncap * 384 * sizeof(float));
    c->scratch_cf         = (float*)malloc((size_t)ncap * 384 * sizeof(float));
    c->scratch_frm_rms    = (float*)malloc((size_t)ncap * sizeof(float));
    c->scratch_lid_raw512 = (float*)malloc((size_t)ncap * 512 * sizeof(float));
    if (!c->scratch_raw512 || !c->scratch_clean512 || !c->scratch_norm512 || !c->scratch_feat1024 ||
        !c->scratch_ef1 || !c->scratch_cf || !c->scratch_frm_rms || !c->scratch_lid_raw512) {
        c->scratch_frame_cap = 0; return -1;
    }
    c->scratch_frame_cap = ncap;
    return 0;
}

conch_config_t conch_config_default(const char* model_dir) {
    return (conch_config_t){
        .model_dir = model_dir, .vocab_path = NULL, .mode = CONCH_MODE_CONTINUOUS,
        .domain_id = 0, .enc1_chunk_t = 1, .casc_chunk_t = 0, .enc_threads = 1,
        .use_enhancer = -1, .use_rescore = true, .use_ep = false, .spoken_punct = false,
        .prior_w_pass1 = -1.0f, .prior_w_pass2 = 0.26f, .ac_weight = 1.0f, .lm_weight = 0.15f,
        .word_stream = false, .word_pass = 0, .word_lm_rescore = false, .word_lookahead = -1, .word_cb = NULL, .word_ctx = NULL,
        .use_voice_match = false, .enroll_only = false, .speaker_db_path = "speakers.db",
        .target_speaker = NULL, .vm_thresh = 0.50f,
        .use_langid = false, .use_diarize = false, .use_scd = false, .use_magic_mic = false,
    };
}

conch_t* conch_create(const conch_config_t* cfg) {
    conch_t* c = (conch_t*)calloc(1, sizeof(*c));
    if (!c) return NULL;
    c->cfg = *cfg;
    if (c->cfg.domain_id <= 0) c->cfg.domain_id = (c->cfg.mode == CONCH_MODE_CONTINUOUS) ? 2 : 1;
    bool enh = (c->cfg.use_enhancer < 0) ? (c->cfg.mode != CONCH_MODE_CONTINUOUS) : (c->cfg.use_enhancer > 0);

    char e2e_dir[1024], p[1280];
    snprintf(e2e_dir, sizeof(e2e_dir), "%s/endtoendmodel", c->cfg.model_dir);
    if (!file_exists(e2e_dir)) snprintf(e2e_dir, sizeof(e2e_dir), "%s", c->cfg.model_dir);

    const char* cmvn_name = (c->cfg.mode == CONCH_MODE_CONTINUOUS)
        ? "large_continuous_frontend_params.mean_stddev" : "large_short_frontend_params.mean_stddev";
    snprintf(p, sizeof(p), "%s/%s", e2e_dir, cmvn_name);
    if (conch_dsp_init(&c->dsp, p) != 0) { fprintf(stderr, "conch: failed to load CMVN stats: %s\n", p); goto fail; }

    if (c->cfg.vocab_path) snprintf(p, sizeof(p), "%s", c->cfg.vocab_path);
    else snprintf(p, sizeof(p), "%s/%s", e2e_dir, (c->cfg.mode == CONCH_MODE_NATCON) ? "large_natcon.vocab.bin" : "large.vocab.bin");
    if (conch_vocab_load(&c->vocab, p) != 0) { fprintf(stderr, "conch: failed to load vocab: %s\n", p); goto fail; }

    conch_engine_opts_t eopts = {
        .model_dir = c->cfg.model_dir, .domain_id = c->cfg.domain_id,
        .enc1_chunk_t = c->cfg.enc1_chunk_t,
        .casc_chunk_t = c->cfg.casc_chunk_t > 0 ? c->cfg.casc_chunk_t : c->cfg.enc1_chunk_t,
        .enc_threads = c->cfg.enc_threads, .use_enhancer = enh,
        .use_rescore = c->cfg.use_rescore, .use_ep = c->cfg.use_ep,
        .use_joint_aux = (c->cfg.mode == CONCH_MODE_NATCON),
        .use_speakerid = (c->cfg.use_voice_match || c->cfg.enroll_only),
        .use_langid = c->cfg.use_langid, .use_diarize = c->cfg.use_diarize,
        .use_scd = c->cfg.use_scd, .use_magic_mic = c->cfg.use_magic_mic,
    };
    c->eng = conch_engine_create(&eopts);
    if (!c->eng) { fprintf(stderr, "conch: failed to initialize engine from %s\n", c->cfg.model_dir); goto fail; }

    if ((c->cfg.use_voice_match || c->cfg.use_diarize || c->cfg.target_speaker) && c->cfg.speaker_db_path) {
        conch_speaker_db_load(&c->spk_db, c->cfg.speaker_db_path);
    }
    if (c->cfg.target_speaker) {
        const float* te = conch_speaker_db_find(&c->spk_db, c->cfg.target_speaker);
        if (te) { memcpy(c->target_emb, te, sizeof(c->target_emb)); c->has_target_emb = true; }
        else fprintf(stderr, "conch: warning: target speaker '%s' not found in %s\n",
                     c->cfg.target_speaker, c->cfg.speaker_db_path ? c->cfg.speaker_db_path : "(none)");
    }
    if ((c->cfg.use_voice_match || c->cfg.enroll_only) && !conch_engine_has_speakerid(c->eng)) {
        fprintf(stderr, "conch: speakerid model not found in %s\n", c->cfg.model_dir); goto fail;
    }
    if (c->cfg.use_langid && !conch_engine_has_langid(c->eng)) fprintf(stderr, "conch: warning: langid model not available\n");
    if (c->cfg.use_diarize && !conch_engine_has_diarize(c->eng)) fprintf(stderr, "conch: warning: diarization model not available\n");
    if (c->cfg.use_scd && !conch_engine_has_scd(c->eng)) fprintf(stderr, "conch: warning: scd model not available\n");
    if (c->cfg.use_magic_mic) {
        float mm_m[40], mm_is[40];
        if (conch_engine_has_magic_mic(c->eng) && conch_engine_mm_stats(c->eng, mm_m, mm_is) == 0) {
            conch_mm_dsp_init(&c->mm_dsp, &c->dsp, mm_m, mm_is);
            c->has_mm_dsp = true;
        } else {
            fprintf(stderr, "conch: warning: magic_mic model not available\n");
        }
    }

    if (c->cfg.word_pass <= 0) c->cfg.word_pass = 1;
    if (c->cfg.word_lookahead < 0) c->cfg.word_lookahead = (c->cfg.word_pass == 2) ? LOOKAHEAD_FRAMES : 1;
    if (c->cfg.word_lookahead > LOOKAHEAD_FRAMES) c->cfg.word_lookahead = LOOKAHEAD_FRAMES;
    float pw1 = c->cfg.prior_w_pass1;
    if (pw1 < 0.0f) pw1 = (c->cfg.mode == CONCH_MODE_SHORT && conch_engine_has_prior1(c->eng)) ? 0.26f : 0.0f;
    if (pw1 > 0.0f && !conch_engine_has_prior1(c->eng)) {
        fprintf(stderr, "conch: warning: prior1 not in binary; Pass-1 prior disabled (re-run export_conch.py)\n");
        pw1 = 0.0f;
    }

    if (conch_beam_init(&c->beam1, 4, 5.0f, 6, pw1, c->eng, conch_engine_dec1,
                        conch_engine_has_prior1(c->eng) ? conch_engine_prior1 : NULL,
                        conch_engine_joint1) != 0) goto fail;
    if (conch_beam_init(&c->beam2, 9, 7.0f, 8, c->cfg.prior_w_pass2, c->eng, conch_engine_dec2, conch_engine_prior2, conch_engine_joint2) != 0) goto fail;
    bool jlog = conch_engine_joint_returns_log(c->eng);
    conch_beam_set_log_joint(&c->beam1, jlog);
    conch_beam_set_log_joint(&c->beam2, jlog);
    conch_beam_set_joint_batch(&c->beam1, conch_engine_joint1_batch);
    conch_beam_set_joint_batch(&c->beam2, conch_engine_joint2_batch);

    if (c->cfg.word_stream && c->cfg.word_pass == 2) {
        c->snap_casc_state_bytes = conch_engine_casc_state_bytes(c->eng);
        if (c->snap_casc_state_bytes > 0) {
            c->snap_casc_state = malloc(c->snap_casc_state_bytes);
            c->snap_casc_pend = (float*)malloc(32 * 384 * sizeof(float));
            if (!c->snap_casc_state || !c->snap_casc_pend) goto fail;
        }
    }

    c->ef1_hist.dim = 384; c->casc_frames.dim = 384; c->diar_snaps.dim = CONCH_SPK_DIM;
    if (ensure_scratch(c, 256) != 0) goto fail;
    conch_reset(c);
    return c;
fail:
    conch_destroy(c);
    return NULL;
}

static void clear_committed_words(conch_t* c) {
    for (int i = 0; i < c->n_committed; i++) free(c->committed_words[i]);
    c->n_committed = 0;
}

static int push_committed_word(conch_t* c, const char* w, int32_t end_frame) {
    if (c->n_committed >= c->cap_committed) {
        int ncap = c->cap_committed ? c->cap_committed * 2 : 64;
        char** nw = (char**)realloc(c->committed_words, (size_t)ncap * sizeof(char*));
        if (!nw) return -1;
        c->committed_words = nw;
        int32_t* nf = (int32_t*)realloc(c->committed_frames, (size_t)ncap * sizeof(int32_t));
        if (!nf) return -1;
        c->committed_frames = nf;
        c->cap_committed = ncap;
    }
    c->committed_words[c->n_committed] = strdup(w);
    if (!c->committed_words[c->n_committed]) return -1;
    c->committed_frames[c->n_committed] = end_frame;
    c->n_committed++;
    return 0;
}

void conch_destroy(conch_t* c) {
    if (!c) return;
    clear_committed_words(c);
    free(c->committed_words); free(c->committed_frames);
    free(c->snap_casc_state); free(c->snap_casc_pend);
    conch_beam_snap_free(&c->snap_beam2);
    conch_beam_free(&c->beam1); conch_beam_free(&c->beam2);
    conch_engine_destroy(c->eng);
    conch_vocab_free(&c->vocab);
    conch_speaker_db_free(&c->spk_db);
    free(c->ef1_hist.data); free(c->casc_frames.data); free(c->diar_snaps.data); free(c->diar_clusters);
    free(c->scratch_raw512); free(c->scratch_clean512); free(c->scratch_norm512); free(c->scratch_feat1024);
    free(c->scratch_ef1); free(c->scratch_cf); free(c->scratch_frm_rms); free(c->scratch_lid_raw512);
    free(c->scratch_mm_mel40);
    free(c);
}

void conch_reset(conch_t* c) {
    conch_dsp_reset(&c->dsp);
    if (c->has_mm_dsp) conch_mm_dsp_reset(&c->mm_dsp);
    conch_engine_reset(c->eng);
    conch_beam_reset(&c->beam1); conch_beam_reset(&c->beam2);
    clear_committed_words(c);
    c->pass2_ran_live = false; c->casc_seen = 0;
    c->ef1_hist.rows = 0; c->casc_frames.rows = 0; c->diar_snaps.rows = 0;
    c->has_aux = false; c->has_vm_emb = false; c->lid_peak_rms = 0.0f;
    c->p1_last_node_len = 0; c->p1_blank_run = 0; c->p2_last_node_len = 0; c->p2_blank_run = 0;
    c->last_eval_ef1_rows = 0; c->last_eval_casc_rows = 0; c->last_burst_p1_nw = 0; c->p1_frames = 0; c->has_uncommitted_tail = false;
    memset(c->vm_emb, 0, sizeof(c->vm_emb));
    c->ep_probs[0] = 0.0f; c->ep_probs[1] = 1.0f; c->ep_probs[2] = 0.0f; c->ep_probs[3] = 0.0f;
}

static int consume_cascaded(conch_t* c, const float* cf, int n_cf) {
    if (n_cf <= 0) return 0;
    if (c->casc_seen < LOOKAHEAD_FRAMES) {
        int skip = LOOKAHEAD_FRAMES - c->casc_seen;
        if (skip > n_cf) skip = n_cf;
        c->casc_seen += skip; cf += (size_t)skip * 384; n_cf -= skip;
    }
    if (n_cf <= 0) return 0;
    if (fmat_append(&c->casc_frames, cf, n_cf) != 0) return -1;
    int prev_l = conch_beam_node_len(&c->beam2, 0);
    int rc = conch_beam_step_frames(&c->beam2, cf, n_cf);
    int cur_l = conch_beam_node_len(&c->beam2, 0);
    if (cur_l > prev_l) { c->p2_last_node_len = cur_l; c->p2_blank_run = 0; }
    else { c->p2_blank_run += n_cf; }
    return rc;
}

static int decode_best(const conch_beam_t* b, const conch_vocab_t* v, bool punct, char* out, size_t cap) {
    if (!out || cap == 0) return 0;
    int32_t ids[2048];
    int n = conch_beam_get_tokens(b, 0, ids, 2048);
    conch_vocab_decode(v, ids, n, false, punct, out, cap);
    return 0;
}

static void norm_word_append(const char* in, char* out, int* pos, int cap) {
    for (const char* p = in; *p && *pos + 1 < cap; p++) {
        unsigned char uc = (unsigned char)*p;
        if (isalnum(uc) || uc == '\'' || uc == '-') {
            out[(*pos)++] = (char)tolower(uc);
        } else if (uc >= 0x80) {
            out[(*pos)++] = (char)uc;
        }
    }
    out[*pos] = '\0';
}

static int edit_dist_str(const char* a, int la, const char* b, int lb) {
    if (la <= 0) return lb > 0 ? lb : 0;
    if (lb <= 0) return la;
    if (la > 120) { a += (la - 120); la = 120; }
    if (lb > 120) { b += (lb - 120); lb = 120; }
    int dp0[121] = {0}, dp1[121] = {0};
    for (int j = 0; j <= lb; j++) dp0[j] = j;
    for (int i = 1; i <= la; i++) {
        dp1[0] = i;
        for (int j = 1; j <= lb; j++) {
            int sub = dp0[j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1);
            int del = dp0[j] + 1, ins = dp1[j - 1] + 1;
            dp1[j] = sub < del ? (sub < ins ? sub : ins) : (del < ins ? del : ins);
        }
        memcpy(dp0, dp1, (size_t)(lb + 1) * sizeof(int));
    }
    return dp0[lb];
}

static int align_committed_words(const conch_t* c, const conch_word_t* W, int M) {
    if (c->n_committed <= 0 || M <= 0) return 0;
    int check_n = c->n_committed < 4 ? c->n_committed : 4;
    if (M >= c->n_committed) {
        bool fast_ok = true;
        for (int k = c->n_committed - check_n; k < c->n_committed; k++) {
            char na[128] = "", nb[128] = "";
            int pa = 0, pb = 0;
            norm_word_append(c->committed_words[k], na, &pa, sizeof(na));
            norm_word_append(W[k].text, nb, &pb, sizeof(nb));
            if (strcmp(na, nb) != 0) { fast_ok = false; break; }
        }
        if (fast_ok) return c->n_committed;
    }

    int c0 = c->n_committed > 6 ? (c->n_committed - 6) : 0;
    char s_comm[128] = "";
    int sc_pos = 0;
    for (int k = c0; k < c->n_committed; k++) {
        norm_word_append(c->committed_words[k], s_comm, &sc_pos, sizeof(s_comm));
    }

    int s = 0;
    if (c0 > 0) {
        int s_lo = c0 > 2 ? c0 - 2 : 0;
        int s_hi = c0 + 2 < M ? c0 + 2 : M;
        int best_dist = 1 << 30;
        int32_t f_ref = c->committed_frames[c0 - 1];
        for (int cs = s_lo; cs <= s_hi; cs++) {
            int32_t ef = (cs > 0) ? W[cs - 1].end_frame : -1;
            int fd = abs((int)ef - (int)f_ref);
            if (fd < best_dist || (fd == best_dist && cs == c0)) { best_dist = fd; s = cs; }
        }
    }

    int target_frame = c->committed_frames[c->n_committed - 1];
    int e_max = s + (c->n_committed - c0) + 3;
    if (e_max > M) e_max = M;
    int best_e = s, best_cost = 1 << 30;
    for (int e = s; e <= e_max; e++) {
        char s_cand[128] = "";
        int pos = 0;
        for (int k = s; k < e; k++) norm_word_append(W[k].text, s_cand, &pos, sizeof(s_cand));
        int d = edit_dist_str(s_comm, sc_pos, s_cand, pos);
        int ef = (e > s) ? W[e - 1].end_frame : ((s > 0) ? W[s - 1].end_frame : -1);
        int fd = abs(ef - target_frame);
        int cost = d * 10 + fd * 18;
        if (cost < best_cost) { best_cost = cost; best_e = e; }
    }
    while (best_e < M && W[best_e].start_frame <= target_frame && W[best_e].end_frame <= target_frame + 2) {
        best_e++;
    }
    return best_e;
}

static void emit_words_from_beam(conch_t* c, const conch_beam_t* b,
                                  const float* ac_feats, int ac_rows,
                                  int T1, int L, bool is_pass2, bool is_pause, bool is_flush) {
    int K = b->n_hyps > 8 ? 8 : b->n_hyps;
    if (K <= 0) return;

    int len0 = conch_beam_node_len(b, 0);
    int32_t st_ids0[512], st_frm0[512];
    conch_word_t st_W0[512];
    int32_t* ids0 = (len0 <= 512) ? st_ids0 : (int32_t*)malloc((size_t)len0 * sizeof(int32_t));
    int32_t* frm0 = (len0 <= 512) ? st_frm0 : (int32_t*)malloc((size_t)len0 * sizeof(int32_t));
    conch_word_t* W0 = (len0 + 2 <= 512) ? st_W0 : (conch_word_t*)malloc((size_t)(len0 + 2) * sizeof(conch_word_t));

    int n0 = (ids0 && frm0 && len0 > 0) ? conch_beam_get_tokens_timed(b, 0, ids0, frm0, len0) : 0;
    int M0 = (W0 && n0 > 0) ? conch_vocab_segment_words(&c->vocab, ids0, frm0, n0,
                                                         c->cfg.spoken_punct, (is_pause || is_flush), W0, len0 + 2) : 0;
    int start0 = align_committed_words(c, W0, M0);
    int pause_age = (L > 8) ? L : 8;
    int blank_run = is_pass2 ? c->p2_blank_run : c->p1_blank_run;
    bool tail_pause = is_pause || is_flush ||
        (M0 > start0 && blank_run >= 8 && ((T1 - 1) - W0[M0 - 1].end_frame) >= pause_age);
    if (tail_pause && M0 > 0) W0[M0 - 1].complete = true;

    int last_ready0 = -1;
    for (int w = start0; w < M0; w++) {
        if (!W0[w].complete) break;
        if (!is_pause && !is_flush && !(tail_pause && w == M0 - 1) && ((T1 - 1) - W0[w].end_frame) < L) break;
        last_ready0 = w;
    }
    c->has_uncommitted_tail = (M0 > start0);

    if (last_ready0 >= start0) {
        conch_word_t* W = W0;
        int M = M0, start_w = start0;
        conch_word_t* W_alt = NULL;
        int32_t* seqs[8] = { ids0 };
        int32_t* frms[8] = { frm0 };
        int lens[8] = { n0 };
        int k_alloc = 1;

        if ((is_flush || c->cfg.word_lm_rescore) && c->cfg.use_rescore && K > 1 && (!is_pass2 || (ac_feats && ac_rows > 0))) {
            const int32_t* ptrs[8] = { ids0 };
            float tot[8] = { b->hyps[0].score };
            for (int i = 1; i < K; i++) {
                int len = conch_beam_node_len(b, i);
                seqs[i] = (int32_t*)malloc((size_t)(len > 0 ? len : 1) * sizeof(int32_t));
                frms[i] = (int32_t*)malloc((size_t)(len > 0 ? len : 1) * sizeof(int32_t));
                if (seqs[i] && frms[i] && len > 0) {
                    lens[i] = conch_beam_get_tokens_timed(b, i, seqs[i], frms[i], len);
                }
                ptrs[i] = seqs[i];
                tot[i] = b->hyps[i].score;
                k_alloc = i + 1;
            }
            float ac_sc[8], lm_sc[8];
            if (conch_engine_rescore_opts(c->eng, ac_feats, ac_rows, ptrs, lens, K,
                                          is_pass2, true, ac_sc, lm_sc) == 0) {
                for (int i = 0; i < K; i++) tot[i] += c->cfg.ac_weight * ac_sc[i] + c->cfg.lm_weight * lm_sc[i];
            }
            int best = 0;
            for (int i = 1; i < K; i++) if (tot[i] > tot[best]) best = i;
            if (best != 0) {
                int wcap = lens[best] + 2;
                W_alt = (conch_word_t*)malloc((size_t)wcap * sizeof(conch_word_t));
                if (W_alt) {
                    W = W_alt;
                    M = conch_vocab_segment_words(&c->vocab, seqs[best], frms[best], lens[best],
                                                  c->cfg.spoken_punct, (is_pause || is_flush), W, wcap);
                    start_w = align_committed_words(c, W, M);
                    if (tail_pause && M > 0) W[M - 1].complete = true;
                }
            }
        }

        int emitted_to = start_w;
        for (int w = start_w; w < M; w++) {
            if (!W[w].complete) break;
            if (!is_pause && !is_flush && !(tail_pause && w == M - 1) && ((T1 - 1) - W[w].end_frame) < L) break;
            if (W[w].text[0]) {
                push_committed_word(c, W[w].text, W[w].end_frame);
                c->cfg.word_cb(c->cfg.word_ctx, W[w].text, is_pass2);
            }
            emitted_to = w + 1;
        }
        c->has_uncommitted_tail = (emitted_to < M);
        free(W_alt);
        for (int i = 1; i < k_alloc; i++) { free(seqs[i]); free(frms[i]); }
    }

    if (ids0 != st_ids0) free(ids0);
    if (frm0 != st_frm0) free(frm0);
    if (W0 != st_W0) free(W0);
}

static int commit_words_step(conch_t* c, bool is_pause, bool is_flush) {
    if (!c->cfg.word_stream || !c->cfg.word_cb) return 0;
    int L = c->cfg.word_lookahead;
    if (c->cfg.word_pass == 1) {
        if (c->p1_frames == 0) return 0;
        emit_words_from_beam(c, &c->beam1, c->ef1_hist.data, c->ef1_hist.rows,
                             c->p1_frames, L, false, is_pause, is_flush);
        return 0;
    }

    if (c->ef1_hist.rows == 0) return 0;
    int T1 = c->ef1_hist.rows;
    if (!is_pause && !is_flush) {
        if (L >= LOOKAHEAD_FRAMES) {
            if (c->casc_frames.rows <= c->last_eval_casc_rows && !(c->p2_blank_run >= 8 && c->p2_blank_run < 12 && c->has_uncommitted_tail)) return 0;
        } else {
            bool trigger = (c->casc_frames.rows > c->last_eval_casc_rows) || (c->p2_blank_run >= 8 && c->p2_blank_run < 12 && c->has_uncommitted_tail);
            if (!trigger) {
                int p1_len = conch_beam_node_len(&c->beam1, 0);
                if (p1_len > 0) {
                    int32_t st_i[512], st_f[512];
                    conch_word_t st_w[512];
                    int32_t* p1_ids = (p1_len <= 512) ? st_i : (int32_t*)malloc((size_t)p1_len * sizeof(int32_t));
                    int32_t* p1_frm = (p1_len <= 512) ? st_f : (int32_t*)malloc((size_t)p1_len * sizeof(int32_t));
                    conch_word_t* p1w = (p1_len + 1 <= 512) ? st_w : (conch_word_t*)malloc((size_t)(p1_len + 1) * sizeof(conch_word_t));
                    if (p1_ids && p1_frm && p1w) {
                        int n1 = conch_beam_get_tokens_timed(&c->beam1, 0, p1_ids, p1_frm, p1_len);
                        int nw1 = conch_vocab_segment_words(&c->vocab, p1_ids, p1_frm, n1, c->cfg.spoken_punct, false, p1w, p1_len + 1);
                        int ready1 = 0;
                        for (int w = 0; w < nw1; w++) {
                            if (p1w[w].complete && ((T1 - 1) - p1w[w].end_frame) >= L) ready1 = w + 1;
                            else break;
                        }
                        if (ready1 > c->last_burst_p1_nw) { trigger = true; c->last_burst_p1_nw = ready1; }
                        else if ((nw1 > c->n_committed || c->has_uncommitted_tail) && (T1 - c->last_eval_ef1_rows >= 10)) trigger = true;
                    }
                    if (p1_ids != st_i) free(p1_ids);
                    if (p1_frm != st_f) free(p1_frm);
                    if (p1w != st_w) free(p1w);
                } else if (c->has_uncommitted_tail && (T1 - c->last_eval_ef1_rows >= 10)) {
                    trigger = true;
                }
            }
            if (!trigger) return 0;
        }
    }

    bool did_snap = false;
    int snap_pend_len = 0, snap_casc_seen = 0, snap_casc_rows = 0;
    if (!is_flush && (L < LOOKAHEAD_FRAMES || is_pause || (c->p2_blank_run >= 8 && c->p2_blank_run < 12)) && c->snap_casc_state) {
        if (ensure_scratch(c, 64) != 0) return -1;
        if (conch_engine_casc_save(c->eng, c->snap_casc_state, c->snap_casc_pend, &snap_pend_len) != 0) return -1;
        if (conch_beam_save(&c->beam2, &c->snap_beam2) != 0) return -1;
        snap_casc_seen = c->casc_seen; snap_casc_rows = c->casc_frames.rows; did_snap = true;

        float zeros[LOOKAHEAD_FRAMES * 384];
        memset(zeros, 0, sizeof(zeros));
        int nz = conch_engine_casc_step(c->eng, zeros, LOOKAHEAD_FRAMES, c->scratch_cf);
        int nf = (nz >= 0 && consume_cascaded(c, c->scratch_cf, nz) == 0) ? conch_engine_casc_flush(c->eng, c->scratch_cf) : -1;
        if (nf < 0 || consume_cascaded(c, c->scratch_cf, nf) != 0) {
            conch_engine_casc_restore(c->eng, c->snap_casc_state, c->snap_casc_pend, snap_pend_len);
            conch_beam_restore(&c->beam2, &c->snap_beam2);
            c->casc_seen = snap_casc_seen; c->casc_frames.rows = snap_casc_rows;
            return -1;
        }
    }

    emit_words_from_beam(c, &c->beam2, c->casc_frames.data, c->casc_frames.rows,
                         T1, L, true, is_pause, is_flush);

    if (did_snap) {
        conch_engine_casc_restore(c->eng, c->snap_casc_state, c->snap_casc_pend, snap_pend_len);
        conch_beam_restore(&c->beam2, &c->snap_beam2);
        c->casc_seen = snap_casc_seen; c->casc_frames.rows = snap_casc_rows;
    }
    c->last_eval_ef1_rows = T1;
    c->last_eval_casc_rows = c->casc_frames.rows;
    return 0;
}

int conch_accept_pcm_f32_gated(conch_t* c, const float* pcm, int n_samples, bool run_pass2, int speech_gate,
                               char* out_p1, size_t p1_cap, char* out_p2, size_t p2_cap) {
    if (c->has_mm_dsp && !c->cfg.enroll_only) {
        int max_mm = n_samples / CONCH_MM_FRAME_STEP + 8;
        if (max_mm > c->mm_mel_cap) {
            float* nb = (float*)realloc(c->scratch_mm_mel40, (size_t)max_mm * CONCH_MM_MELS * sizeof(float));
            if (!nb) return -1;
            c->scratch_mm_mel40 = nb; c->mm_mel_cap = max_mm;
        }
        int n_mm = conch_mm_dsp_process(&c->mm_dsp, pcm, n_samples, c->scratch_mm_mel40, max_mm);
        if (n_mm > 0 && conch_engine_mm_step(c->eng, c->scratch_mm_mel40, n_mm) != 0) return -1;
    }

    int max_raw = (n_samples / CONCH_DSP_FRAME_STEP + 4) / 3 + 4;
    if (ensure_scratch(c, max_raw) != 0) return -1;

    int n_raw = conch_dsp_process_raw512(&c->dsp, pcm, n_samples, c->scratch_raw512, c->scratch_frm_rms, max_raw);
    if (n_raw <= 0) return 0;

    if (c->cfg.enroll_only) {
        if (conch_engine_speaker_step(c->eng, c->scratch_raw512, n_raw, c->vm_emb) > 0) c->has_vm_emb = true;
        return 0;
    }

    if (c->cfg.use_langid && speech_gate != 0) {
        if (speech_gate > 0) {
            conch_engine_langid_step(c->eng, c->scratch_raw512, n_raw, NULL);
        } else {
            for (int f = 0; f < n_raw; f++) {
                if (c->scratch_frm_rms[f] > c->lid_peak_rms) c->lid_peak_rms = c->scratch_frm_rms[f];
            }
            float thr = fmaxf(60.0f, 0.08f * c->lid_peak_rms);
            int n_act = 0;
            for (int f = 0; f < n_raw; f++) {
                if (c->scratch_frm_rms[f] > thr) {
                    memcpy(c->scratch_lid_raw512 + (size_t)n_act * 512, c->scratch_raw512 + (size_t)f * 512, 512 * sizeof(float));
                    n_act++;
                }
            }
            if (n_act > 0) conch_engine_langid_step(c->eng, c->scratch_lid_raw512, n_act, NULL);
        }
    }
    if (c->cfg.use_diarize) conch_engine_diar_step(c->eng, c->scratch_raw512, n_raw, on_diar_snap, c, NULL);
    if (c->cfg.use_scd) conch_engine_scd_step(c->eng, c->scratch_raw512, n_raw);

    const float* mel_asr = c->scratch_raw512;
    int n_mel = 0;
    bool enh_on = (c->cfg.use_enhancer < 0) ? (c->cfg.mode != CONCH_MODE_CONTINUOUS) : (c->cfg.use_enhancer > 0);
    if (enh_on) {
        int ne_total = 0;
        for (int f = 0; f < n_raw; f++) {
            const float* raw_f = c->scratch_raw512 + (size_t)f * 512;
            if (c->cfg.use_voice_match && conch_engine_speaker_step(c->eng, raw_f, 1, c->vm_emb) > 0) c->has_vm_emb = true;
            const float* spk_vec = c->has_target_emb ? c->target_emb : (c->has_vm_emb ? c->vm_emb : NULL);
            int ne = conch_engine_enhancer_step(c->eng, raw_f, 1, spk_vec, c->scratch_clean512 + (size_t)ne_total * 512);
            if (ne < 0) return -1;
            ne_total += ne;
        }
        mel_asr = c->scratch_clean512;
        n_mel = ne_total;
    } else {
        if (c->cfg.use_voice_match && conch_engine_speaker_step(c->eng, c->scratch_raw512, n_raw, c->vm_emb) > 0) c->has_vm_emb = true;
        n_mel = n_raw;
    }

    int n_feat = 0;
    if (n_mel > 0) {
        n_feat = conch_dsp_normalize_and_stack(&c->dsp, mel_asr, n_mel, c->scratch_norm512, c->scratch_feat1024);
        if (c->cfg.use_ep) conch_engine_ep_step(c->eng, c->scratch_norm512, n_mel, c->ep_probs);
    }

    int updated = 0;
    if (n_feat > 0) {
        int n_ef1 = conch_engine_enc1_step(c->eng, c->scratch_feat1024, n_feat, c->scratch_ef1);
        if (n_ef1 < 0) return -1;
        if (n_ef1 > 0) {
            updated = 1;
            if (conch_beam_step_frames(&c->beam1, c->scratch_ef1, n_ef1) != 0) return -1;
            c->p1_frames += n_ef1;
            int cur_p1_len = conch_beam_node_len(&c->beam1, 0);
            if (cur_p1_len > c->p1_last_node_len) {
                c->p1_last_node_len = cur_p1_len;
                c->p1_blank_run = 0;
            } else {
                c->p1_blank_run += n_ef1;
            }
            if (c->cfg.mode == CONCH_MODE_NATCON) {
                int32_t ct, pt; conch_beam_best_state(&c->beam1, &ct, &pt);
                if (conch_engine_joint_aux(c->eng, c->scratch_ef1 + (size_t)(n_ef1 - 1) * 384, ct, pt, c->last_aux) == 0) c->has_aux = true;
            }
            bool want_pass2 = run_pass2 && !(c->cfg.word_stream && c->cfg.word_pass == 1);
            if (!want_pass2 || (c->cfg.word_stream && c->cfg.word_pass == 2)) {
                if (fmat_append(&c->ef1_hist, c->scratch_ef1, n_ef1) != 0) return -1;
            }
            if (want_pass2) {
                c->pass2_ran_live = true;
                int n_cf = conch_engine_casc_step(c->eng, c->scratch_ef1, n_ef1, c->scratch_cf);
                if (n_cf < 0 || consume_cascaded(c, c->scratch_cf, n_cf) != 0) return -1;
            }
            if (c->cfg.word_stream) {
                if (commit_words_step(c, false, false) != 0) return -1;
            }
        }
    }

    if (updated && !c->cfg.word_stream) {
        if (out_p1 && p1_cap) decode_best(&c->beam1, &c->vocab, c->cfg.spoken_punct, out_p1, p1_cap);
        if (out_p2 && p2_cap) {
            if (run_pass2) decode_best(&c->beam2, &c->vocab, c->cfg.spoken_punct, out_p2, p2_cap);
            else out_p2[0] = '\0';
        }
    }
    return updated;
}

int conch_accept_pcm_f32(conch_t* c, const float* pcm, int n_samples, bool run_pass2,
                         char* out_p1, size_t p1_cap, char* out_p2, size_t p2_cap) {
    return conch_accept_pcm_f32_gated(c, pcm, n_samples, run_pass2, -1, out_p1, p1_cap, out_p2, p2_cap);
}

int conch_accept_pcm_s16(conch_t* c, const int16_t* pcm, int n_samples, bool run_pass2,
                         char* out_p1, size_t p1_cap, char* out_p2, size_t p2_cap) {
    float buf[4096];
    int any_upd = 0;
    for (int off = 0; off < n_samples; off += 4096) {
        int n = n_samples - off; if (n > 4096) n = 4096;
        for (int i = 0; i < n; i++) buf[i] = (float)pcm[off + i];
        int rc = conch_accept_pcm_f32_gated(c, buf, n, run_pass2, -1, out_p1, p1_cap, out_p2, p2_cap);
        if (rc < 0) return -1;
        if (rc > 0) any_upd = 1;
    }
    return any_upd;
}

static void assign_diarization(conch_t* c, conch_result_t* out) {
    float last_emb[CONCH_SPK_DIM];
    int n_snaps = c->diar_snaps.rows;
    const float* snaps = c->diar_snaps.data;
    if (n_snaps == 0) {
        if (conch_engine_diar_step(c->eng, NULL, 0, NULL, NULL, last_emb) <= 0) return;
        n_snaps = 1; snaps = last_emb;
    }
    conch_diar_seg_t* segs = (conch_diar_seg_t*)malloc((size_t)n_snaps * sizeof(conch_diar_seg_t));
    if (!segs) return;
    int n_seg = 0;
    for (int s = 0; s < n_snaps; s++) {
        const float* emb = snaps + (size_t)s * CONCH_SPK_DIM;
        char lbl[64]; float score = 1.0f;
        float mcos = 0.0f;
        const char* matched = (c->spk_db.count > 0)
            ? conch_speaker_db_match(&c->spk_db, emb, c->cfg.vm_thresh, &mcos) : NULL;
        if (matched) {
            snprintf(lbl, sizeof(lbl), "%s", matched); score = mcos;
        } else {
            int best_i = -1; float best_cos = -2.0f;
            for (int k = 0; k < c->diar_cluster_cnt; k++) {
                double d = 0.0;
                for (int j = 0; j < CONCH_SPK_DIM; j++) d += (double)emb[j] * (double)c->diar_clusters[k].emb[j];
                if ((float)d > best_cos) { best_cos = (float)d; best_i = k; }
            }
            if (best_i >= 0 && best_cos >= 0.55f) {
                diar_cluster_t* cl = &c->diar_clusters[best_i];
                for (int j = 0; j < CONCH_SPK_DIM; j++) cl->emb[j] = (cl->emb[j] * (float)cl->count + emb[j]) / (float)(cl->count + 1);
                l2_norm_256(cl->emb);
                cl->count++;
                snprintf(lbl, sizeof(lbl), "%s", cl->name); score = best_cos;
            } else {
                if (c->diar_cluster_cnt >= c->diar_cluster_cap) {
                    int ncap = c->diar_cluster_cap ? c->diar_cluster_cap * 2 : 8;
                    diar_cluster_t* nc = (diar_cluster_t*)realloc(c->diar_clusters, (size_t)ncap * sizeof(diar_cluster_t));
                    if (!nc) break;
                    c->diar_clusters = nc; c->diar_cluster_cap = ncap;
                }
                diar_cluster_t* cl = &c->diar_clusters[c->diar_cluster_cnt++];
                snprintf(cl->name, sizeof(cl->name), "Speaker %d", c->diar_cluster_cnt);
                memcpy(cl->emb, emb, CONCH_SPK_DIM * sizeof(float));
                cl->count = 1;
                snprintf(lbl, sizeof(lbl), "%s", cl->name); score = 1.0f;
            }
        }
        if (n_seg == 0 || strcmp(segs[n_seg - 1].label, lbl) != 0) {
            snprintf(segs[n_seg].label, sizeof(segs[n_seg].label), "%s", lbl);
            segs[n_seg].score = score;
            n_seg++;
        }
    }
    out->diar_segs = segs;
    out->diar_count = n_seg;
}

int conch_flush(conch_t* c, conch_result_t* out) {
    memset(out, 0, sizeof(*out));
    if (c->cfg.enroll_only) {
        out->pass1 = strdup(""); out->pass2 = strdup(""); out->final_text = strdup("");
        if (c->has_vm_emb) { out->has_speaker_emb = true; memcpy(out->speaker_emb, c->vm_emb, sizeof(c->vm_emb)); }
        return 0;
    }

    float tail_feat[4 * 1024];
    int n_tail = 0;
    float cl_rem[2 * 512];
    const float* spk_vec = c->has_target_emb ? c->target_emb : (c->has_vm_emb ? c->vm_emb : NULL);
    int n_cl = conch_engine_enhancer_flush(c->eng, spk_vec, cl_rem);
    if (n_cl > 0) {
        float norm_rem[2 * 512];
        int nf = conch_dsp_normalize_and_stack(&c->dsp, cl_rem, n_cl, norm_rem, tail_feat);
        if (c->cfg.use_ep) conch_engine_ep_step(c->eng, norm_rem, n_cl, c->ep_probs);
        n_tail += nf;
    }
    n_tail += conch_dsp_flush_1024(&c->dsp, tail_feat + (size_t)n_tail * 1024);

    float ef1_tail[64 * 384];
    int n_ef1_tail = 0;
    if (n_tail > 0) {
        int n = conch_engine_enc1_step(c->eng, tail_feat, n_tail, ef1_tail);
        if (n < 0) return -1;
        n_ef1_tail += n;
    }
    {
        int n = conch_engine_enc1_flush(c->eng, ef1_tail + (size_t)n_ef1_tail * 384);
        if (n < 0) return -1;
        n_ef1_tail += n;
    }
    if (n_ef1_tail > 0) {
        if (conch_beam_step_frames(&c->beam1, ef1_tail, n_ef1_tail) != 0) return -1;
        c->p1_frames += n_ef1_tail;
        if (c->cfg.mode == CONCH_MODE_NATCON) {
            int32_t ct, pt; conch_beam_best_state(&c->beam1, &ct, &pt);
            if (conch_engine_joint_aux(c->eng, ef1_tail + (size_t)(n_ef1_tail - 1) * 384, ct, pt, c->last_aux) == 0) c->has_aux = true;
        }
        if ((!c->pass2_ran_live || (c->cfg.word_stream && c->cfg.word_pass == 1)) &&
            fmat_append(&c->ef1_hist, ef1_tail, n_ef1_tail) != 0) return -1;
    }

    float flush_zeros[LOOKAHEAD_FRAMES * 384];
    memset(flush_zeros, 0, sizeof(flush_zeros));
    if (c->cfg.word_stream && c->cfg.word_pass == 1) {
        /* Pass-1 lowest-latency mode skips Pass-2 cascaded encoder */
    } else if (c->pass2_ran_live) {
        int max_out = n_ef1_tail + LOOKAHEAD_FRAMES + 32;
        if (ensure_scratch(c, max_out) != 0) return -1;
        if (n_ef1_tail > 0) { int nc = conch_engine_casc_step(c->eng, ef1_tail, n_ef1_tail, c->scratch_cf); if (nc < 0 || consume_cascaded(c, c->scratch_cf, nc) != 0) return -1; }
        int nz = conch_engine_casc_step(c->eng, flush_zeros, LOOKAHEAD_FRAMES, c->scratch_cf);
        if (nz < 0 || consume_cascaded(c, c->scratch_cf, nz) != 0) return -1;
        int nf = conch_engine_casc_flush(c->eng, c->scratch_cf);
        if (nf < 0 || consume_cascaded(c, c->scratch_cf, nf) != 0) return -1;
    } else if (c->ef1_hist.rows > 0) {
        if (fmat_append(&c->ef1_hist, flush_zeros, LOOKAHEAD_FRAMES) != 0) return -1;
        if (ensure_scratch(c, c->ef1_hist.rows + 32) != 0) return -1;
        int nc = conch_engine_casc_step(c->eng, c->ef1_hist.data, c->ef1_hist.rows, c->scratch_cf);
        if (nc < 0 || consume_cascaded(c, c->scratch_cf, nc) != 0) return -1;
        int nf = conch_engine_casc_flush(c->eng, c->scratch_cf);
        if (nf < 0 || consume_cascaded(c, c->scratch_cf, nf) != 0) return -1;
    }

    if (c->cfg.word_stream) {
        commit_words_step(c, true, true);
    }

    char p1_buf[TEXT_BUF_CAP], p2_buf[TEXT_BUF_CAP], fin_buf[TEXT_BUF_CAP];
    decode_best(&c->beam1, &c->vocab, c->cfg.spoken_punct, p1_buf, sizeof(p1_buf));
    decode_best(&c->beam2, &c->vocab, c->cfg.spoken_punct, p2_buf, sizeof(p2_buf));
    snprintf(fin_buf, sizeof(fin_buf), "%s", p2_buf[0] ? p2_buf : p1_buf);

    if (c->cfg.use_rescore && c->beam2.n_hyps > 1 && c->casc_frames.rows > 0) {
        int K = c->beam2.n_hyps > 8 ? 8 : c->beam2.n_hyps;
        int32_t* seqs[8] = {0}; int lens[8] = {0}; const int32_t* ptrs[8] = {0};
        for (int i = 0; i < K; i++) {
            int len = c->beam2.nodes[c->beam2.hyps[i].node_id].len; lens[i] = len;
            seqs[i] = (int32_t*)malloc((size_t)(len > 0 ? len : 1) * sizeof(int32_t));
            if (seqs[i] && len > 0) conch_beam_get_tokens(&c->beam2, i, seqs[i], len);
            ptrs[i] = seqs[i];
        }
        float ac_sc[8], lm_sc[8];
        if (conch_engine_rescore(c->eng, c->casc_frames.data, c->casc_frames.rows, ptrs, lens, K, ac_sc, lm_sc) == 0) {
            int best_i = 0; float best_tot = -1e30f;
            for (int i = 0; i < K; i++) {
                float tot = c->beam2.hyps[i].score + c->cfg.ac_weight * ac_sc[i] + c->cfg.lm_weight * lm_sc[i];
                if (tot > best_tot) { best_tot = tot; best_i = i; }
            }
            conch_vocab_decode(&c->vocab, ptrs[best_i], lens[best_i], false, c->cfg.spoken_punct, fin_buf, sizeof(fin_buf));
        }
        for (int i = 0; i < K; i++) free(seqs[i]);
        if (!fin_buf[0]) snprintf(fin_buf, sizeof(fin_buf), "%s", p2_buf[0] ? p2_buf : p1_buf);
    }

    out->pass1 = strdup(p1_buf); out->pass2 = strdup(p2_buf); out->final_text = strdup(fin_buf);
    if (c->cfg.use_ep) { out->has_ep = true; memcpy(out->ep_probs, c->ep_probs, sizeof(c->ep_probs)); }
    if (c->has_aux) { out->has_joint_aux = true; memcpy(out->joint_aux, c->last_aux, sizeof(c->last_aux)); }
    if (c->has_vm_emb) {
        out->has_speaker_emb = true; memcpy(out->speaker_emb, c->vm_emb, sizeof(c->vm_emb));
        if (c->cfg.use_voice_match) {
            float cos = 0.0f;
            const char* nm = conch_speaker_db_match(&c->spk_db, c->vm_emb, c->cfg.vm_thresh, &cos);
            out->has_speaker = true; out->speaker_cos = cos; out->speaker_name = nm ? strdup(nm) : NULL;
        }
    }
    if (c->cfg.use_langid) {
        float probs[79];
        if (conch_engine_langid_flush(c->eng, probs) > 0) {
            int top3[3] = {-1, -1, -1};
            for (int i = 0; i < 79; i++) {
                if (top3[0] < 0 || probs[i] > probs[top3[0]]) { top3[2] = top3[1]; top3[1] = top3[0]; top3[0] = i; }
                else if (top3[1] < 0 || probs[i] > probs[top3[1]]) { top3[2] = top3[1]; top3[1] = i; }
                else if (top3[2] < 0 || probs[i] > probs[top3[2]]) { top3[2] = i; }
            }
            for (int k = 0; k < 3 && top3[k] >= 0; k++) {
                snprintf(out->langid_top[k].code, sizeof(out->langid_top[k].code), "%s", conch_engine_langid_name(c->eng, top3[k]));
                out->langid_top[k].prob = probs[top3[k]];
                out->langid_count++;
            }
        }
    }
    if (c->cfg.use_diarize) assign_diarization(c, out);
    if (c->cfg.use_scd && conch_engine_has_scd(c->eng)) {
        char sbuf[8192];
        if (conch_engine_scd_flush(c->eng, sbuf, sizeof(sbuf)) == 0) {
            out->has_scd = true;
            out->scd_text = strdup(sbuf);
        }
    }
    if (c->cfg.use_magic_mic && conch_engine_has_magic_mic(c->eng)) {
        if (conch_engine_mm_predict(c->eng, out->final_text, &out->mm_acoustic, &out->mm_combined) == 0) {
            out->has_magic_mic = true;
        }
    }
    return 0;
}

void conch_result_free(conch_result_t* res) {
    if (!res) return;
    free(res->pass1); free(res->pass2); free(res->final_text);
    free(res->speaker_name); free(res->diar_segs); free(res->scd_text);
    memset(res, 0, sizeof(*res));
}

void conch_ep_probs(const conch_t* c, float out_probs4[4]) {
    memcpy(out_probs4, c->ep_probs, sizeof(c->ep_probs));
}

int conch_pause_burst(conch_t* c) {
    if (!c || !c->cfg.word_stream) return 0;
    return commit_words_step(c, true, false);
}

bool conch_has_uncommitted(const conch_t* c) {
    return c ? c->has_uncommitted_tail : false;
}

bool conch_can_soft_reset(const conch_t* c, int min_blank_frames, int min_hist_frames) {
    if (!c) return false;
    return c->p1_blank_run >= min_blank_frames && c->p1_frames >= min_hist_frames && !c->has_uncommitted_tail;
}

void conch_soft_reset(conch_t* c) {
    if (!c) return;
    c->dsp.has_norm_prev = false;
    conch_engine_reset_asr(c->eng);
    conch_beam_reset(&c->beam1);
    conch_beam_reset(&c->beam2);
    clear_committed_words(c);
    c->pass2_ran_live = false;
    c->casc_seen = 0;
    c->ef1_hist.rows = 0;
    c->casc_frames.rows = 0;
    c->p1_last_node_len = 0;
    c->p1_blank_run = 0;
    c->p2_last_node_len = 0;
    c->p2_blank_run = 0;
    c->last_eval_ef1_rows = 0;
    c->last_eval_casc_rows = 0;
    c->last_burst_p1_nw = 0;
    c->p1_frames = 0;
    c->has_uncommitted_tail = false;
}
