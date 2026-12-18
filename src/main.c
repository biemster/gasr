#define _POSIX_C_SOURCE 200809L
#include "conch.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void print_json_escaped(const char* s) {
    putchar('"');
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') printf("\\%c", c);
        else if (c == '\n') fputs("\\n", stdout);
        else if (c < 0x20) printf("\\u%04x", c);
        else putchar(c);
    }
    putchar('"');
}

typedef struct {
    bool jsonl;
} word_emit_ctx_t;

static void on_word_emit(void* ctx, const char* word, bool is_pass2) {
    const word_emit_ctx_t* wc = (const word_emit_ctx_t*)ctx;
    if (!word || !word[0]) return;
    if (wc && wc->jsonl) {
        fputs("{\"type\":\"word\",\"word\":", stdout);
        print_json_escaped(word);
        printf(",\"pass\":%d}\n", is_pass2 ? 2 : 1);
    } else {
        fputs(word, stdout);
        putchar('\n');
    }
    fflush(stdout);
}

static void print_result(const conch_result_t* r, double dur_s, double elapsed_s, bool jsonl) {
    if (jsonl) {
        fputs("{\"type\":\"final\",\"text\":", stdout); print_json_escaped(r->final_text);
        fputs(",\"pass1\":", stdout); print_json_escaped(r->pass1);
        fputs(",\"pass2\":", stdout); print_json_escaped(r->pass2);
        if (r->has_speaker) {
            fputs(",\"speaker\":", stdout);
            if (r->speaker_name) print_json_escaped(r->speaker_name); else fputs("null", stdout);
            printf(",\"speaker_cos\":%.4f", r->speaker_cos);
        }
        if (r->langid_count > 0) {
            fputs(",\"langid\":[", stdout);
            for (int i = 0; i < r->langid_count; i++) {
                if (i) putchar(',');
                fputs("{\"lang\":", stdout); print_json_escaped(r->langid_top[i].code);
                printf(",\"prob\":%.4f}", r->langid_top[i].prob);
            }
            putchar(']');
        }
        if (r->diar_count > 0) {
            fputs(",\"diarization\":[", stdout);
            for (int i = 0; i < r->diar_count; i++) {
                if (i) putchar(',');
                fputs("{\"speaker\":", stdout); print_json_escaped(r->diar_segs[i].label);
                printf(",\"score\":%.4f}", r->diar_segs[i].score);
            }
            putchar(']');
        }
        if (r->has_scd) { fputs(",\"scd\":", stdout); print_json_escaped(r->scd_text); }
        if (r->has_magic_mic) printf(",\"magic_mic\":{\"acoustic\":%.4f,\"combined\":%.4f}", r->mm_acoustic, r->mm_combined);
        if (dur_s > 0.0) printf(",\"audio_s\":%.3f,\"elapsed_ms\":%.1f,\"rtf\":%.4f", dur_s, elapsed_s * 1000.0, elapsed_s / dur_s);
        fputs("}\n", stdout);
        fflush(stdout);
        return;
    }
    printf("[Pass-1] %s\n", r->pass1);
    printf("[Pass-2] %s\n", r->pass2);
    printf("[Final ] %s\n", r->final_text);
    if (r->langid_count > 0) {
        fputs("[LangID] ", stdout);
        for (int i = 0; i < r->langid_count; i++) printf("%s%s:%.2f", i ? ", " : "", r->langid_top[i].code, r->langid_top[i].prob);
        putchar('\n');
    }
    if (r->has_speaker) printf("[VoiceM] %s (cos=%.3f)\n", r->speaker_name ? r->speaker_name : "Unknown", r->speaker_cos);
    if (r->diar_count > 0) {
        fputs("[Diarize] ", stdout);
        for (int i = 0; i < r->diar_count; i++) printf("%s%s(%.2f)", i ? " -> " : "", r->diar_segs[i].label, r->diar_segs[i].score);
        putchar('\n');
    }
    if (r->has_scd) printf("[SCD   ] %s\n", r->scd_text);
    if (r->has_ep) printf("[EP    ] speech=%.3f, init_sil=%.3f, pause=%.3f, eos=%.3f\n", r->ep_probs[0], r->ep_probs[1], r->ep_probs[2], r->ep_probs[3]);
    if (r->has_joint_aux) printf("[JntAux] [%.3f, %.3f, %.3f, %.3f]\n", r->joint_aux[0], r->joint_aux[1], r->joint_aux[2], r->joint_aux[3]);
    if (r->has_magic_mic) printf("[MagicM] acoustic=%.3f, combined=%.3f\n", r->mm_acoustic, r->mm_combined);
    if (dur_s > 0.0) printf("[Timing] audio=%.2fs, elapsed=%.1fms (RTF=%.3f, %.1fx RT)\n", dur_s, elapsed_s * 1000.0, elapsed_s / dur_s, dur_s / elapsed_s);
    fflush(stdout);
}

static int save_enrollment(const conch_result_t* r, const char* enroll_name, const char* db_path, bool jsonl) {
    if (!r->has_speaker_emb) { fprintf(stderr, "Enrollment failed: no speech frames processed.\n"); return 1; }
    conch_speaker_db_t db;
    conch_speaker_db_load(&db, db_path);
    if (conch_speaker_db_upsert(&db, enroll_name, r->speaker_emb) != 0 || conch_speaker_db_save(&db, db_path) != 0) {
        conch_speaker_db_free(&db); fprintf(stderr, "Failed saving speaker DB: %s\n", db_path); return 1;
    }
    conch_speaker_db_free(&db);
    if (jsonl) {
        fputs("{\"type\":\"enrolled\",\"speaker\":", stdout); print_json_escaped(enroll_name);
        fputs(",\"db\":", stdout); print_json_escaped(db_path); fputs("}\n", stdout);
    } else {
        printf("[Enrolled] Saved speaker profile '%s' to %s\n", enroll_name, db_path);
    }
    fflush(stdout);
    return 0;
}

static int16_t* load_wav_s16_16k(const char* path, int* out_samples) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open WAV: %s\n", path); return NULL; }
    uint8_t hdr[12];
    if (fread(hdr, 1, 12, f) != 12 || memcmp(hdr, "RIFF", 4) != 0 || memcmp(hdr + 8, "WAVE", 4) != 0) {
        fprintf(stderr, "Not a RIFF/WAVE file: %s\n", path); fclose(f); return NULL;
    }
    uint16_t fmt_tag = 0, ch = 0, bps = 0; uint32_t sr = 0;
    int16_t* pcm = NULL; int n_samples = 0;
    uint8_t chdr[8];
    while (fread(chdr, 1, 8, f) == 8) {
        uint32_t csz = (uint32_t)chdr[4] | ((uint32_t)chdr[5] << 8) | ((uint32_t)chdr[6] << 16) | ((uint32_t)chdr[7] << 24);
        if (memcmp(chdr, "fmt ", 4) == 0 && csz >= 16) {
            uint8_t fb[16]; if (fread(fb, 1, 16, f) != 16) break;
            fmt_tag = (uint16_t)(fb[0] | (fb[1] << 8)); ch = (uint16_t)(fb[2] | (fb[3] << 8));
            sr = (uint32_t)fb[4] | ((uint32_t)fb[5] << 8) | ((uint32_t)fb[6] << 16) | ((uint32_t)fb[7] << 24);
            bps = (uint16_t)(fb[14] | (fb[15] << 8));
            if (csz > 16) fseek(f, (long)(csz - 16), SEEK_CUR);
        } else if (memcmp(chdr, "data", 4) == 0) {
            if (fmt_tag != 1 || ch != 1 || sr != 16000 || bps != 16) {
                fprintf(stderr, "WAV must be PCM 16kHz mono s16le (got fmt=%u ch=%u sr=%u bps=%u)\n", fmt_tag, ch, sr, bps);
                fclose(f); return NULL;
            }
            n_samples = (int)(csz / 2U);
            pcm = (int16_t*)malloc((size_t)(n_samples > 0 ? n_samples : 1) * sizeof(int16_t));
            if (!pcm || fread(pcm, 2, (size_t)n_samples, f) != (size_t)n_samples) { free(pcm); pcm = NULL; }
            break;
        } else fseek(f, (long)(csz + (csz & 1U)), SEEK_CUR);
    }
    fclose(f);
    *out_samples = n_samples;
    return pcm;
}

static size_t read_exact_stdin(void* dst, size_t nbytes) {
    size_t got = 0; uint8_t* p = (uint8_t*)dst;
    while (got < nbytes) {
        ssize_t r = read(STDIN_FILENO, p + got, nbytes - got);
        if (r < 0) { if (errno == EINTR) continue; break; }
        if (r == 0) break;
        got += (size_t)r;
    }
    return got;
}

static int run_wav(conch_t* c, const char* path, bool stream_sim, int chunk_ms,
                   bool run_pass2, bool word_stream, bool jsonl, const char* enroll_name, const char* speaker_db) {
    int n_samples = 0;
    int16_t* pcm = load_wav_s16_16k(path, &n_samples);
    if (!pcm) return 1;
    double dur = (double)n_samples / 16000.0, t0 = now_sec();
    if ((stream_sim || word_stream) && !enroll_name) {
        int step = (16000 * chunk_ms) / 1000; if (step < 160) step = 160;
        char p1[4096], p2[4096], last_p1[4096] = "";
        for (int off = 0; off < n_samples; off += step) {
            int n = n_samples - off; if (n > step) n = step;
            int upd = conch_accept_pcm_s16(c, pcm + off, n, run_pass2, p1, sizeof(p1), p2, sizeof(p2));
            if (!word_stream && upd > 0 && strcmp(p1, last_p1) != 0) {
                if (jsonl) { fputs("{\"type\":\"partial\",\"pass1\":", stdout); print_json_escaped(p1); fputs("}\n", stdout); fflush(stdout); }
                else { printf("\r\x1b[2K[%5.2fs P1] %s", (double)(off + n) / 16000.0, p1); fflush(stdout); }
                snprintf(last_p1, sizeof(last_p1), "%s", p1);
            }
        }
        if (!word_stream && !jsonl) putchar('\n');
    } else {
        conch_accept_pcm_s16(c, pcm, n_samples, run_pass2, NULL, 0, NULL, 0);
    }
    conch_result_t res; conch_flush(c, &res);
    double dt = now_sec() - t0;
    int rc = enroll_name ? save_enrollment(&res, enroll_name, speaker_db, jsonl)
                         : (word_stream ? 0 : (print_result(&res, dur, dt, jsonl), 0));
    conch_result_free(&res); free(pcm);
    return rc;
}

static int run_stdin(conch_t* c, bool use_vad, int silence_ms, float vad_rms, float mic_gain,
                     bool run_pass2, bool use_ep, bool word_stream, bool jsonl,
                     const char* enroll_name, const char* speaker_db) {
    enum { CHUNK_SAMPLES = 960, PREROLL_N = 7 };
    int16_t raw_i16[CHUNK_SAMPLES];
    float preroll[PREROLL_N][CHUNK_SAMPLES], preroll_rms[PREROLL_N];
    int pr_head = 0, pr_len = 0;

    if (!use_vad) {
        size_t total = 0; double t0 = now_sec();
        int nv_sil = 0;
        for (;;) {
            size_t got = read_exact_stdin(raw_i16, sizeof(raw_i16)); if (got < 2) break;
            int n = (int)(got / 2);
            double sq = 0.0;
            for (int i = 0; i < n; i++) { double v = (double)raw_i16[i]; sq += v * v; }
            float rms = (float)sqrt(sq / (double)n);
            if (mic_gain > 0.0f) {
                float x[CHUNK_SAMPLES];
                for (int i = 0; i < n; i++) x[i] = fminf(32767.0f, fmaxf(-32768.0f, (float)raw_i16[i] * mic_gain));
                conch_accept_pcm_f32_gated(c, x, n, run_pass2, -1, NULL, 0, NULL, 0);
            } else {
                conch_accept_pcm_s16(c, raw_i16, n, run_pass2, NULL, 0, NULL, 0);
            }
            if (rms < 50.0f) nv_sil++; else nv_sil = 0;
            bool ep_p = false;
            if (use_ep && nv_sil == 3) {
                float ep[4]; conch_ep_probs(c, ep);
                if ((ep[2] + ep[3]) > 0.70f && ep[0] < 0.20f) ep_p = true;
            }
            if (word_stream && (nv_sil == 4 || ep_p) && conch_has_uncommitted(c)) {
                conch_pause_burst(c);
            }
            if (word_stream && nv_sil >= 10 && conch_can_soft_reset(c, 10, 60)) {
                conch_pause_burst(c);
                conch_soft_reset(c);
                nv_sil = 0;
            }
            total += (size_t)n;
        }
        conch_result_t res; conch_flush(c, &res);
        int rc = enroll_name ? save_enrollment(&res, enroll_name, speaker_db, jsonl)
                             : (word_stream ? 0 : (print_result(&res, (double)total / 16000.0, now_sec() - t0, jsonl), 0));
        conch_result_free(&res);
        return rc;
    }

    int silence_needed = silence_ms / 60; if (silence_needed < 1) silence_needed = 1;
    const float target_rms = 2200.0f;
    bool fixed_gain = (mic_gain > 0.0f); float cur_gain = fixed_gain ? mic_gain : 1.0f;
    bool auto_vad = (vad_rms <= 0.0f); float calib[8], noise_rms = 40.0f; int calib_n = 0;
    float start_thr = auto_vad ? 120.0f : vad_rms, stop_thr = auto_vad ? 75.0f : (vad_rms * 0.65f);
    bool in_speech = false; int speech_chunks = 0, silent_chunks = 0;
    char p1[4096], p2[4096], last_p1[4096] = ""; double utt_t0 = 0.0;

    for (;;) {
        size_t got = read_exact_stdin(raw_i16, sizeof(raw_i16)); if (got < 2) break;
        int n = (int)(got / 2);
        float x[CHUNK_SAMPLES]; double sum = 0.0, sq = 0.0;
        for (int i = 0; i < n; i++) sum += (double)raw_i16[i];
        float mean = (float)(sum / (double)n);
        for (int i = 0; i < n; i++) { x[i] = (float)raw_i16[i] - mean; sq += (double)x[i] * (double)x[i]; }
        float rms = (float)sqrt(sq / (double)n);

        if (auto_vad && calib_n < 8) {
            calib[calib_n++] = rms;
            if (n == CHUNK_SAMPLES) {
                memcpy(preroll[pr_head], x, sizeof(x)); preroll_rms[pr_head] = rms;
                pr_head = (pr_head + 1) % PREROLL_N; if (pr_len < PREROLL_N) pr_len++;
            }
            if (calib_n == 8) {
                for (int i = 0; i < 8; i++) for (int j = i + 1; j < 8; j++)
                    if (calib[j] < calib[i]) { float t = calib[i]; calib[i] = calib[j]; calib[j] = t; }
                noise_rms = fmaxf(15.0f, 0.5f * (calib[1] + calib[2]));
                start_thr = fmaxf(40.0f, noise_rms * 2.8f); stop_thr = fmaxf(25.0f, noise_rms * 1.7f);
            }
            continue;
        }

        if (!in_speech) {
            if (n == CHUNK_SAMPLES) {
                memcpy(preroll[pr_head], x, sizeof(x)); preroll_rms[pr_head] = rms;
                pr_head = (pr_head + 1) % PREROLL_N; if (pr_len < PREROLL_N) pr_len++;
            }
            if (auto_vad && rms < start_thr) {
                noise_rms = 0.94f * noise_rms + 0.06f * fmaxf(10.0f, rms);
                start_thr = fmaxf(40.0f, noise_rms * 2.8f); stop_thr = fmaxf(25.0f, noise_rms * 1.7f);
            }
            if (rms >= start_thr) {
                in_speech = true; speech_chunks = 1; silent_chunks = 0; utt_t0 = now_sec();
                if (!fixed_gain) {
                    float des = fminf(40.0f, fmaxf(0.5f, target_rms / fmaxf(rms, 10.0f))), peak_pr = 1.0f;
                    for (int k = 0; k < pr_len; k++) {
                        int idx = (pr_head - pr_len + k + PREROLL_N) % PREROLL_N;
                        for (int s = 0; s < CHUNK_SAMPLES; s++) { float a = fabsf(preroll[idx][s]); if (a > peak_pr) peak_pr = a; }
                    }
                    cur_gain = fminf(des, 30000.0f / peak_pr);
                }
                for (int k = 0; k < pr_len; k++) {
                    int idx = (pr_head - pr_len + k + PREROLL_N) % PREROLL_N;
                    float scaled[CHUNK_SAMPLES];
                    for (int s = 0; s < CHUNK_SAMPLES; s++) scaled[s] = fminf(32767.0f, fmaxf(-32768.0f, preroll[idx][s] * cur_gain));
                    conch_accept_pcm_f32_gated(c, scaled, CHUNK_SAMPLES, run_pass2,
                                               (preroll_rms[idx] >= stop_thr) ? 1 : 0, p1, sizeof(p1), p2, sizeof(p2));
                }
                pr_len = 0;
            }
            continue;
        }

        if (rms >= stop_thr) {
            silent_chunks = 0; speech_chunks++;
            if (!fixed_gain && rms >= start_thr) {
                float des = fminf(40.0f, fmaxf(0.5f, target_rms / fmaxf(rms, 10.0f)));
                cur_gain = 0.85f * cur_gain + 0.15f * des;
            }
        } else silent_chunks++;

        float peak = 1.0f;
        for (int i = 0; i < n; i++) { float a = fabsf(x[i]); if (a > peak) peak = a; }
        float safe_gain = fminf(cur_gain, 30000.0f / peak), scaled[CHUNK_SAMPLES];
        for (int i = 0; i < n; i++) scaled[i] = fminf(32767.0f, fmaxf(-32768.0f, x[i] * safe_gain));

        int upd = conch_accept_pcm_f32_gated(c, scaled, n, run_pass2, (silent_chunks == 0) ? 1 : 0, p1, sizeof(p1), p2, sizeof(p2));
        if (!word_stream && !enroll_name && upd > 0 && strcmp(p1, last_p1) != 0) {
            if (jsonl) { fputs("{\"type\":\"partial\",\"pass1\":", stdout); print_json_escaped(p1); fputs("}\n", stdout); fflush(stdout); }
            else { printf("\r\x1b[2K[P1] %s", p1); fflush(stdout); }
            snprintf(last_p1, sizeof(last_p1), "%s", p1);
        }

        bool ep_pause = false, ep_eos = false;
        if (use_ep && speech_chunks >= 6 && silent_chunks >= 2) {
            float ep[4]; conch_ep_probs(c, ep);
            if ((ep[2] + ep[3]) > 0.70f && ep[0] < 0.20f && rms < start_thr) {
                ep_pause = (silent_chunks == 3);
                if (speech_chunks >= 10 && silent_chunks >= 5 && (ep[2] + ep[3]) > 0.75f && ep[0] < 0.15f) {
                    ep_eos = true;
                }
            }
        }
        if (word_stream && (silent_chunks == 4 || ep_pause) && conch_has_uncommitted(c)) {
            conch_pause_burst(c);
        }

        if (silent_chunks >= silence_needed || ep_eos) {
            if (!word_stream && !jsonl) fputs("\r\x1b[2K", stdout);
            if (speech_chunks >= 3) {
                conch_result_t res; conch_flush(c, &res);
                if (enroll_name) {
                    int rc = save_enrollment(&res, enroll_name, speaker_db, jsonl);
                    conch_result_free(&res); return rc;
                }
                if (!word_stream && res.final_text[0]) print_result(&res, (double)(speech_chunks + silent_chunks) * 0.060, now_sec() - utt_t0, jsonl);
                conch_result_free(&res);
            }
            conch_reset(c);
            in_speech = false; speech_chunks = 0; silent_chunks = 0; last_p1[0] = '\0';
        }
    }

    if (in_speech && speech_chunks >= 3) {
        conch_result_t res; conch_flush(c, &res);
        if (!word_stream && !jsonl) fputs("\r\x1b[2K", stdout);
        if (enroll_name) { int rc = save_enrollment(&res, enroll_name, speaker_db, jsonl); conch_result_free(&res); return rc; }
        if (!word_stream && res.final_text[0]) print_result(&res, 0.0, now_sec() - utt_t0, jsonl);
        conch_result_free(&res);
    }
    return 0;
}

static void usage(const char* argv0) {
    fprintf(stderr,
        "Usage: %s <model_dir_or_bin> (--wav <file.wav> | --stdin) [options]\n"
        "  --mode continuous|short|natcon   ASR mode (default: continuous)\n"
        "  --vocab <vocab.bin>              Override exported CNCHVOC1 vocab file\n"
        "  --enhancer / --no-enhancer       Force VOICE_CLEANER on/off (default: auto)\n"
        "  --chunk-t 1|2|4|8                Pass-1 encoder chunk size (default: 1)\n"
        "  --casc-chunk-t 1|2|4|8           Pass-2 cascaded encoder chunk size\n"
        "  --no-pass2-live                  Defer Pass-2 until flush (fast burst)\n"
        "  --domain <id>                    Override domain_id\n"
        "  --prior-w <float>                Pass-2 HAT prior weight (default: 0.26)\n"
        "  --prior-w-pass1 <float>          Pass-1 HAT prior weight (-1=auto 0.26 in short)\n"
        "  --ac-weight <float>              Acoustic rescorer weight (default: 1.0)\n"
        "  --lm-weight <float>              Conformer LM rescorer weight (default: 0.15)\n"
        "  --words                          Emit single word per line, lowest latency (flushed)\n"
        "  --word-pass 1|2                  --words engine pass: 1=Pass-1 (~60ms, default), 2=Pass-2 (900ms)\n"
        "  --word-lookahead <0..15>         Lookahead frames before word commit (default: 1 for p1, 15 for p2)\n"
        "  --words-lm                       Also run 50MB Conformer LM live during --words\n"
        "  --no-rescore                     Disable acoustic/LM rescoring\n"
        "  --spoken-punct                   Convert {period}/{comma}/... macros\n"
        "  --ep                             Enable Unified Endpointer\n"
        "  --threads <N>                    Worker threads 1..8 (default: 1)\n"
        "  --enroll <name>                  Enroll speaker profile into --speaker-db and exit\n"
        "  --voice-match                    Enable speaker ID + live VOICE_CLEANER conditioning\n"
        "  --speaker-db <path>              Speaker profile DB file (default: speakers.db)\n"
        "  --target-speaker <name>          Pin VOICE_CLEANER to an enrolled profile from frame 0\n"
        "  --vm-thresh <float>              Voice match cosine threshold (default: 0.50)\n"
        "  --list-speakers                  List enrolled speakers in --speaker-db and exit\n"
        "  --delete-speaker <name>          Remove speaker from --speaker-db and exit\n"
        "  --langid                         Enable speech-gated streaming Language ID\n"
        "  --diarize                        Enable online speaker diarization\n"
        "  --scd                            Enable Speaker Turn Detector (SCD)\n"
        "  --magic-mic                      Enable Magic Mic SODA_V2 EOS predictor\n"
        "  --all-extras                     Enable langid, diarize, scd, ep, magic-mic\n"
        "  --stream-sim                     Feed --wav in --chunk-ms chunks\n"
        "  --chunk-ms <ms>                  Chunk size for --stream-sim (default: 60)\n"
        "  --vad / --no-vad                 Enable/disable VAD+AGC on --stdin (default: on)\n"
        "  --vad-rms <float>                Fixed VAD RMS threshold (0 = auto)\n"
        "  --silence-ms <ms>                VAD endpoint silence ms (default: 750)\n"
        "  --mic-gain <float>               Fixed gain multiplier (0 = auto AGC)\n"
        "  --jsonl                          Emit JSON Lines events (for Hassio/Wyoming)\n",
        argv0);
}

int main(int argc, char** argv) {
    if (argc < 2) { usage(argv[0]); return 2; }
    const char* model_dir = NULL;
    int opt_start = 1;
    if (strncmp(argv[1], "--", 2) != 0) { model_dir = argv[1]; opt_start = 2; }

    const char* wav_path = NULL, *enroll_name = NULL, *delete_speaker = NULL;
    bool use_stdin = false, stream_sim = false, run_pass2_live = true, use_vad = true, jsonl = false, list_speakers = false;
    bool has_chunk_t = false, has_casc_chunk_t = false;
    int chunk_ms = 60, silence_ms = 750;
    float vad_rms = 0.0f, mic_gain = 0.0f;

    conch_config_t cfg = conch_config_default(model_dir);

    for (int i = opt_start; i < argc; i++) {
        const char* a = argv[i];
        if (strcmp(a, "--wav") == 0 && i + 1 < argc) wav_path = argv[++i];
        else if (strcmp(a, "--stdin") == 0) use_stdin = true;
        else if (strcmp(a, "--mode") == 0 && i + 1 < argc) {
            const char* m = argv[++i];
            if (strcmp(m, "continuous") == 0) cfg.mode = CONCH_MODE_CONTINUOUS;
            else if (strcmp(m, "short") == 0) cfg.mode = CONCH_MODE_SHORT;
            else if (strcmp(m, "natcon") == 0) cfg.mode = CONCH_MODE_NATCON;
            else { fprintf(stderr, "Unknown mode: %s\n", m); return 2; }
        }
        else if (strcmp(a, "--vocab") == 0 && i + 1 < argc) cfg.vocab_path = argv[++i];
        else if (strcmp(a, "--enhancer") == 0) cfg.use_enhancer = 1;
        else if (strcmp(a, "--no-enhancer") == 0) cfg.use_enhancer = 0;
        else if (strcmp(a, "--chunk-t") == 0 && i + 1 < argc) { cfg.enc1_chunk_t = atoi(argv[++i]); has_chunk_t = true; }
        else if (strcmp(a, "--casc-chunk-t") == 0 && i + 1 < argc) { cfg.casc_chunk_t = atoi(argv[++i]); has_casc_chunk_t = true; }
        else if (strcmp(a, "--no-pass2-live") == 0) run_pass2_live = false;
        else if (strcmp(a, "--domain") == 0 && i + 1 < argc) cfg.domain_id = atoi(argv[++i]);
        else if (strcmp(a, "--prior-w") == 0 && i + 1 < argc) cfg.prior_w_pass2 = (float)atof(argv[++i]);
        else if (strcmp(a, "--prior-w-pass1") == 0 && i + 1 < argc) cfg.prior_w_pass1 = (float)atof(argv[++i]);
        else if (strcmp(a, "--ac-weight") == 0 && i + 1 < argc) cfg.ac_weight = (float)atof(argv[++i]);
        else if (strcmp(a, "--lm-weight") == 0 && i + 1 < argc) cfg.lm_weight = (float)atof(argv[++i]);
        else if (strcmp(a, "--words") == 0) cfg.word_stream = true;
        else if (strcmp(a, "--word-pass") == 0 && i + 1 < argc) cfg.word_pass = atoi(argv[++i]);
        else if (strcmp(a, "--words-lm") == 0) cfg.word_lm_rescore = true;
        else if (strcmp(a, "--word-lookahead") == 0 && i + 1 < argc) cfg.word_lookahead = atoi(argv[++i]);
        else if (strcmp(a, "--no-rescore") == 0) cfg.use_rescore = false;
        else if (strcmp(a, "--spoken-punct") == 0) cfg.spoken_punct = true;
        else if (strcmp(a, "--ep") == 0) cfg.use_ep = true;
        else if (strcmp(a, "--threads") == 0 && i + 1 < argc) cfg.enc_threads = atoi(argv[++i]);
        else if (strcmp(a, "--enroll") == 0 && i + 1 < argc) { enroll_name = argv[++i]; cfg.enroll_only = true; }
        else if (strcmp(a, "--voice-match") == 0) cfg.use_voice_match = true;
        else if (strcmp(a, "--speaker-db") == 0 && i + 1 < argc) cfg.speaker_db_path = argv[++i];
        else if (strcmp(a, "--target-speaker") == 0 && i + 1 < argc) cfg.target_speaker = argv[++i];
        else if (strcmp(a, "--vm-thresh") == 0 && i + 1 < argc) cfg.vm_thresh = (float)atof(argv[++i]);
        else if (strcmp(a, "--list-speakers") == 0) list_speakers = true;
        else if (strcmp(a, "--delete-speaker") == 0 && i + 1 < argc) delete_speaker = argv[++i];
        else if (strcmp(a, "--langid") == 0) cfg.use_langid = true;
        else if (strcmp(a, "--diarize") == 0) cfg.use_diarize = true;
        else if (strcmp(a, "--scd") == 0) cfg.use_scd = true;
        else if (strcmp(a, "--magic-mic") == 0) cfg.use_magic_mic = true;
        else if (strcmp(a, "--all-extras") == 0) {
            cfg.use_langid = true; cfg.use_diarize = true; cfg.use_scd = true;
            cfg.use_ep = true; cfg.use_magic_mic = true;
        }
        else if (strcmp(a, "--stream-sim") == 0) stream_sim = true;
        else if (strcmp(a, "--chunk-ms") == 0 && i + 1 < argc) chunk_ms = atoi(argv[++i]);
        else if (strcmp(a, "--vad") == 0) use_vad = true;
        else if (strcmp(a, "--no-vad") == 0) use_vad = false;
        else if (strcmp(a, "--vad-rms") == 0 && i + 1 < argc) vad_rms = (float)atof(argv[++i]);
        else if (strcmp(a, "--silence-ms") == 0 && i + 1 < argc) silence_ms = atoi(argv[++i]);
        else if (strcmp(a, "--mic-gain") == 0 && i + 1 < argc) mic_gain = (float)atof(argv[++i]);
        else if (strcmp(a, "--jsonl") == 0) jsonl = true;
        else if (strcmp(a, "--help") == 0 || strcmp(a, "-h") == 0) { usage(argv[0]); return 0; }
        else { fprintf(stderr, "Unknown option: %s\n", a); usage(argv[0]); return 2; }
    }

    if (list_speakers) {
        conch_speaker_db_t db; conch_speaker_db_load(&db, cfg.speaker_db_path);
        if (jsonl) {
            fputs("{\"type\":\"speakers\",\"speakers\":[", stdout);
            for (int i = 0; i < db.count; i++) { if (i) putchar(','); print_json_escaped(db.items[i].name); }
            fputs("]}\n", stdout);
        } else {
            for (int i = 0; i < db.count; i++) puts(db.items[i].name);
        }
        conch_speaker_db_free(&db);
        return 0;
    }

    if (delete_speaker) {
        conch_speaker_db_t db; conch_speaker_db_load(&db, cfg.speaker_db_path);
        int deleted = (conch_speaker_db_delete(&db, delete_speaker) == 0);
        if (deleted && conch_speaker_db_save(&db, cfg.speaker_db_path) != 0) {
            conch_speaker_db_free(&db); fprintf(stderr, "Failed saving speaker DB: %s\n", cfg.speaker_db_path); return 1;
        }
        conch_speaker_db_free(&db);
        if (!deleted) { fprintf(stderr, "Speaker not found: %s\n", delete_speaker); return 1; }
        if (jsonl) { fputs("{\"type\":\"deleted\",\"speaker\":", stdout); print_json_escaped(delete_speaker); fputs("}\n", stdout); }
        else printf("Deleted speaker '%s' from %s\n", delete_speaker, cfg.speaker_db_path);
        return 0;
    }

    if (!model_dir || (!wav_path && !use_stdin)) { usage(argv[0]); return 2; }
    word_emit_ctx_t wctx = { .jsonl = jsonl };
    if (cfg.word_stream) {
        setvbuf(stdout, NULL, _IOLBF, 0);
        if (cfg.word_pass <= 0) cfg.word_pass = 1;
        run_pass2_live = (cfg.word_pass == 2);
        if (!has_chunk_t) cfg.enc1_chunk_t = 1;
        if (!has_casc_chunk_t) cfg.casc_chunk_t = 4;
        cfg.word_cb = on_word_emit;
        cfg.word_ctx = &wctx;
    }
    conch_t* c = conch_create(&cfg);
    if (!c) return 1;
    int rc = wav_path ? run_wav(c, wav_path, stream_sim, chunk_ms, run_pass2_live, cfg.word_stream, jsonl, enroll_name, cfg.speaker_db_path)
                      : run_stdin(c, use_vad, silence_ms, vad_rms, mic_gain, run_pass2_live, cfg.use_ep, cfg.word_stream, jsonl, enroll_name, cfg.speaker_db_path);
    conch_destroy(c);
    return rc;
}
