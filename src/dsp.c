#define _POSIX_C_SOURCE 200809L
#include "dsp.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int read_varint(const uint8_t* buf, size_t len, size_t* pos, uint64_t* out) {
    uint64_t val = 0;
    int shift = 0;
    while (*pos < len) {
        uint8_t b = buf[(*pos)++];
        val |= (uint64_t)(b & 0x7fU) << shift;
        if (!(b & 0x80U)) {
            *out = val;
            return 0;
        }
        shift += 7;
        if (shift >= 64) return -1;
    }
    return -1;
}

static int load_mean_stddev_pb(const char* path, float* out_mean, float* out_inv_std) {
    FILE* f = fopen(path, "rb");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long fsz = ftell(f);
    if (fsz <= 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return -1; }

    uint8_t* buf = (uint8_t*)malloc((size_t)fsz);
    if (!buf) { fclose(f); return -1; }
    if (fread(buf, 1, (size_t)fsz, f) != (size_t)fsz) { free(buf); fclose(f); return -1; }
    fclose(f);

    uint8_t* mean_bytes = (uint8_t*)malloc(4096);
    uint8_t* std_bytes = (uint8_t*)malloc(4096);
    size_t mean_sz = 0, std_sz = 0;
    if (!mean_bytes || !std_bytes) {
        free(mean_bytes); free(std_bytes); free(buf);
        return -1;
    }

    size_t pos = 0, len = (size_t)fsz;
    int err = 0;
    while (pos < len) {
        uint64_t tag = 0;
        if (read_varint(buf, len, &pos, &tag) != 0) { err = -1; break; }
        uint32_t fnum = (uint32_t)(tag >> 3);
        uint32_t wt = (uint32_t)(tag & 7U);
        if (wt == 0) {
            uint64_t dummy;
            if (read_varint(buf, len, &pos, &dummy) != 0) { err = -1; break; }
        } else if (wt == 2) {
            uint64_t blen = 0;
            if (read_varint(buf, len, &pos, &blen) != 0 || pos + blen > len) { err = -1; break; }
            if (fnum == 1 && mean_sz + blen <= 4096) {
                memcpy(mean_bytes + mean_sz, buf + pos, (size_t)blen);
                mean_sz += (size_t)blen;
            } else if (fnum == 2 && std_sz + blen <= 4096) {
                memcpy(std_bytes + std_sz, buf + pos, (size_t)blen);
                std_sz += (size_t)blen;
            }
            pos += (size_t)blen;
        } else if (wt == 1) {
            if (pos + 8 > len) { err = -1; break; }
            pos += 8;
        } else if (wt == 5) {
            if (pos + 4 > len) { err = -1; break; }
            pos += 4;
        } else {
            err = -1;
            break;
        }
    }

    if (err == 0 && mean_sz >= CONCH_DSP_STACK_DIM * 4 && std_sz >= CONCH_DSP_STACK_DIM * 4) {
        float tmp_std[CONCH_DSP_STACK_DIM];
        memcpy(out_mean, mean_bytes, CONCH_DSP_STACK_DIM * sizeof(float));
        memcpy(tmp_std, std_bytes, CONCH_DSP_STACK_DIM * sizeof(float));
        for (int i = 0; i < CONCH_DSP_STACK_DIM; i++) {
            out_inv_std[i] = (tmp_std[i] != 0.0f) ? (1.0f / tmp_std[i]) : 1.0f;
        }
    } else {
        err = -1;
    }

    free(mean_bytes);
    free(std_bytes);
    free(buf);
    return err;
}

static inline float hz2mel(float f) { return 2595.0f * log10f(1.0f + f / 700.0f); }
static inline float mel2hz(float m) { return 700.0f * (powf(10.0f, m / 2595.0f) - 1.0f); }

int conch_dsp_init(conch_dsp_t* d, const char* mean_stddev_path) {
    memset(d, 0, sizeof(*d));
    if (load_mean_stddev_pb(mean_stddev_path, d->cmvn_mean, d->cmvn_inv_std) != 0) {
        return -1;
    }

    for (int n = 0; n < CONCH_DSP_FRAME_LEN; n++) {
        d->win[n] = (float)(0.5 - 0.5 * cos(2.0 * M_PI * (double)n / (double)CONCH_DSP_FRAME_LEN));
    }

    for (int i = 0; i < 256; i++) {
        uint8_t r = 0;
        for (int b = 0; b < 8; b++) {
            if (i & (1 << b)) r |= (uint8_t)(1U << (7 - b));
        }
        d->fft_bitrev[i] = r;
        double ang = -2.0 * M_PI * (double)i / 256.0;
        d->fft_tw_re[i] = (float)cos(ang);
        d->fft_tw_im[i] = (float)sin(ang);
    }
    for (int k = 0; k <= 128; k++) {
        double ang = 2.0 * M_PI * (double)k / 512.0;
        d->unpack_cos[k] = (float)cos(ang);
        d->unpack_sin[k] = (float)sin(ang);
    }

    float mel_lo = hz2mel(125.0f);
    float mel_hi = hz2mel(7500.0f);
    float hz_pts[CONCH_DSP_MELS + 2];
    for (int i = 0; i < CONCH_DSP_MELS + 2; i++) {
        float mp = mel_lo + (mel_hi - mel_lo) * ((float)i / (float)(CONCH_DSP_MELS + 1));
        hz_pts[i] = mel2hz(mp);
    }

    uint16_t w_cursor = 0;
    for (int m = 0; m < CONCH_DSP_MELS; m++) {
        float f_l = hz_pts[m], f_c = hz_pts[m + 1], f_r = hz_pts[m + 2];
        float d1 = fmaxf(f_c - f_l, 1e-12f);
        float d2 = fmaxf(f_r - f_c, 1e-12f);
        uint16_t s_bin = CONCH_DSP_NFFT_BINS, e_bin = 0;
        float row[CONCH_DSP_NFFT_BINS];
        for (int b = 0; b < CONCH_DSP_NFFT_BINS; b++) {
            float freq = (float)b * (16000.0f / (float)CONCH_DSP_FRAME_LEN);
            float w = fmaxf(0.0f, fminf((freq - f_l) / d1, (f_r - freq) / d2));
            row[b] = w;
            if (w > 0.0f) {
                if ((uint16_t)b < s_bin) s_bin = (uint16_t)b;
                e_bin = (uint16_t)(b + 1);
            }
        }
        if (s_bin >= e_bin) {
            d->mel_start[m] = 0;
            d->mel_len[m] = 0;
            d->mel_off[m] = w_cursor;
        } else {
            uint16_t cnt = (uint16_t)(e_bin - s_bin);
            if ((size_t)w_cursor + cnt > sizeof(d->mel_w) / sizeof(d->mel_w[0])) return -1;
            d->mel_start[m] = s_bin;
            d->mel_len[m] = cnt;
            d->mel_off[m] = w_cursor;
            memcpy(&d->mel_w[w_cursor], &row[s_bin], cnt * sizeof(float));
            w_cursor += cnt;
        }
    }

    conch_dsp_reset(d);
    return 0;
}

void conch_dsp_reset(conch_dsp_t* d) {
    d->has_prev = false;
    d->prev_sample = 0.0f;
    d->pcm_len = 0;
    memset(d->mel_hist, 0, sizeof(d->mel_hist));
    d->mel_idx = 0;
    d->has_norm_prev = false;
}

/* 512-pt real FFT via 256-pt complex FFT + Hermitian unpack */
static void rfft_512_mag(const conch_dsp_t* d, const float* x, float* mag) {
    float z_re[256], z_im[256];
    for (int i = 0; i < 256; i++) {
        uint8_t r = d->fft_bitrev[i];
        z_re[r] = x[2 * i];
        z_im[r] = x[2 * i + 1];
    }

    for (int len = 2; len <= 256; len <<= 1) {
        int half = len >> 1;
        int step = 256 / len;
        for (int i = 0; i < 256; i += len) {
            for (int j = 0; j < half; j++) {
                int tw = j * step;
                float wr = d->fft_tw_re[tw];
                float wi = d->fft_tw_im[tw];
                float br = z_re[i + j + half];
                float bi = z_im[i + j + half];
                float vr = wr * br - wi * bi;
                float vi = wr * bi + wi * br;
                float ur = z_re[i + j];
                float ui = z_im[i + j];
                z_re[i + j] = ur + vr;
                z_im[i + j] = ui + vi;
                z_re[i + j + half] = ur - vr;
                z_im[i + j + half] = ui - vi;
            }
        }
    }

    mag[0] = fabsf(z_re[0] + z_im[0]);
    mag[256] = fabsf(z_re[0] - z_im[0]);
    mag[128] = hypotf(z_re[128], z_im[128]);

    for (int k = 1; k < 128; k++) {
        float ar = z_re[k], ai = z_im[k];
        float br = z_re[256 - k], bi = z_im[256 - k];
        float fer = 0.5f * (ar + br);
        float fei = 0.5f * (ai - bi);
        float for_ = 0.5f * (ai + bi);
        float foi = -0.5f * (ar - br);
        float c = d->unpack_cos[k];
        float s = -d->unpack_sin[k];
        float wr = c * for_ - s * foi;
        float wi = c * foi + s * for_;
        mag[k] = hypotf(fer + wr, fei + wi);
        mag[256 - k] = hypotf(fer - wr, fei - wi);
    }
}

int conch_dsp_process_raw512(conch_dsp_t* d,
                             const float* pcm,
                             int n_samples,
                             float* out_raw512,
                             float* out_frm_rms,
                             int max_frames) {
    int total_emitted = 0;
    int offset = 0;

    while (offset < n_samples) {
        int space = CONCH_DSP_PCM_CAP - d->pcm_len;
        int take = n_samples - offset;
        if (take > space) take = space;
        if (take <= 0) break;

        for (int i = 0; i < take; i++) {
            float cur = pcm[offset + i];
            d->raw_buf[d->pcm_len + i] = cur;
            d->pcm_buf[d->pcm_len + i] = d->has_prev ? (cur - 0.97f * d->prev_sample) : cur;
            d->prev_sample = cur;
            d->has_prev = true;
        }
        d->pcm_len += take;
        offset += take;

        int pos = 0;
        while (pos + CONCH_DSP_FRAME_LEN <= d->pcm_len) {
            float windowed[CONCH_DSP_FRAME_LEN];
            const float* f_pre = &d->pcm_buf[pos];
            const float* f_raw = &d->raw_buf[pos];

            double sum_sq = 0.0;
            for (int i = 0; i < CONCH_DSP_FRAME_LEN; i++) {
                windowed[i] = f_pre[i] * d->win[i];
                double r = (double)f_raw[i];
                sum_sq += r * r;
            }

            float mag[CONCH_DSP_NFFT_BINS];
            rfft_512_mag(d, windowed, mag);

            float mel[CONCH_DSP_MELS];
            for (int m = 0; m < CONCH_DSP_MELS; m++) {
                int s = d->mel_start[m];
                int n = d->mel_len[m];
                const float* w = &d->mel_w[d->mel_off[m]];
                float acc = 0.0f;
                for (int j = 0; j < n; j++) {
                    acc += mag[s + j] * w[j];
                }
                mel[m] = logf(acc + 1.0f);
            }

            if ((d->mel_idx % 3ULL) == 0ULL && total_emitted < max_frames) {
                float* dst = &out_raw512[total_emitted * CONCH_DSP_STACK_DIM];
                memcpy(dst + 0 * CONCH_DSP_MELS, d->mel_hist[0], CONCH_DSP_MELS * sizeof(float));
                memcpy(dst + 1 * CONCH_DSP_MELS, d->mel_hist[1], CONCH_DSP_MELS * sizeof(float));
                memcpy(dst + 2 * CONCH_DSP_MELS, d->mel_hist[2], CONCH_DSP_MELS * sizeof(float));
                memcpy(dst + 3 * CONCH_DSP_MELS, mel, CONCH_DSP_MELS * sizeof(float));
                if (out_frm_rms) {
                    out_frm_rms[total_emitted] = (float)sqrt(sum_sq / (double)CONCH_DSP_FRAME_LEN);
                }
                total_emitted++;
            }

            memcpy(d->mel_hist[0], d->mel_hist[1], CONCH_DSP_MELS * sizeof(float));
            memcpy(d->mel_hist[1], d->mel_hist[2], CONCH_DSP_MELS * sizeof(float));
            memcpy(d->mel_hist[2], mel, CONCH_DSP_MELS * sizeof(float));
            d->mel_idx++;
            pos += CONCH_DSP_FRAME_STEP;
        }

        if (pos > 0) {
            int rem = d->pcm_len - pos;
            if (rem > 0) {
                memmove(d->pcm_buf, d->pcm_buf + pos, (size_t)rem * sizeof(float));
                memmove(d->raw_buf, d->raw_buf + pos, (size_t)rem * sizeof(float));
            }
            d->pcm_len = rem;
        }
    }

    return total_emitted;
}

int conch_dsp_normalize_and_stack(conch_dsp_t* d,
                                  const float* mel_512,
                                  int n_frames,
                                  float* out_norm512,
                                  float* out_feat1024) {
    int n_1024 = 0;
    for (int f = 0; f < n_frames; f++) {
        const float* src = &mel_512[f * CONCH_DSP_STACK_DIM];
        float norm[CONCH_DSP_STACK_DIM];
        for (int i = 0; i < CONCH_DSP_STACK_DIM; i++) {
            norm[i] = (src[i] - d->cmvn_mean[i]) * d->cmvn_inv_std[i];
        }
        if (out_norm512) {
            memcpy(&out_norm512[f * CONCH_DSP_STACK_DIM], norm, sizeof(norm));
        }
        if (!d->has_norm_prev) {
            memcpy(d->norm_prev, norm, sizeof(norm));
            d->has_norm_prev = true;
        } else {
            float* dst = &out_feat1024[n_1024 * CONCH_DSP_FEAT_DIM];
            memcpy(dst, d->norm_prev, CONCH_DSP_STACK_DIM * sizeof(float));
            memcpy(dst + CONCH_DSP_STACK_DIM, norm, CONCH_DSP_STACK_DIM * sizeof(float));
            d->has_norm_prev = false;
            n_1024++;
        }
    }
    return n_1024;
}

int conch_dsp_flush_1024(conch_dsp_t* d, float* out_feat1024) {
    if (!d->has_norm_prev) return 0;
    memcpy(out_feat1024, d->norm_prev, CONCH_DSP_STACK_DIM * sizeof(float));
    memset(out_feat1024 + CONCH_DSP_STACK_DIM, 0, CONCH_DSP_STACK_DIM * sizeof(float));
    d->has_norm_prev = false;
    return 1;
}

int conch_mm_dsp_init(conch_mm_dsp_t* md, const conch_dsp_t* base_dsp,
                      const float mean[CONCH_MM_MELS], const float inv_std[CONCH_MM_MELS]) {
    memset(md, 0, sizeof(*md));
    md->base_dsp = base_dsp;
    memcpy(md->mean, mean, sizeof(md->mean));
    memcpy(md->inv_std, inv_std, sizeof(md->inv_std));
    for (int n = 0; n < CONCH_MM_FRAME_LEN; n++) {
        md->win[n] = (float)(0.5 - 0.5 * cos(2.0 * M_PI * (double)n / (double)CONCH_MM_FRAME_LEN));
    }

    float mel_lo = hz2mel(125.0f), mel_hi = hz2mel(7500.0f);
    float hz_pts[CONCH_MM_MELS + 2];
    for (int i = 0; i < CONCH_MM_MELS + 2; i++) {
        hz_pts[i] = mel2hz(mel_lo + (mel_hi - mel_lo) * ((float)i / (float)(CONCH_MM_MELS + 1)));
    }
    uint16_t w_cursor = 0;
    for (int m = 0; m < CONCH_MM_MELS; m++) {
        float f_l = hz_pts[m], f_c = hz_pts[m + 1], f_r = hz_pts[m + 2];
        float d1 = fmaxf(f_c - f_l, 1e-12f), d2 = fmaxf(f_r - f_c, 1e-12f);
        uint16_t s_bin = CONCH_DSP_NFFT_BINS, e_bin = 0;
        float row[CONCH_DSP_NFFT_BINS];
        for (int b = 0; b < CONCH_DSP_NFFT_BINS; b++) {
            float freq = (float)b * (16000.0f / (float)CONCH_DSP_FRAME_LEN);
            float w = fmaxf(0.0f, fminf((freq - f_l) / d1, (f_r - freq) / d2));
            row[b] = w;
            if (w > 0.0f) {
                if ((uint16_t)b < s_bin) s_bin = (uint16_t)b;
                e_bin = (uint16_t)(b + 1);
            }
        }
        if (s_bin >= e_bin) {
            md->mel_start[m] = 0; md->mel_len[m] = 0; md->mel_off[m] = w_cursor;
        } else {
            uint16_t cnt = (uint16_t)(e_bin - s_bin);
            if ((size_t)w_cursor + cnt > sizeof(md->mel_w) / sizeof(md->mel_w[0])) return -1;
            md->mel_start[m] = s_bin; md->mel_len[m] = cnt; md->mel_off[m] = w_cursor;
            memcpy(&md->mel_w[w_cursor], &row[s_bin], cnt * sizeof(float));
            w_cursor += cnt;
        }
    }
    conch_mm_dsp_reset(md);
    return 0;
}

void conch_mm_dsp_reset(conch_mm_dsp_t* md) {
    md->has_prev = false;
    md->prev_sample = 0.0f;
    md->pcm_len = 0;
}

int conch_mm_dsp_process(conch_mm_dsp_t* md, const float* pcm, int n_samples,
                         float* out_mel40, int max_frames) {
    int total = 0, offset = 0;
    while (offset < n_samples) {
        int space = CONCH_DSP_PCM_CAP - md->pcm_len;
        int take = n_samples - offset;
        if (take > space) take = space;
        if (take <= 0) break;

        for (int i = 0; i < take; i++) {
            float cur = pcm[offset + i];
            md->pcm_buf[md->pcm_len + i] = md->has_prev ? (cur - 0.97f * md->prev_sample) : cur;
            md->prev_sample = cur;
            md->has_prev = true;
        }
        md->pcm_len += take;
        offset += take;

        int pos = 0;
        while (pos + CONCH_MM_FRAME_LEN <= md->pcm_len && total < max_frames) {
            float windowed[CONCH_DSP_FRAME_LEN];
            memset(windowed, 0, sizeof(windowed));
            for (int i = 0; i < CONCH_MM_FRAME_LEN; i++) windowed[i] = md->pcm_buf[pos + i] * md->win[i];
            float mag[CONCH_DSP_NFFT_BINS];
            rfft_512_mag(md->base_dsp, windowed, mag);
            float* dst = out_mel40 + (size_t)total * CONCH_MM_MELS;
            for (int m = 0; m < CONCH_MM_MELS; m++) {
                int s = md->mel_start[m], n = md->mel_len[m];
                const float* w = &md->mel_w[md->mel_off[m]];
                float acc = 0.0f;
                for (int j = 0; j < n; j++) acc += mag[s + j] * w[j];
                dst[m] = (logf(acc + 1.0f) - md->mean[m]) * md->inv_std[m];
            }
            total++;
            pos += CONCH_MM_FRAME_STEP;
        }
        if (pos > 0) {
            int rem = md->pcm_len - pos;
            if (rem > 0) memmove(md->pcm_buf, md->pcm_buf + pos, (size_t)rem * sizeof(float));
            md->pcm_len = rem;
        }
    }
    return total;
}
