#ifndef CONCH_DSP_H
#define CONCH_DSP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define CONCH_DSP_FRAME_LEN 512
#define CONCH_DSP_FRAME_STEP 160
#define CONCH_DSP_NFFT_BINS 257
#define CONCH_DSP_MELS 128
#define CONCH_DSP_STACK_DIM 512
#define CONCH_DSP_FEAT_DIM 1024
#define CONCH_DSP_PCM_CAP 8192

#define CONCH_MM_FRAME_LEN  400
#define CONCH_MM_FRAME_STEP 160
#define CONCH_MM_MELS       40

typedef struct {
    float cmvn_mean[CONCH_DSP_STACK_DIM];
    float cmvn_inv_std[CONCH_DSP_STACK_DIM];

    float win[CONCH_DSP_FRAME_LEN];
    uint8_t fft_bitrev[256];
    float fft_tw_re[256];
    float fft_tw_im[256];
    float unpack_cos[129];
    float unpack_sin[129];

    uint16_t mel_start[CONCH_DSP_MELS];
    uint16_t mel_len[CONCH_DSP_MELS];
    uint16_t mel_off[CONCH_DSP_MELS];
    float mel_w[4096];

    bool has_prev;
    float prev_sample;
    float pcm_buf[CONCH_DSP_PCM_CAP];
    float raw_buf[CONCH_DSP_PCM_CAP];
    int pcm_len;

    float mel_hist[3][CONCH_DSP_MELS];
    uint64_t mel_idx;

    float norm_prev[CONCH_DSP_STACK_DIM];
    bool has_norm_prev;
} conch_dsp_t;

typedef struct {
    float mean[CONCH_MM_MELS];
    float inv_std[CONCH_MM_MELS];
    float win[CONCH_MM_FRAME_LEN];
    const conch_dsp_t* base_dsp; /* shares FFT twiddles */
    uint16_t mel_start[CONCH_MM_MELS];
    uint16_t mel_len[CONCH_MM_MELS];
    uint16_t mel_off[CONCH_MM_MELS];
    float mel_w[2048];
    bool has_prev;
    float prev_sample;
    float pcm_buf[CONCH_DSP_PCM_CAP];
    int pcm_len;
} conch_mm_dsp_t;

int conch_dsp_init(conch_dsp_t* d, const char* mean_stddev_path);
void conch_dsp_reset(conch_dsp_t* d);

/* Processes arbitrary-length float PCM (in [-32768, 32767]).
 * Returns number of 30ms raw_512 frames emitted (up to max_frames). */
int conch_dsp_process_raw512(conch_dsp_t* d,
                             const float* pcm,
                             int n_samples,
                             float* out_raw512,
                             float* out_frm_rms,
                             int max_frames);

/* Normalizes n_frames of mel_512 into out_norm512 (n_frames * 512) and
 * stacks pairs into out_feat1024 (up to (n_frames + 1) / 2 frames).
 * Returns number of 1024-dim frames emitted. */
int conch_dsp_normalize_and_stack(conch_dsp_t* d,
                                  const float* mel_512,
                                  int n_frames,
                                  float* out_norm512,
                                  float* out_feat1024);

/* Emits 1 trailing zero-padded 1024-dim frame if an odd norm_512 remains. Returns 0 or 1. */
int conch_dsp_flush_1024(conch_dsp_t* d, float* out_feat1024);

int conch_mm_dsp_init(conch_mm_dsp_t* md, const conch_dsp_t* base_dsp,
                      const float mean[CONCH_MM_MELS], const float inv_std[CONCH_MM_MELS]);
void conch_mm_dsp_reset(conch_mm_dsp_t* md);
int conch_mm_dsp_process(conch_mm_dsp_t* md, const float* pcm, int n_samples,
                         float* out_mel40, int max_frames);
#endif
