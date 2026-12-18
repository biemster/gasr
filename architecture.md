# SODA `en_us` (`conch cnch24d3`) Complete Architecture, Python Reference & C Engine Blueprint

## 1. Full Model & Asset Inventory (`SODAModels/`)

All standard `.tflite` files use **pure symmetric dynamic-range weight-only `int8` quantization** (`zero_point == 0` everywhere, `float32` activations/I/O, no `uint8`/`int16` weights). Legacy `magic_mic/` and `acousticmodel/*.endpointer_portable_lstm_model` files are **`0x1a` full-file XOR-masked** `TFL3` FlatBuffers (`raw ^ 0x1a` reveals `"TFL3"` at bytes `4:8`).

### A. Core ASR Pipeline (`endtoendmodel/` & `enhancer/`)

| File | Role | Mode(s) | Inputs | Outputs | Quantization / Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `large_continuous_frontend_params.mean_stddev` | CMVN stats (528 floats = 4×128 + 16 dummy) | Continuous | — | — | Protobuf fields 1 (`mean`), 2 (`stddev`) |
| `large_short_frontend_params.mean_stddev` | CMVN stats (identical to continuous) | Short / Natcon | — | — | — |
| `large-encoder.tflite` | Pass-1 Causal Conformer Encoder | All | `inputs [1,T,1024]` f32, `domain_id [1]` i32, 55 states | `outputs [1,T,384]` f32, 55 states | 89/89 per-channel (`qdim=3` DWConv, `qdim=0` FC) |
| `large-decoder.tflite` | Pass-1 Stateless 2-Token Decoder | All | `inputs [B]` i32 (curr), `previous_decoder_state_0 [B]` i32 (prev) | `outputs [B,320]` f32, `next_decoder_state_0 [B]` i32 | 1 per-channel (`[320,640]`), 4 per-tensor (`[4096,320]`) |
| `large-joint_posterior.tflite` | Pass-1 HAT Joint Posterior | All | `inputs [B,384]` f32, `aux_inputs [B,320]` f32 | `outputs [B,4096]` f32 (probs) | 3/3 per-channel (`qdim=0`) |
| `large-joint_prior.tflite` | Pass-1 HAT ILM Prior | All (`prior_w=0.26` in `SHORT`) | `inputs [B,320]` f32 | `outputs [B,4095]` f32 (probs) | Distinct weights from `joint_prior_1`; optional `prior1` in `conch_en_us.bin` |
| `large-joint_aux.tflite` | Auxiliary Joint Head (E2E Endpointer) | `SHORT_NATCON` | `inputs [B,384]` f32, `aux_inputs [B,320]` f32 | `outputs [B,4]` f32 (linear `exp` probs; indices 2, 3) | Shares `512->4100` weights with `joint_posterior` |
| `large-cascaded_encoder.tflite` | Pass-2 Non-Causal Cascaded Encoder | All | `inputs [1,T,384]` f32, 58 states | `outputs [1,T,384]` f32, 58 states | 68 per-channel, 6 per-tensor (`[8,80,23/26]`) |
| `large-decoder_1.tflite` | Pass-2 Stateless 2-Token Decoder | All | Same as Pass-1 | Same as Pass-1 | Same graph as Pass-1 |
| `large-joint_posterior_1.tflite` | Pass-2 HAT Joint Posterior | All | Same as Pass-1 | Same as Pass-1 | Same graph as Pass-1 |
| `large-joint_prior_1.tflite` | Pass-2 HAT ILM Prior | All | Same as Pass-1 | Same as Pass-1 | Same graph as Pass-1 |
| `large-rank_candidates_acoustic.tflite` | LAS Acoustic Confidence Rescorer | All | `encoded [1,T,384]`, `encoded_padding [1,T]` bool, `candidate_labels [1,K,L]` i32, `candidate_paddings [1,K,L]` bool | `Identity_861 [K,L]` f32 (per-token sigmoid `0..1`) | 177 ops |
| `large-rank_candidates.tflite` | Text-only 8-Layer Conformer LM Rescorer | `SHORT`, `NATCON` | `candidate_labels [1,8,32]` i32, `candidate_paddings [1,8,32]` bool | `EnsureShape [8,32]` f32 (log-probs), `GatherV2_1 [8,32]` i32 | 892 ops |
| `large.syms.compact` / `large.wpm.portable` | MARISA Vocab / WordPiece (4096) | `CONTINUOUS`, `SHORT` | — | — | `22,176` B MARISA + `u16[4096]` perm |
| `large_natcon.syms.compact` / `.wpm.portable` | Natural-Conversation Vocab | `SHORT_NATCON` | — | — | Identical 4096 entries to `large.syms.compact` |
| `enhancer/VOICE_CLEANER_20230925_VOICE_CLEANER.tflite` | Mel-Domain Personalized Denoiser | `SHORT`, `NATCON` | `inputs [1,2,1280]` f32, 29 states | `outputs [1,2,512]` f32, 29 states | 4-layer causal Conformer (`8.41 MB`, 782 ops) |

### B. Auxiliary Subsystems (`voice_match/`, `diarization/`, `acousticmodel/`, `magic_mic/`, `langid/`, Root)

| File(s) | Role | Format / Masking | Inputs | Outputs | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `voice_match/SODA_speakerid.tflite` | Voice Match Speaker Enrollment & ID | `TFL3` (`6.25 MB`) | `input [1,512]` f32, 6 LSTM states (`[1,768]`, `[1,256]` ×3) | `output [1,256]` f32 (L2-norm), 6 states | Verified (`cos=0.7257`) |
| `voice_match/DIARIZATION_speakerid.tflite` | Diarization Speaker Embeddings | `TFL3` (`7.71 MB`) | `inference/input [2,512]` f32, 88 `Placeholder` states | `inference/output [1,256]` f32 (L2-norm), 88 states | Verified (`cos=0.7254`); `Placeholder` DAG binding |
| `diarization/SODA_SPEAKER_TURN.scd.{encoder,decoder,joint_model,mean_stddev,syms}` | Streaming Char RNN-T Speaker Turn Detector | `TFL3` (`13.4` + `0.24` MB) | `enc [3,512]` f32 + 45 XL states; `dec [4]` i32 + 2×`[4,128]` | `enc [3,256]`; `joint [4,75]` logits (`75` char+turn syms) | Verified (`"what's the weather like #"`) |
| `acousticmodel/*_EP_UNIFIED_FRONTEND.endpointer_portable_lstm_model` | Neural Unified Endpointer (`SODA_LARGE_DICTATION_EP_...` etc.) | **XOR `0x1a` $\rightarrow$ `TFL3`** (`481 KB`) | `input0 [1,528]` f32 (`512` CMVN + `16` zeros) + LSTM states | `output79 [1,4]` f32 log-probs `[speech, init_sil, pause, eos]` | Verified (`eos=0.615` live) |
| `acousticmodel/SODA_DICTATION_EP.endpointer_portable_lstm_model` | Legacy 41-dim Endpointer | **XOR `0x1a` $\rightarrow$ `TFL3`** (`339 KB`) | `41`-dim mean/stddev | — | Blocked in stock TFLite (custom op `Relu1`) |
| `magic_mic/SODA_V2_acoustic_model.int8.tflite`, `SODA_V2_model.int8.tflite`, `_meanstddev_vector`, `_vocabulary.syms` | Magic Mic Multimodal EOS Predictor | **XOR `0x1a` $\rightarrow$ `TFL3`** (`0.24` + `2.22` MB), OpenFST `10k` syms | `ac [1,40]` f32; `mm [1,64]` f32 + `[1,10]` i64 word IDs | `ac [1,64]` f32; `acoustic_prediction [1,1]`, `prediction [1]` | Verified (`0.970 / 0.914` on WAV) |
| `langid/ONDEVICE_langid.tflite`, `application_params_langid_stream_multiclass_ONDEVICE` | Streaming Language ID | `TFL3` (`2.54 MB`) | `inference/input [2,512]` f32, 87 `Placeholder` states | `inference/output [1,79]` f32 softmax probs, 87 states | Partially working (`Placeholder` DAG-bound; needs `preemph=0`/VAD-gating check) |
| `SODA_punctuation_model.tflite`, `SODA_punctuation_config.pb` | Neural Punctuation & Casing | `TFL3` (`1.02 MB`) | `input_sequence [1,1]` bytes (`tf.string`) | `decode/transpose [1,1]` i32 | Blocked in stock TFLite (proprietary custom op `CharNGramFeatures`) |
| `denorm/*.mfar`, `context_prebuilt/*`, `entity_injection/*`, `g2p/*`, `configs/*.config` | ITN normalizers, hotword/action FSTs, on-device G2P biasing, MediaPipe graphs | OpenFST / Thrax / Protobuf | — | — | Metadata/configs inspected |

---

## 2. Core ASR Pipeline Specification

### Stage 0: Audio Frontend DSP (`16 kHz mono s16le` $\rightarrow$ `[1, T, 1024]`)

Calibrated against `large_continuous_frontend_params.mean_stddev` (`speech_active` frames give `mean=7.64` vs `7.85`, `std=1.62` vs `1.69`, post-CMVN `mean=-0.13, std=1.13`).

1. **Input Audio & Mic Conditioning:**
   * 16 kHz, 16-bit signed PCM (`int16`) cast directly to `float32` in `[-32768.0, 32767.0]`.
   * *Live Mic Requirement:* Subtract per-chunk DC offset (`x - mean(x)`), apply hysteresis VAD (`0.5 s` noise-floor calibration: `start = max(40, 2.8*noise)`, `stop = max(25, 1.7*noise)` with `420 ms` pre-roll), and apply peak-safe speech-gated AGC targeting `rms ~ 2200.0` (clamped so `peak * gain <= 30000.0`). Without gain scaling, quiet laptop mics (`rms ~ 50..200`) drop ~3.5 log-units below `cmvn_mean` and emit blanks.
   * *(SODA config also specifies optional `AutoGainControl` (`27582545`): target `2.0`, floor `0.01`, window `384`, gain `0.1`, max `1.25`.)*
2. **Pre-emphasis (REQUIRED):** $\alpha = \mathbf{0.97}$ ($y[0]=x[0]$ on stream start, $y[n] = x[n] - 0.97 x[n-1]$, carrying `prev_sample` across chunks).
3. **Framing:** Length `512` samples (`32.0 ms`), step `160` samples (`10.0 ms`).
4. **Window:** **Periodic Hann**, unscaled (`win_scale = 1.0`): $w[n] = 0.5 - 0.5 \cos(2\pi n / 512)$.
5. **FFT & Magnitude Spectrum (MAGNITUDE, NOT POWER):** `512`-pt real FFT (`257` bins) $\rightarrow$ $|X_k| = \sqrt{\text{Re}^2 + \text{Im}^2}$. *(Power $|X_k|^2$ doubles log-std to `3.24` vs `1.69`.)*
6. **Mel Filterbank:** `128` HTK triangular filters ($\text{mel}(f) = 2595 \log_{10}(1 + f/700)$) from `125.0 Hz` to `7500.0 Hz`, unit peak (`1.0`). Compress with `ln(E + 1.0)`.
7. **Frame Stacking #1 + Subsampling #1:** `mel_hist` initialized to `zeros(3, 128)`. Concat `[mel[t-3], mel[t-2], mel[t-1], mel[t]]` $\rightarrow$ `512` floats (`raw_512`), emit at **`phase = 0`** (`mel_idx % 3 == 0`) $\rightarrow$ `30 ms` step.
8. *(Optional `SHORT` / `NATCON` / `--enhancer`):* Feed pairs of `raw_512` through **`VOICE_CLEANER`** (`[1, 2, 1280]` $\rightarrow$ `[1, 2, 512]`, see Section 3.A) before step 9.
9. **CMVN (`FrameNormalizeStream`):** `mean[0:512]` and `stddev[0:512]` are 4 identical repeated 128-float blocks (`mean ∈ [6.789, 8.597]`, `stddev ∈ [1.341, 1.882]`); trailing `[512:528]` are exact `0.0 / 1.0`. Compute $x_i = (f_i - \text{mean}[i]) / \text{stddev}[i]$ $\rightarrow$ `norm_512`.
10. **Frame Stacking #2 + Subsampling #2:** Pair consecutive frames `[norm[2k], norm[2k+1]]` $\rightarrow$ `1024` floats @ `60 ms` step. On `flush()`, if an odd trailing `norm_512` frame remains, zero-pad the second half `[norm_last, zeros(512)]`.

---

### Stage 1: Pass-1 Causal Conformer (`large-encoder.tflite`)

* **Dynamic `T` & Performance:** `ResizeInputTensor` works for `T = 1, 2, 4, 8` (`2.03 s` WAV: `T=1` takes `57.2 ms` / `35.5× RT`; `T=4` takes `24.1 ms` / `84.1× RT`; `max|T=1 - T=4| = 0.0467`, identical transcripts).
* **Inputs (`57`) / Outputs (`56`):** `inputs [1,T,1024]` f32, `domain_id [1]` i32 (`CONTINUOUS`: `VOICE_SEARCH/FARFIELD=1, HOTQUERY/IME=2, TELEPHONY=3, CAPTION=4`; `SHORT`/`NATCON`: `1`), plus 55 state tensors (`previous_state.00..54` $\leftrightarrow$ `next_state.00..54`, `0` positional mismatches).
* **Verified Internal Structure:**
  1. **Input Adapter (`Op#0..24`):** `[1,T,1024]` $\rightarrow$ `[1,2*T,512]` $\rightarrow$ transpose `[2*T,1,512]`, concat tiled `ONE_HOT(domain_id, 16)` $\rightarrow$ `[2*T,1,528]`, transpose `[1,2*T,528]`, `FC(528 -> 512)`.
     * **Sinusoidal Absolute PosEmb (NOT per-layer RoPE):** `pos = state.54 + range(0, 2*T)` $\times$ `inv_freq[1,1,256]` $\rightarrow$ `concat([Sin, Cos])` (`512`) **added directly onto projected input** (`Op#24`); `next_state.54 = state.54 + 2*T`.
  2. **Early Conv-Only Trunk (3 layers, `.00..11`, 512-dim @ 30 ms):** 3 × (`[1,14,1,512]` DWConv `k=15` cache + 3 **streaming 2-group causal GroupNorm** states `[1,1,1,1]` count, 2×`[1,1,2,1]` sum & sqdiff, reshaped `[1,1,2,256]`, all init `0.0`).
  3. **Temporal Downsampling:** `MAX_POOL_2D` + `AVERAGE_POOL_2D` (`2×` back to `60 ms`) + projection to `384`.
  4. **Main Causal Conformer Trunk (6 layers, `.12..53`, 384-dim @ 60 ms):** 6 × (`K [1,22,8,64]`, **`bool` mask `[1,22]`** init **`False`**, `V [1,22,8,64]`, DWConv `[1,14,1,512]`, 3× GroupNorm `[1,1,1,1]`/`[1,1,2,1]`/`[1,1,2,1]`). Mask polarity: `True = valid`, `False = masked` (replaces invalid logits with `-2.3819763e+38`).
  5. **State `[56]` (`.54`):** `[1]` `int32` step counter, init `0`.

---

### Stage 2: Pass-1 Decoder & HAT Joint Networks

* **`large-decoder.tflite` (`31` ops):** Bind by name: `inputs [B]` i32 (**curr**, `Table1`) and `previous_decoder_state_0 [B]` i32 (**prev**, `Table0`). **CRITICAL:** Initialize beams at **`(<S>, <S>) = (1, 1)`** (not `(0, 0)`, which emits initial hallucinations `'age-Point}'`/`'ter...'`). Concat `[e_prev, e_curr]` (`640`) $\rightarrow$ `FC(640->320)` $\rightarrow$ `SiLU` $\rightarrow$ `LayerNorm` $\rightarrow$ `outputs [B,320]`.
* **`large-joint_posterior.tflite` (`19` ops):** `h = tanh(FC_am(enc->512) + FC_lm(dec->512) + b[512])` $\rightarrow$ `FC_out(512->4100)` $\rightarrow$ `SPLIT_V(main[4096], aux[4])` $\rightarrow$ HAT log-probs (`b=main[0]`, `log_p_blank = -softplus(-b)`, `log_p_label = LogSoftmax(main[1:]) - b - softplus(-b)`) $\rightarrow$ trailing **`Op#18 SOFTMAX`** (take `log()` in TFLite; **drop `Op#18` in custom C**).
* **`large-joint_prior.tflite` (`6` ops):** `tanh(FC_lm(dec->512) + b)` $\rightarrow$ `FC_out(->4100)` $\rightarrow$ slice `main[1:4096]` $\rightarrow$ `SOFTMAX` (`[B, 4095]`).
* **HAT Beam Search:** Pass 1 (`B=4, width=5.0, max_sym=6, prior_w=0.0` in `CONTINUOUS`/`NATCON`, `0.26` via `joint_prior` in `SHORT`); Pass 2 (`B=9, width=7.0, max_sym=8, prior_w=0.26` subtracting `0.26 * log(prior)` from non-blanks). **Prune inner expansion `A` against `max(best_a, best_b) - beam_width`** so blank frames exit at step 0 in 1–4 invokes rather than spinning `max_sym` iterations. Cache `(curr, prev) -> (dec_vec, log_prior)`.

---

### Stage 3: Pass-2 Cascaded Encoder, `joint_aux`, and Rescorers

* **`large-cascaded_encoder.tflite` (`59` in/out, `0` positional mismatches):** Supports `T=1,2,4,8` (`T=1` `25.9× RT`; `T=4` `65.2× RT`). Uses **relative positional embeddings** (`[8,80,23]` / `[8,80,26]` `int8`), `640` inner width (`8×80`), 2-group causal norm (`[1,1,2,320]`): **1 causal layer** (`[1,22,8,80]` K/V, `[1,22]` bool) + **5 lookahead layers** (`[1,25,8,80]` K/V, `[1,25]` & `[1,3]` bool, `[1,3,8,80]` future cache, `[1,3,640]` lookahead buffer = `5 × 3 = 15 frames = 900 ms`). Discard first `15` output frames; flush utterance end with `15` zero frames.
* **`large-joint_aux.tflite` (`19` ops):** Identical `512->4100` projection to `joint_posterior`; runs HAT on `aux[4]` ending in `EXP` (`[B, 4]` linear probs).
* **`large-rank_candidates_acoustic.tflite` (`177` ops):** Resize all 4 inputs (`[1,T,384]`, `[1,T]`, `[1,K,L]`, `[1,K,L]`). **Padding polarity: `True = padded, False = valid`**. Append `</S> = 2` (no `<S>`). Outputs **`[K, L]`** sigmoid confidences (`0..1`) with non-zero dummy values on padded slots; score = $\sum_{\text{valid}} \ln(\max(\text{conf}_{k,l}, 10^{-6}))$.
* **`large-rank_candidates.tflite` (`826` ops):** Fixed `[1, 8, 32]`. Internally slices `[0..30]` (`31` tokens) and prepends `<S>=1` with a causal + 6-left-pad attention mask (`[8, 1, 32, 38]`). **Padding polarity: `True = padded, False = valid`**. **Do NOT prepend `<S>`**. Output `[8, 32]` f32 gives token log-probs (already zeroed on `pad=True`); sum row directly. For sequences `> 31` tokens, `engine_conch.c` slides a shared suffix window of up to `31` tokens (`ONDEVICE_LARGE_SHORT*.config` uses `ac_weight=1.0`, `lm_weight=0.4324`).

---

## 3. Vocabulary (`large.syms.compact`)

* **Binary layout (`22,176` B):** `0x00`: `u32` ver `2`; `0x04`: `u32` path len `118`; `0x08`: path `/placer/.../4096/wpm.syms`; `0x7e..0x9f`: header metadata; **`0xa0..0x369f` (`13,824` B): `marisa-trie`** (`"We love Marisa.\0"`, `4,096` keys); **`0x36a0..0x569f` (`8,192` B): `uint16[4096]` 1-based permutation** (`marisa_id = table[sym_id] - 1`, `Mapping B`).
* **IDs:** `0=<epsilon>` (blank), `1=<S>` (BOS), `2=</S>` (EOS), `3=<noise>`, `4=<UNK>`, `5..197` XML tags + **137 spoken-punct macros** (`▁{period}`, `▁{comma}`, ...), `198..4095` WordPiece subwords (`▁` U+2581 prefix). *(Identical in `large_natcon.syms.compact`.)*

---

## 4. Auxiliary Subsystems Reference

1. **`VOICE_CLEANER_20230925_VOICE_CLEANER.tflite` (`[1,2,1280] -> [1,2,512]`, `Op#41..75`):**
   * Splits `1280` into `[1024]` (`[f_t (0..511), f_{t-1} (512..1023)]`) and `[256]` (L2-norm `SODA_speakerid` embedding or `zeros(256)`). Applies internal CMVN (`const[203]`, `const[155]`), modulates 4 FiLM Conformer blocks via `256`-dim embedding, adds residual `f_t` (`Op#50` -> `Op#781`), outputs enhanced `512`-dim mel frames (`min=0, max~12`) for standard ASR `CMVN -> encoder`.
2. **`voice_match/SODA_speakerid.tflite` & `DIARIZATION_speakerid.tflite`:**
   * Take unnormalized `raw_512` (`[1,512]` for `SODA_speakerid` 3-layer LSTM; `[2,512]` for `DIARIZATION_speakerid` 12-layer Conformer); both apply built-in CMVN (`7.10..9.14`) and output L2-normalized `[1, 256]` embeddings (`dot(a,b)` cosine similarity; verified `0.7257 / 0.7254` across utterance halves).
   * *Important:* `DIARIZATION_speakerid` and `ONDEVICE_langid` name inputs `Placeholder_1, Placeholder_10, ..., Placeholder_2` (lexicographical!) while outputs are sequential (`conf_0..11`). Bind states by DAG BFS reachability over `_get_ops_details()` rather than positional `zip`.
3. **`diarization/SODA_SPEAKER_TURN.scd.*`:**
   * Normalize `raw_512` by `SODA_SPEAKER_TURN.scd.mean_stddev[512]` (`6.71..8.61`), step `scd.encoder` in `[3, 512]` chunks (`90 ms`), decode via `scd.decoder` (`[4]` i32, `2×[4,128]`) + `scd.joint_model` (`[4, 75]` over `scd.syms`: `<epsilon>, <s>, </s>, <space>, <noise>, a..z, ..., |, <text_only>`).
4. **Unified Endpointer (`acousticmodel/SODA_LARGE_DICTATION_EP_UNIFIED_FRONTEND...`):**
   * Unmask `XOR 0x1a`. Feeds `[norm_512, zeros(16)]` (`528` floats) + LSTM states every `30 ms`; `exp(output79)` yields `[P(speech), P(init_sil), P(pause), P(eos)]`. Endpoint cleanly when `(P_pause + P_eos) > 0.65 && P_speech < 0.25`.
5. **Magic Mic (`magic_mic/SODA_V2_*`):**
   * Unmask both `.int8.tflite` files via `XOR 0x1a`. Frontend: `25 ms` (`400` samples) / `10 ms` (`160` step), periodic Hann, `512`-pt FFT `|X|`, `40`-mel (`125..7500 Hz`), `ln(E+1)`, normalized by `SODA_V2_acoustic_meanstddev_vector[40]`. Feed `[1,40]` $\rightarrow$ `SODA_V2_acoustic_model` (`[1,64]`) $\rightarrow$ `SODA_V2_model` with `[1,10]` `int64` recent word IDs (`SODA_V2_vocabulary.syms` OpenFST table) $\rightarrow$ `acoustic_prediction`, `prediction`.
6. **`langid/ONDEVICE_langid.tflite` (Verified: `97.0%` `en-us`):**
   * **Inputs / Outputs:** `[2, 512]` `float32` unnormalized `raw_512` (`0.97` pre-emphasis confirmed: `L1=0.991, tilt_sd=0.929` vs built-in CMVN `7.10..9.14`, beating `preemph=0.0`'s `L1=1.415, tilt_sd=1.688`), 87 `Placeholder` Conformer/pool states $\rightarrow$ `[1, 79]` `float32` softmax probs (`43` mapped in `application_params_langid_stream_multiclass_ONDEVICE`, `17 = 'en-us'`).
   * **Mandatory State Binding Rule:** `Placeholder` inputs are lexicographical (`Placeholder_10, _11` before `_2`) while outputs are sequential (`conf_0..11`), and XNNPACK's `DELEGATE` fusion obscures `K`/`V` and `sum`/`sq_sum` state edges (`default_xnnpack=FAILED`). Probe `(in_pos, out_pos)` pairs once via BFS on a `BUILTIN_WITHOUT_DEFAULT_DELEGATES` interpreter, then apply that map to the XNNPACK runtime interpreter.
   * **Mandatory VAD Gating Rule:** `Op#1988` maintains a cumulative temporal mean pool across every frame fed. Feeding silence frames collapses `en-us` (`0.50 -> 0.0000` / `id38`). Feed `ONDEVICE_langid` **only on speech-active frames** (`speech_gate == True`: active VAD chunk in mic mode, or `frame_rms > max(60.0, 0.08 * peak_rms)` in WAV mode) to obtain clean classification (`0.9704` on `en-us`).

---

## 5. C Engine Architecture (Next Phase)

### Phase 1: TFLite C Reference Harness (`libtensorflowlite_c` + XNNPACK, ~700 LOC)
* **`dsp.c`**: 16 kHz PCM + DC removal + `0.97` preemph + periodic Hann + 512 FFT + 128-HTK mel (`125–7500 Hz`) + `|X|` + `ln(E+1)` + `3+0 ÷3` stacker + CMVN `512` + `0+1 ÷2` stacker.
* **`vocab.c`**: Flat `4096`-entry string table exported offline from `large.syms.compact` + `▁` detokenizer.
* **`beam.c`**: Exact `best_b`-pruned HAT RNN-T beam search (`start=(1,1)`, `(curr, prev)` hash cache).
* **`engine_tflite.c`**: Loads `.tflite` graphs with `num_threads=1` on decoder/joint/rescorer (eliminating XNNPACK futex spin!) and `1–2` on encoders; matches states by `.XX` suffix.

### Phase 2: Pure-C Zero-Dependency Engine (`libconch`)
* **Offline Compiler (`export_conch.py` $\rightarrow$ `conch_en_us.bin`):** Strip shape boilerplate, pre-pack symmetric `int8` weights (`zero_point == 0`) with aligned per-channel `float32` scales, hoist `joint_posterior` `am_proj (384->512)` & `lm_proj (320->512)` (sharing `512->4100` with `joint_aux`), drop `Op#18 SOFTMAX`, precompute Pass-1 sinusoidal `PosEmb` table and Pass-2 relative pos-emb tables (`[8,80,23/26]`).
* **Runtime Arena & Minimal Kernels:** Single `mmap()` weights + fixed arena with ring buffers for all 55 Pass-1 and 58 Pass-2 states. Core kernels: `gemm_f32_i8` (AVX2/VNNI/NEON `sdot`), `layernorm_f32`, **`causal_groupnorm2_f32`**, `silu_f32`/`tanh_f32`/`softmax_f32`/`log_softmax_f32`, `dwconv1d_causal_ring_f32`, `mhsa_ring_f32` (`d=64` Pass-1, `d=80` rel-pos Pass-2), `pool_downsample_2x_f32`, `embed_lookup_i8_f32`.

---

## 6. C Engine Efficiency & Optimization Playbook (Phase 1 & Phase 2)

Because the entire active model set fits in RAM/L3 (~150–200 MB), the C engine optimizes **streaming latency, cache locality, and quantized GEMM throughput** rather than SSD streaming.

### A. Offline Graph Compiler (`export_conch.py` $\rightarrow$ `conch_en_us.bin`)
Do not parse `.tflite` FlatBuffers at runtime. Convert all models offline into a single **64-byte-aligned, `mmap()`-ready binary blob**:
1. **Zero-copy buffer alignment:** Pre-align every weight tensor to 64 bytes (fixing the unaligned-buffer heap copies seen in TFLite on models like `ONDEVICE_langid.tflite`).
2. **Strip TFLite boilerplate:** Remove dynamic shape plumbing (`SHAPE`, `PACK`, `STRIDED_SLICE`, `RANGE`, `FILL`, `EXPAND_DIMS`, `DELEGATE`), pre-resolve lexicographical `Placeholder` state permutations (`ONDEVICE_langid`, `DIARIZATION_speakerid`), unmask `0x1a` XOR files (`SODA_LARGE_DICTATION_EP_UNIFIED_FRONTEND`, `SODA_V2_*`), and flatten `large.syms.compact` (`MARISA` + `u16[4096]` perm) into a flat 4096-entry string table.
3. **Exploit symmetric `int8` (`zero_point == 0` everywhere):** Every quantized weight has `zero_point == 0` (verified across all models). Inner dot-product loops need **zero** asymmetric offset corrections (`sum(a) * zp_w`), saving instructions and registers per tile.
4. **Pre-repack `int8` weights into SIMD cache tiles:** Transpose/pack `FULLY_CONNECTED` weight matrices into `[N/tile, K/4, tile, 4]` cache-friendly tiles for `AVX2` / `AVX-512 VNNI` or `ARM NEON sdot` alongside aligned per-channel `float32` scales.
5. **Graph fusions & dead-op elimination:**
   * **Hoist Joint projections:** Split `joint_posterior` into `am_proj (384 -> 512)` (runs **1× per encoder frame**) and `lm_proj (320 -> 512)` (runs **1× per unique beam prefix**). Share the `lm_proj` / `512 -> 4100` head across `joint_posterior`, `joint_prior`, and **`joint_aux`** (verified identical `512 -> 4100` weights — emit `aux[4]` for free without running a separate model).
   * **Eliminate `Op#18 SOFTMAX` $\rightarrow$ `log()` round-trip:** Emit HAT log-probs directly from `Op#17` (`tanh -> logits -> split -> softplus/log_softmax`).
   * **Precompute static positional tables:** Precompute Pass-1 sinusoidal `PosEmb` `[cos, sin]` lookup tables (no per-layer RoPE math needed in Pass-1!) and Pass-2 `cascaded_encoder` relative positional embeddings (`[8, 80, 23]` / `[8, 80, 26]`).

### B. Runtime Memory & Minimal Kernel Architecture (`libconch`)
* **Zero runtime heap allocations:** One read-only `mmap()` weight mapping + one pre-allocated arena containing ping-pong layer activation scratchpads and **fixed circular ring buffers for all Conformer states** (55 states in `encoder`, 58 in `cascaded_encoder`, 29 in `VOICE_CLEANER`), eliminating per-frame `memcpy` of K/V/DWConv caches.
* **Only ~12 primitives cover 100% of all models:**
  1. `gemm_f32_i8`: On-the-fly row quantization of `float32` activations to `int8` + integer dot-product (`AVX2`/`VNNI`/`NEON sdot`), falling back to `f32` FMA for small projections.
  2. `layernorm_f32` & **`causal_groupnorm2_f32`**: Streaming 2-group norm (`[1,1,1,1]` count + 2×`[1,1,2,1]` sum/sqdiff accumulators in `lconv`), running incrementally in `O(C)` per frame.
  3. `silu_f32`, `tanh_f32`, `softmax_f32`, `log_softmax_f32`.
  4. `dwconv1d_causal_ring_f32` (`kernel=15`, `stride=1`).
  5. `mhsa_ring_f32` (`8` heads: `d=64` causal in Pass-1, `d=80` with relative-pos bias in Pass-2).
  6. `pool_downsample_2x_f32` (`MAX_POOL_2D` + `AVERAGE_POOL_2D`).
  7. `embed_lookup_i8_f32` (dequantize `int8` rows on lookup).

### C. Algorithmic, Threading & Scheduling Speedups
1. **Chunked Conformer execution (`T=4` or `T=8`):** Converts `FULLY_CONNECTED` GEMVs into compute-dense GEMMs across time steps. Verified in TFLite benchmarks: `T=4` yielded **2.4× speedup** in Pass-1 (`84.1× RT`) and **2.5× speedup** in Pass-2 (`65.2× RT`). Use `T=1` (`60 ms`) for lowest-latency Pass-1 live partials, and **`T=4` or `T=8` for Pass-2** (especially in burst-at-flush mode).
2. **Two-entry `(y_{u-2}, y_{u-1})` Decoder + JointLM + Prior hash cache:** Caching `(prev, curr) -> (dec_out[320], lm_proj[512], log_prior[4095])` eliminates ~80–90% of decoder, joint-LM, and prior computation across blank frames.
3. **Exact `best_b` beam pruning + Fast Blank Skip:** Prune inner `A` expansions strictly against `max(best_a, best_b) - beam_width` (never against `best_a` alone, which causes `max_sym` runaway loops on silence frames). When the top beam already has $P(\text{blank}) > 0.995$, skip inner expansions immediately (1 joint eval instead of 40–135).
4. **Batched beam head (`batch = B`):** Evaluate all `B` active beam expansions simultaneously in a single `gemm` call (`[B, 512] x [512, 4100]`) so the `8.4 MB` output matrix is streamed from RAM/L3 **once per frame**, not `B` times.
5. **Single-threaded micro-ops (eliminate XNNPACK threadpool spin):** Never attach multi-thread worker pools to `[1, 384]`/`[1, 512]` decoder, joint, prior, or EP calls — futex/busy-wait synchronization burns multiple CPU cores on ~100 µs ops. Run micro-ops on **1 thread** and reserve multi-threading strictly for large chunked Conformer layers or Pass-2 background execution.
6. **VAD-gated execution & shared single-pass DSP:**
   * When idle: run **zero** Conformer/Decoder inference (only DC-removed RMS VAD + `~420 ms` PCM pre-roll ring buffer, keeping idle CPU near `0%`).
   * Share **one** `512`-pt FFT + `128`-mel (`raw_512`) pass across `VOICE_CLEANER`, `SODA_speakerid`, `DIARIZATION_speakerid`, `LangID` (VAD-gated), `SCD`, `UnifiedEP`, and ASR `encoder`.
7. **Dual-thread / Deferred Pass-2 schedule:** Thread 1 runs Pass-1 (`60 ms` steps) for instant partials; Thread 2 runs `cascaded_encoder` (`T=4` or utterance-end burst with 15-frame zero flush) + Pass-2 + `rank_candidates_acoustic` for final hypotheses.
8. **Low-Latency Single-Word-Per-Line Committer (`--words`):** Uses unbuffered POSIX `read(STDIN_FILENO, ...)` and `fflush(stdout)` per word. Supports `--word-pass 1` (default, ~60–120 ms latency, ~5× RT: causal `enc1` + `B=4` `beam1` + optional `prior1` `0.26`, skipping `casc` completely) and `--word-pass 2` (~900 ms lookahead, ~3.5× RT: true causal `casc_t4` + `beam2` `prior2` `0.26`, zero speculative `casc` bursts mid-speech unless `--word-lookahead < 15`). End-of-utterance `rank_candidates_acoustic` + `rank_candidates` rescoring runs only at flush (`conch_flush`) rather than mid-sentence with a synthetic `</S>`; 8-frame (`480 ms`) blank pauses or VAD silence (`240 ms`) commit trailing words immediately.
