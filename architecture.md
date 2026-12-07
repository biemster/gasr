# SODA `en_us` (`conch cnch24d3`) Model Architecture, Reference Pipeline & C Engine Blueprint

## 1. Model Inventory (`endtoendmodel/` & `enhancer/`)

All `.tflite` files use **pure symmetric dynamic-range weight-only `int8` quantization** (`zero_point == 0` across all verified weights, `float32` activations/I/O, no `uint8`/`int16` weights).

| File | Role | Mode(s) | Inputs | Outputs | Quantization Verified |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `large_continuous_frontend_params.mean_stddev` | CMVN stats (528 floats = 4×128 + 16 dummy) | Continuous | — | — | — |
| `large_short_frontend_params.mean_stddev` | CMVN stats (identical to continuous) | Short / Short Natcon | — | — | — |
| `large-encoder.tflite` | Pass-1 Causal Conformer Encoder | All | `inputs [1,T,1024]` f32, `domain_id [1]` i32, 55 states | `outputs [1,T,384]` f32, 55 states | 89/89 per-channel (`qdim=3` DWConv, `qdim=0` FC) |
| `large-decoder.tflite` | Pass-1 Stateless 2-Token Decoder | All | `inputs [B]` i32 (curr), `previous_decoder_state_0 [B]` i32 (prev) | `outputs [B,320]` f32, `next_decoder_state_0 [B]` i32 | 1 per-channel (`[320,640]`), 4 per-tensor (`[4096,320]`, `[1,320]`) |
| `large-joint_posterior.tflite` | Pass-1 HAT Joint Posterior | All | `inputs [B,384]` f32 (enc), `aux_inputs [B,320]` f32 (dec) | `outputs [B,4096]` f32 (probs) | 3/3 per-channel (`qdim=0`) |
| `large-joint_prior.tflite` | Pass-1 HAT ILM Prior | All | `inputs [B,320]` f32 | `outputs [B,4095]` f32 (probs) | — |
| `large-joint_aux.tflite` | Auxiliary Joint Head (E2E Endpointer) | `SHORT_NATCON` | `inputs [B,384]` f32, `aux_inputs [B,320]` f32 | `outputs [B,4]` f32 (linear `exp` probs; uses indices 2, 3) | Shares `512->4100` weights/structure with `joint_posterior` |
| `large-cascaded_encoder.tflite` | Pass-2 Non-Causal Cascaded Encoder | All | `inputs [1,T,384]` f32, 58 states | `outputs [1,T,384]` f32, 58 states | 68 per-channel, 6 per-tensor (`[8,80,23]`/`[8,80,26]` rel-pos) |
| `large-decoder_1.tflite` | Pass-2 Stateless 2-Token Decoder | All | `inputs [B]` i32, `previous_decoder_state_0 [B]` i32 | `outputs [B,320]` f32, `next_decoder_state_0 [B]` i32 | Same graph as Pass-1 |
| `large-joint_posterior_1.tflite` | Pass-2 HAT Joint Posterior | All | `inputs [B,384]` f32, `aux_inputs [B,320]` f32 | `outputs [B,4096]` f32 (probs) | Same graph as Pass-1 |
| `large-joint_prior_1.tflite` | Pass-2 HAT ILM Prior | All | `inputs [B,320]` f32 | `outputs [B,4095]` f32 (probs) | Same graph as Pass-1 |
| `large-rank_candidates_acoustic.tflite` | LAS Acoustic Confidence Rescorer | All | `encoded [1,T,384]` f32, `encoded_padding [1,T]` bool, `candidate_labels [1,K,L]` i32, `candidate_paddings [1,K,L]` bool | `Identity_861 [K,L]` f32 (sigmoid per-token confidences `0..1`) | — |
| `large-rank_candidates.tflite` | Text-only 8-Layer Conformer LM Rescorer | `SHORT`, `SHORT_NATCON` | `candidate_labels [1,8,32]` i32, `candidate_paddings [1,8,32]` bool | `EnsureShape [8,32]` f32 (token log-probs), `GatherV2_1 [8,32]` i32 | — |
| `large.wpm.portable` / `large.syms.compact` | WordPiece / MARISA-Trie Vocab (4096) | `CONTINUOUS`, `SHORT` | — | — | — |
| `large_natcon.wpm.portable` / `.syms.compact` | Natural-Conversation Vocab | `SHORT_NATCON` | — | — | — |
| `../enhancer/VOICE_CLEANER_20230925_VOICE_CLEANER.tflite` | Mel-Domain Speech Enhancer (4-layer causal Conformer) | `SHORT`, `SHORT_NATCON` (not `CONTINUOUS`) | `inputs [1,2,1280]` f32, 29 states (`4 × 7` layer states `[1,30,8,32]`, `[1,30]` bool, `[1,30,8,32]`, `[1,14,1,256]`, `[1,1,1,1]`, `[1,1,2,1]`, `[1,1,2,1]` + `[1]` i32 step) | `outputs [1,2,512]` f32, 29 states | — |

---

## 2. End-to-End Pipeline Architecture (`ONDEVICE_LARGE_CONTINUOUS`)

### Stage 0: Audio Frontend DSP (`16 kHz mono s16le` $\rightarrow$ `[1, T, 1024]`)

All DSP parameters below are **empirically calibrated** against `large_continuous_frontend_params.mean_stddev` (`speech_active` frames give `mean=7.64` vs `7.85`, `std=1.62` vs `1.69`, post-CMVN `mean=-0.13, std=1.13`) and validated end-to-end.

1. **Input Audio:** 16 kHz, 16-bit signed PCM (`int16`) cast directly to **`float32` in `[-32768.0, 32767.0]`**.
2. **Optional AGC (`AutoGainControl`, `27582545`, unexercised in clean WAV pipeline):**
   * Target level `2.0`, floor `0.01`, window `384`, gain `0.1`, max `1.25`. *(Note: Quiet live mics with `rms ~ 50..200` fall ~3.5 log-units below `cmvn_mean` and require AGC/gain normalization and DC-offset removal before framing; clean WAVs at `rms ~ 2500` do not.)*
3. **Pre-emphasis (CONFIRMED REQUIRED):**
   * First-order high-pass filter with $\alpha = \mathbf{0.97}$:
     $$y[0] = x[0] \text{ (or } x[0] - 0.97 \, x_{\text{prev}} \text{ across chunks)}, \qquad y[n] = x[n] - 0.97 \, x[n - 1]$$
   * *(Reduces band-profile `tilt_sd` vs `cmvn_mean` from `1.58` down to `0.98`.)*
4. **Framing (`Framer`):** Frame length `512` samples (`32.0 ms` @ 16 kHz), frame step `160` samples (`10.0 ms`).
5. **Window (`Window`):** **Periodic Hann window**, unscaled (`win_scale = 1.0`, `6: 8.0` is NOT an `8×` sample gain):
   $$w[n] = 0.5 - 0.5 \cos\!\left(\frac{2\pi n}{512}\right), \qquad n \in [0, 511]$$
6. **FFT (`Fft`) & Magnitude Spectrum (CONFIRMED MAGNITUDE, NOT POWER):**
   * `512`-pt real FFT (`rfft`) $\rightarrow$ `257` complex bins.
   * Take **magnitude** $|X_k| = \sqrt{\text{Re}(X_k)^2 + \text{Im}(X_k)^2}$. *(Power $|X_k|^2$ is ruled out because it doubles log-domain `std` to `3.24` vs `cmvn_std = 1.69`.)*
7. **Mel Filterbank (`FilterBank`):**
   * `128` HTK-scale triangular filters ($\text{mel}(f) = 2595 \log_{10}(1 + f/700)$) spanning `f_min = 125.0 Hz` to `f_max = 7500.0 Hz`, unit peak (`1.0`, no area normalization).
   * Log-compressed with floor `1.0`:
     $$m_j = \ln(E_j + 1.0), \qquad j \in [0, 127]$$
8. **Frame Stacking #1 + Subsampling #1:**
   * Initialize 3 past zero frames `mel_hist = zeros(3, 128)`.
   * Concatenate `[mel[t-3], mel[t-2], mel[t-1], mel[t]]` (oldest first) $\rightarrow$ `512` floats.
   * Subsample `1`-of-`3` at **`phase = 0`** (`mel_idx % 3 == 0`) $\rightarrow$ `30 ms` step.
9. **CMVN (`FrameNormalizeStream`):**
   * Protobuf wire fields: field `1` (`mean`, 528 floats) and field `2` (`stddev`, 528 floats).
   * Verified: `[0:512]` consists of **4 identical repeated 128-float blocks** (`max|diff| = 0.00000` across blocks `0..3`, `mean[0:128] ∈ [6.789, 8.597]`, `stddev[0:128] ∈ [1.341, 1.882]`). Trailing `[512:528]` are exact dummy slots (`mean=0.0, stddev=1.0`).
   * Normalize:
     $$x_i = \frac{f_i - \text{mean}[i]}{\text{stddev}[i]}, \qquad i \in [0, 511]$$
10. **Frame Stacking #2 + Subsampling #2:**
    * Pair consecutive CMVN frames (`0+1 / ÷2`): `[norm[2k], norm[2k+1]]` $\rightarrow$ **`1024` floats** at **`60 ms` step** feeding `large-encoder.tflite` `[1, T, 1024]`.
    * At utterance flush, if an odd trailing `512`-dim CMVN frame remains, zero-pad the second half (`[norm_last, zeros(512)]`).

---

### Stage 1: Pass-1 Causal Conformer (`large-encoder.tflite`)

* **Dynamic Chunking Verified:** `ResizeInputTensor` succeeds for **`T = 1, 2, 4, 8`**.
  * Benchmarks (`2.03 s` audio, CPU XNNPACK): `T=1` takes `57.2 ms` (`RTF=0.028`, `35.5× RT`); `T=4` takes `24.1 ms` (`RTF=0.012`, `84.1× RT`). `max|T=1 - T=4| = 0.0467` (identical decoded transcripts).
* **Inputs (`57`) & Outputs (`56`):**
  * `[0] inputs`: `[1, T, 1024]` `float32`
  * `[1] domain_id`: `[1]` `int32` (`CONTINUOUS`: `VOICE_SEARCH=1, FARFIELD=1, HOTQUERY=2, IME=2, TELEPHONY=3, CAPTION=4`; default `2`).
  * `[2..56] conformer_encoder_1/previous_state.00..54` $\leftrightarrow$ `[1..55] next_state.00..54` (`0` positional mismatches; recommended to bind by `.00..54` suffix).
* **Verified Internal Structure:**
  1. **Input Adapter (`Op#0..24`):**
     * Reshapes `[1, T, 1024]` $\rightarrow$ `[1, 2*T, 512]` (`const [1, -1, 512]`), transposes `[1, 0, 2]` to time-major `[2*T, 1, 512]` (`30 ms` resolution).
     * Concatenates tiled `ONE_HOT(domain_id, depth=16)` $\rightarrow$ `[2*T, 1, 528]`, transposes back `[1, 0, 2]` $\rightarrow$ `[1, 2*T, 528]`, and projects via `FC(528 -> 512)`.
     * **Sinusoidal Absolute Positional Encoding (CORRECTION — NOT per-layer RoPE):** `Op#15..24` compute `pos = previous_state.54 + range(0, 2*T)`, multiply by `inv_freq [1, 1, 256]`, compute `Sin` & `Cos`, concatenate `[Sin, Cos]` (`512` dims), and **ADD directly onto the `512`-dim projected input** (`Op#24`), while outputting `next_state.54 = previous_state.54 + 2*T`.
  2. **Early Conformer Conv-Only Trunk (`conf_0..2`, `previous_state.00..11`, 512-dim @ 30 ms):**
     * 3 layers × 4 states (no MHSA):
       * `[1, 14, 1, 512]` `float32`: causal depthwise conv (`k=15`) cache, init `0.0`.
       * **`[1, 1, 1, 1]` `float32` + 2× `[1, 1, 2, 1]` `float32` (SOLVED):** Streaming **2-group causal normalization** (`lconv/StreamStep/norm_layer`, reshaped `[1, 1, 2, 256]`) cumulative frame count (`Cumsum_1`), group sum, and group squared-diff accumulators. All init `0.0`.
  3. **Temporal Downsampling:** `MAX_POOL_2D` + `AVERAGE_POOL_2D` (`2×` downsampling back to `60 ms`) + projection to `384`-dim.
  4. **Main Causal Conformer Trunk (`conf_3..8`, `previous_state.12..53`, 384-dim @ 60 ms):**
     * 6 layers × 7 states:
       * `K` cache `[1, 22, 8, 64]` `float32` (init `0.0`)
       * **Attention mask `[1, 22]` `bool`:** **Polarity confirmed: `False` = invalid/masked, `True` = valid**. New frames append `ones` (`True`), and `SELECT_V2` replaces invalid attention logits with `-2.3819763e+38`. Initialize all `bool` mask states to **`False`**.
       * `V` cache `[1, 22, 8, 64]` `float32` (init `0.0`)
       * DWConv cache `[1, 14, 1, 512]` `float32` (expansion width `512`, init `0.0`)
       * 3× 2-group causal norm accumulators (`[1,1,1,1]`, `[1,1,2,1]`, `[1,1,2,1]`, init `0.0`).
  5. **State `[56]` (`previous_state.54`):** `[1]` `int32` positional step counter, init `0`.

---

### Stage 2: Pass-1 Decoder & HAT Joint Networks

#### `large-decoder.tflite` (Stateless 2-Token Embedding Predictor, `31` ops)
* **Inputs (bind by name):**
  * `inputs [B]` `int32`: **current** token ID (lookup `Table1` `arith.constant1`).
  * `previous_decoder_state_0 [B]` `int32`: **previous** token ID (lookup `Table0` `arith.constant`).
* **CRITICAL START STATE:** Initialize decoder at **`(<S>, <S>) = (1, 1)`** (uppercase `<S>`, NOT `(0, 0)` `<epsilon>` which causes initial hallucinations!).
  *(Embedding L2 norms confirm role asymmetry: ID `0` `<epsilon>` `[14.61, 14.70]`, ID `1` `<S>` `[123.03, 236.14]`, ID `2` `</S>` `[14.87, 347.35]`.)*
* **Graph:**
  1. `next_decoder_state_0 = inputs` (`int32 [B]`)
  2. `e_prev = Dequantize(Table0_int8[prev])`, `e_curr = Dequantize(Table1_int8[curr])` (`[4096, 320]` per-tensor `int8`)
  3. `concat = [e_prev, e_curr]` (`[B, 640]`)
  4. `x = FC(640 -> 320, per-channel int8) + bias`
  5. `x = x * sigmoid(x)` (SiLU)
  6. `outputs = LayerNorm(x) * gamma + beta` (`[B, 320]`)

#### `large-joint_posterior.tflite` (`19` ops, verified)
* **Inputs:** `inputs [B, 384]` (enc), `aux_inputs [B, 320]` (dec).
* **Exact Ops (`Op#0..18`):**
  1. `h = tanh(FC_am(enc -> 512, no bias) + FC_lm(dec -> 512, no bias) + bias[512])`
  2. `logits = FC_out(h -> 4100) + bias[4100]`
  3. `SPLIT_V` into `main [B, 4096]` and `aux [B, 4]` (`aux` dropped).
  4. HAT log-probs on `main`: $b = \text{main}[0]$, $v = \text{main}[1..4095]$:
     * $\log P(\text{blank}) = -\ln(1 + e^{-b})$
     * $\log P(y_k) = \text{log\_softmax}(v)_k - b - \ln(1 + e^{-b})$
  5. **`Op#18 SOFTMAX` Caveat:** TFLite applies a trailing `SOFTMAX` over `Op#17`'s already-normalized log-probs (`outputs` sum to `1.0`). In TFLite reference code, take `log(max(out[k], 1e-30))`; in the custom C engine, **drop `Op#18`** and emit `Op#17` log-probs directly.

#### `large-joint_prior.tflite` (`6` ops, verified)
1. `h = tanh(FC_lm(dec -> 512) + bias[512])`
2. `logits = FC_out(h -> 4100) + bias[4100]`
3. `SPLIT_V` (`4096, 4`), slice `main[1:4096]` (`4095` labels) $\rightarrow$ `SOFTMAX` $\rightarrow$ `[B, 4095]` linear probs.
4. HAT ILM subtraction in Pass-2: `log_p[1:] -= prior_w * log(prior)` (`prior_w = 0.26`).

#### Beam Search Parameters (`ONDEVICE_LARGE_CONTINUOUS`)
* **Pass 1:** `beam_size = 4`, `beam_width = 5.0`, `max_symbols_per_frame = 6`, `prior_weight = 0.0`, start `(1, 1)`.
* **Pass 2:** `beam_size = 9`, `beam_width = 7.0`, `max_symbols_per_frame = 8`, `prior_weight = 0.26`, start `(1, 1)`.
* *(Raw config also lists fields `4/16: 1.55`, `5: 1.0`, `13: 0.0 (P1) / 0.1 (P2)`. Empirically, raw `log(joint_posterior)` without subtracting `1.55` from blank produces optimal scores (`-0.28` / `+2.33`); subtracting `1.55` per frame destroys scores (`-50.37`).)*

---

### Stage 3: Pass-2 Cascaded Encoder, `joint_aux`, and Rescorers

1. **Pass-2 Cascaded Encoder (`large-cascaded_encoder.tflite`):**
   * Supports dynamic `T = 1, 2, 4, 8` (`T=1`: `39 ms/s`, `25.9× RT`; `T=4`: `15 ms/s`, `65.2× RT`).
   * **59 inputs / 59 outputs** (`0` positional state mismatches between `previous_state.00..57` and `next_state.00..57`).
   * **Internal Structure (verified from state shapes & constants):**
     * **Relative positional attention embeddings** (`int8` constants `[8, 80, 23]` and `[8, 80, 26]`, NOT RoPE).
     * 6 Conformer layers at `640` inner width (`8 heads × 80`), `2`-group causal GroupNorm (`[1,1,2,320]`):
       * **1 causal layer:** `[1, 22, 8, 80]` K/V, `[1, 22]` bool left mask (`False` init).
       * **5 lookahead layers:** `[1, 25, 8, 80]` K/V, `[1, 25]` bool left mask, `[1, 3]` bool right mask, `[1, 3, 8, 80]` future cache, `[1, 3, 640]` lookahead buffer. (`5 layers × 3 frames = 15 frames = 900 ms` total lookahead delay!)
       * All 6 layers have `[1, 14, 1, 640]` DWConv cache + 3 causal GroupNorm states (`[1,1,1,1]`, `[1,1,2,1]`, `[1,1,2,1]`), plus 1 `[1]` `int32` step counter.
   * **Streaming & Flush:** Discard the first `15` output frames (`LOOKAHEAD_FRAMES = 15`) while priming; at segment end, feed `15` zero frames `[15, 384]` (edge-repeat gives equivalent `-0.27` vs `-0.28` score) to drain the remaining lookahead.
   * Feeds `large-decoder_1.tflite` + `large-joint_posterior_1.tflite` + `large-joint_prior_1.tflite`.

2. **Auxiliary Joint (`large-joint_aux.tflite`, `19` ops):**
   * Shares identical `am_proj`, `lm_proj`, and `FC_out(512 -> 4100)` graph with `joint_posterior`, splits `aux [B, 4]` (`split1`), applies HAT log-prob over `aux[0]` vs `aux[1..3]`, and finishes with **`EXP`** (linear probabilities `[B, 4]`, indices `2, 3` drive E2E endpointing in `SHORT_NATCON`).

3. **LAS Acoustic Confidence Rescorer (`large-rank_candidates_acoustic.tflite`, `177` ops):**
   * **Inputs:** `encoded [1, T, 384]` f32, `encoded_padding [1, T]` bool, `candidate_labels [1, K, L]` i32, `candidate_paddings [1, K, L]` bool.
   * **Output:** **`[K, L]` `float32`** (per-token **sigmoid confidences `0..1`** from `confidence_mlp_0 -> Sigmoid -> Squeeze -> Transpose`, NOT `[1, K]`).
   * **Verified Conventions:**
     * **Padding polarity:** **`True = padded, False = valid`**.
     * **EOS & Masking:** Append **`</S>` (`id = 2`)** to each candidate (no `<S>`). Padded slots still return non-zero dummy sigmoid values (`~0.18..0.69`), so you **must mask by `(~candidate_paddings)`**.
     * **Scoring:** $\sum_{l \text{ valid}} \ln(\max(\text{conf}_{k, l}, 10^{-6}))$ (higher is better; `"What's the weather like"+</S>` scores `~4.15–4.37` linear / `-0.19` log-sum vs `1.06–1.28` for nonsense).

4. **Text-Only Conformer LM Rescorer (`large-rank_candidates.tflite`, `892` ops):**
   * **Inputs:** `candidate_labels [1, 8, 32]` i32, `candidate_paddings [1, 8, 32]` bool (fixed `8` candidates × `32` max tokens).
   * **Outputs:** `EnsureShape [8, 32]` `float32` (per-token log-probs) + `GatherV2_1 [8, 32]` `int32` (token IDs).
   * **Verified Conventions:**
     * **Padding polarity:** **`True = padded, False = valid`** (model automatically zeroes padded float outputs).
     * **Delimiters:** **Do NOT prepend `<S>`** (model prepends BOS internally; passing `id=1` scores `-14.67`). Sum `EnsureShape[i]` over the row (`-7.50` for `"What's the weather like"` vs `-49.31` for `"ter that that what's"`).

---

## 3. Vocabulary & Binary Format (`large.syms.compact` & `large.wpm.portable`)

* **`large.syms.compact` (`22,176` bytes) Exact Binary Layout (SOLVED):**
  * `0x00..0x03`: `uint32` version (`2`)
  * `0x04..0x07`: `uint32` source path length (`118`)
  * `0x08..0x7d`: ASCII path (`/placer/.../4096/wpm.syms`)
  * `0x7e..0x9f`: 34-byte header metadata (`0x10` + hashes/offsets)
  * `0xa0..0x369f` (`13,824` bytes): standard **`marisa-trie`** (`"We love Marisa.\0"`) storing all `4,096` token strings.
  * `0x36a0..0x569f` (`8,192` bytes): trailing `uint16[4096]` 1-based permutation table (`1..4096`) mapping **`sym_id -> marisa_id + 1`** (`Mapping B`):
    $$\text{sym\_to\_str}[s] = \text{marisa\_trie.restore\_key}(\text{table}[s] - 1), \qquad s \in [0, 4095]$$
* **Authoritative Control & Special Tokens (`Mapping B`):**
  * `0`: `<epsilon>` (blank)
  * `1`: `<S>` (BOS — decoder start token)
  * `2`: `</S>` (EOS)
  * `3`: `<noise>`
  * `4`: `<UNK>`
  * `5..197`: XML semantic tags (`<addressnum>..</addressnum>`, `<hotword>`, `<money>`, etc.) + **137 spoken-punctuation / formatting macros** (`▁{period}`, `▁{comma}`, `▁{question-mark}`, `▁{ampersand}`, etc.).
  * Remainder up to `4095`: WordPiece subwords (`▁` U+2581 word-boundary prefix).
* **`large.wpm.portable` (`167,725` bytes protobuf):**
  * `field 3` (`3899` submessages: id, token, score), `field 4` (`3707` merge rules), `field 7` (`197` plain UTF-8 special/XML/macro strings). *(ID order in `field 3` does NOT match model IDs — always use `large.syms.compact`!)*

---

## 4. Reference Python Pipeline Blueprint (`soda_asr.py`)

To recreate `soda_asr.py` completely from scratch (requires `numpy`, `marisa-trie`, `ai_edge_litert` / `tflite_runtime`):
1. **`SodaVocab`**: Read `large.syms.compact`, load `[magic_off:-8192]` via `marisa_trie.Trie`, build `id_to_sym[s] = trie.restore_key(u16_tail[s] - 1)`, strip `<...>` tags, optionally expand `▁{period}`/`▁{comma}`/etc., replace `▁` with space.
2. **`StreamingFrontend`**: Maintain `prev_sample` (`0.97` preemph), `pcm_buf` (`512` len / `160` step), periodic Hann + `rfft(512)` + `|X|` + `128`-HTK mel (`125..7500 Hz`) + `ln(E+1.0)`, `mel_hist(3,128)` `phase=0` `÷3` stacker, CMVN `[:512]`, `norm_pair` `÷2` stacker (`[N, 1024]`), zero-padding odd tail on `flush()`.
3. **`StatefulEncoder`**: Load `encoder` (`domain_id=2`) and `cascaded_encoder` (`chunk_T=1..8`), map `previous_state.XX <-> next_state.XX` by `.XX` suffix, init all states to zero (`False` for `bool`), buffer partials when `chunk_T > 1`.
4. **`HatBeamDecoder`**: Start at `(curr=1, prev=1)`, cache `(curr, prev) -> (dec_vec[320], log_prior[4095])`, expand frames with `log(joint_posterior)` (`- prior_w * log(joint_prior)` in Pass-2).
5. **`SodaStreamRecognizer`**: Feed Pass-1 encoder outputs into Pass-1 decoder (instant partial) and `cascaded_encoder`; skip the first `15` `cascaded` frames, feed subsequent frames into Pass-2 decoder; on `flush()`, drain `frontend`/`enc1`, feed `15` zero frames into `casc`, run Pass-2 N-best through `Rescorer` (`rank_candidates_acoustic` + `rank_candidates`), return final transcript.

*(Verification status: All 5 micro-checks + Pass-2 + Acoustic/LM rescorer checks completed cleanly. Verified on `whatstheweatherlike.wav`: Pass-1 `-1.71`, Pass-2 `-0.28`, output `"What's the weather like"`.)*

---

## 5. Plan & Architecture for the C Engine

### Phase 1: C Reference Harness (`libtensorflowlite_c` + XNNPACK, ~700 LOC)
* `dsp.c`: WAV/PCM reader, `0.97` pre-emphasis, periodic Hann, 512-pt FFT, 128-bin HTK mel filterbank (`125–7500 Hz`), `|X|`, `ln(E + 1.0)`, `3+0 / ÷3 (phase=0)` stacker, CMVN (`512` floats), `0+1 / ÷2` stacker (`1024` floats).
* `vocab.c`: Exported flat `4096`-entry table (from `large.syms.compact`) + `▁` $\rightarrow$ space detokenizer.
* `beam.c`: HAT RNN-T beam search (`start=(1,1)`, `(curr, prev)` cache, fast blank skip + proper `A`/`B` pruning).
* `engine_tflite.c`: Loads `encoder`, `decoder`, `joint_posterior`, `joint_prior`, `cascaded_encoder`, `*_1` via TFLite C API (`num_threads=1` on decoder/joint, `1..2` on encoders); swaps `previous_state <-> next_state` pointers cleanly.

### Phase 2: Pure-C Zero-Dependency Engine

#### A. Offline Compiler (`export_conch.py` $\rightarrow$ `conch_en_us.bin`)
1. **Strip TFLite boilerplate** (`SHAPE`, `PACK`, `STRIDED_SLICE`, `RANGE`, `FILL`, `EXPAND_DIMS`).
2. **Pre-repack symmetric `int8` weights** (`zero_point == 0` everywhere!) into SIMD cache tiles alongside aligned per-channel `float32` scales.
3. **Graph fusions:**
   * Hoist `joint_posterior` `am_proj (384->512)` (1×/frame) and `lm_proj (320->512)` (1×/new prefix); optionally emit `aux[4]` from the shared `512->4100` head without loading `joint_aux.tflite`.
   * Eliminate `SOFTMAX` $\rightarrow$ `log()` round-trip (`Op#18`) in `joint_posterior`.
   * Precompute Pass-1 sinusoidal `PosEmb` `cos`/`sin` table and Pass-2 relative positional embedding lookups (`[8, 80, 23/26]`).

#### B. Runtime Memory & Kernel Architecture (`libconch`)
* **Zero runtime allocations:** Single `mmap()` weight blob + static arena with ping-pong buffers and **fixed ring buffers** for all 55 Pass-1 states and 58 Pass-2 states.
* **Exact Kernel Set Required:**
  1. `gemm_f32_i8` (row-quantized `AVX2`/`VNNI`/`NEON sdot`, `f32` fallback for small FCs)
  2. `layernorm_f32` & **`causal_groupnorm2_f32`** (streaming 2-group count/sum/sqdiff accumulator for `lconv`)
  3. `silu_f32`, `tanh_f32`, `softmax_f32`, `log_softmax_f32`
  4. `dwconv1d_causal_ring_f32` (`k=15`, `stride=1`)
  5. `mhsa_ring_f32` (`8` heads: `d=64` causal in Pass-1, `d=80` with `[8, 80, 23/26]` relative positional bias in Pass-2)
  6. `pool_downsample_2x_f32` (`MAX_POOL_2D` + `AVERAGE_POOL_2D`)
  7. `embed_lookup_i8_f32`
* **Algorithmic Speedups:** Chunked Conformer execution (`T=4` / `T=8`), `(prev, curr)` decoder+jointLM cache, batched beam head, and dual-thread Pass-1 / Pass-2 scheduling.
