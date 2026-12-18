# gasr

Lightweight, standalone streaming ASR engine in C11 for the SODA `en_us` (`conch cnch24d3`) two-pass Conformer-Transducer pipeline.

* **Zero TensorFlow runtime dependency (`ENGINE=conch`, default):** Compiles to a single static binary (`~100 KB`) using pure C11 + `-lm`, with runtime CPUID dispatch for AVX2/FMA on x86-64 and NEON on ARM64.
* **Two-pass streaming:** Causal Pass-1 Conformer (`60 ms` frames) for instant partials, plus non-causal 15-frame (`900 ms`) lookahead Pass-2 Cascaded Conformer, ILM prior subtraction, and acoustic + Conformer LM rescoring.
* **Home Assistant / Wyoming ready:** Continuous `--stdin` PCM streaming with auto-calibrated hysteresis VAD, `420 ms` pre-roll, peak-safe speech AGC, neural endpointer (`--ep`), and `--jsonl` output.

---

## Quick Start (Prebuilt Release Binary)

1. **Download `gasr` from [GitHub Releases](../../releases/latest):**
   ```bash
   REPO="biemster/gasr"
   TAG="$(curl -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/${REPO}/releases/latest" | awk -F/ '{print $NF}')"
   curl -fsSL -o gasr "https://github.com/${REPO}/releases/download/${TAG}/gasr-${TAG}-linux-amd64"
   # (or linux-arm64 for aarch64 / Raspberry Pi 64-bit)
   chmod +x gasr
   ```

2. **Download & compile the SODA `en_us` models once:**
   ```bash
   pip install numpy marisa-trie
   python3 tools/export_conch.py ./models
   ```
   `export_conch.py` automatically downloads Google's ChromeOS SODA DLC image (`dlc.img`), unpacks the SquashFS image in pure Python (no `unsquashfs` required), compiles all graphs into `./models/conch_en_us.bin`, and exports `large.vocab.bin` / `large_natcon.vocab.bin`.

3. **Transcribe a WAV or stream live audio:**
   ```bash
   # 16 kHz mono s16le WAV
   ./gasr ./models --wav test.wav --mode continuous

   # Recommended low-latency streaming configuration (T=1 Pass-1 partials, T=4 Pass-2 burst at flush)
   ./gasr ./models --wav test.wav --mode natcon \
       --chunk-t 1 --casc-chunk-t 4 --no-pass2-live --spoken-punct --ep

   # Continuous live mic stream via PipeWire/PulseAudio
   parec --format=s16le --rate=16000 --channels=1 --latency-msec=60 \
     | ./gasr ./models --stdin --vad --no-pass2-live --casc-chunk-t 4 --jsonl

   # Lowest-latency single-word-per-line streaming over a non-PTY pipe (flushed per word)
   parec --format=s16le --rate=16000 --channels=1 --latency-msec=60 \
     | ./gasr ./models --stdin --words --mode natcon --words --prior-w-pass1 0.26
   ```

---

## Docker (Compiler-Free Build)

The `Dockerfile` pulls the latest `gasr` binary from GitHub Releases and runs `tools/export_conch.py` to fetch and compile the models without any C compiler in the image:

```bash
docker build --build-arg GITHUB_REPO=biemster/gasr -t gasr .

# Transcribe a WAV file
docker run --rm -v "$PWD:/data" gasr /models --wav /data/test.wav --mode continuous

# Run as a stdin JSONL daemon (16 kHz mono s16le PCM on stdin)
parec --format=s16le --rate=16000 --channels=1 --latency-msec=60 \
  | docker run --rm -i gasr
```

---

## Building From Source

### Pure-C Engine (Default, Zero Dependencies)
Requires only `gcc`/`clang` and `make`:
```bash
make
# Or statically linked on Alpine/musl:
make LDFLAGS="-static"
```

### TFLite Reference Backend (Optional Fallback)
To compare against TensorFlow Lite C (`libtensorflowlite_c.so`):
```bash
make ENGINE=tflite TFLITE_PREFIX=/path/to/tflite
```

---

## CLI Usage & Parameters

```text
gasr <model_dir_or_bin> (--wav <file.wav> | --stdin) [options]
```

`<model_dir_or_bin>` can be a `SODAModels/` directory, an `endtoendmodel/` directory, or a directory containing `conch_en_us.bin`, `*.vocab.bin`, and `*.mean_stddev`.

### Input Source

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--wav <file.wav>` | — | Read a `16 kHz`, `16-bit signed PCM` (`s16le`), `mono` RIFF/WAVE file. |
| `--stdin` | — | Continuously read raw `16 kHz mono s16le` PCM frames from `stdin`. |
| `--stream-sim` | off | With `--wav`, feed audio in `--chunk-ms` increments to print live Pass-1 partials. |
| `--chunk-ms <ms>` | `60` | Chunk duration in milliseconds for `--stream-sim` (minimum effective step `10 ms`). |

### Model & Pipeline Mode

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--mode continuous\|short\|natcon` | `continuous` | `continuous`: dictation / far-field (`domain_id=2`, enhancer off). `short`: short-query (`domain_id=1`, enhancer on). `natcon`: natural conversation (`domain_id=1`, enhancer + `large_natcon` vocab + `joint_aux`). |
| `--vocab <vocab.bin>` | auto | Override path to exported `CNCHVOC1` vocabulary file (`large.vocab.bin` or `large_natcon.vocab.bin`). |
| `--enhancer` / `--no-enhancer` | auto | Force `VOICE_CLEANER` mel-domain speech denoiser on or off (`auto`: off for `continuous`, on for `short`/`natcon`). |
| `--domain <id>` | auto | Override encoder `domain_id` (`1`=Voice Search/Farfield, `2`=Hotquery/IME, `3`=Telephony, `4`=Caption). |
| `--ep` | off | Enable `SODA_LARGE_DICTATION_EP_UNIFIED_FRONTEND` neural endpointer; in `--stdin --vad` mode, triggers early endpointing when `(P_pause + P_eos) > 0.65 && P_speech < 0.25`. |

### Latency, Chunking & Decoding

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--chunk-t 1\|2\|4\|8` | `1` | Pass-1 Conformer chunk size (`T` frames @ `60 ms`/frame). `1` gives `60 ms` partial latency; `4` gives `~2.4x` higher throughput. |
| `--casc-chunk-t 1\|2\|4\|8` | `--chunk-t` | Pass-2 Cascaded Conformer chunk size. Pair `--chunk-t 1 --casc-chunk-t 4 --no-pass2-live` for instant Pass-1 partials and fast utterance-end Pass-2 bursts. |
| `--no-pass2-live` | off | Defer Pass-2 Cascaded Conformer + beam search until utterance flush instead of running concurrently during speech. |
| `--prior-w <float>` | `0.26` | Pass-2 HAT Internal Language Model (`joint_prior_1`) subtraction weight. |
| `--prior-w-pass1 <float>` | auto (`-1`) | Pass-1 ILM (`joint_prior`) subtraction weight (`-1` auto-enables `0.26` in `short` mode). |
| `--ac-weight <float>` | `1.0` | `rank_candidates_acoustic` LAS rescorer weight. |
| `--lm-weight <float>` | `0.15` | `rank_candidates` 8-layer Conformer LM rescorer weight (SODA short config uses `0.4324`). |
| `--words` | off | Lowest-latency single-word-per-line output with `fflush(stdout)` per word (defaults to `--word-pass 1`, `~60–120 ms` latency, ~5× RT). |
| `--word-pass 1\|2` | `1` (in `--words`) | `1`: causal Pass-1 (`B=4` + `prior1` ILM, zero `casc` overhead, lowest latency). `2`: full Pass-2 (`900 ms` lookahead + `prior2`, `~3.5× RT`; flush rescoring runs at utterance end). |
| `--word-lookahead <0..15>` | auto (`1` p1 / `15` p2) | Extra `60 ms` lookahead frames after a word completes before committing (`0` = minimum latency). |
| `--words-lm` | off | Also run the 50 MB 8-layer Conformer LM (`rank_candidates`) live mid-stream during `--words` (higher CPU; off by default). |
| `--no-rescore` | off | Disable `rank_candidates_acoustic` (LAS acoustic rescorer) and `rank_candidates` (Conformer LM rescorer). |
| `--spoken-punct` | off | Convert spoken punctuation macros (`▁{period}`, `▁{comma}`, `▁{question-mark}`, etc.) to `.`, `,`, `?`, etc. |
| `--threads <N>` | `1` | Worker threads (`1..8`) for large matrix multiplications (`encoder`, `cascaded_encoder`, batched `joint`, and Conformer LM rescorer). `1` spawns zero worker threads; `2` or `4` parallelizes across cores on multi-core hosts. |

### Live VAD, AGC & Output (`--stdin`)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--vad` / `--no-vad` | on | With `--stdin`, segment utterances automatically using hysteresis VAD + `420 ms` pre-roll + speech AGC. With `--no-vad`, treats the entire `stdin` stream up to EOF as one utterance. |
| `--vad-rms <float>` | `0` (auto) | Fixed speech RMS threshold. When `0`, calibrates ambient noise over the first `0.5 s` (`start = max(40, 2.8*noise)`, `stop = max(25, 1.7*noise)`) and adapts continuously during silence. |
| `--silence-ms <ms>` | `750` | Trailing silence duration before flushing and resetting the utterance state. |
| `--mic-gain <float>` | `0` (auto) | Fixed PCM gain multiplier. When `0`, applies peak-safe speech-gated AGC targeting `RMS ~ 2200` (clamped to avoid clipping `> 30000`). |
| `--jsonl` | off | Emit newline-delimited JSON events (`{"type":"partial","pass1":"..."}` and `{"type":"final","text":"...","pass1":"...","pass2":"...","audio_s":...,"elapsed_ms":...,"rtf":...}`). |

### Speaker Recognition & Voice Cleaner (`SODA_speakerid`)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--enroll <name>` | — | Enroll speaker embedding from `--wav` or `--stdin` into `--speaker-db` and exit. |
| `--voice-match` | off | Identify the active speaker against `--speaker-db` and feed live embeddings into `VOICE_CLEANER` (when enhancer is active). Emits `"speaker"` & `"speaker_cos"` in `--jsonl`. |
| `--speaker-db <path>` | `speakers.db` | Path to speaker profile database file. |
| `--target-speaker <name>` | — | Condition `VOICE_CLEANER` from frame 0 on an enrolled speaker profile from `--speaker-db`. |
| `--vm-thresh <float>` | `0.50` | Minimum cosine similarity (`0..1`) required for `--voice-match` identification. |
| `--list-speakers` | — | List enrolled speaker names in `--speaker-db` and exit. |
| `--delete-speaker <name>` | — | Remove an enrolled speaker from `--speaker-db` and exit. |

### Auxiliary Subsystems (`langid`, `diarize`, `scd`, `magic-mic`)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--langid` | off | Enable speech-gated streaming Language ID (`ONDEVICE_langid`, top-3 languages + probabilities). |
| `--diarize` | off | Enable online speaker diarization (`DIARIZATION_speakerid`, clustering + `--speaker-db` profile matching). |
| `--scd` | off | Enable streaming character RNN-T Speaker Turn Detector (`SODA_SPEAKER_TURN.scd`). |
| `--magic-mic` | off | Enable Magic Mic multimodal EOS predictor (`SODA_V2` acoustic + 10-word semantic context). |
| `--all-extras` | off | Shorthand enabling `--langid`, `--diarize`, `--scd`, `--ep`, and `--magic-mic`. |
