#!/usr/bin/env python3
"""
soda_asr.py — Full-featured Python reference pipeline for SODA en_us (conch cnch24d3).

Features:
  - True streaming 16kHz s16le DSP frontend (0.97 preemph, 32ms/10ms Hann FFT, 128-mel, CMVN)
  - Pass-1 Causal Conformer + HAT Beam Search (with (prev, curr) decoder cache & exact B-pruning)
  - Pass-2 Non-Causal Cascaded Conformer (15-frame lookahead + EOS flush) + HAT ILM prior
  - Utterance-end N-best rescoring via Acoustic Confidence + Conformer Text LM
  - Low-CPU --mic mode: 0.5s noise-floor calibration, DC removal, peak-safe speech AGC,
    420ms pre-roll, VAD-gated Pass-1, and burst Pass-2 on endpoint.

Usage:
  # Transcribe a WAV file (batch or simulated real-time chunks):
  python3 soda_asr.py /path/to/endtoendmodel --wav test.wav [--stream-sim]

  # Live microphone transcription (Ctrl+C to quit):
  python3 soda_asr.py /path/to/endtoendmodel --mic [--mic-debug]
"""

import argparse
from collections import deque
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import wave
import numpy as np


# ---------------------------------------------------------------------------
# TFLite Interpreter Loader
# ---------------------------------------------------------------------------
def load_interpreter(model_path, num_threads=1):
    for mod_name in ("ai_edge_litert.interpreter", "tflite_runtime.interpreter", "tensorflow.lite"):
        try:
            parts = mod_name.split(".")
            mod = __import__(mod_name, fromlist=[parts[-1]])
            try:
                return mod.Interpreter(model_path=model_path, num_threads=num_threads)
            except TypeError:
                return mod.Interpreter(model_path=model_path)
        except Exception:
            continue
    raise RuntimeError("Install one of: ai_edge_litert, tflite_runtime, or tensorflow")


# ---------------------------------------------------------------------------
# Vocabulary & Detokenizer
# ---------------------------------------------------------------------------
SPOKEN_PUNCT_MAP = {
    "▁{period}": ".",
    "▁{comma}": ",",
    "▁{question-mark}": "?",
    "▁{exclamation-point}": "!",
    "▁{exclamation-mark}": "!",
    "▁{colon}": ":",
    "▁{semicolon}": ";",
    "▁{ellipsis}": "...",
    "▁{hyphen}": "-",
    "▁{dash}": " -",
    "▁{new-line}": "\n",
    "▁{new-paragraph}": "\n\n",
}


class SodaVocab:
    BLANK_ID = 0   # <epsilon>
    BOS_ID = 1     # <S>
    EOS_ID = 2     # </S>

    def __init__(self, syms_compact_path):
        import marisa_trie
        with open(syms_compact_path, "rb") as f:
            sdata = f.read()
        magic_off = sdata.find(b"We love Marisa.\x00")
        if magic_off < 0:
            raise ValueError(f"Invalid MARISA header in {syms_compact_path}")
        tail_8k = np.frombuffer(sdata[-8192:], dtype="<u2") - 1
        with tempfile.NamedTemporaryFile(suffix=".marisa", delete=False) as tf:
            tf.write(sdata[magic_off:-8192])
            tmp = tf.name
        trie = marisa_trie.Trie()
        trie.load(tmp)
        os.unlink(tmp)
        self.id_to_sym = [trie.restore_key(int(tail_8k[s])) for s in range(4096)]
        self.sym_to_id = {sym: i for i, sym in enumerate(self.id_to_sym)}

    def decode(self, token_ids, keep_specials=False, apply_spoken_punct=False):
        pieces = []
        for tid in token_ids:
            sym = self.id_to_sym[tid]
            if not keep_specials and sym.startswith("<") and sym.endswith(">"):
                continue
            if apply_spoken_punct and sym in SPOKEN_PUNCT_MAP:
                pieces.append(SPOKEN_PUNCT_MAP[sym])
                continue
            pieces.append(sym)
        text = "".join(pieces).replace("▁", " ")
        if apply_spoken_punct:
            text = re.sub(r"\s+([.,?!:;])", r"\1", text)
        return text.strip()


# ---------------------------------------------------------------------------
# Streaming Audio Frontend (16kHz s16le -> [T, 1024])
# ---------------------------------------------------------------------------
def read_varint(buf, pos):
    val, shift = 0, 0
    while True:
        b = buf[pos]; pos += 1
        val |= (b & 0x7f) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def load_cmvn(mean_stddev_path):
    with open(mean_stddev_path, "rb") as f:
        data = f.read()
    fields, pos = {1: [], 2: []}, 0
    while pos < len(data):
        tag, pos = read_varint(data, pos)
        fnum, wt = tag >> 3, tag & 7
        if wt == 2:
            ln, pos = read_varint(data, pos)
            fields.setdefault(fnum, []).extend(np.frombuffer(data[pos:pos + ln], dtype="<f4").tolist())
            pos += ln
        elif wt == 5:
            fields.setdefault(fnum, []).append(struct.unpack_from("<f", data, pos)[0]); pos += 4
        elif wt == 0:
            _, pos = read_varint(data, pos)
        elif wt == 1:
            pos += 8
    return np.array(fields[1][:512], dtype=np.float32), np.array(fields[2][:512], dtype=np.float32)


def build_mel_filterbank(n_fft=512, sr=16000, n_mels=128, f_min=125.0, f_max=7500.0):
    def hz2mel(f): return 2595.0 * np.log10(1.0 + f / 700.0)
    def mel2hz(m): return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    mel_pts = np.linspace(hz2mel(f_min), hz2mel(f_max), n_mels + 2)
    hz_pts = mel2hz(mel_pts)
    fft_freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    fb = np.zeros((n_mels, len(fft_freqs)), dtype=np.float32)
    for m in range(n_mels):
        f_l, f_c, f_r = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        fb[m] = np.maximum(
            0.0,
            np.minimum((fft_freqs - f_l) / max(f_c - f_l, 1e-12),
                       (f_r - fft_freqs) / max(f_r - f_c, 1e-12))
        )
    return fb


class StreamingFrontend:
    """Bit-accurate streaming frontend matching SODA continuous frontend."""
    FRAME_LEN = 512
    FRAME_STEP = 160
    PREEMPH = 0.97

    def __init__(self, mean_stddev_path):
        self.cmvn_mean, self.cmvn_std = load_cmvn(mean_stddev_path)
        self.win = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(self.FRAME_LEN) / self.FRAME_LEN)).astype(np.float32)
        self.fb_T = build_mel_filterbank().T.copy()
        self.reset()

    def reset(self):
        self.prev_sample = None
        self.pcm_buf = np.zeros((0,), dtype=np.float32)
        self.mel_hist = np.zeros((3, 128), dtype=np.float32)
        self.mel_idx = 0
        self.norm_pair = []

    def process(self, pcm_samples):
        if len(pcm_samples) == 0:
            return np.zeros((0, 1024), dtype=np.float32)
        s = np.asarray(pcm_samples, dtype=np.float32)
        pre = np.empty_like(s)
        pre[0] = s[0] if self.prev_sample is None else (s[0] - self.PREEMPH * self.prev_sample)
        if len(s) > 1:
            pre[1:] = s[1:] - self.PREEMPH * s[:-1]
        self.prev_sample = float(s[-1])
        self.pcm_buf = np.concatenate([self.pcm_buf, pre])

        if len(self.pcm_buf) < self.FRAME_LEN:
            return np.zeros((0, 1024), dtype=np.float32)

        n_frames = 1 + (len(self.pcm_buf) - self.FRAME_LEN) // self.FRAME_STEP
        idx = np.arange(self.FRAME_LEN)[None, :] + np.arange(n_frames)[:, None] * self.FRAME_STEP
        frames = self.pcm_buf[idx]
        self.pcm_buf = self.pcm_buf[n_frames * self.FRAME_STEP:]

        mag = np.abs(np.fft.rfft(frames * self.win[None, :], n=self.FRAME_LEN, axis=1)).astype(np.float32)
        mels = np.log(mag @ self.fb_T + 1.0).astype(np.float32)

        out_feats = []
        for m in mels:
            if (self.mel_idx % 3) == 0:
                stacked512 = np.concatenate([self.mel_hist[0], self.mel_hist[1], self.mel_hist[2], m])
                norm512 = (stacked512 - self.cmvn_mean) / self.cmvn_std
                self.norm_pair.append(norm512)
                if len(self.norm_pair) == 2:
                    out_feats.append(np.concatenate(self.norm_pair))
                    self.norm_pair.clear()
            self.mel_hist[:-1] = self.mel_hist[1:]
            self.mel_hist[-1] = m
            self.mel_idx += 1

        return np.stack(out_feats, axis=0) if out_feats else np.zeros((0, 1024), dtype=np.float32)

    def flush(self):
        if len(self.norm_pair) == 1:
            feat = np.concatenate([self.norm_pair[0], np.zeros((512,), dtype=np.float32)])
            self.norm_pair.clear()
            return feat[None, :]
        return np.zeros((0, 1024), dtype=np.float32)


# ---------------------------------------------------------------------------
# Stateful Encoders (Pass-1 Causal & Pass-2 Cascaded)
# ---------------------------------------------------------------------------
class StatefulEncoder:
    def __init__(self, model_path, domain_id=None, chunk_T=1, num_threads=1):
        self.interp = load_interpreter(model_path, num_threads=num_threads)
        self.chunk_T = chunk_T
        self.domain_id = domain_id

        ein0 = self.interp.get_input_details()
        if chunk_T != 1:
            self.interp.resize_tensor_input(ein0[0]["index"], [1, chunk_T, int(ein0[0]["shape"][-1])])
        self.interp.allocate_tensors()

        self.ein = self.interp.get_input_details()
        self.eout = self.interp.get_output_details()
        self.in_main = self.ein[0]
        self.in_domain = next((d for d in self.ein if d["name"] == "domain_id"), None)
        self.out_main = self.eout[0]

        st_in = [d for d in self.ein if "previous_state" in d["name"]]
        st_out = [d for d in self.eout if "next_state" in d["name"]]
        self.state_specs = []
        for di in st_in:
            snum = re.search(r"(\d+)$", di["name"]).group(1)
            do = next(d for d in st_out if d["name"].endswith(f".{snum}"))
            self.state_specs.append((di, do))

        self.reset()

    def reset(self):
        self.states = [np.zeros(di["shape"], dtype=di["dtype"]) for di, _ in self.state_specs]
        self.pending = []

    def step(self, frames):
        if len(frames) == 0:
            return np.zeros((0, int(self.out_main["shape"][-1])), dtype=np.float32)
        if self.chunk_T == 1:
            return self._run_chunks(frames)
        self.pending.append(frames)
        buf = np.concatenate(self.pending, axis=0)
        usable = (len(buf) // self.chunk_T) * self.chunk_T
        if usable == 0:
            self.pending = [buf]
            return np.zeros((0, int(self.out_main["shape"][-1])), dtype=np.float32)
        self.pending = [buf[usable:]] if usable < len(buf) else []
        return self._run_chunks(buf[:usable])

    def flush(self):
        if not self.pending:
            return np.zeros((0, int(self.out_main["shape"][-1])), dtype=np.float32)
        rem = np.concatenate(self.pending, axis=0)
        self.pending = []
        if len(rem) == 0:
            return np.zeros((0, int(self.out_main["shape"][-1])), dtype=np.float32)
        pad_n = (-len(rem)) % self.chunk_T
        padded = np.pad(rem, ((0, pad_n), (0, 0)), mode="constant") if pad_n else rem
        return self._run_chunks(padded)[:len(rem)]

    def _run_chunks(self, x):
        outs = []
        dom_arr = np.array([self.domain_id], dtype=np.int32) if self.in_domain is not None else None
        for t in range(0, len(x), self.chunk_T):
            self.interp.set_tensor(self.in_main["index"], x[t:t + self.chunk_T][None, :, :])
            if self.in_domain is not None:
                self.interp.set_tensor(self.in_domain["index"], dom_arr)
            for (di, _), st in zip(self.state_specs, self.states):
                self.interp.set_tensor(di["index"], st)
            self.interp.invoke()
            outs.append(self.interp.get_tensor(self.out_main["index"])[0].copy())
            self.states = [self.interp.get_tensor(do["index"]).copy() for _, do in self.state_specs]
        return np.concatenate(outs, axis=0)


# ---------------------------------------------------------------------------
# Streaming HAT RNN-T Beam Search Decoder (Exact B-Pruned + 1-Thread Micro-Ops)
# ---------------------------------------------------------------------------
class HatBeamDecoder:
    def __init__(self, decoder_path, joint_post_path, joint_prior_path=None,
                 beam_size=4, beam_width=5.0, max_sym=6, prior_weight=0.0):
        self.beam_size = beam_size
        self.beam_width = beam_width
        self.max_sym = max_sym
        self.prior_weight = prior_weight

        # Single-threaded for tiny [1,384]/[1,512] ops to eliminate XNNPACK spin-waiting
        self.dec = load_interpreter(decoder_path, num_threads=1)
        self.joint = load_interpreter(joint_post_path, num_threads=1)
        self.dec.allocate_tensors()
        self.joint.allocate_tensors()

        self.prior = None
        if joint_prior_path and prior_weight > 0.0:
            self.prior = load_interpreter(joint_prior_path, num_threads=1)
            self.prior.allocate_tensors()
            self.p_in = self.prior.get_input_details()[0]
            self.p_out = self.prior.get_output_details()[0]

        din, dout = self.dec.get_input_details(), self.dec.get_output_details()
        self.d_curr = next(d for d in din if "input" in d["name"])
        self.d_prev = next(d for d in din if "prev" in d["name"])
        self.d_vec = next(d for d in dout if int(d["shape"][-1]) == 320)

        jin, jout = self.joint.get_input_details(), self.joint.get_output_details()
        self.j_enc = next(d for d in jin if int(d["shape"][-1]) == 384)
        self.j_dec = next(d for d in jin if int(d["shape"][-1]) == 320)
        self.j_out = jout[0]

        self.pred_cache = {}
        self.reset()

    def reset(self):
        self.hyps = {(): (0.0, SodaVocab.BOS_ID, SodaVocab.BOS_ID)}

    def _get_pred(self, curr_tok, prev_tok):
        key = (curr_tok, prev_tok)
        hit = self.pred_cache.get(key)
        if hit is not None:
            return hit
        self.dec.set_tensor(self.d_curr["index"], np.array([curr_tok], dtype=np.int32))
        self.dec.set_tensor(self.d_prev["index"], np.array([prev_tok], dtype=np.int32))
        self.dec.invoke()
        dv = self.dec.get_tensor(self.d_vec["index"])[0].copy()
        pr = None
        if self.prior is not None:
            self.prior.set_tensor(self.p_in["index"], dv[None, :])
            self.prior.invoke()
            pr = np.log(np.maximum(self.prior.get_tensor(self.p_out["index"])[0], 1e-30)).astype(np.float32)
        if len(self.pred_cache) > 16384:
            self.pred_cache.clear()
        self.pred_cache[key] = (dv, pr)
        return dv, pr

    def _eval_joint(self, enc_vec, curr_tok, prev_tok):
        dv, pr = self._get_pred(curr_tok, prev_tok)
        self.joint.set_tensor(self.j_enc["index"], enc_vec[None, :])
        self.joint.set_tensor(self.j_dec["index"], dv[None, :])
        self.joint.invoke()
        lp = np.log(np.maximum(self.joint.get_tensor(self.j_out["index"])[0], 1e-30))
        if pr is not None:
            lp[1:] -= self.prior_weight * pr
        return lp

    def step_frames(self, enc_frames):
        for ef in enc_frames:
            A = dict(self.hyps)
            B = {}
            best_b = -1e30
            for _ in range(self.max_sym):
                if not A:
                    break
                best_a = max(v[0] for v in A.values())
                cutoff = max(best_a, best_b) - self.beam_width
                next_A = {}
                for seq, (sc, ct, pt) in sorted(A.items(), key=lambda kv: -kv[1][0])[:self.beam_size * 2]:
                    if sc < cutoff:
                        break
                    lp = self._eval_joint(ef, ct, pt)
                    bsc = sc + float(lp[0])
                    if bsc > best_b:
                        best_b = bsc
                    if seq not in B or bsc > B[seq][0]:
                        B[seq] = (bsc, ct, pt)

                    nb_cutoff = max(best_a, best_b) - self.beam_width
                    top_nb = np.argpartition(lp[1:], -self.beam_size)[-self.beam_size:] + 1
                    for k in top_nb:
                        k = int(k)
                        nsc = sc + float(lp[k])
                        if nsc < nb_cutoff:
                            continue
                        nseq = seq + (k,)
                        if nseq not in next_A or nsc > next_A[nseq][0]:
                            next_A[nseq] = (nsc, k, ct)
                A = next_A

            if B:
                kept = sorted(
                    [(s, v) for s, v in B.items() if v[0] >= best_b - self.beam_width],
                    key=lambda kv: -kv[1][0]
                )[:self.beam_size]
                self.hyps = dict(kept)

    def nbest(self):
        return [(list(seq), float(sc)) for seq, (sc, _, _) in sorted(self.hyps.items(), key=lambda kv: -kv[1][0])]

    def best_tokens(self):
        seq, _ = max(self.hyps.items(), key=lambda kv: kv[1][0])
        return list(seq)


# ---------------------------------------------------------------------------
# Utterance-End N-Best Rescorers (Acoustic Confidence + Conformer Text LM)
# ---------------------------------------------------------------------------
class Rescorer:
    def __init__(self, model_dir):
        ac_path = os.path.join(model_dir, "large-rank_candidates_acoustic.tflite")
        lm_path = os.path.join(model_dir, "large-rank_candidates.tflite")
        self.ac_path = ac_path if os.path.exists(ac_path) else None
        self.lm_interp = load_interpreter(lm_path, num_threads=1) if os.path.exists(lm_path) else None
        if self.lm_interp is not None:
            self.lm_interp.allocate_tensors()

    def score_acoustic(self, enc_seq, candidate_seqs):
        K = len(candidate_seqs)
        if self.ac_path is None or K == 0 or len(enc_seq) == 0:
            return [0.0] * K
        seqs = [ids + [SodaVocab.EOS_ID] for ids in candidate_seqs]
        L = max(len(s) for s in seqs)

        c_lbl = np.zeros((1, K, L), dtype=np.int32)
        c_pad = np.ones((1, K, L), dtype=np.bool_)
        for i, s in enumerate(seqs):
            c_lbl[0, i, :len(s)] = s
            c_pad[0, i, :len(s)] = False
        e_pad = np.zeros((1, len(enc_seq)), dtype=np.bool_)

        ac = load_interpreter(self.ac_path, num_threads=1)
        in_det = ac.get_input_details()
        ac.resize_tensor_input(in_det[0]["index"], [1, len(enc_seq), 384])
        ac.resize_tensor_input(in_det[1]["index"], [1, len(enc_seq)])
        ac.resize_tensor_input(in_det[2]["index"], [1, K, L])
        ac.resize_tensor_input(in_det[3]["index"], [1, K, L])
        ac.allocate_tensors()
        ac.set_tensor(in_det[0]["index"], enc_seq[None, :, :])
        ac.set_tensor(in_det[1]["index"], e_pad)
        ac.set_tensor(in_det[2]["index"], c_lbl)
        ac.set_tensor(in_det[3]["index"], c_pad)
        ac.invoke()

        conf = ac.get_tensor(ac.get_output_details()[0]["index"])
        valid = ~c_pad[0]
        log_conf = np.log(np.maximum(conf, 1e-6)) * valid
        return [float(log_conf[i].sum()) for i in range(K)]

    def score_text_lm(self, candidate_seqs):
        K = len(candidate_seqs)
        if self.lm_interp is None or K == 0:
            return [0.0] * K
        K_eval = min(K, 8)
        lbl = np.zeros((1, 8, 32), dtype=np.int32)
        pad = np.ones((1, 8, 32), dtype=np.bool_)
        for i in range(K_eval):
            s = candidate_seqs[i][:32]
            if s:
                lbl[0, i, :len(s)] = s
                pad[0, i, :len(s)] = False

        lin = self.lm_interp.get_input_details()
        lout = self.lm_interp.get_output_details()
        for d in lin:
            self.lm_interp.set_tensor(d["index"], pad if np.dtype(d["dtype"]) == np.bool_ else lbl)
        self.lm_interp.invoke()
        f_out = next(
            self.lm_interp.get_tensor(d["index"])
            for d in lout if np.dtype(d["dtype"]) == np.float32
        )
        return [float(f_out[i].sum()) for i in range(K_eval)] + [0.0] * (K - K_eval)


# ---------------------------------------------------------------------------
# Unified Streaming Pipeline
# ---------------------------------------------------------------------------
class SodaStreamRecognizer:
    LOOKAHEAD_FRAMES = 15

    def __init__(self, model_dir, domain_id=2, chunk_T=1, prior_w_pass2=0.26,
                 use_rescore=True, ac_weight=1.0, lm_weight=0.15, num_threads=1):
        self.vocab = SodaVocab(os.path.join(model_dir, "large.syms.compact"))
        self.frontend = StreamingFrontend(
            os.path.join(model_dir, "large_continuous_frontend_params.mean_stddev")
        )
        self.enc1 = StatefulEncoder(
            os.path.join(model_dir, "large-encoder.tflite"),
            domain_id=domain_id, chunk_T=chunk_T, num_threads=num_threads
        )
        self.dec1 = HatBeamDecoder(
            os.path.join(model_dir, "large-decoder.tflite"),
            os.path.join(model_dir, "large-joint_posterior.tflite"),
            beam_size=4, beam_width=5.0, max_sym=6, prior_weight=0.0
        )
        self.casc = StatefulEncoder(
            os.path.join(model_dir, "large-cascaded_encoder.tflite"),
            chunk_T=chunk_T, num_threads=num_threads
        )
        self.dec2 = HatBeamDecoder(
            os.path.join(model_dir, "large-decoder_1.tflite"),
            os.path.join(model_dir, "large-joint_posterior_1.tflite"),
            os.path.join(model_dir, "large-joint_prior_1.tflite"),
            beam_size=9, beam_width=7.0, max_sym=8, prior_weight=prior_w_pass2
        )
        self.rescorer = Rescorer(model_dir) if use_rescore else None
        self.ac_weight = ac_weight
        self.lm_weight = lm_weight
        self.reset()

    def reset(self):
        self.frontend.reset()
        self.enc1.reset()
        self.dec1.reset()
        self.casc.reset()
        self.dec2.reset()
        self.casc_seen = 0
        self.casc_frames = []
        self.ef1_history = []
        self.pass2_ran_live = False

    def accept_audio(self, pcm_samples, spoken_punct=False, run_pass2=True):
        feats = self.frontend.process(pcm_samples)
        return self._step_features(feats, spoken_punct=spoken_punct, run_pass2=run_pass2)

    def _step_features(self, feats, spoken_punct=False, run_pass2=True):
        if len(feats) == 0:
            return None, None
        ef1 = self.enc1.step(feats)
        if len(ef1) > 0:
            self.dec1.step_frames(ef1)
            self.ef1_history.append(ef1)
            if run_pass2:
                self.pass2_ran_live = True
                self._consume_cascaded(self.casc.step(ef1))
        p1 = self.vocab.decode(self.dec1.best_tokens(), apply_spoken_punct=spoken_punct)
        p2 = self.vocab.decode(self.dec2.best_tokens(), apply_spoken_punct=spoken_punct) if run_pass2 else ""
        return p1, p2

    def _consume_cascaded(self, cf):
        if len(cf) == 0:
            return
        if self.casc_seen < self.LOOKAHEAD_FRAMES:
            skip = min(len(cf), self.LOOKAHEAD_FRAMES - self.casc_seen)
            self.casc_seen += skip
            cf = cf[skip:]
        if len(cf) > 0:
            self.casc_frames.append(cf)
            self.dec2.step_frames(cf)

    def flush(self, spoken_punct=False):
        f_rem = self.frontend.flush()
        ef1_tail = []
        if len(f_rem) > 0:
            ef1_tail.append(self.enc1.step(f_rem))
        ef1_tail.append(self.enc1.flush())
        ef1_tail = (
            np.concatenate([x for x in ef1_tail if len(x) > 0], axis=0)
            if any(len(x) > 0 for x in ef1_tail)
            else np.zeros((0, 384), np.float32)
        )

        if len(ef1_tail) > 0:
            self.dec1.step_frames(ef1_tail)
            self.ef1_history.append(ef1_tail)
            if self.pass2_ran_live:
                self._consume_cascaded(self.casc.step(ef1_tail))

        # Run or flush Pass-2 cascaded encoder + 15-frame zero lookahead
        flush_zeros = np.zeros((self.LOOKAHEAD_FRAMES, 384), dtype=np.float32)
        if self.pass2_ran_live:
            self._consume_cascaded(self.casc.step(flush_zeros))
            self._consume_cascaded(self.casc.flush())
        elif self.ef1_history:
            all_ef1 = np.concatenate(self.ef1_history, axis=0)
            inp = np.concatenate([all_ef1, flush_zeros], axis=0)
            self._consume_cascaded(self.casc.step(inp))
            self._consume_cascaded(self.casc.flush())

        nb2 = self.dec2.nbest()
        p1_txt = self.vocab.decode(self.dec1.best_tokens(), apply_spoken_punct=spoken_punct)
        p2_txt = self.vocab.decode(nb2[0][0], apply_spoken_punct=spoken_punct) if nb2 else ""

        final_ids = nb2[0][0] if nb2 else []
        rescored_info = []
        if self.rescorer is not None and len(nb2) > 1 and self.casc_frames:
            all_cf = np.concatenate(self.casc_frames, axis=0)
            cands = [ids for ids, _ in nb2[:8]]
            ac_sc = self.rescorer.score_acoustic(all_cf, cands)
            lm_sc = self.rescorer.score_text_lm(cands)
            for idx, (ids, rnnt_sc) in enumerate(nb2[:8]):
                tot = rnnt_sc + self.ac_weight * ac_sc[idx] + self.lm_weight * lm_sc[idx]
                rescored_info.append((tot, ids, rnnt_sc, ac_sc[idx], lm_sc[idx]))
            rescored_info.sort(key=lambda x: -x[0])
            final_ids = rescored_info[0][1]

        final_txt = self.vocab.decode(final_ids, apply_spoken_punct=spoken_punct)
        if not final_txt:
            final_txt = p2_txt or p1_txt

        return {
            "pass1": p1_txt,
            "pass2": p2_txt,
            "final": final_txt,
            "nbest": nb2,
            "rescored": rescored_info,
        }


# ---------------------------------------------------------------------------
# CLI Runners: WAV & Low-CPU Live Microphone
# ---------------------------------------------------------------------------
def run_wav(rec, wav_path, stream_sim=False, chunk_ms=60, spoken_punct=False):
    with wave.open(wav_path, "rb") as wf:
        assert wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == 16000, \
            f"WAV must be 16kHz mono s16le (got {wf.getnchannels()}ch {wf.getsampwidth()*8}bit {wf.getframerate()}Hz)"
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")

    dur = len(pcm) / 16000.0
    t0 = time.perf_counter()

    if stream_sim:
        step = int(16000 * chunk_ms / 1000)
        last_p1 = ""
        for off in range(0, len(pcm), step):
            chunk = pcm[off:off + step]
            p1, _ = rec.accept_audio(chunk, spoken_punct=spoken_punct, run_pass2=True)
            if p1 is not None and p1 != last_p1:
                sys.stdout.write(f"\r\x1b[2K[{(off+len(chunk))/16000:5.2f}s P1] {p1}")
                sys.stdout.flush()
                last_p1 = p1
        print()
    else:
        rec.accept_audio(pcm, spoken_punct=spoken_punct, run_pass2=True)

    res = rec.flush(spoken_punct=spoken_punct)
    dt = time.perf_counter() - t0
    print(f"[Pass-1] {res['pass1']}")
    print(f"[Pass-2] {res['pass2']}")
    print(f"[Final ] {res['final']}")
    print(f"[Timing] audio={dur:.2f}s, elapsed={dt*1000:.1f}ms (RTF={dt/dur:.3f}, {dur/dt:.1f}x RT)")
    if res["rescored"]:
        print("[Rescored N-best]:")
        for tot, ids, rsc, asc, lsc in res["rescored"][:4]:
            txt = rec.vocab.decode(ids, apply_spoken_punct=spoken_punct)
            print(f"  tot={tot:6.2f} (rnnt={rsc:5.2f}, ac={asc:5.2f}, lm={lsc:6.2f}) -> {txt!r}")


def _read_exact(stream, nbytes):
    parts = []
    rem = nbytes
    while rem > 0:
        b = stream.read(rem)
        if not b:
            return b""
        parts.append(b)
        rem -= len(b)
    return b"".join(parts)


def open_mic_stream(chunk_samples=960, backend="auto", device=None):
    """Yields np.int16[chunk_samples] chunks via sounddevice, parec, or arecord."""
    if backend in ("auto", "sounddevice"):
        try:
            import sounddevice as sd
            import queue
            q = queue.Queue()
            def cb(indata, frames, time_info, status):
                q.put(indata[:, 0].copy())
            kw = dict(samplerate=16000, channels=1, dtype="int16", blocksize=chunk_samples, callback=cb)
            if device:
                kw["device"] = device
            with sd.InputStream(**kw):
                while True:
                    yield q.get()
            return
        except ImportError:
            if backend == "sounddevice":
                raise

    cmd = None
    if backend in ("auto", "parec") and shutil.which("parec"):
        cmd = ["parec", "--format=s16le", "--rate=16000", "--channels=1", "--latency-msec=60"]
        if device:
            cmd.extend(["-d", device])
    elif backend in ("auto", "arecord") and shutil.which("arecord"):
        cmd = ["arecord", "-q", "-t", "raw", "-f", "S16_LE", "-r", "16000", "-c", "1"]
        if device:
            cmd.extend(["-D", device])
    if not cmd:
        raise RuntimeError("Install 'sounddevice' or ensure 'parec'/'arecord' is in PATH.")

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    nbytes = chunk_samples * 2
    try:
        while True:
            raw = _read_exact(proc.stdout, nbytes)
            if not raw:
                break
            yield np.frombuffer(raw, dtype="<i2")
    finally:
        proc.terminate()
        proc.wait()


def run_mic(rec, silence_ms=750, vad_rms=0.0, mic_gain=0.0, backend="auto",
            device=None, live_pass2=False, spoken_punct=False, debug=False):
    chunk_ms = 60
    chunk_samples = 960
    silence_chunks_needed = max(1, silence_ms // chunk_ms)
    min_speech_chunks = 3      # >= 180ms to avoid triggering Pass-2 on desk clicks
    pre_roll = deque(maxlen=7) # ~420ms audio pre-roll before VAD trigger

    target_speech_rms = 2200.0
    fixed_gain = (mic_gain > 0.0)
    cur_gain = mic_gain if fixed_gain else 1.0

    # Ambient noise calibration state (when vad_rms <= 0)
    auto_vad = (vad_rms <= 0.0)
    calib_rms = []
    noise_rms = 40.0
    start_thresh = vad_rms if not auto_vad else 120.0
    stop_thresh = (vad_rms * 0.65) if not auto_vad else 75.0

    in_speech = False
    speech_chunks = 0
    silent_chunks = 0
    last_disp = ""

    if auto_vad:
        sys.stdout.write("Calibrating ambient mic level (0.5s)...")
        sys.stdout.flush()

    try:
        for pcm in open_mic_stream(chunk_samples, backend=backend, device=device):
            x = pcm.astype(np.float32)
            x -= float(np.mean(x))  # Remove ADC DC offset
            rms = float(np.sqrt(np.mean(x * x)))

            # Startup 0.5s (8 chunks) ambient calibration
            if auto_vad and len(calib_rms) < 8:
                calib_rms.append(rms)
                pre_roll.append(x)
                if len(calib_rms) == 8:
                    noise_rms = max(15.0, float(np.median(calib_rms)))
                    start_thresh = max(40.0, noise_rms * 2.8)
                    stop_thresh = max(25.0, noise_rms * 1.7)
                    sys.stdout.write(
                        f"\r\x1b[2KReady (noise_rms={noise_rms:.1f}, start>{start_thresh:.1f}, stop<{stop_thresh:.1f}). Speak anytime, Ctrl+C to quit.\n"
                    )
                    sys.stdout.flush()
                continue

            if not in_speech:
                pre_roll.append(x)
                if auto_vad and rms < start_thresh:
                    noise_rms = 0.94 * noise_rms + 0.06 * max(10.0, rms)
                    start_thresh = max(40.0, noise_rms * 2.8)
                    stop_thresh = max(25.0, noise_rms * 1.7)

                if rms >= start_thresh:
                    in_speech = True
                    speech_chunks = 1
                    silent_chunks = 0
                    if not fixed_gain:
                        desired = float(np.clip(target_speech_rms / max(rms, 10.0), 0.5, 40.0))
                        peak_pr = max(float(np.max(np.abs(c))) for c in pre_roll)
                        cur_gain = min(desired, 30000.0 / max(peak_pr, 1.0))

                    t0 = time.perf_counter()
                    p1, p2 = "", ""
                    for pr_x in pre_roll:
                        scaled = np.clip(pr_x * cur_gain, -32768.0, 32767.0)
                        p1_c, p2_c = rec.accept_audio(scaled, spoken_punct=spoken_punct, run_pass2=live_pass2)
                        if p1_c is not None:
                            p1, p2 = p1_c, p2_c
                    pre_roll.clear()
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    dbg = f"[rms={rms:5.0f} thr={start_thresh:4.0f} g={cur_gain:4.1f}x {dt_ms:4.1f}ms] " if debug else ""
                    disp = f"{dbg}[P1] {p1}" + (f" | [P2] {p2}" if (live_pass2 and p2) else "")
                    sys.stdout.write(f"\r\x1b[2K{disp}")
                    sys.stdout.flush()
                    last_disp = disp
                elif debug:
                    sys.stdout.write(f"\r\x1b[2K[IDLE rms={rms:5.0f} noise={noise_rms:4.0f} thr={start_thresh:4.0f}]")
                    sys.stdout.flush()
                continue

            # Active speech processing
            if rms >= stop_thresh:
                silent_chunks = 0
                speech_chunks += 1
                if not fixed_gain and rms >= start_thresh:
                    desired = float(np.clip(target_speech_rms / max(rms, 10.0), 0.5, 40.0))
                    cur_gain = 0.85 * cur_gain + 0.15 * desired
            else:
                silent_chunks += 1

            peak = float(np.max(np.abs(x)))
            safe_gain = min(cur_gain, 30000.0 / max(peak, 1.0))
            scaled = np.clip(x * safe_gain, -32768.0, 32767.0)

            t0 = time.perf_counter()
            p1, p2 = rec.accept_audio(scaled, spoken_punct=spoken_punct, run_pass2=live_pass2)
            dt_ms = (time.perf_counter() - t0) * 1000.0

            if p1 is not None or debug:
                dbg = f"[rms={rms:5.0f} sil={silent_chunks:2d}/{silence_chunks_needed} g={safe_gain:4.1f}x {dt_ms:4.1f}ms] " if debug else ""
                txt_p1 = p1 if p1 is not None else ""
                disp = f"{dbg}[P1] {txt_p1}" + (f" | [P2] {p2}" if (live_pass2 and p2) else "")
                if disp != last_disp or debug:
                    sys.stdout.write(f"\r\x1b[2K{disp}")
                    sys.stdout.flush()
                    last_disp = disp

            if silent_chunks >= silence_chunks_needed:
                sys.stdout.write("\r\x1b[2K")
                if speech_chunks >= min_speech_chunks:
                    t_f0 = time.perf_counter()
                    res = rec.flush(spoken_punct=spoken_punct)
                    dt_f = (time.perf_counter() - t_f0) * 1000.0
                    if res["final"]:
                        suffix = f"  ({dt_f:.0f}ms)" if debug else ""
                        print(f"[FINAL] {res['final']}{suffix}")
                rec.reset()
                in_speech = False
                speech_chunks = 0
                silent_chunks = 0
                last_disp = ""
    except KeyboardInterrupt:
        if in_speech and speech_chunks >= min_speech_chunks:
            res = rec.flush(spoken_punct=spoken_punct)
            sys.stdout.write("\r\x1b[2K")
            if res["final"]:
                print(f"[FINAL] {res['final']}")
        print("\nStopped.")


def main():
    ap = argparse.ArgumentParser(description="SODA en_us (conch cnch24d3) Streaming ASR Pipeline")
    ap.add_argument("model_dir", help="Path to endtoendmodel/ directory")
    ap.add_argument("--wav", help="16kHz mono s16le WAV file")
    ap.add_argument("--mic", action="store_true", help="Live microphone streaming")
    ap.add_argument("--mic-backend", default="auto", choices=("auto", "sounddevice", "parec", "arecord"))
    ap.add_argument("--mic-device", default=None, help="Optional mic device name/index")
    ap.add_argument("--mic-gain", type=float, default=0.0, help="Fixed mic multiplier (0 = auto speech AGC)")
    ap.add_argument("--mic-live-p2", action="store_true", help="Run Pass-2 live during speech (higher CPU)")
    ap.add_argument("--mic-debug", action="store_true", help="Show live RMS/threshold/gain/latency stats")
    ap.add_argument("--stream-sim", action="store_true", help="Feed --wav in real-time chunks and show partials")
    ap.add_argument("--chunk-ms", type=int, default=60, help="Chunk size in ms for --stream-sim (default: 60)")
    ap.add_argument("--chunk-t", type=int, default=1, choices=(1, 2, 4, 8), help="Encoder chunk T (default: 1)")
    ap.add_argument("--domain", type=int, default=2, help="Domain ID (1=VOICE_SEARCH, 2=HOTQUERY/IME, 3=TELEPHONY, 4=CAPTION)")
    ap.add_argument("--prior-w", type=float, default=0.26, help="Pass-2 HAT prior weight (default: 0.26)")
    ap.add_argument("--no-rescore", action="store_true", help="Disable acoustic/LM rescoring")
    ap.add_argument("--spoken-punct", action="store_true", help="Convert {period}/{comma}/... macros")
    ap.add_argument("--vad-rms", type=float, default=0.0, help="Mic speech RMS threshold (0 = auto-calibrate)")
    ap.add_argument("--silence-ms", type=int, default=750, help="Mic endpoint silence ms (default: 750)")
    ap.add_argument("--threads", type=int, default=1, help="Encoder TFLite threads (default: 1)")
    args = ap.parse_args()

    if not args.wav and not args.mic:
        ap.error("Specify --wav <file.wav> or --mic")

    rec = SodaStreamRecognizer(
        args.model_dir,
        domain_id=args.domain,
        chunk_T=args.chunk_t,
        prior_w_pass2=args.prior_w,
        use_rescore=(not args.no_rescore),
        num_threads=args.threads,
    )

    if args.wav:
        run_wav(rec, args.wav, stream_sim=args.stream_sim, chunk_ms=args.chunk_ms, spoken_punct=args.spoken_punct)
    if args.mic:
        run_mic(
            rec,
            silence_ms=args.silence_ms,
            vad_rms=args.vad_rms,
            mic_gain=args.mic_gain,
            backend=args.mic_backend,
            device=args.mic_device,
            live_pass2=args.mic_live_p2,
            spoken_punct=args.spoken_punct,
            debug=args.mic_debug,
        )


if __name__ == "__main__":
    main()
