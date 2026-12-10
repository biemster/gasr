#!/usr/bin/env python3
"""
soda_asr.py — Complete Python reference pipeline for SODA en_us (conch cnch24d3).

Supports:
  - Core ASR Modes: continuous, short (VOICE_CLEANER), natcon (VOICE_CLEANER + joint_aux)
  - Streaming DSP: 16kHz s16le -> 0.97 preemph -> periodic Hann -> 512 FFT -> |X| -> 128-mel -> CMVN
  - Pass-1 Causal Conformer + HAT Beam Search + Pass-2 Cascaded Conformer (15-frame lookahead) + Rescorers
  - Extra Subsystems:
      --langid       : Speech-gated streaming Language ID (ONDEVICE_langid.tflite, un-delegated state probe)
      --enhancer     : Mel-domain Conformer speech denoiser (VOICE_CLEANER)
      --enroll / --voice-match : Speaker enrollment & verification (SODA_speakerid.tflite)
      --diarize      : Multi-speaker clustering (DIARIZATION_speakerid.tflite)
      --scd          : Character RNN-T Speaker Turn Detector (SODA_SPEAKER_TURN.scd.*)
      --ep           : Neural Unified Endpointer (SODA_LARGE_DICTATION_EP_UNIFIED_FRONTEND)
      --magic-mic    : Magic Mic multimodal EOS predictor (SODA_V2_*.int8.tflite)
      --mic          : Low-CPU real-time microphone mode (auto-calibrated VAD + peak-safe AGC)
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
# Helpers: TFLite Loader (supports XOR-0x1a & delegate disable) & Protobuf
# ---------------------------------------------------------------------------
def load_interpreter(model_path=None, model_bytes=None, num_threads=1, disable_xnnpack=False):
    for mod_name in ("ai_edge_litert.interpreter", "tflite_runtime.interpreter", "tensorflow.lite"):
        try:
            parts = mod_name.split(".")
            mod = __import__(mod_name, fromlist=[parts[-1]])
            extra_kw = {}
            if disable_xnnpack and hasattr(mod, "OpResolverType"):
                extra_kw["experimental_op_resolver_type"] = mod.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES

            if model_bytes is not None:
                try:
                    return mod.Interpreter(model_content=model_bytes, num_threads=num_threads, **extra_kw)
                except TypeError:
                    try:
                        return mod.Interpreter(model_content=model_bytes, **extra_kw)
                    except Exception:
                        pass
                except Exception:
                    pass
                with tempfile.NamedTemporaryFile(suffix=".tflite", delete=False) as tf:
                    tf.write(model_bytes)
                    tmp = tf.name
                try:
                    try:
                        return mod.Interpreter(model_path=tmp, num_threads=num_threads, **extra_kw)
                    except TypeError:
                        return mod.Interpreter(model_path=tmp, **extra_kw)
                finally:
                    try:
                        os.unlink(tmp)
                    except OSError:
                        pass

            try:
                return mod.Interpreter(model_path=model_path, num_threads=num_threads, **extra_kw)
            except TypeError:
                return mod.Interpreter(model_path=model_path, **extra_kw)
        except Exception:
            continue
    raise RuntimeError("Install one of: ai_edge_litert, tflite_runtime, or tensorflow")


def load_xor_tflite(model_path, xor_key=0x1A, num_threads=1, disable_xnnpack=False):
    with open(model_path, "rb") as f:
        raw = np.frombuffer(f.read(), dtype=np.uint8)
    unmasked = bytes(np.bitwise_xor(raw, xor_key))
    if unmasked[4:8] != b"TFL3":
        raise ValueError(f"{model_path} did not unmask to TFL3")
    return load_interpreter(model_bytes=unmasked, num_threads=num_threads, disable_xnnpack=disable_xnnpack), unmasked


def read_varint(buf, pos):
    val, shift = 0, 0
    while True:
        b = buf[pos]; pos += 1
        val |= (b & 0x7f) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def parse_proto_flat(buf):
    pos, out = 0, []
    while pos < len(buf):
        tag, pos = read_varint(buf, pos)
        fnum, wt = tag >> 3, tag & 7
        if wt == 0:
            val, pos = read_varint(buf, pos); out.append((fnum, val))
        elif wt == 2:
            ln, pos = read_varint(buf, pos); out.append((fnum, buf[pos:pos + ln])); pos += ln
        elif wt == 1:
            out.append((fnum, buf[pos:pos + 8])); pos += 8
        elif wt == 5:
            out.append((fnum, buf[pos:pos + 4])); pos += 4
        else:
            raise ValueError(f"Unsupported wire type {wt}")
    return out


def load_mean_stddev(path):
    with open(path, "rb") as f:
        fields = parse_proto_flat(f.read())
    f1 = b"".join(v for k, v in fields if k == 1 and isinstance(v, bytes)) or b"".join(v for k, v in fields if k == 1)
    f2 = b"".join(v for k, v in fields if k == 2 and isinstance(v, bytes)) or b"".join(v for k, v in fields if k == 2)
    return np.frombuffer(f1, dtype="<f4").copy(), np.frombuffer(f2, dtype="<f4").copy()


# ---------------------------------------------------------------------------
# Automatic State Binding (Suffix .XX OR Un-Delegated DAG BFS)
# ---------------------------------------------------------------------------
def _bfs_state_positions(ops, tmap, state_ins, state_outs):
    out_by_idx = {d["index"]: pos for pos, d in enumerate(state_outs)}
    consumers = {}
    for op in ops:
        for i in op["inputs"]:
            if i >= 0:
                consumers.setdefault(int(i), []).append(op)

    def layer_tag(name):
        m = re.search(r"(conf_\d+)", name)
        return m.group(1) if m else None

    candidates = {}
    for pos_in, di in enumerate(state_ins):
        in_idx = di["index"]
        shp = tuple(map(int, di["shape"]))
        dt = np.dtype(di["dtype"]).name
        in_tag = None
        for op in consumers.get(in_idx, []):
            for o in op["outputs"]:
                lt = layer_tag(tmap[int(o)]["name"])
                if lt:
                    in_tag = lt
                    break
            if in_tag:
                break

        visited = {in_idx}
        frontier = [in_idx]
        found_pos = []
        for _ in range(12):
            nxt = []
            for tid in frontier:
                for op in consumers.get(tid, []):
                    for o in op["outputs"]:
                        o = int(o)
                        if o in visited:
                            continue
                        visited.add(o)
                        if o in out_by_idx:
                            p_out = out_by_idx[o]
                            do = state_outs[p_out]
                            if tuple(map(int, do["shape"])) == shp and np.dtype(do["dtype"]).name == dt:
                                found_pos.append(p_out)
                        else:
                            nxt.append(o)
            frontier = nxt
            if not frontier:
                break

        if in_tag:
            same_layer = [p for p in found_pos if layer_tag(state_outs[p]["name"]) == in_tag]
            if same_layer:
                found_pos = same_layer
        candidates[pos_in] = found_pos

    used = set()
    assigned = {}
    for pos_in in sorted(range(len(state_ins)), key=lambda p: len(candidates[p])):
        cands = [p for p in candidates[pos_in] if p not in used]
        if not cands:
            return None
        assigned[pos_in] = cands[0]
        used.add(cands[0])
    return [(pos_in, assigned[pos_in]) for pos_in in range(len(state_ins))]


def build_state_pairs(interp, state_ins, state_outs, model_path=None, model_bytes=None):
    # 1. Explicit .XX numeric suffix matching
    if state_ins and all(re.search(r"(\d+)$", d["name"]) and "Placeholder" not in d["name"] for d in state_ins):
        pairs = []
        for di in state_ins:
            snum = re.search(r"(\d+)$", di["name"]).group(1)
            do = next((d for d in state_outs if d["name"].endswith(f".{snum}")), None)
            if do is None:
                pairs = []
                break
            pairs.append((di, do))
        if pairs:
            return pairs

    # 2. Try BFS on runtime interpreter first (if no DELEGATE fusion)
    if hasattr(interp, "_get_ops_details"):
        ops = interp._get_ops_details()
        if not any(op["op_name"] == "DELEGATE" for op in ops):
            tmap = {t["index"]: t for t in interp.get_tensor_details()}
            pos_pairs = _bfs_state_positions(ops, tmap, state_ins, state_outs)
            if pos_pairs is not None:
                return [(state_ins[i], state_outs[j]) for i, j in pos_pairs]

    # 3. Probe an un-delegated interpreter so XNNPACK DELEGATE fusion doesn't blur K/V or sum/sq_sum
    if model_path is not None or model_bytes is not None:
        probe = load_interpreter(model_path=model_path, model_bytes=model_bytes, disable_xnnpack=True)
        probe.allocate_tensors()
        if hasattr(probe, "_get_ops_details"):
            p_in = probe.get_input_details()
            p_out = probe.get_output_details()
            off_in = len(p_in) - len(state_ins)
            off_out = len(p_out) - len(state_outs)
            tmap = {t["index"]: t for t in probe.get_tensor_details()}
            pos_pairs = _bfs_state_positions(probe._get_ops_details(), tmap, p_in[off_in:], p_out[off_out:])
            if pos_pairs is not None:
                return [(state_ins[i], state_outs[j]) for i, j in pos_pairs]

    print("WARNING: State pairing fell back to positional order.", file=sys.stderr)
    return list(zip(state_ins, state_outs))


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
# Streaming Audio Frontend (Single FFT/128-Mel Pass Shared Across Models)
# ---------------------------------------------------------------------------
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
    """Produces raw 30ms stacked 512-dim mel frames (+ per-step RMS), CMVN 512, and 60ms 1024-dim frames."""
    FRAME_LEN = 512
    FRAME_STEP = 160
    PREEMPH = 0.97

    def __init__(self, mean_stddev_path):
        m, s = load_mean_stddev(mean_stddev_path)
        self.cmvn_mean = m[:512]
        self.cmvn_std = s[:512]
        self.win = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(self.FRAME_LEN) / self.FRAME_LEN)).astype(np.float32)
        self.fb_T = build_mel_filterbank(n_mels=128).T.copy()
        self.reset()

    def reset(self):
        self.prev_sample = None
        self.pcm_buf = np.zeros((0,), dtype=np.float32)
        self.raw_buf = np.zeros((0,), dtype=np.float32)
        self.mel_hist = np.zeros((3, 128), dtype=np.float32)
        self.mel_idx = 0
        self.norm_pair = []

    def process_raw512(self, pcm_samples):
        if len(pcm_samples) == 0:
            return np.zeros((0, 512), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        s = np.asarray(pcm_samples, dtype=np.float32)
        pre = np.empty_like(s)
        pre[0] = s[0] if self.prev_sample is None else (s[0] - self.PREEMPH * self.prev_sample)
        if len(s) > 1:
            pre[1:] = s[1:] - self.PREEMPH * s[:-1]
        self.prev_sample = float(s[-1])
        self.pcm_buf = np.concatenate([self.pcm_buf, pre])
        self.raw_buf = np.concatenate([self.raw_buf, s])

        if len(self.pcm_buf) < self.FRAME_LEN:
            return np.zeros((0, 512), dtype=np.float32), np.zeros((0,), dtype=np.float32)

        n_frames = 1 + (len(self.pcm_buf) - self.FRAME_LEN) // self.FRAME_STEP
        idx = np.arange(self.FRAME_LEN)[None, :] + np.arange(n_frames)[:, None] * self.FRAME_STEP
        frames = self.pcm_buf[idx]
        frm_rms = np.sqrt(np.mean(self.raw_buf[idx] ** 2, axis=1))
        self.pcm_buf = self.pcm_buf[n_frames * self.FRAME_STEP:]
        self.raw_buf = self.raw_buf[n_frames * self.FRAME_STEP:]

        mag = np.abs(np.fft.rfft(frames * self.win[None, :], n=self.FRAME_LEN, axis=1)).astype(np.float32)
        mels = np.log(mag @ self.fb_T + 1.0).astype(np.float32)

        raw_list, rms_list = [], []
        for m, r in zip(mels, frm_rms):
            if (self.mel_idx % 3) == 0:
                raw_list.append(np.concatenate([self.mel_hist[0], self.mel_hist[1], self.mel_hist[2], m]))
                rms_list.append(float(r))
            self.mel_hist[:-1] = self.mel_hist[1:]
            self.mel_hist[-1] = m
            self.mel_idx += 1

        if not raw_list:
            return np.zeros((0, 512), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        return np.stack(raw_list, axis=0), np.array(rms_list, dtype=np.float32)

    def normalize_and_stack(self, mel_512):
        if len(mel_512) == 0:
            return np.zeros((0, 512), dtype=np.float32), np.zeros((0, 1024), dtype=np.float32)
        norm = (mel_512 - self.cmvn_mean) / self.cmvn_std
        feats = []
        for v in norm:
            self.norm_pair.append(v)
            if len(self.norm_pair) == 2:
                feats.append(np.concatenate(self.norm_pair))
                self.norm_pair.clear()
        f1024 = np.stack(feats, axis=0) if feats else np.zeros((0, 1024), dtype=np.float32)
        return norm.astype(np.float32), f1024

    def flush_1024(self):
        if len(self.norm_pair) == 1:
            feat = np.concatenate([self.norm_pair[0], np.zeros((512,), dtype=np.float32)])
            self.norm_pair.clear()
            return feat[None, :]
        return np.zeros((0, 1024), dtype=np.float32)


# ---------------------------------------------------------------------------
# Voice Cleaner Enhancer (enhancer/VOICE_CLEANER_20230925_VOICE_CLEANER.tflite)
# ---------------------------------------------------------------------------
class VoiceCleaner:
    def __init__(self, model_path):
        self.interp = load_interpreter(model_path, num_threads=1)
        self.interp.allocate_tensors()
        ein, eout = self.interp.get_input_details(), self.interp.get_output_details()
        self.in_main = ein[0]
        self.out_main = eout[0]
        self.state_pairs = build_state_pairs(self.interp, ein[1:], eout[1:], model_path=model_path)
        self.reset()

    def reset(self):
        self.states = [np.zeros(di["shape"], dtype=di["dtype"]) for di, _ in self.state_pairs]
        self.prev_raw = np.zeros((512,), dtype=np.float32)
        self.pending = []

    def process(self, raw_512, spk_emb=None):
        if len(raw_512) == 0:
            return np.zeros((0, 512), dtype=np.float32)
        emb = np.zeros((256,), dtype=np.float32) if spk_emb is None else spk_emb
        self.pending.extend(list(raw_512))
        outs = []
        while len(self.pending) >= 2:
            f0 = self.pending.pop(0)
            f1 = self.pending.pop(0)
            blk = np.zeros((1, 2, 1280), dtype=np.float32)
            blk[0, 0, :512], blk[0, 0, 512:1024], blk[0, 0, 1024:] = f0, self.prev_raw, emb
            blk[0, 1, :512], blk[0, 1, 512:1024], blk[0, 1, 1024:] = f1, f0, emb
            self.prev_raw = f1
            self.interp.set_tensor(self.in_main["index"], blk)
            for (di, _), st in zip(self.state_pairs, self.states):
                self.interp.set_tensor(di["index"], st)
            self.interp.invoke()
            outs.append(self.interp.get_tensor(self.out_main["index"])[0].copy())
            self.states = [self.interp.get_tensor(do["index"]).copy() for _, do in self.state_pairs]
        return np.concatenate(outs, axis=0) if outs else np.zeros((0, 512), dtype=np.float32)

    def flush(self, spk_emb=None):
        if not self.pending:
            return np.zeros((0, 512), dtype=np.float32)
        n = len(self.pending)
        while len(self.pending) < 2:
            self.pending.append(np.zeros((512,), dtype=np.float32))
        return self.process(np.stack(self.pending[:2]), spk_emb=spk_emb)[:n]


# ---------------------------------------------------------------------------
# Stateful Encoders (Pass-1 Causal, Pass-2 Cascaded, SCD Encoder)
# ---------------------------------------------------------------------------
class StatefulEncoder:
    def __init__(self, model_path, domain_id=None, chunk_T=1, num_threads=1):
        self.interp = load_interpreter(model_path, num_threads=num_threads)
        self.chunk_T = chunk_T
        self.domain_id = domain_id

        ein0 = self.interp.get_input_details()
        if chunk_T != 1 and len(ein0[0]["shape"]) == 3:
            self.interp.resize_tensor_input(ein0[0]["index"], [1, chunk_T, int(ein0[0]["shape"][-1])])
        self.interp.allocate_tensors()

        self.ein = self.interp.get_input_details()
        self.eout = self.interp.get_output_details()
        self.in_main = self.ein[0]
        self.in_domain = next((d for d in self.ein if d["name"] == "domain_id"), None)
        self.out_main = self.eout[0]

        st_in = [d for d in self.ein[1:] if d is not self.in_domain]
        st_out = self.eout[1:]
        self.state_pairs = build_state_pairs(self.interp, st_in, st_out, model_path=model_path)
        self.reset()

    def reset(self):
        self.states = [np.zeros(di["shape"], dtype=di["dtype"]) for di, _ in self.state_pairs]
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
        is_3d = (len(self.in_main["shape"]) == 3)
        for t in range(0, len(x), self.chunk_T):
            inp = x[t:t + self.chunk_T]
            self.interp.set_tensor(self.in_main["index"], inp[None, :, :] if is_3d else inp)
            if self.in_domain is not None:
                self.interp.set_tensor(self.in_domain["index"], dom_arr)
            for (di, _), st in zip(self.state_pairs, self.states):
                self.interp.set_tensor(di["index"], st)
            self.interp.invoke()
            out_v = self.interp.get_tensor(self.out_main["index"])
            outs.append((out_v[0] if is_3d else out_v).copy())
            self.states = [self.interp.get_tensor(do["index"]).copy() for _, do in self.state_pairs]
        return np.concatenate(outs, axis=0)


# ---------------------------------------------------------------------------
# Streaming HAT RNN-T Beam Search Decoder + Optional JointAux
# ---------------------------------------------------------------------------
class HatBeamDecoder:
    def __init__(self, decoder_path, joint_post_path, joint_prior_path=None,
                 joint_aux_path=None, beam_size=4, beam_width=5.0, max_sym=6, prior_weight=0.0):
        self.beam_size = beam_size
        self.beam_width = beam_width
        self.max_sym = max_sym
        self.prior_weight = prior_weight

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

        self.aux = None
        if joint_aux_path and os.path.exists(joint_aux_path):
            self.aux = load_interpreter(joint_aux_path, num_threads=1)
            self.aux.allocate_tensors()
            ain = self.aux.get_input_details()
            self.a_enc = next(d for d in ain if int(d["shape"][-1]) == 384)
            self.a_dec = next(d for d in ain if int(d["shape"][-1]) == 320)
            self.a_out = self.aux.get_output_details()[0]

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
        self.last_aux = None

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

        if self.aux is not None and len(enc_frames) > 0:
            _, (_, ct, pt) = max(self.hyps.items(), key=lambda kv: kv[1][0])
            dv, _ = self._get_pred(ct, pt)
            self.aux.set_tensor(self.a_enc["index"], enc_frames[-1][None, :])
            self.aux.set_tensor(self.a_dec["index"], dv[None, :])
            self.aux.invoke()
            self.last_aux = self.aux.get_tensor(self.a_out["index"])[0].copy()

    def nbest(self):
        return [(list(seq), float(sc)) for seq, (sc, _, _) in sorted(self.hyps.items(), key=lambda kv: -kv[1][0])]

    def best_tokens(self):
        seq, _ = max(self.hyps.items(), key=lambda kv: kv[1][0])
        return list(seq)


# ---------------------------------------------------------------------------
# Rescorers (Acoustic Confidence + Text LM)
# ---------------------------------------------------------------------------
class Rescorer:
    def __init__(self, e2e_dir):
        ac_path = os.path.join(e2e_dir, "large-rank_candidates_acoustic.tflite")
        lm_path = os.path.join(e2e_dir, "large-rank_candidates.tflite")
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
        log_conf = np.log(np.maximum(conf, 1e-6)) * (~c_pad[0])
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

        lin, lout = self.lm_interp.get_input_details(), self.lm_interp.get_output_details()
        for d in lin:
            self.lm_interp.set_tensor(d["index"], pad if np.dtype(d["dtype"]) == np.bool_ else lbl)
        self.lm_interp.invoke()
        f_out = next(self.lm_interp.get_tensor(d["index"]) for d in lout if np.dtype(d["dtype"]) == np.float32)
        return [float(f_out[i].sum()) for i in range(K_eval)] + [0.0] * (K - K_eval)


# ---------------------------------------------------------------------------
# Extra Subsystems: LangID (Speech-Gated + Exact Probe), Speaker, SCD, EP, MagicMic
# ---------------------------------------------------------------------------
class LangIdDetector:
    def __init__(self, root_dir):
        model_p = os.path.join(root_dir, "langid/ONDEVICE_langid.tflite")
        self.interp = load_interpreter(model_p, num_threads=1)
        self.interp.allocate_tensors()
        lin, lout = self.interp.get_input_details(), self.interp.get_output_details()
        self.in_main = lin[0]
        self.out_main = lout[0]
        self.state_pairs = build_state_pairs(self.interp, lin[1:], lout[1:], model_path=model_p)

        self.lang_map = {}
        params_p = os.path.join(root_dir, "langid/application_params_langid_stream_multiclass_ONDEVICE")
        if os.path.exists(params_p):
            with open(params_p, "rb") as f:
                for fn, raw in parse_proto_flat(f.read()):
                    if fn == 2 and isinstance(raw, bytes):
                        sub = dict(parse_proto_flat(raw))
                        self.lang_map[int(sub[2])] = sub[1].decode("utf-8", errors="replace")
        self.reset()

    def reset(self):
        self.states = [np.zeros(di["shape"], dtype=di["dtype"]) for di, _ in self.state_pairs]
        self.pending = []
        self.probs = None
        self.peak_rms = 0.0

    def step(self, raw_512, frm_rms=None, speech_gate=None):
        if len(raw_512) == 0:
            return
        if speech_gate is False:
            return
        if speech_gate is None and frm_rms is not None:
            cur_max = float(np.max(frm_rms))
            if cur_max > self.peak_rms:
                self.peak_rms = cur_max
            thresh = max(60.0, 0.08 * self.peak_rms)
            raw_512 = raw_512[frm_rms > thresh]
            if len(raw_512) == 0:
                return

        self.pending.extend(list(raw_512))
        while len(self.pending) >= 2:
            blk = np.stack([self.pending.pop(0), self.pending.pop(0)], axis=0)
            self.interp.set_tensor(self.in_main["index"], blk)
            for (di, _), st in zip(self.state_pairs, self.states):
                self.interp.set_tensor(di["index"], st)
            self.interp.invoke()
            self.probs = self.interp.get_tensor(self.out_main["index"])[0].copy()
            self.states = [self.interp.get_tensor(do["index"]).copy() for _, do in self.state_pairs]

    def flush(self):
        if len(self.pending) == 1:
            self.step(np.stack([self.pending[0], self.pending[0]], axis=0), speech_gate=True)
            self.pending.clear()

    def topk(self, k=3):
        if self.probs is None:
            return []
        idxs = np.argsort(self.probs)[-k:][::-1]
        return [(self.lang_map.get(int(i), f"id{int(i)}"), float(self.probs[i])) for i in idxs]


class SpeakerSystem:
    def __init__(self, root_dir, use_voicematch=False, use_diarize=False, db_path="speakers.npz"):
        self.db_path = db_path
        self.profiles = {}
        if os.path.exists(db_path):
            data = np.load(db_path)
            self.profiles = {k: data[k].astype(np.float32) for k in data.files}

        self.vm_interp = None
        if use_voicematch:
            vm_p = os.path.join(root_dir, "voice_match/SODA_speakerid.tflite")
            self.vm_interp = load_interpreter(vm_p, num_threads=1)
            self.vm_interp.allocate_tensors()
            vin, vout = self.vm_interp.get_input_details(), self.vm_interp.get_output_details()
            self.vm_in, self.vm_out = vin[0], vout[0]
            self.vm_pairs = build_state_pairs(self.vm_interp, vin[1:], vout[1:], model_path=vm_p)

        self.diar_interp = None
        if use_diarize:
            dp = os.path.join(root_dir, "voice_match/DIARIZATION_speakerid.tflite")
            self.diar_interp = load_interpreter(dp, num_threads=1)
            self.diar_interp.allocate_tensors()
            din, dout = self.diar_interp.get_input_details(), self.diar_interp.get_output_details()
            self.diar_in, self.diar_out = din[0], dout[0]
            self.diar_pairs = build_state_pairs(self.diar_interp, din[1:], dout[1:], model_path=dp)

        self.diar_clusters = []
        self.reset()

    def reset(self):
        if self.vm_interp is not None:
            self.vm_states = [np.zeros(di["shape"], dtype=di["dtype"]) for di, _ in self.vm_pairs]
        self.vm_emb = None
        if self.diar_interp is not None:
            self.diar_states = [np.zeros(di["shape"], dtype=di["dtype"]) for di, _ in self.diar_pairs]
        self.diar_pending = []
        self.diar_emb = None
        self.diar_seg_embs = []
        self.diar_frames_in_win = 0

    def step(self, raw_512):
        if len(raw_512) == 0:
            return
        if self.vm_interp is not None:
            for row in raw_512:
                self.vm_interp.set_tensor(self.vm_in["index"], row[None, :])
                for (di, _), st in zip(self.vm_pairs, self.vm_states):
                    self.vm_interp.set_tensor(di["index"], st)
                self.vm_interp.invoke()
                self.vm_emb = self.vm_interp.get_tensor(self.vm_out["index"])[0].copy()
                self.vm_states = [self.vm_interp.get_tensor(do["index"]).copy() for _, do in self.vm_pairs]

        if self.diar_interp is not None:
            self.diar_pending.extend(list(raw_512))
            while len(self.diar_pending) >= 2:
                blk = np.stack([self.diar_pending.pop(0), self.diar_pending.pop(0)], axis=0)
                self.diar_interp.set_tensor(self.diar_in["index"], blk)
                for (di, _), st in zip(self.diar_pairs, self.diar_states):
                    self.diar_interp.set_tensor(di["index"], st)
                self.diar_interp.invoke()
                self.diar_emb = self.diar_interp.get_tensor(self.diar_out["index"])[0].copy()
                self.diar_states = [self.diar_interp.get_tensor(do["index"]).copy() for _, do in self.diar_pairs]
                self.diar_frames_in_win += 2
                if self.diar_frames_in_win >= 40:
                    self.diar_seg_embs.append(self.diar_emb.copy())
                    self.diar_frames_in_win = 0

    def match_profile(self, emb=None, thresh=0.50):
        vec = self.vm_emb if emb is None else emb
        if vec is None or not self.profiles:
            return None, 0.0
        best_name, best_cos = None, -1.0
        for name, pvec in self.profiles.items():
            c = float(np.dot(vec, pvec))
            if c > best_cos:
                best_name, best_cos = name, c
        return (best_name if best_cos >= thresh else None), best_cos

    def enroll(self, name):
        if self.vm_emb is None:
            raise RuntimeError("No audio frames processed for enrollment.")
        emb = self.vm_emb / max(float(np.linalg.norm(self.vm_emb)), 1e-12)
        self.profiles[name] = emb.astype(np.float32)
        np.savez(self.db_path, **self.profiles)
        return emb

    def assign_diar_speaker(self, cluster_thresh=0.55):
        if self.diar_emb is None:
            return []
        snaps = self.diar_seg_embs if self.diar_seg_embs else [self.diar_emb]
        labels = []
        for emb in snaps:
            if self.profiles:
                m_name, m_cos = self.match_profile(emb, thresh=0.50)
                if m_name:
                    labels.append((m_name, m_cos))
                    continue
            best_i, best_cos = -1, -1.0
            for i, (_, cvec, _) in enumerate(self.diar_clusters):
                c = float(np.dot(emb, cvec))
                if c > best_cos:
                    best_i, best_cos = i, c
            if best_i >= 0 and best_cos >= cluster_thresh:
                nm, cvec, cnt = self.diar_clusters[best_i]
                new_vec = (cvec * cnt + emb) / (cnt + 1)
                new_vec /= max(float(np.linalg.norm(new_vec)), 1e-12)
                self.diar_clusters[best_i] = (nm, new_vec.astype(np.float32), cnt + 1)
                labels.append((nm, best_cos))
            else:
                nm = f"Speaker {len(self.diar_clusters) + 1}"
                self.diar_clusters.append((nm, emb.copy(), 1))
                labels.append((nm, 1.0))
        dedup = []
        for nm, sc in labels:
            if not dedup or dedup[-1][0] != nm:
                dedup.append((nm, sc))
        return dedup


class SpeakerTurnDetector:
    def __init__(self, root_dir):
        ddir = os.path.join(root_dir, "diarization")
        m, s = load_mean_stddev(os.path.join(ddir, "SODA_SPEAKER_TURN.scd.mean_stddev"))
        self.mean, self.std = m[:512], s[:512]
        self.enc = StatefulEncoder(os.path.join(ddir, "SODA_SPEAKER_TURN.scd.encoder"), chunk_T=3, num_threads=1)
        self.dec = load_interpreter(os.path.join(ddir, "SODA_SPEAKER_TURN.scd.decoder"), num_threads=1)
        self.jnt = load_interpreter(os.path.join(ddir, "SODA_SPEAKER_TURN.scd.joint_model"), num_threads=1)
        self.dec.allocate_tensors(); self.jnt.allocate_tensors()

        self.din, self.dout = self.dec.get_input_details(), self.dec.get_output_details()
        self.jin, self.jout = self.jnt.get_input_details(), self.jnt.get_output_details()
        self.j_enc = next(d for d in self.jin if int(d["shape"][-1]) == 256)
        self.j_dec = next(d for d in self.jin if int(d["shape"][-1]) == 128)

        with open(os.path.join(ddir, "SODA_SPEAKER_TURN.scd.syms"), "r", encoding="utf-8") as f:
            self.syms = {int(v): k for line in f if line.strip() for k, v in [line.strip().split("\t")]}
        self.reset()

    def reset(self):
        self.enc.reset()
        self.hyps = {(): (0.0, 1, np.zeros((128,), dtype=np.float32), np.zeros((128,), dtype=np.float32))}

    def step(self, raw_512):
        if len(raw_512) == 0:
            return
        ef_seq = self.enc.step((raw_512 - self.mean) / self.std)
        self._decode(ef_seq)

    def flush(self):
        self._decode(self.enc.flush())
        best_seq = max(self.hyps.items(), key=lambda kv: kv[1][0])[0]
        return "".join(best_seq).replace("<space>", " ").strip()

    def _decode(self, ef_seq):
        for ef in ef_seq:
            A = dict(self.hyps)
            B = {}
            best_b = -1e30
            for _ in range(4):
                if not A:
                    break
                items = sorted(A.items(), key=lambda kv: -kv[1][0])[:4]
                nA = len(items)
                toks = np.zeros((4,), dtype=np.int32)
                h1 = np.zeros((4, 128), dtype=np.float32)
                h2 = np.zeros((4, 128), dtype=np.float32)
                for i, (_, (_, tk, c, h)) in enumerate(items):
                    toks[i], h1[i], h2[i] = tk, c, h

                self.dec.set_tensor(self.din[0]["index"], toks)
                self.dec.set_tensor(self.din[1]["index"], h1)
                self.dec.set_tensor(self.din[2]["index"], h2)
                self.dec.invoke()
                nc = self.dec.get_tensor(self.dout[1]["index"]).copy()
                nh = self.dec.get_tensor(self.dout[2]["index"]).copy()

                self.jnt.set_tensor(self.j_enc["index"], ef[None, None, :])
                self.jnt.set_tensor(self.j_dec["index"], nh[:, None, :])
                self.jnt.invoke()
                logits = self.jnt.get_tensor(self.jout[0]["index"])

                best_a = items[0][1][0]
                cutoff = max(best_a, best_b) - 5.0
                next_A = {}
                for i, (seq, (sc, tk, c, h)) in enumerate(items):
                    if sc < cutoff:
                        break
                    lg = logits[i] - np.max(logits[i])
                    lp = lg - np.log(np.sum(np.exp(lg)))
                    bsc = sc + float(lp[0])
                    if bsc > best_b:
                        best_b = bsc
                    if seq not in B or bsc > B[seq][0]:
                        B[seq] = (bsc, tk, c, h)
                    nb_cut = max(best_a, best_b) - 5.0
                    for k in np.argpartition(lp[1:], -4)[-4:] + 1:
                        k = int(k)
                        nsc = sc + float(lp[k])
                        if nsc < nb_cut:
                            continue
                        nseq = seq + (self.syms.get(k, f"<{k}>"),)
                        if nseq not in next_A or nsc > next_A[nseq][0]:
                            next_A[nseq] = (nsc, k, nc[i].copy(), nh[i].copy())
                A = next_A
            if B:
                self.hyps = dict(sorted(B.items(), key=lambda kv: -kv[1][0])[:4])


class UnifiedEndpointer:
    def __init__(self, root_dir):
        ep_p = os.path.join(root_dir, "acousticmodel/SODA_LARGE_DICTATION_EP_UNIFIED_FRONTEND.endpointer_portable_lstm_model")
        self.interp, unmasked = load_xor_tflite(ep_p, num_threads=1)
        self.interp.allocate_tensors()
        iin, iout = self.interp.get_input_details(), self.interp.get_output_details()
        self.in_main = iin[0]
        self.out_main = iout[0]
        self.state_pairs = build_state_pairs(self.interp, iin[1:], iout[1:], model_bytes=unmasked)
        self.reset()

    def reset(self):
        self.states = [np.zeros(di["shape"], dtype=di["dtype"]) for di, _ in self.state_pairs]
        self.probs = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    def step(self, norm_512):
        zeros16 = np.zeros((16,), dtype=np.float32)
        for row in norm_512:
            self.interp.set_tensor(self.in_main["index"], np.concatenate([row, zeros16])[None, :])
            for (di, _), st in zip(self.state_pairs, self.states):
                self.interp.set_tensor(di["index"], st)
            self.interp.invoke()
            self.probs = np.exp(self.interp.get_tensor(self.out_main["index"])[0]).astype(np.float32)
            self.states = [self.interp.get_tensor(do["index"]).copy() for _, do in self.state_pairs]
        return self.probs


class MagicMicPredictor:
    FRAME_LEN = 400
    FRAME_STEP = 160

    def __init__(self, root_dir):
        mdir = os.path.join(root_dir, "magic_mic")
        self.ac, _ = load_xor_tflite(os.path.join(mdir, "SODA_V2_acoustic_model.int8.tflite"), num_threads=1)
        self.mm, _ = load_xor_tflite(os.path.join(mdir, "SODA_V2_model.int8.tflite"), num_threads=1)
        self.ac.allocate_tensors(); self.mm.allocate_tensors()

        self.ac_in, self.ac_out = self.ac.get_input_details()[0], self.ac.get_output_details()[0]
        self.mm_in_ac = next(d for d in self.mm.get_input_details() if "acoustic" in d["name"])
        self.mm_in_tok = next(d for d in self.mm.get_input_details() if "semantic" in d["name"])
        self.mm_out_ac = next(d for d in self.mm.get_output_details() if "acoustic" in d["name"])
        self.mm_out_comb = next(d for d in self.mm.get_output_details() if d["name"] == "prediction")

        m, s = load_mean_stddev(os.path.join(mdir, "SODA_V2_acoustic_meanstddev_vector"))
        self.mean, self.std = m[:40], s[:40]
        self.win = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(self.FRAME_LEN) / self.FRAME_LEN)).astype(np.float32)
        self.fb_T = build_mel_filterbank(n_fft=512, n_mels=40, f_min=125.0, f_max=7500.0).T.copy()

        self.word_to_id = {}
        with open(os.path.join(mdir, "SODA_V2_vocabulary.syms"), "rb") as f:
            vd = f.read()
        if struct.unpack_from("<i", vd, 0)[0] == 2125658996:
            off = 8 + struct.unpack_from("<i", vd, 4)[0]
            _, nsyms = struct.unpack_from("<qq", vd, off); off += 16
            for _ in range(nsyms):
                sl = struct.unpack_from("<i", vd, off)[0]; off += 4
                sym = vd[off:off + sl].decode("utf-8", errors="replace"); off += sl
                key = struct.unpack_from("<q", vd, off)[0]; off += 8
                self.word_to_id[sym] = int(key)
        self.reset()

    def reset(self):
        self.prev_sample = None
        self.pcm_buf = np.zeros((0,), dtype=np.float32)
        self.ac_state = np.zeros((1, 64), dtype=np.float32)
        if hasattr(self.ac, "reset_all_variables"): self.ac.reset_all_variables()
        if hasattr(self.mm, "reset_all_variables"): self.mm.reset_all_variables()

    def process_audio(self, pcm_samples):
        if len(pcm_samples) == 0:
            return
        s = np.asarray(pcm_samples, dtype=np.float32)
        pre = np.empty_like(s)
        pre[0] = s[0] if self.prev_sample is None else (s[0] - 0.97 * self.prev_sample)
        if len(s) > 1: pre[1:] = s[1:] - 0.97 * s[:-1]
        self.prev_sample = float(s[-1])
        self.pcm_buf = np.concatenate([self.pcm_buf, pre])
        if len(self.pcm_buf) < self.FRAME_LEN:
            return
        n_frames = 1 + (len(self.pcm_buf) - self.FRAME_LEN) // self.FRAME_STEP
        idx = np.arange(self.FRAME_LEN)[None, :] + np.arange(n_frames)[:, None] * self.FRAME_STEP
        frames = self.pcm_buf[idx]
        self.pcm_buf = self.pcm_buf[n_frames * self.FRAME_STEP:]
        mag = np.abs(np.fft.rfft(frames * self.win[None, :], n=512, axis=1)).astype(np.float32)
        mels = (np.log(mag @ self.fb_T + 1.0) - self.mean) / self.std
        for row in mels:
            self.ac.set_tensor(self.ac_in["index"], row[None, :])
            self.ac.invoke()
            self.ac_state = self.ac.get_tensor(self.ac_out["index"]).copy()

    def predict(self, text):
        words = [w.strip(".,?!").lower() for w in text.split() if w.strip()]
        ids = [self.word_to_id.get(w, 0) for w in words[-10:]]
        tok_arr = np.zeros((1, 10), dtype=np.int64)
        if ids: tok_arr[0, 10 - len(ids):] = ids
        self.mm.set_tensor(self.mm_in_ac["index"], self.ac_state)
        self.mm.set_tensor(self.mm_in_tok["index"], tok_arr)
        self.mm.invoke()
        ac_p = float(self.mm.get_tensor(self.mm_out_ac["index"]).ravel()[0])
        comb_p = float(self.mm.get_tensor(self.mm_out_comb["index"]).ravel()[0])
        return ac_p, comb_p


# ---------------------------------------------------------------------------
# Unified Streaming Pipeline
# ---------------------------------------------------------------------------
class SodaStreamRecognizer:
    LOOKAHEAD_FRAMES = 15

    def __init__(self, model_path, mode="continuous", domain_id=None, chunk_T=1, prior_w_pass2=0.26,
                 use_rescore=True, use_enhancer=None, use_langid=False, use_voicematch=False,
                 use_diarize=False, use_scd=False, use_ep=False, use_magic_mic=False,
                 speaker_db="speakers.npz", num_threads=1):
        p = os.path.abspath(model_path)
        if os.path.basename(p) == "endtoendmodel":
            self.root_dir, self.e2e_dir = os.path.dirname(p), p
        else:
            self.root_dir, self.e2e_dir = p, os.path.join(p, "endtoendmodel")

        self.mode = mode
        if domain_id is None:
            domain_id = 2 if mode == "continuous" else 1
        if use_enhancer is None:
            use_enhancer = (mode in ("short", "natcon"))

        syms_file = "large_natcon.syms.compact" if mode == "natcon" else "large.syms.compact"
        cmvn_file = "large_continuous_frontend_params.mean_stddev" if mode == "continuous" else "large_short_frontend_params.mean_stddev"

        self.vocab = SodaVocab(os.path.join(self.e2e_dir, syms_file))
        self.frontend = StreamingFrontend(os.path.join(self.e2e_dir, cmvn_file))

        vc_path = os.path.join(self.root_dir, "enhancer/VOICE_CLEANER_20230925_VOICE_CLEANER.tflite")
        self.enhancer = VoiceCleaner(vc_path) if (use_enhancer and os.path.exists(vc_path)) else None

        self.enc1 = StatefulEncoder(
            os.path.join(self.e2e_dir, "large-encoder.tflite"),
            domain_id=domain_id, chunk_T=chunk_T, num_threads=num_threads
        )
        joint_aux_p = os.path.join(self.e2e_dir, "large-joint_aux.tflite") if mode == "natcon" else None
        self.dec1 = HatBeamDecoder(
            os.path.join(self.e2e_dir, "large-decoder.tflite"),
            os.path.join(self.e2e_dir, "large-joint_posterior.tflite"),
            joint_aux_path=joint_aux_p,
            beam_size=4, beam_width=5.0, max_sym=6, prior_weight=0.0
        )
        self.casc = StatefulEncoder(
            os.path.join(self.e2e_dir, "large-cascaded_encoder.tflite"),
            chunk_T=chunk_T, num_threads=num_threads
        )
        self.dec2 = HatBeamDecoder(
            os.path.join(self.e2e_dir, "large-decoder_1.tflite"),
            os.path.join(self.e2e_dir, "large-joint_posterior_1.tflite"),
            os.path.join(self.e2e_dir, "large-joint_prior_1.tflite"),
            beam_size=9, beam_width=7.0, max_sym=8, prior_weight=prior_w_pass2
        )
        self.rescorer = Rescorer(self.e2e_dir) if use_rescore else None
        self.langid = LangIdDetector(self.root_dir) if use_langid else None
        self.speakers = SpeakerSystem(self.root_dir, use_voicematch=use_voicematch, use_diarize=use_diarize, db_path=speaker_db) if (use_voicematch or use_diarize) else None
        self.scd = SpeakerTurnDetector(self.root_dir) if use_scd else None
        self.ep = UnifiedEndpointer(self.root_dir) if use_ep else None
        self.magic_mic = MagicMicPredictor(self.root_dir) if use_magic_mic else None

        self.ac_weight = 1.0
        self.lm_weight = 0.15
        self.reset()

    def reset(self):
        self.frontend.reset()
        if self.enhancer: self.enhancer.reset()
        self.enc1.reset()
        self.dec1.reset()
        self.casc.reset()
        self.dec2.reset()
        if self.langid: self.langid.reset()
        if self.speakers: self.speakers.reset()
        if self.scd: self.scd.reset()
        if self.ep: self.ep.reset()
        if self.magic_mic: self.magic_mic.reset()
        self.casc_seen = 0
        self.casc_frames = []
        self.ef1_history = []
        self.pass2_ran_live = False

    def accept_audio(self, pcm_samples, spoken_punct=False, run_pass2=True, speech_gate=None):
        raw_512, frm_rms = self.frontend.process_raw512(pcm_samples)
        if self.magic_mic is not None:
            self.magic_mic.process_audio(pcm_samples)
        if len(raw_512) == 0:
            return None, None

        if self.langid is not None:
            self.langid.step(raw_512, frm_rms=frm_rms, speech_gate=speech_gate)
        if self.speakers is not None:
            self.speakers.step(raw_512)
        if self.scd is not None:
            self.scd.step(raw_512)

        mel_for_asr = raw_512
        if self.enhancer is not None:
            spk_vec = self.speakers.vm_emb if (self.speakers and self.speakers.vm_emb is not None) else None
            mel_for_asr = self.enhancer.process(raw_512, spk_emb=spk_vec)

        norm_512, feats = self.frontend.normalize_and_stack(mel_for_asr)
        if self.ep is not None and len(norm_512) > 0:
            self.ep.step(norm_512)

        if len(feats) > 0:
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
        tail_feats = []
        if self.enhancer is not None:
            spk_vec = self.speakers.vm_emb if (self.speakers and self.speakers.vm_emb is not None) else None
            cl_rem = self.enhancer.flush(spk_emb=spk_vec)
            if len(cl_rem) > 0:
                norm_rem, f_rem = self.frontend.normalize_and_stack(cl_rem)
                if self.ep is not None and len(norm_rem) > 0:
                    self.ep.step(norm_rem)
                if len(f_rem) > 0:
                    tail_feats.append(f_rem)
        tail_feats.append(self.frontend.flush_1024())

        ef1_parts = []
        for tf in tail_feats:
            if len(tf) > 0:
                ef1_parts.append(self.enc1.step(tf))
        ef1_parts.append(self.enc1.flush())
        ef1_tail = (
            np.concatenate([x for x in ef1_parts if len(x) > 0], axis=0)
            if any(len(x) > 0 for x in ef1_parts)
            else np.zeros((0, 384), np.float32)
        )

        if len(ef1_tail) > 0:
            self.dec1.step_frames(ef1_tail)
            self.ef1_history.append(ef1_tail)
            if self.pass2_ran_live:
                self._consume_cascaded(self.casc.step(ef1_tail))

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

        out = {
            "pass1": p1_txt,
            "pass2": p2_txt,
            "final": final_txt,
            "nbest": nb2,
            "rescored": rescored_info,
        }
        if self.langid is not None:
            self.langid.flush()
            out["langid"] = self.langid.topk(3)
        if self.speakers is not None:
            if self.speakers.vm_interp is not None:
                out["voice_match"] = self.speakers.match_profile()
            if self.speakers.diar_interp is not None:
                out["diarization"] = self.speakers.assign_diar_speaker()
        if self.scd is not None:
            out["scd"] = self.scd.flush()
        if self.ep is not None:
            out["ep_probs"] = [round(float(x), 3) for x in self.ep.probs]
        if self.dec1.last_aux is not None:
            out["joint_aux"] = [round(float(x), 3) for x in self.dec1.last_aux]
        if self.magic_mic is not None:
            out["magic_mic"] = self.magic_mic.predict(final_txt)
        return out


# ---------------------------------------------------------------------------
# Printing & Runners (WAV, Enroll, Mic)
# ---------------------------------------------------------------------------
def print_extras(res):
    if "langid" in res and res["langid"]:
        fmt = ", ".join(f"{lg}:{p:.2f}" for lg, p in res["langid"])
        print(f"[LangID] {fmt}")
    if "voice_match" in res:
        nm, cos = res["voice_match"]
        print(f"[VoiceMatch] {nm or 'Unknown'} (cos={cos:.3f})")
    if "diarization" in res and res["diarization"]:
        fmt = " -> ".join(f"{nm}({sc:.2f})" for nm, sc in res["diarization"])
        print(f"[Diarize] {fmt}")
    if "scd" in res:
        print(f"[SCD   ] {res['scd']!r}")
    if "ep_probs" in res:
        p = res["ep_probs"]
        print(f"[EP    ] speech={p[0]:.3f}, init_sil={p[1]:.3f}, pause={p[2]:.3f}, eos={p[3]:.3f}")
    if "joint_aux" in res:
        print(f"[JntAux] {res['joint_aux']}")
    if "magic_mic" in res:
        ac_p, c_p = res["magic_mic"]
        print(f"[MagicM] acoustic={ac_p:.3f}, combined={c_p:.3f}")


def run_wav(rec, wav_path, stream_sim=False, chunk_ms=60, spoken_punct=False, enroll_name=None):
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
            p1, _ = rec.accept_audio(pcm[off:off + step], spoken_punct=spoken_punct, run_pass2=True)
            if p1 is not None and p1 != last_p1:
                sys.stdout.write(f"\r\x1b[2K[{(off+step)/16000:5.2f}s P1] {p1}")
                sys.stdout.flush()
                last_p1 = p1
        print()
    else:
        rec.accept_audio(pcm, spoken_punct=spoken_punct, run_pass2=True)

    if enroll_name:
        rec.speakers.enroll(enroll_name)
        print(f"[Enrolled] Saved speaker profile {enroll_name!r} to {rec.speakers.db_path}")

    res = rec.flush(spoken_punct=spoken_punct)
    dt = time.perf_counter() - t0
    print(f"[Mode  ] {rec.mode} (enhancer={'on' if rec.enhancer else 'off'})")
    print(f"[Pass-1] {res['pass1']}")
    print(f"[Pass-2] {res['pass2']}")
    print(f"[Final ] {res['final']}")
    print_extras(res)
    print(f"[Timing] audio={dur:.2f}s, elapsed={dt*1000:.1f}ms (RTF={dt/dur:.3f}, {dur/dt:.1f}x RT)")


def _read_exact(stream, nbytes):
    parts, rem = [], nbytes
    while rem > 0:
        b = stream.read(rem)
        if not b:
            return b""
        parts.append(b)
        rem -= len(b)
    return b"".join(parts)


def open_mic_stream(chunk_samples=960, backend="auto", device=None):
    if backend in ("auto", "sounddevice"):
        try:
            import sounddevice as sd
            import queue
            q = queue.Queue()
            def cb(indata, frames, time_info, status):
                q.put(indata[:, 0].copy())
            kw = dict(samplerate=16000, channels=1, dtype="int16", blocksize=chunk_samples, callback=cb)
            if device: kw["device"] = device
            with sd.InputStream(**kw):
                while True:
                    yield q.get()
            return
        except ImportError:
            if backend == "sounddevice": raise

    cmd = None
    if backend in ("auto", "parec") and shutil.which("parec"):
        cmd = ["parec", "--format=s16le", "--rate=16000", "--channels=1", "--latency-msec=60"]
        if device: cmd.extend(["-d", device])
    elif backend in ("auto", "arecord") and shutil.which("arecord"):
        cmd = ["arecord", "-q", "-t", "raw", "-f", "S16_LE", "-r", "16000", "-c", "1"]
        if device: cmd.extend(["-D", device])
    if not cmd:
        raise RuntimeError("Install 'sounddevice' or ensure 'parec'/'arecord' is in PATH.")

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        while True:
            raw = _read_exact(proc.stdout, chunk_samples * 2)
            if not raw: break
            yield np.frombuffer(raw, dtype="<i2")
    finally:
        proc.terminate()
        proc.wait()


def run_mic(rec, silence_ms=750, vad_rms=0.0, mic_gain=0.0, backend="auto",
            device=None, live_pass2=False, spoken_punct=False, debug=False, enroll_name=None):
    chunk_ms = 60
    chunk_samples = 960
    silence_chunks_needed = max(1, silence_ms // chunk_ms)
    min_speech_chunks = 3
    pre_roll = deque(maxlen=7)

    target_speech_rms = 2200.0
    fixed_gain = (mic_gain > 0.0)
    cur_gain = mic_gain if fixed_gain else 1.0
    auto_vad = (vad_rms <= 0.0)
    calib_rms, noise_rms = [], 40.0
    start_thresh = vad_rms if not auto_vad else 120.0
    stop_thresh = (vad_rms * 0.65) if not auto_vad else 75.0

    in_speech, speech_chunks, silent_chunks, last_disp = False, 0, 0, ""

    if auto_vad:
        sys.stdout.write("Calibrating ambient mic level (0.5s)...")
        sys.stdout.flush()

    try:
        for pcm in open_mic_stream(chunk_samples, backend=backend, device=device):
            x = pcm.astype(np.float32)
            x -= float(np.mean(x))
            rms = float(np.sqrt(np.mean(x * x)))

            if auto_vad and len(calib_rms) < 8:
                calib_rms.append(rms)
                pre_roll.append((x, rms))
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
                pre_roll.append((x, rms))
                if auto_vad and rms < start_thresh:
                    noise_rms = 0.94 * noise_rms + 0.06 * max(10.0, rms)
                    start_thresh = max(40.0, noise_rms * 2.8)
                    stop_thresh = max(25.0, noise_rms * 1.7)

                if rms >= start_thresh:
                    in_speech, speech_chunks, silent_chunks = True, 1, 0
                    if not fixed_gain:
                        desired = float(np.clip(target_speech_rms / max(rms, 10.0), 0.5, 40.0))
                        peak_pr = max(float(np.max(np.abs(c))) for c, _ in pre_roll)
                        cur_gain = min(desired, 30000.0 / max(peak_pr, 1.0))

                    p1, p2 = "", ""
                    for pr_x, pr_rms in pre_roll:
                        scaled = np.clip(pr_x * cur_gain, -32768.0, 32767.0)
                        p1_c, p2_c = rec.accept_audio(
                            scaled, spoken_punct=spoken_punct, run_pass2=live_pass2,
                            speech_gate=(pr_rms >= stop_thresh)
                        )
                        if p1_c is not None: p1, p2 = p1_c, p2_c
                    pre_roll.clear()
                    disp = f"[P1] {p1}" + (f" | [P2] {p2}" if (live_pass2 and p2) else "")
                    sys.stdout.write(f"\r\x1b[2K{disp}")
                    sys.stdout.flush()
                    last_disp = disp
                elif debug:
                    sys.stdout.write(f"\r\x1b[2K[IDLE rms={rms:5.0f} noise={noise_rms:4.0f} thr={start_thresh:4.0f}]")
                    sys.stdout.flush()
                continue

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
            p1, p2 = rec.accept_audio(
                scaled, spoken_punct=spoken_punct, run_pass2=live_pass2,
                speech_gate=(silent_chunks == 0)
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0

            ep_eos = False
            if rec.ep is not None and speech_chunks >= 8:
                ep = rec.ep.probs
                if (ep[2] + ep[3]) > 0.65 and ep[0] < 0.25 and rms < start_thresh:
                    ep_eos = True

            if p1 is not None or debug:
                dbg = f"[rms={rms:5.0f} sil={silent_chunks:2d}/{silence_chunks_needed} g={safe_gain:4.1f}x {dt_ms:4.1f}ms] " if debug else ""
                disp = f"{dbg}[P1] {p1 or ''}" + (f" | [P2] {p2}" if (live_pass2 and p2) else "")
                if disp != last_disp or debug:
                    sys.stdout.write(f"\r\x1b[2K{disp}")
                    sys.stdout.flush()
                    last_disp = disp

            if silent_chunks >= silence_chunks_needed or ep_eos:
                sys.stdout.write("\r\x1b[2K")
                if speech_chunks >= min_speech_chunks:
                    if enroll_name:
                        rec.speakers.enroll(enroll_name)
                        print(f"[Enrolled] Saved {enroll_name!r} to {rec.speakers.db_path}")
                        return
                    res = rec.flush(spoken_punct=spoken_punct)
                    if res["final"]:
                        prefix = ""
                        if "diarization" in res and res["diarization"]:
                            prefix += "[" + " -> ".join(n for n, _ in res["diarization"]) + "] "
                        elif "voice_match" in res and res["voice_match"][0]:
                            prefix += f"[{res['voice_match'][0]}] "
                        if "langid" in res and res["langid"]:
                            prefix += f"({res['langid'][0][0]}) "
                        print(f"[FINAL] {prefix}{res['final']}")
                        if debug:
                            print_extras(res)
                rec.reset()
                in_speech, speech_chunks, silent_chunks, last_disp = False, 0, 0, ""
    except KeyboardInterrupt:
        if in_speech and speech_chunks >= min_speech_chunks:
            res = rec.flush(spoken_punct=spoken_punct)
            sys.stdout.write("\r\x1b[2K")
            if res["final"]:
                print(f"[FINAL] {res['final']}")
        print("\nStopped.")


def main():
    ap = argparse.ArgumentParser(description="SODA en_us (conch cnch24d3) Full Streaming ASR & Audio Suite")
    ap.add_argument("model_dir", help="Path to SODAModels/ or endtoendmodel/")
    ap.add_argument("--wav", help="16kHz mono s16le WAV file")
    ap.add_argument("--mic", action="store_true", help="Live microphone streaming")
    ap.add_argument("--mode", default="continuous", choices=("continuous", "short", "natcon"))
    ap.add_argument("--enhancer", dest="enhancer", action="store_true", default=None, help="Force VOICE_CLEANER on")
    ap.add_argument("--no-enhancer", dest="enhancer", action="store_false", help="Force VOICE_CLEANER off")
    ap.add_argument("--langid", action="store_true", help="Enable streaming Language ID")
    ap.add_argument("--enroll", default=None, help="Enroll speaker name using --wav or --mic")
    ap.add_argument("--voice-match", action="store_true", help="Identify speaker against --speaker-db")
    ap.add_argument("--speaker-db", default="speakers.npz", help="Speaker profile database (.npz)")
    ap.add_argument("--diarize", action="store_true", help="Enable online speaker diarization")
    ap.add_argument("--scd", action="store_true", help="Enable Speaker Turn Detector (SCD)")
    ap.add_argument("--ep", action="store_true", help="Enable unified neural Endpointer")
    ap.add_argument("--magic-mic", action="store_true", help="Enable Magic Mic SODA_V2 EOS predictor")
    ap.add_argument("--all-extras", action="store_true", help="Enable langid, diarize, scd, ep, magic-mic")

    ap.add_argument("--mic-backend", default="auto", choices=("auto", "sounddevice", "parec", "arecord"))
    ap.add_argument("--mic-device", default=None, help="Mic device name/index")
    ap.add_argument("--mic-gain", type=float, default=0.0, help="Fixed mic multiplier (0 = auto speech AGC)")
    ap.add_argument("--mic-live-p2", action="store_true", help="Run Pass-2 live during speech")
    ap.add_argument("--mic-debug", action="store_true", help="Show live RMS/gain/latency stats")
    ap.add_argument("--stream-sim", action="store_true", help="Feed --wav in real-time chunks")
    ap.add_argument("--chunk-ms", type=int, default=60, help="Chunk size ms for --stream-sim")
    ap.add_argument("--chunk-t", type=int, default=1, choices=(1, 2, 4, 8), help="Encoder chunk T")
    ap.add_argument("--domain", type=int, default=None, help="Override domain_id (default: 2 continuous, 1 short)")
    ap.add_argument("--prior-w", type=float, default=0.26, help="Pass-2 HAT prior weight")
    ap.add_argument("--no-rescore", action="store_true", help="Disable acoustic/LM rescoring")
    ap.add_argument("--spoken-punct", action="store_true", help="Convert {period}/{comma}/... macros")
    ap.add_argument("--vad-rms", type=float, default=0.0, help="Mic speech RMS threshold (0 = auto)")
    ap.add_argument("--silence-ms", type=int, default=750, help="Mic endpoint silence ms")
    ap.add_argument("--threads", type=int, default=1, help="Encoder TFLite threads")
    args = ap.parse_args()

    if not args.wav and not args.mic:
        ap.error("Specify --wav <file.wav> or --mic")

    use_vm = args.voice_match or (args.enroll is not None)
    use_langid = args.langid or args.all_extras
    use_diar = args.diarize or args.all_extras
    use_scd = args.scd or args.all_extras
    use_ep = args.ep or args.all_extras
    use_mm = args.magic_mic or args.all_extras

    rec = SodaStreamRecognizer(
        args.model_dir,
        mode=args.mode,
        domain_id=args.domain,
        chunk_T=args.chunk_t,
        prior_w_pass2=args.prior_w,
        use_rescore=(not args.no_rescore),
        use_enhancer=args.enhancer,
        use_langid=use_langid,
        use_voicematch=use_vm,
        use_diarize=use_diar,
        use_scd=use_scd,
        use_ep=use_ep,
        use_magic_mic=use_mm,
        speaker_db=args.speaker_db,
        num_threads=args.threads,
    )

    if args.wav:
        run_wav(rec, args.wav, stream_sim=args.stream_sim, chunk_ms=args.chunk_ms,
                spoken_punct=args.spoken_punct, enroll_name=args.enroll)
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
            enroll_name=args.enroll,
        )


if __name__ == "__main__":
    main()
