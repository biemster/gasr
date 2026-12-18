#!/usr/bin/env python3
"""
tools/export_conch.py — Compile SODA en_us .tflite models into mmap-ready conch_en_us.bin.
Uses Python stdlib + NumPy only (no TensorFlow required).
"""

import argparse
import hashlib
import os
import re
import struct
import sys
from collections import deque
import numpy as np
import gzip
import lzma
import shutil
import subprocess
import tempfile
import urllib.request
import zlib

DLC_URL = "https://edgedl.me.gvt1.com/edgedl/dlc/kukui-release/R133-16151.2.0/dlc-scaled/libsoda-model-en-us-cnch24d3/package/dlc.img"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inspect_tflite as it
import inspect_phase2 as ip2

ip2.OPT_SCHEMA.update({
    "L2_NORMALIZATION": [("act", "b", 0)],
    "UNPACK": [("num", "i", 0), ("axis", "i", 0)],
    "REVERSE_SEQUENCE": [("seq_dim", "i", 0), ("batch_dim", "i", 0)],
    "UNIDIRECTIONAL_SEQUENCE_LSTM": [
        ("act", "b", 0), ("cell_clip", "f", 0.0), ("proj_clip", "f", 0.0),
        ("time_major", "B", 0), ("asym_q", "B", 0), ("diag_retain", "B", 0),
    ],
})

MAX_DIMS = 6
DT_F32, DT_I32, DT_BOOL, DT_I8, DT_I4, DT_I64, DT_U8 = 0, 1, 2, 3, 4, 5, 6
DTYPE_STR_TO_ID = {
    "f32": DT_F32, "i32": DT_I32, "bool": DT_BOOL, "i8": DT_I8,
    "i4": DT_I4, "i64": DT_I64, "u8": DT_U8,
}
NP_TO_DT = {
    np.dtype("float32"): DT_F32, np.dtype("int32"): DT_I32, np.dtype("bool"): DT_BOOL,
    np.dtype("int8"): DT_I8, np.dtype("int64"): DT_I64, np.dtype("uint8"): DT_U8,
}
DT_TO_NP = {
    DT_F32: np.float32, DT_I32: np.int32, DT_BOOL: np.bool_,
    DT_I8: np.int8, DT_I64: np.int64, DT_U8: np.uint8,
}
DT_BYTES = {DT_F32: 4, DT_I32: 4, DT_BOOL: 1, DT_I8: 1, DT_I4: 1, DT_I64: 8, DT_U8: 1}
ACT_MAP = {"NONE": 0, "RELU": 1, "RELU_N1_TO_1": 2, "RELU6": 3, "TANH": 4}
PAD_MAP = {"SAME": 0, "VALID": 1}
NO_TID = 0xFFFF

OP_IDS = {
    "ADD": 1, "SUB": 2, "MUL": 3, "DIV": 4, "MAXIMUM": 5, "SQUARED_DIFFERENCE": 6,
    "LESS": 7, "LESS_EQUAL": 8, "GREATER_EQUAL": 9,
    "LOGICAL_AND": 10, "LOGICAL_OR": 11, "LOGICAL_NOT": 12,
    "SELECT_V2": 13, "LOGISTIC": 14, "TANH": 15, "EXP": 16, "LOG": 17,
    "NEG": 18, "RSQRT": 19, "SIN": 20, "COS": 21, "CAST": 22,
    "SOFTMAX": 23, "LOG_SOFTMAX": 24,
    "MEAN": 25, "SUM": 26, "REDUCE_ALL": 27,
    "FULLY_CONNECTED": 28, "BATCH_MATMUL": 29, "DEPTHWISE_CONV_2D": 30,
    "MAX_POOL_2D": 31, "AVERAGE_POOL_2D": 32, "LSTM": 33,
    "GATHER": 34, "GATHER_ND": 35, "EMBEDDING_LOOKUP": 36, "ONE_HOT": 37,
    "CONCATENATION": 38, "SPLIT": 39, "SPLIT_V": 40,
    "RESHAPE": 41, "TRANSPOSE": 42, "SLICE": 43, "STRIDED_SLICE": 44,
    "PAD": 45, "TILE": 46, "EXPAND_DIMS": 47, "SQUEEZE": 48, "PACK": 49,
    "SHAPE": 50, "RANGE": 51, "FILL": 52, "FLOOR_DIV": 53,
    "CUMSUM": 54, "TOPK_V2": 55,
    "FUSED_SILU": 56, "FUSED_LAYERNORM": 57, "GATHER_F32": 58,
    "L2_NORMALIZATION": 59, "UNPACK": 60,
    "BROADCAST_TO": 61, "SQUARE": 62, "SQRT": 63, "MINIMUM": 64,
    "EQUAL": 65, "REVERSE_SEQUENCE": 66, "SELECT": 67,
    "UNIDIRECTIONAL_SEQUENCE_LSTM": 68, "DEQUANTIZE": 69,
}


def load_full_tflite(path):
    buf = it.load_tflite_bytes(path)
    root = it.u32(buf, 0)

    opcodes = []
    for oc in it.fb_vec_tables(buf, root, 1):
        dep = it.fb_scalar(buf, oc, 0, "b", 0)
        ext = it.fb_scalar(buf, oc, 3, "i", 0)
        code = ext if ext != 0 else dep
        opcodes.append(it.BUILTIN_OPS.get(code, f"OP_{code}"))

    buffers = []
    for bf in it.fb_vec_tables(buf, root, 4):
        f = it.fb_field(buf, bf, 0)
        if f is None:
            buffers.append(b"")
        else:
            v = f + it.u32(buf, f)
            ln = it.u32(buf, v)
            buffers.append(buf[v + 4:v + 4 + ln])

    sg = it.fb_vec_tables(buf, root, 2)[0]
    tensors = []
    for t in it.fb_vec_tables(buf, sg, 0):
        shp = list(it.fb_vec_scalars(buf, t, 0, "i"))
        tp_raw = it.fb_scalar(buf, t, 1, "B", 0)
        tp = it.TENSOR_TYPES.get(tp_raw, "?")
        bid = it.fb_scalar(buf, t, 2, "I", 0)
        nm = it.fb_str(buf, t, 3, "")
        qf = it.fb_field(buf, t, 4)
        scales, qdim = (), 0
        if qf is not None:
            qtbl = qf + it.u32(buf, qf)
            scales = np.array(it.fb_vec_scalars(buf, qtbl, 2, "f"), dtype=np.float32)
            qdim = it.fb_scalar(buf, qtbl, 6, "i", 0)
        else:
            scales = np.zeros((0,), dtype=np.float32)
        is_var = bool(it.fb_scalar(buf, t, 5, "B", 0))

        raw_bytes = buffers[bid]
        const_arr = None
        if bid > 0 and len(raw_bytes) > 0 and not is_var:
            if tp == "i4":
             numel = int(np.prod(shp)) if shp else 1
             u = np.frombuffer(raw_bytes, dtype=np.uint8)
             lo = (u & 0x0F).astype(np.int8)
             lo = np.where(lo >= 8, lo - 16, lo).astype(np.int8)
             hi = (u >> 4).astype(np.int8)
             hi = np.where(hi >= 8, hi - 16, hi).astype(np.int8)
             unp = np.empty(u.size * 2, dtype=np.int8)
             unp[0::2] = lo
             unp[1::2] = hi
             w = unp[:numel].reshape(shp)
             if len(shp) == 2 and (shp[0] % 4 == 0) and (shp[1] % 16 == 0):
                 N, K = shp
                 wt = w.reshape(N // 4, 4, K // 16, 16).transpose(0, 2, 1, 3)
                 p_lo = wt[..., :8].astype(np.uint8) & 0x0F
                 p_hi = (wt[..., 8:].astype(np.uint8) & 0x0F) << 4
                 const_arr = np.ascontiguousarray((p_lo | p_hi).astype(np.uint8))
                 tp = "i4"
             else:
                 const_arr = w.copy()
                 tp = "i8"
            else:
                np_dt = DT_TO_NP[DTYPE_STR_TO_ID[tp]]
                const_arr = np.frombuffer(raw_bytes, dtype=np_dt).reshape(shp).copy()

        tensors.append({
            "shape": tuple(shp), "type": tp, "name": nm,
            "scales": scales, "qdim": qdim, "is_var": is_var,
            "const": const_arr,
        })

    sg_in = list(it.fb_vec_scalars(buf, sg, 1, "i"))
    sg_out = list(it.fb_vec_scalars(buf, sg, 2, "i"))

    ops = []
    for op in it.fb_vec_tables(buf, sg, 3):
        name = opcodes[it.fb_scalar(buf, op, 0, "I", 0)]
        ins = list(it.fb_vec_scalars(buf, op, 1, "i"))
        outs = list(it.fb_vec_scalars(buf, op, 2, "i"))
        opt_f = it.fb_field(buf, op, 4)
        dec = {}
        if opt_f is not None and name in ip2.OPT_SCHEMA:
            otbl = opt_f + it.u32(buf, opt_f)
            for idx, (k, fmt, default) in enumerate(ip2.OPT_SCHEMA[name]):
                val = it.fb_scalar(buf, otbl, idx, fmt, default)
                if k == "act": val = ip2.ACT_NAMES.get(val, val)
                elif k == "pad": val = ip2.PAD_NAMES.get(val, val)
                elif k in ("in_t", "out_t"): val = it.TENSOR_TYPES.get(val, val)
                dec[k] = val
        ops.append({"op": name, "ins": ins, "outs": outs, "opt": dec})

    return tensors, sg_in, sg_out, ops


def pair_states(tensors, sg_in, sg_out, ops):
    if len(sg_in) <= 2:
        return []
    st_in = [tid for tid in sg_in[1:] if tensors[tid]["name"] != "domain_id"]
    st_out = list(sg_out[1:])
    if len(st_in) != len(st_out) or not st_in:
        return []

    pairs = []
    dot_ok = True
    for ii in st_in:
        nm = tensors[ii]["name"]
        m = re.search(r"\.(\d+)$", nm)
        if not m or "Placeholder" in nm:
            dot_ok = False
            break
        suf = "." + m.group(1)
        match = next((oi for oi in st_out if tensors[oi]["name"].endswith(suf)
                      and tensors[oi]["type"] == tensors[ii]["type"]
                      and tensors[oi]["shape"] == tensors[ii]["shape"]), None)
        if match is None:
            dot_ok = False
            break
        pairs.append((ii, match))
    if dot_ok:
        return pairs

    consumers = {}
    for op in ops:
        for t in op["ins"]:
            if t >= 0:
                consumers.setdefault(t, []).append(op)
    out_set = set(st_out)

    def layer_tag(nm):
        m = re.search(r"(conf_\d+)", nm)
        return m.group(1) if m else None

    cands = {}
    for ii in st_in:
        vis = {ii}
        q = deque([(ii, 0)])
        found = {}  # out_tid -> min_depth
        in_tag = None
        while q:
            tid, d = q.popleft()
            if d >= 16:
                continue
            for op in consumers.get(tid, []):
                for o in op["outs"]:
                    if o in vis:
                        continue
                    vis.add(o)
                    if in_tag is None and d < 5:
                        lt = layer_tag(tensors[o]["name"])
                        if lt:
                            in_tag = lt
                    if o in out_set:
                        if tensors[o]["type"] == tensors[ii]["type"] and tensors[o]["shape"] == tensors[ii]["shape"]:
                            if o not in found or (d + 1) < found[o]:
                                found[o] = d + 1
                    else:
                        q.append((o, d + 1))

        if in_tag:
            same_l = {o: dep for o, dep in found.items() if layer_tag(tensors[o]["name"]) == in_tag}
            if same_l:
                found = same_l
        cands[ii] = sorted(found.keys(), key=lambda o: (found[o], o))

    used = set()
    assigned = {}
    for ii in sorted(st_in, key=lambda x: len(cands[x])):
        avail = [o for o in cands[ii] if o not in used]
        if not avail:
            raise RuntimeError(f"Failed state BFS pairing for {tensors[ii]['name']}")
        assigned[ii] = avail[0]
        used.add(avail[0])
    return [(ii, assigned[ii]) for ii in st_in]


def strided_slice_eval(arr, shape, begin, end, strides, opt):
    bm = opt.get("bm", 0)
    em = opt.get("em", 0)
    na = opt.get("na", 0)
    sa = opt.get("sa", 0)
    ndim = len(shape)
    slices = []
    out_shape = []
    b_list = list(begin)
    e_list = list(end)
    s_list = list(strides)
    for a in range(ndim):
        if a >= len(b_list):
            slices.append(slice(0, shape[a], 1))
            out_shape.append(shape[a])
            continue
        if (na >> a) & 1:
            out_shape.append(1)
            continue
        if (sa >> a) & 1:
            idx = int(b_list[a])
            if idx < 0:
                idx += shape[a]
            slices.append(idx)
            continue
        s = int(s_list[a])
        b = 0 if ((bm >> a) & 1) else int(b_list[a])
        if not ((bm >> a) & 1) and b < 0:
            b += shape[a]
        e = shape[a] if ((em >> a) & 1) else int(e_list[a])
        if not ((em >> a) & 1) and e < 0:
            e += shape[a]
        b = max(0, min(b, shape[a]))
        e = max(b, min(e, shape[a]))
        slices.append(slice(b, e, s))
        out_shape.append(max(0, (e - b + s - 1) // s))
    val = arr[tuple(slices)] if arr is not None else None
    return val, tuple(out_shape)


def apply_act(arr, act):
    if act == "RELU":
        return np.maximum(arr, 0)
    return arr


def propagate_and_fold(tensors, sg_in, sg_out, ops, input_overrides=None, is_dynamic=False):
    ts = [{
        "shape": tuple(t["shape"]), "type": t["type"], "name": t["name"],
        "scales": t["scales"].copy(), "qdim": t["qdim"], "is_var": t["is_var"],
        "const": t["const"].copy() if t["const"] is not None else None,
    } for t in tensors]

    if input_overrides:
        for idx, shp in input_overrides.items():
            ts[sg_in[idx]]["shape"] = tuple(shp)

    if is_dynamic:
        return ts, [dict(op) for op in ops]

    new_ops = []
    for op in ops:
        name = op["op"]
        ins = list(op["ins"])
        outs = list(op["outs"])
        opt = dict(op["opt"])

        def get_c(tid):
            return ts[tid]["const"] if tid >= 0 else None

        def set_t(tid, val, shp, tp=None):
            if tp is not None:
                ts[tid]["type"] = tp
            ts[tid]["shape"] = tuple(int(x) for x in shp)
            ts[tid]["const"] = val

        if name == "SHAPE":
            val = np.array(ts[ins[0]]["shape"], dtype=np.int32)
            set_t(outs[0], val, val.shape, "i32")
            continue

        all_const = all(tid < 0 or get_c(tid) is not None for tid in ins)

        if name == "ADD":
            os_ = np.broadcast_shapes(ts[ins[0]]["shape"], ts[ins[1]]["shape"])
            val = apply_act(get_c(ins[0]) + get_c(ins[1]), opt.get("act", "NONE")) if all_const else None
            set_t(outs[0], val, os_, ts[ins[0]]["type"])
            if val is not None: continue
        elif name == "SUB":
            os_ = np.broadcast_shapes(ts[ins[0]]["shape"], ts[ins[1]]["shape"])
            val = apply_act(get_c(ins[0]) - get_c(ins[1]), opt.get("act", "NONE")) if all_const else None
            set_t(outs[0], val, os_, ts[ins[0]]["type"])
            if val is not None: continue
        elif name == "MUL":
            os_ = np.broadcast_shapes(ts[ins[0]]["shape"], ts[ins[1]]["shape"])
            val = (get_c(ins[0]) * get_c(ins[1])) if all_const else None
            set_t(outs[0], val, os_, ts[ins[0]]["type"])
            if val is not None: continue
        elif name == "DIV":
            os_ = np.broadcast_shapes(ts[ins[0]]["shape"], ts[ins[1]]["shape"])
            val = (get_c(ins[0]) / get_c(ins[1])) if all_const else None
            set_t(outs[0], val, os_, ts[ins[0]]["type"])
            if val is not None: continue
        elif name == "FLOOR_DIV":
            os_ = np.broadcast_shapes(ts[ins[0]]["shape"], ts[ins[1]]["shape"])
            val = (get_c(ins[0]) // get_c(ins[1])) if all_const else None
            set_t(outs[0], val, os_, ts[ins[0]]["type"])
            if val is not None: continue
        elif name in ("MAXIMUM", "MINIMUM", "SQUARED_DIFFERENCE"):
            os_ = np.broadcast_shapes(ts[ins[0]]["shape"], ts[ins[1]]["shape"])
            if all_const:
                a, b = get_c(ins[0]), get_c(ins[1])
                val = np.maximum(a, b) if name == "MAXIMUM" else (np.minimum(a, b) if name == "MINIMUM" else (a - b) ** 2)
            else:
                val = None
            set_t(outs[0], val, os_, ts[ins[0]]["type"])
            if val is not None: continue
        elif name in ("LESS", "LESS_EQUAL", "GREATER_EQUAL", "EQUAL", "LOGICAL_AND", "LOGICAL_OR"):
            os_ = np.broadcast_shapes(ts[ins[0]]["shape"], ts[ins[1]]["shape"])
            if all_const:
                a, b = get_c(ins[0]), get_c(ins[1])
                fn = {"LESS": np.less, "LESS_EQUAL": np.less_equal, "GREATER_EQUAL": np.greater_equal,
                      "EQUAL": np.equal, "LOGICAL_AND": np.logical_and, "LOGICAL_OR": np.logical_or}[name]
                val = fn(a, b).astype(np.bool_)
            else:
                val = None
            set_t(outs[0], val, os_, "bool")
            if val is not None: continue
        elif name == "LOGICAL_NOT":
            val = np.logical_not(get_c(ins[0])).astype(np.bool_) if all_const else None
            set_t(outs[0], val, ts[ins[0]]["shape"], "bool")
            if val is not None: continue
        elif name == "SELECT_V2":
            os_ = np.broadcast_shapes(ts[ins[0]]["shape"], ts[ins[1]]["shape"], ts[ins[2]]["shape"])
            val = np.where(get_c(ins[0]), get_c(ins[1]), get_c(ins[2])) if all_const else None
            set_t(outs[0], val, os_, ts[ins[1]]["type"])
            if val is not None: continue
        elif name == "SELECT":
            s0, s1 = ts[ins[0]]["shape"], ts[ins[1]]["shape"]
            if len(s0) == 1 and len(s1) > 1 and s0[0] == s1[0]:
                os_ = s1
                val = np.where(get_c(ins[0]).reshape((s0[0],) + (1,) * (len(s1) - 1)),
                               get_c(ins[1]), get_c(ins[2])) if all_const else None
            else:
                os_ = np.broadcast_shapes(s0, s1, ts[ins[2]]["shape"])
                val = np.where(get_c(ins[0]), get_c(ins[1]), get_c(ins[2])) if all_const else None
            set_t(outs[0], val, os_, ts[ins[1]]["type"])
            if val is not None: continue
        elif name in ("LOGISTIC", "TANH", "EXP", "LOG", "NEG", "RSQRT", "SQRT", "SQUARE", "SIN", "COS", "SOFTMAX", "LOG_SOFTMAX"):
            val = None
            if all_const:
                a = get_c(ins[0])
                if name == "LOGISTIC": val = (1.0 / (1.0 + np.exp(-a))).astype(np.float32)
                elif name == "TANH": val = np.tanh(a).astype(np.float32)
                elif name == "EXP": val = np.exp(a).astype(np.float32)
                elif name == "LOG": val = np.log(a).astype(np.float32)
                elif name == "NEG": val = (-a)
                elif name == "RSQRT": val = (1.0 / np.sqrt(a)).astype(np.float32)
                elif name == "SQRT": val = np.sqrt(a).astype(np.float32)
                elif name == "SQUARE": val = (a * a).astype(np.float32)
                elif name == "SIN": val = np.sin(a).astype(np.float32)
                elif name == "COS": val = np.cos(a).astype(np.float32)
            set_t(outs[0], val, ts[ins[0]]["shape"], ts[ins[0]]["type"])
            if val is not None: continue
        elif name == "L2_NORMALIZATION":
            val = None
            if all_const:
                a = get_c(ins[0]).astype(np.float32)
                nrm = np.sqrt(np.maximum(np.sum(a * a, axis=-1, keepdims=True), 1e-12))
                val = apply_act((a / nrm).astype(np.float32), opt.get("act", "NONE"))
            set_t(outs[0], val, ts[ins[0]]["shape"], "f32")
            if val is not None: continue
        elif name == "CAST":
            out_tp = ts[outs[0]]["type"]
            val = get_c(ins[0]).astype(DT_TO_NP[DTYPE_STR_TO_ID[out_tp]]) if all_const else None
            set_t(outs[0], val, ts[ins[0]]["shape"], out_tp)
            if val is not None: continue
        elif name == "PACK":
            axis = opt.get("axis", 0)
            s0 = list(ts[ins[0]]["shape"])
            if axis < 0: axis += len(s0) + 1
            os_ = tuple(s0[:axis] + [len(ins)] + s0[axis:])
            val = np.stack([get_c(i) for i in ins], axis=axis) if all_const else None
            set_t(outs[0], val, os_, ts[ins[0]]["type"])
            if val is not None: continue
        elif name == "UNPACK":
            ax = opt.get("axis", 0)
            s0 = list(ts[ins[0]]["shape"])
            if ax < 0: ax += len(s0)
            os_ = tuple(s0[:ax] + s0[ax + 1:])
            c0 = get_c(ins[0])
            for idx_o, oi in enumerate(outs):
                v = np.take(c0, idx_o, axis=ax).copy() if c0 is not None else None
                set_t(oi, v, os_, ts[ins[0]]["type"])
            if c0 is not None: continue
        elif name == "BROADCAST_TO":
            shp = tuple(int(x) for x in get_c(ins[1]).ravel())
            c0 = get_c(ins[0])
            val = np.broadcast_to(c0, shp).copy() if c0 is not None else None
            set_t(outs[0], val, shp, ts[ins[0]]["type"])
            if val is not None: continue
        elif name == "REVERSE_SEQUENCE":
            s0 = ts[ins[0]]["shape"]
            val = None
            if all_const:
                arr = get_c(ins[0]).copy()
                lens = [int(x) for x in get_c(ins[1]).ravel()]
                sd, bd = opt.get("seq_dim", 0), opt.get("batch_dim", 0)
                for b, sl in enumerate(lens):
                    if sl > 1:
                        idx_b = [slice(None)] * len(s0)
                        idx_b[bd] = b
                        sub = arr[tuple(idx_b)]
                        sd_adj = sd - (1 if sd > bd else 0)
                        sl_idx = [slice(None)] * sub.ndim
                        sl_idx[sd_adj] = slice(0, sl)
                        rev_idx = [slice(None)] * sub.ndim
                        rev_idx[sd_adj] = slice(sl - 1, None, -1)
                        sub[tuple(sl_idx)] = sub[tuple(rev_idx)]
                val = arr
            set_t(outs[0], val, s0, ts[ins[0]]["type"])
            if val is not None: continue
        elif name == "RANGE":
            val = np.arange(int(get_c(ins[0])), int(get_c(ins[1])), int(get_c(ins[2])), dtype=np.int32)
            set_t(outs[0], val, val.shape, "i32")
            continue
        elif name == "FILL":
            shp = tuple(int(x) for x in get_c(ins[0]).ravel())
            val = np.full(shp, get_c(ins[1]).item(), dtype=DT_TO_NP[DTYPE_STR_TO_ID[ts[ins[1]]["type"]]])
            set_t(outs[0], val, shp, ts[ins[1]]["type"])
            continue
        elif name == "EXPAND_DIMS":
            ax = int(get_c(ins[1]).item())
            s0 = list(ts[ins[0]]["shape"])
            if ax < 0: ax += len(s0) + 1
            os_ = tuple(s0[:ax] + [1] + s0[ax:])
            val = np.expand_dims(get_c(ins[0]), axis=ax) if get_c(ins[0]) is not None else None
            set_t(outs[0], val, os_, ts[ins[0]]["type"])
            if val is not None: continue
        elif name == "SQUEEZE":
            s0 = ts[ins[0]]["shape"]
            os_ = tuple(d for d in s0 if d != 1)
            val = np.squeeze(get_c(ins[0])) if all_const else None
            set_t(outs[0], val, os_, ts[ins[0]]["type"])
            if val is not None: continue
        elif name == "RESHAPE":
            s0 = ts[ins[0]]["shape"]
            target = list(int(x) for x in get_c(ins[1]).ravel())
            if -1 in target:
                tot = int(np.prod(s0)) if s0 else 1
                known = int(np.prod([x for x in target if x != -1])) if any(x != -1 for x in target) else 1
                target[target.index(-1)] = tot // known
            val = get_c(ins[0]).reshape(target) if get_c(ins[0]) is not None else None
            set_t(outs[0], val, tuple(target), ts[ins[0]]["type"])
            if val is not None: continue
        elif name == "TRANSPOSE":
            perm = tuple(int(x) for x in get_c(ins[1]).ravel())
            s0 = ts[ins[0]]["shape"]
            os_ = tuple(s0[p] for p in perm)
            val = np.transpose(get_c(ins[0]), perm).copy() if get_c(ins[0]) is not None else None
            set_t(outs[0], val, os_, ts[ins[0]]["type"])
            if val is not None: continue
        elif name == "TILE":
            reps = tuple(int(x) for x in get_c(ins[1]).ravel())
            s0 = ts[ins[0]]["shape"]
            os_ = tuple(a * b for a, b in zip(s0, reps))
            val = np.tile(get_c(ins[0]), reps) if get_c(ins[0]) is not None else None
            set_t(outs[0], val, os_, ts[ins[0]]["type"])
            if val is not None: continue
        elif name == "CONCATENATION":
            ax = opt.get("axis", 0)
            s0 = list(ts[ins[0]]["shape"])
            if ax < 0: ax += len(s0)
            s0[ax] = sum(ts[i]["shape"][ax] for i in ins)
            val = np.concatenate([get_c(i) for i in ins], axis=ax) if all_const else None
            set_t(outs[0], val, tuple(s0), ts[ins[0]]["type"])
            if val is not None: continue
        elif name == "SLICE":
            b = [int(x) for x in get_c(ins[1]).ravel()]
            sz = [int(x) for x in get_c(ins[2]).ravel()]
            s0 = ts[ins[0]]["shape"]
            os_ = tuple((s0[a] - b[a]) if sz[a] == -1 else sz[a] for a in range(len(s0)))
            val = None
            if get_c(ins[0]) is not None:
                sl = tuple(slice(b[a], b[a] + os_[a]) for a in range(len(s0)))
                val = get_c(ins[0])[sl].copy()
            set_t(outs[0], val, os_, ts[ins[0]]["type"])
            if val is not None: continue
        elif name == "STRIDED_SLICE":
            val, os_ = strided_slice_eval(
                get_c(ins[0]), ts[ins[0]]["shape"],
                get_c(ins[1]).ravel(), get_c(ins[2]).ravel(), get_c(ins[3]).ravel(), opt
            )
            set_t(outs[0], val, os_, ts[ins[0]]["type"])
            if val is not None: continue
        elif name == "PAD":
            pads = get_c(ins[1])
            s0 = ts[ins[0]]["shape"]
            os_ = tuple(int(s0[a] + pads[a, 0] + pads[a, 1]) for a in range(len(s0)))
            val = np.pad(get_c(ins[0]), [(int(pads[a, 0]), int(pads[a, 1])) for a in range(len(s0))]) if get_c(ins[0]) is not None else None
            set_t(outs[0], val, os_, ts[ins[0]]["type"])
            if val is not None: continue
        elif name == "SPLIT":
            ax = int(get_c(ins[0]).item())
            s0 = list(ts[ins[1]]["shape"])
            if ax < 0: ax += len(s0)
            k = opt.get("num_splits", len(outs))
            s0[ax] //= k
            for oi in outs:
                set_t(oi, None, tuple(s0), ts[ins[1]]["type"])
        elif name == "SPLIT_V":
            ax = int(get_c(ins[2]).item())
            s0 = list(ts[ins[0]]["shape"])
            if ax < 0: ax += len(s0)
            sizes = [int(x) for x in get_c(ins[1]).ravel()]
            for oi, sz in zip(outs, sizes):
                so = list(s0); so[ax] = sz
                set_t(oi, None, tuple(so), ts[ins[0]]["type"])
        elif name in ("MEAN", "SUM", "REDUCE_ALL"):
            axes = [int(x) for x in get_c(ins[1]).ravel()]
            s0 = ts[ins[0]]["shape"]
            axes_norm = {a + len(s0) if a < 0 else a for a in axes}
            kd = bool(opt.get("keep_dims", 0))
            os_ = tuple((1 if a in axes_norm else s0[a]) if kd else s0[a]
                        for a in range(len(s0)) if kd or a not in axes_norm)
            set_t(outs[0], None, os_, "bool" if name == "REDUCE_ALL" else ts[ins[0]]["type"])
        elif name == "CUMSUM":
            ax = int(get_c(ins[1]).item())
            s0 = ts[ins[0]]["shape"]
            if ax < 0: ax += len(s0)
            if all_const:
                val = np.cumsum(get_c(ins[0]), axis=ax).astype(DT_TO_NP[DTYPE_STR_TO_ID[ts[ins[0]]["type"]]])
                set_t(outs[0], val, s0, ts[ins[0]]["type"])
                continue
            set_t(outs[0], None, s0, ts[ins[0]]["type"])
        elif name == "ONE_HOT":
            s0 = list(ts[ins[0]]["shape"])
            depth = int(get_c(ins[1]).item())
            ax = opt.get("axis", -1)
            if ax < 0: ax += len(s0) + 1
            os_ = tuple(s0[:ax] + [depth] + s0[ax:])
            set_t(outs[0], None, os_, ts[ins[2]]["type"])
        elif name == "FULLY_CONNECTED":
            s0 = ts[ins[0]]["shape"]
            sw = ts[ins[1]]["shape"]
            out_n = sw[0]
            if opt.get("keep_nd", 0):
                os_ = s0[:-1] + (out_n,)
            else:
                m = int(np.prod(s0[:-1])) if len(s0) > 1 else 1
                os_ = (m, out_n)
            set_t(outs[0], None, os_, "f32")
        elif name == "BATCH_MATMUL":
            if ts[ins[1]]["type"] == "i8" and ts[ins[1]]["const"] is not None:
                sc = float(ts[ins[1]]["scales"][0])
                ts[ins[1]]["const"] = (ts[ins[1]]["const"].astype(np.float32) * sc).astype(np.float32)
                ts[ins[1]]["type"] = "f32"
                ts[ins[1]]["scales"] = np.zeros((0,), dtype=np.float32)
            s0, s1 = ts[ins[0]]["shape"], ts[ins[1]]["shape"]
            b = np.broadcast_shapes(s0[:-2], s1[:-2])
            m = s0[-1] if opt.get("adj_x", 0) else s0[-2]
            n = s1[-2] if opt.get("adj_y", 0) else s1[-1]
            set_t(outs[0], None, b + (m, n), "f32")
        elif name == "DEPTHWISE_CONV_2D":
            b, h, w, _ = ts[ins[0]]["shape"]
            _, kh, kw, c_out = ts[ins[1]]["shape"]
            sh, sw = opt.get("sh", 1), opt.get("sw", 1)
            oh = (h + sh - 1) // sh if opt.get("pad", "VALID") == "SAME" else (h - kh) // sh + 1
            ow = (w + sw - 1) // sw if opt.get("pad", "VALID") == "SAME" else (w - kw) // sw + 1
            set_t(outs[0], None, (b, oh, ow, c_out), "f32")
        elif name in ("MAX_POOL_2D", "AVERAGE_POOL_2D"):
            b, h, w, c = ts[ins[0]]["shape"]
            sh, sw = opt.get("sh", 1), opt.get("sw", 1)
            oh = (h + sh - 1) // sh if opt.get("pad", "SAME") == "SAME" else (h - opt.get("fh", 1)) // sh + 1
            ow = (w + sw - 1) // sw if opt.get("pad", "SAME") == "SAME" else (w - opt.get("fw", 1)) // sw + 1
            set_t(outs[0], None, (b, oh, ow, c), "f32")
        elif name in ("LSTM", "UNIDIRECTIONAL_SEQUENCE_LSTM"):
            s0 = ts[ins[0]]["shape"]
            ncell = ts[ins[16]]["shape"][0] if (len(ins) > 16 and ins[16] >= 0) else ts[ins[1]]["shape"][0]
            set_t(outs[0], None, s0[:-1] + (ncell,), "f32")
        elif name == "EMBEDDING_LOOKUP":
            os_ = ts[ins[0]]["shape"] + ts[ins[1]]["shape"][1:]
            set_t(outs[0], None, os_, ts[ins[1]]["type"])
            ts[outs[0]]["scales"] = ts[ins[1]]["scales"].copy()
        elif name == "GATHER":
            os_ = ts[ins[1]]["shape"] + ts[ins[0]]["shape"][1:]
            set_t(outs[0], None, os_, ts[ins[0]]["type"])
            ts[outs[0]]["scales"] = ts[ins[0]]["scales"].copy()
        elif name == "GATHER_ND":
            sp, si = ts[ins[0]]["shape"], ts[ins[1]]["shape"]
            set_t(outs[0], None, si[:-1] + sp[si[-1]:], ts[ins[0]]["type"])
        elif name == "DEQUANTIZE":
            c0 = get_c(ins[0])
            if c0 is not None:
                sc = ts[ins[0]]["scales"]
                if len(sc) == 1:
                    val = (c0.astype(np.float32) * float(sc[0])).astype(np.float32)
                elif len(sc) > 1:
                    qdim = ts[ins[0]]["qdim"]
                    bshp = [1] * len(c0.shape)
                    bshp[qdim] = len(sc)
                    val = (c0.astype(np.float32) * sc.reshape(bshp)).astype(np.float32)
                else:
                    val = c0.astype(np.float32)
                set_t(outs[0], val, ts[ins[0]]["shape"], "f32")
                continue
            set_t(outs[0], None, ts[ins[0]]["shape"], "f32")
        elif name == "TOPK_V2":
            s0 = ts[ins[0]]["shape"]
            k = int(get_c(ins[1]).item())
            os_ = s0[:-1] + (k,)
            set_t(outs[0], None, os_, ts[ins[0]]["type"])
            set_t(outs[1], None, os_, "i32")
        else:
            raise RuntimeError(f"Unsupported op during shape propagation: {name}")

        new_ops.append({"op": name, "ins": ins, "outs": outs, "opt": opt})

    return ts, new_ops


def fuse_and_dce(ts, sg_in, sg_out, ops, is_dynamic=False):
    # 1. Fuse EMBEDDING_LOOKUP / GATHER + DEQUANTIZE -> GATHER_F32
    producer = {}
    uses = {}
    for idx, op in enumerate(ops):
        for o in op["outs"]:
            producer[o] = idx
        for t in op["ins"]:
            if t >= 0:
                uses[t] = uses.get(t, 0) + 1

    skip = set()
    ops1 = []
    for idx, op in enumerate(ops):
        if idx in skip:
            continue
        if op["op"] in ("EMBEDDING_LOOKUP", "GATHER"):
            out_t = op["outs"][0]
            if ts[out_t]["type"] == "i8":
                # Check if next op is DEQUANTIZE on out_t
                dq_idx = next((j for j in range(idx + 1, len(ops))
                               if ops[j]["op"] == "DEQUANTIZE" and ops[j]["ins"][0] == out_t), None)
                if dq_idx is not None and uses.get(out_t, 0) == 1:
                    skip.add(dq_idx)
                    table_tid = op["ins"][1] if op["op"] == "EMBEDDING_LOOKUP" else op["ins"][0]
                    idx_tid = op["ins"][0] if op["op"] == "EMBEDDING_LOOKUP" else op["ins"][1]
                    ops1.append({
                        "op": "GATHER_F32",
                        "ins": [table_tid, idx_tid],
                        "outs": list(ops[dq_idx]["outs"]),
                        "opt": {"axis": 0, "batch_dims": 0},
                    })
                    continue
        ops1.append(op)

    # 2. Fuse LOGISTIC + MUL -> FUSED_SILU
    uses = {}
    for op in ops1:
        for t in op["ins"]:
            if t >= 0:
                uses[t] = uses.get(t, 0) + 1
    skip = set()
    ops2 = []
    for idx, op in enumerate(ops1):
        if idx in skip:
            continue
        if op["op"] == "LOGISTIC":
            x = op["ins"][0]
            sig = op["outs"][0]
            if uses.get(sig, 0) == 1 and idx + 1 < len(ops1) and ops1[idx + 1]["op"] == "MUL":
                m_ins = ops1[idx + 1]["ins"]
                if set(m_ins) == {x, sig}:
                    skip.add(idx + 1)
                    ops2.append({
                        "op": "FUSED_SILU", "ins": [x],
                        "outs": list(ops1[idx + 1]["outs"]), "opt": {}
                    })
                    continue
        ops2.append(op)

    # 3. Fuse 7/8/9-op LayerNorm chains (static graphs + dynamic where shapes allow)
    uses = {}
    for op in ops2:
        for t in op["ins"]:
            if t >= 0:
                uses[t] = uses.get(t, 0) + 1
    skip = set()
    ops3 = []
    i = 0
    while i < len(ops2):
        if i in skip:
            i += 1
            continue
        if i + 6 < len(ops2) and ops2[i]["op"] == "MEAN":
            # Look ahead cleanly inside window i..i+8
            o_m1 = ops2[i]
            o_sub = ops2[i + 1]
            o_sqd = ops2[i + 2]
            o_m2 = ops2[i + 3]
            o_add = ops2[i + 4]
            o_rsq = ops2[i + 5]
            o_mul = ops2[i + 6]
            x = o_m1["ins"][0]
            m = o_m1["outs"][0]
            ax_const = ts[o_m1["ins"][1]]["const"]
            ok_ax = ax_const is not None and ax_const.size == 1 and int(ax_const.item()) in (-1, len(ts[x]["shape"]) - 1)
            if (ok_ax and
                o_sub["op"] == "SUB" and o_sub["ins"] == [x, m] and
                o_sqd["op"] == "SQUARED_DIFFERENCE" and set(o_sqd["ins"]) == {x, m} and
                o_m2["op"] == "MEAN" and o_m2["ins"][0] == o_sqd["outs"][0] and
                o_add["op"] == "ADD" and o_rsq["op"] == "RSQRT" and o_mul["op"] == "MUL"):
                d = o_sub["outs"][0]
                sq = o_sqd["outs"][0]
                v = o_m2["outs"][0]
                ve = o_add["outs"][0]
                inv = o_rsq["outs"][0]
                y = o_mul["outs"][0]
                eps_tid = o_add["ins"][1] if o_add["ins"][0] == v else (o_add["ins"][0] if o_add["ins"][1] == v else -1)
                eps_c = ts[eps_tid]["const"] if eps_tid >= 0 else None
                if (eps_c is not None and eps_c.size == 1 and
                    o_rsq["ins"][0] == ve and set(o_mul["ins"]) == {d, inv} and
                    uses.get(m, 0) == 2 and uses.get(d, 0) == 1 and uses.get(sq, 0) == 1 and
                    uses.get(v, 0) == 1 and uses.get(ve, 0) == 1 and uses.get(inv, 0) == 1):
                    end_idx = i + 6
                    out_tid = y
                    gamma_tid = -1
                    beta_tid = -1
                    if (not is_dynamic and uses.get(y, 0) == 1 and i + 7 < len(ops2) and ops2[i + 7]["op"] == "MUL"):
                        m_g = ops2[i + 7]
                        other = m_g["ins"][1] if m_g["ins"][0] == y else (m_g["ins"][0] if m_g["ins"][1] == y else -1)
                        if other >= 0 and ts[other]["const"] is not None and ts[other]["shape"] == (ts[x]["shape"][-1],):
                            gamma_tid = other
                            out_tid = m_g["outs"][0]
                            end_idx = i + 7
                            if (uses.get(out_tid, 0) == 1 and i + 8 < len(ops2) and ops2[i + 8]["op"] == "ADD"
                                and ops2[i + 8]["opt"].get("act", "NONE") == "NONE"):
                                a_b = ops2[i + 8]
                                other_b = a_b["ins"][1] if a_b["ins"][0] == out_tid else (a_b["ins"][0] if a_b["ins"][1] == out_tid else -1)
                                if other_b >= 0 and ts[other_b]["const"] is not None and ts[other_b]["shape"] == (ts[x]["shape"][-1],):
                                    beta_tid = other_b
                                    out_tid = a_b["outs"][0]
                                    end_idx = i + 8
                    ops3.append({
                        "op": "FUSED_LAYERNORM",
                        "ins": [x, gamma_tid, beta_tid],
                        "outs": [out_tid],
                        "opt": {"eps": float(eps_c.item())},
                    })
                    i = end_idx + 1
                    continue
        ops3.append(ops2[i])
        i += 1

    # 4. Backward DCE from sg_out
    if is_dynamic:
        return ops3
    needed = set(sg_out)
    kept = []
    for op in reversed(ops3):
        if any(o in needed for o in op["outs"]):
            kept.append(op)
            for t in op["ins"]:
                if t >= 0:
                    needed.add(t)
    kept.reverse()
    return kept


def compile_graph(name, path, input_overrides=None, is_dynamic=False):
    ts, sg_in, sg_out, raw_ops = load_full_tflite(path)
    pairs = pair_states(ts, sg_in, sg_out, raw_ops)
    ts, folded_ops = propagate_and_fold(ts, sg_in, sg_out, raw_ops, input_overrides, is_dynamic=is_dynamic)
    opt_ops = fuse_and_dce(ts, sg_in, sg_out, folded_ops, is_dynamic=is_dynamic)

    # Identify live tensors referenced by sg_in, sg_out, pairs, vars, or ops
    live_set = set(sg_in) | set(sg_out)
    for ii, oi in pairs:
        live_set.add(ii); live_set.add(oi)
    for tid, t in enumerate(ts):
        if t["is_var"]:
            live_set.add(tid)
    for op in opt_ops:
        for tid in op["ins"] + op["outs"]:
            if tid >= 0:
                live_set.add(tid)

    old_to_new = {old: new for new, old in enumerate(sorted(live_set))}
    live_ts = [ts[old] for old in sorted(live_set)]
    new_in = [old_to_new[x] for x in sg_in]
    new_out = [old_to_new[x] for x in sg_out]
    new_pairs = [(old_to_new[ii], old_to_new[oi]) for ii, oi in pairs]
    new_ops = [{
        "op": op["op"],
        "ins": [old_to_new[x] if x >= 0 else -1 for x in op["ins"]],
        "outs": [old_to_new[x] for x in op["outs"]],
        "opt": op["opt"],
    } for op in opt_ops]

    # Arena allocation for static graphs
    state_in_set = {ii for ii, _ in new_pairs}
    state_out_set = {oi for _, oi in new_pairs}
    var_set = {tid for tid, t in enumerate(live_ts) if t["is_var"]}
    io_set = set(new_in) | set(new_out)

    state_arena_bytes = 0
    state_entries = []
    for ii, oi in new_pairs:
        t = live_ts[ii]
        numel = int(np.prod(t["shape"])) if t["shape"] else 1
        nb = numel * DT_BYTES[DTYPE_STR_TO_ID[t["type"]]]
        state_arena_bytes = (state_arena_bytes + 63) & ~63
        state_entries.append((ii, oi, state_arena_bytes, nb))
        state_arena_bytes += nb

    var_entries = []
    for tid in sorted(var_set):
        t = live_ts[tid]
        numel = int(np.prod(t["shape"])) if t["shape"] else 1
        nb = numel * DT_BYTES[DTYPE_STR_TO_ID[t["type"]]]
        state_arena_bytes = (state_arena_bytes + 63) & ~63
        var_entries.append((tid, state_arena_bytes, nb))
        state_arena_bytes += nb
    if state_arena_bytes == 0:
        state_arena_bytes = 64

    scratch_bytes = 0
    arena_off = [0] * len(live_ts)
    if not is_dynamic:
        # Fixed dedicated slots for non-state inputs and all outputs
        for tid in sorted((io_set - state_in_set - var_set)):
            if live_ts[tid]["const"] is not None:
                continue
            numel = int(np.prod(live_ts[tid]["shape"])) if live_ts[tid]["shape"] else 1
            nb = numel * DT_BYTES[DTYPE_STR_TO_ID[live_ts[tid]["type"]]]
            scratch_bytes = (scratch_bytes + 63) & ~63
            arena_off[tid] = scratch_bytes
            scratch_bytes += nb

        # Interval coloring for internal activations
        first_op = {}
        last_op = {}
        for oidx, op in enumerate(new_ops):
            for tid in op["ins"] + op["outs"]:
                if tid < 0 or live_ts[tid]["const"] is not None:
                    continue
                if tid in io_set or tid in state_in_set or tid in state_out_set or tid in var_set:
                    continue
                if tid not in first_op:
                    first_op[tid] = oidx
                last_op[tid] = oidx

        base_scratch = (scratch_bytes + 63) & ~63
        max_rel = 0
        active = []  # (end_op, off, size)
        free_blocks = []  # (off, size)
        for tid in sorted(first_op, key=lambda x: first_op[x]):
            s_op = first_op[tid]
            still = []
            for end_o, boff, bsz in active:
                if end_o < s_op:
                    free_blocks.append((boff, bsz))
                else:
                    still.append((end_o, boff, bsz))
            active = still

            numel = int(np.prod(live_ts[tid]["shape"])) if live_ts[tid]["shape"] else 1
            nb = ((numel * DT_BYTES[DTYPE_STR_TO_ID[live_ts[tid]["type"]]]) + 63) & ~63
            picked = None
            best_idx = -1
            for fi, (foff, fsz) in enumerate(free_blocks):
                if fsz >= nb and (picked is None or fsz < free_blocks[best_idx][1]):
                    picked = foff
                    best_idx = fi
            if best_idx >= 0:
                foff, fsz = free_blocks.pop(best_idx)
                arena_off[tid] = base_scratch + foff
                active.append((last_op[tid], foff, fsz))
            else:
                arena_off[tid] = base_scratch + max_rel
                active.append((last_op[tid], max_rel, nb))
                max_rel += nb
        scratch_bytes = max(base_scratch + max_rel, 64)

    domain_idx = 0xFF
    for slot_i, tid in enumerate(new_in):
        if live_ts[tid]["name"] == "domain_id":
            domain_idx = slot_i
            break

    print(f"  {name:14s}: ops {len(raw_ops):4d} -> {len(new_ops):4d} | "
          f"tensors {len(ts):4d} -> {len(live_ts):4d} | scratch={scratch_bytes/1024:.1f}KB states={state_arena_bytes/1024:.1f}KB")

    return {
        "name": name, "is_dynamic": int(is_dynamic), "domain_idx": domain_idx,
        "tensors": live_ts, "in_tids": new_in, "out_tids": new_out,
        "state_entries": state_entries, "var_entries": var_entries,
        "ops": new_ops, "arena_off": arena_off,
        "scratch_bytes": scratch_bytes, "state_arena_bytes": state_arena_bytes,
    }


def make_meta_graph(name, tensors_dict):
    live_ts = []
    for tname, arr in tensors_dict.items():
        dt_id = NP_TO_DT[arr.dtype]
        tp = next(k for k, v in DTYPE_STR_TO_ID.items() if v == dt_id)
        live_ts.append({
            "shape": tuple(arr.shape), "type": tp, "name": tname,
            "scales": np.zeros((0,), dtype=np.float32), "qdim": 0, "is_var": False,
            "const": np.ascontiguousarray(arr),
        })
    return {
        "name": name, "is_dynamic": 0, "domain_idx": 0xFF,
        "tensors": live_ts, "in_tids": [], "out_tids": [],
        "state_entries": [], "var_entries": [], "ops": [],
        "arena_off": [0] * len(live_ts), "scratch_bytes": 64, "state_arena_bytes": 64,
    }


def write_conch_bin(graphs, out_path):
    blobs = []
    blob_map = {}

    def add_blob(arr):
        if arr is None:
            return 0xFFFFFFFF
        raw = np.ascontiguousarray(arr).tobytes()
        if not raw:
            return 0xFFFFFFFF
        h = hashlib.sha256(raw).digest()
        if h in blob_map:
            return blob_map[h]
        bid = len(blobs)
        blob_map[h] = bid
        blobs.append(raw)
        return bid

    for g in graphs:
        g["t_meta"] = []
        for tid, t in enumerate(g["tensors"]):
            bid = add_blob(t["const"])
            sc_bid = add_blob(t["scales"]) if len(t["scales"]) > 0 else 0xFFFFFFFF
            qmode = 0
            if sc_bid != 0xFFFFFFFF:
                qmode = 1 if len(t["scales"]) == 1 else (3 if t["qdim"] == 3 else 2)
            dims = list(t["shape"]) + [1] * (MAX_DIMS - len(t["shape"]))
            g["t_meta"].append((
                DTYPE_STR_TO_ID[t["type"]], len(t["shape"]),
                1 if t["const"] is not None else 0, qmode,
                dims[:MAX_DIMS], bid, sc_bid, g["arena_off"][tid]
            ))

    g_payloads = []
    for g in graphs:
        buf = bytearray()
        for dt, nd, ic, qm, dims, bid, sbid, aoff in g["t_meta"]:
            buf.extend(struct.pack("<BBBB6iIII", dt, nd, ic, qm, *dims, bid, sbid, aoff))
        for tid in g["in_tids"]: buf.extend(struct.pack("<H", tid))
        for tid in g["out_tids"]: buf.extend(struct.pack("<H", tid))
        for ii, oi, off, nb in g["state_entries"]: buf.extend(struct.pack("<HHII", ii, oi, off, nb))
        for tid, off, nb in g["var_entries"]: buf.extend(struct.pack("<HII", tid, off, nb))

        io_pool = []
        op_recs = bytearray()
        for op in g["ops"]:
            io_start = len(io_pool)
            for t in op["ins"]: io_pool.append(NO_TID if t < 0 else t)
            for t in op["outs"]: io_pool.append(t)
            p = [0] * 8
            opt, nm = op["opt"], op["op"]
            if nm in ("ADD", "SUB", "MUL", "DIV"): p[0] = ACT_MAP.get(opt.get("act", "NONE"), 0)
            elif nm == "CAST": p[0] = DTYPE_STR_TO_ID[g["tensors"][op["outs"][0]]["type"]]
            elif nm in ("MEAN", "SUM", "REDUCE_ALL"): p[0] = int(opt.get("keep_dims", 0))
            elif nm == "FULLY_CONNECTED":
                p[0] = ACT_MAP.get(opt.get("act", "NONE"), 0)
                p[1] = int(opt.get("keep_nd", 0))
                p[2] = int(opt.get("asym_q", 0))
            elif nm == "BATCH_MATMUL":
                p[0], p[1] = int(opt.get("adj_x", 0)), int(opt.get("adj_y", 0))
            elif nm == "DEPTHWISE_CONV_2D":
                p[0] = PAD_MAP[opt.get("pad", "VALID")]
                p[1], p[2], p[3] = opt.get("sw", 1), opt.get("sh", 1), opt.get("dm", 1)
                p[4] = ACT_MAP.get(opt.get("act", "NONE"), 0)
                p[5], p[6] = opt.get("dw", 1), opt.get("dh", 1)
            elif nm in ("MAX_POOL_2D", "AVERAGE_POOL_2D"):
                p[0] = PAD_MAP[opt.get("pad", "SAME")]
                p[1], p[2], p[3], p[4] = opt.get("sw", 1), opt.get("sh", 1), opt.get("fw", 1), opt.get("fh", 1)
                p[5] = ACT_MAP.get(opt.get("act", "NONE"), 0)
            elif nm in ("LSTM", "UNIDIRECTIONAL_SEQUENCE_LSTM"):
                p[0] = struct.unpack("<i", struct.pack("<f", float(opt.get("cell_clip", 0.0))))[0]
                p[1] = struct.unpack("<i", struct.pack("<f", float(opt.get("proj_clip", 0.0))))[0]
                p[2] = int(opt.get("time_major", 1))
            elif nm in ("GATHER", "GATHER_F32"):
                p[0], p[1] = opt.get("axis", 0), opt.get("batch_dims", 0)
            elif nm == "ONE_HOT": p[0] = opt.get("axis", -1)
            elif nm == "CONCATENATION": p[0] = opt.get("axis", 0)
            elif nm in ("SPLIT", "SPLIT_V"): p[0] = opt.get("num_splits", len(op["outs"]))
            elif nm == "STRIDED_SLICE":
                p[0], p[1], p[2], p[3], p[4] = opt.get("bm", 0), opt.get("em", 0), opt.get("ell", 0), opt.get("na", 0), opt.get("sa", 0)
            elif nm == "PACK": p[0], p[1] = opt.get("count", 0), opt.get("axis", 0)
            elif nm == "CUMSUM": p[0], p[1] = int(opt.get("exclusive", 0)), int(opt.get("reverse", 0))
            elif nm == "FUSED_LAYERNORM": p[0] = struct.unpack("<i", struct.pack("<f", float(opt.get("eps", 1e-6))))[0]
            elif nm == "L2_NORMALIZATION": p[0] = ACT_MAP.get(opt.get("act", "NONE"), 0)
            elif nm == "UNPACK": p[0], p[1] = opt.get("num", len(op["outs"])), opt.get("axis", 0)
            elif nm == "REVERSE_SEQUENCE": p[0], p[1] = opt.get("seq_dim", 0), opt.get("batch_dim", 0)

            op_recs.extend(struct.pack("<HBBH8i", OP_IDS[nm], len(op["ins"]), len(op["outs"]), io_start, *p))

        buf.extend(op_recs)
        for tid in io_pool: buf.extend(struct.pack("<H", tid))
        g["io_pool_len"] = len(io_pool)
        g_payloads.append(bytes(buf))

    header_sz, blob_tbl_sz, g_hdr_sz = 16, len(blobs) * 16, len(graphs) * 68
    cur = (header_sz + blob_tbl_sz + g_hdr_sz + 63) & ~63

    blob_offs = []
    for raw in blobs:
        cur = (cur + 63) & ~63
        blob_offs.append((cur, len(raw)))
        cur += len(raw)

    g_offs = []
    for pl in g_payloads:
        cur = (cur + 63) & ~63
        g_offs.append((cur, len(pl)))
        cur += len(pl)

    out = bytearray(cur)
    struct.pack_into("<8sII", out, 0, b"CNCHBIN4", len(blobs), len(graphs))
    pos = header_sz
    for off, sz in blob_offs:
        struct.pack_into("<QQ", out, pos, off, sz); pos += 16
    for g, (goff, gsz) in zip(graphs, g_offs):
        nm_b = g["name"].encode("ascii")[:31]
        struct.pack_into("<32sBBHHHHHHIIQI", out, pos, nm_b, g["is_dynamic"], g["domain_idx"],
                         len(g["tensors"]), len(g["ops"]), len(g["in_tids"]), len(g["out_tids"]),
                         len(g["state_entries"]), len(g["var_entries"]), g["scratch_bytes"],
                         g["state_arena_bytes"], goff, g["io_pool_len"])
        pos += 68
    for raw, (off, _) in zip(blobs, blob_offs): out[off:off + len(raw)] = raw
    for pl, (off, _) in zip(g_payloads, g_offs): out[off:off + len(pl)] = pl

    with open(out_path, "wb") as f:
        f.write(out)
    print(f"\nWrote {out_path} ({len(out)/(1024*1024):.2f} MB; {len(blobs)} unique blobs)")


class SquashFSv4:
    """Minimal stdlib-only SquashFS v4.0 reader (gzip / lzma / xz / uncompressed)."""
    def __init__(self, f):
        self.f = f
        f.seek(0)
        sb = f.read(96)
        (magic, _, _, self.blk_sz, self.frags, self.comp, _, self.flags, _,
         maj, min_, self.root_ino, _, _, _, self.ino_tbl, self.dir_tbl,
         self.frag_tbl, _) = struct.unpack("<IIIIIHHHHHHQQQQQQQQ", sb)
        if magic != 0x73717368 or maj != 4:
            raise ValueError("Not a SquashFS v4.0 image")
        if self.comp not in (1, 2, 4):
            if self.comp == 6:
                try:
                    from compression import zstd as _zstd  # Python 3.14+
                    self._zstd = _zstd
                except ImportError:
                    raise RuntimeError("zstd_unsupported")
            else:
                raise RuntimeError(f"Unsupported SquashFS compression id {self.comp}")
        self._meta_cache = {}
        self._frag_cache = {}
        self.frag_entries = self._load_fragments()

    def _decomp(self, raw):
        if self.comp == 1:
            return zlib.decompress(raw)
        if self.comp == 2:
            return lzma.decompress(raw, format=lzma.FORMAT_ALONE)
        if self.comp == 4:
            return lzma.decompress(raw)
        if self.comp == 6:
            return self._zstd.decompress(raw)
        return raw

    def _read_meta_blk(self, abs_off):
        if abs_off in self._meta_cache:
            return self._meta_cache[abs_off]
        self.f.seek(abs_off)
        hdr = struct.unpack("<H", self.f.read(2))[0]
        sz = hdr & 0x7FFF
        uncomp = bool(hdr & 0x8000)
        raw = self.f.read(sz)
        dec = raw if uncomp else self._decomp(raw)
        res = (dec, abs_off + 2 + sz)
        self._meta_cache[abs_off] = res
        return res

    def _read_meta(self, tbl_start, blk_rel, off, nbytes):
        out = bytearray()
        cur_abs = tbl_start + blk_rel
        cur_off = off
        while len(out) < nbytes:
            blk, nxt = self._read_meta_blk(cur_abs)
            take = min(nbytes - len(out), len(blk) - cur_off)
            if take > 0:
                out.extend(blk[cur_off:cur_off + take])
            if cur_off + take >= len(blk):
                cur_abs = nxt
                cur_off = 0
            else:
                cur_off += take
        return bytes(out), (cur_abs - tbl_start), cur_off

    def _load_fragments(self):
        if self.frags == 0 or self.frag_tbl == 0xFFFFFFFFFFFFFFFF:
            return []
        n_ptrs = (self.frags + 511) // 512
        self.f.seek(self.frag_tbl)
        ptrs = struct.unpack(f"<{n_ptrs}Q", self.f.read(8 * n_ptrs))
        entries = []
        for p in ptrs:
            cnt = min(512, self.frags - len(entries))
            raw, _, _ = self._read_meta(p, 0, 0, cnt * 16)
            for i in range(cnt):
                start, sraw, _ = struct.unpack_from("<QII", raw, i * 16)
                entries.append((start, sraw & 0xFFFFFF, bool(sraw & (1 << 24))))
        return entries

    def _read_frag_blk(self, frag_idx):
        if frag_idx not in self._frag_cache:
            start, sz, uncomp = self.frag_entries[frag_idx]
            self.f.seek(start)
            raw = self.f.read(sz)
            self._frag_cache[frag_idx] = raw if uncomp else self._decomp(raw)
        return self._frag_cache[frag_idx]

    def extract_all(self, out_dir, wanted_suffixes=(
        ".tflite", ".mean_stddev", ".syms.compact", ".endpointer_portable_lstm_model",
        ".scd.encoder", ".scd.decoder", ".scd.joint_model", ".scd.syms",
        "application_params_langid_stream_multiclass_ONDEVICE",
        "SODA_V2_acoustic_meanstddev_vector", "SODA_V2_vocabulary.syms",
    )):
        def walk(ino_ref, rel_path):
            blk_rel = (ino_ref >> 16) & 0xFFFFFFFF
            off = ino_ref & 0xFFFF
            hdr, blk2, off2 = self._read_meta(self.ino_tbl, blk_rel, off, 16)
            itype, _, _, _, _, _ = struct.unpack("<HHHHII", hdr)

            if itype in (1, 8):  # basic_dir / ext_dir
                if itype == 1:
                    raw, _, _ = self._read_meta(self.ino_tbl, blk2, off2, 16)
                    dir_blk, _, fsz, doff, _ = struct.unpack("<IIHHI", raw)
                else:
                    raw, _, _ = self._read_meta(self.ino_tbl, blk2, off2, 24)
                    _, fsz, dir_blk, _, _, doff, _ = struct.unpack("<IIIIHHI", raw)
                dlen = max(0, fsz - 3)
                dbytes, _, _ = self._read_meta(self.dir_tbl, dir_blk, doff, dlen)
                pos = 0
                while pos < len(dbytes):
                    cnt_m1, start_blk, _ = struct.unpack_from("<III", dbytes, pos)
                    pos += 12
                    for _ in range(cnt_m1 + 1):
                        e_off, _, _, nsz_m1 = struct.unpack_from("<HhHH", dbytes, pos)
                        pos += 8
                        nm = dbytes[pos:pos + nsz_m1 + 1].decode("utf-8", "replace")
                        pos += nsz_m1 + 1
                        walk((start_blk << 16) | e_off, f"{rel_path}/{nm}" if rel_path else nm)
            elif itype in (2, 9):  # basic_file / ext_file
                if wanted_suffixes and not rel_path.endswith(wanted_suffixes):
                    return
                if itype == 2:
                    raw, blk3, off3 = self._read_meta(self.ino_tbl, blk2, off2, 16)
                    blk_start, frag_idx, blk_off, fsize = struct.unpack("<IIII", raw)
                else:
                    raw, blk3, off3 = self._read_meta(self.ino_tbl, blk2, off2, 40)
                    blk_start, fsize, _, _, frag_idx, blk_off, _ = struct.unpack("<QQQIIII", raw)

                has_frag = (frag_idx != 0xFFFFFFFF)
                n_blks = (fsize // self.blk_sz) if has_frag else ((fsize + self.blk_sz - 1) // self.blk_sz)
                bs_raw, _, _ = self._read_meta(self.ino_tbl, blk3, off3, n_blks * 4)
                blk_sizes = struct.unpack(f"<{n_blks}I", bs_raw) if n_blks else ()

                clean_rel = rel_path[5:] if rel_path.startswith("root/") else rel_path
                dst_path = os.path.join(out_dir, clean_rel)
                os.makedirs(os.path.dirname(dst_path), exist_ok=True)
                rem = fsize
                cur_pos = blk_start
                with open(dst_path, "wb") as wf:
                    for bs in blk_sizes:
                        take = min(self.blk_sz, rem)
                        if bs == 0:
                            wf.write(b"\x00" * take)
                        else:
                            sz = bs & 0xFFFFFF
                            uncomp = bool(bs & (1 << 24))
                            self.f.seek(cur_pos)
                            raw_b = self.f.read(sz)
                            cur_pos += sz
                            wf.write((raw_b if uncomp else self._decomp(raw_b))[:take])
                        rem -= take
                    if has_frag and rem > 0:
                        fb = self._read_frag_blk(frag_idx)
                        wf.write(fb[blk_off:blk_off + rem])

        walk(self.root_ino, "")


def ensure_models_present(model_dir, url=DLC_URL):
    e2e = os.path.join(model_dir, "endtoendmodel")
    if os.path.exists(os.path.join(e2e, "large-encoder.tflite")):
        return
    if os.path.exists(os.path.join(model_dir, "large-encoder.tflite")):
        return

    os.makedirs(model_dir, exist_ok=True)
    img_path = os.path.join(model_dir, "dlc.img")
    if not os.path.exists(img_path):
        print(f"Downloading SODA model image from {url} ...")
        req = urllib.request.Request(url, headers={"User-Agent": "gasr-export/1.0"})
        with urllib.request.urlopen(req) as resp, open(img_path, "wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 1024)

    # Handle optional gzip wrapper on scaled DLC downloads
    with open(img_path, "rb") as f:
        magic = f.read(4)
    sq_path = img_path
    tmp_sq = None
    if magic[:2] == b"\x1f\x8b":
        print("Decompressing gzip-wrapped dlc.img ...")
        tmp_sq = img_path + ".sqfs"
        with gzip.open(img_path, "rb") as gf, open(tmp_sq, "wb") as out:
            shutil.copyfileobj(gf, out, length=1024 * 1024)
        sq_path = tmp_sq

    print(f"Unpacking SquashFS -> {model_dir} ...")
    try:
        with open(sq_path, "rb") as sf:
            SquashFSv4(sf).extract_all(model_dir)
    except RuntimeError as e:
        if str(e) == "zstd_unsupported" and shutil.which("unsquashfs"):
            subprocess.check_call(["unsquashfs", "-f", "-d", model_dir, sq_path])
            root_sub = os.path.join(model_dir, "root")
            if os.path.isdir(os.path.join(root_sub, "endtoendmodel")):
                for item in os.listdir(root_sub):
                    shutil.move(os.path.join(root_sub, item), os.path.join(model_dir, item))
                os.rmdir(root_sub)
        else:
            raise
    finally:
        if tmp_sq and os.path.exists(tmp_sq):
            os.unlink(tmp_sq)


def maybe_export_vocabs(e2e_dir):
    try:
        import marisa_trie
    except ImportError:
        return
    for name in ("large.syms.compact", "large_natcon.syms.compact"):
        src = os.path.join(e2e_dir, name)
        dst = os.path.join(e2e_dir, name.replace(".syms.compact", ".vocab.bin"))
        if os.path.exists(src) and not os.path.exists(dst):
            with open(src, "rb") as f:
                sdata = f.read()
            magic_off = sdata.find(b"We love Marisa.\x00")
            perm = np.frombuffer(sdata[-8192:], dtype="<u2") - 1
            with tempfile.NamedTemporaryFile(suffix=".marisa", delete=False) as tf:
                tf.write(sdata[magic_off:-8192])
                tmp = tf.name
            try:
                trie = marisa_trie.Trie()
                trie.load(tmp)
            finally:
                os.unlink(tmp)
            syms = [trie.restore_key(int(perm[s])).encode("utf-8") for s in range(4096)]
            offsets, pool = [0], bytearray()
            for s in syms:
                pool.extend(s); pool.append(0); offsets.append(len(pool))
            with open(dst, "wb") as out:
                out.write(b"CNCHVOC1")
                out.write(struct.pack("<I", len(syms)))
                out.write(struct.pack(f"<{len(offsets)}I", *offsets))
                out.write(pool)
            print(f"Wrote {dst} ({len(syms)} syms)")


def _read_pb_varint(buf, pos):
    val, shift = 0, 0
    while True:
        b = buf[pos]; pos += 1
        val |= (b & 0x7f) << shift
        if not (b & 0x80): return val, pos
        shift += 7


def _parse_pb_flat(buf):
    pos, out = 0, []
    while pos < len(buf):
        tag, pos = _read_pb_varint(buf, pos)
        fn, wt = tag >> 3, tag & 7
        if wt == 0: val, pos = _read_pb_varint(buf, pos); out.append((fn, val))
        elif wt == 2: ln, pos = _read_pb_varint(buf, pos); out.append((fn, buf[pos:pos + ln])); pos += ln
        elif wt == 1: out.append((fn, buf[pos:pos + 8])); pos += 8
        elif wt == 5: out.append((fn, buf[pos:pos + 4])); pos += 4
        else: raise ValueError(f"Unsupported wire type {wt}")
    return out


def _load_pb_mean_invstd(path, dim):
    with open(path, "rb") as f:
        fields = _parse_pb_flat(f.read())
    f1 = b"".join(v for k, v in fields if k == 1 and isinstance(v, bytes))
    f2 = b"".join(v for k, v in fields if k == 2 and isinstance(v, bytes))
    m = np.frombuffer(f1, dtype="<f4")[:dim].copy()
    s = np.frombuffer(f2, dtype="<f4")[:dim].copy()
    inv = np.where(s != 0.0, 1.0 / s, 1.0).astype(np.float32)
    return np.concatenate([m, inv]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description="Download/unpack SODA en_us models and compile to conch_en_us.bin")
    ap.add_argument("model_dir", help="Target SODAModels/ directory (downloaded & unpacked if missing)")
    ap.add_argument("-o", "--output", default=None, help="Output .bin path (default: <model_dir>/conch_en_us.bin)")
    ap.add_argument("--chunks", default="1,2,4,8", help="Comma-separated chunk_T variants to compile (default: 1,2,4,8)")
    ap.add_argument("--url", default=DLC_URL, help="Override ChromeOS SODA dlc.img URL")
    args = ap.parse_args()

    chunks = [int(x) for x in args.chunks.split(",") if x.strip()]
    mdir = os.path.abspath(args.model_dir)
    ensure_models_present(mdir, url=args.url)
    e2e = os.path.join(mdir, "endtoendmodel") if os.path.isdir(os.path.join(mdir, "endtoendmodel")) else mdir
    maybe_export_vocabs(e2e)

    graphs = []
    print("Compiling SODA models -> CNCHBIN4:")
    for t in chunks:
        graphs.append(compile_graph(f"enc1_t{t}", os.path.join(e2e, "large-encoder.tflite"), {0: (1, t, 1024)}))
    for t in chunks:
        graphs.append(compile_graph(f"casc_t{t}", os.path.join(e2e, "large-cascaded_encoder.tflite"), {0: (1, t, 384)}))

    graphs.append(compile_graph("dec1", os.path.join(e2e, "large-decoder.tflite")))
    graphs.append(compile_graph("joint1", os.path.join(e2e, "large-joint_posterior.tflite")))
    graphs.append(compile_graph("dec2", os.path.join(e2e, "large-decoder_1.tflite")))
    graphs.append(compile_graph("joint2", os.path.join(e2e, "large-joint_posterior_1.tflite")))
    graphs.append(compile_graph("prior2", os.path.join(e2e, "large-joint_prior_1.tflite")))

    for name, rel, dyn in [
        ("prior1", os.path.join(e2e, "large-joint_prior.tflite"), False),
        ("joint_aux", os.path.join(e2e, "large-joint_aux.tflite"), False),
        ("rescore_ac", os.path.join(e2e, "large-rank_candidates_acoustic.tflite"), True),
        ("rescore_lm", os.path.join(e2e, "large-rank_candidates.tflite"), False),
        ("enhancer", os.path.join(mdir, "enhancer/VOICE_CLEANER_20230925_VOICE_CLEANER.tflite"), False),
        ("ep", os.path.join(mdir, "acousticmodel/SODA_LARGE_DICTATION_EP_UNIFIED_FRONTEND.endpointer_portable_lstm_model"), False),
        ("speakerid", os.path.join(mdir, "voice_match/SODA_speakerid.tflite"), False),
        ("diar_spk", os.path.join(mdir, "voice_match/DIARIZATION_speakerid.tflite"), False),
        ("langid", os.path.join(mdir, "langid/ONDEVICE_langid.tflite"), False),
        ("scd_enc", os.path.join(mdir, "diarization/SODA_SPEAKER_TURN.scd.encoder"), False),
        ("scd_dec", os.path.join(mdir, "diarization/SODA_SPEAKER_TURN.scd.decoder"), False),
        ("scd_joint", os.path.join(mdir, "diarization/SODA_SPEAKER_TURN.scd.joint_model"), False),
        ("mm_ac", os.path.join(mdir, "magic_mic/SODA_V2_acoustic_model.int8.tflite"), False),
        ("mm_comb", os.path.join(mdir, "magic_mic/SODA_V2_model.int8.tflite"), False),
    ]:
        if os.path.exists(rel):
            graphs.append(compile_graph(name, rel, is_dynamic=dyn))

    # Pack auxiliary metadata tables inside conch_en_us.bin (zero external runtime files)
    lid_p = os.path.join(mdir, "langid/application_params_langid_stream_multiclass_ONDEVICE")
    if os.path.exists(lid_p):
        lmap = {}
        with open(lid_p, "rb") as f:
            for fn, raw in _parse_pb_flat(f.read()):
                if fn == 2 and isinstance(raw, bytes):
                    sub = dict(_parse_pb_flat(raw))
                    lmap[int(sub[2])] = sub[1].decode("utf-8", errors="replace")
        pool = bytearray()
        for idx in range(79):
            s = lmap.get(idx, f"id{idx}").encode("utf-8")
            pool.extend(s); pool.append(0)
        graphs.append(make_meta_graph("meta_langid", {"langs": np.frombuffer(bytes(pool), dtype=np.uint8)}))

    scd_ms = os.path.join(mdir, "diarization/SODA_SPEAKER_TURN.scd.mean_stddev")
    scd_sy = os.path.join(mdir, "diarization/SODA_SPEAKER_TURN.scd.syms")
    if os.path.exists(scd_ms) and os.path.exists(scd_sy):
        stats = _load_pb_mean_invstd(scd_ms, 512)
        sym_map = {}
        with open(scd_sy, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    k, v = line.strip().split("\t")
                    sym_map[int(v)] = k
        max_id = max(sym_map.keys()) if sym_map else 0
        pool = bytearray()
        for i in range(max_id + 1):
            pool.extend(sym_map.get(i, f"<{i}>").encode("utf-8")); pool.append(0)
        graphs.append(make_meta_graph("meta_scd", {
            "stats": stats,
            "syms": np.frombuffer(bytes(pool), dtype=np.uint8),
        }))

    mm_ms = os.path.join(mdir, "magic_mic/SODA_V2_acoustic_meanstddev_vector")
    mm_sy = os.path.join(mdir, "magic_mic/SODA_V2_vocabulary.syms")
    if os.path.exists(mm_ms) and os.path.exists(mm_sy):
        stats = _load_pb_mean_invstd(mm_ms, 40)
        words = []
        with open(mm_sy, "rb") as f:
            vd = f.read()
        if struct.unpack_from("<i", vd, 0)[0] == 2125658996:
            off = 8 + struct.unpack_from("<i", vd, 4)[0]
            _, nsyms = struct.unpack_from("<qq", vd, off); off += 16
            for _ in range(nsyms):
                sl = struct.unpack_from("<i", vd, off)[0]; off += 4
                sym_b = vd[off:off + sl]; off += sl
                key = struct.unpack_from("<q", vd, off)[0]; off += 8
                words.append((sym_b, int(key)))
        words.sort(key=lambda kv: kv[0])
        wpool = bytearray()
        woffs = np.zeros((len(words),), dtype=np.int32)
        wids = np.zeros((len(words),), dtype=np.int64)
        for i, (wb, wid) in enumerate(words):
            woffs[i] = len(wpool)
            wpool.extend(wb); wpool.append(0)
            wids[i] = wid
        graphs.append(make_meta_graph("meta_mm", {
            "stats": stats,
            "words": np.frombuffer(bytes(wpool), dtype=np.uint8),
            "offs": woffs,
            "ids": wids,
        }))

    out_path = args.output or os.path.join(mdir, "conch_en_us.bin")
    write_conch_bin(graphs, out_path)


if __name__ == "__main__":
    main()
