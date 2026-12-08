#!/usr/bin/env python3
import argparse
import os
import struct
from collections import Counter, defaultdict

BUILTIN_OPS = {
    0: "ADD", 1: "AVERAGE_POOL_2D", 2: "CONCATENATION", 3: "CONV_2D",
    4: "DEPTHWISE_CONV_2D", 5: "DEPTH_TO_SPACE", 6: "DEQUANTIZE",
    7: "EMBEDDING_LOOKUP", 8: "FLOOR", 9: "FULLY_CONNECTED",
    10: "HASHTABLE_LOOKUP", 11: "L2_NORMALIZATION", 12: "L2_POOL_2D",
    13: "LOCAL_RESPONSE_NORMALIZATION", 14: "LOGISTIC", 15: "LSH_PROJECTION",
    16: "LSTM", 17: "MAX_POOL_2D", 18: "MUL", 19: "RELU",
    20: "RELU_N1_TO_1", 21: "RELU6", 22: "RESHAPE", 23: "RESIZE_BILINEAR",
    24: "RNN", 25: "SOFTMAX", 26: "SPACE_TO_DEPTH", 27: "SVDF", 28: "TANH",
    29: "CONCAT_EMBEDDINGS", 30: "SKIP_GRAM", 31: "CALL", 32: "CUSTOM",
    33: "EMBEDDING_LOOKUP_SPARSE", 34: "PAD", 35: "UNIDIRECTIONAL_SEQUENCE_RNN",
    36: "GATHER", 37: "BATCH_TO_SPACE_ND", 38: "SPACE_TO_BATCH_ND",
    39: "TRANSPOSE", 40: "MEAN", 41: "SUB", 42: "DIV", 43: "SQUEEZE",
    44: "UNIDIRECTIONAL_SEQUENCE_LSTM", 45: "STRIDED_SLICE",
    46: "BIDIRECTIONAL_SEQUENCE_RNN", 47: "EXP", 48: "TOPK_V2", 49: "SPLIT",
    50: "LOG_SOFTMAX", 51: "DELEGATE", 52: "BIDIRECTIONAL_SEQUENCE_LSTM",
    53: "CAST", 54: "PRELU", 55: "MAXIMUM", 56: "ARG_MAX", 57: "MINIMUM",
    58: "LESS", 59: "NEG", 60: "PADV2", 61: "GREATER", 62: "GREATER_EQUAL",
    63: "LESS_EQUAL", 64: "SELECT", 65: "SLICE", 66: "SIN",
    67: "TRANSPOSE_CONV", 68: "SPARSE_TO_DENSE", 69: "TILE", 70: "EXPAND_DIMS",
    71: "EQUAL", 72: "NOT_EQUAL", 73: "LOG", 74: "SUM", 75: "SQRT",
    76: "RSQRT", 77: "SHAPE", 78: "POW", 79: "ARG_MIN", 80: "FAKE_QUANT",
    81: "REDUCE_PROD", 82: "REDUCE_MAX", 83: "PACK", 84: "LOGICAL_OR",
    85: "ONE_HOT", 86: "LOGICAL_AND", 87: "LOGICAL_NOT", 88: "UNPACK",
    89: "REDUCE_MIN", 90: "FLOOR_DIV", 91: "REDUCE_ANY", 92: "SQUARE",
    93: "ZEROS_LIKE", 94: "FILL", 95: "FLOOR_MOD", 96: "RANGE",
    97: "RESIZE_NEAREST_NEIGHBOR", 98: "LEAKY_RELU", 99: "SQUARED_DIFFERENCE",
    100: "MIRROR_PAD", 101: "ABS", 102: "SPLIT_V", 103: "UNIQUE", 104: "CEIL",
    105: "REVERSE_V2", 106: "ADD_N", 107: "GATHER_ND", 108: "COS",
    109: "WHERE", 110: "RANK", 111: "ELU", 112: "REVERSE_SEQUENCE",
    113: "MATRIX_DIAG", 114: "QUANTIZE", 115: "MATRIX_SET_DIAG",
    116: "ROUND", 117: "HARD_SWISH", 118: "IF", 119: "WHILE",
    120: "NON_MAX_SUPPRESSION_V4", 121: "NON_MAX_SUPPRESSION_V5",
    122: "SCATTER_ND", 123: "SELECT_V2", 124: "DENSIFY", 125: "SEGMENT_SUM",
    126: "BATCH_MATMUL", 127: "PLACEHOLDER_FOR_GREATER_OP_CODES",
    128: "CUMSUM", 129: "CALL_ONCE", 130: "BROADCAST_TO", 131: "RFFT2D",
    132: "CONV_3D", 133: "IMAG", 134: "REAL", 135: "COMPLEX_ABS",
    136: "HASHTABLE", 137: "HASHTABLE_FIND", 138: "HASHTABLE_IMPORT",
    139: "HASHTABLE_SIZE", 140: "REDUCE_ALL", 141: "CONV_3D_TRANSPOSE",
    142: "VAR_HANDLE", 143: "READ_VARIABLE", 144: "ASSIGN_VARIABLE",
    145: "BROADCAST_ARGS", 146: "RANDOM_STANDARD_NORMAL", 147: "BUCKETIZE",
    148: "RANDOM_UNIFORM", 149: "MULTINOMIAL", 150: "GELU",
    151: "DYNAMIC_UPDATE_SLICE", 152: "RELU_0_TO_1",
    153: "UNSORTED_SEGMENT_PROD", 154: "UNSORTED_SEGMENT_MAX",
}

TENSOR_TYPES = {
    0: "f32", 1: "f16", 2: "i32", 3: "u8", 4: "i64",
    5: "str", 6: "bool", 7: "i16", 8: "c64", 9: "i8",
}

u8 = lambda b, o: b[o]
i8 = lambda b, o: struct.unpack_from("<b", b, o)[0]
u16 = lambda b, o: struct.unpack_from("<H", b, o)[0]
u32 = lambda b, o: struct.unpack_from("<I", b, o)[0]
i32 = lambda b, o: struct.unpack_from("<i", b, o)[0]


def fb_field(buf, tbl, idx):
    vt = tbl - i32(buf, tbl)
    vlen = u16(buf, vt)
    slot = 4 + 2 * idx
    if slot >= vlen:
        return None
    foff = u16(buf, vt + slot)
    return (tbl + foff) if foff else None


def fb_str(buf, tbl, idx, default=""):
    f = fb_field(buf, tbl, idx)
    if f is None:
        return default
    s = f + u32(buf, f)
    ln = u32(buf, s)
    return buf[s + 4:s + 4 + ln].decode("utf-8", "replace")


def fb_vec_tables(buf, tbl, idx):
    f = fb_field(buf, tbl, idx)
    if f is None:
        return []
    v = f + u32(buf, f)
    cnt = u32(buf, v)
    return [v + 4 + 4 * i + u32(buf, v + 4 + 4 * i) for i in range(cnt)]


def fb_vec_scalars(buf, tbl, idx, fmt):
    f = fb_field(buf, tbl, idx)
    if f is None:
        return ()
    v = f + u32(buf, f)
    cnt = u32(buf, v)
    return struct.unpack_from(f"<{cnt}{fmt}", buf, v + 4)


def fb_scalar(buf, tbl, idx, fmt, default=0):
    f = fb_field(buf, tbl, idx)
    return struct.unpack_from(f"<{fmt}", buf, f)[0] if f is not None else default


def load_tflite_bytes(path):
    with open(path, "rb") as f:
        data = f.read()
    if data[4:8] == b"TFL3":
        return data
    if bytes(x ^ 0x1A for x in data[4:8]) == b"TFL3":
        return bytes(x ^ 0x1A for x in data)
    raise ValueError(f"{path} is not a TFL3 FlatBuffer")


def parse_model(path):
    buf = load_tflite_bytes(path)
    root = u32(buf, 0)

    opcodes = []
    for oc in fb_vec_tables(buf, root, 1):
        dep = fb_scalar(buf, oc, 0, "b", 0)
        custom = fb_str(buf, oc, 1, "")
        ver = fb_scalar(buf, oc, 2, "i", 1)
        ext = fb_scalar(buf, oc, 3, "i", 0)
        code = ext if ext != 0 else dep
        name = f"CUSTOM:{custom}" if code == 32 else BUILTIN_OPS.get(code, f"OP_{code}")
        opcodes.append((code, name, ver))

    buf_sizes = []
    for bf in fb_vec_tables(buf, root, 4):
        f = fb_field(buf, bf, 0)
        buf_sizes.append(u32(buf, f + u32(buf, f)) if f is not None else 0)

    sgs = fb_vec_tables(buf, root, 2)
    sg = sgs[0]
    tensors = []
    for t in fb_vec_tables(buf, sg, 0):
        shp = list(fb_vec_scalars(buf, t, 0, "i"))
        tp = TENSOR_TYPES.get(fb_scalar(buf, t, 1, "B", 0), "?")
        bid = fb_scalar(buf, t, 2, "I", 0)
        nm = fb_str(buf, t, 3, "")
        qf = fb_field(buf, t, 4)
        scales, zps, qdim = (), (), 0
        if qf is not None:
            qtbl = qf + u32(buf, qf)
            scales = fb_vec_scalars(buf, qtbl, 2, "f")
            zps = fb_vec_scalars(buf, qtbl, 3, "q")
            qdim = fb_scalar(buf, qtbl, 6, "i", 0)
        tensors.append({
            "shape": shp, "type": tp, "buf": bid, "buf_sz": buf_sizes[bid],
            "name": nm, "n_scales": len(scales), "zps": set(zps), "qdim": qdim,
            "is_var": fb_scalar(buf, t, 5, "B", 0),
        })

    sg_in = list(fb_vec_scalars(buf, sg, 1, "i"))
    sg_out = list(fb_vec_scalars(buf, sg, 2, "i"))

    ops = []
    for op in fb_vec_tables(buf, sg, 3):
        oc_idx = fb_scalar(buf, op, 0, "I", 0)
        ins = list(fb_vec_scalars(buf, op, 1, "i"))
        outs = list(fb_vec_scalars(buf, op, 2, "i"))
        opt_type = fb_scalar(buf, op, 3, "B", 0)
        opt_f = fb_field(buf, op, 4)
        raw_opts = ()
        if opt_f is not None:
            otbl = opt_f + u32(buf, opt_f)
            vt = otbl - i32(buf, otbl)
            vlen = u16(buf, vt)
            n_slots = max(0, (vlen - 4) // 2)
            vals = []
            for fi in range(n_slots):
                fo = u16(buf, vt + 4 + 2 * fi)
                if fo == 0:
                    vals.append(None)
                elif otbl + fo + 4 <= len(buf):
                    vals.append(i32(buf, otbl + fo))
                else:
                    vals.append(u8(buf, otbl + fo))
            raw_opts = tuple(vals)
        ops.append({
            "op": opcodes[oc_idx][1], "ver": opcodes[oc_idx][2],
            "ins": ins, "outs": outs, "opt_type": opt_type, "raw_opts": raw_opts,
        })

    return len(sgs), tensors, sg_in, sg_out, ops


def fmt_t(tensors, tid):
    if tid < 0:
        return "_"
    t = tensors[tid]
    c = "*" if t["buf"] > 0 else ("V" if t["is_var"] else "")
    q = f"(q{t['n_scales']}@{t['qdim']})" if t["n_scales"] else ""
    return f"t{tid}:{t['type']}{t['shape']}{c}{q}"


def main():
    ap = argparse.ArgumentParser(description="Inspect SODA TFLite graphs for Phase-2 C compiler")
    ap.add_argument("model_dir", help="Path to SODAModels/")
    ap.add_argument("--dump-limit", type=int, default=90, help="Max ops printed for large models (default: 90)")
    ap.add_argument("--only", default=None, help="Dump full trace for a single model filename substring")
    args = ap.parse_args()

    rel_paths = [
        "endtoendmodel/large-decoder.tflite",
        "endtoendmodel/large-joint_posterior.tflite",
        "endtoendmodel/large-joint_prior.tflite",
        "endtoendmodel/large-joint_aux.tflite",
        "endtoendmodel/large-encoder.tflite",
        "endtoendmodel/large-cascaded_encoder.tflite",
        "endtoendmodel/large-rank_candidates_acoustic.tflite",
        "endtoendmodel/large-rank_candidates.tflite",
        "enhancer/VOICE_CLEANER_20230925_VOICE_CLEANER.tflite",
        "acousticmodel/SODA_LARGE_DICTATION_EP_UNIFIED_FRONTEND.endpointer_portable_lstm_model",
    ]

    global_ops = Counter()
    op_models = defaultdict(set)
    op_opts = defaultdict(set)
    models = []

    for rp in rel_paths:
        p = os.path.join(args.model_dir, rp)
        if not os.path.exists(p):
            p2 = os.path.join(args.model_dir, os.path.basename(rp))
            if not os.path.exists(p2):
                continue
            p = p2
        if args.only and args.only not in rp:
            continue
        n_sg, tensors, sg_in, sg_out, ops = parse_model(p)
        models.append((rp, n_sg, tensors, sg_in, sg_out, ops))
        for o in ops:
            global_ops[o["op"]] += 1
            op_models[o["op"]].add(os.path.basename(rp))
            op_opts[o["op"]].add((o["ver"], o["opt_type"], o["raw_opts"]))

    print("=== 1. GLOBAL UNIQUE OPCODES ===")
    for op, cnt in global_ops.most_common():
        print(f"  {op:28s} count={cnt:4d}  models={len(op_models[op]):2d}  opts_variants={len(op_opts[op])}")

    print("\n=== 2. MODEL SUMMARIES ===")
    for rp, n_sg, tensors, sg_in, sg_out, ops in models:
        dtypes = Counter(t["type"] for t in tensors)
        non_zero_zp = sorted({z for t in tensors for z in t["zps"] if z != 0})
        has_var = any(t["is_var"] for t in tensors)
        print(f"  {rp}: subgraphs={n_sg}, ops={len(ops)}, in={len(sg_in)}, out={len(sg_out)}, "
              f"dtypes={dict(dtypes)}, nonzero_zp={non_zero_zp}, vars={has_var}")

    print("\n=== 3. OP TRACES ===")
    for rp, _, tensors, sg_in, sg_out, ops in models:
        print(f"\n--- {rp} (ops={len(ops)}) ---")
        print(f"  IN : {[fmt_t(tensors, i) for i in sg_in[:4]]} (+{max(0, len(sg_in)-4)} more)")
        print(f"  OUT: {[fmt_t(tensors, i) for i in sg_out[:4]]} (+{max(0, len(sg_out)-4)} more)")
        limit = len(ops) if (args.only or len(ops) <= args.dump_limit) else args.dump_limit
        for idx in range(limit):
            o = ops[idx]
            ins = ", ".join(fmt_t(tensors, i) for i in o["ins"])
            outs = ", ".join(fmt_t(tensors, i) for i in o["outs"])
            opt_s = f" opt(t{o['opt_type']}{o['raw_opts']})" if o["raw_opts"] else ""
            print(f"  #{idx:3d} {o['op']}(v{o['ver']}){opt_s}: ({ins}) -> ({outs})")
        if limit < len(ops):
            print(f"  ... ({len(ops) - limit} more ops; run with --only {os.path.basename(rp)} to inspect)")


if __name__ == "__main__":
    main()
