#!/usr/bin/env python3
import os
import struct
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inspect_tflite as it  # reuses parse_model / load_tflite_bytes

it.TENSOR_TYPES.update({10: "f64", 12: "u64", 15: "u32", 16: "u16", 17: "i4", 18: "bf16"})

ACT_NAMES = {0: "NONE", 1: "RELU", 2: "RELU_N1_TO_1", 3: "RELU6", 4: "TANH", 5: "SIGN_BIT"}
PAD_NAMES = {0: "SAME", 1: "VALID"}

OPT_SCHEMA = {
    "ADD": [("act", "b", 0)],
    "MUL": [("act", "b", 0)],
    "SUB": [("act", "b", 0)],
    "DIV": [("act", "b", 0)],
    "FULLY_CONNECTED": [("act", "b", 0), ("wfmt", "b", 0), ("keep_nd", "B", 0), ("asym_q", "B", 0)],
    "BATCH_MATMUL": [("adj_x", "B", 0), ("adj_y", "B", 0), ("asym_q", "B", 0)],
    "DEPTHWISE_CONV_2D": [("pad", "b", 0), ("sw", "i", 1), ("sh", "i", 1), ("dm", "i", 1),
                          ("act", "b", 0), ("dw", "i", 1), ("dh", "i", 1)],
    "MAX_POOL_2D": [("pad", "b", 0), ("sw", "i", 1), ("sh", "i", 1), ("fw", "i", 1), ("fh", "i", 1), ("act", "b", 0)],
    "AVERAGE_POOL_2D": [("pad", "b", 0), ("sw", "i", 1), ("sh", "i", 1), ("fw", "i", 1), ("fh", "i", 1), ("act", "b", 0)],
    "LSTM": [("act", "b", 0), ("cell_clip", "f", 0.0), ("proj_clip", "f", 0.0), ("ktype", "b", 0), ("asym_q", "B", 0)],
    "SOFTMAX": [("beta", "f", 1.0)],
    "CONCATENATION": [("axis", "i", 0), ("act", "b", 0)],
    "MEAN": [("keep_dims", "B", 0)],
    "SUM": [("keep_dims", "B", 0)],
    "REDUCE_ALL": [("keep_dims", "B", 0)],
    "SPLIT": [("num_splits", "i", 0)],
    "SPLIT_V": [("num_splits", "i", 0)],
    "GATHER": [("axis", "i", 0), ("batch_dims", "i", 0)],
    "CUMSUM": [("exclusive", "B", 0), ("reverse", "B", 0)],
    "PACK": [("count", "i", 0), ("axis", "i", 0)],
    "ONE_HOT": [("axis", "i", 0)],
    "CAST": [("in_t", "B", 0), ("out_t", "B", 0)],
    "STRIDED_SLICE": [("bm", "i", 0), ("em", "i", 0), ("ell", "i", 0), ("na", "i", 0), ("sa", "i", 0)],
}


def decode_ops_with_opts(path):
    buf = it.load_tflite_bytes(path)
    n_sg, tensors, sg_in, sg_out, _ = it.parse_model(path)
    root = it.u32(buf, 0)
    opcodes = []
    for oc in it.fb_vec_tables(buf, root, 1):
        dep = it.fb_scalar(buf, oc, 0, "b", 0)
        ext = it.fb_scalar(buf, oc, 3, "i", 0)
        code = ext if ext != 0 else dep
        opcodes.append(it.BUILTIN_OPS.get(code, f"OP_{code}"))

    sg = it.fb_vec_tables(buf, root, 2)[0]
    ops = []
    for op in it.fb_vec_tables(buf, sg, 3):
        name = opcodes[it.fb_scalar(buf, op, 0, "I", 0)]
        ins = list(it.fb_vec_scalars(buf, op, 1, "i"))
        outs = list(it.fb_vec_scalars(buf, op, 2, "i"))
        opt_f = it.fb_field(buf, op, 4)
        decoded = {}
        if opt_f is not None and name in OPT_SCHEMA:
            otbl = opt_f + it.u32(buf, opt_f)
            for idx, (k, fmt, default) in enumerate(OPT_SCHEMA[name]):
                val = it.fb_scalar(buf, otbl, idx, fmt, default)
                if k == "act": val = ACT_NAMES.get(val, val)
                elif k == "pad": val = PAD_NAMES.get(val, val)
                elif k in ("in_t", "out_t"): val = it.TENSOR_TYPES.get(val, val)
                decoded[k] = val
        ops.append((name, ins, outs, decoded))
    return tensors, sg_in, sg_out, ops


def show_slice(title, tensors, ops, start, end):
    print(f"\n--- {title} [{start}..{end-1}] ---")
    for idx in range(max(0, start), min(len(ops), end)):
        name, ins, outs, dec = ops[idx]
        si = ", ".join(it.fmt_t(tensors, i) for i in ins)
        so = ", ".join(it.fmt_t(tensors, i) for i in outs)
        ds = f" {dec}" if dec else ""
        print(f"  #{idx:4d} {name}{ds}: ({si}) -> ({so})")


def main():
    mdir = sys.argv[1]
    rels = [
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

    all_models = {}
    opt_variants = defaultdict(set)
    print("=== 1. INT4 BUFFER CHECK ===")
    for rp in rels:
        p = os.path.join(mdir, rp)
        if not os.path.exists(p): continue
        tensors, sg_in, sg_out, ops = decode_ops_with_opts(p)
        all_models[rp] = (tensors, sg_in, sg_out, ops)
        i4_ts = [t for t in tensors if t["type"] == "i4"]
        if i4_ts:
            exact = sum(1 for t in i4_ts if t["buf_sz"] == (eval("*".join(map(str, t["shape"]))) + 1) // 2)
            print(f"  {rp}: i4_tensors={len(i4_ts)}, packed_size_exact={exact}/{len(i4_ts)}")
        for name, _, _, dec in ops:
            if dec:
                opt_variants[name].add(tuple(sorted(dec.items())))

    print("\n=== 2. DECODED BUILTIN OPTIONS ===")
    for name in sorted(opt_variants):
        print(f"  {name}: {[dict(v) for v in sorted(opt_variants[name])]}")

    if "endtoendmodel/large-encoder.tflite" in all_models:
        t, _, _, ops = all_models["endtoendmodel/large-encoder.tflite"]
        mp = next(i for i, o in enumerate(ops) if o[0] == "MAX_POOL_2D")
        show_slice("large-encoder (pool + main conformer layer 0)", t, ops, mp - 4, mp + 75)

    if "endtoendmodel/large-cascaded_encoder.tflite" in all_models:
        t, _, _, ops = all_models["endtoendmodel/large-cascaded_encoder.tflite"]
        show_slice("large-cascaded_encoder (MHSA + relpos + PAD)", t, ops, 88, 195)
        show_slice("large-cascaded_encoder (tail)", t, ops, len(ops) - 20, len(ops))

    if "endtoendmodel/large-rank_candidates_acoustic.tflite" in all_models:
        t, _, _, ops = all_models["endtoendmodel/large-rank_candidates_acoustic.tflite"]
        show_slice("large-rank_candidates_acoustic (tail)", t, ops, 90, len(ops))

    if "endtoendmodel/large-rank_candidates.tflite" in all_models:
        t, _, _, ops = all_models["endtoendmodel/large-rank_candidates.tflite"]
        tk = next(i for i, o in enumerate(ops) if o[0] == "TOPK_V2")
        show_slice("large-rank_candidates (head around TOPK_V2/GATHER_ND)", t, ops, tk - 25, len(ops))

    if "enhancer/VOICE_CLEANER_20230925_VOICE_CLEANER.tflite" in all_models:
        t, _, _, ops = all_models["enhancer/VOICE_CLEANER_20230925_VOICE_CLEANER.tflite"]
        show_slice("VOICE_CLEANER (MHSA + Conv/FFN)", t, ops, 90, 175)
        show_slice("VOICE_CLEANER (tail)", t, ops, len(ops) - 18, len(ops))


if __name__ == "__main__":
    main()
