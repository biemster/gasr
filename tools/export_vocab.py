#!/usr/bin/env python3
import argparse
import os
import struct
import tempfile
import numpy as np
import marisa_trie


def export_syms(syms_path: str, out_bin: str) -> None:
    with open(syms_path, "rb") as f:
        sdata = f.read()
    magic_off = sdata.find(b"We love Marisa.\x00")
    if magic_off < 0:
        raise ValueError(f"Invalid MARISA header in {syms_path}")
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
    offsets = [0]
    pool = bytearray()
    for s in syms:
        pool.extend(s)
        pool.append(0)
        offsets.append(len(pool))

    with open(out_bin, "wb") as out:
        out.write(b"CNCHVOC1")
        out.write(struct.pack("<I", len(syms)))
        out.write(struct.pack(f"<{len(offsets)}I", *offsets))
        out.write(pool)
    print(f"Wrote {out_bin} ({len(syms)} syms, {os.path.getsize(out_bin)} bytes)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Export SODA .syms.compact to flat CNCHVOC1 vocab.bin")
    ap.add_argument("input", help="Path to *.syms.compact or SODAModels/ directory")
    ap.add_argument("-o", "--output", help="Output .bin path (when input is a single file)")
    args = ap.parse_args()

    if os.path.isdir(args.input):
        e2e = os.path.join(args.input, "endtoendmodel")
        base = e2e if os.path.isdir(e2e) else args.input
        for name in ("large.syms.compact", "large_natcon.syms.compact"):
            src = os.path.join(base, name)
            if os.path.exists(src):
                dst = os.path.join(base, name.replace(".syms.compact", ".vocab.bin"))
                export_syms(src, dst)
    else:
        dst = args.output or (args.input.replace(".syms.compact", ".vocab.bin"))
        export_syms(args.input, dst)


if __name__ == "__main__":
    main()
