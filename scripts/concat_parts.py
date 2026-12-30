#!/usr/bin/env python3
"""Concatenate verified model parts with delete-as-we-go to avoid needing extra 3GB disk."""
import os, hashlib, sys

D = os.path.expanduser("~/bma_workspaces/bitlut_local/BitLUT-Edge/models/Qwen2.5-1.5B-Instruct")
PDIR = os.path.join(D, "model.safetensors.parts")
OUT = os.path.join(D, "model.safetensors")
EXPECT = "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"

parts = sorted(f for f in os.listdir(PDIR) if f.startswith("part_") and not f.endswith(".tmp"))
print("parts:", len(parts), flush=True)
h = hashlib.sha256()
total = 0
with open(OUT, "wb") as out:
    for i, fn in enumerate(parts):
        p = os.path.join(PDIR, fn)
        with open(p, "rb") as f:
            b = f.read()
        os.remove(p)          # free space before writing
        out.write(b)
        h.update(b)
        total += len(b)
        if (i + 1) % 16 == 0:
            print(f"{i+1}/{len(parts)} total={total}", flush=True)
digest = h.hexdigest()
print("sha256:", digest, "expected:", EXPECT, "match:", digest == EXPECT, flush=True)
if digest != EXPECT:
    sys.exit("SHA256 MISMATCH")
os.rmdir(PDIR)
print("MODEL_OK", flush=True)
