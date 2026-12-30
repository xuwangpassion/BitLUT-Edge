#!/usr/bin/env python3
"""Robust parallel ranged downloader with per-chunk exact-size check + sha256 verification."""
import os, sys, hashlib, time, urllib.request, concurrent.futures

URL = "https://modelscope.cn/models/Qwen/Qwen2.5-1.5B-Instruct/resolve/master/model.safetensors"
TOTAL = 3087467144
EXPECT_SHA = "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"
OUT = os.path.expanduser("~/bma_workspaces/bitlut_local/BitLUT-Edge/models/Qwen2.5-1.5B-Instruct/model.safetensors")
PDIR = OUT + ".parts"
NCHUNK = 96
CHUNK = (TOTAL + NCHUNK - 1) // NCHUNK

os.makedirs(PDIR, exist_ok=True)

def fetch_range(s, e, path):
    """Download [s, e] inclusive into path; returns True iff exact size written."""
    want = e - s + 1
    for attempt in range(12):
        try:
            req = urllib.request.Request(URL, headers={"Range": f"bytes={s}-{e}"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                if resp.status != 206:
                    raise RuntimeError(f"status={resp.status}")
                got = 0
                with open(path, "wb") as f:
                    while True:
                        b = resp.read(1 << 20)
                        if not b:
                            break
                        f.write(b)
                        got += len(b)
                        if got > want:
                            break
                if got == want:
                    return True
        except Exception as ex:
            print(f"chunk {s}-{e} attempt {attempt} err: {ex}", flush=True)
        time.sleep(2)
    return False

def main():
    jobs = []
    for i in range(NCHUNK):
        s = i * CHUNK
        e = min(s + CHUNK - 1, TOTAL - 1)
        p = os.path.join(PDIR, f"part_{i:03d}")
        jobs.append((i, s, e, p))
    ok = True
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=NCHUNK) as ex:
        futs = {}
        for i, s, e, p in jobs:
            # skip already valid parts
            if os.path.exists(p) and os.path.getsize(p) == (e - s + 1):
                continue
            futs[ex.submit(fetch_range, s, e, p + ".tmp")] = (i, s, e, p)
        for fut in concurrent.futures.as_completed(futs):
            i, s, e, p = futs[fut]
            r = fut.result()
            if r:
                os.replace(p + ".tmp", p)
                print(f"part {i:03d} OK  ({time.time()-t0:.0f}s)", flush=True)
            else:
                print(f"part {i:03d} FAILED", flush=True)
                ok = False
    if not ok:
        sys.exit("some parts failed")
    # verify each part size then concatenate
    h = hashlib.sha256()
    with open(OUT + ".new", "wb") as out:
        for i, s, e, p in jobs:
            want = e - s + 1
            sz = os.path.getsize(p)
            if sz != want:
                sys.exit(f"part {i} size {sz} != {want}")
            with open(p, "rb") as f:
                while True:
                    b = f.read(4 << 20)
                    if not b:
                        break
                    out.write(b)
                    h.update(b)
    digest = h.hexdigest()
    print("sha256:", digest, "expected:", EXPECT_SHA, flush=True)
    if digest != EXPECT_SHA:
        sys.exit("SHA256 MISMATCH")
    os.replace(OUT + ".new", OUT)
    for i, s, e, p in jobs:
        os.remove(p)
    os.rmdir(PDIR)
    print("DOWNLOAD_VERIFIED_OK", flush=True)

if __name__ == "__main__":
    main()
