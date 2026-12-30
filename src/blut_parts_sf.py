"""Shim: read a safetensors model split across verified part_XXX files (no concatenation needed)."""
import bisect
import json
import os
import struct

import torch

DTYPE_MAP = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}


class MultiPartSF:
    def __init__(self, parts_dir):
        self.parts = sorted(
            os.path.join(parts_dir, f)
            for f in os.listdir(parts_dir)
            if f.startswith("part_") and not f.endswith(".tmp")
        )
        self.starts = []
        off = 0
        for p in self.parts:
            self.starts.append(off)
            off += os.path.getsize(p)
        self.total = off
        with open(self.parts[0], "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = f.read(n)
        self.header = json.loads(hdr)
        self.data_start = 8 + n
        self._keys = [k for k in self.header if k != "__metadata__"]

    def keys(self):
        return list(self._keys)

    def _read_range(self, addr, length):
        out = bytearray(length)
        pos = 0
        idx = max(0, bisect.bisect_right(self.starts, addr) - 1)
        while pos < length:
            while idx + 1 < len(self.parts) and addr + pos >= self.starts[idx + 1]:
                idx += 1
            local = addr + pos - self.starts[idx]
            with open(self.parts[idx], "rb") as f:
                f.seek(local)
                chunk = f.read(min(length - pos, 64 << 20))
            out[pos:pos + len(chunk)] = chunk
            pos += len(chunk)
        return out

    def get_tensor(self, name):
        info = self.header[name]
        begin, end = info["data_offsets"]
        raw = self._read_range(self.data_start + begin, end - begin)
        t = torch.frombuffer(raw, dtype=torch.uint8)
        return t.view(DTYPE_MAP[info["dtype"]]).reshape(info["shape"])
