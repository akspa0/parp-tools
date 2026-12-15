"""Dump the top-level and MCNK sub-chunk structure of an ADT (diagnostic)."""

from __future__ import annotations

import struct
import sys
from pathlib import Path


def dump(path: str, max_chunks: int = 2) -> None:
    data = Path(path).read_bytes()
    pos = 0
    top: list[tuple[str, int]] = []
    mcnks = 0
    sub_samples: list[tuple[int, int, list[tuple[str, int]]]] = []
    while pos + 8 <= len(data):
        tag = data[pos : pos + 4].decode("ascii", errors="replace")
        size = struct.unpack_from("<i", data, pos + 4)[0]
        if size < 0 or pos + 8 + size > len(data):
            break
        if tag in ("MCNK", "KNCM"):
            mcnks += 1
            if mcnks <= max_chunks:
                off = pos + 8
                sub = off + 0x80
                subs: list[tuple[str, int]] = []
                while sub + 8 <= off + size:
                    stag = data[sub : sub + 4].decode("ascii", errors="replace")
                    ssize = struct.unpack_from("<i", data, sub + 4)[0]
                    if ssize < 0 or sub + 8 + ssize > off + size:
                        break
                    subs.append((stag, ssize))
                    sub += 8 + ssize
                cx = struct.unpack_from("<i", data, off + 4)[0]
                cy = struct.unpack_from("<i", data, off + 8)[0]
                sub_samples.append((cx, cy, subs))
        else:
            top.append((tag, size))
        pos += 8 + size
    print(f"{path}: bytes={len(data)} mcnks={mcnks} top={top}")
    for cx, cy, subs in sub_samples:
        print(f"  MCNK cx={cx} cy={cy} sub={subs}")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        dump(arg)
