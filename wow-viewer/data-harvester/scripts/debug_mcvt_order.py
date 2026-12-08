"""Compare MCVT order hypotheses on one tile: dev raw/reordered vs museum/output raw."""
from __future__ import annotations

import struct
import sys
from pathlib import Path

MCVT = 145


def scan(d: bytes):
    out = []
    pos = 0
    while pos + 8 <= len(d):
        tag = d[pos : pos + 4][::-1].decode("latin1", "ignore")
        size = struct.unpack_from("<I", d, pos + 4)[0]
        if pos + 8 + size > len(d):
            break
        out.append((tag, pos + 8, size))
        pos += 8 + size
    return out


def reorder(raw):
    out = [0.0] * MCVT
    dst = 0
    for row in range(17):
        if row % 2 == 0:
            for col in range(9):
                out[dst] = raw[(row // 2) * 9 + col]
                dst += 1
        else:
            for col in range(8):
                out[dst] = raw[81 + (row // 2) * 8 + col]
                dst += 1
    return out


def read(path: Path):
    d = path.read_bytes()
    chunks = scan(d)
    tags = {t for t, _, _ in chunks}
    alpha = "MCIN" not in tags and "MTEX" not in tags
    result = {}
    for tag, off, size in chunks:
        if tag not in ("MCNK", "KNCM") or size < 0x80:
            continue
        cx = struct.unpack_from("<i", d, off + 0x04)[0]
        cy = struct.unpack_from("<i", d, off + 0x08)[0]
        base = struct.unpack_from("<f", d, off + 0x70)[0]
        ofs_h = struct.unpack_from("<i", d, off + 0x14)[0]
        raw = list(struct.unpack_from(f"<{MCVT}f", d, off + ofs_h + 8))
        result[(cx, cy)] = (raw, base, alpha)
    return result


def main():
    dev = read(Path(sys.argv[1]))
    mus = read(Path(sys.argv[2]))
    out = read(Path(sys.argv[3]))
    key = (0, 0)
    draw, dbase, dalpha = dev[key]
    mraw, mbase, malpha = mus[key]
    oraw, obase, oalpha = out[key]
    print(f"dev alpha={dalpha} base={dbase:.4f}")
    print(f"museum alpha={malpha} base={mbase:.4f}")
    print(f"output alpha={oalpha} base={obase:.4f}")
    print(f"dev raw[:5]      = {[round(v,3) for v in draw[:5]]}")
    print(f"dev reorder[:5]  = {[round(v,3) for v in reorder(draw)[:5]]}")
    print(f"museum raw[:5]   = {[round(v,3) for v in mraw[:5]]}")
    print(f"museum abs[:5]   = {[round(v+mbase,3) for v in mraw[:5]]}")
    print(f"output raw[:5]   = {[round(v,3) for v in oraw[:5]]}")
    print(f"output abs[:5]   = {[round(v+obase,3) for v in oraw[:5]]}")

    def mae(a, b):
        return sum(abs(x - y) for x, y in zip(a, b)) / len(a)

    print(f"\nMAE dev-raw vs museum-abs      = {mae(draw, [v+mbase for v in mraw]):.4f}")
    print(f"MAE dev-reorder vs museum-abs  = {mae(reorder(draw), [v+mbase for v in mraw]):.4f}")
    print(f"MAE dev-raw vs output-abs      = {mae(draw, [v+obase for v in oraw]):.4f}")
    print(f"MAE dev-reorder vs output-abs  = {mae(reorder(draw), [v+obase for v in oraw]):.4f}")
    print(f"MAE museum-abs vs output-abs   = {mae([v+mbase for v in mraw], [v+obase for v in oraw]):.4f}")


if __name__ == "__main__":
    main()
