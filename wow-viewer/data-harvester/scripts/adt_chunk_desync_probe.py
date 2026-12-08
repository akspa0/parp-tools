"""Diagnose the 22 Museum ADTs whose chunk walk desyncs.

For each file: walk top-level chunks, record (tag, offset, size), stop at the first non-tag, and
hex-dump the bytes around the failure so the bogus chunk is visible. Also writes the raw bad tail to
a quarantine folder for separate inspection.

Expected top-level layout: MVER, MHDR, MCIN, MTEX, MMDX, MMID, MWMO, MWID, MDDF, MODF,
256 x MCNK, then optionally MFBO, MH2O, MTXF.
"""
from __future__ import annotations

import argparse
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MUSEUM = ROOT.parent / "test_data" / "WoWMuseum" / "335-dev" / "World" / "Maps" / "development"
QUARANTINE = ROOT.parent / "output" / "tmp" / "museum-bad-chunks"

BAD = [
    "development_39_40", "development_40_40", "development_40_41", "development_40_42",
    "development_40_43", "development_41_40", "development_41_41", "development_41_42",
    "development_41_43", "development_42_40", "development_42_41", "development_42_42",
    "development_42_43", "development_51_20", "development_52_20", "development_53_20",
    "development_53_23", "development_54_20", "development_54_22", "development_54_23",
    "development_55_20", "development_56_20",
]

EXPECTED_FIRST = ["MVER", "MHDR", "MCIN", "MTEX", "MMDX", "MMID", "MWMO", "MWID", "MDDF", "MODF"]


def walk(d: bytes):
    out = []
    pos = 0
    while pos + 8 <= len(d):
        m = d[pos : pos + 4][::-1].decode("latin1", "ignore")
        s = struct.unpack_from("<I", d, pos + 4)[0]
        if s < 0 or pos + 8 + s > len(d):
            return out, pos
        out.append((m, pos, s))
        pos += 8 + s
    return out, pos


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--museum", type=Path, default=MUSEUM)
    parser.add_argument("--quarantine", type=Path, default=QUARANTINE)
    args = parser.parse_args()
    args.quarantine.mkdir(parents=True, exist_ok=True)

    for stem in BAD:
        path = args.museum / f"{stem}.adt"
        if not path.is_file():
            print(f"{stem}: MISSING")
            continue
        d = path.read_bytes()
        chunks, fail = walk(d)
        mcnk = sum(1 for c in chunks if c[0] == "MCNK")
        last = chunks[-1] if chunks else None
        print(f"{stem}: size={len(d)} chunks={len(chunks)} mcnk={mcnk} failOffset={fail}")
        print(f"  first10={[c[0] for c in chunks[:10]]}")
        if last:
            print(f"  lastChunk={last[0]} off={last[1]} size={last[2]} end={last[1]+8+last[2]}")
        # Dump the bytes around the failure.
        start = max(0, fail - 16)
        end = min(len(d), fail + 48)
        hexbytes = " ".join(f"{b:02x}" for b in d[start:end])
        ascii_bytes = "".join(chr(b) if 32 <= b < 127 else "." for b in d[start:end])
        print(f"  bytes @ {start}..{end}: {hexbytes}")
        print(f"  ascii: {ascii_bytes}")
        # Quarantine the tail from the end of the last real (non-zero) chunk to EOF.
        real = [c for c in chunks if c[0].strip("\x00")]
        if real:
            tail_start = real[-1][1] + 8 + real[-1][2]
            tail = d[tail_start:]
            all_zero = all(b == 0 for b in tail)
            (args.quarantine / f"{stem}.tail.bin").write_bytes(tail)
            (args.quarantine / f"{stem}.chunks.txt").write_text(
                "\n".join(f"{t} off={o} size={s}" for (t, o, s) in chunks), encoding="utf-8")
            print(f"  tail: {len(tail)} bytes from {tail_start}, allZero={all_zero}, "
                  f"lastReal={real[-1][0]}@ {real[-1][1]} size={real[-1][2]}")
        # Separator.
        print()


if __name__ == "__main__":
    main()