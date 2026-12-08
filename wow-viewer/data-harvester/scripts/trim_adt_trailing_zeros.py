"""Strip trailing zero bytes after the last real chunk from exported ADTs.

22 Museum ADTs carry 16..324 zero bytes after their last real chunk. The data is complete; the
padding only makes a strict chunk walk desync. This trims the export in place and quarantines each
removed tail so the padding can be inspected separately.

Usage: uv run python scripts/trim_adt_trailing_zeros.py --input <adt dir> [--quarantine <dir>]
"""
from __future__ import annotations

import argparse
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT.parent / "output" / "exports" / "merged_development_pm4terrain"
DEFAULT_QUARANTINE = ROOT.parent / "output" / "tmp" / "museum-bad-chunks"


def last_real_chunk_end(d: bytes) -> tuple[int, str, int]:
    pos = 0
    last_end = 0
    last_tag = ""
    last_size = 0
    while pos + 8 <= len(d):
        if d[pos] == 0 and d[pos + 1] == 0 and d[pos + 2] == 0 and d[pos + 3] == 0:
            break
        tag = d[pos : pos + 4][::-1].decode("latin1", "ignore")
        size = struct.unpack_from("<I", d, pos + 4)[0]
        if pos + 8 + size > len(d):
            break
        last_end = pos + 8 + size
        last_tag = tag
        last_size = size
        pos = last_end
    return last_end, last_tag, last_size


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--quarantine", type=Path, default=DEFAULT_QUARANTINE)
    args = parser.parse_args()
    args.quarantine.mkdir(parents=True, exist_ok=True)

    trimmed = 0
    total_tail = 0
    for path in sorted(args.input.glob("*.adt")):
        d = path.read_bytes()
        end, tag, size = last_real_chunk_end(d)
        if end == 0 or end >= len(d):
            continue
        tail = d[end:]
        all_zero = all(b == 0 for b in tail)
        if not all_zero:
            print(f"{path.name}: tail {len(tail)} bytes NOT all zero, left alone")
            continue
        (args.quarantine / f"{path.stem}.tail.bin").write_bytes(tail)
        path.write_bytes(d[:end])
        trimmed += 1
        total_tail += len(tail)
        print(f"{path.name}: trimmed {len(tail)} zero bytes (last real {tag} size={size})")

    print(f"trimmed {trimmed} files, removed {total_tail} zero bytes")


if __name__ == "__main__":
    main()