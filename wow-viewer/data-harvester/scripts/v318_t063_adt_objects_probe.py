"""T063 probe: count MDDF/MODF entries directly in the transferred ADT files."""

from __future__ import annotations

import struct
from pathlib import Path

RUN1 = Path(__file__).resolve().parents[2] / "output" / "tmp" / "v318" / "donor-transfer" / "run1"


def chunk_walk(data: bytes):
    """Walk top-level reverse-locator chunks of an LK ADT."""
    offset = 0
    while offset + 8 <= len(data):
        name = data[offset:offset + 4][::-1].decode("ascii", errors="replace")
        size = struct.unpack_from("<I", data, offset + 4)[0]
        yield name, offset + 8, size
        offset += 8 + size


def main() -> int:
    files = sorted(RUN1.glob("development_*.adt"))
    print(f"transferred ADTs: {len(files)}")
    with_mddf = with_modf = 0
    total_mddf = total_modf = 0
    zero_rows = []
    for path in files:
        data = path.read_bytes()
        n_mddf = n_modf = 0
        for name, _, size in chunk_walk(data):
            if name == "MDDF":
                n_mddf = size // 36
            elif name == "MODF":
                n_modf = size // 64
        total_mddf += n_mddf
        total_modf += n_modf
        if n_mddf or n_modf:
            with_mddf += n_mddf > 0
            with_modf += n_modf > 0
        else:
            zero_rows.append(path.name)
    print(f"ADTs with MDDF: {with_mddf}, with MODF: {with_modf}, with neither: {len(zero_rows)}")
    print(f"total placements: MDDF {total_mddf}, MODF {total_modf}")
    print("sample tiles with neither:", ", ".join(zero_rows[:10]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())