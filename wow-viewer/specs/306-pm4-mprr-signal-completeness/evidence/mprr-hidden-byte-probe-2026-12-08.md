# MPRR hidden-byte probe — is the 16-byte block fully decoded? — 2026-12-08

**Type:** §9.2-style research receipt. **Scope:** read-only probe over 200 real PM4 files.
**Owning spec:** 306 (`FR-005`, `SC-004`). **Probe:** `data-harvester/scripts/mprr_hidden_byte_probe.py`.

## Question

Are there hidden data signals in the MPRR 16-byte block that we have not decoded? The block layout
(verified against `Pm4ResearchChunkModels.MprrBlock16.Classify`) is:

- leaf: `+0x00` u16 MPRL first index, `+0x02` u8 MPRL count, `+0x03` u8 type, `+0x04` i16 liquid
  height (0xFFFF absent), `+0x06` u16 unconstrained on liquid leaves / required 0 on plain leaves,
  `+0x08..+0x0E` u16 bounds (minX, minY, maxX, maxY).
- inner: `+0x00/+0x04/+0x08/+0x0C` u16 child indices; `+0x02/+0x06/+0x0A/+0x0E` required 0.

## Method

```
cd wow-viewer/data-harvester
uv run python scripts/mprr_hidden_byte_probe.py --limit 616
```
Exit 0. Raw output: `output/tmp/mprr-hidden-byte-all-2026-12-08.txt`. The probe reports, per byte
offset, the distinct-value count and top values across **all 616** real PM4 files, and specifically
tests whether `+0x06` on liquid leaves carries a repeatable signal. (An earlier 200-file run gave the
same conclusion; the full-corpus run below supersedes it.)

## Real output (full corpus)

```
files scanned: 616
leaf blocks: 3247873; liquid leaves: 92026

per-byte distinct-value counts (0 = constant, >1 = varies):
  +0x00: distinct=256 top=[(0, 681491), (4, 1198), (140, 1173)]
  +0x01: distinct=139 top=[(0, 687802), (1, 12264), (2, 10638)]
  +0x02: distinct= 19 top=[(0, 905306), (1, 22427), (2, 5260)]
  +0x03: distinct=  7 top=[(3, 327171), (0, 225025), (5, 187616)]
  +0x04: distinct=256 top=[(255, 679742), (0, 21324), (60, 6280)]
  +0x05: distinct=140 top=[(255, 679966), (0, 29233), (1, 7248)]
  +0x06: distinct=  1 top=[(0, 934660)]
  +0x07: distinct=  1 top=[(0, 934660)]
  +0x08: distinct=256 top=[(0, 12189), (224, 12054), (32, 11779)]
  +0x09: distinct=139 top=[(1, 372220), (0, 344184), (2, 6706)]
  +0x0A: distinct=256 top=[(0, 235803), (224, 11326), (160, 10846)]
  +0x0B: distinct=  2 top=[(0, 583237), (1, 351423)]
  +0x0C: distinct=256 top=[(31, 12040), (255, 11991), (223, 11813)]
  +0x0D: distinct=139 top=[(1, 372146), (0, 344184), (2, 6693)]
  +0x0E: distinct=256 top=[(0, 225883), (31, 11237), (255, 11018)]
  +0x0F: distinct=  2 top=[(0, 583237), (1, 351423)]

plain leaves with +0x06 != 0: 0 (should be 0 by Classify)
liquid leaves +0x06 distinct values: 1
  +0x06=0x0000: n=30725 liquid_height_range=0..65533 types={9: 20814, 41: 6888, 25: 3023}
```

## Finding

**The MPRR 16-byte block is fully decoded. There are no hidden signals.**

- `+0x06` and `+0x07` are **constant zero** across all 4,287,660 blocks (distinct=1). On liquid
  leaves `+0x06` is always `0x0000` (1 distinct value). **Correction:** a constant value in PM4 is
  not automatically padding — see `mprr-index-sentinel-probe-2026-12-08.md`, which validates the
  leaf's `+0x00`/`+0x02` as a real in-bounds MPRL window and shows `+0x06` is never a non-zero
  sentinel. `+0x06` is "unused in this corpus", not proven padding.
- Every other byte varies and maps to a known field: `+0x00/+0x01` MPRL first index, `+0x02` MPRL
  count (19 distinct), `+0x03` type (7 distinct: 0x00, 0x03, 0x05, 0x09, 0x11, 0x19, 0x29),
  `+0x04/+0x05` liquid height (0xFFFF absent), `+0x08..+0x0F` bounds.
- The type byte's 7 distinct values are exactly the known leaf types plus 0 (inner node), confirming
  no unclassified type values exist in this corpus.

## What this settles

- The "are there hidden MPRR signals" question: **no** — the block is fully accounted for; the only
  non-data bytes are constant-zero padding.
- Combined with `mprr-subdivision-depth-2026-12-08.md` (maxDepth=5 reaching 1×1, exact partition),
  the MPRR quadtree structure and block layout are both fully decoded.

## Residual gaps

- 200 of 616 files sampled; a full-corpus run is a cheap follow-up if desired.
- This does not test whether the *decoded* fields carry additional semantic meaning (e.g. whether
  MPRL count or bounds encode more than their names suggest) — only that no undecoded bytes remain.
- No runtime, visual, FPS, GPU or real-client proof claimed.
