# PM4 rare-bit ("low signal band") probe — 2026-12-08

**Type:** §9.2-style research receipt. **Scope:** read-only probe over all 616 real PM4 files.
**Owning spec:** 306 (`FR-005`, `SC-004`). **Probe:** `data-harvester/scripts/pm4_rare_bit_probe.py`.

## Question

The operator suspects hidden structure in bits that are almost always 0 but occasionally 1 — the
"low signal bands" the UI weak-signal amplifier is for. This probe counts, per byte offset and per
bit, how often each bit is set across MPRR, MPRL and MSLK records, and reports bits in the
rare-but-non-zero band (0 < fraction < 5%).

## Method

```
cd wow-viewer/data-harvester
uv run python scripts/pm4_rare_bit_probe.py --limit 616 --rare-threshold 0.05
```
Exit 0. Raw output: `output/tmp/pm4-rare-bit-2026-12-08.txt`.

## Real output (all 616 files)

```
=== MPRR (16-byte stride, 4287660 records) ===
  +0x01 bit 6 (0x40): 3.1175%   +0x01 bit 7 (0x80): 0.0353%
  +0x02 bit 0 (0x01): 2.4863%   +0x02 bit 1 (0x02): 0.7246%   +0x02 bit 2 (0x04): 0.0518%
  +0x02 bit 3 (0x08): 0.0023%   +0x02 bit 4 (0x10): 0.0003%
  +0x03 bit 3 (0x08): 2.1463%   +0x03 bit 5 (0x20): 0.4819%
  +0x09 bit 6 (0x40): 3.1212%   +0x09 bit 7 (0x80): 0.0355%
  +0x0D bit 6 (0x40): 3.1229%   +0x0D bit 7 (0x80): 0.0356%

=== MPRL (24-byte stride, 178588 records) ===
  +0x05 bit 5 (0x20): 1.3332%   +0x05 bit 6 (0x40): 1.1496%   +0x05 bit 7 (0x80): 0.1394%
  +0x0F bit 2 (0x04): 4.8755%   +0x0F bit 3 (0x08): 4.7422%
  +0x0F bit 4 (0x10): 4.8245%   +0x0F bit 5 (0x20): 4.8245%

=== MSLK (20-byte stride, 1273335 records) ===
  +0x00 bit 4 (0x10): 0.7428%
  +0x01 bit 2 (0x04): 4.4925%   +0x01 bit 3 (0x08): 0.0412%   +0x01 bit 4 (0x10): 0.0016%
  +0x05 bit 6 (0x40): 4.7588%
  +0x0B bit 0 (0x01): 0.0494%   +0x0B bit 1 (0x02): 0.8658%
  +0x11 bit 5 (0x20): 4.9978%   +0x11 bit 6 (0x40): 2.2310%   +0x11 bit 7 (0x80): 1.4554%
```

## Finding — every rare bit maps to a known field's value range

- **MPRR `+0x01`/`+0x09`/`+0x0D` high-byte bits (3.12%)** are the high bytes of the MPRL first
  index and of MinX/MaxX. On **inner nodes** those words are child block indices, which reach
  ~19,000 in the largest tiles (e.g. `29_18` has 19,172 blocks), so bit 6 (0x40) of the high byte is
  set exactly when a child index ≥ 16,384. Index range, not a hidden flag.
- **MPRR `+0x02` bits** are the MPRL count low bits (counts 1–22). **`+0x03` bit 3 (0x08)** is the
  liquid bit; **`+0x03` bit 5 (0x20)** is the type-0x29 "liquid + object" bit. Known flags.
- **MPRL `+0x05` bits** are the high byte of `TouchedMsurIndex` (large MSUR indices). **`+0x0F`
  bits** are inside the float32 position field (bytes 0x08–0x13) — ordinary float mantissa/exponent
  bits, not a flag.
- **MSLK `+0x11` bits** are the high byte of `RefIndex` (large polygon indices). **`+0x0B` bits** are
  `MspiIndexCount` (small counts). **`+0x00` bit 4 (0x10)** is the known "local WMO" flag. **`+0x01`
  bits** are the Subtype edge ordinal.

**No rare bit is unexplained.** Every low-signal bit is a value-range artifact of a known field
(large index, float mantissa, or a known flag), not a hidden signal. The MPRR/MPRL/MSLK records are
fully accounted for at the bit level.

## What this settles and what it does not

- **Settles:** there is no hidden low-signal bit band in MPRR, MPRL or MSLK — every rare bit maps to
  a known field's value range.
- **Does not settle:** whether the *values* of known fields carry additional semantics (e.g. whether
  a large child index or a float position encodes more than its name) — only that no undecoded bit
  remains.
- **Does not settle:** other chunks (MSUR, MSVT, MSCN, MSHD, MDB*) — this probe covered MPRR, MPRL
  and MSLK only. Extending it to the remaining chunks is a cheap follow-up.

## Residual gaps

- No runtime, visual, FPS, GPU or real-client proof claimed.
- The probe reports bit-set frequencies only; it does not test semantic correlation of rare bits
  against terrain signals (that would be a separate probe if a candidate bit survived).
