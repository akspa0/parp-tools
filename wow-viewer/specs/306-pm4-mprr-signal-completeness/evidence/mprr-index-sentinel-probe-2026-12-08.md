# MPRR index/sentinel/window probe — 2026-12-08

**Type:** §9.2-style research receipt. **Scope:** read-only probe over all 616 real PM4 files.
**Owning spec:** 306 (`FR-005`, `SC-004`). **Probe:** `data-harvester/scripts/mprr_index_sentinel_probe.py`.
**Corrects** the "padding" wording in `mprr-hidden-byte-probe-2026-12-08.md`: a constant value in PM4
is not automatically padding — it may be an index, sentinel or window. This probe validates the
MPRR leaf's non-values against their target arrays.

## Question

The MPRR leaf has fields that look like "non-values". Are they indexes/windows into other chunks,
sentinels, or genuine padding? Specifically:
- `+0x00` u16 FirstMprlIndex and `+0x02` u8 MprlCount — a window into the MPRL array?
- `+0x06` u16 — constant 0; a sentinel (0xFFFF/0x3FFF) or padding?

## Method

```
cd wow-viewer/data-harvester
uv run python scripts/mprr_index_sentinel_probe.py --limit 616
```
Exit 0. Raw output: `output/tmp/mprr-index-sentinel-2026-12-08.txt`. For every leaf, the probe checks
whether `[FirstMprlIndex, FirstMprlIndex+MprlCount)` is in-bounds of the real MPRL array, records the
window-length histogram, and inspects MPRL records for the known `0x3FFF` interior sentinel.

## Real output (all 616 files)

```
files scanned: 616
leaf blocks: 3247873
MPRL records: 178588

MPRR leaf MPRL window validation:
  empty window (count=0): 3114391
  in-bounds window:       133482
  OUT-OF-BOUNDS window:   0
  window length histogram (count : leaves): {0: 3114391, 1: 100328, 2: 25071, 3: 5766, 4: 1592,
    5: 415, 6: 144, 7: 57, 8: 43, 9: 21, 10: 13, 11: 9, 12: 2, 13: 2, 14: 7, 15: 1, 16: 6, 17: 3,
    20: 1, 22: 1}

+0x06 (Pair1High) distinct values: {0: 3247873}

MPRL sentinel check:
  records with +0x16 == 0x3FFF (interior): 48887
  records with +0x14 edge >= 0:            129701
```

## Finding

- **`+0x00`/`+0x02` is a validated window into MPRL.** 133,482 leaves have a non-empty window, and
  **every one is in-bounds** (0 out-of-bounds). Window lengths run 1–22, with 1 (100,328) and 2
  (25,071) dominant. This confirms the operator's point: the "non-values" are real indexes/windows,
  not padding. The 3,114,391 leaves with count 0 are leaves with no MPRL ground contact — a valid
  empty window, not a missing field.
- **MPRL sentinels are present and consistent:** 48,887 of 178,588 MPRL records carry the known
  `+0x16 == 0x3FFF` interior marker, and 129,701 have `+0x14` edge >= 0. This matches the Spec 279
  phase-2e decode (interior vs edge contact).
- **`+0x06` is constant 0 across all 3,247,873 leaves.** It is *not* a `0xFFFF`/`0x3FFF` sentinel.
  It is either reserved padding or a sentinel meaning "no second window" that is always "none" in
  this corpus. **This corpus cannot distinguish those two readings** — a tile with a non-zero `+0x06`
  would be needed, and none exists in the 616 files.

## What this settles and what it does not

- **Settles:** the MPRR leaf's MPRL window is a valid, in-bounds index into MPRL; the MPRL interior
  sentinel is present as decoded; `+0x06` is never a non-zero sentinel in this corpus.
- **Does not settle:** whether `+0x06` is padding or an always-"none" sentinel. The honest reading is
  "unused in this corpus", not "proven padding".
- **Does not settle:** whether the MPRL window's *contents* (which MPRL records) are semantically
  correct for each leaf — only that the window is in-bounds. That is a separate contact-association
  test (Spec 279 Q-row territory).

## Residual gaps

- No runtime, visual, FPS, GPU or real-client proof claimed.
- The `+0x06` padding-vs-sentinel ambiguity is recorded, not resolved.
