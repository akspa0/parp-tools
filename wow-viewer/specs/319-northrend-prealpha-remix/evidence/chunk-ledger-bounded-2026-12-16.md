# Evidence: Bounded Chunk-Ledger Run (T011) — 2026-12-16

**Spec**: `319-northrend-prealpha-remix` | **User story**: US1 (T007–T011) | **Run**: agent-executed
(local CPU Python only; no training, no GPU, no client launches)

## What ran

Full chunk ledger over **all real-terrain development tiles** using the T003a ADT dump source.
Tile scope: `has_real_terrain == true` rows of
`output/tmp/v317-real/pairing-fixed/pairing.parquet` (271 tiles) intersected with the 466
available chunkdumps → **271 of 271 real-terrain tiles had dumps** (list written to
`output/tmp/v319/real-terrain-tiles.txt`). Seeds omitted: `output/tmp/v319/seeds.json` is not
present.

Command (exit code 0; runtime ≈ 80 min):

```powershell
cd wow-viewer/data-harvester
uv run python scripts/v319_chunk_ledger.py `
  --archive ..\output\zarr\donor-archive `
  --dev-chunkdump-dir ..\output\tmp\v319\dev-chunkdump `
  --dev-alpha-dir ..\output\tmp\v319\dev-alpha `
  --atlas ..\output\zarr\donor-archive\pastes `
  --alpha-atlas ..\output\zarr\donor-archive\pastes-alpha `
  --out ..\output\tmp\v319\chunk-ledger.parquet `
  --tiles-file ..\output\tmp\v319\real-terrain-tiles.txt
```

Atlas: the legacy merged `pastes` (mcvt/mcnr hashes, 4,474 patterns) **merged with** the
alpha-only `pastes-alpha` (11,514 patterns / 187,514 instances) via the new `merge_atlases` —
a single-atlas run (pastes-alpha only) scored **zero** mcvt rows because `pastes-alpha` carries
no `mcvt_sha256` values; the merge is required for full channel coverage. Gate defaults:
`min_score 0.5`, `consensus_gate 0.6`.

Outputs: `output/tmp/v319/chunk-ledger.parquet` (208,128 rows) and
`output/tmp/v319/chunk-verdicts.parquet` (69,376 rows), plus the verdict state map
`output/tmp/v319/chunk-verdict-map.png` (rendered by `scripts/v319_verdict_map.py`, span
x[0..62] × y[0..63], 271 tiles present, 2016×2048 px; green = sourced, orange = contested,
dark = hole, black = tile absent from the run).

## Coverage table (rows per channel, 271 tiles × 256 chunks × 3 channels)

| Channel | Rows | Scored | `below_gate` | `degenerate` | `absent_signal:*` |
|---|---:|---:|---:|---:|---:|
| mcvt  | 69,376 | 15,201 (all `exact`) | 43,081 | 11,094 | 0 |
| alpha | 69,376 | 1,309 (all `exact`) | 5,576 | 7,707 | 54,784 |
| mcnr  | 69,376 | 0 | 0 | 0 | 69,376 |
| **total** | **208,128** | **16,510** | **48,657** | **18,801** | **124,160** |

## Verdict distribution (`ChunkVerdict`, one row per dev chunk)

| Verdict | Chunks | Share of 69,376 |
|---|---:|---:|
| `sourced` | 15,106 | 21.8% |
| `contested` | 702 | 1.0% |
| `hole` | 53,568 | 77.2% |

- All 15,106 `sourced` verdicts have `consensus_ratio` 1.0 — every sourced chunk's scored
  channels (mcvt and/or alpha) name the same donor.
- All 702 `contested` verdicts have `consensus_ratio` 0.5 — mcvt and alpha exact-hit
  **different** donors (sculpt and paint disagree); the US2 conflict policy resolves them.
- Sourced chunks spread over **212 of the 271 run tiles**; densest dev tiles (sourced chunks):
  (15,34) 476, (16,34) 474, (17,34) 463, (16,35) 255, (40,47) 248, (17,36) 243, (17,35) 240,
  (48,17) 240.

## Top donor maps by scored chunks (scored ledger rows)

| Donor map | Scored rows | Revision |
|---|---:|---|
| Azeroth | 16,005 | `0_5_3_3368` |
| Northrend | 505 | `3_0_1_8303` |

Top donor tiles: **Azeroth 25_56 → 15,195 rows (92% of all scored rows)**; Azeroth 24_53 → 748;
Northrend 22_17 → 458; Azeroth 2_1 → 62; Northrend 15_25 → 34; Northrend 27_29 → 7;
Northrend 33_12 → 3; Northrend 20_29 → 2; Northrend 18_26 → 1.

## Region-consistency summary (T008 flag)

- **16,299 of 16,510** scored rows carry `inconsistent_region`; 211 are unflagged.
- Reading: the dominant donor tile (Azeroth 25_56) and repeating paint/sculpt patterns attract
  neighbouring dev chunks to **non-adjacent donor chunks**, so most scored rows sit next to a
  same-channel neighbour pointing elsewhere in donor space. The flag is informational
  (data-model.md `ChunkVerdict.verdict` state transitions): it rejected nothing; the US2 stitch
  policy (`score-then-coherence`) decides later.

## Honest limits

- **No seeds**: `seeds.json` absent, so the shortlist came only from the exact-hash prefilter.
  A chunk with no exact signature hit anywhere is `below_gate` → `hole` even when a plausible
  near-match exists; the 77.2% hole rate is a property of this configuration, not a verdict on
  the dev map.
- **Donor dominance**: one donor tile (Azeroth 25_56) absorbs 92% of scored rows. Generic
  repeating chunk signatures (the same effect seen in Spec 318's `4808d265` default-alpha
  pattern, 76,204 atlas instances) make exact-hash identity a weak provenance signal on its own;
  region-consistency weighting and seeds are the intended counterweights (US2 / research R5).
- **mcnr absent everywhere**: the C# chunk dumps carry no normals (69,376 `absent_signal:mcnr`),
  so no verdict rests on normal evidence.
- **alpha dumps cover 57 of 466 dumped tiles**; the other 214 run tiles (54,784 rows) are
  `absent_signal:alpha` and can only be sourced via mcvt.
- **Contested chunks are unresolved** by design in this pass: `conflict_policy` stays unset
  until the US2 stitch plan resolves them.
- Compilation/unit tests and this ledger prove matching output only — no runtime, visual, FPS,
  audio or real-client behaviour is claimed. Viewer verdicts remain operator-owned.
- In the verdict map, a dark cell is "no evidence", not "no terrain"; a black tile is outside
  the run.

## Verification

- `uv run pytest tests/v319 -q` → **38 passed** (exit 0).
- `uv run ruff check src/harvester/v319 tests/v319 scripts/v319_chunk_ledger.py
  scripts/v319_verdict_map.py` → **All checks passed** (exit 0).
- Full run exit code 0; the numbers above were re-derived from the emitted
  `chunk-ledger.parquet` / `chunk-verdicts.parquet` after the run.
