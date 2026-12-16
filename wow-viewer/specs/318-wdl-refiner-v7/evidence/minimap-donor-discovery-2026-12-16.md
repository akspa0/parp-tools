# Discovery — development blanks are copied donor tiles, identified by minimap match (2026-12-16)

**Operator directive**: "build the correlation between pastes and minimaps then use minmaps to
drive terrain pastes." Plan: [`paste-minimap-plan-2026-12-16.md`](paste-minimap-plan-2026-12-16.md).

## The discovery

**The development map contains whole tiles copied from the 3.3.5 donor maps (Azeroth, Kalimdor,
Northrend) with the minimap copied along.** Matching the development minimaps against the donor
minimaps (32×32 RGB, normalised correlation, degenerate tiles filtered) finds **105 strong matches
(corr ≥ 0.8, up to 0.997) — and 85 of them are BLANK tiles**. The matches cluster into regions with
a constant per-region offset:

| Donor map | Offset (dev − donor) | Dev tiles | Blank / real | Corr |
|---|---|---|---|---|
| Azeroth | (+33, −50) | 61_1, 61_2, 62_0, 62_1, 62_2, 63_0, 63_1, 63_2 | 6 / 2 | 0.808–0.914 |
| Northrend | (+7, +19) | 33_44, 34_44, 35_44, 35_45, 36_43, 36_44, 36_45 | **7 / 0** | 0.920–0.965 |
| Azeroth | (+7, +1) | 49_27, 49_28, 49_29, 49_30 | **4 / 0** | 0.842–0.878 |
| Azeroth | (−29, −49) | 2_0, 2_1 | 0 / 2 | 0.872–0.896 |

Visual proof: `development_36_43.png` and `Northrend_29_24.png` are the **same image** — same snowy
terrain, same rock formations, same red building. The dev tile is a direct copy of the donor tile.

This is the operator's "macro thing built from many chunks": not a chunk-level paste pattern but a
**whole copied region**. The minimap is the authored record and it was copied with the terrain, so
the minimap match identifies the donor tile *and* the region offset — which drives a whole-tile
terrain transfer (no chunk matching, no approximation).

## Why the earlier attempts failed

- The exact-hash alpha atlas (quantise 0.25) only matched flat paint regions; the `cc0eb189`
  "macro piece" was a quantisation artifact (gradient 0.15–0.28 vs flat 0.267 collapsed into one
  bucket). Retracted.
- The first minimap probe (`probe_minimap_matches.py`) matched black-to-black degenerate tiles.
- The 0.5.3 `minimap_rgb` differs from the 3.3.5 donor minimaps (different eras); the 3.3.5 archive
  revision has no `alpha_256`/`minimap_rgb`. The era-consistent pair is **development minimap ↔
  3.3.5 donor minimap**, both from the same client.

## What changed

| File | Change |
|---|---|
| `data-harvester/scripts/v318_minimap_donor_match.py` | Tile-level minimap matcher: 32×32 RGB normalised correlation, full-resolution degenerate filter (mean < 20, std < 15, < 64 unique colours), top-3 per dev tile, offset clustering into regions. Writes `minimap-donor-match.parquet`, `minimap-donor-regions.parquet`, summary. |
| `data-harvester/scripts/v318_paste_minimap_corr.py` | Piece 2: paste↔minimap correlation on 0.5.3 (481 tiles, 4,583 patterns, mean alpha↔minimap corr 0.708). Superseded by the tile-level discovery but kept as the chunk-level fallback. |
| `data-harvester/scripts/v318_minimap_paste_query.py` | Piece 3: minimap→paste query. Superseded by the tile-level discovery. |

## Verification

| Command | Exit | Result |
|---|---:|---|
| `uv run python scripts/v318_minimap_donor_match.py --minimap-dir ../output/tmp/v317-real/minimaps-fixed --donor-dirs .../Azeroth,.../Kalimdor,.../Northrend --out ../output/tmp/v318/minimap-donor --size 32 --top 3 --min-corr 0.8` | 0 | 1,284 dev / 1,564 donor usable; 105 strong matches; 4 regions |
| `... --zarr-archive ../output/zarr/donor-archive --zarr-rev-ids 01M9Q6PN7KG4SZ52Q2EQY2XEXE` | 0 | donor pool 2,753 (adds the 0.5.3 zarr `minimap_rgb` maps); **170 strong matches**; new regions Azeroth@0.5.3 +33,−50 ×5 (61_1..62_2) and Azeroth@0.5.3 −7,−29 ×2 (22_28, 27_14) |
| `uv run python ../output/tmp/v318/probe_match_crossref.py` | 0 | 85 blank / 20 real among the first-pass strong matches |
| `uv run python scripts/v318_match_atlas.py --matches ... --pairing ... --out ../output/tmp/v318/atlas --min-corr 0.8` | 0 | `development_match_atlas.png` + per-donor used atlases |
| visual check `development_36_43.png` vs `Northrend_29_24.png` | — | same image |

Atlas: `output/tmp/v318/atlas/development_match_atlas.png` — green = 3.3.5 Azeroth donor,
orange = 3.3.5 Kalimdor, blue = 3.3.5 Northrend, magenta = 0.5.3 zarr donors, gray = unmatched
real-terrain, dark gray = unmatched blank.

## Honest limits

- Only the **minimap** is compared so far; the donor **terrain** transfer is not yet run or
  validated. The next step is to read the donor ADTs from the 3.3.5 client MPQs (C#) and copy the
  terrain for the matched tiles, then `adt validate`.
- The donor minimap coverage is partial (`minimaps-donor` has Azeroth 24_53–44_30, Kalimdor,
  Northrend). A full 3.3.5 minimap extraction for **all** maps would find more copied regions.
- 20 strong matches are real-terrain tiles — those need a different treatment (verify, don't
  overwrite).
- No training, no depth regeneration, no ADT written, no viewer proof.

## Next bounded steps

1. Extract the full 3.3.5 minimap set for all maps from the client MPQs (`extract-minimap-tiles`)
   and re-run the matcher — expect more copied regions.
2. Read the donor ADTs for the matched tiles from the 3.3.5 client MPQs (C# owns ADT parsing) and
   transfer the terrain whole-tile into the development map blanks.
3. `adt validate` + determinism; operator viewer verdict.
