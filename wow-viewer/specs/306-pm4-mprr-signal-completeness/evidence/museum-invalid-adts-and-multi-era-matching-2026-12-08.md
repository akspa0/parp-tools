# Museum invalid ADTs + multi-era donor matching — 2026-12-08

**Type:** §9.2-style receipt. **Owning spec:** 306.
**Probes:** `data-harvester/scripts/adt_chunk_desync_probe.py`,
`trim_adt_trailing_zeros.py`, `wdl_tile_matcher_probe.py`, `multi_era_donor_matcher.py`.

## 1. The 22 invalid Museum ADTs

`inspect adt validate` on the Museum folder: `files=2364 passed=2342 FAILED=22`. The 22 are
`39_40, 40_40, 40_41, 40_42, 40_43, 41_40, 41_41, 41_42, 41_43, 42_40, 42_41, 42_42, 42_43, 51_20,
52_20, 53_20, 53_23, 54_20, 54_22, 54_23, 55_20, 56_20`.

`adt_chunk_desync_probe.py` walks each file and quarantines the tail to
`output/tmp/museum-bad-chunks/`:

```
development_39_40.adt:  tail 16 bytes,  allZero=True,  lastReal=MTXF @316616 size=0
development_40_40.adt:  tail 16 bytes,  allZero=True,  lastReal=MTXF @372706 size=20
development_53_23.adt:  tail 324 bytes, allZero=True,  lastReal=MCNK @460477 size=1886
development_54_22.adt:  tail 324 bytes, allZero=True,  lastReal=MCNK @598746 size=1228
development_54_23.adt:  tail 324 bytes, allZero=True,  lastReal=MCNK @487505 size=1228
```

Every tail is **pure zero padding**. 19 files have 16 zero bytes after their last real chunk; 3
files have 324 zero bytes and end at the last `MCNK` (their trailing `MFBO`/`MTXF` are absent).
The chunk data itself is complete.

`trim_adt_trailing_zeros.py` strips the padding and re-quarantines the removed bytes. After the
trim: `files=2364 passed=2364 FAILED=0`.

## 2. Multi-era donor matching

`multi_era_donor_matcher.py` embeds each development minimap (32×32 RGB + gradient, L2-normalised)
and matches it against each donor era, preferring 3.0.1.

```
development minimaps: 2252
3.0.1: 736 donor minimaps  -> 2117 strong matches (similarity >= 0.82)
3.3.5: 988 donor minimaps  -> 2151 strong matches
development tiles with a donor: 2160/2252
  chosen from 3.0.1: 2117
  chosen from 3.3.5: 43
ledger: output/multi_era_donor_matches.json
elapsed: 6.5s
```

The earlier `match_development_to_northrend.py` reproduces the 3.0.1 arm exactly (2,117 matches;
`development_16_33` best match `Northrend_36_16`, score `0.9135`).

## 3. What is ready for the mesh transfer

The donor ADT arrays are in the v60 zarr stores, not the client MPQs:
`output/datasets/v60/3_0_1_8303-Northrend.zarr`, `3_0_1_8303-Kalimdor.zarr`, and 35 instance
stores. Each store carries `height_257`, `minimap_rgb`, `wdl_outer_17`, and the object masks.

The mesh transfer is therefore: for each matched development tile, read the donor store's
`height_257`, sample the 145 MCVT positions per chunk, and overwrite only MCVT/MCNR in the
development ADT — the same byte-level patch the PM4 merger already uses.

That step is **not implemented yet**. The matcher and the ledger are the inputs it needs.

## What this settles

- **Settles:** the 22 Museum validation failures are trailing zero padding, not corrupt chunks.
  They trim to valid files.
- **Settles:** development↔donor matching works for 3.0.1 (2,117) and 3.3.5 (43 fill-ins).
- **Does not settle:** the mesh transfer itself, and whether a donor `height_257` is a
  full-resolution match for a development tile (the matcher scores minimap similarity, not WDL
  equality; a WDL confirmation pass is still needed).
- No runtime, visual or client proof is claimed.

## Residual gaps

- The matcher uses visual similarity; a WDL-equality gate would reject false positives.
- 4.0.1 alpha minimaps are not present in `output/`; that era is not matched yet.
- The mesh transfer has not been run.