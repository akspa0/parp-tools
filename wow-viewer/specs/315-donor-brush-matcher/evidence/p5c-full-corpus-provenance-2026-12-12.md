# P5c — Full donor corpus with per-chunk provenance · 2026-12-12

**Spec:** 315 Donor Brush / Prefab Terrain Matcher. **Phase:** US2 / P5c.
**Claim scope:** source + file evidence only. No runtime, visual, FPS or client proof.

## What this run is

The whole 1,496-tile development map, rebuilt from donor terrain on a uniform LK base, with a
per-chunk provenance table. This answers "where does the data come from and how does it map in".

## Inputs

| Item | Value |
|---|---|
| Grouped ledger | `wow-viewer/output/exports/donor-brush-matcher/full-corpus-grouped/cell-matches-grouped.json` (722 brushes / 14,568 members) |
| Base | `wow-viewer/test_data/original_development/World/Maps/development` (352 real Alpha ADTs + 1,144 absent) |
| Donor inventory | `wow-viewer/output/donor-corpus-301-8303-adt/inventory.json` (build 3.0.1.8303, 4,745 donors) |
| Output | `wow-viewer/output/exports/donor-brush-matcher/full-corpus-transfer-lk/` |
| Provenance | `wow-viewer/output/exports/donor-brush-matcher/full-corpus-provenance-lk.csv` |

## Command

```
inspect brush-apply \
  --ledger wow-viewer/output/exports/donor-brush-matcher/full-corpus-grouped/cell-matches-grouped.json \
  --base   wow-viewer/test_data/original_development/World/Maps/development \
  --out    wow-viewer/output/exports/donor-brush-matcher/full-corpus-transfer-lk \
  --accept-all --z-scale --blank-all \
  --provenance wow-viewer/output/exports/donor-brush-matcher/full-corpus-provenance-lk.csv
```

Exit **0**.

## Real output

```
brush-apply: tiles=1496 matches=24053 written=18469 skipped=5584 conflicts=5584 unresolved=0
  matches: written=18469 nonIdentity=3392 mae[min=0.000 max=0.000 mean=0.000 median=0.000 p90=0.000]yd
  validate: files=1496 passed=1496 failed=0 ok=True
  mcvt: files=1496 nonFinite=0 innerZero=38666 newInnerZero=835 wildSpans=7369 spikeTiles=0 ok=True
  determinism: files=1498 identical=1498 ok=True
  provenance: 18469 rows -> .../full-corpus-provenance-lk.csv
```

Output shape: **1,496 root ADTs, 0 zero-byte, 1,496 LK / 0 Alpha**, `development.wdt` and
`development.wdl` present.

## Where the data comes from

Provenance rows by donor map (18,469 written chunks):

| Donor map | Chunks |
|---|---:|
| Northrend | 4,599 |
| Azeroth | 2,435 |
| PVPZone03 | 2,140 |
| PVPZone04 | 1,999 |
| PVPZone01 | 1,609 |
| EmeraldDream | 1,577 |
| NorthrendBG | 1,389 |
| Kalimdor | 1,158 |
| Expansion01 | 1,022 |
| Nexus80 | 68 |
| ExteriorTest | 55 |
| ZulAman | 46 |

By transform (3,392 non-identity of 18,469):

| Transform | Chunks |
|---|---:|
| Identity | 15,077 |
| Transpose | 587 |
| Rot90 | 504 |
| FlipY | 496 |
| Rot270 | 488 |
| FlipX | 481 |
| Rot180 | 458 |
| AntiTranspose | 378 |

## How it maps in

Each provenance row is one written chunk:

```
targetTile,targetChunkX,targetChunkY,donorMap,donorTile,donorChunkX,donorChunkY,transform,zScale,zOffset,heightMaeYd
0_0,0,9,Kalimdor,44_25,7,8,AntiTranspose,1,82,0
0_0,1,6,Azeroth,32_53,10,7,Identity,0.998775,-35.91177,0
```

Read as: target tile `0_0`, chunk `(0,9)` takes its 145 MCVT heights from Kalimdor tile `44_25`,
chunk `(7,8)`, under `AntiTranspose` with `zScale=1`, `zOffset=82` yd, exact match (`heightMaeYd=0`).
The transfer writes the donor cell's 145 vertices into the target chunk's 145 vertices through
`WdlCellTransfer.Local` (1:1 local coordinates), then `FillMixedParity` fills the mixed-parity
vertices for the written cells only.

## Corrections made during this run

1. **`--accept-all` skipped the unique matches.** It accepted only brush members (14,568), so a
   "full corpus" run wrote only the grouped subset. It now accepts every row with a donor payload;
   written went from 14,568 to 18,469.
2. **Mixed-format output.** The staging loop copied the real base ADT even under `--blank-all`, so
   the 352 Alpha-format tiles stayed Alpha and the map was 1,144 LK + 352 Alpha. A map folder must
   be one format. `--blank-all` now generates a blank LK base for every tile: 1,496/1,496 LK.
3. **MCVT gate false positives.** A written chunk with all-zero inner vertices and non-zero corners
   is a legitimate donor bowl (the WDL cell's inner sample is 0), and a few wild chunks are
   legitimate steep terrain (`13_35`: 11 of 256, max 449 yd). The ghost spike was 250 of 256 chunks
   wild on one tile. The gate now fails on spike **tiles** (more than half the chunks wild) and
   reports `newInnerZero`/`wildSpans` as informational.

## Open

- Operator G5 viewer proof of `full-corpus-transfer-lk/` is owed; no visual claim is made.
- 5,584 matches were withheld on edge conflict (correct, not fabricated).
- The 352 real-ADT tiles are rebuilt from donor terrain on a blank base, so their original
  development detail is not preserved. The T046 "keep original when >= 60% of Museum detail" rule is
  not implemented in `brush-apply`; this run is donor-only by design.
- `heightMaeYd` is degenerate at 0 because the accepted matches are exact.
