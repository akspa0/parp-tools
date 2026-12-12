# MCNK header tail layout — Blizzard ground truth (2026-12-12)

Resolution of the `de622cf3` regression. That commit rewrote the MCNK header tail to a
"standard LK layout" (posZ at `0x64`, ofsSndEmitters `0x54`, nSndEmitters `0x58`,
ofsMCCV `0x70`, ofsMCLV `0x74`). Byte-level dumps of Blizzard's own files prove that
layout wrong for every corpus this pipeline touches, and the rewrite broke donor
reading (full-corpus brush-apply: written 18,469 → 4,145, edge conflicts 5,584 → 19,908).

## Measured layout (all three sources agree)

| offset | field | evidence |
|--------|-------|----------|
| `0x54` | 0 (unused/ofsMCSE slot) | 0 in every dumped chunk |
| `0x58` | declared MCNK size (bookkeeping) | equals the chunk header's own size field exactly |
| `0x5C` | 0 | — |
| `0x60` | payload size (bookkeeping) | equals declared size − 8 exactly |
| `0x64` | small int (NOT a float height) | 8 (Deadmines), 812 (Azeroth ocean); as float ≈ 1e-42 |
| `0x68` | posX | exactly `(32 − tileY) × 533.333` |
| `0x6C` | posY | exactly `(32 − tileX) × 533.333` |
| `0x70` | **posZ / base height** | plausible terrain Z; proven by native-WDL exact match |
| `0x74` | ofsMCCV (0 = none) | 0 in no-MCCV chunks |
| `0x78` | ofsMCLV (0 = none) | 0 |

## Source 1 — 3.3.5 retail client (H:\CLIENTS\WoW335\3.X_Retail_Windows_enUS_3.3.5.12340)

`DeadminesInstance_30_30.adt`, extracted via `converter extract-map`, chunk (0,0),
declared size 1732:

```
0x54 i32=0            0x58 i32=1732 (declaredSize)  0x5C i32=0
0x60 i32=1724 (size-8)  0x64 i32=8   (f32 ≈ 1.1e-44)
0x68 f32=1066.667  = (32-30)*533.333  -> posX
0x6C f32=1066.667  = (32-30)*533.333  -> posY
0x70 f32=0.0                          -> posZ (instance floor; all 256 chunks 0)
0x74 i32=0            0x78 i32=0
```

All 256 chunks: `0x64` = int 8 (denormal float), `0x70` = 0.0f.

## Source 2 — 3.0.1 beta donor (Wrath 3.0.1.8303 MPQ, corpus donor cache)

`3-0-1-8303_Azeroth_26_50.adt`, chunk (0,0), declared size 2552:

```
0x58 i32=2552 (declaredSize)   0x60 i32=1740 (payload size)   0x64 i32=812 (f32 ≈ 1.1e-42)
0x68 f32=-9600     = (32-50)*533.333 -> posX
0x6C f32=3200      = (32-26)*533.333 -> posY
0x70 f32=-515.5638                   -> posZ (ocean floor)
```

MCVT (via ofsHeight 0x14 = 136) holds small RELATIVE heights (0..0.152), so
absolute = base@0x70 + MCVT.

## Source 3 — decisive functional proof (corpus inventory)

`donor-corpus-301-8303-adt/inventory.json`: ADT-derived outer heights read with
base@`0x70` match the clients' own native WDL files **exactly**
(`nativeMaxDeltaYd: 0` on e.g. Kalimdor_0_0, outer heights ≈ −515). Reading base
from `0x64` (≈ 0) yields MCVT-relative values (0..0.152) that cannot match the
native WDL. The pre-`de622cf3` reader was correct.

## Operator context

The `original_development` corpus files are **Cataclysm split ADTs** (operator
confirmation, 2026-12-12) — same tail structure as the retail/beta dumps above.

## Consequences fixed by the revert

- `LkAdtWriter`: posZ back at `0x70`, ofsSndEmitters `0x58`, nSndEmitters `0x5C`,
  ofsMCCV `0x74`, ofsMCLV `0x78`. (Under the wrong layout the writer put the MCCV
  offset integer into the posZ slot — a real client would read terrain Z ≈ 0.)
- `LkAdtReader` + viewer `Mcnk.ReadHeader`: base height from `0x70`; the viewer's
  position block corrected to Z@`0x70`, X@`0x68`, Y@`0x6C` (the pre-fix viewer read
  X/Y from `0x74`/`0x78`, which hold MCCV/MCLV offsets — also wrong).
- Kept from the misdiagnosis window: MHDR offset fix (`ea72716b`), neutral MCCV in
  blanks (`cb7c6719`), MCSE overflow guard, stack-trace error output.

## Validation

- `dotnet test WowViewer.Core.Tests` focused set: 241/241 pass, including
  `WdlCellMatcherTests.MeshPreviewCopiesTwoSourceAdtsIntoAdjacentChunksInsideTarget`,
  which FAILS on `de622cf3`.
- Full corpus re-run (`brush-apply --accept-all --z-scale --blank-missing`,
  ledger `full-corpus-grouped/cell-matches-grouped.json`):
  `tiles=1496 matches=24053 written=18469 skipped=5584 conflicts=5584 unresolved=0`,
  validate 1496/1496, mcvt ok (spikeTiles=0), determinism 1498/1498 — exact recovery
  of the pre-regression numbers. Output: `output/exports/donor-brush-matcher/full-corpus-transfer-lk2`,
  provenance `full-corpus-provenance-lk2.csv` (18,469 rows).
- Output ADT spot check (`development_36_20.adt`): 465,091 bytes, MCNK 1,792 bytes,
  `0x58=1792`, `0x5C=0`, `0x68=19200`, `0x6C=6366.667`, `0x70=0`, `0x74=1204`.
- Real-client (G5) load proof remains operator-owned.
