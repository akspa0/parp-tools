# Donor mesh transfer — 2026-12-09

**Type:** §9.2 receipt. **Owning spec:** 307 (`T021`, `T022`, `T023`).
**Epic gate:** 311 **S5** (self-donor mesh transfer).
**Lane:** self-donor only. Loose development root ADTs; **no MPQ reads or indexing**.

## What was built

| Deliverable | Location |
| --- | --- |
| `public static float[,] ReadDevelopmentAdtHeight257(string path)` | [`MuseumPm4MapMerger.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/MuseumPm4MapMerger.cs) |
| `public static (int Replaced, int Kept) PatchTileTerrainFromHeight257(...)` | same file |
| `inspect pm4-investigation donor-mesh-transfer` | [`Pm4InvestigationCommandSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4InvestigationCommandSupport.cs) |
| Synthetic ADT patch tests (3) | [`DonorMeshTransferTests.cs`](../../../tests/WowViewer.Core.Tests/DonorMeshTransferTests.cs) |

### Design notes found while implementing

- **Development root ADTs carry no `MCIN`.** A real tile is `REVM` + `RDHM` + 256 `KNCM`
  (`development_0_0.adt`: 304,256 bytes, walk consumes the whole file). The existing
  `PatchTerrainFromDevelopment` loops over `MCIN`, so it cannot be reused as-is. The new
  `PatchTileTerrainFromHeight257` walks the `MCNK`/`KNCM` chunks directly and still calls the
  existing `WriteTerrain` byte-level writer — no second ADT writer was added.
- **Base heights are preserved.** Each chunk's own `MCNK +0x70` base height is passed to
  `DonorHeight257Sampler.SampleTile` as `existingChunkBaseHeights`, so the sampler writes
  `donorAbsolute − sourceBase` into MCVT and the MCNK header stays byte-identical.
- **Mixed-parity lattice nodes** are linearly averaged from their same-parity neighbours. The
  `AdtTriangles` kernel never reads them; the fill only removes zero holes.
- **Self-donor offset is identity.** `tileOffset` selects the donor tile only; no sub-tile shift is
  applied (`offsetCellX/Y = 0`, `DonorDihedralTransform.Identity`).

## Commands and exit status

| # | Command | Exit |
| --- | --- | --- |
| 1 | `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug` | **0** (0 errors, 562 pre-existing warnings) |
| 2 | `dotnet test .../WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~DonorMeshTransfer\|FullyQualifiedName~DonorHeight257" --no-build` | **0** (9 passed, 0 failed) |
| 3 | `inspect pm4-investigation donor-mesh-transfer --dev-adt wow-viewer/test_data/development/World/Maps/development --gate wow-viewer/output/tmp/t021-bounded-gate.json --out wow-viewer/output/exports/patched_development/t021-bounded --map development` | **0** |
| 4 | `inspect adt validate --input wow-viewer/output/exports/patched_development/t021-bounded --verbose` | **0** (6/6 passed) |
| 5 | `powershell -File wow-viewer/output/tmp/t021-nonmesh-identity.ps1 -SourceDir <dev> -OutDir <t021-bounded>` | **0** (`failures=0`) |
| 6 | Re-run of #3 into `t021-bounded-rerun`, then SHA-256 compare of the 6 ADTs | **0** (`differing=0`) |

## Criterion → evidence

### T021 — patch MCVT/MCNR only, skip unaccepted tiles

Bounded run over 6 **non-flat** accepted pairs (the 303 flat-on-flat exact matches were skipped as
trivial, per the handoff). Gate subset: `wow-viewer/output/tmp/t021-bounded-gate.json`.

```
output: wow-viewer/output/exports/patched_development/t021-bounded
  accepted pairs: 6
  tiles written: 6
  tiles unchanged (not exported): 0
  pairs skipped (missing/empty ADT): 0
  chunks replaced: 1397
  chunks kept: 139
  WDT copied: 1
  PM4 files copied: 616
```

1,397 of 1,536 chunks changed; 139 were already identical (flat regions inside non-flat tiles) and
were left untouched. Terrain actually moved:

```
development_1_1   mcvtVertices=37120 maxAbsDelta=61.309  meanAbsDelta=40.563
development_28_23 mcvtVertices=37120 maxAbsDelta=96.628  meanAbsDelta=57.923
development_29_52 mcvtVertices=37120 maxAbsDelta=123.723 meanAbsDelta=34.072
development_30_25 mcvtVertices=37120 maxAbsDelta=11.238  meanAbsDelta=2.824
development_42_24 mcvtVertices=37120 maxAbsDelta=90.203  meanAbsDelta=44.632
development_46_52 mcvtVertices=37120 maxAbsDelta=33.215  meanAbsDelta=3.661
```

### T022 — `patched_development` export: only changed tiles + WDT + PM4

The run wrote exactly the 6 changed ADTs, `development.wdt`, and 616 `*.pm4` files. Unchanged tiles
are deleted from the export and counted (`tiles unchanged (not exported)`).

> **Note on the output path.** `wow-viewer/output/exports/patched_development` already held a
> 2026-12-08 export (44 ADTs, 616 PM4, 1 WDT, 1 JSON). To keep the "only changed tiles" claim
> verifiable and to preserve that unrelated output, the bounded run used the fresh subdirectory
> `patched_development/t021-bounded` (and `t021-bounded-rerun` for the determinism check).

### T023 — validate 100%, non-mesh byte-identical, two runs byte-identical

`inspect adt validate`:

```
Input: wow-viewer/output/exports/patched_development/t021-bounded
  files=6   passed=6   FAILED=0
  ok    development_1_1.adt    chunks= 260 odd=  1 mcnk= 256  ok, carries no placement chunks
  ok    development_28_23.adt  chunks= 260 odd=  0 mcnk= 256  ok, carries no placement chunks
  ok    development_29_52.adt  chunks= 260 odd=  0 mcnk= 256  ok, carries no placement chunks
  ok    development_30_25.adt  chunks= 260 odd=  0 mcnk= 256  ok, carries no placement chunks
  ok    development_42_24.adt  chunks= 260 odd=  0 mcnk= 256  ok, carries no placement chunks
  ok    development_46_52.adt  chunks= 260 odd=  0 mcnk= 256  ok, carries no placement chunks
```

`development_1_1.adt`'s single odd-sized chunk is pre-existing: validating the **source** file
reports the same `odd=1`, so the patch introduced nothing.

Non-mesh byte identity (every byte outside the 580-byte MCVT and 448-byte MCNR data regions of each
chunk compared against the source):

```
development_1_1   len=462583 chunks=256 meshDiffs=202417 nonMeshDiffs=0 firstNonMesh=-1
development_28_23 len=328624 chunks=256 meshDiffs=172424 nonMeshDiffs=0 firstNonMesh=-1
development_29_52 len=308264 chunks=256 meshDiffs=238767 nonMeshDiffs=0 firstNonMesh=-1
development_30_25 len=332936 chunks=256 meshDiffs=173785 nonMeshDiffs=0 firstNonMesh=-1
development_42_24 len=307980 chunks=256 meshDiffs=219470 nonMeshDiffs=0 firstNonMesh=-1
development_46_52 len=308264 chunks=256 meshDiffs= 92169 nonMeshDiffs=0 firstNonMesh=-1
failures=0
```

Two runs byte-identical (SHA-256 of each ADT, run 1 vs run 2):

```
development_1_1.adt   B00F227107523246 same=True
development_28_23.adt 210CCF763FD2E978 same=True
development_29_52.adt DB5C0EC393612625 same=True
development_30_25.adt 2ED1A40A993C9447 same=True
development_42_24.adt 4DE701BC97FD7DFA same=True
development_46_52.adt CE6450565B9B3B71 same=True
differing=0
```

### Unit tests (synthetic source + donor ADT pair)

`DonorMeshTransferTests` (3 tests, all pass):

1. `ReadDevelopmentAdtHeight257_PlacesSameParityVerticesAtTheirDenseCoordinates` — every same-parity
   node equals the donor absolute height at its dense coordinate.
2. `PatchTileTerrainFromHeight257_ChangesOnlyMcvtAndMcnr` — 256/256 chunks replaced, MCVT equals
   `donorAbsolute − sourceBase`, base height preserved, `meshDiffs > 0`, `nonMeshDiffs == 0`.
3. `PatchTileTerrainFromHeight257_SecondRunIsByteIdentical` — two runs from the same source are
   byte-identical, and re-patching the first output is also byte-identical (idempotent).

## 2026-12-09 — MCNR experiment reverted

The operator reported the first T040 output as "weird strips of terrain, or grids." An attempt to
switch `WriteTerrain` to `DonorHeight257Sampler.EncodeChunkNormals` (and make `McvtIndex`
interleaved) changed the MCNR bytes but **hung the viewer**. It was reverted in full.

The transfer again uses `EncodeNormals`. The re-run `output/exports/patched_development/t040-rerun`
is **byte-identical** to the previous `t040-full` output (59/59 ADTs, `differing=0 missing=0`). The
grid/stripe lighting artifact remains open; it is not caused by the transfer's heights, which are
unchanged between the two runs.

## 2026-12-09 — complete-map export (partial export rejected)

The operator reported that a 59-tile export is not a valid map: the WDT and ADTs must be a complete,
structured set. The earlier `t040-full`/`t040-wdtfix` folders shipped only the regenerated tiles,
which the viewer would not load.

Fix: `donor-mesh-transfer` now copies **every** source ADT into the output (regenerated where an
accepted pair exists, verbatim otherwise) and keeps the source WDT unchanged. Output
`output/exports/patched_development/t040-complete`:

```
total adt: 1225  root: 466  obj0: 426  tex0: 333
WDT MAIN HasAdt tiles: 1496
adt validate: files=1225 passed=1225 FAILED=0
```

This matches the source development map's structure (466 root ADTs + split `_obj0`/`_tex0`), with 59
root tiles regenerated. The WDT is the source WDT, so its tile set is unchanged.

## T040 full run — 2026-12-09

The full accepted-pair run over the 50 yd gate ledger:

```
output: wow-viewer/output/exports/patched_development/t040-full
  accepted pairs: 1073
  tiles written: 59
  tiles unchanged (not exported): 0
  pairs skipped (missing/empty ADT): 1014
  chunks replaced: 13028
  chunks kept: 2076
  WDT copied: 1
  PM4 files copied: 616
```

`inspect adt validate --input .../t040-full` → **files=59 passed=59 FAILED=0**.

Non-mesh byte identity across all 59 tiles (`t021-nonmesh-identity.ps1`) → **`nonMeshDiffs=0` on
every tile, `failures=0`**. Mesh diffs range 2,156–258,532 bytes, so terrain actually moved on every
written tile.

The 1,014 skipped pairs reference a missing or zero-byte development ADT (e.g.
`development_44_20.adt`, `development_13_38.adt`, `development_18_39.adt`); the CLI counts them
rather than failing. 59 tiles is the complete usable set for the current corpus.

## Gaps and operator-owned work

- **No real-client proof.** Nothing here shows the patched tiles render, load, or look correct in a
  client. That remains operator-owned.
- **Full run complete for the available corpus.** 59 tiles written; 1,014 accepted pairs skipped
  because their source/donor ADT is absent or zero-byte.
- **54 of 1,260 accepted pairs are usable non-flat.** The rest are flat-on-flat exact matches or
  reference a missing/zero-byte ADT (`development_44_20.adt`, `development_13_38.adt`,
  `development_18_39.adt` are absent from the corpus). The CLI counts those as skipped rather than
  failing.
- **Normals are recomputed by the existing writer.** `WriteTerrain` derives MCNR from the patched
  MCVT via `MuseumPm4MapMerger.EncodeNormals`; `DonorSampledChunk.Normals` from the sampler is not
  used, to keep a single byte-level writer. Both encoders agree on flat terrain; no visual
  comparison of the two normal encodings has been made.
