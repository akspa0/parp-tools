# Donor brush writer — neighbour feather + donor texturing (2026-12-14)

**Scope:** Spec 315 US2/US3 writer (`DonorBrushTransfer`) and the datastore transfer path
(`brush-apply --from-datastore`, `brush-fill --from-datastore`).

## Defect (operator diagnosis, confirmed)

`DonorBrushTransfer.Apply` writes each accepted chunk's 145 MCVT vertices into the tile's shared
257×257 lattice. Because the lattice is shared, a written chunk's perimeter is also its eight
neighbours' perimeter. `MuseumPm4MapMerger.PatchTileTerrainFromHeight257` then rewrites every chunk
whose MCVT changed, so each neighbour kept the donor edge but its **base interior** — a one-chunk
cliff ("chunk spike"). The old test `ApplyWritesMatchedChunkPreservesOthersAndIsDeterministic`
explicitly skipped chunks `1, 16, 17` and never checked normals, so the defect was invisible.

## Fix

- `DonorBrushTransfer.Apply` now tracks the written chunk indices per tile and calls
  `FeatherNeighbourRing(field, baseField, writtenChunks)` after the edits and mixed-parity fill.
- `FeatherNeighbourRing` keeps every written chunk's own vertices fixed and rebuilds each
  non-written ring chunk's interior as a **Coons patch** of its four edge deltas: the shared edge
  keeps the donor height, the far edge stays at the base height, and the interior transitions
  smoothly. Because the far edge is unchanged, chunks two or more chunks away are never touched
  (no cascade).
- Normals are already encoded from the continuous lattice (`EncodeTileNormals`), so the feathered
  lattice yields identical normals on both sides of every seam.

## Texturing

`DonorBrushTransfer` deliberately preserves every non-mesh byte, so a written chunk kept the base
tile's textures — absent on a blank base, hence gray. New
[`DonorBrushTextureTransfer`](../../../src/core/WowViewer.Core.IO/Maps/DonorBrushTextureTransfer.cs)
rebuilds each affected tile through `LkAdtReader`/`LkAdtWriter`, replacing only the written chunks'
`Layers`/`AlphaMapData`/`AlphaMapSize`/`NLayers` and merging the donor's MTEX names into the tile
table. `DonorBrushApplySupport.BuildTextureResolver` reads the archive's `mcly_texture_ids`,
`alpha_256` and `mtex_texture_paths` and builds the per-chunk layers with
`LkAdtAlphaEncoder.BuildLayers`. Wired into `brush-apply --from-datastore` and
`brush-fill --from-datastore`; the MPQ path is unchanged. The determinism gate now re-applies the
texture step on its temp copy so textured output stays byte-deterministic.

## Files changed

- `src/core/WowViewer.Core.IO/Maps/DonorBrushTransfer.cs` — `writtenChunksByTile`, `FeatherNeighbourRing`.
- `src/core/WowViewer.Core.IO/Maps/DonorBrushTextureTransfer.cs` — new.
- `tools/inspect/WowViewer.Tool.Inspect/DonorBrushApplySupport.cs` — texture resolver, texture step, determinism plumbing, `textured=` output.
- `tools/inspect/WowViewer.Tool.Inspect/DonorBrushFillSupport.cs` — texture step, determinism plumbing, `textured=` output.
- `tests/WowViewer.Core.Tests/DonorBrushTransferTests.cs` — `ApplyFeathersEveryNeighbourAndKeepsSeamsManifold`, `TextureTransferRebuildsWrittenChunkWithDonorLayers`.

## Verification

| Command | Result |
|---|---|
| `dotnet test .../WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~DonorBrush"` | **45 passed / 0 failed** |
| `dotnet build .../WowViewer.Tool.Inspect.csproj -c Debug` | **0 errors** (2 NU1902 warnings) |
| `dotnet build WowViewer.slnx -c Debug` | blocked by the operator's running viewer (`ParpToolsWoWViewer`, PID 35948) holding viewer DLLs — 12 `MSB3027`/`MSB3021` copy-lock errors, **0 `CS` errors**; viewer not killed |

The new manifold test uses an interior chunk `(5,5)`, a large donor delta, and asserts: (1) the
target's 145 vertices equal the donor mesh; (2) all eight neighbours' shared heights **and normals**
equal the target's; (3) the ring interior actually moved; (4) chunks two or more away are unchanged.

## Bounded real run (2026-12-14)

Command (from `i:/parp/parp-tools`):

```
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug --no-build -- brush-apply --ledger wow-viewer/output/exports/donor-brush-matcher/full-corpus-grouped/cell-matches-grouped.json --base wow-viewer/output/exports/world/maps/development --out wow-viewer/output/exports/donor-brush-matcher/neighbour-feather-2026-12-14 --from-datastore wow-viewer/output/zarr/donor-archive --rev-id 01M9QRGXMW9T126DWCSXC910ZB --tiles 0_0,1_0 --accept-all
```

Result (exit 0):

```
brush-apply: tiles=2 matches=27 written=12 skipped=15 conflicts=15 unresolved=0 resolutionSkipped=0 textured=12
  tile 0_0: written=11 blank=0 span=1033.472yd nonFlat=246
  tile 1_0: written=1 blank=0 span=468.167yd nonFlat=102
  validate: files=2 passed=2 failed=0 ok=True
  mcvt: files=2 nonFinite=0 innerZero=23 newInnerZero=0 wildSpans=18 spikeTiles=0 ok=True
  determinism: files=4 identical=4 ok=True
```

`textured=12` proves the donor MCLY/MCAL/MTEX step ran on every written chunk; the output ADTs grew
from 304,256 B (base `development_0_0.adt`) to 392,367 B. `newInnerZero=0` and `spikeTiles=0` show
the feather did not introduce the spike signature. The 15 conflicts are the existing edge-conflict
rule (two matches sharing an edge with different heights), unchanged. The report
`brush-apply-report.json` carries `"textured":12`.

Full solution build after the viewer closed: `dotnet build WowViewer.slnx -c Debug` → **0 errors**
(18 pre-existing warnings).

## Full corpus run (2026-12-14)

Command (from `i:/parp/parp-tools`):

```
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug --no-build -- brush-apply --ledger wow-viewer/output/exports/donor-brush-matcher/full-corpus-grouped/cell-matches-grouped.json --base wow-viewer/output/exports/world/maps/development --out wow-viewer/output/exports/donor-brush-matcher/neighbour-feather-full-2026-12-14 --from-datastore wow-viewer/output/zarr/donor-archive --rev-id 01M9QRGXMW9T126DWCSXC910ZB --accept-all --blank-missing
```

Result (exit 0):

```
brush-apply: tiles=1496 matches=24053 written=18466 skipped=5587 conflicts=5587 unresolved=0 resolutionSkipped=0 textured=16059
  validate: files=1496 passed=1496 failed=0 ok=True
  mcvt: files=1496 nonFinite=0 innerZero=18613 newInnerZero=16 wildSpans=12000 spikeTiles=0 ok=True
  determinism: files=1498 identical=1498 ok=True
```

`spikeTiles=0` across all 1,496 tiles is the writer fix holding at corpus scale. `textured=16059`
chunks received donor MCLY/MCAL/MTEX. The 5,587 conflicts are the existing edge-conflict rule.

## Blank vs data tile (2026-12-14)

`36_20` has no base ADT (blank base, `--blank-missing`); `39_16` has a real non-flat base. Both
rendered with the new `adt render` height mode:

```
adt render --input .../development_36_20.adt --output .../render_36_20.png
adt render --input .../development_39_16.adt --output .../render_39_16.png
```

`36_20`: 239 written / 256 non-flat, span 364 yd. `39_16`: 10 written / 256 non-flat, span 762 yd.
Both pass validate, `newInnerZero=0`, `spikeTiles=0`, determinism 4/4. The dark rectangles on
`36_20` are the 17 ledger rows the matcher left `flat` (no donor payload), not a writer defect;
`brush-fill` reports `absent=0` for that tile, so they are a matcher-coverage gap.

## Not proven

No runtime/visual/FPS/client-load claim. The operator still owns the viewer proof and any real
archive run. The texture step rebuilds the tile (byte layout changes) — it is opt-in via the
datastore path, and the MPQ path keeps the byte-preserving terrain-only behaviour.
