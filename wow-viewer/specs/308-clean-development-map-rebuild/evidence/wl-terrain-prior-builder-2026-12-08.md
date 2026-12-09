# WL* terrain prior in the clean builder — 2026-12-08

**Type:** §9.2 receipt. **Owning spec:** 308 (`T050`–`T052`, `FR-009`–`FR-011`, `SC-006`).
**Epic:** 311 slice S1 (WS-2 Phase 5), gate **G1**.
**Code:**
[`MuseumPm4MapMerger.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/MuseumPm4MapMerger.cs)
(`CleanDevelopmentMapResult.WlTerrainPrior`, `MergeWithDevelopmentTerrain` precedence,
`PatchTerrainFromDevelopment` `HadTerrain`, `LoadWlLiquid`, `ApplyWlTerrainPriors`,
`WriteFlatTerrainPrior`),
[`WlTerrainPrior.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/WlTerrainPrior.cs)
(manifest records, JSON writer/reader, read-only probe),
[`Pm4InvestigationCommandSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4InvestigationCommandSupport.cs)
(`clean-development-map` counts + `wl-terrain-prior` subcommand),
[`CleanDevelopmentMapTests.cs`](../../../tests/WowViewer.Core.Tests/CleanDevelopmentMapTests.cs)
(4 new tests).

## Task

Spec 308 Phase 5: record the `WL*` water-plane Z per tile in the clean-development-map builder,
write a flat MCVT terrain prior for tiles that have a `WL*` body but no terrain signal, mark those
tiles `prior-only`, and add a probe that verifies the prior sits inside the ±2.7 yd band and is never
counted as real terrain.

## Precedence (explicit, documented in code)

Highest first:

1. **real development ADT terrain** — non-empty file with at least one MCVT chunk;
2. **ghost-rebuilt terrain** — from PM4 portal links;
3. **existing Museum terrain**;
4. **`WL*` prior-only flat plane**.

A tile with any real terrain signal is never `prior-only`. A zero-byte development ADT is *not* a
terrain signal, so such a tile can be prior-only. The prior is an input for the future
minimap-based deterministic model, not a claim of real terrain (Epic 311 invariant 3).

## Commands and exit status

```
dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug
  -> exit 0, 0 Error(s)

dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~CleanDevelopmentMap"
  -> exit 0, Passed! Failed: 0, Passed: 5, Total: 5

dotnet run --project tools/inspect/WowViewer.Tool.Inspect -c Debug -- \
  pm4-investigation clean-development-map \
  --museum test_data/WoWMuseum/335-dev/World/Maps/development \
  --dev-adt test_data/development/World/Maps/development \
  --pm4-src test_data/development/World/Maps/development \
  --out output/exports/clean_development_wlprior --map development
  -> exit 0, elapsed 00:00:13.24

dotnet run --project tools/inspect/WowViewer.Tool.Inspect -c Debug --no-build -- \
  pm4-investigation wl-terrain-prior --out output/exports/clean_development_wlprior
  -> exit 0

dotnet run --project tools/inspect/WowViewer.Tool.Inspect -c Debug --no-build -- \
  adt validate --input output/exports/clean_development_wlprior
  -> exit 0, files=2303 passed=2303 FAILED=0

# reproducibility: second build into output/exports/clean_development_wlprior_repro, then SHA-256
# compare of every file; the repro folder was removed after the comparison.
  -> exit 0, elapsed 00:00:12.55, files A=2995 B=2995, differing=0 missing=0
```

## Build output (real)

```
output: output/exports/clean_development_wlprior
  museum tiles: 2303
  development ADTs: 466
  tiles patched from development terrain: 405
  museum-only tiles copied verbatim: 1898
  chunks terrain replaced: 1992
  chunks kept: 88120
  ghost tiles rebuilt from PM4 links: 37
  ghost tiles without link geometry: 22
  PM4 files copied: 616
  WDT tiles: 2297
  WL* files: 70
  WL* tiles with a body: 76
  WL* tiles with real terrain: 61
  WL* ghost-rebuilt tiles: 0
  WL* prior-only tiles: 15 (written: 15)
  WL* prior manifest: output/exports/clean_development_wlprior\wl_terrain_prior_manifest.json
```

The 53 `no MCVT, Museum terrain kept` warnings are the zero-byte development ADTs; none of them
carries a `WL*` body, so they do not change the prior-only count.

## Probe output (real)

```
output: output/exports/clean_development_wlprior
manifest: output/exports/clean_development_wlprior\wl_terrain_prior_manifest.json
  WL* tiles with a body: 76
  real-terrain tiles: 61
  ghost-rebuilt tiles: 0
  prior-only tiles: 15 (written: 15)
  prior-only verified flat at plane Z: 15/15
  prior-only / real-terrain overlap: 0
  failures: 0
    17_15: planeZ=0.133 band=[-2.567, 2.833] maxDev=0.0000 flat=True inBand=True
    17_16: planeZ=0.133 band=[-2.567, 2.833] maxDev=0.0000 flat=True inBand=True
    17_17: planeZ=0.133 band=[-2.567, 2.833] maxDev=0.0000 flat=True inBand=True
    17_18: planeZ=0.133 band=[-2.567, 2.833] maxDev=0.0000 flat=True inBand=True
    17_19: planeZ=-0.002 band=[-2.702, 2.698] maxDev=0.0000 flat=True inBand=True
    17_20: planeZ=-0.002 band=[-2.702, 2.698] maxDev=0.0000 flat=True inBand=True
    18_15: planeZ=0.133 band=[-2.567, 2.833] maxDev=0.0000 flat=True inBand=True
    18_16: planeZ=0.234 band=[-2.466, 2.934] maxDev=0.0000 flat=True inBand=True
    18_17: planeZ=0.133 band=[-2.567, 2.833] maxDev=0.0000 flat=True inBand=True
    18_20: planeZ=-0.002 band=[-2.702, 2.698] maxDev=0.0000 flat=True inBand=True
    19_16: planeZ=1.347 band=[-1.353, 4.047] maxDev=0.0000 flat=True inBand=True
    19_18: planeZ=-96.325 band=[-99.025, -93.625] maxDev=0.0000 flat=True inBand=True
    19_19: planeZ=-163.734 band=[-166.434, -161.035] maxDev=0.0000 flat=True inBand=True
    20_16: planeZ=1.347 band=[-1.353, 4.047] maxDev=0.0000 flat=True inBand=True
    34_48: planeZ=78.796 band=[76.096, 81.496] maxDev=0.0000 flat=True inBand=True
```

The plane Z values match the independent Python probe
([`wl-terrain-prior-2026-12-08.md`](wl-terrain-prior-2026-12-08.md)) to 3 decimals.

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| T050 every `WL*` tile records plane Z | manifest `tilesWithBody=76`, `wlFiles=70`; each tile has `planeZ`, `bandLow`, `bandHigh`, `terrainSource` |
| T051 flat MCVT prior for no-terrain-signal tiles | 15 prior-only tiles, `priorOnlyWritten=15`; probe `maxDev=0.0000` on all 15 |
| T051 precedence: real terrain never prior-only | 61 real-terrain WL* tiles, `priorOnly=false`; 0/61 changed vs the previous clean build |
| T051 zero-byte dev ADT is not a signal | 53 zero-byte dev ADTs keep Museum terrain; none has a `WL*` body |
| T052 probe reports plane Z + ±2.7 yd band | `wl-terrain-prior` prints all 15 tiles with `band=[planeZ-2.7, planeZ+2.7]` |
| T052 prior inside the band | `inBand=True` on 15/15; `maxDev=0.0000` |
| T052 prior never counted as real terrain | `real-terrain tiles: 61`, `prior-only tiles: 15`, `overlap: 0`, `failures: 0` |
| SC-001 100% validate | `files=2303 passed=2303 FAILED=0` |
| SC-006 prior-only recorded with flat prior | manifest `priorOnlyTiles=15`, `priorOnlyWritten=15`; 15/15 output ADTs changed vs the previous clean build |
| G1 two runs byte-identical | 2,995 files each, `differing=0 missing=0` (SHA-256) |
| Focused tests | `CleanDevelopmentMapTests`: 5/5 pass (prior-only flat, real terrain untouched, 0-sea-level `WLW` + real dev ADT not prior-only, manifest count separation) |

## What this settles

- **Settles:** every tile with a `WL*` body (76) records its mean plane Z in the result and in
  `wl_terrain_prior_manifest.json`.
- **Settles:** the 15 tiles with a `WL*` body and no real terrain signal get a flat MCVT prior at the
  plane Z, are marked `prior-only`, and are hard-separated from the 61 real-terrain tiles.
- **Settles:** the prior is flat at the plane by construction (`maxDev=0.0000`) and inside the
  ±2.7 yd band; the probe exits non-zero on any failure.
- **Settles:** the prior pass does not touch real-terrain tiles (0/61 changed) and the whole output
  validates 100% and is byte-reproducible.
- **Does not settle:** runtime, visual, FPS, audio or client behaviour. No viewer, GPU or client
  proof is claimed; live visual confirmation is operator-owned.
- **Does not settle:** the minimap-based deterministic model that will refine the prior. It is not
  designed or built yet.

## Residual gaps

- The 15 prior-only tiles now carry a flat plane instead of the Museum reconstruction. That is the
  intended Phase 5 behaviour, but it is a visible change on those tiles and needs operator visual
  confirmation.
- The 22 geometry-less ghost tiles and the 53 zero-byte development ADTs still keep Museum terrain.
- The 61 development ADTs outside the WDT remain out of scope.
