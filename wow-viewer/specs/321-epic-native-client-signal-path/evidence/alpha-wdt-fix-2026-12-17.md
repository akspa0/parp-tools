# Epic 321 — Alpha 0.5.3 native paint dump fix (2026-12-17)

**Operator report:** the tooling tried reading ADTs out of the 0.5.3 client, which uses
MPQ-compressed alpha WDTs. That is why there is a separate reader for the Alpha client data.

## Root cause

`AdtNativePaintDumpSupport.RunClient` always probed
`World\Maps\<map>\<map>_<x>_<y>.adt` through `MpqArchiveCatalog`. That is correct for LK/Cata
clients (loose ADTs) but wrong for Alpha 0.5.3, where every tile lives inside the monolithic
alpha WDT (`World\Maps\<map>\<map>.wdt`) and there are no loose ADTs. The 0.5.3 run therefore
reported `missing-adt` for every tile and exited 1 (`evidence/dump-053.md`).

## Fix

`wow-viewer/tools/inspect/WowViewer.Tool.Inspect/AdtNativePaintDumpSupport.cs`:

- `RunClient` now reads the map WDT first and checks `AlphaWdtReader.IsAlphaWdt(wdtBytes)`.
- **Alpha path:** enumerate tiles with `AlphaWdtReader.ReadExistingTiles` (or `--tiles`), read
  each tile with `AlphaWdtReader.TryReadTile`, and write the PAINT1 binary from `AlphaTileData`
  via the new `DumpAlphaTile`:
  - layer count from `MclyLayerMask[cx, cy, l]` (contiguous from 0, max 4);
  - texture id from `MclyTextureIds[cx, cy, l]`;
  - native 64×64 alpha from `McalAlphaPackFull` (1024×1024×4, 64 px per chunk), falling back to
    the 256×256 `McalAlphaPack` (nearest-neighbour 4× upsample) only when the full pack is absent;
  - layer 0 carries no alpha map (same as LK).
- **LK path:** unchanged (loose ADT probe through `MpqArchiveCatalog`).
- `--tiles` parsing factored into `ParseTileTokens` (shared by both paths).

`wow-viewer/tests/WowViewer.Core.Tests/AdtNativePaintDumpTests.cs`:

- New `Run_ClientAlphaWdt_ReadsTilesFromAlphaWdtNotLooseAdts`: builds a synthetic 2-layer alpha
  WDT with a graded layer-1 alpha via `AlphaWdtWriter.Build`, puts it in a synthetic MPQ as
  `World\Maps\Test\Test.wdt` (no loose ADTs), runs the dump, and asserts the PAINT1 header,
  layer count, texture ids and non-zero layer-1 alpha.

## Verification (real output)

| Check | Command | Result |
|---|---|---|
| Build | `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug --nologo -v q` | **Build succeeded**, 0 errors |
| Dump tests | `dotnet test .../WowViewer.Core.Tests.csproj -c Debug --no-build --filter "FullyQualifiedName~AdtNativePaintDump"` | **Passed! Failed: 0, Passed: 6, Skipped: 0, Total: 6** |
| Full gate | `pwsh -NoProfile -File wow-viewer/scripts/verify-all.ps1 -SkipBuild` | **ALL GATES PASSED** — 160 C# tests, 258 pytest, ruff clean |

## Next

The operator re-runs the 0.5.3 dump (and the T011 matcher re-run) with the fixed tool:

```powershell
pwsh -File wow-viewer/scripts/run-operator-runs.ps1 -Only 321T005,321T011
```

The 3.0.1 Northrend dump (`evidence/dump-301-northrend.md`, 736 written / 0 skipped) is
unaffected and already passed.
