# §9.2 Receipt — Spec 305 Amendment A2 (2026-12-05)

**Scope:** Regenerate WDT/ADT/WDL from PM4 terrain, including tiles absent from the source WDT. Operator-originated wording recorded verbatim in [`spec.md`](../spec.md).

## 1. Files changed

- `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/Pm4TerrainFolderExporter.cs` — new owned service: PM4 → LK ADT + WDT + WDL folder with gap patching and manifest.
- `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/Pm4InvestigationCommandSupport.cs` — added `export-folder` subcommand.
- `wow-viewer/tests/WowViewer.Core.Tests/Pm4TerrainFolderExporterTests.cs` — 1 real-fixture test.
- `spec.md` — Amendment A2 with verbatim operator wording and boundaries.
- `evidence/a2-input/` (4 PM4 copies) and `evidence/a2-output/` (generated folder) — bounded real-fixture run.

## 2. Verification commands and exit status

| Command | Exit | Result |
|---|---:|---|
| `dotnet build wow-viewer/src/core/WowViewer.Core.IO/WowViewer.Core.IO.csproj -c Debug --nologo -v q` | 0 | Build succeeded, 0 errors |
| `dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug --no-restore -- pm4-investigation export-folder --pm4-dir .../a2-input --out .../a2-output --map development --donor-dir .../development --wdl .../development.wdl` | 0 | 4 tiles exported (2 patched, 2 inferred) |
| `dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --nologo -v q --filter "FullyQualifiedName~Pm4TerrainFolderExporterTests"` | 0 | 1/1 passed |

## 3. Criterion → real-output evidence

| Criterion | Real output |
|---|---|
| A2.1 sample PM4 terrain to XYZ mesh | `Pm4AdtTerrainExporter` produces 256 MCNKs × 145 MCVT heights per tile; test asserts every exported ADT parses with 256 chunks and 145 heights per chunk. |
| A2.2 export LK ADT + WDT + WDL folder | [`a2-output/`](a2-output/) contains `development.wdt`, `development.wdl`, four `development_*.adt` files and per-tile terrain manifests. |
| A2.3 patch gaps from existing data | Manifest records `tilesPatched=2` (`14_50`, `13_28` with donor ADTs) and `tilesInferred=2` (`33_38`, `42_49` without). `zSource` is `DonorMcvt` or `Pm4Fallback` per tile. |
| A2.4 manifest of roles and digests | [`development.regeneration-manifest.json`](a2-output/development.regeneration-manifest.json) records source PM4 directory, donor directory, source WDL, per-tile source/donor/ADT/manifest names and provenance. |
| WDT mismatch addressed | The four exported tiles include `33_38` and `42_49`, which the source WDT does not contain — exactly the mismatch that blocked the A1.3 steep↔shadow probe. |

## 4. Residual / operator-owned

- No claim that regenerated terrain is client-authentic; inferred tiles are labelled `Pm4Fallback`.
- The steep↔shadow correlation probe (A1.3) remains unrun on these tiles because the source WDT lacks them; the regenerated WDT now provides entries, but the probe has not been re-pointed at the regenerated folder.
- Live viewer load of the regenerated folder is operator-owned.
- No runtime, visual or FPS claim is made from this receipt.
