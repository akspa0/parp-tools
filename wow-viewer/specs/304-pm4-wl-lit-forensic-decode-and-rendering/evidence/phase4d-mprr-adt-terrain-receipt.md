# Spec 304 Phase 4D (Amendment A1) — MPRR Terrain Mesh Reconstruction & Complete ADT Export Receipt

**Date:** 2026-12-05
**Scope:** `T064`–`T069` (MPRR 512×512 classification grid, hybrid Z resolver, complete LK v18 ADT terrain export, thin CLI wrapper, real-corpus validation).
**Operator approval:** Amendment A1 in `spec.md`, operator-originated wording 2026-12-05; hybrid Z source selected by operator.

## 1. Files changed

| Path | Change |
|---|---|
| `wow-viewer/specs/304-pm4-wl-lit-forensic-decode-and-rendering/spec.md` | Dated Amendment A1 with verbatim operator request, Z-source decision, US6, FR-A1.1–A1.4, SC-A1.1–A1.3. |
| `wow-viewer/specs/304-pm4-wl-lit-forensic-decode-and-rendering/plan.md` | Phase 4D roadmap entry. |
| `wow-viewer/specs/304-pm4-wl-lit-forensic-decode-and-rendering/tasks.md` | `T064`–`T069` added. |
| `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/MprrTerrainGrid.cs` | **New** — 512×512 MPRR cell grid, type flags, liquid height in yards, verified 53° steepness constant (`normal.z < 0.6018`). |
| `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/HybridTerrainHeightResolver.cs` | **New** — donor MCVT/MCNR path and WDL+MPRL dense-heightfield fallback with per-chunk provenance. |
| `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/Pm4AdtTerrainExporter.cs` | **New** — 256 MCNKs × 145 MCVT + 448 MCNR bytes via `LkAdtWriter`, MPRR liquid flags, provenance manifest. |
| `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/Pm4AdtTerrainCommandSupport.cs` | **New** — thin `inspect pm4 export-adt-terrain` wrapper. |
| `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/Program.cs` | Registered the new subcommand. |
| `wow-viewer/tests/WowViewer.Core.Tests/Pm4AdtTerrainExportTests.cs` | **New** — 5 tests: grid, donor bit-identity, fallback relief, deterministic export, 280-tile corpus sweep. |
| `wow-viewer/docs/wowdev-wiki/pm4-pd4-draft.md` | Titi's per-quadrant 53° steepness rule, MSLK portal terminology correction, operator-screenshot attribution. |

## 2. Exact verification commands and exit status

```powershell
dotnet build wow-viewer/WowViewer.slnx -c Debug --nologo -v q
# exit 0 — 0 Error(s)

dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --nologo --filter "FullyQualifiedName~Pm4AdtTerrainExportTests"
# exit 0 — Passed: 5, Failed: 0

dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --nologo --filter "FullyQualifiedName~Pm4AdtTerrainExportTests" --logger "console;verbosity=detailed"
# exit 0 — MPRR_ADT_CORPUS checked=280 complete=280 rate=100.00%

dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug --no-build -- pm4 export-adt-terrain wow-viewer/test_data/development/World/Maps/development/development_14_50.pm4 --output wow-viewer/scratch/pm4-adt-cli-smoke --map development --tile-x 14 --tile-y 50 --donor wow-viewer/test_data/original_development/World/Maps/development/development_14_50.adt
# exit 0 — ADT: .../development_14_50.adt; Chunks: 256 (donor 256, fallback 0); MPRR leaves: 6667; covered cells: 262144; liquid chunks: 224
```

## 3. Criterion → real-output evidence

| Task / criterion | Real output | Verdict |
|---|---|---|
| **T064** — MPRR 512×512 grid | Real tile `14_50`: `6,667` leaves, `262,144` covered cells (full tile), `32×32` cells per MCNK; 53° threshold constant applied. | **PASS** |
| **T065** — hybrid Z resolver | Donor path: exported chunk heights/normals are bit-identical to `LkAdtReader` output for tile `14_50`. Fallback path: WDL tile `42_49` (`min 0`, `max 401`) + `1,736` MPRL contacts produce finite, non-constant chunk heights after fixing the chunk-offset bug. | **PASS** |
| **T066** — complete ADT export | `256` MCNKs, each with `145` finite MCVT heights and `448` MCNR bytes; two consecutive exports byte-identical; provenance manifest written. | **PASS** |
| **T067** — CLI wrapper | `inspect pm4 export-adt-terrain` ran on real tile `14_50` and reported `256` donor chunks, `6,667` leaves, `224` liquid chunks. | **PASS** |
| **T068** — real corpus | `MPRR_ADT_CORPUS checked=280 complete=280 rate=100.00%` — every PM4 tile with a usable companion ADT resolved all 256 chunks with finite heights and valid payload lengths. Exceeds SC-A1.1's `>= 90%`. | **PASS** |
| **SC-A1.2** — donor bit-identity / finite fallback | Donor test asserts `Assert.Equal(donor.Chunks[0].Heights, resolved.Heights)` and normals; fallback test asserts finite heights and at least one chunk with relief. | **PASS** |
| **SC-A1.3** — determinism / governance | Byte-identical repeat export; no new `WorldScene`/`ViewerApp` members; no frozen reader or `AlphaWdtWriter.cs` edits; all new source files `< 2,000` lines. | **PASS** |

## 4. Notes and residual proof

- MPRR supplies **classification and liquid height only**; it contains no terrain Z. The operator-approved hybrid supplies Z from donor MCVT or WDL+MPRL. Liquid height is recorded in the grid/manifest and used to set MCNK liquid flags; it is deliberately **not** written into MCVT (which must remain terrain elevation).
- ADTs with no 145-vertex MCNK payloads are not usable donors and are skipped by the corpus sweep; the exporter falls back to WDL+MPRL for them.
- Fallback normals are currently up-normals (structurally complete MCNR, not yet derived from the reconstructed slope). Deriving MCNR from the dense heightfield is a follow-up, not required for a complete terrain mesh.
- Operator visual proof in a live client (loading the exported ADTs) remains operator-owned. No claim of client-visible correctness is made from unit tests or compilation alone.
- Additional Titi screenshots supplied during this phase were recorded in `pm4-pd4-draft.md`: 53° steepness rule, MSLK portal terminology, and the terrain-cell renderer view. Viewer palette/terminology was not changed.
