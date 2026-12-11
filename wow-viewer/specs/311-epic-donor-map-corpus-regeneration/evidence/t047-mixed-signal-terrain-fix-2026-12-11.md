# Receipt — Epic 311 T047: mixed-signal terrain fix (original → Museum terrain-only → blank)

**Date:** 2026-12-11 · **Owning spec:** Epic 311 · **Type:** real byte-level fix + full-corpus
pipeline run + gates. **Visual proof is operator-owned (G5 PENDING).** No runtime/visual/FPS claim
is made from builds, tests or byte dumps.

## 1. Task and premise check

Operator reported the latest build flattened terrain the previous build had intact, flagged missing
MH2O/WL* and "fucky" MCCV, and issued binding directives mid-task:

1. "Mix the signals, don't fuck the signals": per-tile terrain = original-development real-Z →
   Museum TERRAIN-ONLY transplant → blank. Museum objects/textures/MCCV/liquid never copied.
2. "If you match or do not match WDL chunks, you cannot just replace the written chunks with WDL
   matches" — the WDL-matched donor-lattice terrain substitution is rejected outright.
3. Museum is "a guide, not a fountain of youth" — only rebuild what we do not have.
4. "Show me mermaid charts of the workflow as it stands" (§6).
5. "Use uv" for Python.
6. "Commit all current changes to git" + "use speckit" for the TensorStore/Zarr donor-datastore
   rework (separate spec, §7).

Premise findings (byte-level, probed):

- **Terrain flattening confirmed.** T046's base (`fullcorpus-blank-base-1496`) carried real-Z
  terrain on only 262 tiles (Z-range > 10 yd); T045's Museum base had 1,042. The T046 output's
  1,257 "donor" tiles carried WDL-lattice terrain that matches at WDL sample points but droops
  between them — the operator's "droops off and slides down a cliff" defect.
- **MH2O premise was WRONG.** The rebuild round-trip does NOT drop MH2O: 151/151 base MH2O tiles
  kept, +30 gained from permitted donor candidates (output 181). Files store the reversed FourCC
  byte order ("O2HM") per the WoW chunk convention; a naive ASCII grep for "MH2O" finds 0. No code
  change needed; a round-trip unit test now locks the behaviour.
- **MCLQ: not present anywhere in this corpus** (0 tiles in original, Museum, base or output) —
  the development corpus carries liquid as top-level O2HM. Nothing to preserve; no change made.
- **MCCV: two real defects found and fixed.** (a) The apply's bake fallback still used
  `MccvBrightnessMode.Halved` (dark output — the T046 receipt's "switched to Full" claim was false
  for this call site). (b) `LkAdtReader` read MCAL/MCSH payloads 8 bytes late (double
  compensation of the subchunk header), corrupting preserved alpha/shadow through the rebuild.
- **Two new transplant bugs found by the gates and fixed** (§5): a +16 offset shift that wrote
  donor MCCV tag bytes over the target MCNR tag (G3s failed 119 tiles), and Museum MCNK headers
  with broken IndexX/IndexY (only 16 distinct pairs across 256 chunks) that scrambled the
  transplant grid — MCIN is now the index authority.

## 2. Files changed

| File | Change |
|---|---|
| [`MixedSignalBaseBuilder.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/MixedSignalBaseBuilder.cs) | **NEW**. `build-mixed-base` CLI: per-tile terrain source original-real-Z → Museum terrain-only transplant → blank, with `mixed-base-manifest.json` (per-tile source + realZ). |
| [`Program.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Program.cs) | Dispatch case `build-mixed-base`. |
| [`MuseumPm4MapMerger.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/MuseumPm4MapMerger.cs) | **NEW** `TransplantTerrainOnly` (MCVT+MCNR+BaseHeight per MCNK, byte-level in place; MCIN-authoritative chunk indexing; odd-chunk-safe walk). |
| [`UnifiedMergeService.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/UnifiedMergeService.cs) | `ApplyTerrainStage`: `AdtHasRealZ` guard first, keep base verbatim; WDL-lattice patch + Museum 60% comparison + `AdtMcvtDetail`/`ReadLattice`/`LatticeHasRealZ` removed. `ResolveTerrainField`: terrain fields always `base`/`kept-base`. `ApplyMccvStage`: Halved → Full. Apply writes a base-verbatim pass-through for reviewed tiles with zero accepted items (G3 tile-set equality). `AdtHasRealZ` made public. |
| [`LkAdtReader.cs`](../../../src/core/WowViewer.Core.IO/Maps/LkAdtReader.cs) | MCAL/MCSH payload reads: removed the spurious `+ SubchunkHeaderSize` (offsets point at the subchunk FourCC; the +8 double-compensated and shifted every preserved alpha/shadow by 8 bytes). |
| [`ThreeWayMergeEngine.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/ThreeWayMergeEngine.cs), [`Pm4OnlyAdtCoverageExporter.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/Pm4OnlyAdtCoverageExporter.cs), [`Pm4MccvBakeSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4MccvBakeSupport.cs) | Output MCCV bake Halved → Full. |
| [`LkAdtRebuildServiceTests.cs`](../../../tests/WowViewer.Core.Tests/LkAdtRebuildServiceTests.cs) | New round-trip tests: MCCV byte-identity, MH2O presence. Fixture shadow corrected to the 4096-byte expanded form. |
| [`TransplantTerrainOnlyTests.cs`](../../../tests/WowViewer.Core.Tests/TransplantTerrainOnlyTests.cs) | **NEW** regression test for the transplant (structure preserved, terrain patched). |
| [`UnifiedMergeServiceTests.cs`](../../../tests/WowViewer.Core.Tests/UnifiedMergeServiceTests.cs) | Terrain-resolution assertion updated to the T047 contract; zero-accept test updated to the pass-through contract. |

No frozen files touched; no `WorldScene`/`ViewerApp` members; no source file above ~2,000 lines
(`Program.cs` was already over the line before this task; net change +2 lines).

## 3. Commands and exit codes (all exit 0)

```
dotnet build wow-viewer/WowViewer.slnx -c Debug --no-restore -v q                 (0 Error(s))
dotnet test ... --filter FullyQualifiedName~LkAdtRebuildServiceTests             (4/4 PASS)
dotnet test ... --filter FullyQualifiedName~UnifiedMergeServiceTests             (16/16 PASS)
dotnet test ... --filter TransplantTerrainOnlyTests|LkAdtRebuildServiceTests     (5/5 PASS)
dotnet ...Inspect.dll build-mixed-base <ledger> <original> <museum> \
    wow-viewer/output/tmp/fullcorpus-mixed-base-1496 development
    → tiles=1496 originalRealZ=273 originalFlat=74 museumTerrain=817 blank=332 skipped=0
dotnet ...Inspect.dll merge-unified --propose ... → reviewFiles=1496 adtFiles=0 warnings=0
python accept_unified_proposals.py ... → total files=1496 accepted=3800 pending=38088 skippedNoBase=0
dotnet ...Inspect.dll merge-unified --apply ... (run 1 and run 2)
    → accepted=3800 skipped=38088 written=1496 tiles=1496 warnings=230
    → G3s VERDICT: PASS tilesChecked=1496 violations=0   (both runs)
dotnet ...Inspect.dll export-unified-map ... → adtFiles=1496 wdtTileCount=1496 wdlCopied=True warnings=0
python apply_ghost_overlay.py → ghost-rebuilt overlaid=44/44
dotnet ...Inspect.dll write-lineage ... → tiles=1496 rows=41888 warnings=0
dotnet ...Inspect.dll verify-g3 ... → G3 VERDICT: PASS (validate=True determinism=True reviews=True structural=True)
dotnet ...Inspect.dll verify-g4 ... → G4/G4r VERDICT: PASS (g4=True g4r=True)
cd wow-viewer/data-harvester && uv run python scripts/three_way_provenance_atlas.py --applied ...
uv run python wow-viewer/output/tmp/verify_t047_acceptance.py   (acceptance numbers, §4)
```

**Status note (honest):** the gates above were run against the base built BEFORE the MCIN-index
fix. The base was then rebuilt with the fix (all 4 short tiles restored, gap count=0) and the
final apply/export/gate re-run on the fixed base was **paused at operator direction** (the operator
denied the re-run command and redirected to the TensorStore/Zarr spec + git commit). The merged/
cohesive folders on disk therefore correspond to the pre-MCIN-fix base; the fixed base is verified
at the base level (§4, probe `probe_41_20_and_gap.py` → count=0).

## 4. Criterion → evidence

| Criterion | Evidence |
|---|---|
| Mixed-signal base: original real-Z kept | `build-mixed-base` counts: originalRealZ=273, originalFlat=74 (frames kept verbatim), museumTerrain=817, blank=332; manifest `fullcorpus-mixed-base-1496/mixed-base-manifest.json` (1,496 per-tile entries). |
| Museum terrain-only transplant, structure preserved | `TransplantTerrainOnlyTests.Transplant_PatchesTerrainAndPreservesFrameStructure` PASS: MCNR/MCLY/MCSE tags intact, BaseHeight/MCVT/MCNR patched, file length unchanged, parses to 256 chunks. |
| Real-terrain tile count restored | Z-range > 10 yd: T046 base 262 → T047 base **1,038** (Museum's own 10 yd count: 1,042; gap count=0 after the MCIN fix). At the >0.01 threshold the base carries 1,090 real-Z tiles (T045 parity). Output 1,037 — the 1-tile delta is ghost tile 41_20 (PM4 lane, intended). |
| Donor never overwrites real-Z base | `ApplyTerrainStage` guard-first keep; 24/24 sampled tiles byte-identical MCVT Z-range base vs output incl. 0_0, 16_32, 16_33, 20_38, 26_34 (`t047-acceptance.json`). |
| WDL/MPRR never replaces written chunks | Lattice patch path deleted from `ApplyTerrainStage`; terrain proposals resolve to `base`/`kept-base` (accepted=3,800 vs T046's 7,035 — the removed ~3,200 are terrain accepts). |
| MH2O preserved | base=151, kept=151, lost=0, gained=30, output=181 (`verify_t047_acceptance.py` [2]). Round-trip test `Rebuild_PreservesMh2oLiquidThroughRoundTrip` PASS. |
| MCCV byte-identical through rebuild | Unit test PASS (synthetic) + corpus check: 2,048/2,048 MCCV chunk payloads byte-identical base vs output on 8 base-MCCV tiles (256 chunks each). |
| MCCV full brightness | All output bake sites `MccvBrightnessMode.Full` (UnifiedMergeService, ThreeWayMergeEngine, Pm4OnlyAdtCoverageExporter, Pm4MccvBakeSupport). |
| MCAL/MCSH round-trip integrity | `LkAdtReader` +8 shift removed; `Rebuild_AssemblesFullPerMcnkSubchunkSet_AndRoundTrips` PASS (was failing on the stale 512-byte fixture + the shift). |
| Gates | G3 PASS (validate/determinism/reviews/structural, 1,496 tiles, 0 violations); G4/G4r PASS (WDT+WDL present, counts agree 1,496/1,496, WDL byte-identical sha 1161bc93…, lineage 41,888 rows, 0 silent drops). |
| Two-run determinism | merged vs merged-run2 folder SHA-256 identical: `cbf8c737577e4978…` |
| Terrain-source counts | original=347 (273 realZ + 74 flat), museum-terrain=817, blank=332; per-tile manifest written. |

## 5. Defects found by the gates and fixed en route

1. **Transplant +16 offset shift** — subchunk offsets are relative to the MCNK chunk start; the
   first implementation added them to the header start plus another +8, so the last two "MCVT
   floats" wrote the donor's MCCV tag bytes over the target's MCNR tag. G3s failed 119 tiles
   ("MCSE appeared although absent in base"). Fixed; regression test added.
2. **Museum MCNK headers carry broken IndexX/IndexY** (40_42: only 16 distinct (cx,cy) pairs,
   IndexY always 0) — header-keyed indexing scrambled the grid and transplanted flat terrain on 4
   tiles. Fixed: MCIN is the index authority (file order as fallback); gap count=0 after rebuild.
3. **Odd-sized top-level chunks** (Museum XDMM 1,303 bytes) desynced the strict chunk walk. Fixed
   with the +1..+3 header-heuristic recovery (same pattern as `LkAdtReader.AdvanceChunkPosition`).
4. **`LkAdtReader` MCAL/MCSH +8 shift** (pre-existing): preserved alpha/shadow were read 8 bytes
   late through the rebuild. Fixed; the previously-failing rebuild test now passes.
5. **Stale test fixture**: the rebuild test fed a 512-byte shadow where the pipeline contract is
   the 4096-byte expanded form; corrected to the T046 contract.

## 6. Workflow charts (operator request: "show me mermaid charts of the workflow as it stands")

### 6a. As it stood at T046 (the broken state)

```mermaid
flowchart TD
    A[original-development ADTs<br/>1,225 files / 262 real-Z tiles] --> B[BuildBlankBase<br/>copy non-empty + blanks]
    M[Museum 3.3.5-dev ADTs<br/>1,042 real-Z tiles<br/>2,166 MCCV tiles] -->|60% detail comparison| C{ApplyTerrainStage}
    B --> C
    W[WDL-matched donor lattices<br/>1,257 tiles] -->|REPLACE MCVT/MCNR| C
    C -->|real-Z base| D[keep base terrain]
    C -->|flat base| E[patch from WDL lattice<br/>DROOPS between WDL samples]
    E --> F[liquid stage<br/>EraLiquidResolver]
    D --> F
    F --> G[texture stage MTEX]
    G --> H[objects stage MDDF/MODF]
    H --> I[MCCV stage<br/>BAKE USED Halved = DARK]
    I --> J[rebuild stage<br/>LkAdtReader to LkAdtWriter]
    J -->|MCAL/MCSH read +8 SHIFTED| K[cohesive export]
    K --> L[44 ghost overlay<br/>PM4/MPRR lane]
```

### 6b. T047 fixed flow (as implemented)

```mermaid
flowchart TD
    A[original-development ADTs] --> B{build-mixed-base<br/>per tile}
    M[Museum 3.3.5-dev ADTs<br/>TERRAIN ONLY: MCVT+MCNR+BaseHeight<br/>MCIN-indexed, byte-level] -->|only when original flat/missing| B
    B -->|original real-Z| C[copy original verbatim]
    B -->|original flat + Museum real-Z| D[original frame + transplanted terrain]
    B -->|original missing + Museum real-Z| E[blank frame + transplanted terrain]
    B -->|nothing available| F[valid blank]
    C --> G[mixed base 1,496 tiles<br/>1,090 real-Z at 0.01yd / 1,038 at 10yd]
    D --> G
    E --> G
    F --> G
    G --> H{ApplyTerrainStage<br/>AdtHasRealZ FIRST}
    H -->|real-Z| I[keep base verbatim<br/>donor NEVER overwrites]
    H -->|flat/blank| I
    I --> J[liquid stage<br/>MH2O 151 kept + 30 gained]
    J --> K[texture + objects stages]
    K --> L[MCCV stage<br/>Full brightness]
    L --> M[rebuild stage<br/>MCAL/MCSH reads fixed]
    M --> N[cohesive export + 44 ghost overlay]
    N --> O[G3/G3s/G4/G4r PASS<br/>two-run SHA identical]
```

### 6c. Proposed donor-datastore direction (spec'd separately, §7)

```mermaid
flowchart LR
    S[ADT/WDL/PM4 sources] --> H[harvest: per-chunk mesh cells<br/>MCVT/MCNR/MH2O/AreaID markers]
    H --> Z[TensorStore Zarr v3 datastore<br/>one object per chunk-cell mesh<br/>indexed metadata]
    Z --> E[embeddinggemma-2 embeddings<br/>instant pattern search]
    Z --> Q[fast donor matching<br/>replaces hours of WDL scans]
    Q --> R[mixed-signal base builder]
```

## 7. Handoff to the TensorStore/Zarr spec

Operator directive: the donor pipeline's WDL-scan matching is too slow (hours) and ignores the
requested TensorStore/Zarr-v3 backend. A separate Spec Kit feature covers: a Zarr v3 datastore
(one object per chunk-cell mesh: MCVT/MCNR/MH2O/WDL samples + AreaID-guided macro metadata),
built on the existing data-harvester, with embeddinggemma-2 embeddings for instant search, and the
mixed-signal base builder consuming it. Created via `speckit-specify` after this receipt.

## 8. Remaining operator-owned work

- **G5 visual proof** of the T047 output (runtime/visual/FPS/audio claims remain operator-owned).
- **Final pipeline re-run on the MCIN-fixed base** — paused at operator direction; the fixed base
  is verified at base level (gap count=0). Re-run command set is identical to §3.
- T014 (89-map batch) remains operator-owned; not run.
