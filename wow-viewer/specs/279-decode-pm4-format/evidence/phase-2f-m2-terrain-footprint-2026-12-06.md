# §9.2 Receipt — M2 terrain-footprint probe (phase 2f), 2026-12-06

**Type:** §9.2 research receipt. **Scope:** read-only investigation. **Owning spec:** 279 (`FR-005`, `SC-005`).
**Question:** operator 2026-12-06 — does PM4 MPRR object-covered terrain (Titi 0x11/0x19/0x29) spatially
constrain the footprints of placed M2/MODF objects, and do walkable cells (0x03) avoid those footprints?
This tests a **placement/scale constraint signal**, NOT per-object M2 ownership (Q16 remains refuted;
see `coverage-gap-register-2026-12-06.md`).

## Disposition: PARTIALLY SUPPORTED

> **Corrected same day (2026-12-06):** the axis discrepancy described below was resolved — the
> transposed convention is the correct one and `PlacementAlignmentService.ProjectFootprintCells` was
> fixed accordingly. See the correction section at the end of this receipt (disposition there:
> SUPPORTED as a placement/scale constraint signal). The original numbers below are retained unchanged
> as the record of the wrong-convention measurement.

The object-covered mask aligns with placement footprints **only when the footprint grid axes are
transposed** relative to `PlacementAlignmentService.ProjectFootprintCells`. With that correction the
transposed recall is **0.6191** (micro) versus **0.1083** for a size-preserving shuffled-placement
control and **0.2951** for a shuffled-cell-label control. Walkable cells are modestly depleted inside
footprints under the transposed projection (0.1942 vs 0.2291 shuffled). The as-is projection is at or
below the shuffled-label control on 5/10 tiles, so the raw `PlacementAlignmentService` convention is
**not** usable for reconstruction without the axis fix. This is a spatial-correlation signal, not a
reconstruction solution: it does not recover per-object identity, and the footprint is a coarse proxy
(footprint precision 0.1046 as-is / 0.2264 transposed micro).

## Files changed

| File | Change | SHA-256 |
|---|---|---|
| `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/Pm4M2TerrainFootprintSupport.cs` | NEW read-only support class | `5469d312e76564d9d946c2d35557d5b8299996898bf33fd58560fabae9348bc4` |
| `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/Program.cs` | +3 lines: `case "m2-terrain-footprint"` dispatch in `RunPm4` | `acd79a5a43481b3e0ed9dfae997c0a406754210b16c3dfa6bad9e89167df53e1` |
| `wow-viewer/specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-06-recheck.md` | NEW upstream-check record (hourly rule) | — |

No production reader, terrain grid, mesh, `WorldScene`/`ViewerApp`, or `AlphaWdtWriter.cs` was touched.
No source file exceeds ~2,000 lines (support class = 447 lines). `imgui.ini` was already dirty before
this task and was left untouched; nothing was staged.

## Exact commands and exit status

All commands run from `i:/parp/parp-tools` under `cmd.exe`.

1. Upstream check (hourly rule):
   `curl -sL --max-time 30 -o wow-viewer/output/tmp/PM4-upstream-2026-12-06-recheck.md https://raw.githubusercontent.com/T1ti/wowdecomp/t1ti_main/docs/PM4.md` — exit 0.
   Delta recorded in `titi-upstream-delta-2026-12-06-recheck.md`.

2. Build:
   `dotnet build wow-viewer/WowViewer.slnx -c Debug > wow-viewer/output/tmp/build-m2tf6.txt 2>&1` — exit 0.
   Log: `Build succeeded.` at line 51, `0 Error(s)` at line 70 (595 pre-existing warnings, none in the new file).

3. Probe (final run):
   `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 m2-terrain-footprint --input wow-viewer/test_data/development/World/Maps/development --tiles 32_23,20_38,46_52,19_39,48_39,43_24,29_18,29_19,22_20,42_49 --output wow-viewer/output/tmp/m2-terrain-footprint-report.json > wow-viewer/output/tmp/m2-terrain-footprint-probe.txt 2>&1` — exit 0.

Raw output: `wow-viewer/output/tmp/m2-terrain-footprint-probe.txt` (106 lines).
Structured output: `wow-viewer/output/tmp/m2-terrain-footprint-report.json` (319 lines).

**Fixture substitution:** the task's example tiles (`10_18`, `10_19`, `11_18`, `11_19`, `13_29`, `13_31`,
`14_28`, `14_30`, `14_32`, `15_28`) are zero-byte placeholders in this checkout (e.g.
`development_10_18.pm4` = 0 bytes, SHA `E3B0C442…B855`; `development_13_29.pm4` = 4,256 bytes, a
single all-walkable root). A first run on those tiles produced all-zero metrics and was discarded. The
final run uses 10 tiles with real PM4 + `_obj0.adt` content (several named in the upstream PM4.md),
listed below with fingerprints.

## Input SHA-256 fingerprints

| Tile | PM4 SHA-256 | `_obj0.adt` SHA-256 | PM4 bytes | ADT bytes |
|---|---|---|---|---|
| 19_39 | `0384A9BCBAA765B2A49B627126886F08D57C516136E6830826F17CF67CC5E7C3` | `1DA405656537A76A33273101D11F1A4AAEC45A20526BF9C42F678FA45AB2F6AC` | 351,976 | 63,774 |
| 20_38 | `ABF63DD13BED64B807A1E4B73AAFAB7726F653AE71E6226EB89F165650635764` | `D30A4E7C9B7F8C99E3526505D6683E8B40EF2590F139FC9A6C8E6E0086B542B3` | 1,207,184 | 38,901 |
| 22_20 | `D27592A67D47148D1DB1565BF1E4C2A4978D1EFA101AD20C7257520F1F312A5F` | `BDD07DB0E5908C87732FB7DFAA89B5C0B0E0F8997EFB16A404656A5F83318F65` | 1,412,404 | 50,758 |
| 29_18 | `13837C844FEA4FBB4F957FCDA76AE26E54CC1C8BD93869B575CCA4F0C4672F38` | `24741AA1C212AFB9F566359A961030837B2B300B1EDE3CEC5B5053F11DFD6EDB` | 1,723,692 | 19,823 |
| 29_19 | `AC2CF2E5B6A824471351548CE18185F32DE8AC31B7C0632E73D337BFC8FD` | `FBA0DC89CBA5C871A330ABCA7E948997FBE4ABCD5DDD1FA13F814EF237ED7074` | 407,888 | 7,984 |
| 32_23 | `6D48CFFD3D355D97AD93D74F95FEAA9B2F5EFA2EF547DE7ED99585DD1CA97BA9` | `24253AA61DD29CB396C2F8C33148478296A126FC1CBB0675851622A44FBE59E4` | 578,472 | 98,844 |
| 42_49 | `87E22EB2FBFFED5D85DCAAD05D16EB582DFD92F844F9D947C9F6C01AD70D4F4F` | `D27CD7EA38411D29A6E4FB005359DA2A12397689484501CF04510395B03CE9FC` | 4,117,692 | 93,207 |
| 43_24 | `07A2E1A1A2D01BEF6991238BDA97A826EC96BC52CCB28F2DC8B2143F34EA2AE7` | `6CD2F1C2446D114E1939BD0F1698DD40782F265E0472B4667778765FFEFC82FF` | 944,516 | 20,289 |
| 46_52 | `6B18788967640507A9D4F4273D361D2F28B02B9362A4AECCCBF2AAB2F523D177` | `00A2C81A83751A9E9D52FB281DAF1318F798B8D080E853C61269927B35CC4B5A` | 2,080,644 | 5,858 |
| 48_39 | `D0741C7DC0359819E582097DACB1F5467DA59E952CF84D9442325E6B344E7DDC` | `C1397140002CC84A35D48F5F21D9DF5FEB905C4367000B1E2447E7A310895679` | 1,565,284 | 36,652 |

## Method

- Grid: 512×512 from `MprrTerrainGrid.Build(Pm4MprrAnalyzer.ParseFile(pm4))`.
- Covered mask: leaves whose `MprrLeaf.IsCoveredByObject` (Type 0x11/0x19/0x29).
- Walkable mask: cells with `TypeFlags == 0x03` exactly. `MprrTerrainCell.IsWalkable` is
  `(TypeFlags & 0x03) != 0`, which is true for every Titi type (all carry bit 0x01) and was
  **not** used — an early run using it produced a full-grid walkable mask and was discarded.
- Placements: `AdtPlacementReader.Read(_obj0.adt)`. M2 footprints via
  `PlacementAlignmentService.ProjectFootprintCells` (tile-local position, `scale * 2` yd radius);
  WMO footprints via MODF `BoundsMin`/`BoundsMax` projected to cells. Unioned into one mask.
- Controls: (a) size-preserving toroidal translation of the whole footprint mask by a fixed seed
  (20261206) shift; (b) `coveredCount` distinct random cells drawn from the whole grid.
- Diagnostic: footprint mask transposed (grid X↔Y) to test the projection axis convention.

## Criterion → real-output evidence table

All numbers are from `m2-terrain-footprint-probe.txt` (final run) / `m2-terrain-footprint-report.json`.

| Criterion | Real output | Verdict |
|---|---|---|
| Build clean | `Build succeeded.` / `0 Error(s)` (build-m2tf6.txt L51, L70) | PASS |
| 10 real tiles analysed | `files: 10`; `tiles analysed: 10` (probe L4, L96) | PASS |
| Covered cells present | `covered cells: 204908` (probe L98) | PASS |
| Walkable cells present | `walkable cells: 1935749` (probe L98) | PASS |
| Placement footprints present | `footprint cells: 560429` (probe L98) | PASS |
| As-is covered-in-footprint recall | micro `0.2862`, macro `0.2170` (probe L99; JSON `MicroCoveredRecall=0.2861869717141351`) | MEASURED |
| As-is footprint precision | micro `0.1046`, macro `0.0751` (probe L100; JSON `MicroFootprintPrecision=0.10463769719268631`) | MEASURED |
| As-is walkable-in-footprint | micro `0.2155`, macro `0.2066` (probe L101; JSON `MicroWalkableRate=0.21549849696422418`) | MEASURED |
| Shuffled-placement control | recall micro `0.1083`, precision `0.1083`, walkable `0.2291` (probe L102; JSON L311–313) | MEASURED |
| Shuffled-label control | recall micro `0.2951`, precision `0.1079` (probe L103; JSON L314–315) | MEASURED |
| As-is signal vs shuffled-label | as-is recall `0.2862` ≤ label control `0.2951`; 5/10 tiles below label control (probe L7,34,43,70,89 vs L11,38,47,74,92) | FAIL (as-is) |
| Transposed-axis diagnostic | recall micro `0.6191` (JSON `MicroTransposedRecall=0.6191071114841783`), walkable `0.1942` (probe L104) | MEASURED |
| Transposed recall vs controls | `0.6191` > shuffled-placement `0.1083` and > shuffled-label `0.2951`; 8/10 tiles > 0.6, two from 0.0000 to 0.9320/0.9227 (probe L39,48) | PASS (corrected axis) |
| Transposed walkable depletion | `0.1942` < shuffled-placement `0.2291` (probe L104 vs L102) | WEAK PASS |
| Per-object M2 ownership (Q16) | not tested by this probe; footprint is a union, no identity signal | NOT TESTED |

## Interpretation and limits

- The spatial signal is real but **axis-convention-dependent**. `PlacementAlignmentService.ProjectFootprintCells`
  maps placement coordinates to grid cells in an orientation transposed relative to the MPRR leaf
  grid. With the transpose, 8/10 tiles show recall 0.60–1.00; without it, 5/10 tiles are at or below
  the shuffled-label control. This is a tooling finding that must be fixed before the signal can be
  used for reconstruction; it is **not** a change to production code in this receipt.
- Even corrected, recall 0.6191 / precision 0.2264 means the footprint is a coarse constraint: ~38% of
  object-covered cells lie outside any footprint and ~77% of footprint cells are not object-covered.
  This is consistent with the upstream cover rule (band + inside over collision triangles) and with
  changed doodads since the bake; it does not by itself recover placement or scale.
- Walkable corridors are only weakly avoided (0.1942 vs 0.2291 shuffled, ~15% relative depletion), so
  the "walkable cells form corridors that avoid footprints" part of the hypothesis is weak.
- Build and probe output **do not prove runtime, visual, FPS, GPU, audio, or real-client behavior**.
  No such claim is made.
- `tasks.md` was **not** changed: no specific unchecked task is fully satisfied by this read-only
  probe (it produces a disposition and a tooling finding, not a completed implementation task).

---

## Correction (2026-12-06, same day): axis convention fixed — disposition now SUPPORTED as a placement/scale constraint signal

**The transposed convention is correct; `PlacementAlignmentService.ProjectFootprintCells` had the
swap.** Derivation from the coordinate facts (Titi PM4.md §Coordinates, verified unchanged upstream —
see `titi-upstream-delta-2026-12-06-axisfix.md`): MPRR cell x runs along world −Y and cell y along
world −X, with cell (0,0) at the tile's corner of largest world X and Y. `AdtPlacementReader` already
maps MDDF raw (x, y) to world `(MapOrigin − rawY, MapOrigin − rawX)`, and the probe's `ToTileLocal`
gives tile-local x from world X and y from world Y, so the facts require

- `cell x = (TileSpan − local y) / cellSize` (cell x = 0 at world-Y max),
- `cell y = (TileSpan − local x) / cellSize` (cell y = 0 at world-X max).

The pre-fix code computed exactly the transposed pair (grid x from local/world X, grid y from local/world
Y) — as did this probe's own WMO projection, which is why transposing the union mask realized the correct
mapping and scored 0.6191. Both placement projections agreed with each other and both contradicted the
MPRR grid; the covered-mask side needed no change.

### Files changed (correction)

| File | Change | SHA-256 |
|---|---|---|
| `wow-viewer/src/core/WowViewer.Core.PM4/Footprint/PlacementAlignmentService.cs` | `ProjectFootprintCells`: grid x now derives from `Position.Y`, grid y from `Position.X`; doc comment states the convention. No other behavior changed. | `450bf959a85ec7e074d2ecd7172a2ee1eec4f1a93febfd7a2f2ace87d01d2ffd` |
| `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/Pm4M2TerrainFootprintSupport.cs` | `ProjectWmoCells`: same swap (it shared the old convention, so the union must not mix conventions); transposed-diagnostic comment updated (now a regression guard). | `d4e376cdbca1be055851fcecc8f2da51fa05a17e29ccdee2d82ba8c9b319c3d7` |
| `wow-viewer/tests/WowViewer.Core.Tests/Pm4PlacementFootprintTests.cs` | + `ProjectFootprintCellsFollowsMprrAxisConvention`: pins the corrected mapping (tile-local (0,0) → cells near (511,511); local (TileSpan, 0) → x≈511, y≈0). | `3bf4fb3f3a59ec1ab0466123f4a1b3bd84662b3c343f377b800ca37f511a98c4` |
| `wow-viewer/specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-06-axisfix.md` | NEW hourly upstream check (Coordinates section unchanged). |
| this receipt, `docs/research/pm4-format-reference.md` (§7 follow-up), `specs/305-pm4-investigation-regeneration/evidence/phase2-m2-footprint-receipt.md` | dated correction/amendment notes. |

No rendering, `WorldScene`/`ViewerApp`, frozen reader or `AlphaWdtWriter.cs` change; no file exceeds
~2,000 lines; `imgui.ini` remains untouched; nothing staged.

### Exact commands and exit status (correction run, all from `i:/parp/parp-tools` under cmd.exe)

1. Upstream check: `curl -sL --max-time 30 -o wow-viewer/output/tmp/PM4-upstream-2026-12-06-axisfix.md https://raw.githubusercontent.com/T1ti/wowdecomp/t1ti_main/docs/PM4.md` — exit 0 (HTTP 200). SHA-256 `AC040BEF…E16EE`, identical to the recheck fetch already on record; the §Coordinates facts are unchanged.
2. Build: `dotnet build wow-viewer/WowViewer.slnx -c Debug > wow-viewer/output/tmp/build-axisfix.txt 2>&1` — exit 0, `Build succeeded.`, `0 Error(s)` (231 warnings, incremental build).
3. Tests: `dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --nologo` — first invocation exit 1 with a test-host startup failure and no results; immediate re-run exit 0: `Passed! - Failed: 0, Passed: 236, Skipped: 0, Total: 236` (3 m 49 s). `dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --nologo -v q --filter "FullyQualifiedName~Pm4PlacementFootprintTests"` — exit 0: `Passed! - Failed: 0, Passed: 5` (4 previous + the new convention test).
4. Probe re-run (same 10 tiles, same seed): `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 m2-terrain-footprint --input wow-viewer/test_data/development/World/Maps/development --tiles 32_23,20_38,46_52,19_39,48_39,43_24,29_18,29_19,22_20,42_49 --output wow-viewer/output/tmp/m2-terrain-footprint-report-axisfix.json > wow-viewer/output/tmp/m2-terrain-footprint-probe-axisfix.txt 2>&1` — exit 0.

### Before/after (same 10 tiles, same inputs and seed; micro = summed counts)

| Metric (micro) | Pre-fix as-is (wrong convention) | Post-fix as-is (corrected) | Pre-fix transposed diagnostic | Post-fix shuffled-placement control | Post-fix shuffled-label control |
|---|---|---|---|---|---|
| covered-in-footprint recall | 0.2862 | **0.6191** | 0.6191 | 0.1035 | 0.2956 |
| footprint precision | 0.1046 | **0.2264** | 0.2264 | 0.1035 | 0.1081 |
| walkable-in-footprint | 0.2155 | **0.1942** | 0.1942 | 0.2220 | — |

The post-fix as-is numbers reproduce the pre-fix transposed diagnostic exactly (0.6191 / 0.2264 /
0.1942), and the post-fix transposed diagnostic reproduces the pre-fix as-is numbers exactly
(0.2862 / 0.2155) — the fix is exactly the transpose; nothing else moved. Control values shift by
≤ 0.005 because the toroidal translation and random-label draws now act on a differently shaped
footprint mask (cell counts unchanged: footprint 560,429; covered 204,908; walkable 1,935,749).

Per-tile post-fix recall: 19_39 0.6715, 20_38 0.6459, 22_20 0.6011, 29_18 0.9320, 29_19 0.9227,
32_23 0.8912, 42_49 0.9395, 43_24 0.2889, 46_52 1.0000, 48_39 0.3046. 7/10 tiles exceed 0.6; the two
tiles that were 0.0000 pre-fix (29_18, 29_19) are 0.9320/0.9227 post-fix. 46_52 is degenerate (m2=0;
the ten WMO bounds union to 220,672 of 262,144 cells, so its recall/precision carry little information
— its controls are also ≈ 0.83). The weakest non-degenerate tiles (43_24, 48_39) are ones the upstream
notes flag as having objects tens of yards under the changed river bed. Macro: recall 0.7197,
precision 0.2937, walkable 0.1856.

### Disposition (corrected)

**SUPPORTED as a placement/scale constraint signal.** With the corrected convention the object-covered
mask aligns with placement footprints far above both controls on 7/10 tiles (micro recall 0.6191 vs
0.1035 shuffled-placement and 0.2956 shuffled-label), and walkable cells are depleted inside footprints
(0.1942 vs 0.2220 shuffled-placement, ≈ 13% relative). Scope limits are unchanged: this is a coarse
union-level spatial constraint — it does not recover per-object identity (Q16 remains refuted/
unchanged), footprint precision 0.2264 means ≈ 77% of footprint cells are not object-covered, and
walkable-corridor avoidance remains weak. Build and probe output do not prove runtime, visual, FPS,
GPU, audio or real-client behavior. The original sections above are retained as the record of the
wrong-convention measurement; their "as-is" rows describe the transposed (incorrect) convention and
are superseded by this section.
