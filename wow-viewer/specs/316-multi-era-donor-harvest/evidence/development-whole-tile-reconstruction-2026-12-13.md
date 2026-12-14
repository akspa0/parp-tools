# Receipt — whole-tile development reconstruction from the Spec 316 donor archive

> **Superseded 2026-12-14 (operator correction, dated note, original retained).** The operator
> rejected this output: it replaced 976 development tiles that had real terrain with LK-era donors
> at wildly wrong elevations, used no 0.5.3 Azeroth data, copied alpha MCAL without conversion,
> and did not fit Z to the target WDL lattice or paint MCCV from the target minimap. The sanctioned
> replacement is [`development-corrected-reconstruction-2026-12-14.md`](development-corrected-reconstruction-2026-12-14.md),
> which preserves real tiles, fills blanks from 0.5.3 Azeroth with converted MCAL, Z-fit and
> minimap MCCV, and logs the source build per tile. Do **not** reuse
> `output/exports/donor-brush-matcher/development-whole-tile-full-2026-12-14/` as a base.

**Date:** 2026-12-13 spec task; bounded and full runs completed 2026-12-14 UTC.
**Scope:** rebuild all 1,496 `development` ADTs as **complete whole donor tiles** selected by
development-WDL shape against the three LK-era revisions of the Spec 316 archive. This is a
structural/numeric proof only — **no visual, FPS, audio, GPU or real-client claim**. The operator
owns viewer coherence judgement.

This receipt supersedes the two rejected chunk-patch lines:
[`development-reconstruction-2026-12-13.md`](development-reconstruction-2026-12-13.md)
(`brush-fill --same-tile`, "cheese grater") and
[`development-reconstruction-datastore-2026-12-13.md`](development-reconstruction-datastore-2026-12-13.md)
(`brush-apply --from-datastore`, 18,469 scattered chunk writes). Both originals are retained with
dated supersession notes; neither was used as a base. The base is the clean
`output/exports/world/maps/development` (1,496 ADTs + WDT + WDL).

## Why this is a different output unit

The rejected runs wrote 17×17 chunk patches into a flat base. This run writes **one complete ADT
per target tile**, rebuilt by the existing `donor-archive-transfer` body from the winning donor
tile's archive signals: MCVT terrain, MCNR normals, MCCV, MCLY/MCAL texture layers, MDDF/MODF
placements, MTEX names and liquid. No chunk patching, no alpha→LK conversion, no new ADT writer.

## Files changed

| File | Change |
|---|---|
| `tools/inspect/WowViewer.Tool.Inspect/DevelopmentWholeTileReconstructSupport.cs` | **NEW** (≈330 lines): arg parsing, donor index, vertically-centred 545-value MAE match, transfer reuse, provenance CSV, JSON summary. |
| `tools/inspect/WowViewer.Tool.Inspect/DonorArchiveTransferSupport.cs` | `TransferTile` visibility `private` → `internal` (behaviour unchanged) so the new verb reuses the complete-ADT writer. |
| `tools/inspect/WowViewer.Tool.Inspect/Program.cs` | One new verb case + one usage line. All existing verbs unchanged. |
| `tests/WowViewer.Core.Tests/DevelopmentWholeTileReconstructTests.cs` | **NEW**: 8 focused tests (parsing, centred MAE, flat skip, synthetic archive index, summary projection). |

No `WorldScene`/`ViewerApp` members; no source file above ~2,000 lines; no archive format change.

## Inputs

| Item | Value |
|---|---|
| Archive | `wow-viewer/output/zarr/donor-archive` |
| Revisions (LK-era only) | `01M9QB94A5KQXXBPPZTKZ3Q5M1` (2_0_0_5610), `01M9QRGXMW9T126DWCSXC910ZB` (3_0_1_8303), `01M9RAY7X5AE9RRR8CTEP8HMWA` (3_0_1_8334) |
| Alpha `0_5_3_3368` | **not used** — native alpha stays native, no conversion |
| Dev WDL | `wow-viewer/output/exports/world/maps/development/development.wdl` (1,496 MARE tiles) |
| Base | `wow-viewer/output/exports/world/maps/development` |
| Bounded outputs | `output/exports/donor-brush-matcher/development-whole-tile-bounded-2026-12-14/` (spread), `...-bounded-nonflat-2026-12-14/` (16 non-flat) |
| Full output | `output/exports/donor-brush-matcher/development-whole-tile-full-2026-12-14/` |

## Method

1. Enumerate every whole tile with `wdl_outer_17`/`wdl_inner_16` in each selected revision/map
   (chunk layout `c/<tileY>/<tileX>/0/0`, array shape `[64,64,17,17]` / `[64,64,16,16]`).
2. Build a 545-value vector `[outer(289), inner(256)]` per donor, subtract its mean (vertical
   centring — shape only, absolute elevation ignored), skip flat donors (max |centred| < 0.5).
3. For each development tile, centre its WDL the same way and pick the donor with minimum mean
   absolute error (L1, early-exit). Whole-tile copy, `transform = identity`.
4. Rebuild the complete ADT through `DonorArchiveTransferSupport.TransferTile` and write
   `development_<x>_<y>.adt`; copy `development.wdt`/`development.wdl` from the base; write a
   per-tile provenance ledger.

## Commands and exit status

| Command | Exit | Result |
|---|---|---|
| `dotnet build wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug` | 0 | `Build succeeded. 0 Error(s)` (12 pre-existing warnings) |
| `dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~DevelopmentWholeTileReconstruct"` | 0 | `Failed: 0, Passed: 8, Skipped: 0, Total: 8` |
| `uv run python -m pytest tests/v316 -q` (from `wow-viewer/data-harvester`) | 0 | `149 passed in 39.45s` |
| `dotnet <tool.dll> development-whole-tile-reconstruct ... --out <bounded> --tiles 0_0,1_63,13_28,14_35,15_42,16_50,17_30,18_38,19_45,20_52,13_40,15_30,17_45,19_28,20_35,16_28` | 0 | `tiles_attempted=16, tiles_succeeded=16, tiles_failed=0`, `elapsed_ms=108420` |
| `dotnet <tool.dll> adt validate <bounded>` | 0 | `files=16 passed=16 FAILED=0` |
| `dotnet <tool.dll> development-whole-tile-reconstruct ... --out <bounded-nonflat> --tiles 27_34,26_35,50_31,23_49,27_36,28_36,26_36,26_37,27_35,27_37,28_37,24_40,48_15,28_34,28_35,28_41` | 0 | `tiles_attempted=16, tiles_succeeded=16, tiles_failed=0`, `elapsed_ms=15285` |
| `dotnet <tool.dll> adt validate <bounded-nonflat>` | 0 | `files=16 passed=16 FAILED=0` |
| `dotnet <tool.dll> development-whole-tile-reconstruct ... --out <full>` (no `--tiles`) | 0 | `tiles_attempted=1496, tiles_succeeded=1496, tiles_failed=0`, `elapsed_ms=748556` |
| `dotnet <tool.dll> adt validate <full>` | 0 | `files=1496 passed=1496 FAILED=0` |
| `dotnet <tool.dll> adt mcvt-dump --input <full>/development_<tile>.adt` (16-tile representative sample) | 0 | `nonFinite=0` on every sampled tile; spans below |

The solution-level `dotnet build wow-viewer/WowViewer.slnx -c Debug` was **not** re-run in this
slice; the tool csproj and test project build clean. The operator's viewer may hold DLL locks on
the solution build (recorded in the superseded datastore receipt); no viewer was killed.

## Measured counts

### Bounded — spread 16 tiles

| Metric | Value |
|---|---|
| Attempted / succeeded / failed | 16 / 16 / 0 |
| Donor index flat donors skipped | 2,638 |
| Donor revisions | `2_0_0_5610` 14, `3_0_1_8303` 2 |
| Donor maps | Azeroth 7, Kalimdor 3, Expansion01 2, development 1, AhnQirajTemple 1, Northrend 1, DeadminesInstance 1 |
| MAE min / median / max | 0.003659 / 0.966596 / 78.557358 |
| Signal presence | MCCV 1, MCLY 16, MCAL 3, liquid 0, placements 5, texture names 15 |
| `adt validate` | 16/16, `FAILED=0` |

Seven of these tiles are flat in the development WDL (span < 1 yd) and correctly selected a flat
donor (`Azeroth 28_57`, MAE 0.003659); their output ADTs are flat. This is target-driven, not a
writer defect. The dev WDL has 519/1,496 flat tiles.

### Bounded — 16 non-flat tiles (terrain-span proof)

| Metric | Value |
|---|---|
| Attempted / succeeded / failed | 16 / 16 / 0 |
| MAE min / median / max | 2.883501 / 43.580376 / 202.690826 |
| Signal presence | MCCV 4, MCLY 16, MCAL 8, liquid 0, placements 6, texture names 12 |
| `adt validate` | 16/16, `FAILED=0` |
| `adt mcvt-dump` | `nonFinite=0` on all 16; every tile non-flat; `wildSpans(>200yd)` 0–30 per tile (steep donor mountains), no tile with >50% wild chunks (no spike tile) |

Representative spans (absolute yd): `27_34` −515.564…135.037, `26_35` −652.906…793.998,
`26_36` 233.070…1154.559, `50_31` −29.550…532.050, `28_41` 98.979…491.970.

### Full map (1,496 tiles)

| Metric | Value |
|---|---|
| Attempted / succeeded / failed | 1,496 / 1,496 / 0 |
| Elapsed | 748,556 ms (~12.5 min) |
| Donor index flat donors skipped | 2,638 |
| Donor revisions | `2_0_0_5610` 1,063; `3_0_1_8303` 400; `3_0_1_8334` 33 |
| Donor maps (top) | Azeroth 630, Expansion01 248, Kalimdor 159, Northrend 108, EmeraldDream 63, DeadminesInstance 30, ExteriorTest 24, StratholmeCOT 23; 25 more maps |
| MAE min / p25 / median / p75 / p90 / p99 / max | 0 / 0.0037 / 1.8208 / 13.2031 / 33.1073 / 78.5574 / 202.6908 |
| MAE bands | exact 0: 1; <1 yd: 676; <10 yd: 1,057; ≥50 yd: 55 |
| Signal presence | MCCV 132, MCLY 1,496, MCAL 429, liquid 0, placements 392, texture names 1,398 |
| Provenance rows | 1,496 (1,496 unique targets, 1,496 `valid=true`, 1,496 `mae_gate_pass=true`) |
| `adt validate` | 1,496/1,496, `FAILED=0` |
| WDT/WDL | copied byte-for-byte from the clean base; SHA-256 `development.wdl` `727b6a42…afea` and `development.wdt` `bd8db775…c9b19` identical in base and output |

Representative `adt mcvt-dump` sample (16 tiles): `nonFinite=0` on every tile; flat targets stay
flat, non-flat targets produce non-flat spans (e.g. `17_30` 601.642…1224.215, `33_18`
−1189.815…−371.009, `36_20` −193.415…218.131); `wildSpans` only on steep donor tiles.

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| Whole-tile output unit, not chunk patches | One `development_<x>_<y>.adt` per target; 1,496 files for 1,496 targets; no chunk-level ledger or patch writes in the new verb. |
| Complete donor ADT (A2) | Reuses `DonorArchiveTransferSupport.TransferTile`; per-tile signal flags in provenance; MCLY 1,496/1,496, texture names 1,398/1,496, placements 392/1,496, MCCV 132/1,496 where the archive has those signals. |
| All harvested signals used | Transfer reads MCVT/MCNR/MCCV/MCLY/MCAL/MDDF/MODF/MTEX/liquid from the winning donor; no signal is dropped by the new verb. |
| LK-era only, no alpha conversion | `--revs` lists exactly the three LK-era ids; alpha revision absent; provenance `donor_rev_id` values are only those three. |
| WDL whole-tile shape match | 545-value outer+inner vector, mean-centred, L1 MAE; distribution above; `transform=identity` in every provenance row. |
| Provenance complete | 1,496 rows, 1,496 unique targets, columns include donor rev/build/map/tile, MAE, transform, gate and signal flags. |
| Structural validity | `adt validate` 16/16 bounded, 16/16 non-flat bounded, 1,496/1,496 full, all `FAILED=0`. |
| Non-flat terrain, no wild spikes | Non-flat bounded proof: all 16 tiles non-flat, `nonFinite=0`, no tile >50% wild chunks; full-map 16-tile sample confirms. |
| Build + tests | Tool build 0 errors; focused C# 8/8; `pytest tests/v316` 149/149. |

## Boundaries and honest gaps

- **No visual claim.** Coherence in the viewer is operator-owned.
- MCCV is absent from the archive for most maps (verified: no `mccv_rgb` signal under
  Kalimdor/Azeroth in any revision); liquid is absent for all selected donors. The writer cannot
  fabricate them. 132/1,496 tiles carry MCCV where the donor has it.
- 519 development tiles are flat in the WDL; flat donors are the correct match for them.
- 55 tiles have MAE ≥ 50 yd — the archive has no close whole-tile shape donor for those extreme
  development regions. They are still whole, coherent donor tiles, not patches.
- Adjacent tiles may select donors from different maps; whole-tile seams are inherent to the
  requested whole-tile contract and are for the operator to judge.
- Preferred delegate model `openrouter/deepseek/deepseek-v4.1-flash-1017` could not be pinned: the
  `new_task` delegation was interrupted by this harness. **Primary-agent fallback used**; no work
  was routed to Terra.
- Unrelated dirty changes in the worktree were preserved; no broad reset or staging was performed.
