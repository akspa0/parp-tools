# Receipt — corrected development reconstruction (preserve + 0.5.3 Azeroth + Z-fit + minimap MCCV)

**Date:** 2026-12-14 UTC. **Scope:** operator-driven correction of the whole-tile reconstruction
receipt. Structural/numeric proof only — **no visual, FPS, audio or client-load claim**. The
operator owns viewer coherence judgement.

## Operator feedback that drove this correction

1. Tiles that had real ADTs in 0.5.3 were replaced with LK-era donors sunk far below zero — wrong
   for the area.
2. The build each tile was harvested from must be logged.
3. 0.5.3's Azeroth map is the proper donor source, not random LK-era maps.
4. Alpha MCAL layers must be converted, not copied raw.
5. Whole-tile copies alone are nonsensical: MCCV must be painted from the **target** map's minimap,
   and donor Z must be altered so patches fit the original WDL lattice.

The prior receipt
[`development-whole-tile-reconstruction-2026-12-13.md`](development-whole-tile-reconstruction-2026-12-13.md)
is marked superseded in place; its output was not used as a base. The base is the clean
`output/exports/world/maps/development`.

## Corrected pipeline

For each of the 1,496 development tiles:

1. **Preserve** the base ADT byte-for-byte when its terrain span is ≥ 1 yd (976 tiles). No donor is
   consulted and nothing is rewritten.
2. For blank/flat tiles (520), match the development WDL shape (545-value mean-centred outer+inner
   vector) against whole tiles of **0.5.3 Azeroth** (revision `01M9Q6PN7KG4SZ52Q2EQY2XEXE`,
   build `0_5_3_3368`). No LK-era revision is used as a donor.
3. Rebuild a complete LK ADT from the alpha donor's signals through the proven
   `AlphaToLkConverter`: `height_257` → MCVT, `normal_xyz` → MCNR, `alpha_256` → converted MCAL
   (256×256×4 archive grid → 64×64 big-alpha per MCNK, MCLY flag `0x100`), `mcly_texture_ids`,
   MDDF/MODF placements, MTEX names and liquid.
4. **Z-fit**: add `targetWdlMean − donorWdlMean` to every donor height before conversion, so the
   tile lands on the target WDL lattice instead of the donor's absolute elevation.
5. **MCCV**: bake the target development minimap PNG
   (`test_data/development/World/Textures/Minimap/development_<x>_<y>.png`) into per-vertex MCCV
   with `MccvMinimapBaker` in the operator-proven `Halved` mode.
6. Write `provenance.csv` (per tile: action, source build, donor rev/map/tile, MAE, Z offset,
   MCCV/MCAL flags, base span) and `build-manifest.json` (counts by source build).

## Files changed

| File | Change |
|---|---|
| `tools/inspect/WowViewer.Tool.Inspect/AlphaDonorTransferSupport.cs` | **NEW**: alpha-archive signals → complete LK ADT via `AlphaToLkConverter`, with optional Z offset. |
| `tools/inspect/WowViewer.Tool.Inspect/DevelopmentWholeTileReconstructSupport.cs` | Rewritten: preserve-base, alpha donor selection, Z-fit, minimap MCCV bake, build provenance. |
| `tools/inspect/WowViewer.Tool.Inspect/DonorArchiveTransferSupport.cs` | `TransferTile`, `ParseStringRows`, `ParseMddf`, `ParseModf` made `internal` for reuse (behaviour unchanged). |
| `tests/WowViewer.Core.Tests/DevelopmentWholeTileReconstructTests.cs` | Updated to 8 tests for the corrected contract. |

No `WorldScene`/`ViewerApp` members; no source file above ~2,000 lines; no alpha WDT/WDL conversion.

## Commands and exit status

| Command | Exit | Result |
|---|---|---|
| `dotnet build wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug` | 0 | `Build succeeded. 0 Error(s)` |
| `dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~DevelopmentWholeTileReconstruct"` | 0 | `Failed: 0, Passed: 8, Skipped: 0, Total: 8` |
| `uv run python -m pytest tests/v316 -q` (from `wow-viewer/data-harvester`) | 0 | `149 passed in 39.45s` (unchanged suite, re-run before correction) |
| `dotnet <tool.dll> development-whole-tile-reconstruct ... --out <bounded> --tiles 0_0,0_1,13_35,13_36,13_37,13_42,17_30,27_34,0_3,0_62,13_28,13_29,13_30,13_31,13_32,13_33` | 0 | `attempted=16, preserved=8, reconstructed=8, failed=0, mccv_baked=8, mcal_converted=8`, `elapsed_ms=22201` |
| `dotnet <tool.dll> adt validate <bounded>` | 0 | `files=16 passed=16 FAILED=0` |
| `dotnet <tool.dll> development-whole-tile-reconstruct ... --out <full>` | 0 | `attempted=1496, preserved=976, reconstructed=520, failed=0, mccv_baked=519, mcal_converted=520`, `elapsed_ms=21609` |
| `dotnet <tool.dll> adt validate <full>` | 0 | `files=1496 passed=1496 FAILED=0` |

## Measured counts

### Bounded (16 tiles: 8 with real base terrain, 8 flat)

| Metric | Value |
|---|---|
| Preserved / reconstructed / failed | 8 / 8 / 0 |
| Donor | `0_5_3_3368` / Azeroth `35_24` for all 8 reconstructed tiles |
| MAE | 0.007326 yd (all 8) |
| Z offset | +1.996330 yd (all 8) |
| MCCV baked / MCAL converted | 8 / 8 |
| Reconstructed terrain span | −0.782…75.607 yd, `nonFinite=0`, `wildSpans=0` |
| `adt validate` | 16/16, `FAILED=0` |

### Full map (1,496 tiles)

| Metric | Value |
|---|---|
| Preserved / reconstructed / failed | 976 / 520 / 0 |
| Source builds | `development-base (LK)` 976; `0_5_3_3368` 520 |
| Donor index flat donors skipped | 257 |
| MAE min / median / max | 0 / 0 / 0.007339 yd |
| MCCV baked / MCAL converted | 519 / 520 |
| `adt validate` | 1,496/1,496, `FAILED=0` |
| Provenance rows | 1,496 (one per target) |
| WDT/WDL | copied from clean base |

Reconstructed-tile `adt mcvt-dump` sample (`0_3`, `2_3`, `3_3`, `22_14`, `38_14`, `45_15`, `49_60`):
all `abs[min=-0.782 max=75.607] nonFinite=0 wildSpans(>200yd)=0 zeroBaseChunks=0`. No tile is sunk
below the old −500…−1200 yd band.

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| Real development tiles preserved | 976 rows `action=preserved`, `source_build=development-base (LK)`, byte-copied from base; no donor consulted. |
| 0.5.3 Azeroth is the donor | 520 rows `source_build=0_5_3_3368`, `donor_rev_id=01M9Q6PN7KG4SZ52Q2EQY2XEXE`, `donor_map=Azeroth`; no LK-era rev in provenance. |
| Build logged | `provenance.csv` per-tile `source_build`; `build-manifest.json` `by_source_build` 976/520. |
| Alpha MCAL converted | 520 rows `mcal_converted=true`; conversion via `AlphaToLkConverter` (256² archive grid → 64² big-alpha, MCLY `0x100`). |
| Z fitted to target WDL | Per-tile `z_offset_yd` in provenance; reconstructed spans −0.782…75.607 yd instead of donor's absolute elevation. |
| MCCV from target minimap | 519 rows `mccv_baked=true`; source PNG path in `build-manifest.json`; `Halved` mode. |
| Structural validity | `adt validate` 16/16 bounded, 1,496/1,496 full, `FAILED=0`. |
| Build + tests | Tool build 0 errors; focused C# 8/8; `pytest tests/v316` 149/149. |

## Boundaries and honest gaps

- **No visual claim.** Coherence in the viewer is operator-owned.
- One reconstructed tile (`49_60`) has no minimap PNG in `test_data/development/.../Minimap/`; it
  was written with converted MCAL but **no MCCV bake**, and is flagged `mccv_baked=false` in the
  ledger. Nothing was fabricated.
- All 520 flat tiles selected the same low-relief Azeroth donor (`35_24`, MAE ≤ 0.0073 yd). The
  terrain is therefore repeated; the per-tile target-minimap MCCV is what differentiates them.
  This is a consequence of matching flat targets, not a patch-level defect.
- The earlier whole-tile receipt and both chunk-patch receipts remain on disk as superseded
  history; none was used as a base.
- Preferred delegate model could not be pinned (`new_task` was interrupted by this harness);
  primary-agent fallback. Unrelated dirty changes preserved; no staging or broad reset.
