# Wayfinder T2 — PM4 Absolute-Z Anchors for No-WDL Tiles (2026-12-27)

**Question:** Using Titi's 2026-12-27 bit-exact placement and MSCN polygon rules, extract
walkable-surface Z and WMO `BoundsMinZ` for the 590 no-WDL tiles. How many tiles get ≥1, ≥3,
≥10 anchors, and what is the anchor-to-terrain-Z residual distribution on paired calibration tiles?

**Authority check:** Titi `PM4.md` upstream re-fetched at task start, SHA-256 unchanged
(`620D8E17…4C65`, 165,397 bytes) — [check record](../../279-decode-pm4-format/evidence/titi-upstream-check-2026-12-27b.md).

## Implementation

- [`Pm4ZAnchorProbe.cs`](../../../src/core/WowViewer.Core.PM4/Research/Pm4ZAnchorProbe.cs): pure
  extraction of walkable MSUR surface vertices (`Normal.Z >= cos 53°`, excluding under-liquid
  `0x04`, Z preserved by `Pm4LocalToAdtPlacement`), MPRL ground-contact points
  (`MprlToAdtPlacement`), and exact inverse of `AdtTensorPackBuilder.AssembleHeightmap`'s
  257×257 world-XY → `[sampleY, sampleX]` mapping.
- [`Pm4ZAnchorCommand.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4ZAnchorCommand.cs):
  read-only `inspect pm4 z-anchors` CLI; enumerates the authentic corpus, dedupes anchors at
  0.1 yd, computes coverage on the 590 no-WDL zero-neighbor tiles and XY-sampled residuals on
  paired calibration tiles (`h_mcvt.npy` preferred, else `h_wdl_257.npy`).
- [`Pm4ZAnchorProbeTests.cs`](../../../tests/WowViewer.Core.PM4.Tests/Pm4ZAnchorProbeTests.cs):
  3/3 tests (walkable threshold + under-liquid exclusion, MPRL frame, 257×257 inverse mapping).

## Commands and exit status

| Command | Exit | Result |
|---|---:|---|
| `dotnet build .../WowViewer.Tool.Inspect.csproj -c Debug` | 0 | 0 errors |
| `dotnet test .../WowViewer.Core.PM4.Tests.csproj -c Debug --filter "FullyQualifiedName~Pm4ZAnchorProbeTests\|FullyQualifiedName~Pm4TitiPlacementMathTests"` | 0 | **16/16 passed** |
| `dotnet run --project .../WowViewer.Tool.Inspect.csproj -c Debug --no-build -- pm4 z-anchors --pm4-dir I:/parp/parp-tools/wow-viewer/test_data/original_development/World/Maps/development --guide-dir I:/parp/parp-tools/wow-viewer/output/minimap-lab/dev-guide-packs/development --placements-json I:/parp/parp-tools/wow-viewer/output/minimap-lab/dev-pm4-placements.json --output I:/parp/parp-tools/wow-viewer/output/tmp/t2-pm4-z-anchors.json` | 0 | 616 PM4 parsed, 0 failures; report written |

## Corpus and coverage

616 PM4 files (0 parse failures), 1,890 minimap tiles, 1,241 real WDL tiles, 649 no-WDL tiles,
**590 no-WDL tiles with zero cardinal WDL neighbors**, 435 paired calibration tiles,
406 tiles with any anchor.

| Anchor source | Total anchors | Tiles with anchor | 590 no-WDL: ≥1 | ≥3 | ≥10 |
|---|---:|---:|---:|---:|---:|
| Walkable WMO surface | 1,272,969 | 217 | 13 | 13 | 12 |
| Walkable M2 surface | 655,808 | 324 | 14 | 14 | 13 |
| MPRL ground contact | 178,588 | 266 | 13 | 12 | 12 |
| WMO `BoundsMinZ` (`dev-pm4-placements.json`) | 546 | 70 | 0 | 0 | 0 |
| **Combined distinct (0.1 yd)** | **1,254,664** | **406** | **19 (3.2%)** | **19** | **17** |

## Anchor-to-terrain-Z residuals (XY-sampled, 435 paired tiles)

| Source | Samples | Mean (yd) | Median (yd) | MAE (yd) | P10 (yd) | P90 (yd) |
|---|---:|---:|---:|---:|---:|---:|
| **MPRL** | **4,918** | **+0.365** | **+0.179** | **1.816** | **−2.571** | **+2.062** |
| Walkable WMO surface | 24,640 | +12.111 | +7.121 | 16.302 | −2.718 | +36.863 |
| Walkable M2 surface | 8,182 | +6.794 | +5.008 | 16.560 | −16.774 | +34.746 |
| Combined | 37,740 | +9.428 | +4.251 | 14.470 | −4.171 | +34.132 |

Tile-median MPRL vs tile-mean terrain Z: **r = +0.5676** on 7 tiles with ≥1 MPRL anchor
(small n; the per-sample residual above is the stronger measurement). Walkable surface anchors
sit systematically above terrain (object floors), so they are a coarse upper bound, not a
terrain-Z anchor.

## Answer and decision input

- **MPRL is a high-precision absolute-Z anchor where present**: 1.816 yd MAE against sampled
  terrain Z, far better than the earlier tile-level WMO `BoundsMinZ` estimate (52 yd MAE,
  r = +0.6334 on 25 tiles). It should be the primary absolute-Z calibration tier in T4/T5.
- **PM4 anchors do not cover the no-WDL hole**: only **19/590 (3.2%)** of the zero-neighbor
  no-WDL tiles have any anchor (17 with ≥10). PM4 cannot be the primary route for the 590
  tiles; it is a high-value calibration tier for the anchor-rich ~3% and for paired tiles.
- **T5 manifest** should include the MPRL anchor set (and walkable-surface Z as a separate
  coarse feature), not WMO `BoundsMinZ` as the primary anchor.

No runtime, visual, or real-client proof is claimed.
