# Dated Amendment — 2026-12-26: 0.5.3-Only Whole-Tile Donors, Donor Hole Clearing, Burgundy Minimap Holes

**Operator directives**:
- "the wdl isn't 100% right, it's just a good guide for tiles we don't have. I also do not want the fucking random textures from the donor tiles to show up, until we run a full corpus donor tile from all of 0.5.3 for this work with this particular low-res map image."
- "you also donated tiles from 3.3.5 and 3.0.1 to this pre-0.5.3 era map, which is WRONG"
- "terrain from donors that have the hole flag set, need to have the hole flag unset. We need to improve the burgandy color that minimaps have to actually set appropriate holes from minimaps"

## Landed changes

1. **0.5.3-only donor manifest**: regenerated [`ek-donors-053.json`](../../../output/minimap-lab/ek-donors-053.json) with a single `--client-root` (0.5.3.3368), `--allow-self-map`, `--granularity multi`, `--min-score 0.72`. Verified 365 whole-tile + 4,397 chunk-patch matches, **100% from `H:\CLIENTS\Vanilla\0.x\0_5_3_3368\World of Warcraft`** (the earlier `ek-donors.json` had 172 from 3.3.5 and 135 from 3.0.1 — void for this era).
2. **Whole-tile 0.5.3 verbatim copy**: `WholeTileDonorCopyPolicy.cs` / `WholeTileDonorCopyService.cs` + `--alpha053-whole-tile-min-score` (default 0.70); donor 257×257 heights replace fused heights verbatim; chunk-patch/detail grafting disabled for this era.
3. **Donor hole flags cleared**: `MapSurfaceTransferService.ApplyVerbatimWholeTileSurface` sets `HoleMask = 0` on all 256 chunks; `ApplyDonorTileSurface` and `DonorLockApplicationService` clear donor `HoleMask` to 0. Authentic Tier 1 guide holes preserved unless overridden by a donor.
4. **Burgundy minimap hole detector**: [`MinimapHoleDetector.cs`](../../../tools/minimap-lab/WowViewer.Tool.MinimapLab/MinimapHoleDetector.cs) derives 16-bit MCNK hole masks from burgundy/maroon minimap pixels (4×4-cell sub-blocks per bit, >= 25% burgundy fraction), wired into `MapBuilderCommand.BuildLkAdt` via `minimapHoleMasks` OR'd with surface holes; reported as `minimap_hole_chunks` in `guide-report.json`.
5. **WDL as guide only**: `--wdl-trust 0.25` keeps `LevelGuideOnlyWdlWeight` high on missing tiles while `LevelAnchoredDonorWdlWeight` is tiny on donor-matched tiles; `CalibrateHeightScale` still uses the 0.5.3 WDL (509 samples) for the Z ballpark. `--no-transfer-textures` suppresses all automatic donor textures; `--mccv-source minimap` bakes ek minimap MCCV.

## Verification

- `dotnet build WowViewer.slnx -c Debug` → exit 0, 0 errors.
- `dotnet test WowViewer.Tool.MinimapLab.Tests.csproj -c Debug` → exit 0, **177/177 passed** (11 new `MinimapHoleDetectorTests` + 20 whole-tile copy/surface tests).
- `MapBuilderCommand.cs` = 1,822 lines (< 2,000).
- Operator-owned next: run `build-map` with `ek-donors-053.json` and visually verify in the viewer.
