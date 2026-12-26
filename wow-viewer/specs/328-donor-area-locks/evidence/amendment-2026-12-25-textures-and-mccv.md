# Dated Amendment — 2026-12-25: No Automatic Texture Transfer; Minimap MCCV for Untextured Tiles

**Operator directive**: "right, I wanted it to write new MCCV of the minimap data when a tile has no textures, also, let's not always transfer the textures to the outputs, at least for now".

## Change to Spec 328 behavior

- FR-008/FR-009/FR-010 are narrowed for the current run: automatic Tier 1 and Tier 2 **texture layer** transfer is opt-in via `--transfer-textures` (default remains `true` for API/test compatibility; `--no-transfer-textures` disables it). Liquid (terrain-conforming), holes, area ID, and authentic MCCV still transfer. Explicit `TextureLayers` donor locks remain authoritative.
- When `--no-transfer-textures` is active, chunks have no surface textures and `BuildLkAdt` bakes MCCV from the minimap image (`--mccv-source minimap` → `i_input.png` / `i_real.png` / `i_clean.png`), not the neutral `(127,127,127,255)` fallback.
- Also landed in the same pass: `MapObjectTransferService.RenumberMapWideUniqueIds` fixes 3,617 duplicate placement uniqueIDs measured on `dev-map-stage3c-v2b-surfaces-fixed` (80,775 placements; `1` reused 186 times). Authentic Tier 1 IDs are preserved; transferred/locked placements get sequential IDs above the global authentic max.

## Real Step 1 output (operator run, 2026-12-25)

`dev-map-stage3c-v2b-surfaces-fixed/guide-report.json`: `tiles_written=2145`, `mccv_tiles_written=1925`, `total_liquid_chunks=9528` (was 31,315), `rejected_floating_liquid_chunks=21787`, `texture_mccv_dropouts=0`, `tier1_propagated_wmos=76`, `suppressed_tier1_conflict_wmos=167`, `suppressed_locked_area_objects=0`, `lock_transfer=null`.

## Verification

- `dotnet build WowViewer.slnx -c Debug` → exit 0, 0 errors.
- `dotnet test WowViewer.Tool.MinimapLab.Tests.csproj -c Debug` → exit 0, 146/146 passed (4 new texture-opt-out tests + 2 new uniqueID tests).
