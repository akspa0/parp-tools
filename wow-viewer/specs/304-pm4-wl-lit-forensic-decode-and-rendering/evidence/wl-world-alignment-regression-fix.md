# WL* World-Alignment Regression Fix — 2026-12-05 (corrected)

## Symptom

After the Spec 304 Phase 3 "buried water" fix (`5cabee8d`), WL* bodies rendered off-map. A first attempted correction (`4f65ec87`) kept an axis swap and transposed tiles: data belonging to `16_18` appeared on `18_16`.

## Root cause

Raw WL* X/Y are already viewer-ordered renderer coordinates in `[-17066, +17066]`. The terrain adapter derives tile X from world X and tile Y from world Y, and ADT filenames are `development_{viewerY}_{viewerX}.adt`.

- `5cabee8d` changed `WlDisplayProcessor.ToWorld` to `(MapOrigin - raw.Y, MapOrigin - raw.X, raw.Z)` — subtracting `MapOrigin` pushed bodies outside the map.
- `4f65ec87` changed it to `(raw.Y, raw.X, raw.Z)` — the pure swap transposed every tile.

Measured on real `original_development` fixtures: `Clayton Test.wlw` raw `(16117.6, -16295.5)` maps to viewer tile `(1, 62)`, whose liquid ADT is `development_62_1.adt`. The swap produced `(62, 1)` → `development_1_62.adt`, which has no liquid.

## Fix

- `WlDisplayProcessor.ToWorld` is now the identity transform for both coordinate modes: raw WL* X/Y are already viewer-ordered renderer coordinates.
- `WlLiquidLoader.BuildTileFragments` bins tile X from raw X and tile Y from raw Y (viewer order), matching the terrain adapter and ADT filenames.
- Corrected the Phase 3 tests that encoded the bad transform; the real-corpus ADT-overlap test now checks `development_{viewerY}_{viewerX}.adt`.
- `WlWorldAlignmentRegressionTests` asserts real-fixture vertices stay in renderer range and that aligned world tile matches loader bin tile (`Clayton Test.wlw` → `(1, 62)`).

No frozen reader was modified. `WlLiquidRasterizer` was verified self-consistent with its own tile convention and left unchanged.

## Verification

| Command | Exit | Result |
|---|---:|---|
| Focused WL tests (`WlWorldAlignmentRegressionTests`, `WlDisplayProcessor`, `WlWorldAlignment`, `WlLiquidRasterizer`) | 0 | 10/10 passed |
| Full `WowViewer.Core.Tests` suite | 0 | 2040 passed, 21 failed (pre-existing baseline), 1 skipped |

Live viewer visual confirmation remains operator-owned.
