# Amendment A4 (2026-12-27) — Binding Restoration Contract (Operator Directive)

**Operator directive, recorded verbatim in substance.** This supersedes the automatic `MinimapLab build-map` fusion/donor-transfer rules and any agent-authored rule that conflicts with it. No further implementation may add rules not stated here without operator approval (§9 scope freeze).

## 1. Source and target

- `original_development` is the **source**.
- Regenerate only the **missing tiles**, including **ghost tiles** (absent tiles with incoming cross-tile `MSLK` links).
- Tiles that already exist in `original_development` are **not** regenerated, fused, stitched, or overwritten.

## 2. Regeneration inputs

- **PM4 `MPRR` + WDL** regenerate the missing tiles.
- **MCCV minimaps** are painted onto the outputs **if the output does not contain texturing info**.
- **Objects** come from PM4 or existing data from real donor tiles — not from automatic donor/object transfer.

## 3. Training data

- Train against **all tiles in 3.0.1 and 0.5.3**.
- **Do not use 3.3.5 at all.**

## 4. Donor tiles — strict matching only

- Donor tiles do **not** build merged/chunky output.
- Only **1:1 tiles that are precisely the same**, or **1/3rd of an ADT matching**, are eligible.
- For partial matches, **only the chunks that match** are used.
- **Do not carry over texture data** from chunks that do not match.
- **Do not merge tiles that have no business being merged.**

## 5. Rejected output

The `dev-map-trestle-residual-t6` build (2,145 tiles, 352 real + 1,256 donor + 215 WDL+Minimap + 177 Guide-Only + 145 Minimap-Only) is **rejected**. Its `GuidedTerrainFusionService` multigrid fusion stamped 52.91–55.01 yd corner spikes onto flat tiles (e.g. `42_29`, whose refined NPZ is −1.18…+0.54 yd with exact 0.0 WDL corners), applied automatic Tier 1.5 donor surface/object transfer, and merged chunks across unrelated tiles. It is diagnostic evidence only and must not be used as the map output.

## 6. Immediate consequence

Stop running `MinimapLab build-map` with its automatic fusion and donor-transfer tiers. The next implementation must be scoped to: verbatim `original_development` tiles + regeneration of missing/ghost tiles from PM4 `MPRR` + WDL + MCCV minimap painting where no texturing exists + strict 1:1 or 1/3rd-ADT chunk-exact donor use only.
