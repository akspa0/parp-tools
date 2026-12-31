# Titi Upstream Delta — 2026-12-31 (Afternoon Sync)

Synced from `T1ti/wowdecomp` branch `t1ti_main`:
- `docs/PM4.md` → `.secrets/from_Titi/PM4.md` and [`PM4-upstream-2026-12-31b.md`](PM4-upstream-2026-12-31b.md)
- `docs/MakePathing.md` → `.secrets/from_Titi/MakePathing.md` and [`MakePathing-upstream-2026-12-31b.md`](MakePathing-upstream-2026-12-31b.md)

Earlier morning sync on the same day: [`titi-upstream-delta-2026-12-31.md`](titi-upstream-delta-2026-12-31.md).

## 1. Snapshot Hashes & Sizes

| File | Previous (2026-12-31 AM) | New (2026-12-31 PM) | Size Delta |
|---|---:|---:|---:|
| `PM4.md` | 239,619 B (`22641B477496763B6550F4F1F83B04BD49E1EF50971B73FF5A4C5551963F33DA`) | **243,112 B** (`2BBBBE36DE821429187DDD93AC157691FEEEF9DC43C97290C11B3466CA54C237`) | +3,493 B |
| `MakePathing.md` | 10,400 B (`0378A1D1EFFE09DF14CF07A86A05F9DFE96ED252C24E3CBD70EA59D0480678BB`) | **16,213 B** (`071630BC5C7C333F57980CD3FA46912ED90687D7EDFF1A17D9D1E38EE453701F`) | +5,813 B |

## 2. New Verified Mechanics in `PM4.md`

1. **`PATHCHUNKLIQUIDS` 9×9 vertex-based liquid tracking (verified 2026-12-31):**
   - A vertex has liquid when its cell in the layer has liquid (the cell it is the first corner of; for the layer's last row/column, the last cell there).
   - An ADT cell is wet when **any** of its four vertices has liquid; its height is the mean of its wet vertices. Water therefore extends one cell further up and left than MH2O's own bits or MCLQ's.
   - Every layer writes heights for its wet vertices (last write wins). **Format-2 ocean layers (no heights) write none** — ocean stays at 0 (grid start), and over another liquid the other liquid's height stays.
   - Leaf liquid height remains `trunc_toward_zero(4 × mean(wet ADT cells))`.
   - Measured improvement across 412 tiles with terrain + `MPRR`: wrong liquid cell heights **1,520 → 0**, **+51,702** liquid cells recovered, terrain byte-identical tiles **194 → 212**, wholly identical tiles **151 → 164**. Prior discrepancies on `50_14` (4,544 cells), `47_40` (3,616), and `28_23` (1,760) were caused by cell-bit-only tracking, not post-bake map edits.
   - Across 6,006 other-map tiles: 200 tiles change (+43,114 / −502 cells).

2. **Double-precision normal length for WMO cover rays (verified 2026-12-31, C++ tool):**
   - The plane normal normalization step (`1 / length`) under WMO cover rays is computed in double precision; float32 causes 40,000–75,000 wrong `MPRR` bytes on `46_52` and up to 47,000 on `47_52`.

3. **Whole-map cell lookup for `MPRL` ground contacts (verified 2026-12-31):**
   - Edge points past the border resolve the ground cell using whole-map coordinates: `floor(coord * 0.96f)` in float32 minus the tile's first cell (`OO_COORD_TO_SUBCHUNK`, 0.24), rather than tile-relative coordinates or rounding `coord - 0.5`.

4. **5,765-tile `source-flags` audit (2026-12-31):**
   - Confirmed across 502 development files and 5,765 other-map tiles (1,515 WMOs, 6,182 M2s): no missing `MSUR` flags (`0x01, 0x02, 0x04, 0x10` only) and no missing `MPRR` types (the 6 known types only).
   - Special liquids (lava, slime, ocean, fatigue zone, non-fishable) have no distinct PM4 encoding — all go strictly by depth > 1.5 yd.
   - **`MOGP 0x80` (unreachable WMO groups):** 17 groups in 9 WMOs (735 walkable faces in 6 groups). Client movement ignores them (`CMapObj::GetTris`), so `MakePathing` excludes them as floors and blockers (inferred).

## 3. New Mechanics in `MakePathing.md` & Inspected C++ Sources

Also inspected upstream C++ files from `T1ti/wowdecomp` (`t1ti_main`):
- `WoW/Tools/MakePathing/PathFloorLinks.cpp`
- `WoW/Tools/MakePathing/PathingRules.h`
- `WowEdit/Source/App/WowEditPathing.cpp`
- `Tools/WowEditApp/PathingDlg.cpp`

Key additions documented:
- **`MakePathing -c [-v <version>]`** prints all constants/rules (`PathConfig` / `PathingRules.h`).
- **`MakePathing -n`** expands `-t` tile rebuilds to every neighbor touched by object bounds (avg 2.3 neighbors/tile on Azeroth via `PathInputs`) plus stale tiles tracked in `.pathlog`.
- **`<map>.buildings`** destructible-building / phased-WMO manifest (`spawn` within 1 yd → `template` → name fallback). Phased WMOs (e.g. `DeathKnightStart_43_27`) share `F_DESTROYABLE` and store overlapping states under `MDOS`/`MDSF`.
- **Whole-client benchmark:** all 106 maps in under 3 minutes (Azeroth 687 tiles in 11.2 s / 6.7 s with PD4s; Northrend 1,131 tiles in 27.5 s).
- **Precision discipline:** `/fp:precise` SSE float32 throughout; double precision only for placement `cos`/`sin`, WMO cover-ray normal length, and vertex-pool hash safety. Search limit `4096` floors.
- **WowEdit Pathing Tool UI (`WowEditPathing.cpp` + `PathingDlg.cpp`):**
  - 6 grouped checkbox sections with inline color swatches: **M2**, **WMO (by flags)**, **Links (by kind)**, **Graph**, **Terrain (`MPRR`)**, **Contacts (`MPRL`)**.
  - Per-group `Fill` / `Outlines` toggles, global `Through` (no depth test) and `Cull` (frustum culling) toggles, destructible `Building State` combo (`0..3`, `-1: All`), and live tile/view info.
  - Builds all layers up front so toggling is instant; frustum-culls 4×4 chunk blocks; loads tiles incrementally (~2 ms/tile).
- **Link builder rules (`PathFloorLinks.cpp` + `PathingRules.h`):**
  - 3 passes: shared edges → collinear edges → gap edges (`LINK_MAX_GAP = 1.0f`).
  - `CPathPortalCover` tracks accepted portal quads (distance `< 0.05f`, edge tolerance `0.01f`) to suppress redundant covered portals.
  - Wall quad `[b, b+room, a+room, a]` clipped against `from.planes[prev]`, `from.planes[next]`, `from.plane`, and `from.ceiling` (or `m_front` box for gaps).
  - Real `CPathSight` ray occlusion (`LINK_EYE_HEIGHT = 0.33f`, `WMO_RAY_TOLERANCE = 0.01f`, `M2_RAY_TOLERANCE = 1e-6f`).
  - `DropOneWayLinks()` removes asymmetric intra-tile links after linking.

## 4. Impact on Our Codebase

No code was modified in this documentation/regrouping pass. Findings are scheduled in:
- [`../../../docs/architecture/pm4-mastering-and-inspector-plan.md`](../../../docs/architecture/pm4-mastering-and-inspector-plan.md)
  - **Phase 1:** Port `PathFloorLinks.cpp` portal clipping, `CPathPortalCover`, real `CPathSight`, `int` link-count guard, and `DropOneWayLinks` into `Pm4NavmeshMasterBuilder.cs` (fixes the 213 s / 121 MB `AhnQiraj_29_48.pm4` explosion), plus `PATHCHUNKLIQUIDS` 9×9 vertex-wetness in `Pm4MprrQuadtreeBuilder.cs` and `MOGP 0x80` skip in `Pm4AssetGeometryReaders.cs`.
  - **Phase 3:** Replace the cluttered PM4 sidebar experience with a calm, Titi-inspired grouped-layer Pathing Inspector panel plus 3D raycast mouse-over hover tooltips.
