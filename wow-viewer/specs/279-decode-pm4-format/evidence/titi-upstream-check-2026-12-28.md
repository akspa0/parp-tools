# Titi PM4.md Upstream Check — 2026-12-28

Binding check per root `AGENTS.md` at the start of the 2026-12-28 PM4 tooling alignment task: fetched
`https://raw.githubusercontent.com/T1ti/wowdecomp/t1ti_main/docs/PM4.md` (HTTP 200, 165,397 bytes,
SHA-256 `620D8E178C14C6BD7F1820A2AF31859245B6A2D110447DD0CB1455FF430D4C65`) and diffed against
both `.secrets/from_Titi/PM4.md` (123,673 bytes, SHA-256
`AE597285EC98E0D2679D682B71D2051EC55FE71FA284DA776935E57B53DDA7B2`) and the saved upstream
snapshot `PM4-upstream-2026-12-27.md` before relying on it.

| Comparison | Result |
|---|---|
| Upstream 2026-12-28 vs saved upstream 2026-12-27 | **No delta** — identical SHA-256 `620D8E17…` |
| Upstream 2026-12-28 vs local snapshot | 455 differing lines (1,131 → 1,270 lines; the +469/−329 delta already recorded in `titi-upstream-delta-2026-12-27.md`) |

Full upstream text saved at `PM4-upstream-2026-12-28.md`; full diff at `PM4-delta-2026-12-28.diff`.
The local snapshot `.secrets/from_Titi/PM4.md` was synced byte-for-byte to the upstream text in this
pass so future checks compare against the current authority.

## Authoritative facts relevant to tooling alignment

The 2026-12-27 delta facts remain current (no new upstream text since):

1. **Placement matrix bit-exact float32 order** (`models.placement_matrix`, `models.place`):
   `R = Rz(rot[1]) · Ry(rot[0]) · Rx(rot[2])`, angles × `0.017453292`; stored
   `x,y,z = row·vertex + pos[2], pos[0], pos[1]`; `(y+z)+x` for WMO vertices and M2 corner 0,
   `(x+y)+z` for M2 corners 1 and 2. **Already wired** in `Pm4TitiPlacementMath` (Wayfinder T0).
2. **Cataclysm `_obj0` scale bake**: `floor(round(s · 9/16) · 16/9)` + `bake_scale` +1 rule +
   `scale / 1024` six-decimal `ScaleOf`. **Already wired** in `Pm4TitiPlacementMath`.
3. **MSCN dual float32 summation + `MIN_CROSS = 0.001`**. **Already wired** in
   `Pm4TitiPlacementMath.ComputeMergedPolygonNormalAndPoint`.
4. **WMO liquid floor faces (bit `0x04` on `MSUR._0x00`, `0x1C` = liquid surface)**: up-facing face
   under its own group's MLIQ by > 1.5 yd is cut at the surface; `0x1C` is
   `f32(MODF height + MLIQ vertex height)` bit-for-bit; walkable down to normal z ≥ 0.300.
   **Not yet represented as a named constant/helper in core PM4.**
5. **Walkable threshold** `normal.Z ≥ cos 53° = 0.601815`; no polygon < 0.01 yd²; joined polygons
   have no corner with `|a×b|² < 0.001`. **Already wired** in `Pm4TitiPlacementMath` and
   `Pm4ModelLibraryIndex.WalkableMinNormalZ`.
6. **MPRR grid frame**: 512×512 cells/tile, 1.0417 yd (4 per ADT outer-vertex spacing); cell x along
   file x (world −Y), cell y along world −X; cell (0,0) is the tile corner of largest world X and Y.
   **Partially represented** (`PlacementAlignmentService.GridSize = 512`,
   `FieldTraceService.YardsPerMprrCell = 533.33333f / 512f`), no authoritative named frame helper.
7. **MSCN semantics**: `MSCN[i]` for `i < len(MSUR)` is polygon i's point (frame);
   `MSCN[len(MSUR) + connectionId]` is the portal point. **Stale viewer labels still describe MSCN
   as an "indexed exterior boundary contour / collision normal anchors referenced by MSLK.RefIndex"**
   (`Pm4WorkbenchSidebarService.cs`, `Pm4OverlayScene.Selection.cs`, `Pm4OverlayScene.cs`).
