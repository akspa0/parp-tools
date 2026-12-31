# PM4 Chunk Semantics

**Status**: Active (reconciled 2026-12-07 against Specs 270, 279, 288–303) | **Owner**: WoWViewer PM4 lane

> **Source of truth**: Baseline `wowdev.wiki` pages are [PM4](https://wowdev.wiki/PM4) and [PD4](https://wowdev.wiki/PD4). For corpus-wide measurements, wiki-assumption deltas, and open questions, see [PM4 Format Reference](../research/pm4-format-reference.md), [PM4/PD4 wowdev.wiki draft](../wowdev-wiki/pm4-pd4-draft.md), and [Spec 279](../../specs/279-decode-pm4-format/spec.md). This document summarizes the verified stream relationships and rendering semantics in general terms, with `wow-viewer`-specific implementation notes separated at the end.

---

## The Streams, in Dependency Order

| Stream | What it is | Verified Semantic | Reach / Join Path |
|---|---|---|---|
| **MSHD** | Tile header (`32B`) | `(s1, height, s0)` dimensions in whole yards of the placed `MODF` + `MDDF` **drawn** bounding box, clipped horizontally to the tile's float32 border planes (`low = f32(index * f32(1600/3))`, `high = f32(low + f32(1600/3))`; capped at `534`). Empty tiles store `(534, 1, 534)`. Root of the tile's 8-level k-d tree. `0x0C..0x1C` = `0` | Standalone tile header (`Pm4MshdHeader`) |
| **MSUR** | Surface record (`32B` per polygon fan) | Walkable or structural collision polygon (`GroupKey` `+0x00` = surface class; `_0x1C` = the WMO's MODF `position[1]` (height), `0` for M2s, and the liquid surface height on `0x04` floors) | `MSVI[MsviFirstIndex .. +IndexCount)` → `MSVT`; `MSLK[_0x18 .. +_0x02)` → `MSLK` |
| **MSVI** | Surface-index stream (`4B`) | Indices into `MSVT` for each `MSUR` polygon fan (`77%` quads in PD4) | Reached via `MSUR.MsviFirstIndex` + `IndexCount` (`_0x01`) |
| **MSVT** | Surface vertices (`12B`) | 3D vertex positions in raw YXZ pre-subtraction frame (`17066.666 - x/y`, `z`) | Reached via `MSVI` |
| **MSLK** | Surface-adjacency link (`20B` PM4 / `24B` PD4) | Directed/reciprocal surface-to-surface edge record (`+0x00` `TypeFlags` role, `+0x01` zero-based source-edge ordinal, `+0x04` connection id dense from 0 — `MSCN[len(MSUR) + id]` is its portal point, `+0x0C` `LinkId` target tile, `+0x10` `RefIndex` target `MSUR`) | Owned contiguously by `MSUR` via `MSUR._0x18` (`mslk_first_index`) + `_0x02` (`mslk_index_count`) |
| **MSPI** | Path-index stream (`4B`) | Indices into `MSPV` for blocked/wall/step portal quads (`47.03%` of links; `-1` = open passage) | `MSPI[link.MspiFirstIndex .. +link.MspiIndexCount]` → `MSPV` |
| **MSPV** | Path/wall vertices (`12B`) | Vertical wall/step portal quad vertices (`0%` Z-dominant normals; `43.15%` share floor-edge junctions with `MSVT`) | Reached via `MSPI` |
| **MSCN** | Path-graph points (`12B`) | `MSCN[i]` (`i < len(MSUR)`) is polygon `i`'s centroid; `MSCN[len(MSUR) + id]` is the portal centre of connection `id` (within 0.001 yd). Count = `len(MSUR) + number of MSLK connection ids` (309/309). **NOT** indexed by `MSUR._0x18`, and **NOT** normals | Sequential array order; cross-tile stitching checks `<= 0.5` yd coincidence across borders |
| **MPRL** | Terrain-contact points (`24B`) | Each record is a terrain leaf → object polygon connection: `0x00` tile id, `0x02` −1, `0x04` the touched `MSUR` polygon, `0x06` 0x8000, `0x08` position in the placement frame, `0x14` edge ordinal or −1, `0x16` 0x3FFF when `0x14 = −1`. **Only permuted chunk**: `(MapOrigin - p.Z, MapOrigin - p.X, p.Y)` | Listed in its leaf's `MPRR` range; at most one per (polygon, leaf) |
| **MPRR** | Adaptive quadtree index (`16B` blocks = four `uint16` pairs) | 16-byte quadtree blocks over a `512 × 512` tile grid: leaf blocks carry `0x00` first `MPRL` index, `0x02` `MPRL` count, `0x03` type, `0x04` liquid height in quarter yards (`0xFFFF` otherwise), `0x06` 0, `0x08` first cell x/y, `0x0C` last cell x/y; internal nodes hold four child block indices into `MPRR` itself. The tree is minimal by type; the builder (256 roots, depth-first, quadrant order) is verified. The `4k+3` `0xFFFF`-run framing is refuted — `0xFFFF` sits at word pair `[1]`, so splitting on it fuses adjacent blocks. | Leaves partition `MPRL` exactly once; child indices point into `MPRR` ([Spec 304 research §2.1, lines 30–41](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/research.md), [Phase 0 forensic receipt, line 34](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md), [Spec 279 Phase 2D receipt](../../specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md)) |
| **MDBH / MDBI / MDBF / MDOS / MDSF** | Destructible-building payloads | Links `MSUR` surfaces (`MDSF.MsurIndex`) to `MDOS` destruction states and `MDBF` filenames | Present on essentially one corpus tile |

---

## Surface Class (`MSUR.GroupKey` `+0x00`) vs. Link Role (`MSLK.TypeFlags` `+0x00`)

Earlier 2026-06 docs conflated `MSUR` surface classes with `MSLK.TypeFlags`. Corpus measurements (Spec 279) and Spec 302 separate them cleanly:

1. **`MSUR.GroupKey` (`MSUR` offset `+0x00`) — Surface Class**
   - `0x03`: **M2 doodad walkable top** (`100%` carry `_0x1C == 0.0f`). Aligned vertically by `TopZ - modelTopZ * scale` in `Pm4DirectModelMatcher`.
   - `0x10..0x15`: **WMO surface class flags** (`0x10` WMO, `0x02` outdoor / `MOGP 0x8`, `0x04` floor under WMO liquid with `0x1C` = liquid surface height and `0.5 yd` clearance, `0x01` `MOGP 0x8000`). Not elevation strata.
   - *(Note: Spec 302 comments in `Pm4ColorCodingEngine.cs` mention `MSUR.0x08` by typo; offset `+0x08` in `MSUR` is `Normal.Y`. Runtime code reads `DominantGroupKey` from `MSUR.GroupKey` at `+0x00`.)*

2. **`MSLK.TypeFlags` (`MSLK` offset `+0x00`) — Connection Role Bitfield**
   - **Bit 0 (`0x01`)**: record carries **no** `MSPI`/`MSPV` wall geometry (`0x01` and `0x11` have `MspiFirstIndex == -1` `100%` of the time; open passage).
   - **Bits 1 & 2**: mutually exclusive two-state selector (`bits 3` and `4` act as modifiers).
   - **Bit 4 (`0x10`)**: destructible building (`MDSF` lists both polygons; 9,458/9,458 on `00_00`).

---

## Generation (two-stage reconstruction, updated 2026-12-31)

Titi's 2026-12-31 `PM4.md` and `MakePathing.md` ([delta](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-31.md)) confirm the two-stage pipeline: `MakePathing` reproduces **166 of 412** development tiles byte-for-byte (with 107 more differing only in ground `MPRL`/`MPRR`/`MSHD`).

- **Stage 1 — per model, model coordinates, WMOs only.** Merge walkable triangles (`normal Z >= cos 53° = 0.601815`; `cos 50°` for 1.0 release WMOs), cut under the WMO's own floors (liquid floors `0x04` cut with `0.5 yd` clearance over liquid surface, kept down to ~`0.25` normal Z), merge again, finish (sequential edge-collapse `< 0.1 yd`), and link. Unlinked floors drop. The two known 6.0 PD4s (`MVER 0x30`, `MCRC 0`) hold exactly this stage-1 output.
- **Stage 2 — per tile, float32 world coordinates, every object.** Place WMO stage-1 floors and M2 walkable triangles using double-precision trig on float32 angles (`(y+z)+x` for WMO XYZ, `(x+y)+z` for M2 corner 0 XY and `(y+z)+x` for corner 0 Z, `(x+y)+z` for M2 corners 1/2 XYZ). Clip to float32 tile borders, merge (WMO and M2 share one class; touching boxes required), cut in one list (`_Search` capped at `4096`), merge, finish, pool corners (`10 mm`).
- **Exact collidable face rule.** `F_COLLISION (0x08) OR (F_RENDER (0x20) AND NOT F_DETAIL/no-collide (0x04))`, then walkable (`normal Z >= 0.601815`). Local 2026-12-07 stage-1 probe receipts remain historical evidence of our earlier prototype (`Pm4Stage1ReconstructionProbe`). [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2p-stage1-face-rule-transform-2026-12-07.md)
- **Byte-reversed WMO chunk tags.** The 3.3.5 WMOs in `H:\CLIENTS\WoW335` carry `REVM`/`PGOM`/`YPOM`/`IVOM`/`TVOM` (reversed `MVER`/`MOGP`/`MOPY`/`MOVI`/`MOVT`); a reader that only accepts forward tags sees zero groups. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2m-stage1-mpq-coverage-2026-12-07.md)

---

## What Cyan (`MSCN`) and Magenta (`MSPV`) Cubes Represent

- **Cyan (`MSCN`)**: Path-graph points (`MSCN[i < len(MSUR)]` = polygon `i`'s frame point; `MSCN[len(MSUR) + connectionId]` = portal point). Count equals `len(MSUR) + number of MSLK connection ids` (309/309). Coincident `MSCN` points (`<= 0.5` yd) stitch multi-tile `Pm4CompoundObject` structures in the viewer (Spec 301).
- **Magenta (`MSPV`)**: Portal/wall quad vertices (`Pm4ColorMspv`) reached via `MSLK` → `MSPI`. They stand vertically on blocked `MSUR` adjacency edges (`0%` Z-dominant normals) and also participate in cross-tile topological stitching alongside `MSLK` links (Spec 303).

---

## Common Pitfalls

- **`MSUR._0x18` (`MscnRefIndex` alias) is `mslk_first_index`, NOT `MSCN`.** `MSUR[_0x18 .. +_0x02)` partitions `MSLK` `100%` with zero overruns (`517,783/517,783`), whereas reading it against `MSCN` overruns `6,240` times. Legacy `MscnRefIndex` property names remain in `Pm4ResearchChunkModels.cs` for binary compatibility only.
- **`MSUR._0x02` (`AttributeMask` alias) is `mslk_index_count`, NOT a bitmask.**
- **`MSUR._0x1C` (`CK24` alias) is IEEE-754 `Placement.Z`, NOT a unique object ID.** Grouping solely by `CK24` collides whenever two objects sit at equal elevation `Z` on a plateau, and lumps all doodads into `0.0f`. Viewer selection and clustering use composite `(TileX, TileY, ComponentId)` identity (`Pm4ObjectIdentity`, Spec 296) and `Pm4CompoundObject` assembly (Specs 300–303).
- **`MSUR._0x10` (`Height` alias) is signed plane distance `-dot(normal, v0)`** in raw `MSVT` space (`99.998%` exact).
- **`MPRL._0x04` (`TouchedMsurIndex`) is the touched `MSUR` polygon index, NOT an object-group ID or heading angle.** Legacy `Pm4PlacementMath` / `Pm4OverlayMprlHelpers` angle-decode helpers are deprecated.
- **`MSLK.LinkId` (`+0x0C`) packs tile coordinates reversed relative to filename order:** `0xFFFF0000 | (tileY << 8) | tileX` (`targetTileX = LinkId & 0xFF`, `targetTileY = (LinkId >> 8) & 0xFF`).

---

## Rendering & Overlay Architecture (General)

1. **Coordinate Mapping:** Transform PM4 `MSVT`/`MSPV`/`MSCN` via `(MapOrigin - x, MapOrigin - y, z)` and `MPRL` via `(MapOrigin - p.Z, MapOrigin - p.X, p.Y)` (`MapOrigin = 17066.66666`); keep PD4 object-local around `(0, 0, 0)`. Bias overlay geometry with `glPolygonOffset` (or a small `+Z` lift) to avoid terrain z-fighting.
2. **Pass & Draw Order:** Draw in the post-transparent debug overlay pass (`Blend(SrcAlpha, OneMinusSrcAlpha)`, `DepthMask(false)`, `CullFace` OFF): translucent unlit surface fills (`alpha ~ 0.20`) + `MSPI`/`MSPV` wall quads → `MSCN`/`MSPV`/`MPRL` markers → deduplicated perimeter wireframes, extruded 3D hull footprints, and compound selection bounds.
3. **Coloring & Stitching:** Key semantic classes off `MSUR.GroupKey` (`+0x00`), preserve semantic hues on selection, and stitch cross-tile structures via coincident `MSCN` (`<= 0.5` yd), `MSPV`, and `MSLK` links.

---

## Reference Implementation (`wow-viewer`)

`Pm4OverlayScene` (`wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/`) uses two cache layers (`wow-viewer/src/core/WowViewer.Core.PM4/Caching/`):

1. **Per-file cache** (`Pm4PerFileCacheService`, magic `PM4F`, **`EntryVersion = 10`** in `pm4PerFileCacheService.cs`): gzip-compressed decoded `Pm4PerFileCacheEntry` stored under `output/cache/pm4-overlay/{dataSourceSegment}/{mapName}/files/{normalizedPath}.pm4cache`, validated by `(fileLength, looseFileWriteTicks)`, plus an in-memory LRU `Pm4PerFileCache` (cap `256`).
2. **Per-window cache** (`Pm4OverlayCacheService`, magic `PM4C`, codec in `Pm4OverlayCacheCodec.cs`): gzip blob keyed by `(mapName, candidateSignature)` for fast revisit of identical camera windows.

For implementation-specific renderer caveats (`Pm4OverlayMeshRenderer`, `Pd4ResearchReader` loose-file routing, `+0.5f` Z-lift, cube-capped `MSCN`/`MSPV`), see [PM4/PD4 draft §7b.4](../wowdev-wiki/pm4-pd4-draft.md#4-reference-implementation-notes-wow-viewer).

---

## Cross-References

- **Format Reference (Corpus Proof)**: [`wow-viewer/docs/research/pm4-format-reference.md`](../research/pm4-format-reference.md)
- **Color Palette**: [`wow-viewer/docs/architecture/pm4-color-palette.md`](pm4-color-palette.md)
- **Core Reader & Models**: `wow-viewer/src/core/WowViewer.Core.PM4/Services/Pm4ResearchReader.cs`, `Pd4ResearchReader.cs`, `Models/Pm4ResearchChunkModels.cs`, `Services/Pm4CoordinateService.cs`
- **Viewer Overlay & Clustering**: `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/Pm4OverlayScene.cs`, `Pm4OverlayGeometry.cs`, `Services/Pm4ColorCodingService.cs`, `Services/Pm4CompoundObjectService.cs`
