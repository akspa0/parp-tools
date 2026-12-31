# PM4 / PD4 — Data Relationships and Build-Out

## What our probes established (2026-12-05/06/07)

Read this first. Every item below has a local §9.2 receipt.

- **MPRR leaves are adaptive, and small leaves are enriched on steep donor normals.** Power-of-two square leaves in `{1,2,4,8,16,32}` under 256 roots partition the 512×512 grid exactly once in four fixtures. On `14_50`, small leaves have steep-normal fraction `0.1325` vs `0.0023` for large leaves (ratio `57.98`); shuffled control `−0.0001`. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md)
- **`MPRL.PolygonEdgeIndex` is a polygon edge ordinal.** `4,153/4,714` (`88.10%`) nearest-edge matches against `26.16%` shuffled on one denominator; `InteriorMarker == 0x3FFF` on `2,406/2,406` interior points; permuted order leaves the rate unchanged. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2e-mprl-0x14-2026-12-06.md)
- **M2/MODF footprints align with PM4 object-covered cells after the MPRR axis convention is applied.** On 10 real tiles, covered-in-footprint recall `0.6191` vs `0.1035` shuffled-placement and `0.2956` shuffled-label; walkable-in-footprint `0.1942` vs `0.2220` shuffled. Placement/scale constraint signal only; Q16 unchanged. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2f-m2-terrain-footprint-2026-12-06.md)
- **Coverage is not complete.** 37 questions: 3 Resolved, 2 Refuted, 17 Partial, 12 Open, 3 operator-blocked; SC-005 full comprehension withheld. [Receipt](../../specs/279-decode-pm4-format/evidence/coverage-gap-register-2026-12-06.md)
- **This client stores WMO chunk tags byte-reversed.** The 3.3.5 WMOs in `H:\CLIENTS\WoW335` carry `REVM`/`PGOM`/`YPOM`/`IVOM`/`TVOM` (reversed `MVER`/`MOGP`/`MOPY`/`MOVI`/`MOVT`) in both loose and MPQ-packed files; a reader that only accepts the forward tags sees zero groups. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2m-stage1-mpq-coverage-2026-12-07.md)
- **`MSLK.Subtype` is a zero-based source polygon edge ordinal; `GroupObjectId` is not a direct point index (`T021`).** Across `502` files (`1,273,335` window links), `source-zero-based` separates strongly (`OtherBnd = 674,013`, `AuxEdge = 143,325`, `AuxPlane = 536,142` vs `source-shift-1-control` `137`/`71`/`3,120`), while all 12 `GroupObjectId` point-index candidates stay ≤ `0.2%` or lose to `source-MSCN-hashed-control` (`source-MSCN` `Both = 1` vs `209`; `source-MPRL-raw` `0`). [Drive report](../../specs/279-decode-pm4-format/evidence/research-drive-T021-2026-12-07.md)
- **MPRR small-leaf steepness correlation generalizes whole-map (`280` companion ADTs), and the `MVER`/`MCNR` conflict is resolved (`2D residuals`).** Across `502` MPRR tiles (`280` with companion root ADTs; `33_38`/`42_49` absent), `201/207` subdivided steep tiles have `small > large` (`187` at `≥ 2×`), corpus small-leaf steep rate `0.2571` vs large-leaf `0.0251` (`10.24×` enrichment; `14_50` reproduces `57.98×`; all 6 controls pass). Across all `280/280` ADTs (`3,512,320` samples), `MVER` chunk size at `+4` is `4` while `MVER` version payload at `+8` is `18`, and `MCVT` normal Z matches `MCNR` byte `+2` (`MAE = 0.0152` vs `0.8663`/`0.8660`). [Drive report](../../specs/279-decode-pm4-format/evidence/research-drive-2D_residuals-2026-12-07.md)
- **MPRR is complete, and the terrain signals are now measured.** All 616 files: 114 empty stubs, 502 exact 512×512 partitions, depth 0–5; leaf `+0x00`/`+0x02` is a validated in-bounds MPRL window; no unexplained hidden bit band. MPRR steep correlates with the minimap's baked shadow (`r = -0.1104` vs controls ~0; steep 19% darker). Cross-tile links recover 59 absent tiles, 44 with portal geometry; the portal minimum Z matches the WDL minimum within 5 yd on 13/44. The WDL+MPRL fallback does not reproduce a real ADT (`r ≈ 0` on the `0_0` Rosetta tile), so a merge must be per chunk against the base. See §7.1. [Receipts](../../specs/306-pm4-mprr-signal-completeness/evidence/museum-pm4-terrain-merge-2026-12-08.md)

---

Companion to [`pm4-pd4-draft.md`](pm4-pd4-draft.md). Diagrams use Mermaid. Field semantics are cited to local §9.2 receipts or to the current upstream [Titi PM4 reference](https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md) (synced 2026-12-31, 239,619 B, SHA-256 `22641B477496763B6550F4F1F83B04BD49E1EF50971B73FF5A4C5551963F33DA`, plus `MakePathing.md`; [delta record](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-31.md)). `[Titi Verified]` marks a claim carrying that label upstream; `[Titi Working]` marks a supported but unproven interpretation.

---

## 1. Chunk relationship graph

```mermaid
flowchart TD
    MVER["MVER<br/>format version"]

    subgraph Header["Header words"]
        MSHD["MSHD<br/>s1, height, s0<br/>placed drawn box clipped to tile"]
    end

    subgraph Surfaces["Object navmesh"]
        MSUR["MSUR<br/>SurfaceClass 0x10 WMO / 0x02 outdoor<br/>0x04 under-liquid / 0x01 MOGP 0x8000<br/>MslkIndexCount, MslkFirstIndex, PlacementZ<br/>32 B each"]
        MSVI["MSVI<br/>u32 vertex indices"]
        MSVT["MSVT<br/>floor vertices<br/>(MO-X, MO-Y, Z)"]
        MSLK["MSLK<br/>adjacency links<br/>flags 0x01/0x02/0x04/0x08/0x10<br/>20 B PM4 / 24 B PD4"]
        MSPI["MSPI<br/>portal indices"]
        MSPV["MSPV<br/>portal quad vertices"]
        MSCN["MSCN<br/>path points<br/>centroids + portals"]
    end

    subgraph Terrain["Terrain layer"]
        MPRR["MPRR<br/>16 B adaptive quadtree<br/>leaf types 0x03/0x05/0x09/0x10/0x20<br/>1x1..32x32 leaves"]
        MPRL["MPRL<br/>terrain contacts 24 B<br/>TouchedMsurIndex, PolygonEdgeIndex<br/>InteriorMarker, Position"]
    end

    subgraph Destructibles["Destructible buildings"]
        MDBH["MDBH<br/>building count"]
        MDBI["MDBI<br/>MODF uniqueIds"]
        MDBF["MDBF<br/>alternate WMO paths"]
        MDOS["MDOS<br/>(uniqueId, state)"]
        MDSF["MDSF<br/>(MSUR index, MDOS index)"]
    end

    ADT["ADT placement<br/>MODF / MDDF"]

    MVER --> MSHD

    MSUR -->|"0x14 window"| MSVI
    MSVI -->|"index"| MSVT
    MSUR -->|"0x18 + 0x02 window"| MSLK
    MSLK -->|"0x08 + 0x0B window"| MSPI
    MSPI -->|"index"| MSPV
    MSUR -->|"i < len(MSUR): centroid"| MSCN
    MSLK -->|"len(MSUR) + connectionId: portal"| MSCN

    MPRR -->|"leaf owns range"| MPRL
    MPRL -->|"0x04 = polygon index"| MSUR
    MSUR -->|"PlacementZ 0x1C (liquid surface Z on 0x04)"| ADT

    MDBH --> MDBI
    MDBI --> MDBF
    MDOS -->|"word0 = uniqueId"| MDBI
    MDSF -->|"MSUR index"| MSUR
    MDSF -->|"MDOS index"| MDOS
```

**Key relationships:**

| From | To | Mechanism | Evidence |
|---|---|---|---|
| `MSUR` | `MSVI` | `0x14` first index, length `0x01` | 517,783/517,783 contiguous pairs, 0 gaps; [Spec 324 msur-window](../../specs/324-pm4-slack-window-audit/evidence/msur-window-2026-12-17.md) |
| `MSVI` | `MSVT` | u32 vertex index | 1,930,146 / 1,930,146 fit; [Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md) |
| `MSUR` | `MSLK` | `MslkFirstIndex` (`0x18`), `MslkIndexCount` (`0x02`) | 1,273,335 links, 0 overruns; 517,783/517,783 contiguous pairs; [Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md) · [Spec 324 msur-window](../../specs/324-pm4-slack-window-audit/evidence/msur-window-2026-12-17.md) |
| `MSLK` | `MSPI` | `0x08` i24 first, `0x0B` count | 598,882 windows; [Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md) |
| `MSPI` | `MSPV` | u32 vertex index | 2,418,205 / 2,418,205 fit; [Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md) |
| `MSUR` | `MSCN` | `MSCN[i]` = polygon point | 309/309 count identity; 68% exact area centroids within 0.02 yd; [Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md) |
| `MSLK` | `MSCN` | `MSCN[len(MSUR)+id]` = portal point | portal-centre reconstruction 447,759/824,318 = 0.5432; [Spec 279 Phase 2U](../../specs/279-decode-pm4-format/evidence/phase-2u-mspv-mspi-path-kinds-2026-12-07.md) |
| `MPRR` | `MPRL` | leaf owns `[first, first+count)` | 178,588 / 178,588 exactly once; [Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md) |
| `MPRL` | `MSUR` | `TouchedMsurIndex` = touched polygon index; `PolygonEdgeIndex` / `InteriorMarker` | `PolygonEdgeIndex` nearest-edge match 88.10% vs 26.16% shuffled; 2,406/2,406 interior markers; [Spec 279 Phase 2E](../../specs/279-decode-pm4-format/evidence/phase-2e-mprl-0x14-2026-12-06.md) |
| `MSUR` | ADT placement | `PlacementZ` (`0x1C`) = WMO MODF `position[1]`; on `IsUnderLiquidSurface` (`0x04`) it is the liquid surface Z | 230,280/271,603 (84.8%) match a placement Z in the tile or 8 neighbours within 0.001 yd; [Spec 324 mprr-z](../../specs/324-pm4-slack-window-audit/evidence/mprr-z-2026-12-17.md) |
| `MSUR._0x00` | WMO group | `SurfaceClass`: `IsWmoSurface` (`0x10`, classes 16–21 key to a `MODF` row), `0x02` outdoor (18/19 exterior `MOGP 0x8`, 16/17 interior `0x2000`), `0x01` tracks `MOGP 0x8000`; `IsM2Surface` = class 3 | 99–100% outdoor, 96%/83% `0x01` with bit vs 21%/0% without; [Spec 279 Phase 2X](../../specs/279-decode-pm4-format/evidence/phase-2x-msur-finer-classes-2026-12-07.md) · [Upstream check](../../specs/279-decode-pm4-format/evidence/titi-upstream-check-2026-12-27c.md) |
| `MSUR._0x00` | WMO liquid | `IsUnderLiquidSurface` (`0x04`): floor under a WMO's own liquid; `PlacementZ` is the liquid surface height | 1.5 yd depth rule verified on `49_51`/`49_28`/`16_37`, 6,195 faces; [Upstream check](../../specs/279-decode-pm4-format/evidence/titi-upstream-check-2026-12-27c.md) |
| `MSLK._0x00` | link geometry | `0x01` fully shared (any counterpart), `0x02` collinear portal (ends+corners <= 0.1 yd; square edges dot<=0), `0x04` non-collinear gap, `0x08` height step > 2/3 yd, `0x10` destructible building (`MDSF`) | 669,956/669,956 `0x01`; 9,458/9,458 `0x10` on `00_00`; [Delta](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-31.md) |
| `MPRR` leaf types | terrain classification | `0x03` walkable, `0x05` steep (`< 0.601815` f32), `0x09` deep liquid, `0x11` object / hole / impassable (`MCNK 0x2`), `0x19` deep liquid + WMO cover, `0x29` deep liquid + M2 cover | 1,483,949 / 1,016,226 / 62,688 / 655,672 / 20,663 / 8,675; [Delta](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-31.md) |
| `MSHD` | tile object box | `(s1, height, s0)` placed MODF+MDDF drawn box clipped to float32 tile border planes (`534, 1, 534` when empty) | root of 8-level tile k-d tree; [Delta](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-31.md) |
| `MDSF` | `MSUR` / `MDOS` | direct indices | 2,684/2,684 destructible `MSUR` and 2,684/2,684 `MDOS` placement uniqueId; [Spec 279 Phase 3A](../../specs/279-decode-pm4-format/evidence/phase-3a-mdos-mdsf-association-2026-12-07.md) |

---

## 2. Build-out pipeline — how the data was generated

```mermaid
flowchart LR
    subgraph Sources["Blizzard authoring sources"]
        ADT_T["ADT terrain<br/>MCVT heights + MCNR normals"]
        ADT_W["ADT water<br/>MH2O / MCLQ"]
        WMO["WMO collision triangles<br/>MOPY flag 0x04 excluded"]
        M2["M2 doodad collision"]
        MODF["MODF / MDDF placements<br/>position, rotation, uniqueId"]
    end

    subgraph Classification["Per-cell classification"]
        SLOPE{"2x2 square: either triangle normal Z < 0.601815 (f32)?"}
        WATER{"over liquid<br/>depth > 1.5 yd?"}
        OBJECT{"object collision<br/>over ground?"}
    end

    subgraph Output["PM4 chunks"]
        MPRR_O["MPRR<br/>minimal quadtree<br/>of typed cells"]
        MSUR_O["MSUR<br/>merged convex polygons<br/>3-24 vertices"]
        MSLK_O["MSLK<br/>edge adjacency + portals"]
        LOS["Line of sight<br/>portal middle to both graph points<br/>0.33 yd eye; WMO slack 0.01<br/>M2 0.000001; NTempest::Intersect"]
        BAKE["Step 7: per-tile baking<br/>cross-tile links may dangle"]
        MSCN_O["MSCN<br/>centroids + portal points"]
        MPRL_O["MPRL<br/>ground contact points"]
    end

    ADT_T --> SLOPE
    ADT_W --> WATER
    WMO --> OBJECT
    M2 --> OBJECT

    SLOPE -->|"yes: steep 0x05"| MPRR_O
    SLOPE -->|"no: walkable 0x03"| MPRR_O
    WATER -->|"yes: liquid 0x09"| MPRR_O
    OBJECT -->|"yes: object 0x10 / 0x20"| MPRR_O

    WMO -->|"walkable triangles"| MSUR_O
    M2 --> MSUR_O
    MODF -->|"Z -> PlacementZ 0x1C"| MSUR_O
    MSUR_O --> MSLK_O
    MSLK_O --> LOS
    LOS --> BAKE
    BAKE --> MSCN_O
    MSUR_O --> MSCN_O
    MSUR_O -->|"polygon meets terrain"| MPRL_O
    ADT_T -->|"contact heights"| MPRL_O
    MPRL_O --> MPRR_O
```

**Generation rules (Titi Verified where labelled; Working otherwise):**

1. **Object polygons** come from walkable collision triangles (`normal Z >= cos 53° = 0.601815`; `cos 50°` for 1.0 release WMOs), merged into convex polygons of 3–24 vertices. Placement uses Titi's float32 matrix `Rz(rot[1]) · Ry(rot[0]) · Rx(rot[2])` with double-precision trig on float32 angles; WMO vertices sum `(y+z)+x` for XYZ, M2 corner 0 sums `(x+y)+z` for XY and `(y+z)+x` for Z, M2 corners 1/2 sum `(x+y)+z` for XYZ. Short edges (`< 0.1 yd`) collapse in one sequential loop round the ring; tile merge ignores WMO vs M2 class (M2 counts as exterior) and requires touching boxes; `_Search` caps at `4096` polygons. [Delta](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-31.md)
2. **Plane** is the exact normal and `-dot(normal, v0)` (99.998% exact in raw `MSVT` space). [Receipt: Spec 279 Q04](../../specs/279-decode-pm4-format/evidence/coverage-gap-register-2026-12-06.md) · [Spec 324 mprr-z](../../specs/324-pm4-slack-window-audit/evidence/mprr-z-2026-12-17.md)
2b. **Class bits (`SurfaceClass`, `MSUR._0x00`):** `IsWmoSurface` (`0x10`, classes 16–21 key to a `MODF` row; `IsM2Surface` = class 3 / key 0), `0x02` outdoor (18/19 exterior `MOGP 0x8`, 16/17 interior `0x2000`), `IsUnderLiquidSurface` (`0x04`) floor under WMO liquid with `PlacementZ` = liquid surface height, `0x01` tracks WMO group flag `0x8000`. The `0x04` depth rule is **> 1.5 yd**, verified on `49_51`/`49_28`/`16_37` with 0/6,195 faces wrong. [Upstream check](../../specs/279-decode-pm4-format/evidence/titi-upstream-check-2026-12-27c.md) · [Spec 279 Phase 2X](../../specs/279-decode-pm4-format/evidence/phase-2x-msur-finer-classes-2026-12-07.md)
3. **Adjacency** is per edge: `0x01` full share, `0x02` partial share with a 2-yard portal quad, `0x0A`/`0x0C` stepped (`+0x08`), `0x04` non-collinear, `0x10` mixed geometry. Connection ids are shared by both directions. [Upstream check](../../specs/279-decode-pm4-format/evidence/titi-upstream-check-2026-12-27c.md) · [Spec 279 Phase 2T](../../specs/279-decode-pm4-format/evidence/phase-2t-mslk-flag-bits-2026-12-07.md)
4. **Path points** are polygon points (68% exact area centroids) followed by portal points in connection-id order. [Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md) · [Upstream check](../../specs/279-decode-pm4-format/evidence/titi-upstream-check-2026-12-27c.md)
5. **Terrain** is classified per 1.0417-yard cell: a 2×2-cell square is too steep when either of its two ADT triangles has normal Z < `cos 53° = 0.601815` in float32 from corners as stored; liquid when MH2O depth > **1.5 yd** (leaf height stored as `i16` `trunc(4 * mean)` toward zero, excluding dry corner cells; `-1` = `-0.25 yd` is valid when bit `0x08` is set); covered by object, ADT hole, or impassable chunk (`MCNK 0x2`). Cover ray shoots 1,000 yd straight up from the middle of the square's bottom (lowest ground), checking objects whose box touches the square's box; steep/deep ground keeps squares ≥ 4 cells splitting; WMO upright faces (`z == 0` in model) do not face up; M2 rays ignore distance-0 faces. [Delta](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-31.md)
6. **Contacts** are points where object polygons meet terrain (using pre-pool polygon corners; checking neighbor-tile ground when past the border) — edge crossings with a step margin and interior points — attached to the owning terrain leaf. [Delta](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-31.md)
7. **Line of sight (`pm4gen.link_floors` step 5):** the middle of each portal must be in clear sight of both polygons' graph points **0.33 yd up**; collision faces block from both sides (WMO ray slack `0.01` inside MOGP group box, M2 `0.000001` in model space skipping model-space edges `< 0.1 yd` and checking placed drawn-box XY), terrain does not. [Delta](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-31.md)
8. **Per-tile baking (`pm4gen.link_floors` step 7):** each tile is baked on its own, so a cross-tile link can stay without a counterpart (131 of about 2,850 recorded ones; within a tile never). [Upstream check](../../specs/279-decode-pm4-format/evidence/titi-upstream-check-2026-12-27c.md) · [Spec 304 anomaly sweep](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/pm4-anomaly-sweep.md)

---

## 3. Cross-tile topology

```mermaid
flowchart LR
    subgraph TileA["development_14_50.pm4"]
        A_SUR["MSUR[i]"]
        A_LINK["MSLK link<br/>LinkId = 0xFFFF | (50<<8) | 14<br/>RefIndex = j"]
    end

    subgraph TileB["development_14_51.pm4"]
        B_SUR["MSUR[j]"]
        B_LINK["reciprocal link<br/>LinkId points back to 14_50<br/>RefIndex = i"]
    end

    A_SUR --> A_LINK
    A_LINK -->|"target tile + MSUR index"| B_SUR
    B_SUR --> B_LINK
    B_LINK -.->|"91% reciprocal"| A_SUR

    MISSING["1,114 links to tiles<br/>absent from corpus<br/>59 absent tiles"]
    A_LINK -.->|"7.1%"| MISSING
    MISSING -->|"44 tiles with portal geometry<br/>571 portal polygons"| MSPI_R["MSPI window"]
    MSPI_R --> MSPV_R["MSPV portal quads"]
    MSPV_R -->|"portal ground samples + neighbour shared edges"| GHOST["Ghost tile<br/>MCVT/MCNR rebuilt<br/>44/59; edge continuity 0.61 mean / 1.50 max yd"]
```

`LinkId` packs `0xFFFF0000 | (tileY << 8) | tileX`. `RefIndex` is the target tile's `MSUR` index. Cross-tile links are structurally sound: 0 out-of-range target indices, 91% reciprocal. The only gap is 1,114 links (7.1% of 15,773) to 59 tiles with no PM4 on disk; 44 have recoverable portal geometry (571 polygons) and 15 are anchor-only. [Spec 304 anomaly sweep](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/pm4-anomaly-sweep.md) · [Spec 306 ghost-portal-reconstruction](../../specs/306-pm4-mprr-signal-completeness/evidence/ghost-portal-reconstruction-2026-12-08.md) · [Spec 311 ghost-portal-adt](../../specs/311-epic-donor-map-corpus-regeneration/evidence/ghost-portal-adt-2026-12-10.md)

The upper half of `LinkId` is `0xFFFF` in `1,273,335 / 1,273,335` records — `1,272,221 / 1,272,221` present-target and `1,114 / 1,114` absent-target — with zero rate spread, zero chi-square and zero shuffled/wrong-target control deltas. It is a constant marker, not a bit field varying by target presence; the out-of-range group is empty. [Receipt: Spec 279 phase 2Y](../../specs/279-decode-pm4-format/evidence/phase-2y-mslk-upper-half-2026-12-07.md)

---

## 4. Query / consumption flow

```mermaid
flowchart TD
    Q["Path query at world (X, Y)"] --> CELL["Map to MPRR cell<br/>(X - first*533.33)/1.0417"]
    CELL --> LEAF["Find leaf containing cell"]
    LEAF --> TYPE{"Leaf type"}
    TYPE -->|"0x03 walkable"| OK["Walkable"]
    TYPE -->|"0x05 steep"| BLOCK["Blocked"]
    TYPE -->|"0x09 liquid"| LIQ["Liquid - depth check"]
    TYPE -->|"0x11/0x19/0x29 object-covered"| OBJ["Object-covered"]

    LEAF --> MPRL["MPRL contacts in leaf range"]
    MPRL --> SURF["Touched MSUR polygon<br/>(MPRL.0x04)"]
    SURF --> EDGE["Edge ordinal<br/>(MPRL.0x14)"]
    SURF --> ADJ["MSLK adjacency window<br/>(MSUR.0x18 + 0x02)"]
    ADJ --> NEIGH["Neighbour polygon<br/>(MSLK.RefIndex)"]
    NEIGH --> PORTAL{"MSPI window?"}
    PORTAL -->|"yes"| WALL["Vertical portal quad<br/>usable crossing"]
    PORTAL -->|"no"| OPEN["Open passage"]
```

Leaf types are `0x03` walkable, `0x05` too steep, `0x09` liquid, `0x10` covered by object, `0x20` object-in-liquid, with combined `0x11`/`0x19`/`0x29`; `0x09` is the liquid leaf type (bit `0x08` is the liquid bit). [Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md) · [Upstream check](../../specs/279-decode-pm4-format/evidence/titi-upstream-check-2026-12-27c.md)

---

## 5. Flag and field tables

### 5.1 `MSUR._0x00` — `SurfaceClass` flags

| Bit | Value | Meaning | Evidence |
|---|---|---|---|
| 0 | `0x01` | Tracks WMO group flag `0x8000` (96% class 17, 83% class 19 with the bit vs 21% and 0% without) | [Upstream check](../../specs/279-decode-pm4-format/evidence/titi-upstream-check-2026-12-27c.md) |
| 1 | `0x02` | Outdoor — class 18/19 in exterior WMO groups 99–100% | [Upstream check](../../specs/279-decode-pm4-format/evidence/titi-upstream-check-2026-12-27c.md) |
| 2 | `0x04` | `IsUnderLiquidSurface` — floor under WMO liquid; `PlacementZ` (`0x1C`) is the liquid surface height (> 1.5 yd depth, 0/6,195 faces wrong). Steepness is an MPRR leaf classification (53°, normal Z `< 0.6018`) | [Upstream check](../../specs/279-decode-pm4-format/evidence/titi-upstream-check-2026-12-27c.md) |
| 4 | `0x10` | `IsWmoSurface` — classes 16–21 key to a `MODF` row; `IsM2Surface` = class 3, `_0x1C == 0` in 184,356/184,356 | [Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md) · [Spec 279 Phase 2X](../../specs/279-decode-pm4-format/evidence/phase-2x-msur-finer-classes-2026-12-07.md) |

Common combinations: `0x03` = M2 doodad, `0x10` = interior WMO, `0x11` = interior WMO (+`MOGP 0x8000`), `0x12` = exterior WMO, `0x13` = exterior WMO (+`MOGP 0x8000`), `0x14` = WMO floor under liquid, `0x15` = WMO floor under liquid (+`MOGP 0x8000`). [Delta](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-31.md)

### 5.2 `MSLK._0x00` — connection-role flags

| Bit | Value | Meaning | Evidence |
|---|---|---|---|
| 0 | `0x01` | Fully shared edge, no portal; both edge vertices lie on target polygon | 669,956/669,956 = 1.0000 on-target and collinear; [Spec 279 Phase 2T](../../specs/279-decode-pm4-format/evidence/phase-2t-mslk-flag-bits-2026-12-07.md) |
| 1 | `0x02` | Partly shared edge with 2-yard vertical portal quad | 244,470/450,670 = 0.5425 collinear; [Spec 279 Phase 2T](../../specs/279-decode-pm4-format/evidence/phase-2t-mslk-flag-bits-2026-12-07.md) |
| 2 | `0x04` | Target edges not collinear | 145/54,696 = 0.0027 collinear; [Spec 279 Phase 2T](../../specs/279-decode-pm4-format/evidence/phase-2t-mslk-flag-bits-2026-12-07.md) |
| 3 | `0x08` | Target is higher | 84,860/88,465 = 0.9592 higher, mean +1.08 yd; [Spec 279 Phase 2T](../../specs/279-decode-pm4-format/evidence/phase-2t-mslk-flag-bits-2026-12-07.md) |
| 4 | `0x10` | Destructible building (`MDSF`): both polygons belong to a destructible building (9,458/9,458 on `00_00`) | [Delta](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-31.md) |

Bits 1 and 2 never co-occur. `0x0A` = bits 1+3 (stepped portal), `0x0C` = bits 2+3. [Upstream check](../../specs/279-decode-pm4-format/evidence/titi-upstream-check-2026-12-27c.md)

### 5.3 `MPRR` leaf type flags

| Value | Meaning | Count (Spec 304) |
|---|---|---|
| `0x03` | Walkable ground | 1,483,949 |
| `0x05` | Too steep | 1,016,226 |
| `0x09` | Liquid, deep enough to swim (> 1.5 yd) | 62,688 |
| `0x11` | Ground covered by object, ADT hole, or impassable chunk (`MCNK` flag `0x2`, working — `53_61`) | 655,672 |
| `0x19` | Deep liquid + WMO cover (WMO wins over M2) | 8,675 |
| `0x29` | Deep liquid + M2 cover | 20,663 |

Counts: [Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md); rules: [Delta](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-31.md). Leaf type values: `0x03` walkable, `0x05` too steep (`normal Z < 0.601815` in float32), `0x09` deep liquid (> 1.5 yd), `0x11` covered, `0x19` deep liquid + WMO cover, `0x29` deep liquid + M2 cover. `0xFFFF` at `0x04` is the non-liquid sentinel only when liquid bit `0x08` is clear; on liquid leaves `+0x04` is `i16` `trunc(4 * mean)` toward zero (`-1` = `-0.25 yd` is valid).

Leaf **shape** is adaptive: leaves are variable-size power-of-two squares in `{1,2,4,8,16,32}` on the 512×512 grid, with 256 roots (one per 32×32 MCNK-sized chunk) and depth `d` → side `32/2^d`. All four measured fixtures partition the grid exactly once. [Receipt: Spec 279 T022](../../specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md)

### 5.4 `MPRL` fields

Titi's field names are kept verbatim. [Upstream check](../../specs/279-decode-pm4-format/evidence/titi-upstream-check-2026-12-27c.md)

| Offset | Titi name | Type | Meaning | Evidence |
|---|---|---|---|---|
| `0x00` | `TileId` | u16 | Tile id `(fileY << 8) | fileX` | 265/265 verified; [Spec 304 anomaly sweep](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/pm4-anomaly-sweep.md) |
| `0x02` | — | i16 | `-1` | constant; [Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md) |
| `0x04` | `TouchedMsurIndex` | u16 | Touched `MSUR` polygon index | always `< len(MSUR)`; [Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md) |
| `0x06` | — | u16 | `0x8000` | constant; [Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md) |
| `0x08` | `Position` | f32[3] | Position `(MO-worldY, worldZ, MO-worldX)` | median error 0.202 yd, 80.8% within 1 yd; [Spec 304 Phase 4D](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase4d-mprr-adt-terrain-receipt.md) |
| `0x14` | `PolygonEdgeIndex` | i16 | Polygon edge ordinal; `-1` = interior | 88.10% vs 26.16% shuffled; [Spec 279 Phase 2E](../../specs/279-decode-pm4-format/evidence/phase-2e-mprl-0x14-2026-12-06.md) |
| `0x16` | `InteriorMarker` | u16 | `0x3FFF` iff `0x14 == -1`, else `0` | 2,406/2,406; [Spec 279 Phase 2E](../../specs/279-decode-pm4-format/evidence/phase-2e-mprl-0x14-2026-12-06.md) |

### 5.5 `MSHD` fields

| Offset | Meaning | Status |
|---|---|---|
| `0x00` (`s1`) | Placed `MODF`+`MDDF` drawn box width along stored axis 1, clipped to float32 tile border planes (capped at 534) | Verified; [Delta](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-31.md) |
| `0x04` (`height`) | Unclipped drawn box height span (`1` on empty tiles without placements) | Verified; [Delta](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-31.md) |
| `0x08` (`s0`) | Placed `MODF`+`MDDF` drawn box width along stored axis 0, clipped to float32 tile border planes (capped at 534) | Verified; [Delta](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-31.md) |
| `0x0C..0x1C` | Reserved, zero | Verified 502/502; [Spec 279 Phase 3](../../specs/279-decode-pm4-format/evidence/phase-3-mshd-2026-10-20.md) |

### 5.6 `MDOS` / destructible states

| Field | Meaning | Evidence |
|---|---|---|
| `MDOS.word0` | `MODF` uniqueId | 24/24 match `MDBI`, 0/24 `< MDBH.count`; [Spec 304 anomaly sweep](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/pm4-anomaly-sweep.md) |
| `MDOS.word1` | State: 0 intact, 1 damaged, 2 destroyed, 3 rebuilding | [Upstream check](../../specs/279-decode-pm4-format/evidence/titi-upstream-check-2026-12-27c.md) |
| `MDSF.word0` | `MSUR` index | 2,684/2,684 destructible `MSUR`; [Spec 279 Phase 3A](../../specs/279-decode-pm4-format/evidence/phase-3a-mdos-mdsf-association-2026-12-07.md) |
| `MDSF.word1` | `MDOS` index | 2,684/2,684 placement uniqueId; [Spec 279 Phase 3A](../../specs/279-decode-pm4-format/evidence/phase-3a-mdos-mdsf-association-2026-12-07.md) |

---

## 6. Corpus scale

| Metric | Value |
|---|---|
| PM4 files | 616 (502 structured, 114 zero-byte) |
| `MSUR` surfaces | 518,092 |
| `MSLK` links | 1,273,335 (15,773 cross-tile) |
| `MSCN` points | 1,342,410 |
| `MPRL` contacts | 178,588 |
| `MPRR` nodes | 4,287,660 (3,247,873 leaves) |
| `MSVT` vertices | 1,134,074 |
| `MSPV` vertices | 1,261,769 |
| `MSPI` indices | 2,418,205 |

---

## 7. Open mechanisms

Each row is a genuinely open field semantic or a supported-but-unsettled mechanism; local receipts are cited.

| Question | Status | Evidence / next test |
|---|---|---|
| `MSUR._0x10` exact plane-distance convention | Open | No probe finding recorded; compare rival plane formulas against raw polygon geometry with a wrong-formula control. |
| `MPRR` object-cover bits `0x10`/`0x20` and types `0x11`/`0x19`/`0x29` generation rules | Working | Leaf types are classification only (`0x19` 0.0049, `0x29` 0.0002, `0x20` 0 records; liquid height 0.0158); object-placement enrichment negative (frac=0.0342 vs shuffled 0.0473). [Spec 324 mprr-z](../../specs/324-pm4-slack-window-audit/evidence/mprr-z-2026-12-17.md) · [Spec 324 mprr-terrain-signal](../../specs/324-pm4-slack-window-audit/evidence/mprr-terrain-signal-2026-12-17.md) |
| `MSCN` centroid shifts (~32% of polygon points) | Partial | 68% exact area centroids within 0.02 yd; portal-centre reconstruction 447,759/824,318 = 0.5432. [Spec 279 Phase 2U](../../specs/279-decode-pm4-format/evidence/phase-2u-mspv-mspi-path-kinds-2026-12-07.md) |
| `MSLK` flag `0x04` and bit `0x10` mechanisms | Partial | `0x04` 145/54,696 = 0.0027 collinear; `0x10` mixed geometry, locality untested. [Spec 279 Phase 2T](../../specs/279-decode-pm4-format/evidence/phase-2t-mslk-flag-bits-2026-12-07.md) |
| Vertical extent of stretched `_0x1C == 0` surfaces | Open | Neither ground (median 42.10 yd) nor water (median 18.82 yd) explains vertex Z. [Spec 279 Phase 2V](../../specs/279-decode-pm4-format/evidence/phase-2v-stretched-surface-vertical-extent-2026-12-07.md) |
| Rotation for placement reconstruction | Open | One instance with a known `MODF` row; operator-owned if a client root is needed. |
| M2 placement/scale from PM4 walkable corridors | Supported as a placement/scale constraint signal | Covered-in-footprint recall `0.6191` vs `0.1035` shuffled-placement and `0.2956` shuffled-label; per-object identity (Q16) unchanged. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2f-m2-terrain-footprint-2026-12-06.md) |

### 7.1 Terrain reconstruction and cross-tile recovery (2026-12-08)

**MPRR is complete on the whole corpus.** All 616 files: 114 empty stubs (`blocks = 0`); all 502
with data partition the 512×512 grid exactly (0 gaps, 0 overlaps, square power-of-two leaves). Depth
varies: 288 reach 1×1 (depth 5), 127 depth 4, 11 depth 3, 76 flat depth 0. The leaf's `+0x06`/`+0x07`
word is constant zero across 4,287,660 blocks. [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/mprr-subdivision-depth-full-corpus-2026-12-08.md)

**MPRR leaf `+0x00`/`+0x02` is a validated in-bounds MPRL window.** 133,482 non-empty windows, 0
out-of-bounds, lengths 1–22; 3,114,391 count-0 windows are valid empty windows. `MPRL +0x16 ==
0x3FFF` is the interior sentinel on 48,887/178,588 records. [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/mprr-index-sentinel-probe-2026-12-08.md)

**No unexplained hidden bit band.** Every rare-but-non-zero bit in MPRR/MPRL/MSLK maps to a known
field's value range. [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/pm4-rare-bit-probe-2026-12-08.md)

**The MPRR liquid-leaf height is already grounded in Z.** The quarter-yard value at `+0x04` matches
the ADT's `MH2O` liquid surface within 0.25 yd on `53,359/54,065` comparisons (`98.7%`), median miss
`0.049` yd. `WL*` is not needed to ground it; the remaining use is the 26 tiles that have MPRR liquid
leaves but no `MH2O`. [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/mprr-liquid-height-2026-12-08.md)

**The minimap alone does not predict height.** A deterministic least-squares model on minimap
luminance, gradient, local variance and RGB reaches `r = 0.2017` and a mean error of `104.75` yd
against a mean-height baseline of `105.73` yd — a `0.97` yd improvement, i.e. nothing. [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/minimap-height-predictor-2026-12-08.md)

**Ghost tiles are rebuilt from their neighbours' shared edges.** The four neighbours' edge heights
are copied exactly onto the tile boundary and the interior is a weighted blend of the available
edges, so the tile is seamless. `WriteGhostTile` precedence: neighbour shared edge → tile's own
`MH2O` (`liquidZ − 0.5`) → `WL*` body (`wlZ − 0.5`) → portal IDW. 44 of 59 ghost tiles rebuild
(edge continuity mean \|dZ\| 0.61 yd, max 1.50 yd). [Receipt](../../specs/311-epic-donor-map-corpus-regeneration/evidence/ghost-lowres-terrain-source-2026-12-10.md) · [Receipt](../../specs/311-epic-donor-map-corpus-regeneration/evidence/ghost-portal-adt-2026-12-10.md)

**Cross-tile links recover absent tiles.** 1,114 of 15,773 cross-tile `MSLK` links point to 59 tiles
with no PM4 file. Each link's `MspiFirstIndex`/`MspiIndexCount` window selects `MSPI` indices into
`MSPV`; those vertices are the portal wall in the source tile. 44 of the 59 absent tiles have
recoverable portal geometry (571 polygons); 15 are anchor-only links. [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/ghost-portal-reconstruction-2026-12-08.md)

**The portal polygons are vertical walls, so their minimum Z is the ground contact.** Against the
WDL for the same tile: per-sample mean within 5 yd on 7/44, `r >= 0.5` on 11/44, but the tile-level
`|portalMin - wdlMin| <= 5 yd` on **13/44 (30%)**. On `35_40` the portal Z runs `34..423` while the
WDL runs `34..51` — the wall bottom is the ground, the top is the wall. On the other 31 tiles the
portal minimum is far from the WDL (up to 258 yd), so the portal points alone cannot decide the tile
Z. [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/ghost-portal-wdl-2026-12-08.md)

**MPRR steep correlates with the minimap's baked terrain shadow.** On 207 tiles,
`corr(steep, luminance) = -0.1104` mean against `+0.0001` shuffled and `-0.0125` wrong-tile; mean
luminance on steep cells `0.3997` vs `0.4924` non-steep (19% darker); `143/207` tiles darker;
`corr(steep, luminance gradient) = +0.2056`. Real but weak: a prior, not a reconstruction.
[Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/mprr-steep-shadow-correlation-2026-12-08.md)

**The WDL+MPRL fallback does not reproduce a real ADT.** Tile `0_0` is a Rosetta stone (its ADT
shipped in every client through ~2011). The real tile is `0..15.2` yd; the WDL tile is `-12..106`
yd; correlation is `0.0000` under every axis flip and transpose, and no WDL tile in the file
correlates above `|r| = 0.0003`. The MPRL points land in-bounds after the frame fix but still do not
correlate (`r = -0.0054`, `meanAbs = 12.975`). The fallback is not a usable terrain base.
[Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/museum-pm4-terrain-merge-2026-12-08.md)

**Merging PM4 terrain into a map must be per chunk and against the base.** The Museum's 2,364 ADTs
all carry complete terrain (605,184/605,184 chunks) and 4,075 MDDF + 3,405 MODF on 1,700 tiles; the
616 PM4 tiles carry zero objects. A whole-ADT overlay replaces real terrain for no gain. The correct
merge keeps every base-owned field (MTEX, MMDX/MMID, MWMO/MWID, MDDF/MODF, MCLY/MCAL, MCSH, MH2O,
holes, area ids) and replaces only MCVT/MCNR, with the MPRR relief bounded to ±1.5 yd. Result:
MTEX/MDDF/MODF/MCLY preserved 616/616, `|dZ|` mean 0.61 / max 1.50 yd, 1,704/1,748 Museum-only tiles
byte-identical. [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/museum-pm4-terrain-merge-2026-12-08.md)

---

## History

Older artifacts record a 4-byte `MPRR` run framing produced by splitting through leaf blocks at the `0xFFFF` liquid-height word. The current model is the 16-byte node layout in §5.3. [Receipt: Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md)

<!-- PM4-DOC-FACTS:BEGIN -->
## Measured facts (auto-generated by `pm4 research docs`)

| Chunk | Measured fact | Receipt |
|---|---|---|
| MVER | no probe finding recorded | n/a |
| MSHD | PASS — `files: 616 (nonzero 502, zero-byte 114, with MSHD 502)` | [../../specs/279-decode-pm4-format/evidence/phase-2g-mshd-rectangle-2026-12-06.md](../../specs/279-decode-pm4-format/evidence/phase-2g-mshd-rectangle-2026-12-06.md) |
| MSUR | PASS — `files: 616 (zero-byte 114, with MSUR 309, ADT tiles 263)`; `nonzero surfaces: 332032; distinct (file, raw) objects: 1638; placement rows: 64388` | [../../specs/279-decode-pm4-format/evidence/phase-2j-msur-placement-z-2026-12-06.md](../../specs/279-decode-pm4-format/evidence/phase-2j-msur-placement-z-2026-12-06.md) |
| MSVT | PASS — `files: 616 (nonzero 502, zero-byte 114, with MSHD 502)` | [../../specs/279-decode-pm4-format/evidence/phase-2g-mshd-rectangle-2026-12-06.md](../../specs/279-decode-pm4-format/evidence/phase-2g-mshd-rectangle-2026-12-06.md) |
| MSVI | PASS — `files: 502 (zero-byte 114, with geometry 309)`; 616 `.pm4` enumerated | [../../specs/279-decode-pm4-format/evidence/phase-2t-mslk-flag-bits-2026-12-07.md](../../specs/279-decode-pm4-format/evidence/phase-2t-mslk-flag-bits-2026-12-07.md) |
| MSLK | PASS — `files: 502 (zero-byte 114, with surfaces 309)`; 616 `.pm4` enumerated | [../../specs/279-decode-pm4-format/evidence/phase-2h-mslk-adjacency-component-2026-12-06.md](../../specs/279-decode-pm4-format/evidence/phase-2h-mslk-adjacency-component-2026-12-06.md) |
| MSPV | PASS — `files: 502 (zero-byte 114, with portal geometry 289)`; companion ADT census `1225` files, `342` zero-byte (no ADT bytes read) | [../../specs/279-decode-pm4-format/evidence/phase-2u-mspv-mspi-path-kinds-2026-12-07.md](../../specs/279-decode-pm4-format/evidence/phase-2u-mspv-mspi-path-kinds-2026-12-07.md) |
| MSPI | PASS — `files: 502 (zero-byte 114, with portal geometry 289)`; companion ADT census `1225` files, `342` zero-byte (no ADT bytes read) | [../../specs/279-decode-pm4-format/evidence/phase-2u-mspv-mspi-path-kinds-2026-12-07.md](../../specs/279-decode-pm4-format/evidence/phase-2u-mspv-mspi-path-kinds-2026-12-07.md) |
| MSCN | 177,525 / 178,588 (99.4%) inside | [../../specs/279-decode-pm4-format/evidence/phase-3-path-nodes-2026-10-20.md](../../specs/279-decode-pm4-format/evidence/phase-3-path-nodes-2026-10-20.md) |
| MPRR | Pass — Raw output "leaf size histogram" blocks for all four tiles; 6 distinct sizes in subdivided tiles, 1 in 13_28 | [../../specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md](../../specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md) |
| MPRL | Pass — Raw output "leaf size histogram" blocks for all four tiles; 6 distinct sizes in subdivided tiles, 1 in 13_28 | [../../specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md](../../specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md) |
| MDBH | PASS — `files: 616 (zero-byte 114, tiles with MDBH>0 1)`; `MDBH total: 10` | [../../specs/279-decode-pm4-format/evidence/phase-2z-mdbh-payloads-2026-12-07.md](../../specs/279-decode-pm4-format/evidence/phase-2z-mdbh-payloads-2026-12-07.md) |
| MDBI | PASS — `files: 616 (zero-byte 114, tiles with MDBH>0 1)`; `MDBH total: 10` | [../../specs/279-decode-pm4-format/evidence/phase-2z-mdbh-payloads-2026-12-07.md](../../specs/279-decode-pm4-format/evidence/phase-2z-mdbh-payloads-2026-12-07.md) |
| MDBF | PASS — `files: 616 (zero-byte 114, tiles with MDBH>0 1)`; `MDBH total: 10` | [../../specs/279-decode-pm4-format/evidence/phase-2z-mdbh-payloads-2026-12-07.md](../../specs/279-decode-pm4-format/evidence/phase-2z-mdbh-payloads-2026-12-07.md) |
| MDOS | PASS — `files: 616 (zero-byte 114, tiles with MDBH>0 1)`; `MDBH total: 10` | [../../specs/279-decode-pm4-format/evidence/phase-2z-mdbh-payloads-2026-12-07.md](../../specs/279-decode-pm4-format/evidence/phase-2z-mdbh-payloads-2026-12-07.md) |
| MDSF | PASS — `files: 502 (zero-byte 114, tiles with MDSF 1)`; `MDSF 2684, MDOS 526, MSUR 518092 (destructible 333736)` | [../../specs/279-decode-pm4-format/evidence/phase-3a-mdos-mdsf-association-2026-12-07.md](../../specs/279-decode-pm4-format/evidence/phase-3a-mdos-mdsf-association-2026-12-07.md) |
<!-- PM4-DOC-FACTS:END -->
