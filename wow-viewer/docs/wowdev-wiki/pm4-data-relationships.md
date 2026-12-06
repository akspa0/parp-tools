# PM4 / PD4 — Data Relationships and Build-Out

Companion to [`pm4-pd4-draft.md`](pm4-pd4-draft.md). Diagrams use Mermaid; all field semantics are from the Spec 304 Phase 0 corpus probes and operator-supplied PM4 research (2026-12-04/05).

---

## 1. Chunk relationship graph

```mermaid
flowchart TD
    MVER["MVER<br/>format version"]

    subgraph Header["Header / region"]
        MSHD["MSHD<br/>region rectangle<br/>a, b, c"]
    end

    subgraph Surfaces["Object navmesh"]
        MSUR["MSUR<br/>class-flagged polygons<br/>0x10 WMO / 0x02 outdoor<br/>0x04 under-liquid floor<br/>32 B each"]
        MSVI["MSVI<br/>u32 vertex indices"]
        MSVT["MSVT<br/>floor vertices<br/>(MO-X, MO-Y, Z)"]
        MSLK["MSLK<br/>adjacency links<br/>20 B PM4 / 24 B PD4"]
        MSPI["MSPI<br/>portal indices"]
        MSPV["MSPV<br/>portal quad vertices"]
        MSCN["MSCN<br/>path points<br/>centroids + portals"]
    end

    subgraph Terrain["Terrain layer"]
        MPRR["MPRR<br/>16 B adaptive quadtree<br/>variable 1x1..32x32 leaves"]
        MPRL["MPRL<br/>terrain contacts<br/>24 B each"]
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
    MSHD -.->|"region bucket"| MPRR

    MSUR -->|"0x14 window"| MSVI
    MSVI -->|"index"| MSVT
    MSUR -->|"0x18 + 0x02 window"| MSLK
    MSLK -->|"0x08 + 0x0B window"| MSPI
    MSPI -->|"index"| MSPV
    MSUR -->|"i < len(MSUR): centroid"| MSCN
    MSLK -->|"len(MSUR) + connectionId: portal"| MSCN

    MPRR -->|"leaf owns range"| MPRL
    MPRL -->|"0x04 = polygon index"| MSUR
    MSUR -->|"0x1C = placement Z (liquid surface Z on 0x04)"| ADT

    MDBH --> MDBI
    MDBI --> MDBF
    MDOS -->|"word0 = uniqueId"| MDBI
    MDSF -->|"MSUR index"| MSUR
    MDSF -->|"MDOS index"| MDOS
```

**Key relationships:**

| From | To | Mechanism | Verified |
|---|---|---|---|
| `MSUR` | `MSVI` | `0x14` first index, length `0x01` | 518,092 / 518,092 windows fit |
| `MSVI` | `MSVT` | u32 vertex index | 1,930,146 / 1,930,146 fit |
| `MSUR` | `MSLK` | `0x18` first index, length `0x02` | 1,273,335 links, 0 overruns |
| `MSLK` | `MSPI` | `0x08` i24 first, `0x0B` count | 598,882 windows |
| `MSPI` | `MSPV` | u32 vertex index | 2,418,205 / 2,418,205 fit |
| `MSUR` | `MSCN` | `MSCN[i]` = polygon centroid | 309/309 count identity |
| `MSLK` | `MSCN` | `MSCN[len(MSUR)+id]` = portal point | 68% exact centroids |
| `MPRR` | `MPRL` | leaf owns `[first, first+count)` | 178,588 / 178,588 exactly once |
| `MPRL` | `MSUR` | `0x04` = touched polygon index | 91.23% edge ordinal match |
| `MSUR` | ADT placement | `0x1C` = placement Z; on `0x04` under-liquid floors it is the liquid surface Z (`MODF.Z + MLIQ`) | 84.8% match in 9-tile neighbourhood; liquid Z verified on Stormwind canals / moonwell / ziggurat slime |
| `MSUR._0x00` | WMO group | `0x10` WMO (classes 16–21 key to a `MODF` row), `0x02` outdoor (18/19 exterior `MOGP 0x8`, 16/17 interior `0x2000`), `0xa1` tracks group flag `0x8000` (meaning unknown) | 99–100% outdoor, 96%/83% `0xa1` with bit vs 21%/0% without |
| `MSUR._0x00` | WMO liquid | `0x04` floor under a WMO's own liquid when the deepest triangle vertex is >~1.5 yd below the surface (limit 1.45–1.61 yd); kept even when steep; only the liquid's own group qualifies | 705 Stormwind triangles 1.61–9.72 yd; ziggurat steep triangles 1.87–3.59 yd on the wrong side |
| `MDSF` | `MSUR` / `MDOS` | direct indices | 2,684 / 2,684 fit |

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
        SLOPE{"triangle normal Z >= 0.6018?"}
        WATER{"over liquid<br/>depth >= ~2.7 yd?"}
        OBJECT{"object collision<br/>over ground?"}
    end

    subgraph Output["PM4 chunks"]
        MPRR_O["MPRR<br/>minimal quadtree<br/>of typed cells"]
        MSUR_O["MSUR<br/>merged convex polygons<br/>3-24 vertices"]
        MSLK_O["MSLK<br/>edge adjacency + portals"]
        MSCN_O["MSCN<br/>centroids + portal points"]
        MPRL_O["MPRL<br/>ground contact points"]
    end

    ADT_T --> SLOPE
    ADT_W --> WATER
    WMO --> OBJECT
    M2 --> OBJECT

    SLOPE -->|"no: steep 0x05"| MPRR_O
    SLOPE -->|"yes: walkable 0x03"| MPRR_O
    WATER -->|"yes: liquid 0x09"| MPRR_O
    OBJECT -->|"yes: object 0x10"| MPRR_O

    WMO -->|"walkable triangles"| MSUR_O
    M2 --> MSUR_O
    MODF -->|"Z -> 0x1C"| MSUR_O
    MSUR_O --> MSLK_O
    MSLK_O --> MSCN_O
    MSUR_O --> MSCN_O
    MSUR_O -->|"polygon meets terrain"| MPRL_O
    ADT_T -->|"contact heights"| MPRL_O
    MPRL_O --> MPRR_O
```

**Generation rules (external research, Verified/Working):**

1. **Object polygons** come from WMO collision triangles with normal Z ≥ 0.6, merged into convex polygons of up to 24 vertices. Vertices are the WMO's own, placed by `MODF` rotation + 180°.
2. **Plane** is the exact normal and `-dot(normal, v0)`.
2b. **Class bits (`MSUR._0x00`, operator research 2026-12-05):** `0x10` WMO surface (classes 16–21 key to a `MODF` row; class 3 = key 0 / M2 doodads), `0x02` outdoor (18/19 exterior `MOGP 0x8`, 16/17 interior `0x2000`), `0x04` floor under WMO liquid, `0xa1` tracks WMO group flag `0x8000` (meaning unknown). An up-facing WMO-group triangle under that group's own liquid becomes a `0x04` floor when its deepest vertex is >~1.5 yd below the surface (limit 1.45–1.61 yd), kept even when steep; otherwise it stays an ordinary walkable floor. Only the liquid's own group qualifies; WMOs with liquid <~1 yd deep get none. Links into water are ordinary (`0x01`/`0x02`/`0x0A` climbing out).
3. **Adjacency** is per edge: full share → flag bit 0; partial share → bit 1 with a 2-yard portal quad; stepped → bit 3; non-collinear → bit 2. Connection ids are shared by both directions.
4. **Path points** are polygon centroids (68% exact area centroids) followed by portal points in connection-id order.
5. **Terrain** is classified per 1.0417-yard cell: steep when an ADT triangle crossing it has normal Z < 0.6018 (53°); liquid from MH2O depth; object-covered from collision over ground. A minimal quadtree merges aligned squares of one type into variable-size leaves (1×1..32×32).
6. **Contacts** are points where object polygons meet terrain — edge crossings with a step margin and interior points where a polygon lies just under ground — attached to the owning terrain leaf.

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

    MISSING["1,114 links to tiles<br/>absent from corpus"]
    A_LINK -.->|"7.1%"| MISSING
```

`LinkId` packs `0xFFFF0000 | (tileY << 8) | tileX`. `RefIndex` is the target tile's `MSUR` index. Cross-tile links are structurally sound: 0 out-of-range target indices, 91% reciprocal. The only gap is 1,114 links to tiles with no PM4 on disk.

---

## 4. Query / consumption flow

```mermaid
flowchart TD
    Q["Path query at world (X, Y)"] --> CELL["Map to MPRR cell<br/>(X - first*533.33)/1.0417"]
    CELL --> LEAF["Find leaf containing cell"]
    LEAF --> TYPE{"Leaf type"}
    TYPE -->|"0x03 walkable"| OK["Walkable"]
    TYPE -->|"0x05 steep"| BLOCK["Blocked"]
    TYPE -->|"0x08 liquid"| LIQ["Liquid - depth check"]
    TYPE -->|"0x10 object"| OBJ["Object-covered"]

    LEAF --> MPRL["MPRL contacts in leaf range"]
    MPRL --> SURF["Touched MSUR polygon<br/>(MPRL.0x04)"]
    SURF --> EDGE["Edge ordinal<br/>(MPRL.0x14)"]
    SURF --> ADJ["MSLK adjacency window<br/>(MSUR.0x18 + 0x02)"]
    ADJ --> NEIGH["Neighbour polygon<br/>(MSLK.RefIndex)"]
    NEIGH --> PORTAL{"MSPI window?"}
    PORTAL -->|"yes"| WALL["Vertical portal quad<br/>blocked passage"]
    PORTAL -->|"no"| OPEN["Open passage"]
```

---

## 5. Flag and field tables

### 5.1 `MSUR._0x00` — class flags

| Bit | Value | Meaning | Evidence |
|---|---|---|---|
| 0 | `0x01` | Working / unexplained — tracks WMO group flag `0x8000` (96% class 17, 83% class 19) | External research |
| 1 | `0x02` | Outdoor — class 18/19 in exterior WMO groups 99–100% | External research |
| 2 | `0x04` | WMO liquid floor (bottom of a WMO's water/slime where an agent swims) — **not** "too steep"; steepness is an MPRR cell classification (53°, normal Z `< 0.6018`) | Spec 304 Phase 0; corrected 2026-12-05 (Titi research) |
| 4 | `0x10` | WMO surface — classes 16–21; class 3 (M2 doodads) has `_0x1C == 0` in 184,356/184,356 | Spec 304 Phase 0 |

Common combinations: `0x03` = M2 doodad, `0x10` = interior WMO floor, `0x11` = interior WMO, `0x12` = exterior WMO, `0x13` = exterior upper, `0x14` = unplaced WMO, `0x15` = unplaced WMO liquid floor.

### 5.2 `MSLK._0x00` — connection-role flags

| Bit | Value | Meaning | Evidence |
|---|---|---|---|
| 0 | `0x01` | Fully shared edge, no portal; both edge vertices lie on target polygon | 672,246 / 672,246 verified |
| 1 | `0x02` | Partly shared edge with 2-yard vertical portal quad; 97% collinear with edge | External research |
| 2 | `0x04` | Target edges not collinear (78% have no XY overlap) — mechanism open | External research |
| 3 | `0x08` | Target is higher (median +0.98 yd); reverse link lacks this bit | External research |
| 4 | `0x10` | Local WMO-only — 0 cross-tile links corpus-wide | Spec 304 Phase 0 |

Bits 1 and 2 never co-occur. `0x0A` = bits 1+3 (stepped portal), `0x0C` = bits 2+3.

### 5.3 `MPRR` leaf type flags

| Value | Meaning | Count (Spec 304) |
|---|---|---|
| `0x03` | Walkable ground | 1,483,949 |
| `0x05` | Too steep | 1,016,226 |
| `0x09` | Liquid, deep enough to swim | 62,688 |
| `0x11` | Ground covered by object | 655,672 |
| `0x19` | Liquid + object (open) | 8,675 |
| `0x29` | Liquid with object in it (open) | 20,663 |

Flag bits: `0x01` walkable, `0x02` steep, `0x08` liquid, `0x10` object-covered, `0x20` object-in-liquid. `0xFFFF` at `0x04` means non-liquid (height field sentinel).

Leaf **shape** is adaptive: leaves are variable-size power-of-two squares in `{1,2,4,8,16,32}` on the 512×512 grid, with 256 roots (one per 32×32 MCNK-sized chunk) and depth `d` → side `32/2^d`. All four measured fixtures partition the grid exactly once. Receipt: [`Spec 279 T022`](../../specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md).

### 5.4 `MPRL` fields

| Offset | Type | Meaning | Evidence |
|---|---|---|---|
| `0x00` | u16 | Tile id `(fileY << 8) | fileX` | 265/265 verified |
| `0x02` | i16 | `-1` | constant |
| `0x04` | u16 | Touched `MSUR` polygon index | always `< len(MSUR)` |
| `0x06` | u16 | `0x8000` | constant |
| `0x08` | f32[3] | Position `(MO-worldY, worldZ, MO-worldX)` | 89.38% inside cell terrain range |
| `0x14` | i16 | Polygon edge ordinal; `-1` = interior | 91.23% vs 17.07% shuffled |
| `0x16` | u16 | `0x3FFF` iff `0x14 == -1`, else `0` | 48,887/48,887 |

### 5.5 `MSHD` fields

| Offset | Meaning | Status |
|---|---|---|
| `0x00` | Multi-tile rectangle overlap (clamped at 534) | Working — shared across tile groups |
| `0x04` | `1` = empty stub tile; otherwise scene-region bucket | Verified for `1`; bucket meaning Working |
| `0x08` | Multi-tile rectangle overlap (clamped at 534) | Working |
| `0x0C..0x1C` | Reserved, zero | Verified 502/502 |

### 5.6 `MDOS` / destructible states

| Field | Meaning | Evidence |
|---|---|---|
| `MDOS.word0` | `MODF` uniqueId (NOT an MDBH index) | 24/24 match `MDBI`, 0/24 `< MDBH.count` |
| `MDOS.word1` | State: 0 intact, 1 damaged, 2 destroyed, 3 rebuilding | External research |
| `MDSF.word0` | `MSUR` index | 2,684/2,684 fit |
| `MDSF.word1` | `MDOS` index | 2,684/2,684 fit |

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

- `MSUR._0x10` exact plane-distance convention.
- `MSCN` centroid shifts (~32% of polygon points have small near-constant xy offsets).
- `MPRR` types `0x19` / `0x29` (partly unexplained). The former "0.6% extra-steep cells near cliffs" were resolved by the per-quadrant 53° rule ([`pm4-pd4-draft.md` §3.6](pm4-pd4-draft.md)).
- `MSHD` rectangle semantics.
- `MSLK` flag `0x04` and bit `0x10` mechanisms.
- MPRL edge-point sampling rule (irregular, median 0.92 yd spacing).
- Rotation for placement reconstruction.
- Operator idea: overlay `WL*` from donor maps to regenerate missing development-map water.
