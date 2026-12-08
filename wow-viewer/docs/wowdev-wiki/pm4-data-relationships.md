# PM4 / PD4 — Data Relationships and Build-Out

## What our probes established (2026-12-05/06/07)

Read this first. Every item below has a local §9.2 receipt.

- **MPRR leaves are adaptive, and small leaves are enriched on steep donor normals.** Power-of-two square leaves in `{1,2,4,8,16,32}` under 256 roots partition the 512×512 grid exactly once in four fixtures. On `14_50`, small leaves have steep-normal fraction `0.1325` vs `0.0023` for large leaves (ratio `57.98`); shuffled control `−0.0001`. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md)
- **`MPRL.PolygonEdgeIndex` is a polygon edge ordinal.** `4,153/4,714` (`88.10%`) nearest-edge matches against `26.16%` shuffled on one denominator; `InteriorMarker == 0x3FFF` on `2,406/2,406` interior points; permuted order leaves the rate unchanged. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2e-mprl-0x14-2026-12-06.md)
- **M2/MODF footprints align with PM4 object-covered cells after the MPRR axis convention is applied.** On 10 real tiles, covered-in-footprint recall `0.6191` vs `0.1035` shuffled-placement and `0.2956` shuffled-label; walkable-in-footprint `0.1942` vs `0.2220` shuffled. Placement/scale constraint signal only; Q16 unchanged. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2f-m2-terrain-footprint-2026-12-06.md)
- **Coverage is not complete.** 37 questions: 3 Resolved, 2 Refuted, 17 Partial, 12 Open, 3 operator-blocked; SC-005 full comprehension withheld. [Receipt](../../specs/279-decode-pm4-format/evidence/coverage-gap-register-2026-12-06.md)
- **The 2026-12-07 upstream adds a two-stage generation reconstruction.** Titi's new `How the generator was built` section states stage 1 merges/cuts walkable WMO triangles **once per model in model coordinates** (shared by every placement), then stage 2 fans from vertex 0, places in float32, cuts under other objects, clips to tile and merges. A local read-only probe reconstructed stage-1 rings from real WMO source (251/251 corpus models resolved through MPQ archives) and compared them to PM4 model-space rings: near-match `4,288/435,806 = 0.0098` vs unmerged baseline `1,862/435,806 = 0.0043` and shuffled `0`; positive-self `1.0000` after excluding 70,184 degenerate rings. The claim is **not established** — the rate is ~2.3× baseline but far below 0.5. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2n-stage1-performance-2026-12-07.md)
- **This client stores WMO chunk tags byte-reversed.** The 3.3.5 WMOs in `H:\CLIENTS\WoW335` carry `REVM`/`PGOM`/`YPOM`/`IVOM`/`TVOM` (reversed `MVER`/`MOGP`/`MOPY`/`MOVI`/`MOVT`) in both loose and MPQ-packed files; a reader that only accepts the forward tags sees zero groups. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2m-stage1-mpq-coverage-2026-12-07.md)
- **`MSLK.Subtype` is a zero-based source polygon edge ordinal; `GroupObjectId` is not a direct point index (`T021`).** Across `502` files (`1,273,335` window links), `source-zero-based` separates strongly (`OtherBnd = 674,013`, `AuxEdge = 143,325`, `AuxPlane = 536,142` vs `source-shift-1-control` `137`/`71`/`3,120`), while all 12 `GroupObjectId` point-index candidates stay ≤ `0.2%` or lose to `source-MSCN-hashed-control` (`source-MSCN` `Both = 1` vs `209`; `source-MPRL-raw` `0`). [Drive report](../../specs/279-decode-pm4-format/evidence/research-drive-T021-2026-12-07.md)
- **MPRR small-leaf steepness correlation generalizes whole-map (`280` companion ADTs), and the `MVER`/`MCNR` conflict is resolved (`2D residuals`).** Across `502` MPRR tiles (`280` with companion root ADTs; `33_38`/`42_49` absent), `201/207` subdivided steep tiles have `small > large` (`187` at `≥ 2×`), corpus small-leaf steep rate `0.2571` vs large-leaf `0.0251` (`10.24×` enrichment; `14_50` reproduces `57.98×`; all 6 controls pass). Across all `280/280` ADTs (`3,512,320` samples), `MVER` chunk size at `+4` is `4` while `MVER` version payload at `+8` is `18`, and `MCVT` normal Z matches `MCNR` byte `+2` (`MAE = 0.0152` vs `0.8663`/`0.8660`). [Drive report](../../specs/279-decode-pm4-format/evidence/research-drive-2D_residuals-2026-12-07.md)
- **MPRR is complete, and the terrain signals are now measured.** All 616 files: 114 empty stubs, 502 exact 512×512 partitions, depth 0–5; leaf `+0x00`/`+0x02` is a validated in-bounds MPRL window; no unexplained hidden bit band. MPRR steep correlates with the minimap's baked shadow (`r = -0.1104` vs controls ~0; steep 19% darker). Cross-tile links recover 59 absent tiles, 44 with portal geometry; the portal minimum Z matches the WDL minimum within 5 yd on 13/44. The WDL+MPRL fallback does not reproduce a real ADT (`r ≈ 0` on the `0_0` Rosetta tile), so a merge must be per chunk against the base. See §7.1. [Receipts](../../specs/306-pm4-mprr-signal-completeness/evidence/museum-pm4-terrain-merge-2026-12-08.md)

---

Companion to [`pm4-pd4-draft.md`](pm4-pd4-draft.md). Diagrams use Mermaid. Field semantics are cited to local §9.2 receipts or to the current upstream [Titi PM4 reference](https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md) (fetched and diffed 2026-12-06; [check record](../../specs/279-decode-pm4-format/evidence/titi-upstream-check-2026-12-06.md)). `[Titi Verified]` marks a claim carrying that label upstream; `[Titi Working]` marks a supported but unproven interpretation.

---

## 1. Chunk relationship graph

```mermaid
flowchart TD
    MVER["MVER<br/>format version"]

    subgraph Header["Header words"]
        MSHD["MSHD<br/>a, b, c<br/>meaning open"]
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

| From | To | Mechanism | Evidence |
|---|---|---|---|
| `MSUR` | `MSVI` | `0x14` first index, length `0x01` | 518,092 / 518,092 windows fit; [Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md) |
| `MSVI` | `MSVT` | u32 vertex index | 1,930,146 / 1,930,146 fit; [Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md) |
| `MSUR` | `MSLK` | `0x18` first index, length `0x02` | 1,273,335 links, 0 overruns; [Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md) |
| `MSLK` | `MSPI` | `0x08` i24 first, `0x0B` count | 598,882 windows; [Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md) |
| `MSPI` | `MSPV` | u32 vertex index | 2,418,205 / 2,418,205 fit; [Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md) |
| `MSUR` | `MSCN` | `MSCN[i]` = polygon point | 309/309 count identity; [Titi Verified] |
| `MSLK` | `MSCN` | `MSCN[len(MSUR)+id]` = portal point | [Titi Verified]; local portal-centre reconstruction 54.32% within 0.01 yd ([Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md)) |
| `MPRR` | `MPRL` | leaf owns `[first, first+count)` | 178,588 / 178,588 exactly once; [Titi Verified] |
| `MPRL` | `MSUR` | `TouchedMsurIndex` = touched polygon index | `PolygonEdgeIndex` nearest-edge match 88.10% vs 26.16% shuffled; [Spec 279 Phase 2E](../../specs/279-decode-pm4-format/evidence/phase-2e-mprl-0x14-2026-12-06.md) |
| `MSUR` | ADT placement | `0x1C` = placement Z; on `0x04` under-liquid floors it is the liquid surface Z (`MODF.Z + MLIQ`) | 84.8% match in 9-tile neighbourhood; [Spec 304 anomaly sweep](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/pm4-anomaly-sweep.md) |
| `MSUR._0x00` | WMO group | `0x10` WMO (classes 16–21 key to a `MODF` row), `0x02` outdoor (18/19 exterior `MOGP 0x8`, 16/17 interior `0x2000`), `0x01` tracks group flag `0x8000` (meaning open) | 99–100% outdoor, 96%/83% `0x01` with bit vs 21%/0% without; [Titi Verified for `0x10`/`0x02`, Working for `0x01`] |
| `MSUR._0x00` | WMO liquid | `0x04` floor under a WMO's own liquid; the exact depth limit is open | 705 Stormwind triangles 1.61–9.72 yd; ziggurat steep triangles 1.87–3.59 yd; [Titi Working] |
| `MDSF` | `MSUR` / `MDOS` | direct indices | 2,684 / 2,684 fit; [Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md) |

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
        SLOPE{"2x2 square: either triangle normal Z < 0.6018?"}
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

**Generation rules (Titi Verified where labelled; Working otherwise):**

1. **Object polygons** come from WMO collision triangles with normal Z ≥ 0.6, merged into convex polygons of up to 10 vertices. Vertices are the WMO's own, placed by `MODF` rotation + 180°. [Titi Verified]
2. **Plane** is the exact normal and `-dot(normal, v0)`. [Receipt: Spec 279 Q04](../../specs/279-decode-pm4-format/evidence/coverage-gap-register-2026-12-06.md)
2b. **Class bits (`MSUR._0x00`):** `0x10` WMO surface (classes 16–21 key to a `MODF` row; class 3 = key 0 / M2 doodads), `0x02` outdoor (18/19 exterior `MOGP 0x8`, 16/17 interior `0x2000`), `0x04` floor under WMO liquid, `0x01` tracks WMO group flag `0x8000` (meaning open). An up-facing WMO-group triangle under that group's own liquid can become a `0x04` floor; the exact depth limit is open. Links into water are ordinary (`0x01`/`0x02`/`0x0A` climbing out). [Titi Verified for `0x10`/`0x02`/`0x04`; Working for `0x01` and the depth limit]
3. **Adjacency** is per edge: full share → flag bit 0; partial share → bit 1 with a 2-yard portal quad; stepped → bit 3; non-collinear → bit 2. Connection ids are shared by both directions. [Titi Verified]
4. **Path points** are polygon points (68% exact area centroids) followed by portal points in connection-id order. [Titi Verified]
5. **Terrain** is classified per 1.0417-yard cell: a 2×2-cell square is too steep when either of its two ADT triangles has normal Z < `cos 53° = 0.6018`; liquid from MH2O depth; covered by object from collision over ground. A minimal quadtree merges aligned squares of one type into variable-size leaves (1×1..32×32). [Titi Verified for the steep rule and quadtree; Working for object cover]
6. **Contacts** are points where object polygons meet terrain — edge crossings with a step margin and interior points where a polygon lies just under ground — attached to the owning terrain leaf. [Titi Verified]

**Two-stage reconstruction (Titi Working, 2026-12-07).** The 2026-12-07 upstream describes one directed merge and one cut run in two stages. Stage 1 is **per model, in model coordinates, WMOs only**: merge the kept walkable triangles per group, cut the merged polygons under the WMO's own merged floors, merge the pieces. Stage 2 is **per placement, in float32 world coordinates, every object**: cut the triangle list under its own merged floors (M2s) and other objects' merged floors, clip to tile, merge. This explains why WMO polygons look merged twice with a fan between, why M2s show no fan, and why some 3.3.5 quads split along the other diagonal. A local probe reconstructed stage-1 rings from real WMO source and compared them to PM4 model-space rings; the near-match rate was `0.0098` vs a `0.0043` unmerged baseline, so the two-stage claim is **not established** by that test. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2n-stage1-performance-2026-12-07.md)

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
    TYPE -->|"0x08 liquid"| LIQ["Liquid - depth check"]
    TYPE -->|"0x10 object"| OBJ["Object-covered"]

    LEAF --> MPRL["MPRL contacts in leaf range"]
    MPRL --> SURF["Touched MSUR polygon<br/>(MPRL.0x04)"]
    SURF --> EDGE["Edge ordinal<br/>(MPRL.0x14)"]
    SURF --> ADJ["MSLK adjacency window<br/>(MSUR.0x18 + 0x02)"]
    ADJ --> NEIGH["Neighbour polygon<br/>(MSLK.RefIndex)"]
    NEIGH --> PORTAL{"MSPI window?"}
    PORTAL -->|"yes"| WALL["Vertical portal quad<br/>usable crossing"]
    PORTAL -->|"no"| OPEN["Open passage"]
```

---

## 5. Flag and field tables

### 5.1 `MSUR._0x00` — class flags

| Bit | Value | Meaning | Evidence |
|---|---|---|---|
| 0 | `0x01` | Working / unexplained — tracks WMO group flag `0x8000` (96% class 17, 83% class 19) | External research |
| 1 | `0x02` | Outdoor — class 18/19 in exterior WMO groups 99–100% | External research |
| 2 | `0x04` | Floor under WMO liquid (bottom of a WMO's water/slime where an agent swims). Steepness is an MPRR leaf classification (53°, normal Z `< 0.6018`) | [Titi Verified] |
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
| `0x11` | Ground covered by object (Working) | 655,672 |
| `0x19` | Liquid under an object floor (Working) | 8,675 |
| `0x29` | Liquid with an object in it (Working) | 20,663 |

Flag bits: `0x01` walkable, `0x02` too steep, `0x08` liquid, `0x10` covered by object, `0x20` object-in-liquid (Working). `0xFFFF` at `0x04` means non-liquid (height field sentinel). [Titi Verified for `0x01`/`0x02`/`0x08`; Working for `0x10`/`0x20`]

Leaf **shape** is adaptive: leaves are variable-size power-of-two squares in `{1,2,4,8,16,32}` on the 512×512 grid, with 256 roots (one per 32×32 MCNK-sized chunk) and depth `d` → side `32/2^d`. All four measured fixtures partition the grid exactly once. [Receipt: Spec 279 T022](../../specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md)

### 5.4 `MPRL` fields

Titi's field names are kept verbatim. [Titi Verified]

| Offset | Titi name | Type | Meaning | Evidence |
|---|---|---|---|---|
| `0x00` | `TileId` | u16 | Tile id `(fileY << 8) | fileX` | 265/265 verified |
| `0x02` | — | i16 | `-1` | constant |
| `0x04` | `TouchedMsurIndex` | u16 | Touched `MSUR` polygon index | always `< len(MSUR)` |
| `0x06` | — | u16 | `0x8000` | constant |
| `0x08` | `Position` | f32[3] | Position `(MO-worldY, worldZ, MO-worldX)` | 89.38% inside cell terrain range |
| `0x14` | `PolygonEdgeIndex` | i16 | Polygon edge ordinal; `-1` = interior | 88.10% vs 26.16% shuffled; [Spec 279 Phase 2E](../../specs/279-decode-pm4-format/evidence/phase-2e-mprl-0x14-2026-12-06.md) |
| `0x16` | `InteriorMarker` | u16 | `0x3FFF` iff `0x14 == -1`, else `0` | 2,406/2,406; [Spec 279 Phase 2E](../../specs/279-decode-pm4-format/evidence/phase-2e-mprl-0x14-2026-12-06.md) |

### 5.5 `MSHD` fields

| Offset | Meaning | Status |
|---|---|---|
| `0x00` | Clamped at 534; shared across tile groups | Open — meaning unknown |
| `0x04` | `1` = empty stub tile | Verified for `1`; other values open |
| `0x08` | Clamped at 534; shared across tile groups | Open — meaning unknown |
| `0x0C..0x1C` | Reserved, zero | Verified 502/502 |

### 5.6 `MDOS` / destructible states

| Field | Meaning | Evidence |
|---|---|---|
| `MDOS.word0` | `MODF` uniqueId | 24/24 match `MDBI`, 0/24 `< MDBH.count`; [Spec 304 anomaly sweep](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/pm4-anomaly-sweep.md) |
| `MDOS.word1` | State: 0 intact, 1 damaged, 2 destroyed, 3 rebuilding | [Titi Verified] |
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

Each row is unverified by a local receipt or a Titi Verified label; the next test is stated.

| Question | Status | Next test |
|---|---|---|
| `MSHD` `a/b/c` semantics | Open | Regress `a`/`c` on shared multi-tile rectangle overlap and check `b` constant per tile group, with shuffled-group control. [Register](../../specs/279-decode-pm4-format/evidence/coverage-gap-register-2026-12-06.md) |
| `MPRR` object-cover bits `0x10`/`0x20` and types `0x11`/`0x19`/`0x29` | Working | Score the band + inside collision rule on tiles with companion ADTs and authored placements, with wrong-object and shuffled-label controls. [Register](../../specs/279-decode-pm4-format/evidence/coverage-gap-register-2026-12-06.md) |
| `MSUR._0x10` exact plane-distance convention | Open | Compare rival plane formulas against raw polygon geometry with a wrong-formula control. |
| `MSCN` centroid shifts (~32% of polygon points) | Partial | Area-centroid arm plus addressed-target contact test with shuffled-point control. |
| `MSLK` flag `0x04` and bit `0x10` mechanisms | Partial | Re-derive from endpoint-on-target rate, collinearity and height delta with shuffled-flag controls. |
| `MSLK._0x0c` upper half | Constant `0xFFFF` marker supported; semantic role open | Group comparison and contingency complete (zero spread, zero chi-square, zero control deltas); what the marker denotes remains unestablished. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2y-mslk-upper-half-2026-12-07.md) |
| MPRL edge-point sampling rule | Open | Test candidate rules on the same denominator with shuffled-edge controls. |
| Rotation for placement reconstruction | Open | One instance with a known `MODF` row; operator-owned if a client root is needed. |
| M2 placement/scale from PM4 walkable corridors | Supported as a placement/scale constraint signal | Covered-in-footprint recall `0.6191` vs `0.1035` shuffled-placement and `0.2956` shuffled-label; per-object identity (Q16) unchanged. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2f-m2-terrain-footprint-2026-12-06.md) |
| Two-stage generation: is stage 1 shared per model in model coordinates? | Partial — near-match `0.0098` vs `0.0043` baseline, positive-self `1.0000` | Isolate the ~1% match with a controlled fixture (single placement, no cutters) to separate the model-coordinate transform, the cut approximation and stage-2 alteration. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2n-stage1-performance-2026-12-07.md) |
| Overlay `WL*` from donor maps to regenerate missing development-map water | Operator idea | Operator-supplied donor set; no local receipt. |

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
edges, so the tile is seamless. Fallbacks: the tile's own `MH2O` liquid surface (terrain within
~2.7 yd of liquid), then a `WL*` body, then the portal IDW. 44 of 59 ghost tiles rebuild.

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
