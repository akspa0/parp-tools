# PM4 / PD4 — Format Reference

**Status:** current reference, reconciled 2026-12-05; updated 2026-12-06 with the Spec 279 T022 adaptive-leaf finding. Baseline articles: [PM4](https://wowdev.wiki/PM4) · [PD4](https://wowdev.wiki/PD4). For Mermaid diagrams of chunk relationships, build-out, cross-tile topology, and query flow — plus consolidated flag tables — see [`pm4-data-relationships.md`](pm4-data-relationships.md).

**Sources:** local corpus measurements (`616` PM4 files, `502` structured, `309` with geometry; `2` PD4 v48 files), [Spec 304 Phase 0 receipt](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md), [anomaly sweep](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/pm4-anomaly-sweep.md), and operator-supplied external PM4 research (Titi, 2026-12-04). Claims are attributed to these sources, not to `wowdev.wiki` or unnamed groups.

The images attributed to Titi show decoded PM4 data in Titi's own renderer. Their controls, colours, and tile readouts describe that implementation.

**Confidence:** **Verified** = corpus-wide measurement with control; **Working** = supported interpretation, not native proof; **Open** = observed, unexplained.

---

## 1. Scope

PM4 and PD4 are **server-side navigation data** produced by Blizzard's toolchain. They never shipped to players and are not read by the game client. They contain no renderable geometry: they describe walkable surfaces, their connections, terrain classification, and ground contacts.

| | PM4 | PD4 |
|---|---|---|
| unit | one ADT tile | one WMO |
| `MVER` | `12304` (`0x3010`) | `48` (`0x0030`) |
| coordinates | distance-from-origin, tile-independent | object-local, centred near origin |
| chunks | `MVER MPRL MPRR MDBH [MDBI MDBF]* MSHD MSPV MSPI MSCN MSLK MSVT MSVI MSUR MDOS MDSF` | `MVER MCRC MSPV MSPI MSCN MSLK MSVI MSVT MSUR` |

`MVER` is a **format version**, not a build stamp: PD4 carries `48`, which is not a WoW build number. The PM4 high byte `0x30` is undecoded.

PD4 differs structurally from PM4: `MSLK` is **24 bytes/entry** (vs 20), `MSVT` is object-local with `(y, x, z)` swap and no `MapOrigin` subtraction, `MSHD` is absent, and `MCRC` is present (`0` in the v48 sample).

---

## 2. Coordinates

`MapOrigin = 17066.66666` (32 × 533.33333).

| stream | stored frame | renderer transform |
|---|---|---|
| `MSVT`, `MSPV`, `MSCN` | `(MO - worldX, MO - worldY, worldZ)` | `renderer = (MO - raw.X, MO - raw.Y, raw.Z)` |
| `MPRL` | `(MO - worldY, worldZ, MO - worldX)` | `renderer = (MO - p.Z, MO - p.X, p.Y)` |
| PD4 `MSVT` | object-local `(y, x, z)` | render around origin; do **not** subtract `MapOrigin` |

`MPRR` cell coordinates are tile-relative:

```text
cellX = (MPRL.X - firstTileIndex * 533.33333) / 1.0416667
cellY = (MPRL.Z - secondTileIndex * 533.33333) / 1.0416667
```

Verified on tile `14_50`: `X=7759.9 → cell 281.5`, `Z=27093.2 → cell 409.5`, matching the owning leaf's rectangle `(281,409)`. MPRL points fall within 3 cells of their leaf for **98.37%** of records and within 8 cells for **100%**.

Apply `/36.0` to Z only when the source is in internal inches; this corpus is in yards.

---

## 3. Chunk field reference

### 3.1 `MSUR` — walkable surfaces (32 bytes)

| offset | type | meaning |
|---|---|---|
| `0x00` | u8 | **class flags**: `0x10` WMO, `0x02` outdoor, `0x04` **WMO liquid floor** (bottom of a WMO's water/slime where you swim — NOT "too steep"), `0x01` working. Classes `16..21` are WMO surfaces; class `3` is M2 doodads (100% `_0x1C == 0`); classes `0x14`/`0x15` (20/21) are unplaced WMO / WMO liquid floors. Not at `+0x08` (that is `normal.y`). |
| `0x01` | u8 | vertex count, **3–24** |
| `0x02` | u8 | count of this surface's `MSLK` entries |
| `0x03` | u8 | padding, always `0` |
| `0x04` | f32[3] | unit plane normal |
| `0x10` | f32 | signed plane distance `-dot(normal, v0)` in raw `MSVT` space (99.998% exact) |
| `0x14` | u32 | first index into `MSVI`, window length `0x01` |
| `0x18` | u32 | first index into `MSLK`, window length `0x02` |
| `0x1C` | f32 | **Z of the producing ADT placement** for ordinary floors; `0.0f` = unattributed/doodad bucket. On `0x04` WMO liquid floors it is instead the **liquid surface height** (placement height + WMO liquid height). |

A surface is a polygon fan over `MSVI[0x14 .. +0x01)` → `MSVT`. Faces = Σ(count − 2). The earlier reading of class `20` as "too steep" is **refuted** (operator-supplied Titi research, 2026-12-05): class `20`/`21` floors are unplaced WMO liquid floors, and steepness is a **MPRR cell** classification (53°, normal Z `< 0.6018`), not an MSUR class.

**WMO liquid-floor height arithmetic (Titi's research and inline renderer output, shared by the operator on 2026-12-05).** On floors with bit `0x04`, `MSUR._0x1C` stores the liquid surface height, verified against the client's WMO liquid data (MLIQ) to the last digit:

| Floor | Liquid in WMO | Sum | Value stored in floors |
|---|---|---|---|
| Stormwind canals (class 21, `14_37`–`16_37`) | canal water at `−6.483` | `101.957 − 6.483` | `95.474` |
| Moonwell (class 21, `14_37`) | 5×5-tile water group (21 yd) at `−7.636` | `101.957 − 7.636` | `94.321` |
| Class 20, five times | Undead Ziggurat slime pool at `+4.709` | each ziggurat's height `+ 4.709` | all five values |

Titi's renderer shows these floors with its `Unplaced WMOs` toggle and marks class `0x14`/`0x15` violet to indicate that the ADT places no WMO there. The `0x04` bit identifies a liquid floor.

**Precise `MSUR._0x00` class-bit semantics (operator-supplied research, 2026-12-05, inline screenshot; no repository path provided).** Class bits use the same bit set as MPRR leaf types:

| Bit | Meaning | Evidence |
|---|---|---|
| `0x10` | WMO surface | Every class `16..21` key matches a `MODF` row. Class `3` is key `0` (M2 doodads, including whole-tile doodad navmeshes such as `42_49`'s Tauren camp). |
| `0x02` | Outdoor | 99–100% verified by placing surfaces into WMO groups: class `18`/`19` lie in exterior groups (`MOGP` flag `0x8`); class `16`/`17` lie in interior groups (`0x2000`) 90–100%. |
| `0x04` | Floor under WMO liquid (bottom of a WMO's water/slime where an agent swims) | See the triangle rule below. `_0x1C` is the liquid surface height, not the `MODF` height. |
| `0xa1` | Working; tracks WMO group flag `0x8000` | 96% (class `17`) and 83% (class `19`) with the bit, against 21% and 0% without it. Terrain cells and M2 surfaces always carry it. Meaning unknown. |

**`0x04` triangle rule (verified per triangle, tracing each PM4 polygon to the WMO triangles whose vertices it uses).** An up-facing triangle of a WMO group, under that group's own liquid, becomes a `0x04` floor when its **deepest vertex is more than about 1.5 yd under the surface**; it is then kept even when steep. Otherwise it becomes an ordinary floor and the walkable bit applies. Stormwind (moonwell and canals): 705 `0x04` triangles at 1.61–9.72 yd, 97 with normal 1.61 and 1.45; step triangles 158 and 72 kept under 150. The limit lies between 1.45 and 1.61 yd. Steep triangles on the wrong side: ziggurat 150 at 1.87–3.59 yd. In Titi's renderer, the moonwell's gently sloped rim under <1.5 yd of water stays an ordinary shallow floor, while the rim next to a steep drop reaches deeper and turns violet. In the canals, steps along the slope show ordinary shallow floors until the ramp down to the canal bottom (9.6 yd), which is violet. The canal and moonwell exit stay ordinary. Only the liquid's own group qualifies — floors of other groups under the canals (rooms and tunnels 16–25 yd down) stay ordinary. WMOs whose liquid is nowhere deeper than about 1 yd get no such floors (`ND_WinterLauren_BigWall` 1.03 yd, `ND_NerubianEntrance01` 1.00 and 0.59, `NightElfSmallHouse` 0.44), whatever the liquid type. Links: floors under liquid join the rest of the mesh with ordinary links (flags `0x01`, `0x02`, and `0x0A` climbing out, target 2.9 yd higher on average); there is no special link for entering the water. Stormwind has no `MODF` row in this corpus; `Stormwind.wmo`'s placement puts its vertices exactly on the floors (13,118 of 15,295 polygons on `15_37`).

`_0x1C` is an IEEE-754 float, not a packed key. It matches `MODF`/`MDDF` `Position.Z` bit-exactly (93.58% on the paired corpus, 2.10% rotated control; 84.8% across the tile + 8 neighbours in the anomaly sweep). Equal-Z objects collide on this field, so viewer object identity uses composite `(TileX, TileY, ComponentId)`.

### 3.2 `MSLK` — surface adjacency (20 bytes PM4 / 24 bytes PD4)

**Terminology correction (Titi's research and inline renderer output, shared by the operator on 2026-12-05).** The red quads in Titi's renderer are **MSLK portals** (`MSPV`/`MSPI` geometry), which mark crossings between neighbouring floor polygons. The earlier viewer documentation called these quads "walls". A portal sits on the shared part of an edge between two polygons, rising `2.0` yd from the floor (about character height). Portals exist where two polygons share a full edge at the same height (`MSLK` flag `1`, about `53%` of links); flag `2` marks a partly shared edge where the quad marks the usable span; flag `+8` marks a step up (target about `1` yd higher); flag `4` marks a non-collinear target edge; bit `0x10` means only between WMO surfaces (meaning unknown). Stairs are full of portals because each tread is its own polygon and its edges rarely line up with the floor. The viewer's `WallTriangles`/`WallLines` naming and `Pm4ColorWall` palette are retained for compatibility; adopting Titi's portal terminology is a separate, unapproved scope change.

| offset | type | meaning |
|---|---|---|
| `0x00` | u8 | connection-role flags (below) |
| `0x01` | u8 | zero-based source-polygon edge ordinal |
| `0x02` | u16 | `0` |
| `0x04` | u32 | **dense connection id**; `MSCN[len(MSUR) + id]` is its portal point |
| `0x08` | i24 | first `MSPI` index; `-1` = no portal |
| `0x0B` | u8 | `MSPI` count (usually 4) |
| `0x0C` | u32 | target tile `0xFFFF0000 | (tileY << 8) | tileX` |
| `0x10` | u16 | target `MSUR` index in that tile |
| `0x12` | u16 | `0x8000` |

Each `MSUR` owns the contiguous run `MSLK[0x18 .. +0x02)`. `RefIndex` names a neighbouring surface. Same-tile reciprocity is 98.76%; cross-tile reciprocity is 91.0% (`14,356 / 15,773`). `1,114` cross-tile links target a tile with no PM4 on disk.

Connection flags: bit `0` = fully shared edge, no portal; bit `1` = partly shared edge with a 2-yard vertical portal quad; bit `3` (`0x08`) = target is higher (median `+0.98` yd); bit `2` (`0x04`) = non-collinear target edges; bit `4` (`0x10`) = local WMO-only. Spec 304 verified `672,246 / 672,246` flag-1 edge ordinals.

`47.03%` of links carry an `MSPI`/`MSPV` portal window — vertical quads (0% Z-dominant). The rest are open passages.

### 3.3 `MSPI` / `MSPV` — portal geometry

`MSPI` is a u32 index list into `MSPV` (2,418,205 fits, 0 misses). Portal quads are vertical, 98.05% four-index, 99.6% coplanar.

### 3.4 `MSCN` — path-graph points

`MSCN.Count == len(MSUR) + distinct(MSLK._0x04)` — verified on **309/309** files.

- `MSCN[i]` for `i < len(MSUR)` is polygon `i`'s point: 68% are exact area centroids within `0.02` yd; the rest have small near-constant xy offsets (cause open). Local probe: 96.15% within `1.0` yd of a vertex-average centroid.
- `MSCN[len(MSUR) + connectionId]` is the connection's portal point (portal quad xy centre within `0.001` yd in external research; local reconstruction reached 54.32% within `0.01` yd — follow-up needed).
- Points are in the `MSVT` frame, are not normals, and are not doodad data (median 10.5 yd to nearest `MDDF` vs 25.2 yd random control).
- Consecutive entries are spatially ordered (median step 4.417 vs 161.247 random), but this reflects polygon + connection-id emission order, not a boundary contour.

### 3.5 `MPRL` — terrain contacts (24 bytes)

| offset | type | meaning |
|---|---|---|
| `0x00` | u16 | tile id `(fileY << 8) | fileX` (265/265 verified) |
| `0x02` | i16 | `-1` |
| `0x04` | u16 | index of the touched `MSUR` polygon |
| `0x06` | u16 | `0x8000` |
| `0x08` | f32[3] | position in placement frame |
| `0x14` | i16 | edge ordinal of the touched polygon; `-1` = interior point |
| `0x16` | u16 | `0x3FFF` exactly when `0x14 == -1`, else `0` |

Spec 304 verified the edge ordinal: nearest polygon edge equals the recorded ordinal for **91.23%** of edge points vs **17.07%** shuffled; **48,887 / 48,887** interior points carry the `0x3FFF` marker. Polygons have up to 24 vertices.

Interior points sit on the ADT surface inside the polygon (60–75% within `0.01` yd). Edge points lie on the polygon edge with a step-on margin of `−0.09..+1.33` yd above ground; their sampling rule is open.

`MPRL` height is a good local terrain sample: median error `0.202` yd, 80.8% within 1 yd, but only 9.51% cell coverage — high-confidence control points, not a standalone reconstruction.

### 3.6 `MPRR` — terrain quadtree (16-byte nodes)

| offset | type | inner node | leaf |
|---|---|---|---|
| `0x00` | u16 | child 0 (low) | first `MPRL` index |
| `0x02` | u16 | child 0 (high) | low byte = `MPRL` count; high byte = **type flags** (nonzero → leaf) |
| `0x04` | i16 | child 1 (low) | liquid height in quarter yards; `0xFFFF` on non-liquid |
| `0x06` | u16 | child 1 (high) | `0` |
| `0x08` | u16 | child 2 (low) | first cell x (`0..511`) |
| `0x0A` | u16 | child 2 (high) | first cell y |
| `0x0C` | u16 | child 3 (low) | last cell x |
| `0x0E` | u16 | child 3 (high) | last cell y |

Inner nodes hold four u32 child **node indices** (quadrants `(x,y)`, `(x+1,y)`, `(x+1,y+1)`, `(x,y+1)`), all `< N_blk`. Nodes `0..255` are the tile's ADT chunks, each a `32×32`-cell square. The tree is minimal by type: a leaf is a maximal aligned square of one type. Liquid height and `MPRL` membership never cause a split.

Measured: **4,287,660 nodes** across 502 files — **3,247,873 leaves**, **1,039,787 inner nodes**. Leaf types: `3=1,483,949` walkable, `5=1,016,226` steep, `17=655,672`, `9=62,688` liquid, `41=20,663`, `25=8,675`. `76,463` liquid leaves carry a height; `3,155,847 / 3,155,847` non-liquid leaves have `0xFFFF`. All leaf rectangles are ordered and inside `0..511`. Leaf ranges cover **178,588 / 178,588** `MPRL` records exactly once (permuted control 63.62%).

**Leaf shape (Spec 279 T022, 2026-12-05).** A read-only probe over four development fixtures confirmed that leaves are **variable-size power-of-two squares in `{1,2,4,8,16,32}`**, not a uniform 1×1 grid. The 256 roots are the tile's 16×16 array of 32×32 MCNK-sized chunks; subdivision depth `d` maps to leaf side `32/2^d` for `d=0..5`. In all four tiles the leaf rectangles partition the 512×512 grid exactly once (area sum 262,144, zero gaps, zero overlaps, max coverage 1). On `development_14_50`, small leaves (1×1+2×2) have steep-normal fraction 0.1325 vs 0.0023 for large leaves (16×16+32×32), ratio 57.98; a shuffled-label control gives −0.0001. No companion ADT exists for `33_38`/`42_49`, so the steepness correlation is untested there. Receipt: [`phase-2d-mprr-adaptive-quadtree-2026-12-05.md`](../../specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md).

Leaf type flags: `0x03` walkable, `0x05` steep, `0x08` liquid, `0x10` object-covered, `0x20` object-in-liquid. Types `0x19` and `0x29` are partly unexplained.

Terrain types are regenerable from the ADT: a cell is steep when an ADT triangle crossing it has normal Z `< 0.6018` (53°), reproducing 99.4% of cells under the simple rule; liquid height equals `4 × MH2O` height for `534,752 / 534,786` cells on 14 tiles. The per-quadrant (2×2-cell) rule below raises agreement to 99.95% and empties the former "0.6% extra-steep cells near cliffs" list.

**Per-quadrant (2×2-cell) steepness rule (operator-supplied Titi research, 2026-12-05).** Steepness is set per `2×2`-cell square (a quarter of an ADT cell), and a square counts as steep if *either* of its two ADT triangles is steep. The limit is **53°**, i.e. normal Z `< 0.6018` (not `0.6`). Scoring this rule on the `27` tiles whose terrain has not changed since the bake reduced disagreements from `32,339` cells to `2,805` cells (agreement `99.41% → 99.95%` across `5.5M` cells); nearly all remaining disagreements sit at the limit (`normal.z 0.600–0.602`) or in squares holding liquid or objects, and the extra-steep list is now empty.

Titi's research also describes an "Impassable" visualisation using a Blizzard 8.1 shader that colours terrain pixels red above `50°` of slope. Faces between `50°` and `53°` appear red in that visualisation while remaining walkable in the pathing data. Faces near `50°` speckle because the shader's slope calculation is noisy. The operator shared `.secrets/from_Titi/holy.png` and an additional inline output from Titi's renderer on 2026-12-05.

### 3.7 `MSHD` (32 bytes)

- `0x00`, `0x08`: clamped at `534` (`ceil(533.333)`) in 502/502 files. External research reads them as the overlap of a multi-tile rectangle with the tile. Values are shared by neighbouring tile groups (e.g. `b=974` across 13 tiles).
- `0x04`: `1` marks a tile with no surfaces (140 of 193 empty tiles, 0 of 309 with geometry). Otherwise a scene-region bucket; all tile-coordinate readings eliminated.
- `0x0C..0x1C`: zero in 502/502 files.

### 3.8 Destructible buildings — `MDBH`, `MDBI`, `MDBF`, `MDOS`, `MDSF`

Present essentially on tile `00_00`. `MDBH` holds a building count (10); each `MDBI` holds a building's `MODF` **uniqueId**; `MDBF` holds alternate WMO paths; `MDOS` is `(u32 MODF uniqueId, u32 state)`; `MDSF` maps `MSUR` index → `MDOS` index (2,684 fits, 0 misses).

`MDOS.word0` is a **uniqueId**, not an index into `MDBH`: all 24 non-empty entries match an `MDBI` value, 0 are `< MDBH.count`. The legacy audit's "24 invalid" is a field-semantics error.

---

## 4. Corpus anomalies (2026-12-05 sweep)

- **No skipped data.** All 502 structured files contain exactly the 16 known chunks; 0 unknown signatures, 0 parse diagnostics. 114 files are zero-byte; 140 are `MSHD.b=1` stubs.
- **Cross-tile links.** 15,773 links target another tile; 1,114 (7.1%) target a tile with no PM4 on disk (top: `29_47` 158, `35_40` 115, `55_23` 82). 0 out-of-range target indices; 91.0% reciprocal.
- **Placement-Z drift.** 230,280 / 271,603 (84.8%) non-zero `MSUR._0x1C` values match a placement Z in the tile or its 8 neighbours within `0.001` yd. The 41,323 unmatched (15.2%) are consistent with companion ADTs being newer than the PM4 bake.
- **Liquid mismatch.** 92,000 liquid leaves across 109 tiles; 79 tiles have companion `MH2O`, 30 have none — water removed since the bake.

---

## 5. WL\* weld graph cross-reference

`WLW`/`WLM`/`WLL` are a separate liquid format (see [`wl-draft.md`](wl-draft.md)), but their weld table matters for PM4 terrain/liquid reconstruction:

- `Data[0..63]` is **16 × { int32 neighborBlockIndex, uint32 subIndex }**. Across 3,949 blocks and 29,598 non-`-1` links: 0 out-of-range neighbors, 0 out-of-range subIndices (`0..3`), `Data[64..79] == 0` in every block.
- **100%** of links connect blocks sharing a boundary vertex (shuffled control 5.77%). Slots `12..15` are axial `S/E/N/W` edge links (99.89–100%); slots `0..11` are corner links including diagonal neighbours.
- Raw `WL*` vertex Z matches companion `MH2O` Z (`< 0.01` yd). The "buried water" symptom came from `WlLiquidLoader`'s transposed XY mapping, not a Z scale.

---

## 6. Rendering guide

### Coordinate transforms

```text
# PM4 MSVT / MSPV / MSCN
rendererX = MapOrigin - raw.X
rendererY = MapOrigin - raw.Y
rendererZ = raw.Z

# PM4 MPRL
rendererX = MapOrigin - p.Z
rendererY = MapOrigin - p.X
rendererZ = p.Y

# PD4 MSVT: render around origin, no MapOrigin subtraction
```

Prevent Z-fighting with `glPolygonOffset(-1.0, -1.0)` or a small `+0.5` yd lift.

### Geometry construction

1. **Surfaces:** fan `MSVI[0x14 .. +0x01)` → `MSVT`; emit perimeter wireframes deduplicated by undirected vertex pair; drop edges > 64 yd.
2. **Portals:** for links with `MspiFirstIndex >= 0`, fan-triangulate `MSPI` → `MSPV` as vertical quads in a distinct wall colour.
3. **Path points:** draw `MSCN` as markers; polygon points and portal points can be distinguished by index.
4. **Contacts:** draw `MPRL` pins grouped by touched polygon index (`0x04`).
5. **Envelope extrusion:** convex hull over component vertices; `topZ = max(Z)`, `baseZ` from `_0x1C` → mean `MPRL.Z` → bounds fallback → `topZ - 3.0`.

### Pass ordering and colouring

Draw in the debug-overlay pass after opaque terrain/WMO/M2 and liquids. Translucent fills (`alpha ~ 0.20`, `GL_BLEND`, `glDepthMask(false)`), then markers, then wireframes; restore state afterwards.

- **Semantic colour:** key off `MSUR._0x00` flag bits (WMO / outdoor / steep / working), not elevation tiers. Preserve hues on selection.
- **Instance colour:** seed from `_0x1C` when nonzero; otherwise from world anchor + component.
- **Cross-tile assembly:** stitch hulls across 533.33-yd borders using coincident `MSCN`/`MSPV` points and `MSLK` cross-tile targets.

**Titi's PM4 renderer (2026-12-05).** The operator shared `.secrets/from_Titi/rendering-toggles.png`, an output from Titi's own renderer showing decoded PM4 data. The renderer exposes independent visibility toggles for `M2 floors (class 3)`, `WMO floors (0x10..0x15)`, `Portals` (rectangles and plan), `Path graph (MSCN)`, `Ground contacts (MPRL)`, `Walkable`, `Steep`, `Liquid`, `Under objects`, `Fills`, and `Outlines`, plus a `Building state` filter (`0: intact`).

In the image, blue marks M2 floors (class `3`), yellow/orange marks WMO indoor groups (`0x10`/`0x11`), and green/magenta marks WMO outdoor groups (`0x12`/`0x13`). Brown marks the classes labelled `WMO steep` (`0x14`/`0x15`) in this palette. White marks ground cells from a neighbouring tile. The renderer's status readout for tile `42_49` reports `20,467` floors (one linked to a neighbouring tile), `23,154` portals, `13,516` terrain cells (`7,197` walkable, `2,168` steep, `0` liquid, `4,151` under objects), `1,736` MPRL ground contacts, and `MSHD 0x0000018C00000000 / 0x0000001D` shown as "open". The image is a reference for future overlay toggles and class colours.

### Viewer implementation notes

Core algorithms live in `WowViewer.Core.PM4`; overlay rendering in `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/`. Spec 304 Phases 0–3 and 4D/4E landed the loose `.pd4` routing, wall-buffer separation, world-space centroid pins and VBO fingerprint hashing fixes. Remaining gates are operator live visual proof (T073), Phase 4 LIT rendering (T032–T040) and Phase 4C weak-signal UI (T059–T060).

---

## 7. Reproducing measurements

```powershell
# Core inspection
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 inspect --input <file.pm4>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 audit-directory --input <dir>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pd4 inspect --input <file.pd4>

# Structural probes
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 msur-window --input <dir>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 placement-z --input <dir>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 mshd --input <dir>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 mprr --input <dir>

# Spec 304 forensic probes
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- phase0-forensic --pm4-dir <dir> --wl-dir <dir> --output <receipt.json>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- phase0-forensic --pm4-dir <dir> --anomaly-sweep --output <sweep.json>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- phase0-forensic --diagnose-file <file.pm4>
```

`--adt-dir` wants the directory holding the tiles' ADTs. Two traps produce clean-looking nulls: split tiles may have a zero-byte root with content in `_obj0`/`_tex0`, and `MCNK` terrain lives only in a monolithic or non-empty root ADT, never in `_obj0`.

---

## 8. Open questions

- `MSUR._0x10` exact convention.
- `MSCN` centroid shifts (~32% of polygon points have small near-constant xy offsets) and portal-centre reconstruction.
- What sets the vertical extent of the stretched `_0x1C == 0` surfaces.
- `MPRR` types `0x19` / `0x29` and exact `MSHD` `a/b/c` semantics. The former "0.6% extra-steep cells near cliffs" were resolved by the per-quadrant 53° rule in §3.6.
- `MVER` high byte `0x30` on PM4.
- `MSLK` flag `0x04` and bit `0x10` mechanisms.
- Rotation for placement reconstruction; absolute rotation needs one instance with a known `MODF` row.
- Whether ground-level `MSUR` surfaces are a further terrain-height source (would lift the 9.51% `MPRL` coverage).
- MPRL contact heights vs `MCVT` terrain — already measured (§3.5: median error `0.202` yd, 80.8% within 1 yd); no new probe needed.
- Operator idea: overlay `WL*` from donor maps to regenerate missing development-map water without copying files into the main map folder.
