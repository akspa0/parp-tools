# PM4 / PD4 — Format Reference

## What our probes established (2026-12-05/06)

Read this first. Every item below has a local §9.2 receipt; no item rests on build output or on an external article alone.

- **MPRR leaves are adaptive, and small leaves are enriched on steep donor normals.** Leaves are power-of-two squares in `{1,2,4,8,16,32}` under 256 roots; the four measured fixtures partition the 512×512 grid exactly once. On `14_50`, small leaves (1×1+2×2) have steep-normal fraction `0.1325` vs `0.0023` for large leaves (16×16+32×32), ratio `57.98`; the shuffled-label control is `−0.0001`. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md)
- **`MPRL.PolygonEdgeIndex` is a polygon edge ordinal.** On one 7,120-record denominator, recorded edge points match the nearest polygon edge `4,153/4,714` (`88.10%`) against `1,233/4,714` (`26.16%`) shuffled; `InteriorMarker == 0x3FFF` on `2,406/2,406` interior points. Permuted record order leaves the rate unchanged. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2e-mprl-0x14-2026-12-06.md)
- **M2/MODF footprints align with PM4 object-covered cells after the MPRR axis convention is applied.** On 10 real tiles, covered-in-footprint recall is `0.6191` against `0.1035` shuffled-placement and `0.2956` shuffled-label controls; walkable-in-footprint is `0.1942` against `0.2220` shuffled. This is a placement/scale constraint signal, not per-object identity; Q16 is unchanged. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2f-m2-terrain-footprint-2026-12-06.md)
- **Coverage is not complete.** The 2026-12-06 register scores 37 questions: 3 Resolved, 2 Refuted, 17 Partial, 12 Open, 3 operator-blocked. Full PM4 comprehension (SC-005) is withheld. [Receipt](../../specs/279-decode-pm4-format/evidence/coverage-gap-register-2026-12-06.md)
- **The 2026-12-07 upstream adds a two-stage generation reconstruction.** Titi's new `How the generator was built` section states stage 1 merges/cuts walkable WMO triangles **once per model in model coordinates** (shared by every placement), then stage 2 fans from vertex 0, places in float32, cuts under other objects, clips to tile and merges. A local read-only probe reconstructed stage-1 rings from real WMO source (251/251 corpus models resolved through MPQ archives) and compared them to PM4 model-space rings: near-match `4,288/435,806 = 0.0098` vs unmerged baseline `1,862/435,806 = 0.0043` and shuffled `0`; positive-self `1.0000` after excluding 70,184 degenerate rings. The claim is **not established** — the rate is ~2.3× baseline but far below 0.5. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2n-stage1-performance-2026-12-07.md)
- **This client stores WMO chunk tags byte-reversed.** The 3.3.5 WMOs in `H:\CLIENTS\WoW335` carry `REVM`/`PGOM`/`YPOM`/`IVOM`/`TVOM` (reversed `MVER`/`MOGP`/`MOPY`/`MOVI`/`MOVT`) in both loose and MPQ-packed files; a reader that only accepts the forward tags sees zero groups. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2m-stage1-mpq-coverage-2026-12-07.md)

## M2 placement reconstruction from PM4 terrain

Operator observation (2026-12-06): PM4 terrain shows walkable corridors (leaf type `0x03`) weaving through cells covered by objects (`0x11`, `0x19`, `0x29`). The walkable path therefore constrains where M2 objects were placed as walls and ceilings, and M2 models can be matched to PM4 data and scaled to their PM4 footprints from those corridors.

A read-only probe on 10 tiles with companion `_obj0` placements measured the consequence. With the MPRR cell-axis convention applied to the footprint projection (cell x along world −Y, cell y along world −X, cell (0,0) at the tile's largest-world corner), the object-covered mask aligns with M2/MODF footprints at micro recall `0.6191` against `0.1035` shuffled-placement and `0.2956` shuffled-label controls; walkable-in-footprint is `0.1942` against `0.2220` shuffled. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2f-m2-terrain-footprint-2026-12-06.md)

**Scope:** this is a placement/scale constraint signal. It does not recover per-object identity; Q16 is unchanged. Footprint precision is `0.2264`, so the footprint is a coarse proxy, and walkable-corridor avoidance is weak. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2f-m2-terrain-footprint-2026-12-06.md)

---

**Status:** current reference, rewritten 2026-12-06 against the current upstream [Titi PM4 reference](https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md) (fetched and diffed this session; [check record](../../specs/279-decode-pm4-format/evidence/titi-upstream-check-2026-12-06.md)). Baseline articles: [PM4](https://wowdev.wiki/PM4) · [PD4](https://wowdev.wiki/PD4). For Mermaid diagrams of chunk relationships, build-out, cross-tile topology, and query flow — plus consolidated flag tables — see [`pm4-data-relationships.md`](pm4-data-relationships.md).

**Sources and citation convention:** `[Titi Verified]` means a claim carrying the Verified label in the current upstream Titi PM4 reference. `[Receipt: …]` means a local §9.2 receipt under `wow-viewer/specs/`. Corpus measurements (`616` PM4 files, `502` structured, `309` with geometry; `2` PD4 v48 files) are cited to [Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md) and the [anomaly sweep](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/pm4-anomaly-sweep.md). Claims without either citation are labelled Working or moved to Open questions.

**Confidence:** **Verified** = Titi Verified label or corpus-wide measurement with a control; **Working** = supported interpretation, not proven; **Open** = observed, unexplained.

---

## 1. Scope

PM4 and PD4 are **server-side navigation data** produced by Blizzard's toolchain. They never shipped to players and are not read by the game client. They contain no renderable geometry: they describe walkable surfaces, their connections, terrain classification, and ground contacts.

| | PM4 | PD4 |
|---|---|---|
| unit | one ADT tile | one WMO |
| `MVER` | `12304` (`0x3010`) | `48` (`0x0030`) |
| coordinates | distance-from-origin, tile-independent | object-local, centred near origin |
| chunks | `MVER MPRL MPRR MDBH [MDBI MDBF MDBF MDBF]* MSHD MSPV MSPI MSCN MSLK MSVT MSVI MSUR MDOS MDSF` | `MVER MCRC MSPV MSPI MSCN MSLK MSVI MSVT MSUR` |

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

Verified on tile `14_50`: `X=7759.9 → cell 281.5`, `Z=27093.2 → cell 409.5`, matching the owning leaf's rectangle `(281,409)`. MPRL points fall within 3 cells of their leaf for **98.37%** of records and within 8 cells for **100%**. [Receipt: Spec 304 anomaly sweep](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/pm4-anomaly-sweep.md)

Apply `/36.0` to Z only when the source is in internal inches; this corpus is in yards.

---

## 3. Chunk field reference

### 3.1 `MSUR` — walkable surfaces (32 bytes)

| offset | type | meaning |
|---|---|---|
| `0x00` | u8 | **class flags**: `0x10` WMO surface, `0x02` outdoor, `0x04` floor under WMO liquid, `0x01` Working. Classes `16..21` are WMO surfaces; class `3` is M2 doodads (100% `_0x1C == 0`). [Titi Verified] |
| `0x01` | u8 | vertex count, **3–24** |
| `0x02` | u8 | count of this surface's `MSLK` entries |
| `0x03` | u8 | padding, always `0` |
| `0x04` | f32[3] | unit plane normal |
| `0x10` | f32 | signed plane distance `-dot(normal, v0)` in raw `MSVT` space (99.998% exact) |
| `0x14` | u32 | first index into `MSVI`, window length `0x01` |
| `0x18` | u32 | first index into `MSLK`, window length `0x02` |
| `0x1C` | f32 | **Z of the producing ADT placement** for ordinary floors; `0.0f` = unattributed/doodad bucket. On `0x04` WMO liquid floors it is instead the **liquid surface height** (placement height + WMO liquid height). |

A surface is a polygon fan over `MSVI[0x14 .. +0x01)` → `MSVT`. Faces = Σ(count − 2). Steepness is an **MPRR leaf** classification (53°, normal Z `< 0.6018`); it is not an `MSUR` class. [Titi Verified]

**WMO liquid-floor height arithmetic (Titi's research and inline renderer output, shared by the operator on 2026-12-05).** On floors with bit `0x04`, `MSUR._0x1C` stores the liquid surface height, verified against the client's WMO liquid data (MLIQ) to the last digit:

| Floor | Liquid in WMO | Sum | Value stored in floors |
|---|---|---|---|
| Stormwind canals (class 21, `14_37`–`16_37`) | canal water at `−6.483` | `101.957 − 6.483` | `95.474` |
| Moonwell (class 21, `14_37`) | 5×5-tile water group (21 yd) at `−7.636` | `101.957 − 7.636` | `94.321` |
| Class 20, five times | Undead Ziggurat slime pool at `+4.709` | each ziggurat's height `+ 4.709` | all five values |

Titi's renderer shows these floors with its `Unplaced WMOs` toggle and marks class `0x14`/`0x15` violet to indicate that the ADT places no WMO there. The `0x04` bit identifies a liquid floor.

**`MSUR._0x00` class-bit semantics.** Class bits use the same bit set as MPRR leaf types. [Titi Verified]

| Bit | Meaning | Evidence |
|---|---|---|
| `0x10` | WMO surface | Every class `16..21` key matches a `MODF` row. Class `3` is key `0` (M2 doodads, including whole-tile doodad navmeshes such as `42_49`'s Tauren camp). |
| `0x02` | Outdoor | 99–100% verified by placing surfaces into WMO groups: class `18`/`19` lie in exterior groups (`MOGP` flag `0x8`); class `16`/`17` lie in interior groups (`0x2000`) 90–100%. |
| `0x04` | Floor under WMO liquid (bottom of a WMO's water/slime where an agent swims) | See the triangle rule below. `_0x1C` is the liquid surface height, not the `MODF` height. |
| `0x01` | Working; tracks WMO group flag `0x8000` | 96% (class `17`) and 83% (class `19`) with the bit, against 21% and 0% without it. Terrain cells and M2 surfaces always carry it. Meaning unknown. [Titi Working] |

**`0x04` floor rule (Working; exact depth limit open).** An up-facing triangle of a WMO group, under that group's own liquid, can become a `0x04` floor when its deepest vertex is roughly 1.5 yd or more under the surface; it is then kept even when steep. Otherwise it stays an ordinary floor and the walkable bit applies. Only the liquid's own group qualifies. Stormwind (moonwell and canals): 705 `0x04` triangles at 1.61–9.72 yd; ziggurat steep triangles at 1.87–3.59 yd. WMOs whose liquid is nowhere deeper than about 1 yd get no such floors (`ND_WinterLauren_BigWall` 1.03 yd, `ND_NerubianEntrance01` 1.00 and 0.59, `NightElfSmallHouse` 0.44). Links into water are ordinary (`0x01`, `0x02`, `0x0A` climbing out, target 2.9 yd higher on average). Stormwind has no `MODF` row in this corpus; `Stormwind.wmo`'s placement puts its vertices exactly on the floors (13,118 of 15,295 polygons on `15_37`). [Titi Working; next test in §8]

`_0x1C` is an IEEE-754 float. It matches `MODF`/`MDDF` `Position.Z` bit-exactly (93.58% on the paired corpus, 2.10% rotated control; 84.8% across the tile + 8 neighbours in the anomaly sweep). [Receipt: Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md) Equal-Z objects collide on this field, so viewer object identity uses composite `(TileX, TileY, ComponentId)`.

### 3.2 `MSLK` — surface adjacency (20 bytes PM4 / 24 bytes PD4)

**Portals.** The red quads are **MSLK portals** (`MSPV`/`MSPI` geometry), marking crossings between neighbouring floor polygons. A portal sits on the shared part of an edge between two polygons, rising `2.0` yd from the floor (about character height). Portals exist where two polygons share a full edge at the same height (`MSLK` flag `1`, about `53%` of links); flag `2` marks a partly shared edge where the quad marks the usable span; flag `+8` marks a step up (target about `1` yd higher); flag `4` marks a non-collinear target edge; bit `0x10` means only between WMO surfaces (meaning unknown). Stairs are full of portals because each tread is its own polygon and its edges rarely line up with the floor. [Titi Verified for flags 1/2/+8; Working for bit `0x10`]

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

Each `MSUR` owns the contiguous run `MSLK[0x18 .. +0x02)`. `RefIndex` names a neighbouring surface. Same-tile reciprocity is 98.76%; cross-tile reciprocity is 91.0% (`14,356 / 15,773`). `1,114` cross-tile links target a tile with no PM4 on disk. [Receipt: Spec 304 anomaly sweep](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/pm4-anomaly-sweep.md)

The upper half of `0x0C` is `0xFFFF` in `1,273,335 / 1,273,335` records: `1,272,221 / 1,272,221` present-target and `1,114 / 1,114` absent-target, with zero rate spread and zero chi-square in the 3x2 contingency. Shuffled-address and wrong-target controls both have delta `0.0000`, so the upper half is a constant marker, not a bit field varying by target presence. The out-of-range group is empty on this corpus. [Receipt: Spec 279 phase 2Y](../../specs/279-decode-pm4-format/evidence/phase-2y-mslk-upper-half-2026-12-07.md)

Connection flags: bit `0` = fully shared edge, no portal; bit `1` = partly shared edge with a 2-yard vertical portal quad; bit `3` (`0x08`) = target is higher (median `+0.98` yd); bit `2` (`0x04`) = non-collinear target edges; bit `4` (`0x10`) = local WMO-only (meaning open). [Titi Verified for bits 0/1/2/3; Working for bit 4] Spec 304 verified `672,246 / 672,246` flag-1 edge ordinals. [Receipt: Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md)

`47.03%` of links carry an `MSPI`/`MSPV` portal window — vertical quads (0% Z-dominant). The rest are open passages.

### 3.3 `MSPI` / `MSPV` — portal geometry

`MSPI` is a u32 index list into `MSPV` (2,418,205 fits, 0 misses). Portal quads are vertical, 98.05% four-index, 99.6% coplanar.

### 3.4 `MSCN` — path-graph points

`MSCN.Count == len(MSUR) + distinct(MSLK._0x04)` — verified on **309/309** files.

- `MSCN[i]` for `i < len(MSUR)` is polygon `i`'s point: 68% are exact area centroids within `0.02` yd; the rest have small near-constant xy offsets (cause open). Local probe: 96.15% within `1.0` yd of a vertex-average centroid. [Receipt: Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md)
- `MSCN[len(MSUR) + connectionId]` is the connection's portal point (portal quad xy centre within `0.001` yd in Titi's reference; local reconstruction reached 54.32% within `0.01` yd). [Receipt: Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md)
- Points are in the `MSVT` frame and are not normals. [Titi Verified]
- Consecutive entries are spatially ordered (median step 4.417 vs 161.247 random), reflecting polygon + connection-id emission order. [Receipt: Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md)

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

`PolygonEdgeIndex` is the ordinal of the polygon edge the point lies on; `−1` marks an interior point and `InteriorMarker == 0x3FFF` is its companion sentinel. The controlled local test gives **88.10%** nearest-edge agreement against **26.16%** shuffled on one 7,120-record denominator, with **2,406 / 2,406** interior markers. Polygons have up to 24 vertices. [Receipt: Spec 279 Phase 2E](../../specs/279-decode-pm4-format/evidence/phase-2e-mprl-0x14-2026-12-06.md)

Interior points sit on the ADT surface inside the polygon (60–75% within `0.01` yd). Edge points lie on the polygon edge with a step-on margin of `−0.09..+1.33` yd above ground. [Titi Verified] Their sampling rule is open (§8).

`MPRL` height is a local terrain sample: median error `0.202` yd, 80.8% within 1 yd, but only 9.51% cell coverage. [Receipt: Spec 304 Phase 4D](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase4d-mprr-adt-terrain-receipt.md)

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

Measured: **4,287,660 nodes** across 502 files — **3,247,873 leaves**, **1,039,787 inner nodes**. Leaf types: `3=1,483,949` walkable, `5=1,016,226` too steep, `17=655,672`, `9=62,688` liquid, `41=20,663`, `25=8,675`. `76,463` liquid leaves carry a height; `3,155,847 / 3,155,847` non-liquid leaves have `0xFFFF`. All leaf rectangles are ordered and inside `0..511`. Leaf ranges cover **178,588 / 178,588** `MPRL` records exactly once (permuted control 63.62%). [Receipt: Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md)

**Leaf shape (Spec 279 T022, 2026-12-05).** A read-only probe over four development fixtures measured leaves as **variable-size power-of-two squares in `{1,2,4,8,16,32}`**. The 256 roots are the tile's 16×16 array of 32×32 MCNK-sized chunks; subdivision depth `d` maps to leaf side `32/2^d` for `d=0..5`. In all four tiles the leaf rectangles partition the 512×512 grid exactly once (area sum 262,144, zero gaps, zero overlaps, max coverage 1). On `development_14_50`, small leaves (1×1+2×2) have steep-normal fraction 0.1325 vs 0.0023 for large leaves (16×16+32×32), ratio 57.98; a shuffled-label control gives −0.0001. No companion ADT exists for `33_38`/`42_49`, so the steepness correlation is untested there. [Receipt: Spec 279 T022](../../specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md)

Leaf type flags: `0x03` walkable, `0x05` too steep, `0x09` liquid [Titi Verified]; bit `0x10` covered by object, bit `0x20` object-in-liquid, and the combined types `0x11`, `0x19` (liquid under an object floor) and `0x29` (liquid with an object in it) [Titi Working]. Their generation rules are open (§8).

**Per-square (2×2-cell) steepness rule.** Steepness is set per `2×2`-cell square (a quarter of an ADT cell), and a square is too steep when *either* of its two ADT triangles has normal Z `< cos 53° = 0.6018`; otherwise it is walkable. Verified on 14 tiles: `2,795,386 / 2,795,927` of the walkable/too-steep cells. Liquid height equals `4 × MH2O` height for `534,752 / 534,786` cells on 14 tiles. [Titi Verified]

### 3.7 `MSHD` (32 bytes)

- `0x00`, `0x08`: clamped at `534` (`ceil(533.333)`) in 502/502 files. Values are shared by neighbouring tile groups (e.g. `b=974` across 13 tiles). [Receipt: Spec 304 Phase 3](../../specs/279-decode-pm4-format/evidence/phase-3-mshd-2026-10-20.md)
- `0x04`: `1` marks a tile with no surfaces (140 of 193 empty tiles, 0 of 309 with geometry). [Receipt: Spec 304 anomaly sweep](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/pm4-anomaly-sweep.md)
- `0x0C..0x1C`: zero in 502/502 files. [Receipt: Spec 304 Phase 3](../../specs/279-decode-pm4-format/evidence/phase-3-mshd-2026-10-20.md)

The meaning of `0x00`, `0x04` and `0x08` is open; see §8 for the next test.

### 3.8 Destructible buildings — `MDBH`, `MDBI`, `MDBF`, `MDOS`, `MDSF`

Present essentially on tile `00_00`. `MDBH` holds a building count (10); each `MDBI` holds a building's `MODF` **uniqueId**; `MDBF` holds alternate WMO paths; `MDOS` is `(u32 MODF uniqueId, u32 state)`; `MDSF` maps `MSUR` index → `MDOS` index (2,684 fits, 0 misses).

`MDOS.word0` is a `MODF` **uniqueId**: all 24 non-empty entries match an `MDBI` value, 0 are `< MDBH.count`. [Receipt: Spec 304 anomaly sweep](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/pm4-anomaly-sweep.md)

---

## 4. Corpus anomalies (2026-12-05 sweep)

- **No skipped data.** All 502 structured files contain exactly the 16 known chunks; 0 unknown signatures, 0 parse diagnostics. 114 files are zero-byte; 140 are `MSHD.b=1` stubs.
- **Cross-tile links.** 15,773 links target another tile; 1,114 (7.1%) target a tile with no PM4 on disk (top: `29_47` 158, `35_40` 115, `55_23` 82). 0 out-of-range target indices; 91.0% reciprocal.
- **Placement-Z drift.** 230,280 / 271,603 (84.8%) non-zero `MSUR._0x1C` values match a placement Z in the tile or its 8 neighbours within `0.001` yd. The 41,323 unmatched (15.2%) are consistent with companion ADTs being newer than the PM4 bake.
- **Liquid mismatch.** 92,000 liquid leaves across 109 tiles; 79 tiles have companion `MH2O`, 30 have none — water removed since the bake.

All four rows: [Receipt: Spec 304 anomaly sweep](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/pm4-anomaly-sweep.md)

---

## 5. WL\* weld graph cross-reference

`WLW`/`WLM`/`WLL` are a separate liquid format (see [`wl-draft.md`](wl-draft.md)), but their weld table matters for PM4 terrain/liquid reconstruction:

- `Data[0..63]` is **16 × { int32 neighborBlockIndex, uint32 subIndex }**. Across 3,949 blocks and 29,598 non-`-1` links: 0 out-of-range neighbors, 0 out-of-range subIndices (`0..3`), `Data[64..79] == 0` in every block.
- **100%** of links connect blocks sharing a boundary vertex (shuffled control 5.77%). Slots `12..15` are axial `S/E/N/W` edge links (99.89–100%); slots `0..11` are corner links including diagonal neighbours.
- Raw `WL*` vertex Z matches companion `MH2O` Z (`< 0.01` yd). [Receipt: Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md)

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

- **Semantic colour:** key off `MSUR._0x00` flag bits (WMO / outdoor / under-liquid floor / Working). Preserve hues on selection.
- **Instance colour:** seed from `_0x1C` when nonzero; otherwise from world anchor + component.
- **Cross-tile assembly:** stitch hulls across 533.33-yd borders using coincident `MSCN`/`MSPV` points and `MSLK` cross-tile targets.

**External renderer reference (not a local receipt; colours and readouts unverified here).** `.secrets/from_Titi/rendering-toggles.png` shows Titi's own renderer with toggles for M2 floors, WMO floors, portals, `MSCN`, `MPRL`, walkable, steep, liquid, under-objects, fills and outlines. Its palette and tile readout describe that implementation only; they are not used as evidence for any format claim in this document.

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

Each row is unverified by a local receipt or a Titi Verified label. The next test is stated so the row can be closed.

| Question | Status | Next test |
|---|---|---|
| `MSHD` `a/b/c` exact meaning | Open | Regress `a`/`c` on the overlap of a shared multi-tile rectangle and check `b` is constant within a tile group; positive control: documented neighbouring groups, negative: shuffled tile-group labels. [Register](../../specs/279-decode-pm4-format/evidence/coverage-gap-register-2026-12-06.md) |
| `MPRR` object-cover bits `0x10`/`0x20` and types `0x11`/`0x19`/`0x29` generation rules | Working | Score the band + inside collision rule on tiles with companion ADTs and authored placements, with wrong-object and shuffled-label controls. [Register](../../specs/279-decode-pm4-format/evidence/coverage-gap-register-2026-12-06.md) |
| `MSUR._0x10` exact plane-distance convention | Open | Compare rival plane formulas against raw polygon geometry with a wrong-formula control. |
| `MSCN` centroid shifts (~32% of polygon points) and portal-centre reconstruction | Partial | Area-centroid arm plus addressed-target contact test with shuffled-point control. [Register](../../specs/279-decode-pm4-format/evidence/coverage-gap-register-2026-12-06.md) |
| What sets the vertical extent of stretched `_0x1C == 0` surfaces | Partial | Per-vertex over-water test against `MH2O` and ADT ground with a shuffled-vertex control. |
| `MVER` high byte `0x30` on PM4 | Partial | Fingerprint a second independently identified build and compare version words. |
| `MSLK` flag `0x04` and bit `0x10` mechanisms | Partial | Re-derive flag semantics from endpoint-on-target rate, collinearity and height delta with shuffled-flag controls. |
| `MSLK._0x0c` upper half | Constant `0xFFFF` marker supported; semantic role open | Group comparison and contingency complete (zero spread, zero chi-square, zero control deltas); what the marker denotes remains unestablished. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2y-mslk-upper-half-2026-12-07.md) |
| Rotation for placement reconstruction | Open | One instance with a known `MODF` row; operator-owned if a client root is needed. |
| Whether ground-level `MSUR` surfaces are a further terrain-height source | Partial | Compare floor vertices to companion `MCVT` and `MPRL` samples on the same tiles with a shuffled-vertex control. |
| M2 placement/scale from PM4 walkable corridors | Supported as a placement/scale constraint signal | Covered-in-footprint recall `0.6191` vs `0.1035` shuffled-placement and `0.2956` shuffled-label; per-object identity (Q16) unchanged. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2f-m2-terrain-footprint-2026-12-06.md) |
| Overlay `WL*` from donor maps to regenerate missing development-map water | Operator idea | Operator-supplied donor set; no local receipt. |

---

## History

Provenance notes for readers of older artifacts; none is used in the body above.

- **4-byte `MPRR` run framing.** Older artifacts split the payload on `0xFFFF` at offset `+4` into 4-byte records and report `4k+3` run lengths and a `(0, 768)` terminator. The current model is the 16-byte node layout in §3.6. [Receipt: Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md)
