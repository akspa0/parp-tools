# PM4 / PD4

Server-side navigation data: PM4 is per ADT tile, PD4 is per WMO; neither is read by the game client. This document lists facts that differ from [wowdev.wiki/PM4](https://wowdev.wiki/PM4), each with a local receipt. Upstream Titi `PM4.md` was synced on 2026-12-31 (239,619 B, SHA-256 `22641B477496763B6550F4F1F83B04BD49E1EF50971B73FF5A4C5551963F33DA`, +338/−138 lines vs 2026-12-28) along with companion `MakePathing.md` (10,400 B, SHA-256 `0378A1D1EFFE09DF14CF07A86A05F9DFE96ED252C24E3CBD70EA59D0480678BB`): [delta](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-31.md).

> **2027-01-01 authoritative update.** Titi `PM4.md` was synced again on 2027-01-01 (249,186 B, SHA-256 `8A18B4E4…E1B2D4`, +51/−12 lines) with `PM4-odd-cases.md` (25,887 B, `FCF9C029…3BED4`): [delta receipt](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2027-01-01.md). It establishes `PATHCELL_FLAGS` as MPRR leaf bit flags distinct from `PATHSURFACE_FLAGS` (MSUR class bits), the `SMPathRef` u30+u2 layout, MSLK link-flag bit rules, the PD4 chunk order and `MVER` relationship, `MOGP 0x8000` as most likely "counts as outdoors" (inferred), MSUR `0x04` as strictly under WMO liquid, and the classic-view description (Blizzard WoWEdit "Data 1.9.0" Scholomance: opaque gray floors with white edges, dark blue under liquid, white portals, red step-up, cyan line on each link's point). Sections below carry the 2027-01-01 semantics while preserving the earlier measured local receipts.

| | PM4 | PD4 |
|---|---|---|
| `MVER` | `12304` (`0x3010`) | `48` (`0x0030`; high byte of `0x3010`) |
| coordinates | distance-from-origin, tile-independent | object-local, centred near origin |
| chunks | `MVER MPRL MPRR MDBH [MDBI MDBF MDBF MDBF]* MSHD MSPV MSPI MSCN MSLK MSVT MSVI MSUR MDOS MDSF` | `MVER MCRC MSHD MSPV MSPI MSCN MSLK MSVT MSVI MSUR` |

PD4 differences (2027-01-01): `MSLK` 24 bytes/entry (vs 20), `MSVT` object-local `(y, x, z)` with no `MapOrigin` subtraction, `MSHD` present, `MCRC` present (`0` in both known files). The two known 6.0 PD4s (`MVER 0x30`, `MCRC 0`) hold stage-1 surfaces, links, portals, and graph points of one WMO in its own space, with no ground, contacts or buildings (`MakePathing.md` confirms the same stage-1 layout). Their `MSUR` flags are `0x00` and `0x02` only and their heights `0`, so `0x10` and the height are put in when a tile places the model; `MSLK` tile in `SMPathRef` is `0xFFFFFFFF` (25,668 links). `MVER` is a format version, not a build stamp; `0x30` is the high byte of the PM4's `0x3010`. [Delta](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-31.md) · [2027-01-01 delta](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2027-01-01.md)

## Coordinates

`MapOrigin = 17066.66666` (32 × 533.33333).

| stream | stored frame | renderer transform |
|---|---|---|
| `MSVT`, `MSPV`, `MSCN` | `(MO - worldX, MO - worldY, worldZ)` | `renderer = (MO - raw.X, MO - raw.Y, raw.Z)` |
| `MPRL` | `(MO - worldY, worldZ, MO - worldX)` | `renderer = (MO - p.Z, MO - p.X, p.Y)` |
| PD4 `MSVT` | object-local `(y, x, z)` | render around origin; do not subtract `MapOrigin` |

`MPRR` cell coordinates are tile-relative:

```text
cellX = (MPRL.X - firstTileIndex * 533.33333) / 1.0416667
cellY = (MPRL.Z - secondTileIndex * 533.33333) / 1.0416667
```

Verified on tile `14_50`: `X=7759.9 → cell 281.5`, `Z=27093.2 → cell 409.5`, matching the owning leaf's rectangle `(281,409)`. MPRL points fall within 3 cells of their leaf for 98.37% of records and within 8 cells for 100%. [Receipt](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/pm4-anomaly-sweep.md)

## Chunks

Field names follow the upstream reference ([check](../../specs/279-decode-pm4-format/evidence/titi-upstream-check-2026-12-27c.md)); measured differences carry local receipts.
### MSUR — walkable surfaces (32 bytes)

| offset | type | meaning |
|---|---|---|
| `0x00` | u8 | `SurfaceClass` (`PATHSURFACE_FLAGS`, distinct from MPRR's `PATHCELL_FLAGS`): `0x10` WMO, `0x02` outdoor, `0x04` floor under WMO liquid only, `0x01` MOGP `0x8000` (most likely "counts as outdoors", inferred) |
| `0x01` | u8 | vertex count, 3–24 |
| `0x02` | u8 | `MslkIndexCount` (this surface's `MSLK` entries) |
| `0x03` | u8 | padding, always `0` |
| `0x04` | f32[3] | unit plane normal |
| `0x10` | f32 | signed plane distance `-dot(normal, v0)` in raw `MSVT` space (99.998% exact) |
| `0x14` | u32 | first `MSVI` index, window length `0x01` |
| `0x18` | u32 | `MslkFirstIndex`, window length `0x02` |
| `0x1C` | f32 | `PlacementZ`: WMO MODF `position[1]`; `0.0f` for M2s; liquid surface height on `0x04` floors |

A surface is a polygon fan over `MSVI[0x14 .. +0x01)` → `MSVT`; faces = Σ(count − 2). Steepness is an MPRR leaf classification (53°, normal Z < `0.601815` in float32), not an MSUR class. Under-liquid WMO floors (`0x04`) are cut like other floors with clearance ending `0.5 yd` level above the liquid surface (`WATER_ROOM`), and kept down to `WATER_WALKABLE = 0.25` (observed bounds: `0.14472` dropped on `49_28`, `0.29955` kept on `34_24`). Per 2027-01-01, `0x04` is strictly for floors under **WMO** liquid: 1,013 M2 floors on 29 tiles and 12,556 WMO floors lie >1.5 yd under terrain water yet lack `0x04`. Measured:
- `SurfaceClass` is an addressed-topology category: same-class link rate 0.8442–0.9953 per class, global 1,259,724/1,272,221 = 0.9902 vs 0.2717 shuffled; placement-keyed 7,433/518,092 = 0.0143. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2x-msur-finer-classes-2026-12-07.md) `MSVI`/`MSLK` windows are contiguous and back-to-back: 517,783/517,783 pairs each, 0 gaps; `MSVT` first-use order 309/309. [Receipt](../../specs/324-pm4-slack-window-audit/evidence/msur-window-2026-12-17.md)
- `PlacementZ` vs companion-ADT terrain Z: `0x1C` medianAbs 15.7929 yd (46/18,895 within 0.1 yd); MODF `position[1]` 49.1558 yd (5/255); MPRL Z − placement Z 3.1397 yd (940/18,895). [Receipt](../../specs/324-pm4-slack-window-audit/evidence/mprr-z-2026-12-17.md)
- MSUR floor vertices vs MCVT: coverage 108,785/366,632 = 0.2967, 129 within 0.1 yd, median 53.31 yd; MPRL vs MCVT: 69,652/178,588 = 0.3900, 1,450 within 0.1 yd, median 24.72 yd. Neither is usable at 0.1 yd. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2w-msur-terrain-height-source-2026-12-07.md) Stretched `_0x1C == 0` surfaces: neither ground (median 42.10 yd) nor water (median 18.82 yd) explains vertex Z. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2v-stretched-surface-vertical-extent-2026-12-07.md)
### MSLK — surface adjacency (20 bytes PM4 / 24 bytes PD4)

| offset | type | meaning |
|---|---|---|
| `0x00` | u8 | connection-role flags (bits; see [flag tables](#mslk_0x00-connection-flags)) |
| `0x01` | u8 | zero-based source-polygon edge ordinal |
| `0x02` | u16 | `0` |
| `0x04` | u32 | dense connection id; `MSCN[len(MSUR) + id]` is its portal point |
| `0x08` | i24 | first `MSPI` index; `-1` = no portal (word `0x08..0x0B` packs 24 + 8 bits like the u30 + u2 references) |
| `0x0C` | u32 | `SMPathRef` tile `0xFFFF0000 \| (tileY << 8) \| tileX` (`0xFFFFFFFF` in PD4) |
| `0x10` | u32 | `SMPathRef` target `MSUR` index: u30 index + u2 type `2` (surface; `0x8000` is the top of the 30-bit index) |

Each `MSUR` owns the contiguous run `MSLK[0x18 .. +0x02)`. Same-tile reciprocity 98.76%; cross-tile 91.0% (14,356/15,773); 1,114 cross-tile links target a tile with no PM4 on disk. [Receipt](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/pm4-anomaly-sweep.md) Those dangling links are the entry point for [recovering data for absent tiles](#recovering-data-for-absent-tiles). `MSLK._0x0c` upper half is `0xFFFF` in 1,273,335/1,273,335 records. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2y-mslk-upper-half-2026-12-07.md) Per 2027-01-01, `MSLK 0x0C..0x13` and `MPRL 0x00..0x07` are the same eight-byte `SMPathRef` (tile + u30 index + u2 type `2`), in all 1,273,335 links and 178,588 contacts; in a PD4 the tile is `0xFFFFFFFF` (25,668 links). Per Titi 2026-12-30: a shared-edge (`0x01`) counterpart may be of any link kind; collinear (`0x02`) checks both ends and clipped portal corners within `0.1 yd` and allows square edges (`dot <= 0`); there is no fixed max link distance (`_Search` caps at `4096` polygons). [2027-01-01 delta](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2027-01-01.md)
### MSPI / MSPV / MSCN — portals and path-graph points

`MSPI` is a u32 index list into `MSPV` (2,418,205 fits, 0 misses). Portal quads are vertical wall quads: 4-index 587,134/587,229 = 0.9998, 5-index 629/629 = 1.0000, 6-index 11,024/11,024 = 1.0000 have a horizontal dominant normal; planarity within 0.1 yd 0.9998/1.0000/1.0000. Portal-centre reconstruction 447,759/824,318 = 0.5432. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2u-mspv-mspi-path-kinds-2026-12-07.md)

`MSCN.Count == len(MSUR) + distinct(MSLK._0x04)` on 309/309 files. `MSCN[i]` for `i < len(MSUR)` is polygon `i`'s point (68% exact area centroids within 0.02 yd; 96.15% within 1.0 yd of a vertex-average centroid); `MSCN[len(MSUR) + connectionId]` is the connection's portal point. Points are in the `MSVT` frame and are not normals. [Receipt](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md)
### MPRR — terrain quadtree (16-byte nodes)

| offset | type | inner node | leaf |
|---|---|---|---|
| `0x00` | u16 | child 0 (low) | first `MPRL` index |
| `0x02` | u16 | child 0 (high) | low byte = `MPRL` count; high byte = `PATHCELL_FLAGS` leaf type byte (nonzero → leaf) |
| `0x04` | i16 | child 1 (low) | liquid height in quarter yards; `0xFFFF` on non-liquid |
| `0x06` | u16 | child 1 (high) | `0` |
| `0x08` | u16 | child 2 (low) | first cell x (0..511) |
| `0x0A` | u16 | child 2 (high) | first cell y |
| `0x0C` | u16 | child 3 (low) | last cell x |
| `0x0E` | u16 | child 3 (high) | last cell y |

Inner nodes hold four u32 child node indices (quadrants `(x,y)`, `(x+1,y)`, `(x+1,y+1)`, `(x,y+1)`), all `< N_blk`. Nodes 0..255 are the tile's ADT chunks, each a 32×32-cell square. The tree is minimal by type: a leaf is a maximal aligned square of one type; liquid height and MPRL membership never cause a split. [Receipt](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md) Measured:
- 4,287,660 nodes across 502 files — 3,247,873 leaves, 1,039,787 inner nodes. Leaf types (2027-01-01 `PATHCELL_FLAGS` bit readings): `0x03=1,483,949` walkable (`0x01|0x02`), `0x05=1,016,226` steep (`0x01|0x04`), `0x11=655,672` closed (`0x01|0x10`), `0x09=62,688` deep liquid (`0x01|0x08`), `0x29=20,663` deep liquid + M2 obstacle, cell stays open (`0x01|0x08|0x20`), `0x19=8,675` deep liquid + closed/hole/WMO (`0x01|0x08|0x10`). 76,463 liquid leaves carry a height; 3,155,847/3,155,847 non-liquid leaves have `0xFFFF`. Leaf ranges cover 178,588/178,588 MPRL records exactly once (permuted control 63.62%). [Receipt](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md) Leaf shape: power-of-two squares in `{1,2,4,8,16,32}`; 256 roots; depth `d` → side `32/2^d`; four fixtures partition the 512×512 grid exactly once. On `14_50`, small leaves (1×1+2×2) have steep-normal fraction 0.1325 vs 0.0023 for large leaves (16×16+32×32), ratio 57.98; shuffled control −0.0001. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md)
- Per-square (2×2-cell) steepness rule: too steep when either ADT triangle has normal Z < `cos 53° = 0.601815` in float32 from corners as stored (sharp in `[0.6018145, 0.601816]`); otherwise walkable. Verified on 14 tiles: 2,795,386/2,795,927 walkable/too-steep cells. Liquid height (`MPRR+0x04`, `i16`) is the mean of the cell's 4 vertices excluding vertices whose own cell is dry, averaged over the leaf's ADT cells, times 4 and **truncated toward zero** (`int(4 * mean)`, NOT `floor` — `floor` gets 13,307/13,322 negative-height leaves wrong; `-1` / `0xFFFF` is a valid `-0.25 yd` liquid height when bit `0x08` is set). MPRR carries no terrain Z; leaf types are classification only: correlations with companion-ADT terrain Z `0x19` 0.0049 (5,277 leaves), `0x29` 0.0002 (17,820 leaves), `0x20` 0 records (standalone leaf type; bit `0x20` occurs only in `0x29`); liquid height vs terrain Z 0.0158 (shuffled 0.0001). [Delta](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-31.md) · [Receipt](../../specs/324-pm4-slack-window-audit/evidence/mprr-z-2026-12-17.md)
- Steep vs terrain signals: MCNR r=-0.0290, terrain mesh r=-0.0240, minimap gradient r=0.1771 (shuffled 0.0001, wrong-tile 0.0159, 131,334,144 samples); walkable vs `_tex0` MCAL/MCLY r=-0.0133 (6,340,608 samples); covered vs `_obj0` placements frac=0.0342 (shuffled 0.0473, wrong-tile 0.0236, 58,338 samples); MPRR steep 10.0249% vs WDL steep 11.9008% (delta −1.8760 pp; 23,606,293 of 131,596,288 covered cells disagree). [Receipt](../../specs/324-pm4-slack-window-audit/evidence/mprr-terrain-signal-2026-12-17.md)
### MPRL — terrain contacts (24 bytes)

| offset | type | meaning |
|---|---|---|
| `0x00` | u32 | `SMPathRef` tile `0xFFFF0000 \| (fileY << 8) \| fileX` (265/265 verified) |
| `0x04` | u32 | `SMPathRef` touched `MSUR` polygon: u30 index + u2 type `2` (surface; `0x8000` is the top of the 30-bit index) |
| `0x08` | f32[3] | position in placement frame |
| `0x14` | u32 | i30 edge ordinal of the touched polygon (`-1` inside) + u2 `0` |
| `0x16` | u16 | `0x3FFF` exactly when `0x14 == -1`, else `0` |

`MPRL 0x00..0x07` is the same eight-byte `SMPathRef` as `MSLK 0x0C..0x13` (tile + u30 index + u2 type `2`), in all 178,588 contacts; `0x14` is `0x3FFFFFFF` (`-1` in 30 bits, u2 `0`) inside a polygon. [2027-01-01 delta](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2027-01-01.md) `PolygonEdgeIndex` is the ordinal of the polygon edge the point lies on; `-1` marks an interior point and `InteriorMarker == 0x3FFF` is its companion sentinel. Controlled local test: 88.10% nearest-edge agreement vs 26.16% shuffled on one 7,120-record denominator; 2,406/2,406 interior markers. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2e-mprl-0x14-2026-12-06.md) `MPRL` height is a local terrain sample: median error 0.202 yd, 80.8% within 1 yd, 9.51% cell coverage. [Receipt](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase4d-mprr-adt-terrain-receipt.md)
### MDBH / MDBI / MDBF — destructible building payloads

Present essentially on tile `00_00`. `MDBH` holds a building count (10); for each building, `MDBI` (one `MODF` uniqueId) and three `MDBF` (alternate WMO paths: damaged, destroyed, rebuilding) appear as **sibling chunks after `MDBH`**, not nested inside it. Measured: `MDBI` words are `MODF` uniqueIds 10/10 = 1.0000; all 16 non-empty `MDBF` payloads are WMO path strings (8 exact MODF paths + 8 destruction-state variants); `MDOS.word0 → MDBI` 24/24 = 1.0000. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2z-mdbh-payloads-2026-12-07.md)
### MSHD (32 bytes)

- `0x00` (`s1`), `0x04` (`height`), `0x08` (`s0`): dimensions in whole yards of the placed `MODF` + `MDDF` **drawn** bounding box, clipped horizontally to the tile's float32 border planes (`low = f32(index * f32(1600/3))`, `high = f32(low + f32(1600/3))`; capped at `534`). Height is not clipped. Empty tiles store `(534, 1, 534)` (79/79 without placements). This box is the root of the tile's 8-level k-d tree. `0x0C..0x1C`: zero in 502/502 files. [Delta](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-31.md) · [Receipt](../../specs/324-pm4-slack-window-audit/evidence/mshd-rectangle-2026-12-17.md)
### MDOS / MDSF — destructible state association

`MDOS` is `(u32 MODF uniqueId, u32 state)`; `MDSF` maps `MSUR` index → `MDOS` index (2,684 fits, 0 misses). `MDOS.word0` is a `MODF` uniqueId: all 24 non-empty entries match an `MDBI` value. Measured: `MDSF.word0` addresses a destructible `MSUR` (class `0x10..0x15`) 2,684/2,684 = 1.0000; `MDSF.word1` addresses an `MDOS` record whose word0 is a placement uniqueId 2,684/2,684 = 1.0000; wrong-target 0/2,684; random-state 676/2,684 = 0.2519. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-3a-mdos-mdsf-association-2026-12-07.md)

## Flag tables

### MSUR._0x00 class bits (`PATHSURFACE_FLAGS`)

Distinct from MPRR's `PATHCELL_FLAGS`: indoor floors are walkable without `0x02`. [2027-01-01 delta](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2027-01-01.md)

| Bit | Meaning | Evidence |
|---|---|---|
| `0x10` | WMO surface; classes 16..21 key to a `MODF` row, class 3 is key 0 (M2 doodads) | [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2x-msur-finer-classes-2026-12-07.md) |
| `0x02` | Outdoor; class 18/19 in exterior groups (MOGP `0x8`), class 16/17 in interior groups (`0x2000`) 90–100% | [Upstream check](../../specs/279-decode-pm4-format/evidence/titi-upstream-check-2026-12-27c.md) |
| `0x04` | Floor under **WMO** liquid only; `_0x1C` is the liquid surface height, not the MODF height. Under terrain water no floor has it (1,013 M2 floors on 29 tiles and 12,556 WMO floors >1.5 yd under terrain water lack `0x04`) | [Upstream check](../../specs/279-decode-pm4-format/evidence/titi-upstream-check-2026-12-27c.md) · [2027-01-01 delta](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2027-01-01.md) |
| `0x01` | Tracks WMO group flag `0x8000` (96% class 17, 83% class 19 with the bit vs 21% and 0% without); most likely "counts as outdoors" (inferred: `WMOAreaTable.dbc` `FORCE_OUTDOORS (0x4)` on 201/221 indoor groups with it vs 345/5651 without; column is 0 before 3.0; client does not read it) | [Upstream check](../../specs/279-decode-pm4-format/evidence/titi-upstream-check-2026-12-27c.md) · [2027-01-01 delta](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2027-01-01.md) |
### MSLK._0x00 connection flags ([Receipt](../../specs/279-decode-pm4-format/evidence/phase-2t-mslk-flag-bits-2026-12-07.md))

Bits: `0x01`, `0x02`, `0x04` are mutually exclusive; `0x08` only with `0x02` or `0x04`; `0x10` with any. [2027-01-01 delta](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2027-01-01.md)

| Bit | Meaning | Measured |
|---|---|---|
| `0x01` | fully shared edge | 669,956/669,956 = 1.0000 on-target and collinear, zero separation |
| `0x02` | partly shared collinear edge | 244,470/450,670 = 0.5425 collinear (vs 0.0027 for `0x04`) |
| `0x04` | non-collinear target edge | 145/54,696 = 0.0027 collinear |
| `0x08` | portal height step > 2/3 yd (only with `0x02` or `0x04`) | 84,860/88,465 = 0.9592 higher, mean +1.08 yd |
| `0x10` | destructible building (`MDSF`); with any other bit | all 9,458 intra-tile links with both ends in `MDSF`, none of the other 1,248,104 |
### MPRR leaf type flags (`PATHCELL_FLAGS`)

The MPRR leaf type byte is a bitfield, distinct from MSUR's `PATHSURFACE_FLAGS`. Only six values occur across 616 files. [2027-01-01 delta](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2027-01-01.md)

| Bit | Meaning | Cells |
|---|---|---|
| `0x01` | every cell (`0` tells an inner node) | all |
| `0x02` | walkable | 106,040,327 |
| `0x04` | steep | 13,192,365 |
| `0x08` | deep liquid (> 1.5 yd); then neither `0x02` nor `0x04`, whatever the slope under it | 8,613,181 |
| `0x10` | closed, no way over the ground: under a WMO, in a hole or impassable chunk, or under an M2 on dry ground — **not** "a WMO" (283,157/283,174 dry M2-covered cells are `0x11`; 221,594/221,595 WMO-covered are `0x11`) | 3,779,022 |
| `0x20` | with `0x08` alone: an M2 obstacle in the water, the cell stays open (open counterpart of `0x10`; closed cells are excluded from the contact search, obstructed ones are not) | 119,336 |

| Value | Meaning |
|---|---|
| `0x03` | walkable (`0x01 \| 0x02`) |
| `0x05` | too steep (normal Z < `0.601815` in float32; `0x01 \| 0x04`) |
| `0x09` | deep liquid (> 1.5 yd; `0x01 \| 0x08`) |
| `0x11` | closed: under WMO, ADT hole, impassable chunk (`MCNK` flag `0x2`, working — `53_61`), or M2 on dry ground (`0x01 \| 0x10`) |
| `0x19` | deep liquid + closed (hole / WMO / impassable chunk; `0x01 \| 0x08 \| 0x10`). Holes under deep liquid are `0x19`, **not** `0x29` (all 226 cells on `17_51` and `22_18`, no WMO); impassable chunk under deep liquid → `0x19` (inferred) |
| `0x29` | deep liquid + M2 obstacle in water, cell stays open (`0x01 \| 0x08 \| 0x20`) |

## Corpus

| Measure | Count |
|---|---|
| PM4 files enumerated | 616 |
| structured (non-zero-byte) | 502 |
| with geometry (MSUR) | 309 |
| zero-byte | 114 |
| MSHD.b=1 stubs | 140 |
| PD4 v48 files | 2 |
| MSUR surfaces | 518,092 |
| MSLK records | 1,273,335 |
| resolved MSLK targets | 1,272,221 |
| unresolved (absent target) | 1,114 |
| MPRR nodes | 4,287,660 (3,247,873 leaves, 1,039,787 inner) |
| MPRL contacts | 178,588 |

- No skipped data: all 502 structured files contain exactly the 16 known chunks; 0 unknown signatures, 0 parse diagnostics. [Receipt](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/pm4-anomaly-sweep.md) Slack space: every constant/reserved field is constant across the 502 non-empty files; `uncovered=0` of 177,290,071 bytes; no chunk-size-vs-record-sum mismatches. [Receipt](../../specs/324-pm4-slack-window-audit/evidence/slack-field-audit-2026-12-17.md) · [Receipt](../../specs/324-pm4-slack-window-audit/evidence/chunk-coverage-2026-12-17.md)
- Cross-tile links: 15,773 links target another tile; 1,114 (7.1%) target a tile with no PM4 on disk; 0 out-of-range target indices; 91.0% reciprocal. [Receipt](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/pm4-anomaly-sweep.md) Placement-Z drift: 230,280/271,603 (84.8%) non-zero `MSUR._0x1C` values match a placement Z in the tile or its 8 neighbours within 0.001 yd. [Receipt](../../specs/324-pm4-slack-window-audit/evidence/mprr-z-2026-12-17.md)
- Liquid mismatch: 92,000 liquid leaves across 109 tiles; 79 tiles have companion MH2O, 30 have none. [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/mprr-liquid-height-2026-12-08.md) Split-ADT corpus note: the development map is Cataclysm split-format; the root `development_X_Y.adt` carries MCVT/MCNR only; MCLY/MCAL live in `_tex0.adt` and MDDF/MODF in `_obj0.adt`. [Receipt](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md)

## Recovering data for absent tiles

A PM4 file can reference a tile with **no PM4 and no ADT on disk** (*ghost tile*); its incoming `MSLK` records are *ghost links*. `MSLK+0x0C` names the target tile and `+0x10` the target `MSUR` index. Titi `pm4gen.link_floors` step 7: **"A link to another tile stays without a counterpart (131 of about 2,850 recorded ones have none; within a tile never): each tile was baked on its own."** In `original_development`: 15,773 cross-tile links, **1,114 (7.1%) targeting a tile with no PM4 on disk**, resolving to **59 distinct absent tiles** — 44 with recoverable portal geometry (571 portal polygons), 15 with none. [Upstream check](../../specs/279-decode-pm4-format/evidence/titi-upstream-check-2026-12-27c.md) · [Receipt](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/pm4-anomaly-sweep.md) · [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/ghost-portal-reconstruction-2026-12-08.md)

1. **Portal boundary geometry.** Each incoming cross-tile `MSLK`'s `MspiFirstIndex`/`MspiIndexCount` window selects `MSPI` → `MSPV` vertices in the *source* tile; transforming those portal quads with `Pm4CoordinateService.Pm4LocalToAdtPlacement` places them on the absent tile's boundary in world space. Portals are vertical wall quads (4-index 587,134/587,229 = 0.9998 horizontal dominant normal; planarity within 0.1 yd 0.9998). [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2u-mspv-mspi-path-kinds-2026-12-07.md)
2. **Ground samples and a 257×257 surface.** `MuseumPm4MapMerger.CollectGhostSamples` takes one ground sample per portal polygon (centroid XY + **minimum Z**, since mean/max of a vertical wall are wall tops), builds a 257×257 IDW surface and a second Coons field from the four authored neighbours' exact shared edges. `WriteGhostTile` resolves each vertex by precedence: **neighbour shared edge → tile's own `MH2O` (`liquidZ − 0.5`) → `WL*` body (`wlZ − 0.5`) → portal IDW**, then rebases to each MCNK's base height and byte-patches only `MCVT`/`MCNR`. [Implementation](../../src/core/WowViewer.Core.IO/PM4Terrain/MuseumPm4MapMerger.cs:776) · [Receipt](../../specs/311-epic-donor-map-corpus-regeneration/evidence/ghost-lowres-terrain-source-2026-12-10.md)
3. **Absolute-Z anchors.** `MPRL` ground contacts (`MprlToAdtPlacement`, height in component Y), walkable `MSUR` vertices (`normal.Z ≥ cos 53°`, excluding under-liquid `0x04`), `MSUR+0x1C` placement Z and `MPRR` liquid-leaf height `+0x04` survive in neighbouring PM4 files and project into the absent tile's frame. [Pm4ZAnchorProbe](../../src/core/WowViewer.Core.PM4/Research/Pm4ZAnchorProbe.cs:18) · [T2 receipt](../../specs/325-development-map-terrain-lane/evidence/t2-pm4-z-anchors-2026-12-27.md)

| Recovered datum | Source | Measured result |
|---|---|---|
| Low-res terrain for absent ADT tiles | `MSLK → MSPI → MSPV` portal ground samples + neighbour shared edges | **44/59** absent tiles rebuilt as valid ADTs (269 ADTs incl. 225 neighbour anchors); `adt validate` **269/269**; edge continuity mean \|dZ\| **0.61 yd**, max **1.50 yd**; non-mesh identity 44/44; 15 geometry-less tiles reported, not fabricated. [Receipt](../../specs/311-epic-donor-map-corpus-regeneration/evidence/ghost-portal-adt-2026-12-10.md) |
| Ground-Z sanity check / WDL corroboration | Portal polygon **minimum Z** | Agrees with WDL minimum within 5 yd on **13/44 (30%)** — e.g. `35_40` 0.05 yd, `50_28` 0.11, `31_20` 0.41, `47_16` 0.54; coarse anchor, not a height source. [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/ghost-portal-wdl-2026-12-08.md) |
| Missing `MH2O` liquid surface | `MPRR` liquid-leaf height `+0x04` (quarter yards) | **53,359/54,065 (98.7%)** within 0.25 yd of companion `MH2O`, median miss **0.049 yd**; fills `MH2O` on the 26 tiles with liquid leaves and no `MH2O`. [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/mprr-liquid-height-2026-12-08.md) |
| Object placement Z and identity | `MSUR+0x1C` | **230,280/271,603 (84.8%)** non-zero values match a placement Z in the tile or its 8 neighbours within 0.001 yd; used to fit the Arathi Basin object shift (`40_41`, `41_41`, `41_42`). [Receipt](../../specs/324-pm4-slack-window-audit/evidence/mprr-z-2026-12-17.md) |
| Terrain Z at ground contacts | `MPRL` position (`MprlToAdtPlacement`) | Median error **0.202 yd**, 80.8% within 1 yd vs companion ADT; XY-sampled over 435 paired tiles: **4,918 samples, MAE 1.816 yd**, median +0.179 yd, P10 −2.571 / P90 +2.062. [Receipt](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase4d-mprr-adt-terrain-receipt.md) · [T2 receipt](../../specs/325-development-map-terrain-lane/evidence/t2-pm4-z-anchors-2026-12-27.md) |
| Walkable object-floor Z | `MSUR` vertices with `normal.Z ≥ cos 53°` | 1,272,969 WMO + 655,808 M2 surface anchors; sit above terrain (median +7.12 / +5.01 yd, MAE ~16.3 yd) — coarse upper bound, not a terrain-Z source. [T2 receipt](../../specs/325-development-map-terrain-lane/evidence/t2-pm4-z-anchors-2026-12-27.md) |
| Shared multi-tile region grouping | `MSHD.b` | Shared-rectangle fit **620/657 exact** (0.9437, MAE 10.10) vs 0.7370 shuffled; constant over named tile groups (e.g. `b=974` on `27_38…31_42`). [Receipt](../../specs/324-pm4-slack-window-audit/evidence/mshd-rectangle-2026-12-17.md) |
| Destructible building paths and states | `MDBH`/`MDBI`/`MDBF` + `MDOS`/`MDSF` | 10 `MDBI` words = `MODF` uniqueIds 10/10; 16 non-empty `MDBF` payloads are WMO path strings; `MDSF` → destructible `MSUR` 2,684/2,684 and `MDOS` placement uniqueId 2,684/2,684. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2z-mdbh-payloads-2026-12-07.md) |
| M2/WMO world bounds for object matching | Bit-exact float32 placement matrix + `_obj0` scale bake | 6,174/6,174 tilted corners bit-exact vs an independent transcription of Titi's law; wired into `Pm4MatchSupport` and two sibling supports. [Receipt](../../specs/325-development-map-terrain-lane/evidence/t0-titi-placement-wiring-2026-12-27.md) |

## Still open (field semantics only)

Resolved upstream on 2026-12-29/30/31 ([delta](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-31.md)): `MSHD` (`(s1, height, s0)` clipped MODF+MDDF drawn box), `MSUR._0x10` (plane distance `-((nx*x + ny*y) + nz*z)` / `-((nx*x + nz*z) + ny*y)` in float32), `MSCN` (frame graph points + portal points), and `MPRR` object-cover rules. Resolved upstream on 2027-01-01 ([delta](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2027-01-01.md)): `PATHCELL_FLAGS` bit semantics, `SMPathRef`, MSLK link-flag bit rules, PD4 chunk order and `MVER`, `MOGP 0x8000` ("counts as outdoors", inferred), and MSUR `0x04` as WMO-liquid-only. Remaining genuinely open items:

- Floors under WMO liquid (`0x04`): exact smallest normal Z between `0.14472` (dropped) and `0.29955` (kept); generator uses `0.25`.
- Impassable chunks (`MCNK` flag `0x2`) under deep liquid: `0x19` (inferred; holes under deep liquid are verified `0x19`, not `0x29`).
- Maps placing a single WMO with no terrain: whether baked across tiles and what stands in `MPRR` without ground.
- Vertical extent of stretched `_0x1C == 0` surfaces — neither ground (median 42.10 yd) nor water (median 18.82 yd) explains vertex Z. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2v-stretched-surface-vertical-extent-2026-12-07.md)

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
