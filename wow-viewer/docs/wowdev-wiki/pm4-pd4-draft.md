# PM4 / PD4

Server-side navigation data. PM4 is per ADT tile; PD4 is per WMO. Not read by the game client.

| | PM4 | PD4 |
|---|---|---|
| `MVER` | `12304` (`0x3010`) | `48` (`0x0030`) |
| coordinates | distance-from-origin, tile-independent | object-local, centred near origin |
| chunks | `MVER MPRL MPRR MDBH [MDBI MDBF MDBF MDBF]* MSHD MSPV MSPI MSCN MSLK MSVT MSVI MSUR MDOS MDSF` | `MVER MCRC MSPV MSPI MSCN MSLK MSVI MSVT MSUR` |

PD4 differences: `MSLK` 24 bytes/entry (vs 20), `MSVT` object-local `(y, x, z)` with no `MapOrigin` subtraction, `MSHD` absent, `MCRC` present (`0` in the v48 sample).

`MVER` is a format version, not a build stamp. The PM4 high byte `0x30` is undecoded.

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

### MSUR — walkable surfaces (32 bytes)

| offset | type | meaning |
|---|---|---|
| `0x00` | u8 | class flags: `0x10` WMO surface, `0x02` outdoor, `0x04` floor under WMO liquid, `0x01` Working |
| `0x01` | u8 | vertex count, 3–24 |
| `0x02` | u8 | count of this surface's `MSLK` entries |
| `0x03` | u8 | padding, always `0` |
| `0x04` | f32[3] | unit plane normal |
| `0x10` | f32 | signed plane distance `-dot(normal, v0)` in raw `MSVT` space (99.998% exact) |
| `0x14` | u32 | first index into `MSVI`, window length `0x01` |
| `0x18` | u32 | first index into `MSLK`, window length `0x02` |
| `0x1C` | f32 | WMO MODF `position[1]` (height) for WMO floors; `0.0f` for M2s; on `0x04` WMO liquid floors the liquid surface height |

A surface is a polygon fan over `MSVI[0x14 .. +0x01)` → `MSVT`. Faces = Σ(count − 2). Steepness is an MPRR leaf classification (53°, normal Z < 0.6018), not an MSUR class.

Measured:
- `MSUR._0x00` class is an addressed-topology category: same-class link rates 0.8442–0.9953 vs shuffled 0.2687–0.3117; global 1,259,724/1,272,221 = 0.9902 vs 0.2717 shuffled; placement not supported (MODF-keyed 7,433/518,092 = 0.0143). [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2x-msur-finer-classes-2026-12-07.md)
- MSUR floor vertices vs MCVT: coverage 108,785/366,632 = 0.2967, 129 within 0.1 yd, median 53.31 yd; MPRL vs MCVT: 69,652/178,588 = 0.3900, 1,450 within 0.1 yd, median 24.72 yd. Neither is usable at 0.1 yd. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2w-msur-terrain-height-source-2026-12-07.md)
- MSUR → MSVI / MSLK windows are contiguous and back-to-back: 517,783/517,783 MSVI pairs, 517,783/517,783 MSLK pairs; MSVT first-use order 309/309; 0 gaps. [Receipt](../../specs/324-pm4-slack-window-audit/evidence/msur-window-2026-12-17.md)
- Placement Z vs companion-ADT terrain Z: MSUR `0x1C` medianAbs 15.7929 yd (46/18,895 within 0.1 yd); MODF `position[1]` medianAbs 49.1558 yd (5/255; shuffled 49.1558, wrong-tile 48.6442); MPRL Z − placement Z medianAbs 3.1397 yd (940/18,895). [Receipt](../../specs/324-pm4-slack-window-audit/evidence/mprr-z-2026-12-17.md)
- Stretched `_0x1C == 0` surfaces: neither ground (median 42.10 yd) nor water (median 18.82 yd) explains the vertex Z. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2v-stretched-surface-vertical-extent-2026-12-07.md)

### MSLK — surface adjacency (20 bytes PM4 / 24 bytes PD4)

| offset | type | meaning |
|---|---|---|
| `0x00` | u8 | connection-role flags |
| `0x01` | u8 | zero-based source-polygon edge ordinal |
| `0x02` | u16 | `0` |
| `0x04` | u32 | dense connection id; `MSCN[len(MSUR) + id]` is its portal point |
| `0x08` | i24 | first `MSPI` index; `-1` = no portal |
| `0x0B` | u8 | `MSPI` count (usually 4) |
| `0x0C` | u32 | target tile `0xFFFF0000 | (tileY << 8) | tileX` |
| `0x10` | u16 | target `MSUR` index in that tile |
| `0x12` | u16 | `0x8000` |

Each `MSUR` owns the contiguous run `MSLK[0x18 .. +0x02)`. Same-tile reciprocity 98.76%; cross-tile 91.0% (14,356/15,773); 1,114 cross-tile links target a tile with no PM4 on disk. [Receipt](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/pm4-anomaly-sweep.md) Those dangling links are the entry point for [recovering data for absent tiles](#recovering-data-for-absent-tiles).

Flags: `0x01` fully shared edge (669,956/669,956 = 1.0000 on-target and collinear); `0x02` partly shared collinear (244,470/450,670 = 0.5425); `0x04` non-collinear (145/54,696 = 0.0027); `0x08` higher target (84,860/88,465 = 0.9592, mean +1.08 yd); `0x10` mixed geometry, locality untested. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2t-mslk-flag-bits-2026-12-07.md)

`MSLK._0x0c` upper half is `0xFFFF` in 1,273,335/1,273,335 records. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2y-mslk-upper-half-2026-12-07.md)

### MSPI / MSPV — portal geometry

`MSPI` is a u32 index list into `MSPV` (2,418,205 fits, 0 misses). Portal quads are vertical wall quads: 4-index 587,134/587,229 = 0.9998, 5-index 629/629 = 1.0000, 6-index 11,024/11,024 = 1.0000 have a horizontal dominant normal; planarity within 0.1 yd 0.9998/1.0000/1.0000. Portal-centre reconstruction 447,759/824,318 = 0.5432. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2u-mspv-mspi-path-kinds-2026-12-07.md)

### MSCN — path-graph points

`MSCN.Count == len(MSUR) + distinct(MSLK._0x04)` on 309/309 files. `MSCN[i]` for `i < len(MSUR)` is polygon `i`'s point (68% exact area centroids within 0.02 yd; 96.15% within 1.0 yd of a vertex-average centroid). `MSCN[len(MSUR) + connectionId]` is the connection's portal point. Points are in the `MSVT` frame and are not normals. [Receipt](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md)

### MPRR — terrain quadtree (16-byte nodes)

| offset | type | inner node | leaf |
|---|---|---|---|
| `0x00` | u16 | child 0 (low) | first `MPRL` index |
| `0x02` | u16 | child 0 (high) | low byte = `MPRL` count; high byte = type flags (nonzero → leaf) |
| `0x04` | i16 | child 1 (low) | liquid height in quarter yards; `0xFFFF` on non-liquid |
| `0x06` | u16 | child 1 (high) | `0` |
| `0x08` | u16 | child 2 (low) | first cell x (0..511) |
| `0x0A` | u16 | child 2 (high) | first cell y |
| `0x0C` | u16 | child 3 (low) | last cell x |
| `0x0E` | u16 | child 3 (high) | last cell y |

Inner nodes hold four u32 child node indices (quadrants `(x,y)`, `(x+1,y)`, `(x+1,y+1)`, `(x,y+1)`), all `< N_blk`. Nodes 0..255 are the tile's ADT chunks, each a 32×32-cell square. The tree is minimal by type: a leaf is a maximal aligned square of one type. Liquid height and MPRL membership never cause a split.

Measured: 4,287,660 nodes across 502 files — 3,247,873 leaves, 1,039,787 inner nodes. Leaf types: `3=1,483,949` walkable, `5=1,016,226` too steep, `17=655,672`, `9=62,688` liquid, `41=20,663`, `25=8,675`. 76,463 liquid leaves carry a height; 3,155,847/3,155,847 non-liquid leaves have `0xFFFF`. Leaf ranges cover 178,588/178,588 MPRL records exactly once (permuted control 63.62%). [Receipt](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md)

Leaf shape: variable-size power-of-two squares in `{1,2,4,8,16,32}`; 256 roots; depth `d` → side `32/2^d`; the four measured fixtures partition the 512×512 grid exactly once. On `14_50`, small leaves (1×1+2×2) have steep-normal fraction 0.1325 vs 0.0023 for large leaves (16×16+32×32), ratio 57.98; shuffled control −0.0001. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md)

Leaf type flags: `0x03` walkable, `0x05` too steep, `0x09` liquid; `0x10` covered by object, `0x20` object-in-liquid; combined `0x11`, `0x19`, `0x29`. [Titi Verified for 0x03/0x05/0x09; Working for the rest]

Per-square (2×2-cell) steepness rule: a square is too steep when either of its two ADT triangles has normal Z < cos 53° = 0.6018; otherwise walkable. Verified on 14 tiles: 2,795,386/2,795,927 of the walkable/too-steep cells; Titi 2026-12-17 reports 99.98% on the corpus. Liquid height equals 4 × MH2O height for 534,752/534,786 cells on 14 tiles. [Titi Verified]

Measured — MPRR carries no terrain Z; leaf types are classification only: leaf-type correlations with companion-ADT terrain Z `0x19` 0.0049 (5,277 leaves), `0x29` 0.0002 (17,820 leaves), `0x20` 0 records; liquid height vs terrain Z 0.0158 (shuffled 0.0001). [Receipt](../../specs/324-pm4-slack-window-audit/evidence/mprr-z-2026-12-17.md)

Measured — MPRR steep vs MCNR / terrain mesh / minimap gradient / MCAL/MCLY / object placements: MCNR r=-0.0290 (shuffled -0.0003, wrong-tile -0.0042, 73,400,320 samples); terrain mesh r=-0.0240; minimap gradient r=0.1771 (shuffled 0.0001, wrong-tile 0.0159, 131,334,144 samples); walkable vs `_tex0` MCAL/MCLY r=-0.0133 (6,340,608 samples); covered vs `_obj0` placements frac=0.0342 (shuffled 0.0473, wrong-tile 0.0236, 58,338 samples); MPRR steep 10.0249% vs WDL steep 11.9008% (delta −1.8760 pp; MPRR higher on 176 tiles, WDL higher on 246; 23,606,293 of 131,596,288 covered cells disagree). [Receipt](../../specs/324-pm4-slack-window-audit/evidence/mprr-terrain-signal-2026-12-17.md)

Object cover bit `0x10` (Titi 2026-12-17, working): band/inside rule; ADT holes always covered (3328/3328); IoU 32_23 0.975, 20_38 0.974, 60_1 0.930, 46_52 0.796. Liquid depth open.

### MPRL — terrain contacts (24 bytes)

| offset | type | meaning |
|---|---|---|
| `0x00` | u16 | tile id `(fileY << 8) | fileX` (265/265 verified) |
| `0x02` | i16 | `-1` |
| `0x04` | u16 | index of the touched `MSUR` polygon |
| `0x06` | u16 | `0x8000` |
| `0x08` | f32[3] | position in placement frame |
| `0x14` | i16 | edge ordinal of the touched polygon; `-1` = interior point |
| `0x16` | u16 | `0x3FFF` exactly when `0x14 == -1`, else `0` |

`PolygonEdgeIndex` is the ordinal of the polygon edge the point lies on; `-1` marks an interior point and `InteriorMarker == 0x3FFF` is its companion sentinel. Controlled local test: 88.10% nearest-edge agreement vs 26.16% shuffled on one 7,120-record denominator; 2,406/2,406 interior markers. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2e-mprl-0x14-2026-12-06.md)

Position (Titi 2026-12-17, verified): take the leaf cell whose centre is nearest the polygon's MSCN point; if inside the polygon it is the contact; otherwise drop a perpendicular from it onto the line of the edge it is furthest outside of, not clamped to the segment (98.1% exact on ten clean tiles). Height and existence (working): no contact attaches to a covered leaf (`0x11`); interior points at the ground height of the cell centre, present when the polygon lies 0–1 yd under the ground; edge points at `max(plane, ground)` at the foot, present within a step of the ground (about −1.6 to +1.5 yd); best existence rule Jaccard 0.56. In liquid leaves the contact is on the water surface.

`MPRL` height is a local terrain sample: median error 0.202 yd, 80.8% within 1 yd, 9.51% cell coverage. [Receipt](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase4d-mprr-adt-terrain-receipt.md)

### MDBH / MDBI / MDBF — destructible building payloads

Present essentially on tile `00_00`. `MDBH` holds a building count (10); each `MDBI` holds a building's `MODF` uniqueId; `MDBF` holds alternate WMO paths. Measured: `MDBI` words are `MODF` uniqueIds 10/10 = 1.0000; all 16 non-empty `MDBF` payloads are WMO path strings (8 exact MODF paths + 8 destruction-state variants); `MDOS.word0 → MDBI` 24/24 = 1.0000. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2z-mdbh-payloads-2026-12-07.md)

### MSHD (32 bytes)

- `0x00` (`a`), `0x08` (`c`): clamped at 534 (`ceil(533.333)`) in 502/502 files. Titi 2026-12-17: `a`/`c` follow the object geometry's extent (r = 0.72, about +28 yd margin) and behave like the overlap of a multi-tile rectangle with the tile; `b` is constant over a group of neighbouring tiles (e.g. `b=974` on 27_38…31_42, `b=3262` on 35_42…47_51). No count, span, height or liquid extent explains them. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-3-mshd-2026-10-20.md)
- `0x04`: `1` marks a tile with no surfaces (140 of 193 empty tiles, 0 of 309 with geometry). [Receipt](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/pm4-anomaly-sweep.md)
- `0x0C..0x1C`: zero in 502/502 files. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-3-mshd-2026-10-20.md)
- Measured — the multi-tile rectangle holds: shared-rectangle fit 620/657 exact (0.9437, MAE 10.10) vs shuffled 0.7370 and random 0.4977; named groups (`31_38..31_42` b=974, `30_38` b=974, `27_29_49_50` b=3285) match on a/b/c; `a`/`c` follow geometry (`C~MsvtSpanX r=0.7298`, `A~MsvtSpanY r=0.7242`); `b=1` no-geometry arm 140 tiles. [Receipt](../../specs/324-pm4-slack-window-audit/evidence/mshd-rectangle-2026-12-17.md)

### MDOS / MDSF — destructible state association

`MDOS` is `(u32 MODF uniqueId, u32 state)`; `MDSF` maps `MSUR` index → `MDOS` index (2,684 fits, 0 misses). `MDOS.word0` is a `MODF` uniqueId: all 24 non-empty entries match an `MDBI` value. Measured: `MDSF.word0` addresses a destructible `MSUR` (class `0x10..0x15`) 2,684/2,684 = 1.0000; `MDSF.word1` addresses an `MDOS` record whose word0 is a placement uniqueId 2,684/2,684 = 1.0000; wrong-target 0/2,684; random-state 676/2,684 = 0.2519. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-3a-mdos-mdsf-association-2026-12-07.md)

## Flag tables

### MSUR._0x00 class bits

| Bit | Meaning | Evidence |
|---|---|---|
| `0x10` | WMO surface | Every class 16..21 key matches a MODF row. Class 3 is key 0 (M2 doodads). |
| `0x02` | Outdoor | Class 18/19 in exterior groups (MOGP flag 0x8); class 16/17 in interior groups (0x2000) 90–100%. |
| `0x04` | Floor under WMO liquid | `_0x1C` is the liquid surface height, not the MODF height. |
| `0x01` | Working; tracks WMO group flag 0x8000 | 96% (class 17) and 83% (class 19) with the bit, against 21% and 0% without it. |

### MSLK._0x00 connection flags

| Bit | Meaning | Measured |
|---|---|---|
| `0x01` | fully shared edge | 669,956/669,956 = 1.0000 on-target and collinear, zero separation |
| `0x02` | partly shared collinear edge | 244,470/450,670 = 0.5425 collinear (vs 0.0027 for 0x04) |
| `0x04` | non-collinear target edge | 145/54,696 = 0.0027 collinear |
| `0x08` | higher target | 84,860/88,465 = 0.9592 higher, mean +1.08 yd |
| `0x10` | local WMO-only (meaning open) | mixed geometry; locality not tested |

### MPRR leaf type flags

| Value | Meaning |
|---|---|
| `0x03` | walkable |
| `0x05` | too steep |
| `0x09` | liquid |
| `0x10` | covered by object |
| `0x20` | object-in-liquid |
| `0x11`, `0x19`, `0x29` | combined types |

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

- No skipped data: all 502 structured files contain exactly the 16 known chunks; 0 unknown signatures, 0 parse diagnostics.
- Slack space: every constant/reserved field is constant across the 502 non-empty files; `uncovered=0` of 177,290,071 bytes; no chunk-size-vs-record-sum mismatches. [Receipt](../../specs/324-pm4-slack-window-audit/evidence/slack-field-audit-2026-12-17.md) · [Receipt](../../specs/324-pm4-slack-window-audit/evidence/chunk-coverage-2026-12-17.md)
- Cross-tile links: 15,773 links target another tile; 1,114 (7.1%) target a tile with no PM4 on disk; 0 out-of-range target indices; 91.0% reciprocal.
- Placement-Z drift: 230,280/271,603 (84.8%) non-zero `MSUR._0x1C` values match a placement Z in the tile or its 8 neighbours within 0.001 yd.
- Liquid mismatch: 92,000 liquid leaves across 109 tiles; 79 tiles have companion MH2O, 30 have none.
- Split-ADT corpus note: the development map is Cataclysm split-format; the root `development_X_Y.adt` carries MCVT/MCNR only; MCLY/MCAL live in `_tex0.adt` and MDDF/MODF in `_obj0.adt`.

## Recovering data for absent tiles

A PM4 file can reference a tile that has **no PM4 and no ADT on disk**. We call these *ghost tiles* and their incoming `MSLK` records *ghost links*. This is not a corruption or a slack-space curiosity: it is a deliberate consequence of how PM4 is baked, and it is one of the richest secondary data sources in the corpus.

### Why the references exist

`MSLK+0x0C` names the target tile (`0xFFFF0000 | (tileY << 8) | tileX`) and `+0x10` names the target `MSUR` index in that tile's file. Titi's `pm4gen.link_floors` step 7 states: **"A link to another tile stays without a counterpart (131 of about 2,850 recorded ones have none; within a tile never): each tile was baked on its own."** Cross-tile links are therefore allowed to dangle even in a complete corpus; when the neighbour tile's PM4 is absent from the distribution, its incoming links are the only surviving 3D evidence of that tile's boundary. In the authentic `original_development` corpus: 15,773 cross-tile links, **1,114 (7.1%) targeting a tile with no PM4 on disk**, resolving to **59 distinct absent tiles** — 44 with recoverable portal geometry (571 portal polygons), 15 with none. [Receipt](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/pm4-anomaly-sweep.md) · [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/ghost-portal-reconstruction-2026-12-08.md)

### How specific data is reconstructed

1. **Portal boundary geometry.** For each incoming cross-tile `MSLK`, its `MspiFirstIndex`/`MspiIndexCount` window selects `MSPI` → `MSPV` vertices in the *source* tile. Transforming those portal quads with `Pm4CoordinateService.Pm4LocalToAdtPlacement` places them on the absent tile's boundary in world space. Each portal is a vertical wall quad (4-index 587,134/587,229 = 0.9998 horizontal dominant normal; planarity within 0.1 yd 0.9998). [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2u-mspv-mspi-path-kinds-2026-12-07.md)
2. **Ground samples and a 257×257 surface.** `MuseumPm4MapMerger.CollectGhostSamples` takes one ground sample per portal polygon (centroid XY + **minimum Z**, because the mean/max of a vertical wall are wall tops, not ground), builds a 257×257 IDW surface, and adds a second Coons field from the four authored neighbours' exact shared edges. `WriteGhostTile` resolves each vertex by precedence: **neighbour shared edge → tile's own `MH2O` (`liquidZ − 0.5`) → `WL*` body (`wlZ − 0.5`) → portal IDW**, then rebases to each MCNK's base height and byte-patches only `MCVT`/`MCNR` (MTEX/MCLY/MCAL/MCSH/MH2O/MFBO/MDDF/MODF/MCIN/MHDR stay verbatim). [Implementation](../../src/core/WowViewer.Core.IO/PM4Terrain/MuseumPm4MapMerger.cs:776) · [Receipt](../../specs/311-epic-donor-map-corpus-regeneration/evidence/ghost-lowres-terrain-source-2026-12-10.md)
3. **Absolute-Z anchors from the surviving streams.** `MPRL` ground contacts (`MprlToAdtPlacement`, height in component Y), walkable `MSUR` surface vertices (`normal.Z ≥ cos 53°`, excluding under-liquid `0x04`), `MSUR+0x1C` placement Z, and `MPRR` liquid-leaf height `+0x04` all survive in neighbouring PM4 files and can be projected into the absent tile's frame. [Pm4ZAnchorProbe](../../src/core/WowViewer.Core.PM4/Research/Pm4ZAnchorProbe.cs:18) · [T2 receipt](../../specs/325-development-map-terrain-lane/evidence/t2-pm4-z-anchors-2026-12-27.md)

### Examples of data recovered

| Recovered datum | Source in surviving PM4 / neighbours | Measured result |
|---|---|---|
| **Low-res terrain for absent ADT tiles** | `MSLK → MSPI → MSPV` portal ground samples + neighbour shared edges | **44/59** absent tiles rebuilt as valid ADTs (269 ADTs incl. 225 neighbour anchors); `adt validate` **269/269**; edge continuity mean \|dZ\| **0.61 yd**, max **1.50 yd**; non-mesh identity 44/44; 15 geometry-less tiles reported, not fabricated. [Receipt](../../specs/311-epic-donor-map-corpus-regeneration/evidence/ghost-portal-adt-2026-12-10.md) |
| **Ground-Z sanity check / WDL corroboration** | Portal polygon **minimum Z** | Agrees with WDL minimum within 5 yd on **13/44 (30%)** — e.g. `35_40` 0.05 yd, `50_28` 0.11, `31_20` 0.41, `47_16` 0.54. On the other 31 the portal minimum is far from WDL; it is a coarse anchor, not a height source. [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/ghost-portal-wdl-2026-12-08.md) |
| **Missing `MH2O` liquid surface** | `MPRR` liquid-leaf height `+0x04` (quarter yards) | **53,359/54,065 (98.7%)** within 0.25 yd of companion `MH2O`, median miss **0.049 yd**; fills `MH2O` on the 26 tiles with liquid leaves and no `MH2O`. [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/museum-pm4-terrain-merge-2026-12-08.md) |
| **Object placement Z and identity** | `MSUR+0x1C` (WMO MODF `position[1]`, 0 for M2s) | **230,280/271,603 (84.8%)** non-zero values match a placement Z in the tile or its 8 neighbours within 0.001 yd; used to fit the Arathi Basin object shift (`40_41`, `41_41`, `41_42`). [Receipt](../../specs/324-pm4-slack-window-audit/evidence/mprr-z-2026-12-17.md) |
| **Terrain Z at ground contacts** | `MPRL` position (`MprlToAdtPlacement`) | Median error **0.202 yd**, 80.8% within 1 yd vs companion ADT; XY-sampled over 435 paired tiles: **4,918 samples, MAE 1.816 yd**, median +0.179 yd, P10 −2.571 / P90 +2.062. [Receipt](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase4d-mprr-adt-terrain-receipt.md) · [T2 receipt](../../specs/325-development-map-terrain-lane/evidence/t2-pm4-z-anchors-2026-12-27.md) |
| **Walkable object-floor Z** | `MSUR` vertices with `normal.Z ≥ cos 53°` | 1,272,969 WMO + 655,808 M2 surface anchors; sit systematically above terrain (median +7.12 / +5.01 yd, MAE ~16.3 yd) — a coarse upper bound, not a terrain-Z source. [T2 receipt](../../specs/325-development-map-terrain-lane/evidence/t2-pm4-z-anchors-2026-12-27.md) |
| **Shared multi-tile region grouping** | `MSHD.b` | Shared-rectangle fit **620/657 exact** (0.9437, MAE 10.10) vs 0.7370 shuffled; constant over named tile groups (e.g. `b=974` on `27_38…31_42`). [Receipt](../../specs/324-pm4-slack-window-audit/evidence/mshd-rectangle-2026-12-17.md) |
| **Destructible building paths and states** | `MDBH`/`MDBI`/`MDBF` + `MDOS`/`MDSF` | 10 `MDBI` words = `MODF` uniqueIds 10/10; 16 non-empty `MDBF` payloads are WMO path strings; `MDSF` → destructible `MSUR` 2,684/2,684 and `MDOS` placement uniqueId 2,684/2,684. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2z-mdbh-payloads-2026-12-07.md) |
| **M2/WMO world bounds for object matching** | Bit-exact float32 placement matrix + `_obj0` scale bake | 6,174/6,174 tilted corners bit-exact vs an independent transcription of Titi's law; wired into `Pm4MatchSupport` and two sibling supports. [Receipt](../../specs/325-development-map-terrain-lane/evidence/t0-titi-placement-wiring-2026-12-27.md) |

### Relevance to generating new PM4 files and Line-Of-Sight

**Operator hypothesis (2026-12-27, resolved 2026-12-27c):** these cross-tile recovery data were hypothesized to be what Titi uses to optimize PM4 generation and to explain how Line-Of-Sight is pre-computed in WoWEdit. The first half is **refuted** by Titi's own generator description; the second remains open only at the WoWEdit source level.

**What is actually verified in Titi's `PM4.md`:** the Line-Of-Sight connection is real, but it belongs to **link generation**, not to a separate WoWEdit mystery. `pm4gen.link_floors` step 5 ("Line of sight") requires the middle of each portal (float32 summed from last corner to first) to be in clear sight of **both** polygons' graph points **0.33 yd up**; collision faces block from both sides (WMO ray slack `0.01`, M2 `0.000001`), terrain does not; WMO faces are tested in model space through the placement's inverse matrix, and the client uses the same `NTempest::Intersect(ray, triangle, tolerance)` test. Step 7 then bakes each tile independently, which is exactly why cross-tile links can dangle. [Upstream snapshot](../../specs/279-decode-pm4-format/evidence/PM4-upstream-2026-12-27.md:218)

**Practical consequence (confirmed against the five fully documented tiles `32_23`, `29_18`, `29_19`, `46_52`, `60_1`):** portal quads and `MPRL` contacts are *boundary constraints* that any newly generated PM4 tile must satisfy to agree with its already-baked neighbours, and the LOS rule determines which links are legal between walkable floors. Our recovered portal/MPRL/MSUR data can therefore be used both to **validate** generated PM4 files against surviving neighbours and to **seed** the link/contact generation for absent tiles. The comparison previously listed as required has **already been run by Titi** via `pm4diff.py X_Y FILE`: all links of a tile's floors are right on the five tiles with none too many (`46_52` directed links lost/too many 0/0 collinear and 0/0 gap with all rules together), and whole files match every chunk but MSHD on `32_23`, every chunk but MPRL/MPRR on `29_18`/`29_19`/`46_52` (missing root ADT), and every chunk but MPRR (16 cells) on `60_1`; 15 collinear + 33 gap links remain lost on the five tiles, 4 polygons absent. **Titi's `pm4gen.py` does not consume our recovered absent-tile data**: it rebuilds a tile from the ADT, WMOs and M2s, using only "the floors of the neighbour tiles for the links over the border" (upstream line 881). The one genuinely open question is whether WoWEdit's own LOS pre-computation calls the same routine: PM4.md is the reference for WoWEdit's Pathing view (`WowEdit/Source/App/WowEditPathing.{h,cpp}`) and the client shares `NTempest::Intersect`, but no source-level identity for WoWEdit's LOS pre-computation is stated; confirming that requires WoWEdit source or binary. [Upstream check](../../specs/279-decode-pm4-format/evidence/titi-upstream-check-2026-12-27c.md)

## Open questions

| Item | Measured status | Receipt |
|---|---|---|
| `MSHD` `a/b/c` exact meaning | shared multi-tile rectangle holds 620/657 exact (0.9437, MAE 10.10) vs shuffled 0.7370 / random 0.4977; named groups match; `a`/`c` follow geometry (r≈0.72); exact meaning still open | [Receipt](../../specs/324-pm4-slack-window-audit/evidence/mshd-rectangle-2026-12-17.md) |
| `MPRR` object-cover bits `0x10`/`0x20` and types `0x11`/`0x19`/`0x29` generation rules | height question closed: leaf types are classification only (0x19 0.0049, 0x29 0.0002, 0x20 0 records; liquid height 0.0158); object-placement enrichment negative (frac=0.0342 vs shuffled 0.0473); generation rules still open | [Receipt](../../specs/324-pm4-slack-window-audit/evidence/mprr-z-2026-12-17.md) · [Receipt](../../specs/324-pm4-slack-window-audit/evidence/mprr-terrain-signal-2026-12-17.md) |
| `MSUR._0x10` exact plane-distance convention | no probe finding recorded | — |
| `MSCN` centroid shifts (~32% of polygon points) and portal-centre reconstruction | portal-centre reconstruction 447,759/824,318 = 0.5432; centroid-shift cause open | [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2u-mspv-mspi-path-kinds-2026-12-07.md) |
| What sets the vertical extent of stretched `_0x1C == 0` surfaces | neither ground (median 42.10 yd) nor water (median 18.82 yd) explains the vertex Z | [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2v-stretched-surface-vertical-extent-2026-12-07.md) |
| `MVER` high byte `0x30` on PM4 | no probe finding recorded | — |
| `MSLK` flag `0x04` and bit `0x10` mechanisms | flag 0x04 non-collinear (0.0027 collinear); bit 0x10 mixed geometry, locality untested | [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2t-mslk-flag-bits-2026-12-07.md) |
| `MSLK._0x0c` upper half | constant 0xFFFF marker supported (1,273,335/1,273,335 = 1.0000); semantic role open | [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2y-mslk-upper-half-2026-12-07.md) |
| Rotation for placement reconstruction | no probe finding recorded | — |
| Whether ground-level `MSUR` surfaces are a further terrain-height source | MSUR floor vertices worse than MPRL (median 53.31 yd vs 24.72 yd); neither usable at 0.1 yd | [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2w-msur-terrain-height-source-2026-12-07.md) |
| M2 placement/scale from PM4 walkable corridors | covered-in-footprint recall 0.6191 vs 0.1035 shuffled-placement and 0.2956 shuffled-label; per-object identity (Q16) unchanged | [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2f-m2-terrain-footprint-2026-12-06.md) |
| Hidden data in constant/reserved fields or inter-chunk slack space | ruled out: every constant field is constant across 502 non-empty files; uncovered=0 of 177,290,071 bytes; no chunk-size mismatches | [Receipt](../../specs/324-pm4-slack-window-audit/evidence/slack-field-audit-2026-12-17.md) · [Receipt](../../specs/324-pm4-slack-window-audit/evidence/chunk-coverage-2026-12-17.md) |
| MPRR steep vs MCNR / terrain mesh / minimap gradient | MCNR r=-0.0290, terrain mesh r=-0.0240, minimap gradient r=0.1771 (shuffled 0.0001, wrong-tile 0.0159); MPRR steep 10.02% vs WDL steep 11.90% (delta −1.88 pp; MPRR higher on 176 tiles, WDL higher on 246) | [Receipt](../../specs/324-pm4-slack-window-audit/evidence/mprr-terrain-signal-2026-12-17.md) |
| MPRR walkable vs MCAL/MCLY; MPRR covered vs object placements | walkable vs `_tex0` MCAL/MCLY r=-0.0133 (6,340,608 samples); covered vs `_obj0` placements frac=0.0342 (shuffled 0.0473, wrong-tile 0.0236) | [Receipt](../../specs/324-pm4-slack-window-audit/evidence/mprr-terrain-signal-2026-12-17.md) |
| MODF placement Z vs ADT terrain Z | medianAbs=49.1558 yd (255 samples; shuffled 49.1558, wrong-tile 48.6442); MSUR 0x1C 15.7929; MPRL Z − placement Z 3.1397 | [Receipt](../../specs/324-pm4-slack-window-audit/evidence/mprr-z-2026-12-17.md) |

## Reproducing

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

# Spec 324 slack/window/MPRR probes
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 slack-field-audit --input <dir> --output <json>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 chunk-coverage --input <dir> --output <json>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 mprr-z --input <dir> --adt-dir <dir> --output <json>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 msur-window --input <dir> --output <json>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 mprr-terrain-signal --input <dir> --adt-dir <dir> --wdl <file> --minimap-dir <dir> --output <json>

# Absent-tile recovery and Z anchors
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4-investigation ghost-portal-wdl --pm4-src <dir> --wdl <file>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4-investigation ghost-portal-adt --pm4-src <dir> --base <dir> --out <dir> [--wdl <file>] [--map development]
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 z-anchors --pm4-dir <dir> --guide-dir <dev-guide-packs/development> [--placements-json <file>] --output <json>
```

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
