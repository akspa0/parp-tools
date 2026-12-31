# PM4 / PD4 — Format Reference

> **2026-12-31 Titi Upstream Authority Update.** Upstream `PM4.md` (239,619 B, SHA-256 `22641B47…33DA`, +338/−138 lines vs 2026-12-28) and `MakePathing.md` (10,400 B, SHA-256 `0378A1D1…78BB`) resolve several items below that were still open in our 2026-12-07 local snapshots: **MSHD** = placed MODF+MDDF drawn bounding box `(s1, height, s0)` clipped to float32 tile border planes (`534, 1, 534` when empty); **MSCN** = frame graph points (`i < len(MSUR)`) + portal points (`len(MSUR) + connectionId`); **MSLK `0x10`** = destructible building (`MDSF`), shared-edge counterpart may be any kind, collinear checks clipped portal corners + square edges (`dot <= 0`), `_Search` capped at `4096`; **MSUR `0x01`** = `MOGP 0x8000`, **`0x04`** = WMO floor under liquid (cut with `0.5 yd` clearance over liquid surface, kept down to ~`0.25` normal Z); **MPRR** steep = `0.601815` f32, `0x11` covers objects/holes/impassable chunks (`MCNK 0x2`), liquid height `i16` = `trunc(4 * mean)` toward zero (`-1` = `-0.25 yd` valid on liquid leaves); placement uses double-precision trig on f32 angles, M2 corner 0 uses `(x+y)+z` on XY and `(y+z)+x` on Z; `MakePathing` reproduces **166/412** development tiles byte-for-byte. All historical local §9.2 receipts below remain preserved verbatim. See [titi-upstream-delta-2026-12-31.md](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-31.md) and [pm4-pd4-draft.md](../wowdev-wiki/pm4-pd4-draft.md).

## What our probes established (2026-12-05/06/07)

Read this first. Every item below has a local §9.2 receipt.

- **MPRR leaves are adaptive, and small leaves are enriched on steep donor normals.** Leaves are power-of-two squares in `{1,2,4,8,16,32}` under 256 roots; four fixtures partition the 512×512 grid exactly once. On `14_50`, small leaves (1×1+2×2) have steep-normal fraction `0.1325` vs `0.0023` for large leaves (16×16+32×32), ratio `57.98`; shuffled-label control `−0.0001`. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md)
- **`MPRL.PolygonEdgeIndex` is a polygon edge ordinal.** On one 7,120-record denominator, recorded edge points match the nearest polygon edge `4,153/4,714` (`88.10%`) against `1,233/4,714` (`26.16%`) shuffled; `InteriorMarker == 0x3FFF` on `2,406/2,406` interior points; permuted order leaves the rate unchanged. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2e-mprl-0x14-2026-12-06.md)
- **M2/MODF footprints align with PM4 object-covered cells after the MPRR axis convention is applied.** On 10 real tiles, covered-in-footprint recall `0.6191` vs `0.1035` shuffled-placement and `0.2956` shuffled-label; walkable-in-footprint `0.1942` vs `0.2220` shuffled. Placement/scale constraint signal only; Q16 unchanged. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2f-m2-terrain-footprint-2026-12-06.md)
- **Coverage is not complete.** The 2026-12-06 register scores 37 questions: 3 Resolved, 2 Refuted, 17 Partial, 12 Open, 3 operator-blocked. Full PM4 comprehension (SC-005) is withheld. [Receipt](../../specs/279-decode-pm4-format/evidence/coverage-gap-register-2026-12-06.md)
- **The 2026-12-07 upstream adds a two-stage generation reconstruction.** Titi's new `How the generator was built` section (L313–355) states stage 1 merges/cuts walkable WMO triangles **once per model in model coordinates** (shared by every placement), then stage 2 fans from vertex 0, places in float32, cuts under other objects, clips to tile and merges. This is an external claim, not a local receipt; it does not change any Q-row status. [Receipt](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-07.md)
- **The exact collidable face rule is `0x08 OR (0x20 AND NOT 0x04)`, then walkable unit normal z ≥ 0.6.** Implementing it selects `60,904` faces (current rule `290,331`; phase-2O authority arm `12,314`) and produces `30,934` non-degenerate rings against `34,453` PM4 rings (`0.90×`); the near-match rate rises `0.0173 → 0.0915` (`5.3×`). A per-model rigid transform is ruled out: the offset spread is `37.96` yd and applying the fitted translation drops matches `2,829 → 0`. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2p-stage1-face-rule-transform-2026-12-07.md)
- **Stage-1 reconstruction is `partially-answered`, not established.** Reading real WMO source from MPQ archives (`251/251` models), the uncapped run reconstructs `505,990` rings; near-match `4,288/435,806 = 0.0098` vs unmerged baseline `0.0043` and shuffled `0`, positive-self `1.0000`. On the 92-model single-placement fixture with the exact rule, near-match is `2,829/30,934 = 0.0915`. The many-to-many shape audit leaves `16,062/28,105 = 57.15%` of non-matching rings unclassified (over-merge `7.39%`, under-merge `10.47%`, cut remainder `24.61%`, stage-2 `0.38%`). [Receipts](../../specs/279-decode-pm4-format/evidence/phase-2n-stage1-performance-2026-12-07.md), [2R](../../specs/279-decode-pm4-format/evidence/phase-2r-stage1-ring-set-alignment-2026-12-07.md)
- **This client stores WMO chunk tags byte-reversed.** The 3.3.5 WMOs in `H:\CLIENTS\WoW335` carry `REVM`/`PGOM`/`YPOM`/`IVOM`/`TVOM` (reversed `MVER`/`MOGP`/`MOPY`/`MOVI`/`MOVT`) in both loose and MPQ-packed files; a reader that only accepts the forward tags sees zero groups. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2m-stage1-mpq-coverage-2026-12-07.md)
- **MPRR is complete, and the terrain signals are now measured.** All 616 files: 114 empty stubs, 502 exact 512×512 partitions, depth 0–5; leaf `+0x00`/`+0x02` is a validated in-bounds MPRL window; no unexplained hidden bit band. MPRR steep correlates with the minimap's baked shadow (`r = -0.1104` vs controls ~0; steep 19% darker). Cross-tile links recover 59 absent tiles, 44 with portal geometry; the portal minimum Z matches the WDL minimum within 5 yd on 13/44. The WDL+MPRL fallback does not reproduce a real ADT (`r ≈ 0` on the `0_0` Rosetta tile), so a merge must be per chunk against the base. See §4.14. [Receipts](../../specs/306-pm4-mprr-signal-completeness/evidence/museum-pm4-terrain-merge-2026-12-08.md)

---

PM4 is the per-ADT-tile server-side navigation file; PD4 is the per-WMO equivalent. Both are
chunked binary files. This document describes the container, every chunk, the record layouts, the
measured relationships between chunks, the coordinate transforms, the rendering recipe, and the
questions that remain open. Field names follow the current upstream [Titi PM4 reference](https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md) (fetched and diffed 2026-12-07; [delta record](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-07.md); prior 2026-12-06 [check record](../../specs/279-decode-pm4-format/evidence/titi-upstream-check-2026-12-06.md)); current C# property mappings are collected in §9. `[Titi Verified]` marks a claim carrying that label upstream; `[Receipt: …]` marks a local §9.2 receipt. Claims with neither are labelled Working or moved to §7.

**Corpus:** 616 PM4 files (309 non-empty) from the 4.x-era `development` map, plus 2 PD4 files
(`6or_garrison_workshop_v3_snow`, 6.0.1). All figures below were measured on that corpus. A
similarly named field in another format or build does not carry the same meaning.

---

## 1. Container

```c
struct chunk {
  char   fourcc[4];   // reversed ASCII: on-disk "REVM" is logical "MVER"
  uint32 size;        // little-endian payload length, excluding this 8-byte header
  byte   payload[size];
};
```

- Integers are little-endian; floats are 32-bit IEEE-754.
- No alignment padding between chunks.
- The chunk order is:
  `MVER MPRL MPRR MDBH [MDBI MDBF MDBF MDBF]* MSHD MSPV MSPI MSCN MSLK MSVT MSVI MSUR MDOS MDSF`. [Titi Verified on 502/502 files]
- PD4 uses `MVER MCRC MSPV MSPI MSCN MSLK MSVI MSVT MSUR` (`Pd4ResearchReader.cs` does not parse `MSHD`, reads 24-byte `MSLK` records, and swaps `X/Y` when parsing object-local `MSVT`).
- A reader must walk the file by `size`; it must not assume a fixed chunk sequence.
- Unknown signatures are skipped by `size` and their payload retained.

---

## 2. Chunk inventory

| Chunk | Record width | Contents |
|---|---|---|
| `MVER` | 4 | Version word |
| `MCRC` | 4 | PD4-only checksum/placeholder word |
| `MSHD` | 32 | Eight `uint32` header words |
| `MSPV` | 12 | `C3Vector` path/connection vertices |
| `MSPI` | 4 | `uint32` indices into `MSPV` |
| `MSCN` | 12 | `C3Vector` node positions |
| `MSLK` | 20 (24 in PD4) | Surface-adjacency records |
| `MSVT` | 12 | `C3Vector` surface vertices |
| `MSVI` | 4 | `uint32` indices into `MSVT` |
| `MSUR` | 32 | Surface records |
| `MPRL` | 24 | Terrain-intersection points |
| `MPRR` | 16 | Adaptive quadtree blocks over the 512×512 cell grid; leaves own `MPRL` ranges |
| `MDBH` | 4 | Destructible-building count |
| `MDBI` | 4 | Destructible-building index |
| `MDBF` | variable | NUL-terminated filename |
| `MDOS` | 8 | Destructible-building state |
| `MDSF` | 8 | Surface/state association |

---

## 3. Record layouts

### 3.1 `MVER`

```c
uint32_t version;
```

- PM4: `12304` (`0x00003010`) in all 502 structured files.
- PD4: `48` (`0x00000030`).
- The value is constant across the corpus and is a format version, not a build stamp.

### 3.2 `MCRC` (PD4 only)

```c
uint32_t _0x00;   // 0 in version 48
```

### 3.3 `MSHD`

```c
struct {
  uint32_t _0x00;
  uint32_t _0x04;
  uint32_t _0x08;
  uint32_t _0x0c[5];
} header;
```

- `_0x0c[5]` is zero in 502 of 502 files.
- `_0x00` and `_0x08` are clamped world-unit spans, capped at 534 (`ceil(533.333)`, the tile size).
  They saturate on 27.5% of tiles with geometry and 76.2% of empty tiles. Against the tile's geometry
  extents they correlate crossed, in the same axis order as the rest of PM4: `_0x00` vs Y extent
  +0.780, `_0x08` vs X extent +0.847. They are not the extent of any single point stream: against
  `MSCN`, `MSPV` or `MSVT` the median difference is +42 to +96 units. [Receipt: Spec 304 Phase 3](../../specs/279-decode-pm4-format/evidence/phase-3-mshd-2026-10-20.md)
- `_0x04 == 1` marks a tile with no surfaces: 140 of 193 empty tiles, 0 of 309 tiles with geometry.
  Otherwise it has 207 distinct values over 309 geometry tiles, 62 shared by more than one tile. [Receipt: Spec 304 anomaly sweep](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/pm4-anomaly-sweep.md)
- Exact meaning of `_0x00`, `_0x04` and `_0x08` is not closed; next test in §7 (Q21). [Register](../../specs/279-decode-pm4-format/evidence/coverage-gap-register-2026-12-06.md)

### 3.4 `MSPV`

```c
C3Vector msp_vertices[];
```

Path/connection geometry vertices. Same axis order as `MSVT` and `MSCN`.

### 3.5 `MSPI`

```c
uint32_t msp_indices[];   // index into MSPV
```

### 3.6 `MSCN`

```c
C3Vector mscn[];   // positions, not normals
```

- No point has unit length; lengths are coordinate magnitudes.
- `MSCN` is an ordered chain, not a point cloud: consecutive entries sit a median 4.417 apart,
  against 161.247 for a random same-file pair.
- The chain closes into short rings: 6.09% of starts return within 0.5 units in at most 64 steps,
  against 1.79% on a shuffled copy of the same points. Ring lengths decay from three
  (3×7,731; 4×3,308; 5×2,103; 6×1,431; 7×1,002); the shuffled control is flat.
- The rings lie on the mesh, held off it: median 1.245 to the nearest `MSVT` vertex (41.7% within
  1.0), against 50.188 for a random point.
- Population is 2.591 points per `MSUR` surface corpus-wide, inside 1.00–3.58 per file.
- Not a lattice: snap rates against 533.33/33.33/8.33/4.17/2.08/1.0/0.5/0.25 are
  0.287%/0.345%/0.506%/0.732%/1.167%/2.133%/4.119%/8.402%, indistinguishable from the `MSVT`
  control and from chance.
- Per-object node network: 1,886 of 1,895 object groups reference `MSCN`; 1,214 of those (64.4%)
  reference nodes that another group also references. 724 of 1,886 groups have `MSCN` bounds that
  extend beyond their own `MSVT` bounds.
- Not doodad data: the nearest `MSCN` point to a real `MDDF` row has a median of 10.5 units (15.1%
  within 1.0), against a random-point control of 25.2 units (3.3%).
- `MSCN` holds polygon points and portal points; the count identity is Verified 309/309. [Titi Verified]
- Measurements above: [Receipt: Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md) and [Receipt: Spec 279 Phase 5](../../specs/279-decode-pm4-format/evidence/phase-5-open-questions-2026-10-20.md).

### 3.7 `MSLK` — 20 bytes

```c
struct {
  uint8_t  _0x00;              // bitfield; bit 0 = record carries no geometry
  uint8_t  _0x01;              // zero-based source-edge ordinal
  uint16_t _0x02;              // 0
  uint32_t _0x04;              // dense connection id; MSCN[len(MSUR)+id] is its portal point
  int24_t  MSPI_first_index;   // -1 when MSPI_index_count is 0
  uint8_t  MSPI_index_count;
  uint32_t _0x0c;              // tile address; high 16 bits 0xFFFF
  uint16_t msur_index;         // target surface in the addressed tile
  uint16_t _0x12;              // 0x8000
} mslk[];
```

- `_0x00` is a bitfield. Bit 0 means the record carries no geometry: values `0x01` and `0x11` carry
  a wall window 0.0% of the time across 443,882 records; the other eight values carry one 100.0% of
  the time across 386,351. Only 10 of 32 combinations occur, using bits 0–4; bits 1 and 2 never
  co-occur.
- `_0x01` has 19 values. The counts decay like a counter (229,468; 218,771; 211,486; 131,560;
  28,663; 7,336; 1,960; 613; 190; 84; 29; 26; 18; 8; 7; 6; 5; 2; 1). Measured as a zero-based
  source-edge ordinal (§4.3).
- `_0x02` is 0 in every record.
- `_0x04` is a dense connection id shared by the two directions of most links; `MSCN[len(MSUR) + id]` is its portal point. [Titi Verified]
- `_0x0c` is a tile address packed in reverse filename order: for `<map>_<first>_<second>` the
  value is `0xFFFF0000 | (second << 8) | first`. Scored over 1,248,682 links in 305 files with
  diagonal tiles excluded: 98.74%, against a mismatched-tile control of 0.31%; filename order
  scores 0.00%. The high 16 bits are `0xFFFF` in 305 of 305 files. 82.5% of links target the same
  tile, 17.5% an adjacent tile, 0% a more distant tile.
- `_0x12` is constant `0x8000` across 486,819 records.
- Measurements above: [Receipt: Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md) and [Receipt: Spec 279 Phase 5](../../specs/279-decode-pm4-format/evidence/phase-5-open-questions-2026-10-20.md).

> **PD4 (`Pd4ResearchReader.cs`) differences:** In the v48 PD4 sample (`MVER = 48`), `MSLK` records have a **24-byte stride** (`Pd4MslkEntry`: `Flags`, `Unknown01`, `Unknown02`, `Index04`, and four raw `uint32` fields `Field08..Field14`) rather than the 20-byte PM4 layout, `MSHD` is not parsed, and `ParsePd4Msvt` reads `(y, x, z)` into object-local `(x, y, z)`.

### 3.8 `MSVT`

```c
C3Vector msvt[];   // surface vertices
```

Axis order is YXZ. The wiki transform to world space is:

```text
worldPos.y = 17066.666 - position.y
worldPos.x = 17066.666 - position.x
worldPos.z = position.z / 36.0
```

The `/36` converts the internal inch height to yards. The placement join in this repository uses
`z` unscaled and matches authored placements; apply `/36` only when the source data is in internal
inches.

### 3.9 `MSVI`

```c
uint32_t msv_indices[];   // index into MSVT
```

### 3.10 `MSUR` — 32 bytes

```c
struct {
  uint8_t  _0x00;              // class flags: 0x10 WMO, 0x02 outdoor, 0x04 under-liquid floor, 0x01 Working
  uint8_t  _0x01;              // count of indices in MSVI
  uint8_t  _0x02;              // count of MSLK records owned by this surface
  uint8_t  _0x03;              // 0
  float    _0x04;              // normal X
  float    _0x08;              // normal Y
  float    _0x0c;              // normal Z
  float    _0x10;              // signed plane distance
  uint32_t MSVI_first_index;   // first index into MSVI
  uint32_t _0x18;              // first index into MSLK
  uint32_t _0x1c;              // IEEE-754 float, placement Z
} msur[];
```

A surface is a polygon fan over `MSVI[MSVI_first_index .. MSVI_first_index + _0x01)` into `MSVT`.
Polygon sizes are not restricted to triangles; the garrison PD4 is 77% quads.

`_0x00` is a class flag byte. `0x03` marks doodad surfaces: 100.0% of them carry no placement height
(`_0x1c == 0`). `0x10` marks a WMO surface, `0x02` outdoor, `0x04` a floor under WMO liquid, and `0x01`
is Working. In the M2/WMO populations, `0x03` covers 14,489 of 16,338 M2-only surfaces (88.7%) and 57 of 1,961
WMO-only surfaces (2.9%); WMO-only surfaces are dominated by `0x10`–`0x13` (16–19). [Titi Verified for the flag bits]

`_0x1c` is a float. Measured against `MODF`/`MDDF` placement records, it equals the placement's
`Position.Z` bit-exactly for 904 of 966 joined objects (93.58%), median `|Δ| = 0.000000`; a rotated
control matches 2.10%. `_0x1c == 0.0f` is the unattributed bucket (no placement join).

The top byte of the `_0x1c` float is the exponent band: `0x00` for `0.0f`, `0x40`–`0x43` (64–67) for
typical placement heights. Measurements above: [Receipt: Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md) and [Receipt: Spec 304 Phase 3](../../specs/279-decode-pm4-format/evidence/phase-3-mshd-2026-10-20.md).

### 3.11 `MPRL` — 24 bytes

Titi's field names are kept verbatim. [Titi Verified]

```c
struct {
  uint16_t TileId;           // 0x00: tile id (fileY << 8) | fileX
  int16_t  Unk02;            // 0x02: -1 for every point
  uint16_t TouchedMsurIndex; // 0x04: the MSUR polygon touched
  uint16_t Unk06;            // 0x06: 0x8000 for every point
  C3Vector Position;         // 0x08: terrain-contact point; height is Y
  int16_t  PolygonEdgeIndex; // 0x14: polygon edge ordinal; -1 = interior point
  uint16_t InteriorMarker;   // 0x16: 0x3FFF when PolygonEdgeIndex == -1, else 0
} mprl[];
```

- `Position` is the only permuted chunk. Height is component Y; the horizontal pair is Z then X, so
  ADT placement space is `(17066.666 - p.Z, 17066.666 - p.X, p.Y)`. Of the six component orders,
  only this one puts the height inside the terrain range of the cell it sits over: 89.38% of 69,659
  points, median miss 0.000, against a wrong-cell control of 19.27%; the other five score
  0.00%–0.25%.
- `TileId` averages 1.0 distinct value per file, so it is a per-tile value rather than a per-point
  one. Every `TouchedMsurIndex` group has exactly one `TileId`.
- `TouchedMsurIndex` is always `< len(MSUR)`; edge points lie on that polygon's edge and interior
  points lie inside it. [Titi Verified]
- `PolygonEdgeIndex` is the ordinal of the polygon edge the point lies on; `−1` marks an interior
  point. `InteriorMarker == 0x3FFF` exactly on those interior points. The controlled local test gives
  88.10% nearest-edge agreement against 26.16% shuffled on one 7,120-record denominator, with
  2,406/2,406 interior markers. [Receipt: Spec 279 Phase 2E](../../specs/279-decode-pm4-format/evidence/phase-2e-mprl-0x14-2026-12-06.md)

### 3.12 `MPRR` — 16 bytes

```c
struct {
  uint16_t pair0Low;   // leaf: first MPRL index; inner node: child block index 0
  uint16_t pair0High;  // low byte: MPRL count; high byte: node type/flags (0 = inner node)
  uint16_t pair1Low;   // leaf: liquid height in quarter yards (0xFFFF when absent); inner node: child 1
  uint16_t pair1High;  // leaf: 0; inner node: child 2
  uint16_t minX;       // leaf: inclusive cell bound; inner node: child 3
  uint16_t minY;
  uint16_t maxX;
  uint16_t maxY;
} mprr[];
```

The byte at `+0x03` (high byte of `pair0High`) is the node type: `0` marks an inner node
whose four low words are child block indices; any non-zero value marks an `MprrLeaf`. A leaf carries an
`MPRL` range plus an inclusive rectangle on the 512×512 cell grid. Liquid leaves set bit `0x08` and
store a quarter-yard height at `+0x04`; non-liquid leaves store `0xFFFF` there. See §4.7 for the
measured structure.

### 3.13 Destructible-building family

```c
uint32_t m_destructible_building_count;          // MDBH
uint32_t m_destructible_building_index;          // MDBI
char     m_destructible_building_filename[];     // MDBF, NUL-terminated
struct { uint32_t m_destructible_building_index; uint32_t destruction_state; } mdos[];  // MDOS
struct { uint32_t msur_index; uint32_t mdos_index; } mdsf[];                            // MDSF
```

`MDBH` is followed by `count` `MDBI` records and three `MDBF` records per `MDBI`. `MDSF` links a
surface to a destruction state: 2,684 fits, 0 misses. `MDSF` + `MDOS` together give a per-surface
destruction state, i.e. a mechanism for swapping which surfaces are walkable as world state changes.
The family is present on essentially one tile in this corpus, so treat it as unrepresentative.

---

## 4. Measured relationships

### 4.1 `MSUR` owns two windows

```text
MSVI window: MSVI[MSUR.MSVI_first_index .. + MSUR._0x01)  -> MSVT polygon
MSLK window: MSLK[MSUR._0x18          .. + MSUR._0x02)    -> adjacency records
```

- All 517,783 consecutive surface pairs satisfy `_0x18[i] + _0x02[i] == _0x18[i+1]`.
- The window lengths sum to all 1,273,335 `MSLK` records: 100% coverage, zero overruns.
- Reading `_0x18` as an index into `MSCN` overruns 6,240 times and covers 93.52%.
- Wrong lengths taken from `_0x01` or `_0x00` fit only 22.25% and 8.46%.

### 4.2 `MSLK` addresses a target tile and surface

```text
targetTileX      = MSLK._0x0c & 0xFF
targetTileY      = (MSLK._0x0c >> 8) & 0xFF
targetSurface    = MSLK.msur_index
target           = map[targetTileX, targetTileY].MSUR[targetSurface]
```

- Same-tile addressed links: 1,257,562 of 1,257,562 are reciprocal.
- Cross-tile links: 15,773, of which 14,659 resolve; 1,114 address files absent from the corpus.
- References outside a present addressed tile: 0.
- The upper half of `_0x0c` is `0xFFFF` in 1,273,335/1,273,335 records (Spec 279 phase 5); its
  semantic role is not established.

### 4.3 `MSLK._0x01` is a source-edge ordinal

`_0x01` is a zero-based source-polygon edge ordinal for all 1,273,335 records. With the source
vertices in `MSVI`-window order, ordinal `e` selects vertices `e` and `(e + 1) mod count`.

- The selected edge matches the addressed boundary 674,013 times, against 137 for a shifted control
  and 96 for a one-based control.
- For path-bearing records it selects the auxiliary geometry's vertical plane 536,142 of 598,882,
  against 3,120 for a shifted control.

### 4.4 `MSLK._0x00` separates connection roles

- `0x01` and `0x11` carry negative `MSPI_first_index` and track shared polygon boundaries.
- Other values carry nonnegative geometry windows and different boundary behaviour.
- Path-bearing population: 598,882 records — 587,229 four-index windows, 11,024 six-index, 629
  five-index.
- The additional bits are unknown.

### 4.5 `MSLK._0x04` is a dense connection id

`MSLK._0x04` is a dense connection id; `MSCN[len(MSUR) + id]` is its portal point. [Titi Verified]

- The value is shared by the two directions of most links and is dense from 0.
- `MSCN.Count == len(MSUR) + distinct(MSLK._0x04)` in 309/309 files. [Titi Verified]
- Portal points match the portal quad's xy centre within 0.001 yd in Titi's corpus. [Titi Verified]

### 4.6 `MPRL` is the terrain-intersection point layer

- 178,588 points; 177,525 (99.4%) lie inside the PM4 mesh under the measured mapping.
- `Unk02 = -1` and `Unk06 = 0x8000` for every point. [Titi Verified]
- Each record is a terrain leaf → object polygon connection: `TileId` names the tile,
  `TouchedMsurIndex` the polygon, `PolygonEdgeIndex`/`InteriorMarker` the contact kind. [Titi Verified]
- Edge points lie on the polygon edge; interior points lie inside it at the ground height or on the
  water surface. [Titi Verified]
- `MPRL` points are a separate stream from `MSPV` path vertices: 0.8% within 0.1 and 13.1% within 1.0.

### 4.7 `MPRR` is an adaptive quadtree over `MPRL`

`MPRR` is a sequence of fixed 16-byte blocks (§3.12). Two block kinds matter:

- **Inner node** (`+0x03 == 0`): four child block indices in the low words of each pair.
- **`MprrLeaf`** (`+0x03 != 0`): first `MPRL` index, `MPRL` count, type flags, optional quarter-yard
  liquid height, and an inclusive `min/max` rectangle on the 512×512 cell grid.

Measured on the development corpus:

- 3,247,873 leaves and 1,039,787 inner nodes (Spec 304 Phase 0 Exp M1); every leaf bound is
  ordered and inside 0..511.
- 178,588/178,588 `MPRL` records are covered exactly once by leaf ranges — zero gaps, zero
  overlaps (Exp M2).
- Leaf rectangles are power-of-two squares in {1,2,4,8,16,32} cells; the tree is a forest of 256
  roots (one per 32×32 MCNK-sized chunk), depth `d` mapping to side `32/2^d`. On four fixtures the
  leaves partition the 512×512 grid exactly once (area 262,144, max coverage 1) — Spec 279 T022.
- On `development_14_50`, small leaves (1×1+2×2) have steep-normal fraction 0.1325 vs 0.0023 for
  large leaves (16×16+32×32), ratio 57.98; shuffled-label control −0.0001. Companion ADTs are
  absent for `33_38`/`42_49`, so this correlation is untested there.
- `MPRR` supplies classification and quarter-yard liquid height only; it has no ground Z. Ground
  elevation comes from donor ADT `MCVT`, else WDL, else `MPRL` contacts (Spec 304 Phase 4D).

Receipts for the measurements in this section:
[phase0-forensic-receipt.md](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md),
[phase-2d-mprr-adaptive-quadtree-2026-12-05.md](../../specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md),
[phase4d-mprr-adt-terrain-receipt.md](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase4d-mprr-adt-terrain-receipt.md).

Receipts for §4.8–§4.12: [Spec 270 evidence](../../specs/270-pm4-object-association-ledger-and-placement/evidence/), [Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md) and [Spec 304 Phase 4D](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase4d-mprr-adt-terrain-receipt.md).

### 4.8 M2 and WMO surface populations

Working backwards from `_obj0.adt` placements (`MDDF` = M2, `MODF` = WMO), a surface covers a
placement when the placement origin is inside its projected polygon or within 0.05 of its boundary.

| Measure | M2 (`MDDF`) | WMO (`MODF`) |
|---|---|---|
| Authored placements | 59,544 | 1,116 |
| Covered by at least one surface | 12,147 (20.4%) | 883 (79.1%) |

Of 308,892 surfaces: 16,338 cover an M2 origin only, 1,961 a WMO origin only, 218 both, 290,375
neither.

| Surface population | Surfaces | `_0x1c == 0` | `_0x00 == 3` | Dominant `_0x00` |
|---|---|---|---|---|
| M2-only | 16,338 | 14,489 (88.7%) | 14,489 (88.7%) | 3 |
| WMO-only | 1,961 | 57 (2.9%) | 51 (2.6%) | 16–19 |
| Both | 218 | 110 | 110 | mixed |
| Neither | 290,375 | 98,162 (33.8%) | 96,516 (33.3%) | 18 |

`_0x1c == 0` is the unattributed bucket, and it is predominantly M2-only surfaces. It is not a
per-object identity: only 12.8% of zero surfaces cover an authored M2 origin.

Connection kinds also separate: `_0x00` values 17/18/20/26/28 occur on WMO-only surfaces and on
zero M2-only surfaces; 1/2/4/12 are M2-leaning. `MSUR._0x02 == 0` is M2-leaning; 9/10 are
WMO-leaning.

### 4.9 The merged M2 mesh is not separable by decoded fields

The M2 population has 112,818 surfaces in 170 tiles. No decoded structural feature partitions it
into individual placed objects:

| Test | Result |
|---|---|
| Topological components | 22,286; 14,777 cover 0 origins, 4,775 cover 1, 2,734 cover 2+ |
| Multi-origin components | 734 same-model, 2,000 mixed-model |
| Largest component | 1,023 surfaces, 133 origins, 7 model paths |
| `MSVT` vertex sets | 4,289 disjoint, 6,576 share vertices |
| `MSUR` index ranges | 1,295 disjoint, 9,570 overlap |
| `MSUR._0x03` | 0 for all 112,818 M2 surfaces |
| `MSLK._0x04` | 1,895 placements single-valued, 7,315 multi-valued |

The merge is genuine. Per-object M2 ownership inside the merged mesh is unknown.

### 4.10 Object groups join to authored models

Joining each `_0x04` group to the nearest authored ADT placement (411 files with placements, 29,164
groups):

| Nearest placement distance | Groups |
|---|---|
| ≤ 1 | 518 (1.8%) |
| ≤ 5 | 9,402 (32.2%) |
| ≤ 10 | 8,019 (27.5%) |
| ≤ 25 | 7,415 (25.4%) |
| > 25 | 3,662 (12.6%) |

Adding a class-consistency check (the ground-surface class must match the model's `.M2`/`.WMO`
class):

| Result | Groups |
|---|---|
| Consistent (≤ 25 units, class match) | 19,991 (68.5%) |
| Inconsistent (≤ 25 units, class mismatch) | 5,363 (18.4%) |
| No match within 25 units | 3,662 (12.6%) |

Aggregating consistent groups per model gives a ranked list of 895 models. The top entries:

| Model | Groups | Mean points | Mean surfaces | Distance range |
|---|---|---|---|---|
| `WINTERSPRINGROCK01.M2` | 931 | 3.1 | 2.2 | 0.4–19.3 |
| `SHADOWMOON_OVERHANGROCK_SMALL_02.M2` | 753 | 5.2 | 3.1 | 2.8–25.0 |
| `STONETREELOG02.M2` | 618 | 2.7 | 6.8 | 0.6–15.6 |
| `OM_BONES_02.M2` | 567 | 3.0 | 3.0 | 1.4–21.1 |
| `BONEWALL_01.M2` | 479 | 2.4 | 2.1 | 3.9–24.1 |
| `HUMANTWOSTORY.WMO` | 394 | 4.3 | 4.7 | 0.8–24.4 |
| `FARM.WMO` | 296 | 4.7 | 5.7 | 3.2–24.1 |
| `STABLE.WMO` | 283 | 2.1 | 3.4 | 2.2–13.4 |

### 4.11 Terrain and placement recovery

`MPRL` points are terrain contacts, so they are terrain height samples at known positions. Scored
against 105 tiles that still have mesh:

| Source | n | Median error | p90 | Within 1.0 |
|---|---|---|---|---|
| `MPRL` height | 69,648 | 0.202 | 1.457 | 80.8% |
| Object placement Z | 517 | 5.267 | 109.2 | 20.5% |
| Control: terrain elsewhere in tile | 69,648 | 28.192 | 131.4 | 7.7% |

Coverage is the limit: `MPRL` samples 9.51% of a tile's 256 cells, and objects 1.59%, both clustered
where structures are.

Because `MSUR._0x1c` is bit-identical to `MODF.Position.Z`, an object names a specific placement
row. Over 132 paired tiles and 1,061 objects, 99.6% matched one. Recoverability:

| Field | Recoverability |
|---|---|
| `Position.Z` | exact (join key) |
| `Position.X` / `.Y` | median 1.4–1.6 units, p90 ~21 (control 76/63) |
| `BoundsMax.Z` | median 0.028 units, 62.5% within 1 |
| Other bounds axes | median 2.7–3.7 units |
| `Rotation`, `NameId`, `UniqueId`, `Flags`, `DoodadSet` | not recovered |

`MODF`'s bounding box is the world-space AABB of the already-placed, already-rotated model, so a
valid box can be written without knowing the rotation. The horizontal axes miss by a couple of units
because PM4 holds only collision-relevant geometry. `MODF.Position` is the model origin, not the box
centre, and that offset is a per-asset constant.

`MDDF` is harder: doodads live in the `_0x1c == 0` bucket, which is not split per instance by the
key, so recovering doodad rows requires splitting that bucket by adjacency component first.

### 4.12 The three point streams are not copies

`MSVT`, `MSPV` and `MSCN` are near-identical in size (373,517 / 368,323 / 387,163 over 60 files,
within 5%), but they do not share their points at 0.25 units:

| Pair | Coincidence |
|---|---|
| `MSVT` on `MSPV` | 32.58% |
| `MSPV` on `MSVT` | 43.15% |
| `MSVT` on `MSCN` | 25.05% |
| `MSCN` on `MSVT` | 15.76% |
| `MSPV` on `MSCN` | 19.46% |
| `MSCN` on `MSPV` | 11.84% |

The strongest pair follows from the wall-quad construction: a wall quad stands on a blocked
adjacency edge between two floor surfaces, so 43% of wall vertices land on floor vertices by
construction.

### 4.13 Open-question results (2026-10-20)

Corpus-wide tests for the questions in §7. Counts are over 616 files (502 structured).

| Question | Result | Status |
|---|---|---|
| Q01 `MVER` | 502 files at 12304; 114 zero-byte files at 0 | answered |
| Q02 `MSHD` spans | `_0x00`/`_0x08` vs point-stream spans: r = 0.13–0.26; vs raw placement spans: r = 0.39–0.58 | partial |
| Q03 `MSUR._0x00` | 7 classes: 3 = 184,356 surfaces, all `_0x1c == 0`, mean area 45.9; 16 = 87,243 (mean Z 97.1); 17 = 13,493 (83.9); 18 = 161,359 (81.1); 19 = 71,293 (114.0); 20 = 105; 21 = 243 | answered |
| Q04 normal | 506,626 / 518,092 surfaces match the polygon normal within 5°, median angle 0° | answered |
| Q04 plane distance | `_0x10 = -dot(normal, v0)` in raw MSVT space: 518,080 / 518,092 (99.998%), median error 0 | answered |
| Q05 `_0x1c` | 332,032 nonzero; 196,016 (59.0%) match a placement Z in the same file; 231,383 (69.7%) match one anywhere in the map | partial |
| Q06 `MSLK._0x04` | Dense connection id; `MSCN[len(MSUR)+id]` is its portal point | [Titi Verified] |
| Q07 `MSLK._0x00` | bit 0 = no geometry (flags 1, 17); bit 4 = local/same-tile (flags 17/18/20/26/28 have 0 cross-tile); low family 1/2/4/10/12 is cross-tile | partial |
| Q08 `MSLK._0x0c` upper half | 1,273,335 / 1,273,335 are `0xFFFF` | answered |
| Q09 path kinds | 4-index 587,229 (99.86% coplanar); 5-index 629 (63.8%); 6-index 11,024 (83.8%); 0 Z-dominant in all kinds | answered: all are vertical wall quads |
| Q10 `MSCN` point roles | 378,614 closer to boundary vs 281,007 closer to interior; median boundary 0.304, interior 0.554 | open — next test in §7 |
| Q11 `MPRL.PolygonEdgeIndex` | Polygon edge ordinal with `−1`/`0x3FFF` interior sentinel: 4,153/4,714 (88.10%) recorded edge points match the nearest-edge ordinal vs 1,233/4,714 (26.16%) shuffled control; 2,406/2,406 interior points carry `0x3FFF`. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2e-mprl-0x14-2026-12-06.md) | resolved |
| Q12 `MPRR` | 16-byte adaptive quadtree: 256 roots, power-of-two leaves {1,2,4,8,16,32}, exact 512×512 partition (262,144 cells, 0 gaps/overlaps); 178,588/178,588 `MPRL` records covered once. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md) | resolved |
| Q13/Q14 destructible | MDBH 502, MDBI 10, MDBF 30, MDOS 526, MDSF 2,684; all MDSF indices in range | answered: sparse but consistent |
| Q16 unattributed groups | 17,965 groups: 2,478 one model, 14,053 multi-model, 1,434 none | answered: mostly multi-model |
| Q17 chunk presence | 14 core chunks in 502 files; MDBI/MDBF in 1 file | answered |
| Q18 tall surfaces | 32,567 tall, 9,789 non-Z-dominant (30.1%); 485,525 short, 55,700 non-Z-dominant (11.5%) | answered: 2.6× enrichment, 70% still Z-dominant |
| Q19 no-geometry `MSLK` | 674,453 records; 673,910 (99.9%) resolve to a present target surface; 543 absent | answered |
| Q20 `MSUR` as terrain source | 1,930,146 vertices; 180,588 (9.4%) within 1.0 of an `MPRL` sample; median height error 1.08 | partial: sparse |

### 4.14 Terrain reconstruction, cross-tile recovery and the minimap shadow (2026-12-08)

**MPRR is complete on the whole corpus.** All 616 files: 114 are empty stubs (`blocks = 0`); all 502
with data partition the 512×512 grid exactly (0 gaps, 0 overlaps, square power-of-two leaves). Depth
varies: 288 reach 1×1 (depth 5), 127 depth 4, 11 depth 3, 76 flat depth 0. The format supports 1×1
but not every tile uses it. The leaf's `+0x06`/`+0x07` word is constant zero across 4,287,660 blocks
(padding or an always-"none" sentinel; no non-zero value observed). [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/mprr-subdivision-depth-full-corpus-2026-12-08.md), [hidden-byte](../../specs/306-pm4-mprr-signal-completeness/evidence/mprr-hidden-byte-probe-2026-12-08.md)

**MPRR leaf `+0x00`/`+0x02` is a validated in-bounds MPRL window.** 133,482 non-empty windows, 0
out-of-bounds, lengths 1–22; 3,114,391 count-0 windows are valid empty windows. `MPRL +0x16 ==
0x3FFF` is the interior sentinel on 48,887/178,588 records. [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/mprr-index-sentinel-probe-2026-12-08.md)

**No unexplained hidden bit band.** Every rare-but-non-zero bit in MPRR/MPRL/MSLK maps to a known
field's value range (large child indices, float mantissa, known flags). [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/pm4-rare-bit-probe-2026-12-08.md)

**The MPRR liquid-leaf height is already grounded in Z.** The quarter-yard value at `+0x04` matches
the ADT's `MH2O` liquid surface within 0.25 yd on `53,359/54,065` comparisons (`98.7%`), median miss
`0.049` yd. `WL*` is not needed to ground it; the remaining use is the 26 tiles that have MPRR liquid
leaves but no `MH2O`. [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/mprr-liquid-height-2026-12-08.md)

**The minimap alone does not predict height.** A deterministic least-squares model on minimap
luminance, gradient, local variance and RGB reaches `r = 0.2017` and a mean error of `104.75` yd
against a mean-height baseline of `105.73` yd — a `0.97` yd improvement, i.e. nothing. The minimap
encodes slope shading and object colour, not absolute elevation; it is a residual signal on top of a
real base, not a standalone height source. [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/minimap-height-predictor-2026-12-08.md)

**Ghost tiles are rebuilt from their neighbours' shared edges.** For a tile with no PM4 file, the
four neighbours' edge heights are copied exactly onto the tile boundary and the interior is a
weighted blend of the available edges, so the tile is seamless. Where a neighbour is missing the
tile falls back to its own `MH2O` liquid surface (terrain within ~2.7 yd of liquid), then a `WL*`
body, then the portal IDW. 44 of 59 ghost tiles rebuild; 15 have no link geometry.

**Cross-tile links recover absent tiles.** 1,114 of 15,773 cross-tile `MSLK` links point to 59 tiles
with no PM4 file. Each link's `MspiFirstIndex`/`MspiIndexCount` window selects `MSPI` indices into
`MSPV`; those vertices are the portal wall in the source tile. 44 of the 59 absent tiles have
recoverable portal geometry (571 polygons); 15 are anchor-only links. [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/ghost-portal-reconstruction-2026-12-08.md)

**The portal polygons are vertical walls, so their minimum Z is the ground contact.** Comparing the
portal Z against the WDL for the same tile: per-sample mean within 5 yd on 7/44 tiles, `r >= 0.5` on
11/44, but the tile-level `|portalMin - wdlMin| <= 5 yd` on **13/44 (30%)**. On `35_40` the portal Z
runs `34..423` while the WDL runs `34..51` — the wall bottom is the ground, the top is the wall. On
the other 31 tiles the portal minimum is far from the WDL (up to 258 yd), so the portal points alone
cannot decide the tile Z. [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/ghost-portal-wdl-2026-12-08.md)

**MPRR steep correlates with the minimap's baked terrain shadow.** On 207 tiles that join the
harvested corpus to real PM4 files, `corr(steep, luminance) = -0.1104` mean against `+0.0001`
shuffled and `-0.0125` wrong-tile; mean luminance on steep cells `0.3997` vs `0.4924` non-steep
(19% darker); `143/207` tiles darker; `corr(steep, luminance gradient) = +0.2056`. Real but weak: a
prior, not a reconstruction. [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/mprr-steep-shadow-correlation-2026-12-08.md)

**The WDL+MPRL fallback does not reproduce a real ADT.** Tile `0_0` is a Rosetta stone (its ADT
shipped in every client through ~2011). The real tile is `0..15.2` yd; the WDL tile is `-12..106`
yd; correlation is `0.0000` under every axis flip and transpose, and no WDL tile in the file
correlates above `|r| = 0.0003`. The MPRL points land in-bounds after the frame fix but still do not
correlate (`r = -0.0054`, `meanAbs = 12.975`). The fallback is not a usable terrain base; the WDL is
a different build. [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/museum-pm4-terrain-merge-2026-12-08.md)

**Merging PM4 terrain into a map must be per chunk and against the base.** The Museum's 2,364 ADTs
all carry complete terrain (605,184/605,184 chunks) and 4,075 MDDF + 3,405 MODF on 1,700 tiles; the
616 PM4 tiles carry zero objects. A whole-ADT overlay therefore replaces real terrain for no gain.
The correct merge keeps every base-owned field (MTEX, MMDX/MMID, MWMO/MWID, MDDF/MODF, MCLY/MCAL,
MCSH, MH2O, holes, area ids) and replaces only MCVT/MCNR, with the MPRR relief bounded to ±1.5 yd.
Result: MTEX/MDDF/MODF/MCLY preserved 616/616, `|dZ|` mean 0.61 / max 1.50 yd, 1,704/1,748
Museum-only tiles byte-identical. [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/museum-pm4-terrain-merge-2026-12-08.md)

---

## 5. Coordinates

`MSVT`, `MSPV` and `MSCN` share the same axis order (YXZ). `MPRL` is the only permuted chunk.

```text
MSVT/MSPV/MSCN -> placement: (17066.666 - x, 17066.666 - y, z)
MPRL           -> placement: (17066.666 - z, 17066.666 - x, y)
```

The origin constant is `17066.666`. The `/36` height factor from §3.8 applies when the source data
is in internal inches.

**Raw values are world-space, not tile-local.** `MSVT`/`MSPV`/`MSCN` carry `0..34133` (the whole
map), with raw `Y` running along the tile-X axis and raw `X` along the tile-Y axis. A glTF Y-up
export is `(raw Y, raw Z, raw X)`.

**Placement → tile.** A tile's ADT placement band is
`MapOrigin - (index + 1) * 533.33333 .. MapOrigin - index * 533.33333`. The tile's **second**
filename number bounds placement X and its **first** bounds placement Y. The dense 257×257 lattice
used for terrain work maps as:

```text
placementX = (MapOrigin - tileY * 533.33333) - y * 533.33333 / 256
placementY = (MapOrigin - tileX * 533.33333) - x * 533.33333 / 256
```

Inverting that is how an `MPRL` point or a portal vertex is sampled against a WDL or ADT field. A
frame that mixes a raw `0..34133` axis with a `MapOrigin - raw` axis produces a field that is
uncorrelated with the real terrain — that was a real bug in the fallback resolver, fixed 2026-12-08.

---

## 6. Reader and renderer recipe

### 6.1 Decoding
1. Walk chunks by `fourcc` + `size`; do not assume order.
2. Read `MVER` and reject unknown versions only if you cannot skip unknown chunks.
3. Read `MSVT` and `MSVI`. A surface polygon is `MSVI[MSUR.MSVI_first_index .. + MSUR._0x01)` into `MSVT`.
4. Read `MSUR`. For each surface, the adjacency window is `MSLK[MSUR._0x18 .. + MSUR._0x02)`.
5. Read `MSLK`. Resolve `msur_index` in the tile named by `_0x0c` (low byte X, next byte Y). If the addressed tile is absent, keep the record unresolved; do not substitute the current file.
6. Read `MSPV`/`MSPI`. A record with `MSPI_index_count > 0` owns `MSPI[MSPI_first_index .. + MSPI_index_count)` into `MSPV`; this is the vertical connection geometry. `MSPI_first_index == -1` means open passage.
7. Read `MPRL` and `MPRR`. Group points by `MPRL._0x04`; use `MPRR` as the spatial index.
8. Read `MSCN` as positions, not normals.
9. Read the destructible-building family as `MDBH` count, `MDBI` indices, `MDBF` filenames, `MDOS` state, `MDSF` associations.

### 6.2 Rendering Pipeline
1. **Transform Coordinates (§5):** Map PM4 `MSVT`/`MSPV`/`MSCN` via `(17066.666 - x, 17066.666 - y, z)` and `MPRL` via `(17066.666 - z, 17066.666 - x, y)`. For object-local PD4 (`MSVT` read as `(y, x, z)`), render around `(0, 0, 0)` without `17066.666` subtraction. Apply `glPolygonOffset` (or a small `+Z` bias) to prevent z-fighting with terrain/WMOs.
2. **Triangulate Surfaces & Portals:** Fan each `MSUR` (`IndexCount >= 3`) from `v0` (`(v0, v_i, v_{i+1})`), emit deduplicated perimeter edges (`length <= 64` yd), and build `MSPI`/`MSPV` wall quads separately so they can be colored/toggled independently.
3. **Draw Overlays in Pass 4 (after opaque, liquid, and transparent passes):**
   - Translucent unlit triangle fill (`alpha ~ 0.20`, `Blend(SrcAlpha, OneMinusSrcAlpha)`, `DepthMask(false)`, `CullFace` OFF).
   - `MSCN` boundary polylines/markers, `MSPV` portal markers, and `MPRL` ground-contact pins.
   - Wireframe edges + optional extruded 3D convex-hull footprints (`topZ` down to `baseZ`) + selection/compound bounding boxes, restoring `DepthMask(true)`, `Blend` OFF, and `CullFace` ON.
4. **Coloring & Multi-Tile Compounds:** Color surfaces by `MSUR._0x00` (`0x03` doodad vs `0x10..0x14` floor/roof strata) or quantized-anchor instance cluster (`_0x1C == 0`). Stitch cross-tile hulls via coincident `MSCN` (`<= 0.5` yd), `MSPV`, and `MSLK` links, and preserve semantic hues on selection (`lerp(color, selectionYellow, 0.25)`). See [pm4-pd4-draft.md §7b](../wowdev-wiki/pm4-pd4-draft.md#7b-how-to-render-pm4-and-pd4-data) for `wow-viewer`-specific renderer caveats.

---

## 6a. Post-2026-10-20 Viewer & Reconstruction Findings (Specs 288–303)

Implementation across Specs 288–303 added the following conventions on top of the 2026-10-20 corpus reference. These are implementation facts cited to their specs; they are not runtime, visual or real-client proof:

1. **`MSUR.GroupKey` (`+0x00`) Semantic Classes (`Pm4ColorCodingEngine.cs`, Spec 302)**: Viewer semantic coloring keys off `MSUR.GroupKey` at offset `+0x00` (`0x03` doodad, `0x10` WMO surface, `0x02` outdoor, `0x04` under-liquid floor, `0x01` Working).
2. **Composite Object Identity (`Pm4ObjectIdentity`, Spec 296)**: Because `MSUR._0x1C` (`CK24`) collides whenever distinct objects sit at equal elevation `Z` and merges all doodads into `0.0f`, viewer selection and shape-matching decouple topological components and assign composite `(TileX, TileY, ComponentId)` identity instead of grouping solely by `CK24`.
3. **Top-Surface $Z_{\text{top}}$ Alignment & 3D Footprint Extrusion (`Pm4DirectModelMatcher.cs`, `Pm4FootprintExtruder.cs`, Spec 289)**: For doodad surfaces (`MSUR.GroupKey == 0x03`), placed M2 Z aligns to the walkable top (`posZ = prism.TopZ - modelTopZ * scale`), whereas WMO hulls align to `prism.BaseZ` (`MSUR._0x1C`). Footprint extrusion resolves base Z via `PlacementZ` → mean `MPRL.Z` → bounds fallback → `TopZ - 3.0f`.
4. **`-X` Centroid Calibration & OBB Orientation (`Pm4CentroidCalibration.cs`, Spec 295)**: Asymmetric walkable floor hulls shift `PrismCentroid.X` relative to WMO bounding boxes (measured `-0.773` yd on unrotated `GuardTower_intact.wmo`); `Pm4FootprintExtruder.ComputePrincipalOrientation` uses the 2D OBB midpoint to eliminate vertex-density centroid bias.
5. **Whole-Object & Cross-Tile Compound Assembly (`Pm4SpatialClustering.cs`, `Pm4CompoundObjectService.cs`, Specs 300–303)**: Elevation-sliced hulls assemble into `Pm4CompoundObject` structures and stitch across adjacent tile borders using coincident `MSCN` points (`<= 0.5` yd), `MSPV` portal vertices, and `MSLK` cross-tile links.

---

## 7. Open questions

Results for many of these are in §4.13; the table below keeps the next discriminating test for the
ones that remain open.

| ID | Question | Next test |
|---|---|---|
| Q01 | `MVER` high byte `0x30` on PM4 | Compare independently identified builds |
| Q02 | `MSHD._0x00`/`_0x04`/`_0x08` exact meaning | Header-only controls; span vs content tests |
| Q03 | `MSUR._0x00` finer classes beyond 0x03/0x10–0x15 | Partition consistency against addressed topology |
| Q04 | `MSUR._0x04`/`_0x08`/`_0x0c` normal convention and `_0x10` sign | Compare to raw polygon geometry and rival plane formulas |
| Q05 | `MSUR._0x1c` when it is not a placement Z | Placement Z strongly supported: `1052/1066 = 0.9869` bit-exact on the placement-object arm (external `1057/1061 = 0.9962`, not exactly reproduced), `920/993 = 0.9265` grouped; shuffled-row control `1/993 = 0.0010`; scaled counterexample unchanged, equal-elevation `453/509 = 0.8900`. Bit-0x04 class-20/21 floors carry a liquid height (0/2 placement matches, 6/10 near named heights). Build-drift rival untested (operator-owned). [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2j-msur-placement-z-2026-12-06.md) |
| Q06 | `MSLK` connection-id assignment and flag-4 partner choice | Relate connection ids to portal points and link order with wrong-target controls |
| Q07 | Remaining `MSLK._0x00` bits | Relate each stratum to addressed geometry/back-links |
| Q08 | `MSLK._0x0c` upper half | Inventory all bits; compare present/absent addresses |
| Q09 | `MSPV`/`MSPI` path kinds | Addressed-target contact/plane tests per raw kind |
| Q10 | `MSCN` point roles beyond polygon points and portal points | Distance to nearest `MSUR` edge vs interior with a shuffled-point control |
| Q11 | `MPRL.PolygonEdgeIndex` meaning | Polygon edge ordinal with `−1`/`0x3FFF` interior sentinel; 88.10% nearest-edge agreement vs 26.16% shuffled, 2,406/2,406 interior markers, permuted-order control. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2e-mprl-0x14-2026-12-06.md) |
| Q12 | `MPRR` referent and terminator | 16-byte adaptive quadtree leaves with exact 512×512 partition. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md) |
| Q13 | `MDBH`/`MDBI`/`MDBF` payloads | Inspect complete raw payloads and cross-record relations |
| Q14 | `MDOS`/`MDSF` association rules | Validate both directions with wrong-domain controls |
| Q15 | Authored editor node identity | Identify the screenshot scene and compare point placement/connectivity |
| Q16 | Per-object M2 ownership inside a merged mesh | Test candidate separators against Museum assets and wrong-object controls |
| Q17 | Build/family variation and PD4 differences | Compare fingerprinted independent builds |
| Q18 | What sets the vertical extent of stretched `_0x1c == 0` surfaces | Per-vertex over-water test |
| Q19 | The 34.4% of `MSLK` entries with no adjacency component link | **Refuted** as an MSLK-entry property: not reproducible under six explicit metrics (closest `C_flag1` 0.4383, 9.43 pp away); upstream retracts the figure. Plausible origin is a per-tile **polygon**-level unlinked share (corpus 9.33%, 6/276 tiles ≥34.4%). One-way 1,417 = 1,114 absent-target + 301 metric-definition + 2 genuine asymmetry. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2h-mslk-adjacency-component-2026-12-06.md) |
| Q20 | Whether `MSUR` floor surfaces are a further terrain-height source | Compare to `MPRL` samples |
| Q21 | `MSHD` `a/b/c` exact meaning | Rectangle *description* supported, exact origin still U, leaning COMPUTED: STORED rival refuted in three tested forms (tile-alignment `0.3937`, discrete endpoints `72` distinct over `127`, same-`b` constancy `0.3333`); COMPUTED supported for MSVT/MSCN/ADT-MODF (`r=0.9776/0.9776/0.8471`, wrong-group separation 3.3–13×, `223/242=0.9215` margins within one tile span, median `+28.53 yd`). Three cross-axis correlations reconciled as group-level shared-geometry effects. No byte-level rectangle object located; 19 margin outliers and 2 geometry sources inconclusive. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2i-mshd-rectangle-origin-2026-12-06.md) |
| Q22 | `MPRR` object-cover bits `0x10`/`0x20` and types `0x11`/`0x19`/`0x29` generation rules | Score the band + inside collision rule on tiles with companion ADTs and authored placements, with wrong-object and shuffled-label controls. [Register](../../specs/279-decode-pm4-format/evidence/coverage-gap-register-2026-12-06.md) |
| Q23 | M2 placement/scale from PM4 walkable corridors | Supported as a placement/scale constraint signal; covered-in-footprint recall `0.6191` vs `0.1035` shuffled-placement and `0.2956` shuffled-label; per-object identity (Q16) unchanged. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2f-m2-terrain-footprint-2026-12-06.md) |
| Q24 | Two-stage generation: is stage 1 shared per model in model coordinates? (new 2026-12-07, not in the 2026-12-06 register) | **Partially answered** — stage-1 near-match `0.0098` (uncapped) / `0.0915` (exact-rule fixture) vs `0.0043` baseline; `57.15%` of non-matching rings unclassified. Next: pair-level diagnostic on the unclassified rings and a minimum-PM4-area guard on cut remainder. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2r-stage1-ring-set-alignment-2026-12-07.md) |

On 10 real tiles the object-covered mask aligns with MDDF/MODF footprints under the MPRR cell-axis
convention of §5 (cell x along world −Y, cell y along world −X, cell (0,0) at the largest-world
corner): micro recall `0.6191` vs `0.1035` shuffled-placement and `0.2956` shuffled-label controls;
walkable-in-footprint `0.1942` vs `0.2220` shuffled. This is a spatial-constraint signal, not a
reconstruction or per-object-identity result — Q16 is unchanged. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2f-m2-terrain-footprint-2026-12-06.md)

---

## 8. Parser behaviour

- Every walked chunk's full raw payload is retained alongside typed projections.
- Fixed-record stride remainders produce diagnostics; typed arrays omit trailing bytes.
- `MVER`/`MSHD` project initial words; extra bytes survive only in raw payloads.
- `MDBF` retains one string plus raw length; further strings are not decoded.
- Duplicate scalar chunks use the last value; list chunks append.
- An overrun stops the walk; trailing bytes and parse failures are diagnostics, not exceptions.
- Cross-chunk address/domain validation belongs to a validation layer, not the raw reader.
- PD4 has a separate reader; similar names do not transfer this corpus's semantics.

---

## 9. Proposed names

These are suggestions for the wiki editor. They are not part of the format and are not used as
primary names above.

| Chunk | Wiki name | Proposed name | Current C# Property (`Pm4ResearchChunkModels.cs`) | Basis |
|---|---|---|---|---|
| `MSUR` | `_0x00` | `surface_class` | `GroupKey` | measured 3 for most M2-only, 16–19 for WMO-only |
| `MSUR` | `_0x01` | `msvi_index_count` | `IndexCount` | window length into `MSVI` |
| `MSUR` | `_0x02` | `mslk_index_count` | `AttributeMask` | window length into `MSLK` |
| `MSUR` | `_0x03` | `padding` | `Padding` | always 0 |
| `MSUR` | `_0x04`/`_0x08`/`_0x0c` | `normal` | `Normal` (`X`, `Y`, `Z`) | three floats |
| `MSUR` | `_0x10` | `plane_distance` | `Height` / `PlaneDistance` | float (`-dot(normal, v0)`) |
| `MSUR` | `_0x18` | `mslk_first_index` | `_0x18` | window start into `MSLK` |
| `MSUR` | `_0x1c` | `placement_z` | `PackedParams` | float, bit-exact placement Z |
| `MSLK` | `_0x00` | `flags` | `TypeFlags` | observed bits |
| `MSLK` | `_0x01` | `source_edge_index` | `Subtype` | zero-based source-edge ordinal |
| `MSLK` | `_0x04` | `connection_id` | `GroupObjectId` | dense connection id; `MSCN[len(MSUR)+id]` is its portal point |
| `MSLK` | `_0x0c` | `target_tile` | `LinkId` | low byte X, next byte Y |
| `MSLK` | `msur_index` | `target_msur_index` | `RefIndex` | target surface in the addressed tile |
| `MSLK` | `_0x12` | `system_flags` | `SystemFlag` | `0x8000` in PM4 and PD4 v48 |
| `MPRL` | `_0x00` | `tile_id` | `TileId` | tile id `(fileY << 8) | fileX` |
| `MPRL` | `_0x04` | `touched_msur_index` | `TouchedMsurIndex` | the `MSUR` polygon touched |
| `MPRL` | `_0x14` | `polygon_edge_index` | `PolygonEdgeIndex` | edge ordinal; `-1` = interior point |
| `MPRL` | `_0x16` | `interior_marker` | `InteriorMarker` | `0x3FFF` when `PolygonEdgeIndex == -1`, else `0` |
| `MPRR` | `+0x00` | `mprl_first_index` | `Pair0Low` | leaf: first `MPRL` index; inner node: child 0 |
| `MPRR` | `+0x01` (low) | `mprl_count` | `MprlCount` | leaf: number of `MPRL` records owned |
| `MPRR` | `+0x03` | `node_type_flags` | `HighFlags` | 0 = inner node, non-zero = `MprrLeaf`; bit `0x08` = liquid |
| `MPRR` | `+0x04` | `liquid_height_quarter_yards` | `LiquidHeightQuarterYards` | `0xFFFF` when absent |
| `MPRR` | `+0x08..+0x0f` | `cell_bounds` | `MinX`/`MinY`/`MaxX`/`MaxY` | inclusive 512×512 `MprrLeaf` rectangle |

---

## 10. Notes for the wiki editor

- `MPRL.TileId` has 265 distinct values in this corpus, one per tile.
- `MPRL.Unk02` is `-1` and `Unk06` is `0x8000` for every point in this corpus.
- `MSUR._0x18` is a window start into `MSLK`, with length `MSUR._0x02`; the `MSCN` reading
  overruns 6,240 times.
- `MSUR._0x1c` is an IEEE-754 float holding the placement Z.
- `MSLK.msur_index` is resolved in the tile named by `MSLK._0x0c`.
- `MSLK._0x01` is a zero-based source-edge ordinal.
- `MSLK._0x04` is a dense connection id; `MSCN[len(MSUR)+id]` is its portal point.
- `MPRR` is a quadtree index over `MPRL`, with `MprrLeaf` nodes and inner nodes.
- `MSCN` holds polygon points and portal points.

---

## 11. Sources

- Reader: `src/core/WowViewer.Core.PM4/Services/Pm4ResearchReader.cs`
- Models: `src/core/WowViewer.Core.PM4/Models/Pm4ResearchChunkModels.cs`
- Coordinates: `src/core/WowViewer.Core.PM4/Services/Pm4CoordinateService.cs`
- Structural measurements: `specs/270-pm4-object-association-ledger-and-placement/evidence/`
- Format measurements: `specs/279-decode-pm4-format/evidence/`
- Corpus fingerprint (SHA-256 of sorted `filename:sha256` lines):
  `d6460882861d2ffa0e13db323a8ddf9a8e52705ce8d3c23e74fa1e6a86b8d709`

---

## History

Provenance notes for readers of older artifacts; none is used in the body above.

- **4-byte `MPRR` run framing.** Older artifacts split the payload on `0xFFFF` at offset `+4` into 4-byte records and report `4k+3` run lengths and a `(0, 768)` terminator. The current model is the 16-byte node layout in §3.12. [Receipt: Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md)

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
