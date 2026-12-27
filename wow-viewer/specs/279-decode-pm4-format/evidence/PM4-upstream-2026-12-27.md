# PM4: Blizzard's server pathing files

What PM4 files hold, how each field was established, how the data was built from the ADT, WMO and M2 data, and what
is still unknown. This is the reference for the editor's Pathing view (`WowEdit/Source/App/WowEditPathing.{h,cpp}`)
and for the reference generator (`Tools/PM4Research/pm4gen.py`).

Corpus: the `development` map's server data folder (616 `.pm4` files: 502 with chunks, 309 with object geometry, 388
with terrain), MVER 12304. Compared with the Cataclysm split ADTs of the same map (root, `_obj0`, `_tex0`), which are
**newer than the PM4s**, and with the 3.3.5 client's WMO and M2 files. No PD4 (per-WMO) files and no internal `.dat`
terrain were available.

Labels: **Verified** (measured on the files, figure given), **Working** (what the numbers support, not proven),
**Open** (not known). `Tools/PM4Research/verify.py` rechecks most verified claims (`--quick` takes about a minute); the
rest can be redone with the readers in `pm4lib.py`.

**Working on the generator? Read in this order:**

1. [What is left](#what-is-left): the scores, where the misses are, the work in order.
2. [The rules now](#how-the-data-was-generated): the recipe, then each rule with its evidence.
3. [Ruled out](#ruled-out-do-not-retry): look every idea up there before testing it. Ideas measured on an older pipeline
   are listed by name; their figures are in [the history](../Tools/PM4Research/wmo-floor-history.md).
4. [The toolkit's README](../Tools/PM4Research/README.md): the scripts, the set-up and how to run an experiment.

**Keeping this file:** it states the current rules and numbers only. A rule that wins replaces the old text and the
scores in place; a test that loses gets one short entry under Ruled out (what, result, flag or script). Text a change makes
obsolete moves to the history file. No narratives. The file has CRLF line ends and `docs/` is ignored by Git: stage it with
`git add -f docs/PM4.md`.

## Contents

1. [Overview](#overview), [coordinates](#coordinates), [chunk order](#chunk-order)
2. [Object navmesh](#object-navmesh): [MSUR](#msur-polygons), [MSVT, MSVI and the polygon order](#msvt-msvi),
   [MSLK](#mslk-links), [MSPV, MSPI](#mspv-mspi), [MSCN](#mscn-path-graph-points)
3. [Terrain: MPRR](#terrain-mprr), [ground contacts: MPRL](#ground-contacts-mprl)
4. [Destructible buildings: MDBH, MDBI, MDBF, MDOS, MDSF](#destructible-buildings), [MSHD](#mshd)
5. [How the data was generated](#how-the-data-was-generated): the recipe, [the two stages](#how-the-generator-was-built),
   [comparison sources](#comparison-sources-and-test-objects), [source faces](#source-faces-and-groups),
   [removed floor](#removed-floor), [merging](#merging), [cuts inside floors](#cuts-inside-floors)
   ([the cut](#the-cut), [float32](#cut-float32), [own cut](#own-cut-passes), [cut by other objects](#tile-list),
   [corner pool](#corner-pool)), [M2 floors](#m2-floors), [reference generator](#reference-generator-and-chunk-diff)
6. [What is left](#what-is-left): [the misses](#misses),
   [the work in order](#work), [open questions](#open-questions)
7. [Ruled out: do not retry](#ruled-out-do-not-retry)
8. [Editor support](#editor-support)

## Overview

A PM4 is the server's navigation data for one ADT tile, in two parts:

1. **Object navmesh.** Flat convex polygons (MSUR over MSVT/MSVI) made from the walkable collision triangles of the
   WMOs and M2 doodads, their adjacency links (MSLK) with portal quads (MSPV/MSPI), and the path graph's points (MSCN).
2. **Terrain.** A quadtree of square cells over the tile (MPRR), each cell typed: walkable, too steep, liquid, or
   covered by an object. Terrain heights are **not stored**: they are the ADT's. MPRL holds the points where the
   ground meets an object polygon, which joins the two parts.

## Coordinates

| Data | Stored as | Status |
|---|---|---|
| MSVT, MSPV, MSCN | `(17066.67 - worldX, 17066.67 - worldY, worldZ)`, yards | Verified |
| MPRL position | `(17066.67 - worldY, worldZ, 17066.67 - worldX)`: the frame of the ADT placements (MODF/MDDF `position`) | Verified |
| MSUR plane | `n·p + d = 0` with `p` in the MSVT frame | Verified |
| MPRR grid | 512 × 512 cells a tile, 1.0417 yd (4 per ADT outer-vertex spacing). Cell x runs along the file's x (world −Y), cell y along world −X; cell (0,0) is the tile's corner of largest world X and Y | Verified |
| Tile ids (MSLK 0x0C, MPRL 0x00) | `(fileY << 8) \| fileX`; MSLK's has `0xFFFF` in its high word | Verified |
| File naming | `<map>_<x>_<y>.pm4` is the same tile as `<map>_<x>_<y>.adt` | Verified |

Floats are full precision (no grid quantization).

<a id="placement"></a>**Placement (verified bit for bit; `models.placement_matrix`, `models.place`).** MSVT vertices are the placed vertices. One matrix for WMOs and M2s, upright and tilted, every operation in float32: each of the three angles × 0.017453292, the cosines and sines, then
R = Rz(rot[1]) · Ry(rot[0]) · Rx(rot[2]), written out as (cz sy) sx − sz cx, (cz sy) cx + sz sx and so on, and each number times the [scale](#m2-scales). Stored x, y, z = the row times the vertex + pos[2], pos[0], pos[1]. The products are added **(y + z) + x for a WMO's vertices and for the first corner of an M2's triangle, (x + y) + z for an M2's other two corners** (`place_triangles`: an M2 is placed triangle by triangle, so one vertex can have two heights one float32 step apart, and the corner pool then gives all polygons the first).

- WMOs: 22,849 of 22,889 uncut vertices on the five tiles (60_1 1105 / 1105, against 390 when computed in 64 bit). Tilted ones: heights of 3419 of 3420 vertices of 15 placements, with the M2s' order 2899, (x + z) + y 3054, the angles in 64 bit 3388; x and y right in every order.
- Tilted M2s, order of the sum: 537 corners of whole triangles whose vertex only one walkable triangle uses and where the two orders differ: corner 0 (y + z) + x on 189 of 189, corners 1 and 2 (x + y) + z on 220 of 220 and 127 of 128. With shared vertices the first walkable triangle's corner decides 2971 of 3192. Floors to the bit on ten tiles, all M2 corners (x + y) + z → this: 39_30 2191 → 2404, 46_29 1031 → 1167, 49_39 2854 → 2991, 48_39 2238 → 2380, 43_24 1996 → 2101, 20_38 3070 → 3108, 36_24 2791 → 2822, 46_45 283 → 290, 21_38 415 → 418, 31_23 151 of 151 both.
- Tilted M2s with (x + y) + z: 48,999 of 48,999 corners of 3909 placements in all three coordinates; 67,769 corners of 4543 placements on 136 tiles 97.1% of the heights (the others have another scale, or a corner the pool moved). In 64 bit (until 2026-12-25) heights under 32 yd were right on 61%, with this 92%. The next best orders of the products: (cz sx) sy 3 wrong in x, cz (sy sx) 4; the scale before the products 5; the vertex scaled first instead of the matrix 79% of the heights; the angles in 64 bit 86%.
- Upright M2s with a scale: 15,965 of 15,965 corners whose height is right, 9 wrong with the vertex scaled first.
- Whole tiles, floors to the bit before → after: 39_30 1429 → 2191 of 2437 (found 2388 → 2420), 20_38 2130 → 3070 of 3206 (3139 → 3171), 36_24 2258 → 2791 of 2868 (2818 → 2828), 49_39 2415 → 2854 and 43_24 1802 → 1996 and 48_39 2017 → 2238 with the WMOs' order, 31_23 21 → 101 of 151 (146 → 149), 46_45 257 → 283, 21_38 407 → 415. Wrong cells of the cover: 43_24 965 → 945, 36_24 1101 → 1093, 49_39 704 → 696, 48_39 964 → 967.

<a id="m2-scales"></a>**The scale of an M2 (verified; `models.scale_of`, `pm4lib.bake_scale`)** is `scale / 1024` printed with six decimals and read back as float32: 849 gives 0.829102. With that all 1978 corners are right bit for bit, with the exact quotient
1691 (heights one float32 step off, always up or always down for one scale), with 5 / 7 decimals 1090 / 1693. So the bake took its placements from text. MODF and MDDF positions and turns come out of six decimals unchanged, and the models' vertices were not text (1975).

The Cataclysm `_obj0` does not store the bake's number. It holds the scale rounded to 1/576, written back in 1/1024 and cut to a whole number, `floor(round(s · 9/16) · 16/9)`:

- That gives 59,051 of the 59,544 stored scales of the 502 tiles; the others are all 2057 or more and 1 above such a value.
- The original scales are mostly two-decimal ones cut to 1/1024 (0.56 is 573), and 573 is stored as 572. Of the two-decimal scales 41,480 are stored as the formula says, 295 as the other neighbour.
- `bake_scale` adds the 1 back when the stored number + 1 is a two-decimal scale stored that way: 41 placements on 29_18, 15 on 29_19, 227 on 32_23. Fitted to the file's corners the same scales come out (572.858 → 573.003 for 573).
- Other scales keep the stored number, which may be 1 too small (14,207 placements over the corpus; 44 on 29_18, 1 on 29_19, none on 32_23).

## Chunk order

Verified on 502/502 files:

`MVER MPRL MPRR MDBH [MDBI MDBF MDBF MDBF]* MSHD MSPV MSPI MSCN MSLK MSVT MSVI MSUR MDOS MDSF`

Chunk ids are stored byte-reversed, as in ADTs. MDBI/MDBF appear only on tile 00_00.

## Object navmesh

### MSUR: polygons

32 bytes each.

| Off | Type | Meaning | Status |
|---|---|---|---|
| 0x00 | u8 | class: flag byte, below | Verified |
| 0x01 | u8 | vertex count, 3–24 (10 or fewer in nearly all) | Verified |
| 0x02 | u8 | MSLK count | Verified 309/309 |
| 0x03 | u8 | 0 | Verified |
| 0x04 | f32[3] | unit normal ([frame](#frame)) | Verified, bit for bit |
| 0x10 | f32 | plane distance through **vertex 0** (d = −n·v0; [frame](#frame)) | Verified, bit for bit |
| 0x14 | u32 | first MSVI index | Verified (contiguous) |
| 0x18 | u32 | first MSLK index | Verified (contiguous) |
| 0x1C | f32 | the WMO's MODF `position[1]` (height); 0 for M2s; on bit 0x04 surfaces the WMO liquid's surface height ([made so](#liquid-floors)) | Verified: 1057/1061 bit-exact against the MODF rows of the tile and its neighbours, the other 4 are bit 0x04 |

<a id="frame"></a>**The frame: normal, d and graph point come from one routine (verified bit for bit; `pm4gen.floor_frame`).** Every operation in float32, on the corners [before the vertex pool](#corner-pool):

- **A model triangle nothing was joined to or cut from:** normal (b − a) × (c − a) over its length, |n|² summed (z² + y²) + x²; d = −((nx x + ny y) + nz z) of vertex 0; point ((a + b) + c) × 0.33333. The constant shifts
  the point by 1e-5 of its coordinates. When the tile's border made such a triangle a quad, the frame is still that of its first three corners (130 of 133 such quads on the five tiles).
- **A polygon a merge or a cut made, triangles too:** the triangles (corner i, corner i + 1, **last** corner). Weight = length of the triangle's cross product × (1 / their sum), and the two sums each have their own: **w** with |n|² summed (z² + y²) + x² for the normal, **v** with (x² + z²) + y² for the point. Normal = Σ (unit normal × w), made unit again with
  |n|² summed (x² + z²) + y²; d = −((nx x + nz z) + ny y) of vertex 0; point = Σ (((a + b) + c) × (1/3) × v). <a id="min-cross"></a>**A triangle whose cross product is shorter than 0.001 does not count for the normal,** neither in w's sum nor in the normal's (`MIN_CROSS`); the point counts all. Of 4440 polygons of the corpus with a sliver under 0.05 the two under 0.001 (29_18 msur 285, 0.00062; 29_46 msur 2, 0.00059) have the normal without it, from 0.00226 on 3568 the one with it (403 both). With v for the normal or w for the point as well 5% of the polygons of 4 corners and more are a step off (32_23 1177 points of 1229, 29_19 516 of 538); so the tool had two routines.

On the generator's own floors, bit for bit: points of 4 corners and more 1229 / 1229, 3834 / 3835, 538 / 538, 4770 / 4770 on 32_23, 29_18, 29_19, 46_52, 227 / 235 on 60_1; normals in the table of scores. On the file's polygons (`pm4diff.py --stage mscn`) 1211 of 1229: the others have a corner the pool moved later. It replaced a fit
(Newell normal; centroid of the triangles the merge joined, z right on 81–83%).

Class bits (the same bit set as the MPRR leaf types):

- `0x10`: a WMO surface. Class 3 (key 0) is M2 doodads.
- `0x02`: outdoor: class 18/19 lies in exterior groups (MOGP 0x8) 99–100%, class 16/17 in interior groups 90–100%.
- `0x04`: a floor **under WMO liquid** (the bottom of a WMO's water or slime, where an agent swims); 0x1C is the liquid
  surface (MODF height + MLIQ height: Stormwind's canals 95.474, its moonwell 94.321, the Undead Ziggurat's slime pool).
  The bit is on every surface whose key matches no MODF and on none of the others (1061/1061). Links into the water are ordinary links.
  <a id="liquid-floors"></a>**How it is made (verified on 49_51, 49_28 and 16_37; `pm4gen.wmo_floor_faces`):**
  1. An up-facing face of a WMO is under water when a drawn tile of **its own group's MLIQ** lies more than **1.5 yd** over one of its corners, the depth of the [terrain's liquid](#cell-types). The recorded faces leave 1.494 (not) to 1.602 (is); none of 6195 faces of Stormwind, its harbour and the ziggurat is wrong.
  2. Such a face is **cut at the surface** before the first merge. The part above stays an ordinary face. The part below is a floor with this bit, down to a normal z of at least 0.300 (0.144 is dropped; `WMO_LIQUID_WALKABLE` 0.25 is a guess between them). A part of four corners goes on as one polygon (as two triangles, in any of the 36 ways, 732 of 49_51's 738 polygons at best, for 736).
  3. 0x1C is f32(MODF height + the height of the tile's MLIQ vertex), bit for bit.
  4. Nothing cuts it (cut like the others: 730 on 49_51 for 734). Whether it cuts others is open: no polygon tells.
  5. Its walls end at the surface: that is the top of its [portals](#portals), and as the owner of a link it takes the portal up to 0.5 yd over the surface. The [link's point](#mscn-path-graph-points) is in the middle of the opening.

  | | 49_51 | 49_28 | 16_37 |
  |---|---|---|---|
  | polygons right, before → now | 703 → **736 / 738** | 2790 → **2822 / 2837** | 5010 / 5037 |
  | class and object height | 701 / 703 → **736 / 736** | 2788 / 2790 → **2822 / 2822** | 4994 / 5010 → **5010 / 5010** |
  | shared edges found, their points | 1076 → **1138 / 1138** | 3114 → **3176 / 3176** | points 6824 → **6850 / 6850** |
  | collinear links found, too many | 397, 0 → 441 / 441, 6 | 1952 / 1953, 3 → 1994 / 1997, 7 | 8011, 4 → **8021 / 8026**, 4 |

  The two polygons 49_51 still misses are M2 floors 0.02 yd off (DRAGONBLIGHT_SHARD). Open: three pairs of 49_51 we link and the file does not, 297-29, 295-294 and 335-334, whose flat portal lies on the slope at the waterline. The other tiles with the bit cannot be generated: 14_37, 15_36 and 15_37 have no root ADT here, and those of 34_24 and 34_25 hold no objects today.
- `0x01`: the WMO group's MOGP flag 0x8000. Terrain cells and M2 surfaces always carry it. The generator's class byte (0x10, + 0x02 exterior, + 0x01 for MOGP 0x8000) is right on all 185,776 WMO polygons of the corpus that it reproduces, in 779 groups; no other
  MOGP flag tells the bit.

Walkable means normal z ≥ cos 53° = 0.601815, for objects and terrain alike (lowest polygon normal z 0.60182).

**No polygon is smaller than 0.01 yd² (3D area; verified).** 3 of 518092 are just under (0.0098–0.00996 yd²): the
limit was tested on slightly different coordinates (`pm4gen.MIN_AREA_3D`).

<a id="small-corners"></a>**Joined polygons have no corner with |a × b|² < 0.001 (verified).** a and b are the corner's two edges, so its triangle is over √0.001 / 2 = 0.01581 yd². It is no limit of its own: the [merge](#join-corners) drops the straight
corners of every ring it joins. A polygon that nothing was joined to keeps its small corners: the parts of a cut (29_18 polygons 681, 656, 527 and 1636, the same 5-gon with a 0.012 yd² corner) and whole triangles, which go down to 0.01 yd². Over the
corpus without 22_18, WMO polygons of 4 or more corners have about 4 corners per 5e-5 yd² below the limit and about 20 right above. Tile 22_18 has three quarters of the exceptions (unexplained). Two corpus rings with a small corner are not made (CTFNightElf_A, ElvenDestroyerWreckBack).

**No polygon edge is shorter than 0.1 yd (3D; verified).** 22 of 518092
polygons have one (shortest 0.093 yd: again slightly different coordinates). The writer collapses a shorter edge to its
start vertex, shortest first, then applies the area floor (`pm4gen.finish_polygon`, `MIN_EDGE`; collapsing to the end
instead loses: 32_23 894 against 899).

### MSVT, MSVI

Polygon vertices (vec3) and u32 indices; vertices closer than 10 mm on every axis are one ([the pool](#corner-pool)).

**Layout (verified, 309 files).** MSVI and MSLK windows are back to back in MSUR order. MSVT holds every vertex once,
in order of first use in MSVI; the writer shares vertices by position. The 3.3.5 WMOs number MOVT the same way against
MOVI (1316 of 1316 groups of `World\wmo\Azeroth\Buildings`; `verify.py` 16 / 16 on 32_23), as does the default vertex
remap of Blizzard's Warcraft III stripifier: a Blizzard tool convention.

**MSUR order (verified; `lorder.py` scratch).** The polygons stand as the [tile's one list](#tile-list) ends: the parts that cuts made, the newest first, then the uncut
polygons of the M2s in MDDF order, then those of the WMOs in MODF order, each object's in the order of its merges. A merged polygon stands where its first member does. Our output against
the file, over all reproduced polygons, objects mixed:

| tile | polygons | pairs in the file's order | next polygon in the file's order | next polygon the file's next |
|---|---|---|---|---|
| 32_23 | 1891 | 1.000 | 1.000 | 0.995 |
| 29_18 | 5923 | 0.998 | 1.000 | 0.988 |
| 29_19 | 834 | 0.998 | 1.000 | 0.980 |
| 46_52 | 9090 | 1.000 | 1.000 | 0.991 |
| 60_1 | 1042 | 1.000 | 1.000 | 0.997 |

The order is a check that needs no ring score: before the [tree](#yard-tree) the last column was 0.963 / 0.942 / 0.936 / 0.916 / 0.996.

### MSLK: links

20 bytes each: polygon adjacency.

| Off | Type | Meaning | Status |
|---|---|---|---|
| 0x00 | u8 | link flags (below) | Verified |
| 0x01 | u8 | the owning polygon's edge index (edge `e` to `e+1`) | Verified: on flag-1 links both edge vertices lie on the target, 27823/27823 |
| 0x02 | u16 | 0 | Verified |
| 0x04 | u32 | connection id, dense from 0: the place of the link's point in the pool of such points; `MSCN[len(MSUR) + id]` is the point. The two directions share it when their points are the same | Verified |
| 0x08 | i24 | first MSPI index; −1 = no portal | Verified |
| 0x0B | u8 | MSPI count: 4, sometimes 5–6 | Verified |
| 0x0C | u32 | target tile: `0xFFFF0000 \| y << 8 \| x` | Verified |
| 0x10 | u16 | target MSUR index, in the target tile's file | Verified: 7211/7211 cross-tile flag-1 links share the full edge in the neighbour file; 1114 point to missing tiles |
| 0x12 | u16 | 0x8000 | Verified |

Same-tile links are reciprocal. Links cross objects that touch, and every state of a destructible building links to
its other states.

**Flags (verified geometry, 32_23 and 46_52).** Take the target edge closest to the owner edge's line:

| Flag | meaning | horizontal offset (median, 99th pct) | height step |
|---|---|---|---|
| 0x01 | edge fully shared (reversed), no portal | 0 | 0 |
| 0x02 | collinear within 0.1 yd, partly shared; 2 yd portal quad | 0.001, 0.09 yd | −1.9 to +0.5 yd |
| +0x08 (0x0A, 0x0C) | fewer than two of the portal's corners lie within **2/3 yd** (two feet) of the height of the owner's plane there, over or under it ([how](#step-bit)) | | +0.6 to +1.9 yd |
| 0x04 | not collinear (a gap of 0.3–1.3 yd); never with 2 | 0.29, 1.33 yd | |
| +0x10 | both polygons belong to a destructible building (MDSF lists them): all 9458 links with the bit on 00_00, the only tile with such buildings of 305 checked, and none of its 3362 without | | |

Corpus counts: 0x01 670,499; 0x02 451,195; 0x04 54,724; 0x0A 64,048; 0x0C 23,411; 0x11 3,954; 0x12 4,087; 0x14 393;
0x1A 836; 0x1C 188.

<a id="link-rule"></a>**Which links exist (flags 1, 2, A solved; 4, C mostly; `pm4gen.link_floors`).** Shared edges first. Then every polygon on its own: its collinear links, then its links over a gap, each edge by edge, and on an edge the other polygons [in order](#link-order). For polygon A's edge e and
another polygon B:

1. **Shared edge (1).** Both ends of B's edge are e's ends, reversed, within 10 mm on every axis (the pool's "same point"). No portal. **An edge has one such link** (none of 674,453 in the corpus has two), to the first in the [order](#link-order) of those that have the edge too, and it needs its counterpart: a floor that lies there twice (the bridges of ND_WINTERORC_FORTRESS have their faces double) keeps its links once, and the copy, without a link, [goes](#dropped-polygons).
   The edge e, and the pair of polygons, take no other link; the other polygon's edge f may be shared with a third one.
2. **Collinear (2).** Both ends of B's edge f lie within 0.1 yd of e's plane, measured in float32 as in the [cut](#cut-float32), and f runs against e, however far away: f may lie wholly beside e (recorded up to 44 yd along the line) or over 5 yd higher; the portal alone decides. **3. Over a gap (4).** f is B's edge most opposed to e.
4. The link needs [a portal](#portals) of 4 corners or more. Of several edges the first e that sees its portal counts, and there the f with the largest portal.
5. **Line of sight.** The middle of each portal (A's and B's, summed in float32 **from the last corner to the first**; the link's graph point sums them from the first on) must be in clear sight of **both** polygons' graph points, **0.33 yd up**. Collision faces block from both sides, also one the line only touches with its end (tolerance 0.000001 of its length, `SegmentTest.hit`); terrain does not. A WMO's face blocks up to [0.01 past its edges](#ray-slack), as for the cover; an M2's does not, but [narrow M2s](#not-baked) block too (with 0.01 there the models lose 12 floors of the five tiles; [a model's own links](#dropped-polygons) take its triangles without it, too):
   on lines that pass within 0.0095 outside a face there are 29 recorded links (in a quarter of them) against 3119 refused lines at WMO faces, 377 against 44 at M2 faces. The client has the same test, `NTempest::Intersect(ray, triangle, tolerance)`, with 0.000001 for M2s and in 3.3.5 0.002 for WMOs. **A WMO is asked in its model** (`pm4gen._WmoSight`), like the [cover's rays](#ray-slack): both ends of the line go through the placement's inverse matrix in float32, whose translation has steps of 0.001 to 0.004 yd, and u alone may not pass 1.01 either, as in `NTempest::Intersect`. [How it was found](#sight-tests).
   Pairs refused at 0.33 and not at 1/3 yd: 16 recorded against 110 others (140 tiles); below it recorded ones prevail (between 0.325 and 0.3295 yd 186 against 32). Witness: HELLFIRE_BARRIER.M2, one pair refused in 3 of 44 copies, whose faces block the line up to 0.330 yd and in the others up to 0.325.
6. **Cover (verified).** A gap link is refused when its portal's middle (the mean of the corners, as for the sight) lies in **any portal the polygon has so far**: its shared edges (2 yd tall), its collinear links, the gap links of the edges before. Two tests against each (`pm4gen._covered`):
   - the middle is **less than 0.05 yd off the upright plane of the edge** that portal belongs to (`LINK_COVER_OFF`): the polygon's own edge, as in the [cut](#cut-float32), in float32, also for a collinear portal, which itself stays on the other polygon's edge;
   - it is on the inner side of every side of the portal, or outside by a **cross product of at most 0.01 yd²** (`LINK_COVER_SIDE`), in two axes: z, and that one of x and y in which the edge's plane is wider. A portal seen edge-on there, with no width, holds nothing beside it.
   Both limits are sharp. Five tiles, directed, gap links lost / too many: off the plane 0.048 38 / 29, 0.0495 40 / 17, 0.05 and 0.0505 40 / 15, 0.051 50 / 14; cross product 0.0095 40 / 19, **0.01 40 / 15**, 0.0102 43 / 15, 0.012 47 / 14 (with the edge's plane to the last bit 35 / 13, 0.0095 35 / 17, 0.0102 38 / 13).
7. At the end both directions must have a link (one can be 2 and the other 4), or both go; until then the lone one covers. A link to a shared edge f is nearly always a lone one: its owner takes no link there. It covers all the same (witnesses: TS_TARP_BROKEN01.M2, 29_19 717-720).
   **A link to another tile stays without a counterpart** (131 of about 2,850 recorded ones have none; within a tile never): each tile was baked on its own.

Whole files (`pm4diff.py X_Y FILE`), and 140 tiles of the corpus with the file's own polygons, others by index (unordered pairs: right / missing / extra):

| | collinear | over a gap | one of each |
|---|---|---|---|
| five tiles, links of ours the file lacks | 434 → 123 → 93 → 67 → 37 → 29 → 25 → 19 → 2 → **0** | 1024 → 504 → 313 → 79 → 71 → 37 → 13 → **0** | |
| 140 tiles, before | 150132 / 154 / 1942 | 21739 / 317 / 6902 | 3412 / 86 / 2669 |
| + the slack | 150088 / 198 / 497 | 21752 / 304 / 6656 | 3394 / 104 / 2530 |
| + order and cover | 150062 / 224 / 497 | 21768 / 288 / 3935 | 3314 / 184 / 840 |
| + the eye at 0.33 for 1/3 yd | 150060 / 226 / 417 | 21768 / 288 / 3911 | 3316 / 182 / 838 |
| + f may be shared | 150091 / 195 / 417 | 21826 / 230 / 2235 | 3332 / 166 / 593 |
| + f may lie beside e | 150116 / 170 / 468 | 21827 / 229 / 2242 | 3378 / 120 / 630 |
| + cover by every portal of the polygon | 150101 / 185 / 468 | 21786 / 270 / 1023 | 3365 / 133 / 255 |
| + faces at the line's very end | 150099 / 187 / 433 | 21785 / 271 / 1018 | 3365 / 133 / 242 |
| + the line's end and the cover's sides with a tolerance | 150091 / 195 / 417 | 21784 / 272 / 778 | 3360 / 138 / 137 |
| + the cover against the edge's own plane, sides by the cross product | **150092 / 194 / 417** | **21853 / 203 / 644** | **3405 / 93 / 62** |

On the five tiles 15 collinear and 33 gap links are lost, 4 polygons being absent. (The 140 are the tiles where today's models block at most 1% of the recorded collinear links.) Bit 8 on the recorded portals of the 140 tiles: wrong on 5 of 91,239, all within 1 mm of the limit; counting corners far under the plane as near, as before, on 121. The edge index is right on 99.9%, the portal within 1 cm on 99%.

- **In a model** the same routine decides [which floors stay](#dropped-polygons).
- **The pools are right (verified).** Of several places within 10 mm a corner takes the one [made first](#portal-pool). The few that seemed to choose otherwise (31 of 15,215) had links in another order, which the [depth of the tile's tree](#yard-tree) put right: MSPV, MSPI and MSCN of 29_19 are the file's byte for byte.
- **All links of a tile's floors are right on the five tiles, none too many.** Each step alone, 46_52, directed links lost / too many, collinear and over a gap (12 / 11 and 13 / 8 before): the 0.1 yd in float32 9 / 5 and 10 / 4, the middle summed from the last corner 6 / 6 and 6 / 6, the portal without width 11 / 11 and 12 / 8, the [short sides of a fan](#fan-edge) 10 / 11 and 11 / 6; together 0 / 0 and 0 / 0. The limits again: the sight's slack 0.0099 4 too many, 0.0101 10 lost; the eye 0.0002 yd higher or lower 2 lost; the cover's 0.0495 yd 4 too many, 0.0102 yd² 4 lost. [What was tried](#ruled-links).
- <a id="step-bit"></a>**The step bit (8, verified; `pm4gen._step_up`)** compares a corner's z with the plane's under it, −(((nx x + ny y) + d) / nz), every operation in float32, as the link's graph point has it. On flat floors 2/3 is sharp in the records (0.666664 without the bit, 0.666672 with it). Of 14,621 recorded portals of 4 corners with one near the limit 8 are wrong, corners the pool moved; the distance from the plane over nz as n · q + d 15 (y + z first 18, x + z first 24), in 64 bit 18, from the polygon's first corner 32. It put 46_52 1892-1840 right, whose second lowest corner is 0.66638 yd off in 64 bit.

<a id="link-order"></a>**Order and ids (verified).** In a polygon's window shared edges come first, then the collinear links, then those over a gap, each by edge index (every window of 32_23 and 46_52). Several links on one edge: the targets come leaf by leaf out of the tile's [tree](#yard-tree) over the
owner's box, in a leaf in the order they were made, those that the last merge joined at the end. Neighbouring links of an edge in that order: **all 3966** on the five tiles with the tree 8 levels deep (7 levels 13 wrong, 9 levels 12, leaves of 66 yd 4; the lower index first: about 58–70% right). **The leaves come before the tile:** targets in a neighbour tile stand in the leaf their box gives in the owner's tree, behind the owner's own polygons of that leaf, by index there. Polygons with a link over the border whose links stand in another order (29_18, 29_19, 46_52, 60_1, 47_52, 46_51; 736 polygons): **0** (46_51 with the 7.3.5 box of [its windgust](#mshd), which sets the tree's height; with the 3.3.5 one 1); own tile first and other tiles by index, the rule before, 5; own tile first and leaf by leaf in both 2; the neighbours in the order they were made instead of by index 30. Connection ids are numbered in order of first use along
MSLK (309/309).

<a id="portals"></a>
### MSPV, MSPI

Portal vertices and u32 indices: the upright quad two polygons can pass through, where they do not share a whole edge. 4 to 6 corners. Not collision.

**The portal of edge e of polygon A to edge f of B (verified, `pm4gen._portal`).** Every operation in float32; Sutherland–Hodgman, a corner within **0.01 yd** of a plane on it, the walk starting with the edge from the last corner to the first. **A crossing is reckoned from the corner the walk comes to** (c + (previous − c) t), unlike the [cut's](#cut-float32), which starts at the smaller one: of 741 corners of 46_52 that only one end gives, 713 are the walk's, and both ends agree on 29_18, 32_23 and 29_19, whose heights of 270 to 430 yd hide it:

1. The wall on f: f1, f1 + 2 yd, f0 + 2 yd, f0.
2. **Collinear:** clip by the planes of the edges before and after e only. The result stays where it is, on f. **Over a gap:** clip by the four sides of the rectangle from e to 1.0 yd in front of it: a, b, b − n, a − n in float32, in this order. <a id="rectangle-planes"></a>**Each of these planes goes through the side's two corners and the second one raised by 2 yd** (verified; in the [cut](#cut-float32) and for the planes of the polygon's own edges it is the first one). On a sloping edge the two differ in the normal's last bit: with it all 5912 corners of 46_52's gap portals and their 1453 graph points are the file's, before 5832 and 1434.
3. Clip by A's plane (keep what is above), then by that plane through vertex 0 + 2 yd (keep what is below), distances summed (nx x + ny y) + nz z + d. Both d are made here, −((nx x + nz z) + ny y) at vertex 0; the MSUR's own d of an unmade triangle is summed x, y, z and one step off in some. Floors under WMO liquid: [their walls end at the surface](#liquid-floors).
4. **Over a gap:** move every corner square onto e's plane (the crossing of a 10 yd segment with it). A portal of three corners is no portal.

The planes' own d, corners this clip made bit for bit (with the file's polygons, before the last rules): 681 of 694 on 32_23, 350 of 352 on 29_19, 52 of 56 on 60_1, with the MSUR's d 645, 342, 46; no other corner or sum over 640, 332, 42. The tolerance: corners 3–10 mm beyond a side plane are kept in 153 of
181 cases, farther ones never; for the heights 0.005 / 0.01 / 0.02 yd 1864 / 1872 / 1832 of 1888.

**Every corner is the file's to the bit** on all five tiles.

**Pools.** MSPV holds every corner once, in order of first use in MSPI, whose windows are back to back in MSLK order. A corner within 10 mm on every axis of an earlier one is that one, of several the one <a id="portal-pool"></a>**whose polygon was made first** (its place in the lists of the [cuts](#tile-list), not in the file: the first in the file 25 wrong of 15,472 corners with a choice, 12 on 29_18 and 13 on 46_52; by the polygon's own links 13; made first none), but the portals of one polygon never share corners (all 2776
pairs of equal corners on four tiles belong to one polygon). The points of the connections have the same pool (`pm4gen._PointPool`).

### MSCN: path graph points

Count = `len(MSUR) + number of MSLK connection ids` (309/309).

- `MSCN[i]`, `i < len(MSUR)`: polygon i's point, from the [frame](#frame).
- `MSCN[len(MSUR) + id]`: the connection's point, for the polygon that uses the id first (`pm4gen.portal_point`): the middle of a shared edge, or the mean of the portal's corners in x and y (their float32 sum **divided by n**: 171 of the 172 portals of 5 or 6 corners on four tiles, × 1/n 78, any other order or rounding at most 47; 4 corners cannot tell), z on the polygon's plane
  (−((nx x + ny y) + d) / nz); of a [floor under WMO liquid](#liquid-floors) half-way from the edge's middle to the surface, or the mean of the portal's corners in height too. Bit for bit 10,675 of 10,937 in x and y, z 1868 of 1868 on 32_23 and 60_1.

## Terrain: MPRR

An array of 16-byte nodes forming a quadtree (388 files):

- **Roots.** Nodes 0–255 are the tile's ADT chunks, in rows (node `k` = chunk `(k % 16, k / 16)`, 32 × 32 cells).
- **Inner node.** `u32 child[4]`: quadrants `(x, y)`, `(x+1, y)`, `(x+1, y+1)`, `(x, y+1)`.
- **Leaf:**

| Off | Type | Meaning | Status |
|---|---|---|---|
| 0x00 | u16 | first MPRL index | Verified: the ranges cover every MPRL record once |
| 0x02 | u8 | MPRL count | Verified |
| 0x03 | u8 | type (flags, below); never 0, which tells a leaf from an inner node | Verified |
| 0x04 | i16 | liquid height in quarter yards, `floor(4 × MH2O)`, for types with bit 0x08; 0xFFFF otherwise | Verified |
| 0x06 | u16 | 0 | Verified |
| 0x08 | u16 × 2 | first cell x, y | Verified |
| 0x0C | u16 × 2 | last cell x, y | Verified |

The tree is **minimal by type**: a leaf is a maximal aligned square of one type; liquid height and MPRL never split.
**Builder (verified):** rebuilding from the file's cell types gives identical nodes: 256 roots, then each root's
subtree depth-first, children in quadrant order. MPRL records follow the leaves' depth-first order (502/502).

### Leaf types

| Type | Meaning | Evidence |
|---|---|---|
| 0x03 | walkable ground | the steep rule below |
| 0x05 | too steep | the steep rule below |
| 0x09 | liquid, more than 1.5 yd deep | [the depth rule](#cell-types) |
| 0x29 | deep liquid, the ground under it covered by an M2 | [the cover rule in water](#cover-water). Verified |
| 0x11 | ground covered by an object | the cover rule below |
| 0x19 | deep liquid, the ground under it covered by a WMO | the same; the WMO wins where both cover (128 of 141 cells). Verified |

<a id="cell-types"></a>**One type per 2 × 2 cells, or per cell next to an object (verified).** An ADT cell has four 2 × 2 squares, one per corner, each holding parts of the two ADT triangles that meet at that corner. A square is typed as a whole:

- **steep** when either triangle has normal z < 0.6018 (cos 53°; `pm4lib.quad_min_normal_z`);
- **liquid** when the MH2O surface is more than **1.5 yd** (`WADE_DEPTH`) over the [bake's ground](#bake-ground) in all four cells.

A square with a covered cell is split, and each of its cells is typed by its own triangle (the worse of two on a cell diagonal) and its own depth. Land cells of 32_23, 20_38 and 60_1, wrong in split squares: 0 of 8806 by the cell, 6 by the square; in whole
squares 3 of 695,176 by the square, 950 by the cell. The liquid bit is right in every cell of 32_23 and 46_45. Where the file has water and we have none (20_38 144 cells, 43_24 272, 28_23 1760, 50_14 4544) today's ADT has no MH2O: edited since the bake.

<a id="bake-ground"></a>**The bake's ground (verified; `pm4gen.GROUND_POINTS`, `cell_ground`).** The bake uses one ground height per cell, in float32: the mean of two points of a 5 × 5 lattice over the ADT cell, the cell's two corners whose row + column is even. The 13 such points are each the middle of two of the ADT
cell's vertices (a b top left and right, c d bottom, m inner, rows along the file's y):

| row | column 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| 0 | a | | a b | | b |
| 1 | | a m | | b m | |
| 2 | **b c** (a c) | | m | | b d |
| 3 | | **b m** (c m) | | d m | |
| 4 | c | | **b d** (c d) | | d |

Three points take b for another vertex (in brackets the right one), so the six cells left of the diagonal have a height that is not on the terrain; the ten others have the ADT's height at their centre. Quarters of (a, b, c, d, m) per cell:

| row | column 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| 0 | 3 0 0 0 1 | 2 1 0 0 1 | 1 2 0 0 1 | 0 3 0 0 1 |
| 1 | **1 1 1 0 1** (2 0 1 0 1) | 1 0 0 0 3 | 0 1 0 0 3 | 0 2 0 1 1 |
| 2 | **0 2 1 0 1** (1 0 2 0 1) | **0 1 0 0 3** (0 0 1 0 3) | 0 0 0 1 3 | 0 1 0 2 1 |
| 3 | **0 1 2 0 1** (0 0 3 0 1) | **0 2 0 1 1** (0 0 2 1 1) | **0 1 0 2 1** (0 0 1 2 1) | 0 0 0 3 1 |

Bold: not the terrain's height, which is in brackets. The table was measured first; the lattice gives all 16 cells. Proofs:

- **Contacts** store it: of 6455 interior points of the corpus in the six cells (dry leaves, uneven ground) 6278 have it within 4 mm, 75 the terrain's height; in the other ten 10,487 of 10,947.
- **Liquid:** on 95 of the 100 tiles with shores (the top right squares, which have no wrong corners, do not fit on the other five) the 1.5 yd depth over it gives all four squares of 87,341 shore cells of the ADT, but for 5 squares. With the true height 163 of 2080 bottom left
  squares of 32_23 and 31_22 are wrong.
- **Squares:** the centre of the lower left 2 × 2 cells is the point (3, 1), so the [cover](#object-cover) should ask there at (b + m) / 2, not at the terrain. Of 180 cells on 51 tiles with WMOs where that matters the file agrees with the lattice in 102 and with the terrain in 78, on 10 tiles against 6;
  60_1 46 → 40 cells wrong.
- **Cover** (below): with the true height 32_23 misses 34 covered cells instead of 8, 20_38 54 instead of 20.

<a id="object-cover"></a>**Object cover, bit 0x10 (`pm4gen.object_cover`).** Two tests, for the placed collision triangles of WMOs and of all but the [narrow](#not-baked) M2s:

1. <a id="cover-near"></a>**near** (verified): something of a triangle is left in the square's box, from its lowest ground to 2 yd over its highest, after it is clipped by the box's sides one after the other: x low, y low, x high, y high, bottom, top (`pm4gen._clip_box`; the boxes must touch first; sides of the box in float32, the chunk's halved down). As for the [portals](#portals) a corner **within 0.01 yd of a side is on it**, and a rest that lies wholly on a side counts. What is left of an M2's triangle must reach 0.1 yd over the box's bottom; a WMO's counts from the ground;
2. **inside**: straight up from the ground at a point, the first triangle of some object is met from behind (it faces up). Per object. Of two at one distance [the order of the faces](#first-face) decides. Whether a WMO's triangle faces up is judged
   **in the model, before it is tilted**; an M2's as it is placed. (WMOs as placed: the ships that lie on their side on 43_24, 48_39 and 49_39 639 wrong cells of 0x19 instead of 398; M2s in the model: 20_38 305 → 1197 wrong cells.)

They run **down the quadtree from the chunk**: a square with no triangle near it, tested with its own box, whose centre is not inside is open as a whole; any other square is split. A cell reached at the bottom is covered when it is near or inside. So a square in the
middle of a big roof's shadow is open or covered at once, and the shadow's outline shows the squares.

<a id="cover-water"></a>**Under deep liquid (0x19, 0x29)** the ground is tested the same way, not the water's surface, with one difference: a WMO's triangles that are only *near* split the squares down to 2 × 2 cells, but do not split those and do not cover. So a 2 × 2 square
under water becomes 0x19 only through its centre and its cells' centres being inside. An M2 covers by both tests. Cells right on the tiles with ships and rocks in the water (0x19 and 0x29 of the file): 31_23 155 of 156, 21_38 51 / 51, 61_2 458 / 458, 39_30 15,468 / 15,483,
20_38 1375 / 1375, 20_39 300 / 300, 32_23 168 / 168. All cells wrong on 14 tiles 16,332 → 9675. What remains is data that changed after the bake: 4544 cells of 50_14 without water now, `ROWBOAT01.M2` (off in all 10 placements on three tiles). Barrels, beams and signposts among them were [narrow M2s](#not-baked).

ADT holes are always covered (3328/3328, `verify.py`). Cells covered in the file, missed, too many, with the file's placements:

| | 32_23 | 20_38 | 46_52 | 60_1 | 46_45 |
|---|---|---|---|---|---|
| covered | 7580 | 23921 | 33644 | 24808 | 6260 |
| **wrong with the clip** | **0** | 76 | 77 | 23 | 7 |
| missed / too many with a triangle–box overlap by separating axes (until 2026-12-24) | 1 / 7 | 8 / 87 | 63 / 22 | 17 / 22 | 2 / 11 |
| of two faces at one height the one facing down (the rule before) | 1 / 7 | 8 / 87 | 119 / 11 | 18 / 22 | 2 / 11 |
| and without the slack at the edges | 2 / 9 | 10 / 90 | 132 / 312 | 31 / 204 | 2 / 11 |
| a test per cell, true ground, odd number of faces overhead (the rule before) | 46 / 143 | 97 / 494 | 6023 / 1072 | 219 / 1644 | |

<a id="ray-slack"></a>**The ray's slack (verified; `WMO_RAY_SLACK`).** On a WMO's triangle the test lets the ray pass a little outside: barycentric u, v ≥ −0.01, u + v ≤ 1.01, so 0.1 yd beside a triangle 10 yd long. It explains the squares under the Fortress and DragonIsles_B and _C that are open although
their centre is inside: of 36 such squares 33 are right with it, of 16,247 covered ones 2 are lost. The limit is sharp: 0.005 16 / 1, 0.008 28 / 2, **0.01 33 / 2**, 0.012 33 / 6, 0.02 31 / 25. **It is the routine of the sight lines (`_ray_meets`):** float32, in the model, u ≤ 1.01 too. Judged on the placed triangle instead, cells wrong on 14 tiles (46_52, 60_1, 47_52, 46_51, 47_51, 48_37, 35_21, 49_39, 32_23, 36_24, 43_24, 48_39, 36_23, 20_38) are 35 more: 46_52 73 → 72, 60_1 20 → 16, 46_51 1748 → 1739, 47_51 1067 → 1057, 48_37 1491 → 1486, 35_21 146 → 141, 49_39 705 → 704, none worse. On 12 tiles the slack 0.0099 has 10 more wrong, 0.0101 8, 0.0095 27, 0.0105 48, without the limit on u alone 2. M2s have no slack (0.01: 32_23 8 → 25 wrong cells, 0.002: 14). So the bake asks a WMO in its own space through
one routine and tests an M2's placed triangles with another.

<a id="first-face"></a>**The first face of a ray (`pm4gen._first_faces`).** Double-sided sheets put two faces at one place, one up and one down. The distances are the client's, in float32, and of equal ones the order decides:

- **M2:** straight up from the centre, Möller–Trumbore as in `NTempest::Intersect`, faces in file order, the **first** of equals stays. 130 of 131 rays that decide on ORCTENT (36_24, 35_22) are right; on two tents of 36_23 only 12 of 31 and 56 of 69.
- **WMO:** asked in the model, through the placement's inverse, group by group, the faces in the order the group's BSP tree gives them along the ray (as the client's `CAaBsp_Query_Segment` walks it); the distance to the face's plane; the **last** of equals wins. 272 of 286 rays: the best of all the arithmetic tried, not exact.
- **Cells of a wrong type**, before → now: 46_52 130 → 85, 60_1 40 → 39, 36_24 1361 → 1320, 36_23 202 → 166, 35_22 193 → 131, 35_21 262 → 236, 49_39 986 → 977, 48_39 1079 → 1077, 43_24 1244 → 1246; the same on 32_23, 20_38, 20_39, 46_45, 31_23. Leaves of 46_52 8338 → 8409 of 8500, of 60_1 3546 → 3547 of 3595,
  but 60_1's tree has 4700 nodes now; before it had the file's 4708.

**The clip's limit is sharp:** wrong cells at the borders on five tiles 0.009 30, 0.0095 27, **0.01 26**, 0.0105 28, 0.012 37; height first instead of last 115; the sides go round the square like [the tile's borders](#border-order), but start at low x: started at low y, high x or high y the five tiles' cells are right on 32_23 262143, 262143, 262144, on 46_52 262070, 262069, 262068 for 262071, on 60_1 262122, 262120, 262121 for 262124. Cells fixed / newly wrong: 32_23 8 / 0, 60_1 16 / 0, 46_52 10 / 2 (cells (61, 474) and (149, 317)), 36_24 24 / 0, 20_38 22 / 3, 35_22 18 / 3, 49_39 9 / 2, 35_21 8 / 2, 36_23 6 / 0, 20_39 4 / 0. With it MPRR and MPRL of 32_23 are the file's byte for byte.

**A square has its own box**, not the sum of its cells' (2026-12-24): leaves of 60_1 3586 → 3590 of 3595, 61_2 loses its last 9 missed cells, 31_23 gets 20 more right, 39_30 14, 46_45 1; 20_39 loses 14, 35_21 9, 21_38 6, 35_22 1, nearly all at trees. Five other heights of the box are worse or equal. Box sides in float32: cells right at a side on 11 tiles 14 wrong → 1 of 1256.

Left: 72 cells on 46_52, 16 on 60_1. The 16 are one square of 4 cells a side, (288, 252), by one ray at stored (835.417, 32264.582, 3.097) of DRAGONISLES_C: a face looking down (471 of group 0, u −0.0052) 19.1752 yd up comes before one looking up (470, u −0.0036) at 19.1963, the file says inside. 53 of the 72 are in one chunk, centre stored (28250, 24883.33), ground 0.0, that the file splits: its centre has no face over it, the nearest triangle of ND_WINTERORC_FORTRESS begins 1.0 yd over the top of its box. [What was tried](#cover-tests).

## Ground contacts: MPRL

| Off | Type | Meaning | Status |
|---|---|---|---|
| 0x00 | u16 | tile id `y << 8 \| x` | Verified |
| 0x02 | i16 | −1 | Verified |
| 0x04 | u16 | the MSUR polygon touched | Verified |
| 0x06 | u16 | 0x8000 | Verified |
| 0x08 | f32[3] | position, placement frame | Verified |
| 0x14 | i16 | the polygon's edge the point lies on; −1 inside | Verified: 97.8% within 0.05 yd of that edge |
| 0x16 | u16 | 0x3FFF when 0x14 = −1, else 0 | Verified |

Each record is a **terrain leaf → object polygon connection**, at most one per (polygon, leaf), listed in its leaf's
range.

**Position (verified bit for bit; `pm4gen.contacts`, `contact_point`).** All of it in float32, in the stored frame:

1. **Cell:** of the leaf's cells the one nearest to the polygon's MSCN point **in 3D**, each cell's centre taken at its [ground](#bake-ground): 34,012 of 34,012 contacts on 45 tiles (nearest seen from above: 589 wrong, all in leaves of more than one cell).
2. **Its centre** (`cell_centre`): the chunk's box halved down to the leaf (`(low + high) * 0.5`), then the cells before it times 1600/3/512, then half a cell.
3. **Inside:** when no side plane of the polygon has the centre more than **0.05 yd** outside, the centre is the contact (edge −1).
4. **Edge:** otherwise the foot of the perpendicular on the side plane of an edge the centre is outside of (`centre - n * distance`, the side planes of the [own cut](#three-arithmetics)), when that foot is inside the polygon by the same 0.05 yd. **The last such edge** counts, so of two edges about equally far the later one.

**Height (verified bit for bit).** The ground is the [bake's ground](#bake-ground) of a cell, not the terrain's height at the point:

- **interior point**: the ground of its cell, or the polygon's plane there when that is higher: −((nx x + ny y) + d) · (1 / nz) in float32 (404 of 406 to the bit, divided by nz 284); on an edge the same sum is divided by nz (25,251 for 21,270);
- **edge point**: the polygon's plane at the point, `-((nx s0 + ny s1) + d) / nz`, or the ground of the cell the point lies in when that is higher.

Of the contacts found, all have the file's edge index. To the last bit the file's are 1146 of 1146 on 32_23, 916 of 916 on 46_52, 387 of 387 on 60_1; on 45 tiles 33,282 of 34,214 dry ones and 4310 of 4505 in liquid leaves. Of the interior ones on the ground that differ (mostly by 1 to 4 float32 steps), 316 of 349 lie on 43_24, 49_39, 48_39 and 44_41, none on 32 of the 45 tiles: probably ground edited since.

<a id="contact-rule"></a>**Existence (verified; `pm4gen.contacts`).** No contact attaches to a covered leaf (0x11). The way over other floors, the sight at a WMO and the 2 yd are float32 too (26 tiles with the file's polygons and leaves, 16,858 contacts: 12 missed / 8 too many → 6 / 7, 23 tiles exact). A polygon is a candidate for a leaf when its bounding box comes within **2 yd** of the leaf's square: 0 of 2048 recorded edge contacts of 60_1, 32_23 and
46_52 lie outside, the farthest at 1.998.

- **Interior point:** the ground lies at most **1 yd over or under** the polygon (in water, the plane 0 to 1 yd over the ground: about 370 recorded, 3 not; beyond 1 yd none).
- **Edge point:** seen from the cell's centre and ground, the point is at most **2 yd away along s1**, the polygon's plane there at most **1.5 yd up or down**, and the point itself, raised to the ground, at most 1.5 yd up (the last 0.05 yd before the limit 418 recorded / 0 not, beyond 0 / about 240). A box in the first two of the
  three stored coordinates: along s0 only the 2 yd of the candidates limits it, probably an axis forgotten in the bake. Along s1 at 2.000 yd 7 / 1 recorded / others, then 4 / 11, 1 / 23, 1 / 40, 0 / 72.
- **The way:** one line, from the **ground** of the leaf's cell to **1 yd over the point**. No collision triangle may be in it (a WMO's up to [0.01 past its edges](#ray-slack)), not even at its end.
- **It crosses at most 3 other floors** (`CONTACT_FLOORS`; over 4 or more: 3 recorded, 432 not). It crosses a floor when something of it is left after clips by the polygon's side planes, its plane and that plane **2 yd** up, each with the 0.01 yd tolerance of the other clips. With a limit of 2 / 3 / 4 floors: dry edge
  25629, 283 too many / 25887, 169 / 25858, 226.
- **One contact per place (`_one_per_place`).** The contacts go into a list in file order. The first earlier one within **0.1 yd in 3D**, of the same leaf or of one that touches it, decides: when the way to it from its leaf's centre is shorter, the new one stays out; otherwise it is marked and the new one goes in.
  Marked ones go at the end, but keep others out until then: that is why some cells inside two floors keep both.
- **Waterline (`_waterline`):** in a liquid leaf the polygon is clipped to the leaf's box and 2 yd round it (sides in the order s1 low, s0 low, s1 high, s0 high), then to what lies **under** the water. The contact is the middle of the first and the last corner left on the surface (0.01 yd). The surface is the float32 mean of the
  leaf's ADT liquid cells. Edge index −1. No line of sight, no floor test.

<a id="redundant-contacts"></a>**Redundant contacts (verified; `pm4gen._without_redundant`).** An edge contact whose way crosses another floor B goes when **B has a contact, from any leaf, within 30° of its direction**: who stands on B is led that way already. It is a pass over the finished list, at its end:

- **Direction:** in xy, from the **leaf's centre** to the point, in float32. An interior contact has one too: in a leaf of one cell it is the rounding error between the leaf's centre and the cell's (float32 steps), which points anywhere. A way under about 0.0005 yd has none (between 0.00049 and 0.00098; from 5 recorded contacts
  on one side and 137 on the other). Length does not count.
- **In place, in list order:** all contacts are there at the start and go one by one; one that is gone refuses nothing any more. **The one that made another redundant is needed and stays**: the first contact, in list order, of the first floor by index. Wrong decisions over a floor 1565 → 393 with this alone.
- **The limits are sharp** (missed + too many on 45 tiles, away from objects we do not have; the rule 11 + 22): angle 29.9° 18 + 54, 30.1° 35 + 27; 1.99 yd over the floor 11 + 26, 2.01 22 + 22; the way's end 0.99 yd over the point 16 + 22, 1.01 11 + 25; tolerance 0.009 26 + 23, 0.011 8 + 28.

Found of recorded, too many, fed with the file's polygons and leaves:

| | 32_23 | 60_1 | 46_52 | 20_38 | 31_22 |
|---|---|---|---|---|---|
| interior, dry | 99 / 99, 0 | 206 / 206, 0 | 110 / 110, 0 | 162 / 162, 0 | 214 / 214, 0 |
| edge, dry | 1047 / 1047, 1 | 183 / 183, 0 | 809 / 810, 2 | 1597 / 1598, 0 | 157 / 157, 8 |
| in liquid leaves | – | – | – | 967 / 967, 0 | 226 / 230, 85 |

45 tiles, the rules before and now:

| | before | now | to the last bit |
|---|---|---|---|
| interior, dry | 8273 / 8329, 16 | **8328 / 8329, 0** | 8023 |
| edge, dry | 24549 / 25979, 923 | **25886 / 25979, 164** | 25251 |
| interior and waterline, wet | 2133 / 2843, 333 | **2843 / 2843, 0** | 2608 |
| edge, wet | 1576 / 1668, 216 | **1662 / 1668, 26** | 1590 |

**Open:** About 170 of the 190 too many and 68 of the 100 missed lie within 8 yd of recorded floors whose object our client files lack (48_37, 47_51, 56_61, 43_24, 48_39, 49_39, all of 31_22), so that its walls block nothing here. Of the others, the smallest witness is 61_02 (polygon 98 edge 2, leaves 600, 604, 605, 706, 707):
the line ends exactly on a wall in the edge's plane, and the file has it blocked; 50_29 (1933, 1935) and 46_51 (2795) alike. A few ways pass a floor within 0.002 yd of the tolerance (16_32 leaf 5306, 36_21 leaf 15531, 49_39 leaf 1276); two leaves keep the other one of two contacts (49_39 leaf 5686, 48_39 leaf 19628).

## Destructible buildings

Only on 00_00 (Wintergrasp walls and towers). All verified against `_obj0`.

- **MDBH**: u32 building count. Each building is one MDBI (u32 MODF uniqueId) and 3 MDBF (alternate WMO paths:
  damaged, destroyed, rebuilding; empty when absent).
- **MDOS (8 bytes)**: `(u32 MODF uniqueId, u32 state)`; entry 0 is `(0, 0)`; state 0 the intact model, 1–3 the MDBF
  models.
- **MDSF (8 bytes)**: `(u32 MSUR index, u32 MDOS index)`, sorted by MSUR: the surfaces of each state. Each state has
  its own full surface set, all with the MODF height in 0x1C; states overlap and link to each other, so the server
  filters by the active state. Some sets are empty (WG_Gate01 has state 0 only).

## MSHD

`[u32 a, u32 b, u32 c, 0, 0, 0, 0, 0]`: **the extent of everything placed on the tile (verified; `pm4gen.tile_extent`)** along s1, height and s0, in yards, as `int(size) + 1`.

- It is the box around all of the tile's MODF and MDDF placements, baked or not, with s1 and s0 clipped to the tile (so at most 534). The height is not clipped.
- A WMO has its MODF box. An M2 has the box around its header's bounding box as placed: everything it draws, in every animation and with its particles, not its collision (29_18: 386 286 227 recorded and generated, 371 286 216 by the collision).
- Without a placement it is the whole tile and no height: 534, 1, 534 on all 79 tiles whose `_obj0` places nothing.
- The same box is the root of the [tree](#yard-tree) that the cut over the tile reads its cutters from.

All three numbers are right on 179 of the 218 tiles that have an `_obj0` with placements: a 214, b 182, c 214. The 39 others, as far as they could be checked, come from the input and not from the rule:

- **Particle models:** their header box changes with every export. StoneTalonWaterWheel reaches 37.76 yd below its origin in 3.3.5, 37.70 in 2.4 and 46.46 in 7.3.5; four tiles, 32_23 among them, ask for 46.0–46.85. With the 7.3.5 boxes 17 of the 46 tiles missed before the scales were decoded are right, and
  Dragonblight_WindGust_01 (3262 recorded on 8 tiles, 1760 with 3.3.5, 3239 with 7.3.5) and StranglethornWaterfall01 have yet another one.
- **Scales:** seven tiles that were 1 too small are right with the [decoded scales](#m2-scales). On eight more one number is still 1 too small. All eight hold 61 to 1284 scales the `_obj0` leaves open; with the higher candidate for all of them 26_51, 26_52 and 35_19 are right.

## How the data was generated

The recipe as far as the files pin it down. The subsections after it give each rule's evidence; every rule is a `pm4gen` flag whose
default turns it on.

1. **WMO floors, stage 1: per model, in model space, once, when the WMO was last exported.**
   1. Take the collidable faces (`F_COLLISION`, or `F_RENDER` without `F_DETAIL`) and keep the walkable ones, normal z ≥ cos 53°, or cos 50° [in WMOs unchanged since the release](#tool-versions). <a id="tilted-wmos"></a>In the model's own space: the stage runs once per model,
      so a tilted WMO only loses floors, in stage 2 (100 tilted placements of the corpus, each alone: judged as placed 11,145 of 13,160 rings and 705 too many, in the model 11,907; 41 placements better, none worse).
      Neither floor nor cutter: a face the [finish](#finish) would not leave (an edge under 0.1 yd, or under 0.01 yd²).
      Under the group's own liquid, what lies under water of more than 1.5 yd is a floor of its own, also when steep ([how](#liquid-floors)).
   2. [Merge](#merging) them into convex polygons, only faces of the same surface class.
   3. [Cut](#the-cut) those polygons under one another, [in passes over one list](#own-cut-passes), the cutters out of a [tree](#yard-tree).
   4. Merge all pieces again, in the order that list ends in. Drop every polygon without a [link](#link-rule) to another one of the model ([Removed floor](#removed-floor)).
   5. [Finish](#finish) each polygon, then [one corner per 10 mm](#corner-pool) over the model.
2. **Stage 2: per tile, in float32 stored coordinates, [one list](#tile-list) of all M2 and WMO floors.**
   1. The M2s first, in MDDF order: the walkable collision triangles of at least 1 yd² (full rotation). Then the WMOs in MODF order: each stage-1 polygon placed and fanned from vertex 0, without the
      triangles that are no longer walkable. Class 3 with key 0 for the M2s.
   2. Clip every triangle to the tile and [finish](#finish) the ones that changed; merge them, in one list over all objects.
   3. Cut the polygons under one another, whatever object they belong to, the cutters out of the same kind of [tree](#yard-tree).
   4. Merge the whole list again in the order it ends in, finish. Lone polygons stay.
   5. Over the whole tile, [one corner per 10 mm](#corner-pool). The list is the file's [polygon order](#msvt-msvi).

   [Placement](#placement): `world = Rz(rot[1] + 180°) · local + position` in float32. The WMO's own doodads (MODD) are not used, in any doodad set.
3. **[M2 floors](#m2-floors)** have no stage 1.
4. **Plane and graph point.** Both from the [frame](#frame) routine, before the corner pool.
5. **Adjacency.** MSLK per edge (flags from geometry), portals on partial or stepped edges, connection ids shared by
   both directions, across objects, states and tiles: [the link rule](#link-rule).
6. **Graph points.** MSCN: the polygons' points, then the links' points in id order, both [verified](#mscn-path-graph-points).
7. **Terrain.** Down a quadtree per chunk: [object cover](#object-cover) (2 yd over the ground or inside; ADT holes); per 2 × 2 cells of 1.04 yd, next to objects per cell, slope (53°) and MH2O liquid more than 1.5 yd deep,
   all with the [bake's own ground](#bake-ground); objects [in deep water](#cover-water) (0x19, 0x29); a minimal quadtree per chunk, written root-first then depth-first.
8. **Contacts.** MPRL: per open leaf and polygon within 2 yd, one point (nearest cell to the MSCN point; inside, or
   the foot on an edge; in water the waterline), kept [within a step and in sight](#contact-rule), one [per place](#contact-rule), without the [redundant ones](#redundant-contacts); leaves in depth-first order.

Below, five scores in a row are exact WMO floor rings on 32_23 / 29_18 / 29_19 / 46_52 / 60_1, and two are 29_18 / 29_19, unless said otherwise. An exact ring has the
same corner count and winding and every XYZ corner within 0.006 yd, one-to-one. A figure is from the day its rule was adopted; [What is left](#what-is-left) has
today's scores. How each rule moved the scores: [score history](../Tools/PM4Research/wmo-floor-controls.md#score-history).

### How the generator was built

**One merge, one cut, two stages.** The tool has one directed merge and one polygon clip, run per model and then once over all objects of the tile. This explains why WMO
polygons look merged twice with a fan in between, why M2s show no fan, and the quads the 3.3.5 mesh splits along the other
diagonal (Westfall_Barn uid 1113039, polygons 596/597 at (4497.3, −88.0, 273.34): the first merge makes a quad, its fan from
vertex 0 has the other diagonal, and the second merge joins one fan triangle to the strip).

- **Stage 1 is per model (verified).** Its rings recur at the same model-space place on most placements whatever the neighbours
  and the tile, and its [slope limit](#tool-versions) follows the age of the WMO, not of the tile. It has one product, the linked and finished polygons (`WMO_STAGE1_FINISH`): they become the object's floors and cut its neighbours
  (the unfinished copies as cutters: no change on any tile). That is what a per-WMO file would hold (a PD4, known only from a 2014 client).
- <a id="fan-edge"></a>**No short sides in a fan (verified; `FAN_MIN_EDGE`).** A placed fan triangle with a side under 0.1 yd in 3D is left out, as in every [finished](#finish) ring. Floors gained / lost and the limit, 16 tiles: 45_41 +2 / 0, 36_45 +1 / 0, 50_30 +1 / 0, the others 0 (46_52's msur 4818 has its corners in another order, which five links hang on); 0.099 +1 / 0, **0.1 +4 / 0**, 0.101 45_41 +2 / −5, 46_52 −4, 0.15 thousands.
- **Walkability after fanning.** A new diagonal across a nonplanar stage-1 ring can make a steep face although every source triangle passed, so placed fan triangles
  and finished rings are tested again (+76 rings / −0). All 333,388 ordinary WMO floor records have a stored normal z of at least 0.60181540.
- **No merge after the last one (verified, `python -I pm4navmesh.py 32_23 29_19`).** The file is not merge-maximal: 89 pairs of floor polygons of
  one object (32_23; 29_19 36) share a full edge and would pass the merge test, and pm4gen's output leaves the same pairs apart.
- **The tile border (verified).** The clip routine of the [cut](#cut-float32) against the four borders of the tile, in float32, each edge walked from its start vertex so
  vertex 0 stays first (`pm4gen.tile_clip_ordered`): of 686 recorded border corners 671 are bit for bit right in height and along the border (before the order of the borders). <a id="border-order"></a>**The borders come one after the other round the square: low y, high x, high y, low x** (world x and y; stored coordinates 1 and 0). A triangle over a corner of the tile shows it in the last bits: all 87 on 27 tiles where only one of two orders gives corners the file has agree (low y before low x 29, before high x 21; high x before high y 18; high y before low x 19), and no other order does. Low and high of one axis, then of the other (before) had 46_52's msur 6468 and 60_1's 1047 wrong. A corner within 0.01 yd of a border is on it and stays where it is, also outside: the file keeps
  corners 2.9 and 4.9 mm outside the tile and clips all from 11.7 mm on (`TILE_CLIP_EPS`; 29_18 +1 / −0, 29_19 +2 / −0, 46_52 +1 / −0). It comes first of all in stage 2, before the first merge and the cut (after the cut: 29_18 5233 against 5267), and a triangle it changed goes
  through the [finish](#finish) (`TILE_CLIP_FINISH`; 29_18 +51 / −0, 29_19 +34 / −0, 46_52 +13 / −0; its edge limit is sharp at 0.1 yd). The plane is `float32(index * float32(1600 / 3))`: both rounding
  steps are needed (all 48 measured boundary edges at index 61 on 60_1, all 30 at index 52 on 46_52).
- **What it resembles:** greedy merging of triangles into convex polygons, as in the navigation meshes of the time (Snook, Game Programming
  Gems 1, 2000; Tozour, AI Game Programming Wisdom, 2002), with floors clipped where other walkable floors pass over them. The Quake BSP-compiler routines
  (`pm4qbsp.py`) and Tozour's 3→2 merge (`pm4navmesh.py`) each lose when put in place of ours.
- **The WMO files' own trees (verified).**<a id="cutter-tree"></a> The 0.5.3 builder in `WoW/Common/AaBspBuild.cpp` (`CAaBsp`, planes at whole yards) with 32 faces
  per leaf and depth 9 makes every MOBN node of 51 groups, 17903 of 17903 (`aabsp.py`, `aabspfit.py` scratch). A lookup in such a tree does not order the cutters
  ([Ruled out](#ruled-out-do-not-retry)).

<a id="finish"></a>**The writer's finish (`pm4gen.finish_polygon`).** Collapse 3D edges under 0.1 yd to their start vertex, shortest first; drop the polygon
under 0.01 yd². **For a part of a cut the 0.01 yd² are asked before its edges collapse**, so a smaller one can reach the next merge: 46_52 msur 72 (ND_WINTERORC_TOWER) is a part of 0.0211 yd² joined with one of 0.0272 that had collapsed to 0.0097. A lower limit after the collapse is not it (own cut 0.0097 +1 / −0, 0.005 +1 / −6; everywhere 0.0095 −4 on 46_52, one extra on 32_23); the output is asked afterwards (3 of 518,092 are under 0.01). **Source faces go through it too (`WMO_SOURCE_MIN_EDGE`, `WMO_SOURCE_MIN_AREA`):** one under 0.01 yd² (116 WMOs: 0.009 the same, 0.005 and 0.011 −3 rings, no limit −8, 0.01581, the rule before, −22), and a walkable face with an edge under 0.1 yd is neither floor nor cutter. The limit is sharp (32_23 / 29_19 gained: 0.095 yd 0 / 0, 0.1 +14 / +1, 0.105 +14 / −1)
and replaced two fitted ones (collision-only faces thinner than 4 cm, own cutters thinner than 5 cm): +61 / −0 on the five tiles. Witness: the strip t756 / t757 of Westfall_Human_Farm, 0.093 yd wide, beside 32_23 msur 1399.

### Comparison sources and test objects

- **Compare only against the Cataclysm split ADTs** of the development folder. WotLK models are right for most objects,
  but some changed since the bake (small boats, dock pieces). The user's editor loads "restored" ADTs with objects put
  back, which may not be in the `_obj0`.
- **Original tiles: 29_18, 29_19, 32_23** (original placements; rules are checked there first). 29_18/29_19 have no
  terrain ADT. **Terrain-checked tiles: 46_52, 60_1** (every ordinary WMO floor, terrain matching: 19,154/19,187 and
  1,284/1,284 corners on placed collision). 48_18's terrain does not match its objects; 22_18's big object has no
  `_obj0` placement (out of scope).
- **Reference objects:** an object is a reference when its PM4 corners lie on its placed collision faces within 3 cm
  ("corner on a vertex" undercounts, since floors are cut). All 56 WMO placements with polygons on the original tiles
  match. M2s need the **full rotation** ([the matrix](#placement))
  (`models.rotation`; with it every class-3 corner of 32_23 lies on a placed M2).
- **Reference filter (`pm4diff.reference_m2s`).** An M2 is a reference when it explains at least 95% of its file
  polygons; models that differ from 3.3.5 are left out of the M2 score on both sides, never tuned to. 32_23 44
  references, 29_19 35, 29_18 75: every M2 with walkable faces that was baked.
- **M2 scales were re-quantized** in the `_obj0`; `pm4lib.objects` [decodes them](#m2-scales).
- **The bake read the 3.3.5-era WMO files (verified on the original tiles).** The same tiles generated from the 0.6
  client's WMOs (March 2004, WMO v16; `pm4gen` reads them since `models.py` takes 4-byte MOPY) score 850 / 298 against
  932 / 351 (32_23 / 29_19); every changed model loses (HumanTwoStory 305 → 285, FARM 181 → 141, Barn 101 → 82), and only
  5 / 12 file polygons match with the 0.6 models alone against 87 / 65 with the 3.3.5 ones. The 1.12 files of
  these tiles are byte-identical to 3.3.5. Between 0.6 and 1.12 the exporter changed: MOVT numbered by first use in MOVI (0.6 does not,
  3.3.5 does in every group, as MSVT), MOPY bit 0x40 added (0.6 has none), more faces per group; the triangle order of
  the HumanTwoStory bench (t436–t459) and the 0.135 mm vertex offsets below are the same in both. MVER 12304 lies
  between the 3.3.5 builds 12213 and 12340. So the generator's input is the right data: the misses are the algorithm.
- <a id="not-baked"></a>**Narrow M2s (verified; `M2_MIN_WIDTH`, `pm4gen._solid`).** An M2 whose [header box](#mshd) is **under 1 yd wide in x or in y, before the placement's scale**, makes no floors, cuts none and covers no ground, but **blocks the sight** like any other. Until 2026-12-24 the fences, the giant barrels (scale 8.5, 0.86 yd without it) and the ExcavationRopes were left out by name as "not baked".
  - **Floors:** of 814 models our rules give a floor 783 have one in some file and 31 never. The box's width tells them apart but for 2 (G_ALCHEMYSET01 has one at 0.77 yd, GNOMESTRUCTURALSPOTLIGHT02 none at 5.2): the widest without is 0.994 yd (AHNQIRAJSCONCE01), the narrowest with 1.005 (AHNQIRAJSCONCE04). The collision mesh's own width 14 wrong, its height 28, the radius 29, any size of a triangle, with or without the scale, none of the 31.
  - **Cover:** without them 2085 cells change on six tiles, the file agrees with 2083 and never with them: 19_39 541 → 21 cells wrong, 25_34 7113 → 6354, 36_24 1295 → 1101, 50_14 4879 → 4618, 20_38 276 → 223.
  - **Sight:** on 15 tiles they stand in 86 links' way, and the file has 2 of these (20_38). One is 29_18's 4080-4086, behind the rope uid 1098777.

### Source faces and groups

- **Source faces (verified).** The client's collidable faces: `F_COLLISION`, or `F_RENDER` without `F_DETAIL` (as in
  `MapObjRender.cpp`), from MOVI/MOPY. Invisible collision-only faces count; render + detail faces would add 8400
  wrong polygons.
- **WMO groups.** Merged per split group: polygons stop at portals (2 of 880 cross one). Doorways keep floor up to the
  portal, and both sides link like any seam.
- **Not used:** the WMO's BSP (MOBN/MOBR), its doodads (MODD: placed by set 0 and the MODF set, or any set, their
  collision holds no PM4 corner that is not also on the WMO's faces, 0 of 4197 on 32_23 and 29_19), and the ADT terrain (no cuts by the ground; M2 floors
  under the terrain stay).

### Removed floor

Some walkable collision floor gets no polygon (4–5% on the Westfall buildings). Two rules are known (1 and 3), and at least one is missing:

**1. Covered floor (verified).** Floor with a **walkable face 0–2 yd above it** is removed; only walkable faces count. This is [the cut](#the-cut). Floor edges
follow the line exactly 2 yd straight up under a sloping walkable face, the side with more room kept.

**2. Inside solids: not used.** An inside-solid test costs more than it gains; the roof of WestfallShed 1113214 runs through a wall and is kept.

<a id="bent-floors"></a>**A joined floor is asked for its slope again (`pm4gen._walkable_ring`, verified).** A polygon of the model whose [frame](#frame) has a normal z under cos 53° is dropped after the merge of its cut: walkable faces within 1/6 yd of a plane can join to one that is not. Witness: Westfall_Human_Farm's quad at (9.23, −0.31, 14.16) of three faces with 0.662, 0.666 and 0.646, itself 0.59; both copies on 32_23 lack it. 46_52 −1 extra (ND_TUSKARR_HUT04), 81 WMOs +1 / −0. Before or after the drop below, the frame's normal or Newell's, and cos 50° for the release WMOs: no difference.

<a id="dropped-polygons"></a>**3. No link, no floor (`WMO_LINK_DROP`, `pm4gen._linked_floors`; verified on the original tiles).** A stage-1 polygon without a [link](#link-rule) to another polygon of its own model,
past that model's own collision, is dropped, as a floor and as a cutter of other objects. **The links are a tile's, made by the same routine:** the others in the order of the model's own [tree](#yard-tree) (leaf 2), in a leaf uncut polygons,
then cut parts in the order they were made, then joined ones; the same sight lines, from the polygons' own [graph points](#frame) (from the older area mean 46_52 has 2100 less and two extra floors in ND_TUSKARR_HUT02), and portals of links that find no counterpart cover too.

- **Per model, before the neighbour cut:** on 29_18 and 29_19 every lone floor of FARM and HumanTwoStory is kept on all placements or on none (`drop_consist.py` scratch). It still cuts its own model's floors: the drop comes after the own cut.
- **After the finish** (2026-12-25; before it until then): a part of 0.0055 yd² in ND_VRYKUL_CLIFFHANG02 takes the shared edge of the floor beyond it and covers the gap link of a sliver of 0.021 yd² (46_51 msur 3941), which so stood alone; the finish drops the part, and the file has the sliver, linked past it. 46_51 now has the file's 6575 floors, 6572 of them found, and with it **all 42 links of 46_52 to 46_51 have their target**. 22_20 one floor fewer that the file lacks as well; the five tiles, 43_24, 49_39, 47_52, 35_44, 34_43, 37_42, 36_24, 35_23 and 46_41 the same.
- It replaced the step groups (0.5 yd gap, 1.6 yd step, a wall test and the terrain as a node; [history](../Tools/PM4Research/wmo-floor-history.md#replaced-by-the-link-rule)): with both rules one ring less than with this one alone.
- **Result** (drop off against on): 32_23 1898 → 1900 polygons right and 2010 → 1902 generated, 29_18 5758 → 5966 and 6184 → 5966, 29_19 812 → 848 and 878 → 848, 46_52 9173 → 9185 and 10122 → 9191, 60_1 1048 and 1081 → 1048.
- **The order decides 25 floors of the huts and the tower** that 46_52 lacks. Until 2026-12-24 a pair took its best portal, in no order: 46_52 9185 right of 9220 generated, 60_1 1049 generated. Other orders on 46_52 (gained / lost / generated): the tile's **+1 / −1 / 9195** (979 for 2100), creation order without the tree +1 / −16 / 9192, last made first
  +1 / −5 / 9197, nearest first +1 / −7 / 9203; in the tree with joined ones before parts +1 / −7 / 9192, parts last made first +1 / −6 / 9198, by place in the merged list +1 / −13 / 9195 and backwards +1 / −3 / 9198, unjoined and joined uncut ones mixed +1 / −2 / 9196. Leaf 1 generates one more, 4 the same, 66 loses 2415.
- Witnesses: FARM's attic triangle (29_19, model (−4.91, −5.77, 8.65)), which shares 2.38 yd of level edge with a kept floor and has a ceiling 1.1–1.35 yd over it; Westfall_Human_FarmB's hearth (10 yd²) with the chimney
  standing on its centre; Westfall_Barn's 13 yd² stall with the divider through its centre.
- **Every floor of the five tiles is right and none is too many** (2026-12-24): 1900, 5966, 848, 9189, 1048.

<a id="tool-versions"></a><a id="generator-versions-by-tile"></a>
**Two tool versions: 50° and 53° (verified; `WMO_RELEASE_WALKABLE`, `models.release_wmo`).** In a WMO whose files are unchanged since the release client, no face steeper than **cos 50° = 0.642788** is floor or
cutter; in a WMO exported later the limit is the 53° of everything else.

- **MOPY 0x40 marks those faces.** The bit is set exactly where the face's normal z in the model is under cos 50°, in every group file, on render and collision faces alike.
- **The WMO's age decides, not the tile's.** 46 WMOs unchanged since the release have 0 recorded floors between 50° and 53° over the corpus (MD_IceCave03 alone 4 of 1516), and nearly all changed ones have some. So stage 1
  was made once per WMO, when it was last exported. The whole WMO counts: the unchanged groups of a re-exported one follow the new limit (MD_GoldMine group 0 has 154 of its 184 such faces). M2s use 53° on every tile.
- Nothing inside the 3.3.5 files shows the age. `release_wmos.py` compares the group files' CRC with the ones stored in a 1.x client's `Data/wmo.MPQ` and writes `release_wmos.txt`: 466 WMOs.
- **Result:** 32_23 +8, 29_18 +33, 29_19 +6, nothing lost; off today: −62, −96, −21, 60_1 −3. It replaced a rule by MOPY 0x40, MOHD flags and the Northrend WMOs on the tile
  ([before](../Tools/PM4Research/wmo-floor-history.md#generator-versions-by-tile)). HumanTwoStory's three walkable faces with 0x40 were its exception and are not one now.

**Open: narrow and low pieces.** The barracks' ground-floor strips, peg and post tops. A clean pair on
Westfall_HumanTwoStory (32_23 uid 1113033, `camGoto 4612.0 -362.0 287 0 -60`): two ledges at z 277.87 along the
same wall; the file keeps t1782 + t1783 (polygon 1049, 0.33 yd wide, MOPY 0x08) and drops t541 + t707 and
t558 + t559 (0.23 and 0.30 yd wide, MOPY 0x20); the generator keeps both.

### Merging

**The directed merge (working; one rule for every merge, WMO and M2).** It

- matches corners **within 5 mm on every axis, in the first merge of a model's faces too** (`RING_MERGE_TOL`; until 2026-12-25 only equal ones there: ND_HUMAN_TOWNHALL's faces 526 and 834 have a corner one float32 step apart, and its floor was cut before it was joined; floors to the bit on 36_24 2822 → 2830 of 2868, on 46_51 6502 → 6513 of 6575, ten other tiles the same);
- visits polygons in list order (for source triangles **MOVI order**) and grows each by absorbing neighbours; it tries the receiver's edges in cyclic order from
  vertex 0; earlier polygons stay available to be absorbed; the receiver keeps its order and its vertex 0 after the splice;
- joins only WMO faces of the same **surface class**: interior or exterior group (MOGP 0x8) and, in a model's own merges (stage 1), MOGP 0x8000, the two bits MSUR stores per polygon (`WMO_MERGE_CLASS`). **On the tile 0x8000 does not count** (`_merge_class`); the joined polygon has the receiver's bits. 29_18's file joins floors of different groups; M2s are one class.
  Without 0x8000 on the tile 16_37 +17 / −0 (STORMWINDHARBOR), 46_51 +3 / −0 (ND_VRYKUL_CLIFFHANG01), 30 more tiles, all that have both kinds in one WMO among them, 0 / 0. Without it in stage 1 as well −5, without the exterior bit on the tile −143 on six tiles; M2s and WMOs in one class change nothing on seven;
- <a id="merge-plane"></a>measures on the **receiver's own plane**, the n and d of its [frame](#frame) (what MSUR stores), in float32 stored coordinates (`_plane_reach`, `_laid_turn`): every donor corner must have |((nx x + ny y) + nz z) + d| **≤ 1/6 yd**. [Evidence](#merge-f32);
- has **no upper limit on corners**<a id="corner-limit"></a> (ten until 2026-12-23): the files hold 75 polygons with 11 to 24. Over 114 tiles with every object +127 / −0 of 185,312 WMO rings, the five tiles 0 / 0;
- tests the **two corners a join makes**<a id="join-corners"></a> by one number (`pm4gen._join_turns`): the length of a × b, the cross product of the corner's two edges in 3D, after the three corners are laid down on that plane, z = −((nx x + ny y) + d) · (1 / nz), all in float32. Over **0.001 yd²** and against the normal the
  corner bends inward and the join is refused; under **√0.001 = 0.0316 yd²** it is straight;
- accepts the join when the ring keeps three corners or more, and drops **every straight corner of the joined ring** in one walk (`MERGE_WALK`): from corner 1 on, corner 0 last, each measured between the corners that are left, and only while more than three are left (29_18 +1 / −0, 46_52 +1 / −0). [Evidence](#merge-walk). The limits are sharp (32_23 and 29_19, rings
  lost of 2110): inward 0.0009 / 0.0011 5 / 21, straight² 0.0009 / 0.0011 1 / 3, no walk 25; corners matched within 4 / 6 / 10 mm for 5 2 / 6 (+1) / 18 (+2);
- does not keep T-junctions (MSLK's partial links cover them);
- finds neighbours by position, not by MOVT index: the bake worked on position-welded geometry;
- in stage 2, drops input triangles under 0.01 yd² first (`WMO_FAN_MIN_AREA`; Barn polygon 601), but not the cut's smaller parts before the last merge: 29_18's sliver of 0.0043 yd² gives [msur 1171](#open-questions) its place.

<a id="merge-f32"></a>**The plane and the corners in float32 (verified; it replaced the Newell plane in double precision).** 29_18 / 29_19 / 32_23 / 46_52 / 60_1 +30 / −2, +14 / −0, +4 / −0, +47 / −3, +6 / −0: 29_19 and 60_1 have every WMO floor. 114 tiles of the corpus, all objects at their real places: 177,744 → 178,225 of
185,312 rings (+524 / −43).

- **Read off the joins the file made or refused** near the limits, not off ring scores (111 tiles). Plane: of 1848 joins within 6 mm of 1/6 yd the old test decides 70 wrong, this one 34; joined up to 0.166626 yd, refused from 0.166672. Corner: with the file's own receiver the joins stop at 0.001 yd², in the old form there is no step.
- **Whose plane:** the receiver's. The donor's: 29_18 +16 / −22, 29_19 +4 / −7; the joined polygon's +9 / −12, +3 / −1. The frame's d, summed (x + z) + y for a joined polygon, against (x + y) + z: 29_18 +2 / −0, a quarter of the 114 tiles +1 / −0.
- **Which merges:** on 29_19 the first merge on the tile alone +4, the last alone +2, both +14. In stage 1 no ring of the five tiles or the 116 models tells; one routine serves all.
- **It explains** the joins on the tile border the file refuses ([what was tried before](../Tools/PM4Research/wmo-floor-history.md#border-joins)): the clip's corners lie next to the limit there. Border rings missed on the five tiles 45 → 3. Over the corpus it refuses 75 of the 121 pairs of the file's own polygons at a
  crossing that the old test would join; the other 46 need not be wrong (one is on 29_19, where every ring is right: the bake met the pair in another state).
- A bench that puts a model at one made-up place cannot judge these tests: near a limit the rounding follows the place (`s1bench.py` +32 / −22).

<a id="merge-walk"></a>**The walk over the joined ring (verified).** 29_18 / 29_19 / 32_23 / 46_52 +26 / −3, +9 / −0, +3 / −0, +12 / −3 rings, 60_1 0; 116 WMOs +64 / −3 with the 0.01 yd² limit for source faces. It replaced a separate step that took the
[small end corners](../Tools/PM4Research/wmo-floor-history.md#small-corners-before-the-walk) off each placed WMO polygon.

- **The witness** is one HumanTwoStory polygon (`w_t6.py` scratch): a quad with corners 0, 1, 2, 3, where |a × b|² is 0.95, 0.46, 1.23 and 1.97 e-3, beside a triangle (1, s, 2). The first fan triangle (0, 1, 2) meets that neighbour before the rest of its own fan. Corner 1 lies almost on the line 0–s,
  and float32 makes it bend a little out or in, depending on the placement. In all 13 readable copies where it bends out, or in by at most 0.00058 yd², the file has them joined, (0, s, 2) and (0, 2, 3); in all 10 where it bends in by 0.000996 or more it has (0, 2, 3) and (1, s, 2): the join
  was refused, the fan joined, and its walk took corner 1 (0.46) first and then kept corner 0.
- **The start:** from corner 0 or 2 instead of 1: 29_18 −16 / −15, 29_19 −11 / −2, 32_23 −2 / −2. With the corners as they are instead of laid on the receiver's plane: 29_18 −273, 29_19 −32.
- **Everywhere:** in the merge of the fans alone 29_18 +15 / −1, 46_52 +4 / −5; in the last merge too +26 / −3, +10 / −3; in the merges of stage 1 the 116 WMOs +30 more, 46_52 +2; M2s no change.
- **The limits before float32** (32_23 / 29_19 and 116 WMOs): [history](../Tools/PM4Research/wmo-floor-history.md#merge-limits-before-float32).

Witnesses: the three barracks (48_18, 48_37, 50_29) have the same rooms in different triangle orders, and the PM4 floors differ exactly where the orders differ. The
HumanTwoStory bench (32_23 uid 1113033, file polygons 879 / 880, local (18.1, −2.9, −0.2), `camGoto 4624.4 -364.4 282 0 -60`) has the stage-1 polygons t448 + t450 + t451 + t453, t452
alone, and t438 + t446 + t447 + t449 (`verify.py`). A dropped corner: Westfall_Barn 32_23 uid 1113039, local (−4.124, −9.996, 1.861)
(`camGoto 4498.9 -93.2 295 0 -60`), 4.5 mm outside the line. Over the corpus, WMO corners 0–5 mm from straight are rare (72 per mm against 231 at 10–20 mm).

### Cuts inside floors

Everything here was found on 2026-12-22 and replaced a set of separately fitted rules ([history](../Tools/PM4Research/wmo-floor-history.md)).

<a id="the-cut"></a>
**The cut is one polygon clip (`pm4gen._clip_cut_piece`), the same in stage 1 and over the tile.** For a floor polygon P and a cutter C, both as 3D rings:

1. clip **C** by the vertical planes through P's edges in ring order, then by P's plane (its [frame](#frame); keep
   what is above) and by that plane moved up 2 yd (keep what is below): Sutherland–Hodgman, C's own corner heights,
   distances along the plane's normal, a corner within **0.05 yd** of a plane on it (`CLIP_EPS`);
2. a clip that leaves no corner more than 0.05 yd in front of the plane leaves nothing, also when every corner is on it: no cut;
3. split P by the vertical plane through each edge of what is left, in that ring's order, with the same 0.05 yd; the outer
   part goes through the [finish](#finish) and is kept, what is inside all the edges is removed (`CLIP_FINISH`);
4. the parts of one floor merge once, after its last cutter. A cutter the finish would drop does not cut, nor does one whose corners are all corners of P;
5. <a id="short-side"></a>a clipped cutter with a side of **length² under 0.001 yd²** (0.0316 yd, **in 3D**) does not cut at all (`CLIP_EDGE_MIN2`), the 0.001 of the [small corners](#small-corners). Found twice
   independently, on own cuts and on neighbours' cuts. 112 WMOs, stage 1 alone: 0.0004 +46 / −0, 0.0006 +71 / −1, **0.001 +81 / −2**, 0.0012 +81 / −22, 0.0016 +80 / −41. Off: 29_18 −22, 29_19 −6, 46_52 +5 / −36. Seen from above, as the rule was until 2026-12-24, 46_52 lacks its last two floors (1425, a side 0.0306 yd long from above and 0.042 in 3D, and 7752) and has two in another order; the 81 WMOs do not tell.

**The clip makes the file's corners.** On 1543 floors of other models with exactly one cutter 4221 of 4364 cut corners are the file's (`cc.py` scratch); most of the other 143 are corners of the cutter's own floor.

The constants are sharp. Replay of every own cut on its captured inputs (`rpcap.py`, `rpscr.py` scratch: 11001 receivers in 6 s, recorded rings made, 8315): clearance
1.99 / 1.995 / 2.005 / 2.01 yd 8113 / 8164 / 8167 / 8106; `CLIP_EPS` 0.048 / 0.052 8301 / 8276. The ring order is C's as clipped, from its first corner left: one edge later or
earlier 7108 / 7088 against 8261, reversed 6917.

<a id="cut-float32"></a>
**It runs in float32: model coordinates in stage 1 (`WMO_CLIP_F32`), stored ones in stage 2.** Every operation is rounded. An edge's plane is the plane of three corners, the edge's two and the **first one raised by 2 yd**
(`CLIP_PRISM_SIDES`): its normal times the reciprocal of its length, through the first corner, distance (nx x + ny y) − d. In stage 2 that length is rounded before its reciprocal; in stage 1 the rounding [depends on the model's age](#three-arithmetics)
(`OWN_CUT_ARITHMETIC`), for a triangle's own plane too. A crossing is p + (q − p) t with t = sp / (sp − sq), p before q in the ring; the floor's plane is its
[frame](#frame), but its d always −((nx x + nz z) + ny y); a corner's height over it ((nx x + ny y) + nz z) + d; the clearance plane is that plane through vertex 0 raised 2 yd straight up.

The parts of the arithmetic, one changed at a time (`w_bs.py` scratch: corners that neighbour cuts made on 29_18, equal to a corner of the file bit for bit, of 5970):

| | exact |
|---|---|
| Newell normal, heights summed (x + z) + y (until 2026-12-22) | 3456 |
| heights summed (x + y) + z | 3658 |
| the frame's normal for merged floors | 4087 |
| the frame for every floor | 4230 |
| crossings from the lower to the higher corner → in ring order | **4242** |
| the raised plane as d − 2 nz / its d summed x, y, z / heights summed x, z, y | 3921 / 3934 / 4040 |
| the height clips before the edges / the raised plane first | 2445 / 4199 |
| edge planes divided by the length / through the second corner / through the lower corner | 1595 / 1414 / 2081 (on 3658) |

- d summed (x + z) + y for the uncut triangles too, on the same base: 29_18 4199 → 4221, 29_19 606 → 613, the own cuts of 46_52 4727 → 4746.
- **The own cut**, 6880 of its corners on 46_52 bit for bit: 64 bit 4036, float32 4793 (rings: 46_52 +2 / −0, 116 WMOs −2; ring scores cannot tell the two apart, the bits can). Changed alone, against 4727 of the corners before the pool:
  crossings against the ring's direction 4565, from the inner / outer corner 4635 / 4617, from the lower / higher 4638 / 4653, from the nearer / farther end 4622 / 4628; p (1 − t) + q t 3345; t in 64 bit 4583, t by the reciprocal 4663;
  the frame of a joined polygon for all 4709, of a triangle for all 4197; the raised plane as d − 2 nz 4663, its d summed x, y, z 4686; heights summed x, z, y / z, y, x 4619 / 4622, relative to vertex 0 4575.
- **The side planes of the own cut** (floors under exactly one own cutter, whole corpus; `w_i2.py`, `w_i18.py` scratch). Stored z shows the last bits only near sea level, x and y never. Exact corners by the line they lie on:

  | Side plane | unshared edges (497) | inside the floor (402) | edges two floors share (1046) | heights on unshared edges (242) |
  |---|---|---|---|---|
  | the edge's 2D perpendicular, length rounded (until 2026-12-23) | 449 | 334 | 875 | 202 |
  | the same, length unrounded | 461 | 351 | 916 | 214 |
  | three corners, the second one raised, unrounded | 462 | 341 | 903 | 219 |
  | three corners, the first one lowered 2 yd, unrounded | 459 | 350 | 914 | 214 |
  | **three corners, the first one raised 2 yd, unrounded** | **470** | **365** | **925** | **222** |

  Over 215 models 32066 → 32246 corners bit for bit; 46_52 stage 1 4746 → 4924 of 6880, 60_1 33 → 30 of 89, the other tiles the same. No ring changes on the five tiles. The floor's plane, the raised one, the order of the clips and every
  other step of the arithmetic, changed alone on 2690 corners near sea level (2094 exact, by chance about 70%), are lower; double precision for every dot product gives 1897.
- **The builds of 3.0 age, tests that failed** (384 clean corners of a joined polygon's normal; the rule 381): all 2^16 patterns of rounding with a length's squares and sum as one switch 364, per component 364, edge vectors or cross products kept 365, the first or last triangle rounded apart 366, normalised twice 365, another base corner or fan 351, sums of cross products 322 to 348.
- **In stage 2 the length is rounded:** 29_18 4221 of the corners exact, unrounded 2109; 29_19 613 against 422–603 for every other form of the plane.
- <a id="three-arithmetics"></a>**A model's own cut ran in one of four builds of the tool, by when the WMO was exported (verified bit for bit; `OWN_CUT_ARITHMETIC`, `_BUILDS`, `models.wmo_age`).** The same steps, rounded differently: stage 1 ran once per model, when it was last exported, and the tool was built anew between the expansions, as with the [walkable limit](#tool-versions):

  | | rounded to float32 | the WMO's group files | models |
  |---|---|---|---|
  | `'53'` | only what is stored: vectors, d, distances, a joined polygon's areas and shares; the upright planes through the cut floor's own edges have their d from the normal before it is stored | all as in the 2.4 client (1039 WMOs) | FARM, TAURENHUTD, WALLPIECESTAIRS01, PVP_TAURENGATE01, MD_GOLDMINE, 60_1's DRAGONISLES_C |
  | `'sse'` | every operation but a length's squares, sum and root; for the triangles of a joined polygon the squares are, and 1 / length is not | new in the 3.0 archives, MOHD flag 4 not set | TUSKARR_HUT01, 02, 03, WINTERORC_FORGE, HOVEL, WINTERTAUREN_GUARDTOWER, SHIPWRECK_B, DUSKWOOD_BLACKSMITH |
  | `'expression'` | the result of every statement, not the steps inside one: products and partial sums, sp − sq, (q − p) t | new in the 3.0 archives, MOHD flag 4 set | TUSKARR_HUT04, WINTERORC_TOWER, MD_GOLDMINE_VARIANTB, REDRIDGE_HUMAN_FARM, the LUMBERMILLs |
  | `'24'` | every operation, as in stage 2 on all 307 tiles with triangles | new in patch.MPQ, patch-2.MPQ or patch-3.MPQ (445 WMOs) | WINTERORC_FORTRESS, COUNCILHUT, PVP_ALTERAC_ENT01, TRANSPORTSHIP, CTFNIGHTELF_A, CTFORC_A, NERUBIAN_TEMPLE01, DWARVEN_PVPSNOWTOWER |

  Right corners of the sharp ones (the recorded height leaves under 4 float32 steps for the corner's z in the model):

  | | sharp | `'24'` | `'53'` | `'sse'` | `'expression'` |
  |---|---|---|---|---|---|
  | HUT04 | 476 | 312 | 332 | 315 | **476** |
  | TOWER | 415 | 347 | 358 | 343 | **415** |
  | MD_GOLDMINE_VARIANTB | 586 | 281 | 289 | 265 | **586** |
  | SHIPWRECK_A | 258 | 166 | 173 | 155 | **258** |
  | PIRATESHIP_PLANK | 476 | 410 | 421 | 411 | **475** |
  | WINTERORC_BARRACKS | 1062 | 833 | 878 | 835 | **1061** |
  | HUT01 | 1245 | 900 | 703 | **1245** | 720 |
  | FORGE | 1059 | 776 | 701 | **1059** | 709 |
  | WINTERTAUREN_GUARDTOWER | 597 | 480 | 418 | **594** | 428 |
  | FORTRESS | 2183 | **2183** | | | |

  Both new patterns are sharp: each of 27 single changes of `'sse'` loses 4 to 730 of 3142 corners, each of 47 of `'expression'` 2 to 538 of 1735 but for three that change nothing.
  **The sorting is not exact.** None of the 12 `'sse'` models has MOHD flag 4 and 10 of the 13 `'expression'` ones of 3.0 age have it, but SHIPWRECK_A, PIRATESHIP_PLANK and SMOKEHUT are `'expression'` without it, and so are three of patch age that get `'24'`: WINTERORC_BARRACKS, ND_WINTERTAUREN_GUARDTOWER, SLAUGHTERHOUSE. Nothing else in the files separates them (about 25 fields of the root
  and the groups, changed chunks; the archives hold no file times). `'53'` is exact on most (below).

  `wmo_ages.py` compares the group files with the 2.4 client's and with the CRC lists of the 3.3.5 archives and writes `wmo_ages.txt`; no recorded file is read.
  - **Rings:** 29_18 5731 → **5734 of 5734**, 46_52 9169 → 9174, nothing lost. The corpus at its real places without neighbours, by age (recorded / `'24'` / `'length'` / `'53'`): 2.4 54,231 / 50,576 / 50,575 / **50,592**; 3.0 42,869 / 41,395 / **41,413** / 41,394; patches 30,845 / **30,238** / 30,235 / 30,222. Each age is best with its own: 122,243, with one for all 122,208 to 122,223. With `'sse'` and `'expression'` for `'length'`: 46_52 9176 → **9185**, nothing lost on the five tiles; the corpus 3.0 41,417 → 41,423 (+9 / −3, the three on SHIPWRECK_A and SHIPWRECK_D).
  - **Bits:** normals of the merged floors 46_52 4152 → 4385 of 4758, 60_1 206 → 223 of 235; portal corners 33,020 → 34,456 of 37,788 and 457 → 559 of 664; on 32_23 and 29_19 every normal and distance is right, on 29_18 all but 3.
  - **Nothing else depends on the age.** 37 changes of the other rules, one at a time (limits of the cut, the merge, the sources, the finish, the link drop), on 81 WMOs (release, 2.4, 3.0, patch: 2694 / 2752, 1652 / 1682, 3099 / 3186 and 1071 / 1102 rings): each one loses or changes nothing in every age (`y_14.py` scratch).
  - The border between `'53'` and the next is 2.4 and not the 3.0.1 alpha: WINTERTAUREN_GUARDTOWER, in the alpha as it is now, has `'sse'`.
  - <a id="build-53"></a>**`'53'` keeps a normal in the registers (verified).** Bench: 127 WMOs of the 2.4 age at 225 places on 77 tiles, the corners their own cut makes, bit for bit. Before 19,506 of 20,712, 151 places exact; **20,198 of 20,717, 202 places** with three changes, found by varying every operation of each of the four kinds of plane apart (8471 single cuts):
    - an upright plane through an edge of the floor that is cut takes d from the normal before that is rounded; the planes that split the floor, through the edges of what is left of the cutter, take it from the stored one. Corners 19,671 → 19,966; the splitting planes too, or only its x or y, is less;
    - a joined polygon's areas, their sum, its reciprocal, the shares and the shares' products are rounded (`_Build` step `area`): of 16,259 corners on joined floors 15,873 → 15,939, one of the five less 15,934 and lower;
    - but the sum adds each triangle's length straight from the register, before it is stored as its area (`added`): of 13,644 corners on joined floors 13,570 → 13,595, the unrounded sum of stored areas 13,565, a rounded sum of them last 13,578. The [3.0 build](#three-arithmetics) adds the stored ones: with this 10,126 → 10,039 of 10,867 on 51 of its WMOs.
    - No fourth change gains: some 250 others leave 16,933 of 17,008 or lose (the height plane or the raised plane from the unrounded normal or any of its parts, the distances kept, the order of the sums, another corner first, the crossing from the other end, vector sides, products or lengths rounded or kept). All 2048 ways to keep or round the 11 steps for every plane alike gave at most 1020 of 1034 polygons on DRAGONISLES_C, before 1017, now 1032.
    - Whole tiles, floors to the bit: 14_51 5078 → 5159 (found 5230 → 5234), 35_20 1579 → 1717, 36_24 2154 → 2258 (2817 → 2818), 27_45 2349 → 2429, 48_18 2571 → 2579, 46_41 2967 → 2972, 60_1 1031 → **1048 of 1048**, none fewer anywhere.
    - With [the matrix](#placement) for tilted places **20,588 of 20,716, 210 places**. Left: TOWNHALL_NOWALL (377 of 423) and DUSKWOOD_BARRACKS, both changed since 1.12, ELVENDESTROYERWRECKFRONT (79 of 117), WALLPIECERUIN02 (44 of 55), and ten places that lack 1 to 4 corners each. DUSKWOOD_BARRACKS, changed between 1.12 and 2.4, is right in 4 of 5 wrong cuts when the splitting planes' dot products are rounded. Smallest case: UNDEAD_SKULLTOWER01 (49_51), 9 cuts, 18 of 20 corners.
  - `'24'` and `'53'` are what one x87 program does with the FPU at 24 bits (as Direct3D sets it) and at 53 (the default); `'sse'` looks like SSE scalars with the lengths left on the FPU, `'expression'` like a compiler that rounds at every assignment (the names say how it rounds; which setting did it is a guess). Clean: both lines between vertices of the model, height near enough to 0 to show the last bits
  (`w_l3.py`, `w_l8.py`, `w_l20.py` scratch).
- What is left there: 1255 corners on 46_52 within 5 mm, most of them only in the last bits of z. Where two floors cut each other along one line, the file has one of the two versions, the one stored first.
  For 832 of the near ones the same two lines through other corners give the file's bits (471 for a made-up target): there our cuts came in another order (`w_prov4.py`, `w_alt.py` scratch).

<a id="own-cut-passes"></a>
**A WMO's own cut goes in passes over one list, its cutters out of a tree (`pm4gen._own_cut_passes`).** The merged floors of all its groups are one list in seed order, and each both cuts
and is cut:

1. a pass walks the list; a floor that an entry cuts leaves it, and its parts go to the **front**, where this pass does not look
   again: one cutter per floor and pass. Passes repeat until nothing cuts;
2. the cutters come leaf by leaf out of the [tree](#yard-tree) over the model's header box (`MOHD`), with leaves of 3 whole yards or less;
3. in a leaf the polygons stand in creation order: the ones the merge never joined, the joined ones, then the parts as they were made. The first one that cuts wins.

<a id="yard-tree"></a>
**The tree (`pm4gen._Tree`, verified): a k-d tree in whole yards.** A WMO's own cut and the cut over the tile use the same one:

- The root is the box of everything in it, its corners cut to integers as C++ does, toward zero: `(int)low` to `(int)high`, both included. For a model that is the header's box, for the tile the box whose size stands in [MSHD](#mshd).
- A node is halved on its longest axis (of equal ones y before the height before x): `mid = (low + high) >> 1`, low half `low..mid`, high half `mid + 1..high`. A model's node is a leaf when `high - low` is at most **2**, a tile's after **8 halvings**. No count of polygons stops it.
- A polygon is in every leaf that its box touches, the box made **1.0 yd larger** on every side and then cut to integers toward zero, `(int)(low - 1.0f)` to `(int)(high + 1.0f)`. In that order: cast first, the two differ for low corners between 0 and 1. (The high side never decides which leaf comes first.)
- The leaves of the floor's box (2 yd more on top) are read low half first.

Evidence:

- **Pairs of cutters.** Over the corpus the file's corners decide which of two own cutters came first in 2433 cases (to one float32 step in x and y, 0.00004 yd in z). The tree is right in 2359 (97%; 2346 with the cast before the yard is added), creation order in 1710, the best rule before in 2138. The yard is exact: 0.9 / 0.95 / 1.05 / 1.1 yd 2256 / 2293 / 2324 / 2281. Of 13,824 combinations of box, casts, margin, halving and
  stop size it is the best (mean 2018, spread 68). Over the tiles 1142 of 1176 pairs, creation order 1058 and never right against the tree.
- **Rings.** Against the octree and creation order before: 32_23 +40 / −0, 29_18 +148 / −0, 29_19 +11 / −0, 46_52 +536 / −20, 60_1 0; 215 WMO models of the corpus (`s1bench.py` scratch) 29471 → 30668 of 31346 different rings; the cast after the yard 46_52 +23 / −0, the others 0, the corpus +61 / −0.
- **[Polygon order](#msvt-msvi)**, a check without rings: right on every tile to 0.980–0.997 (0.916–0.996 before); the cast after the yard alone 46_52 0.984 → 0.991.
- **Each part changed alone**, the corpus models (gained / lost, of 30732): halving toward zero +7 / −915, the polygons' corners rounded down instead of toward zero +7 / −1024, the root's corners down +8 / −1145, up +9 / −956, no margin +14 / −1700,
  2 yd of margin +13 / −1765, leaves of 1 / 3 +6 / −417, +1 / −420, the axes in turn instead of the longest 0 / −177, ties by the height, y, x 0 / −3, by y, x, height 0 / −7, any other order −50 to −54.
- **On the tile the tree is 8 levels deep everywhere (`TILE_TREE_DEPTH`, verified)**, whatever the size of the box: the [order of the links](#link-order) has no error on the five tiles, 13 with 7 levels and 12 with 9. A leaf size of 66 yd stood here before; the leaves it needed differed by tile (29_19 under 53.5 yd, 32_23 under 56.8, 46_52 73 or more), each time the size of the ninth halving. The floors are the same with 56 to 70 yd (71: 29_18 −29, 55: −29, 48: −51). Not it: a node that splits by the number of its polygons (triangles, merged or final floors, 16 to 2048 of them: at best the 4 errors).
- **A model's tree is not cut at 8 levels:** 46_52 loses 664 floors with 8, 624 with 9, 32_23 12 and 8; 81 WMOs lose 2 rings with at most 12 levels, none with 15. Its leaves of 3 cells are sharp: high − low ≤ 1 loses 60 rings for 2, ≤ 3 32, ≤ 4 63. The planes it needs on 29_18 were measured first, to 0.05–1.4 yd: s1 15684 and 15588, s0 10022 and 10079, height 422–423.

- The passes, each changed alone, on the base without the grid (32_23 / 29_19 / Hut03 + Hut04 + Tower, 1195 / 583 / 1619): parts visited in the same pass 1184 / 561 / 1576; every cutter in one pass 1173 / 554 / 1565; parts left in the floor's
  place 1161 / 570 / 1534; cutters as they stood when the pass began 1191 / 583 / 1532; uncut cutters 1172 / 583 / 1505. Slots freed by a cut are not used again (every way of reusing them: huts 1544–1555).

<a id="tile-list"></a><a id="neighbour-cutters"></a><a id="neighbour-passes"></a>
**The cut over the tile: every floor of every object in one list (`TILE_ONE_LIST`, `pm4gen._one_list`; verified by the [polygon order](#msvt-msvi)).** The M2s' triangles in MDDF order, then the WMOs' in MODF order, merged; each polygon both
cuts and is cut, by its own object too:

1. a pass walks the list; a floor that an entry cuts leaves it, and its parts go to the front, the last made first, not looked at again in that
   pass: one cutter per floor and pass, until nothing cuts;
2. the first entry that cuts wins, leaf by leaf out of the [tree](#yard-tree) over the tile's placements (8 levels), in a leaf in the order the entries were made: every uncut polygon of the tile that nothing was joined to, then the
   joined ones, then all parts. A part cuts from the moment it is made;
3. the list is merged again in the order it ends in; a joined polygon takes its receiver's place.

<a id="one-merge"></a>**Both merges run over the whole list, not object by object (verified, 2026-12-23).** An M2 joins M2s and a WMO floor joins WMO floors of its surface class, whatever object they belong to. On 56 tiles of the corpus the last merge makes 13 polygons out of two objects, and 10 of them are in the files (29_18 msur 1791, a
HumanTwoStory and a FARM; tiles 38_44, 37_44, 28_46, 43_40, 43_41, M2s). For the first merge no polygon tells: one list or object by object give the same floors on the five tiles and on 27 others.


It replaced a list of the WMOs alone with each M2 by itself: 32_23 +6, 29_18 +225 / −13, 29_19 +59 / −1, M2s 32_23 539 → 550 of 551. WestfallShed 1113214, where no order of the cutters gave more than 2 of 6 polygons, is right as a whole.
Changed alone (29_18 / 29_19, reference 5267 / 674): unjoined first per object 5238 / 673, no unjoined first 4800 / 631; M2s first but only cutting 4970 / 622; parts in their floor's place 4866 / 622; the walk from the back
4591 / 590; the last merge floor by floor 5249 / 673; the fan triangles instead of the merged ones into the last merge 5243 / 674.

**The floor's height range.** Which polygons can cut one is first asked by their boxes; the box needs a yard more in height, because a joined floor's plane can pass its own corners by up to 1/6 yd (29_18 +2 / −0).

**The merges keep every polygon's own corners (`pm4gen._ring_merge`).** Two corners match when they are themselves within 5 mm on each axis, and at a joint the receiver's stay; in stage 2 from the start, in stage 1 after the cut (`STAGE1_RING_MERGE`; off: 29_18 +2 / −2, 46_52 +2 / −4).

<a id="corner-pool"></a>
**Corners closer than 10 mm on every axis are one, over the whole tile (`TILE_WELD`, `pm4gen._pool_corners`, `_PointPool`), and before that over each model (`_pool_stage1`).** The last step of both stages; on the tile after the [frames](#frame) and the links. Polygons in file order; each corner is compared with the earlier
corners **as they came in, the newest first**, and takes the place of the first one within 0.01 yd on all three axes. That place can itself be an earlier corner's, so corners chain: one can end up more than 10 mm from where it was. The corners of [portals and links](#mslk-links)
are pooled the same way, but there the one [made first](#portal-pool) of several near ones wins. Evidence:

- the model's pool (2026-12-23): 29_18 +8 / −0, 32_23 +5 / −0 (every WMO floor of the tile exact), 46_52 +34, 29_19 and 60_1 0. A floor beside a pooled corner takes another neighbour first, which had looked like an exception to the order of the cutters;
- six missed floors of 29_18 (msur 1046, 1100, 1769) and 29_19 (121, 122, 214) have the file's normal and d bit for bit before the pool; only the pool moved their corners elsewhere;
- against the first pooled corner within reach (until 2026-12-23) 29_18, 29_19 and 46_52 +3 / −0 each, 32_23 and 60_1 0, the corpus +3 / −0. Compared as they came in, but the first 29_18 +2, 29_19 +2, the nearest +3, +2; the newest of the pooled ones +1, 0;
- the radius is sharp (29_18, 29_19 against the old rule): 9 mm +1 / −24, +3 / −2; 9.5 mm +1 / −20, +3 / −1; **10 mm +3 / −0, +3 / −0**; 10.5 mm +3 / −3, +3 / −0; 11 mm +2 / −13, +3 / −1; 12.5 mm +2 / −33, +2 / −3;
- for the portals the newest one is wrong: 32842 of the 37321 corners on 29_18 bit for bit, the first 36166;
- in 614 of the 616 recorded files no two different corners are closer: the closest pairs are 10.01 mm apart on their largest axis, and pairs become common
  just above; WMO, M2 and mixed pairs alike (`closepairs.py` scratch). The exceptions, unexplained: 42_49 (2 M2 pairs) and 22_18 (15,841, nearly all in one object).

### M2 floors

Class 3 polygons (key 0) on the M2 placements' collision. Unlike WMO floors they have no stage 1 and keep lone polygons (tree tops have no
link at all).

**The rules (working; `pm4gen.m2_floors`, `_m2_triangles`, `verify.py`).**

1. The collision mesh placed with the [scale](#m2-scales) and the full rotation and **rounded to float32 in the stored frame** (every
   uncut corner bit for bit). Bind pose: M2 collision has no bones.
2. Not of a [narrow model](#not-baked). Walkable triangles of at least **1 yd²** (kept ones down to 1.035, dropped up to 0.918; the filter acts on triangles,
   not merged polygons: windmill t9 is lone because its neighbour t8 was dropped).
3. The rest is [stage 2](#tile-list), with the WMOs: clipped to the tile, [merged](#merging) as one class, cut in the one list, merged, [finished](#finish), in the [corner pool](#corner-pool).

**Exact polygons: all of them** (32_23 551 / 551, 29_18 232 / 232, 29_19 82 / 82). One too many is made: a triangle of 0.029 yd² on shed 1113213 of 32_23 (`camGoto 4628.5 -313.6 284 0 -60`).
The ten the docks of 29_18 lacked, and five on 32_23, came from [scales](#m2-scales) up to 0.3 off ([before](../Tools/PM4Research/wmo-floor-history.md#m2-scales-before-the-decoding)).

### Reference generator and chunk diff

`pm4gen.py` rebuilds a tile from the ADT, the WMOs and the M2s and writes a complete PM4 file (`pm4gen.py X_Y FILE`; `tile_file`, `write_pm4`): every chunk in the file's order, with the floors of the neighbour tiles for the links over
the border. `pm4diff.py X_Y FILE` writes it and compares it with the recorded one field by field. Without a FILE it scores each stage alone, fed with the file's own upstream data.

<a id="file-score"></a>**The written files against the recorded ones** (2026-12-24, `pm4diff.py X_Y FILE`; the polygons are paired by shape, every other field is read on the paired ones; "a, b / n": equal bit for bit, equal within the
tolerance named, of n). MVER, MDBH, MDOS and MDSF are identical on all five. Beyond these:

- **32_23: every chunk but MSHD**;
- **29_18 and 29_19: every chunk** but MPRL and MPRR, whose terrain (the root ADT) we lack;
- **46_52: every chunk but MPRL and MPRR** (one contact and 72 of 262,144 cells); 60_1: **every chunk but MPRR** (16 cells).

| field | 32_23 | 29_18 | 29_19 | 46_52 | 60_1 |
|---|---|---|---|---|---|
| polygons (MSUR) in both | 1900 / 1900 | 5966 / 5966 | 848 / 848 | 9189 / 9189 | 1048 / 1048 |
| MSUR class, vertex count, object height | 1900 / 1900 | 5966 / 5966 | 848 / 848 | 9189 / 9189 | 1048 / 1048 |
| MSUR link count | 1900 / 1900 | 5966 / 5966 | 848 / 848 | 9189 / 9189 | 1048 / 1048 |
| MSUR normal, triangles (2e-7) | 671, 671 / 671 | 2131, 2131 / 2131 | 310, 310 / 310 | 4418, 4418 / 4418 | 813, 813 / 813 |
| MSUR normal, 4+ corners (2e-7) | 1229, 1229 / 1229 | 3835, 3835 / 3835 | 538, 538 / 538 | 4771, 4771 / 4771 | 235, 235 / 235 |
| MSUR distance, triangles (2 mm) | 671, 671 / 671 | 2131, 2131 / 2131 | 310, 310 / 310 | 4418, 4418 / 4418 | 813, 813 / 813 |
| MSUR distance, 4+ corners (2 mm) | 1229, 1229 / 1229 | 3835, 3835 / 3835 | 538, 538 / 538 | 4771, 4771 / 4771 | 235, 235 / 235 |
| next pair in the same order | 1899 / 1899 | 5965 / 5965 | 847 / 847 | 9188 / 9188 | 1047 / 1047 |
| MSVT corners (1 mm) | 7343, 7343 / 7343 | 23164, 23164 / 23164 | 3262, 3262 / 3262 | 33497, 33497 / 33497 | 3407, 3407 / 3407 |
| MSCN polygon points, triangles (6 mm) | 671, 671 / 671 | 2131, 2131 / 2131 | 310, 310 / 310 | 4418, 4418 / 4418 | 813, 813 / 813 |
| MSCN polygon points, 4+ corners (6 mm) | 1229, 1229 / 1229 | 3835, 3835 / 3835 | 538, 538 / 538 | 4771, 4771 / 4771 | 235, 235 / 235 |
| MSLK flag 1 (+ ours only) | 2730 / 2730 | 5232 / 5232 | 754 / 754 | 11746 / 11746 | 2192 / 2192 |
| MSLK flag 2 | 1723 / 1723 | 9431 / 9431 | 1222 / 1222 | 9399 / 9399 | 165 / 165 |
| MSLK flag 4 | 245 / 245 | 497 / 497 | 46 / 46 | 1453 / 1453 | 73 / 73 |
| flag byte, flag 2 links | 1723 / 1723 | 9431 / 9431 | 1222 / 1222 | 9399 / 9399 | 165 / 165 |
| flag byte, flag 4 links | 245 / 245 | 497 / 497 | 46 / 46 | 1453 / 1453 | 73 / 73 |
| edge index, flag 2 links | 1723 / 1723 | 9431 / 9431 | 1222 / 1222 | 9399 / 9399 | 165 / 165 |
| MSCN link points, flag 1 (3 mm) | 2730, 2730 / 2730 | 5232, 5232 / 5232 | 754, 754 / 754 | 11746, 11746 / 11746 | 2192, 2192 / 2192 |
| MSCN link points, flag 2 (3 mm) | 1723, 1723 / 1723 | 9431, 9431 / 9431 | 1222, 1222 / 1222 | 9399, 9399 / 9399 | 165, 165 / 165 |
| MSCN link points, flag 4 (3 mm) | 245, 245 / 245 | 497, 497 / 497 | 46, 46 / 46 | 1453, 1453 / 1453 | 73, 73 / 73 |
| MSPV portal corners, flag 2 (1 cm) | 6916, 6916 / 6916 | 37883, 37883 / 37883 | 4896, 4896 / 4896 | 38093, 38093 / 38093 | 664, 664 / 664 |
| MSPV portal corners, flag 4 (1 cm) | 980, 980 / 980 | 2004, 2004 / 2004 | 188, 188 / 188 | 5912, 5912 / 5912 | 298, 298 / 298 |
| links to other tiles, flag 1 | 0 / 0 | 63 / 63 | 63 / 63 | 128 / 128 | 41 / 41 |
| links to other tiles, flag 2 | 2 / 2 | 89 / 89 | 89 / 89 | 101 / 101 | 12 / 12 |
| links to other tiles, flag 4 | 0 / 0 | 15 / 15 | 10 / 10 | 9 / 9 | 0 / 0 |
| MPRR cells of the same type | 262144 / 262144 | – | – | 262072 / 262144 | 262128 / 262144 |
| MPRR leaves (square, type, liquid height) | 8059 / 8059 | – | – | 8440 / 8500 | 3594 / 3595 |
| MPRL contacts (leaf square, polygon; + ours only) | 1146 / 1146 | – | – | 919 / 920, +2 | 389 / 389 |
| MPRL edge index | 1146 / 1146 | – | – | 919 / 919 | 389 / 389 |
| MPRL position (2 cm) | 1146, 1146 / 1146 | – | – | 919, 919 / 919 | 389, 389 / 389 |

**[MSHD](#mshd)** is right on 29_18, 29_19, 46_52 and 60_1; on 32_23 the height is 101 for 106: **input data we do not have**. Its lowest object is the M2 STONETALONWATERWHEEL (uid 1117456), whose header box ends 37.70 yd below the origin in 1.12 and 2.4, 37.76 in 3.3.5 and 46.46 in 7.3.5; the file asks for more than 45.40 and at most 47.06, and with the 7.3.5 box the three numbers are the file's, 455 106 454. Not comparable: the root ADTs of 29_18 and 29_19 are not in the data folder, so their MPRR and MPRL cannot be generated.

Each stage alone, 32_23:

| stage | reproduced | notes |
|---|---|---|
| MPRR cell types | 262144 / 262144 | |
| MPRR liquid heights | 6870 / 6870 | |
| MPRR nodes from the file's cell types | identical | |
| MSCN polygon points | 1900 / 1900 within 4 mm, 1874 bit for bit | |
| MPRL interior contacts | 99 / 99 (0 extra) | |
| MPRL edge contacts | 1047 / 1047 | |
| MSLK same-tile links (owner, edge, target) | 4698 / 4698 | none extra |
| MSUR class byte on matched WMO floors | 1349 / 1349 | |

## What is left

**Scores (2026-12-24; exact rings).** The whole files, field by field: [the table](#file-score).

| | 32_23 | 29_18 | 29_19 | 46_52 | 60_1 |
|---|---|---|---|---|---|
| WMO floors | **1349 / 1349** | **5734 / 5734** | **766 / 766** | **9189 / 9189** | **1048 / 1048** |
| generated | 1349 | 5734 | 766 | 9189 | 1048 |
| M2 floors | 551 / 551 | 232 / 232 | 82 / 82 | | |

Each rule turned off alone (gained / lost): the [tree](#yard-tree) of the own cut (against the octree before it) 32_23 0 / −40, 46_52 +20 / −536, the others 0; the tile's 29_18 0 / −148, 29_19 0 / −11, the others 0; on older pipelines the [one list](#tile-list) 0 / −6, +13 / −225, +1 / −59, +2 / −31, 0 / −1.

<a id="misses"></a>
**Where the misses are.** None of the 18086 recorded rings of the five tiles is missed and none is too many (2026-12-24).

- <a id="height-step"></a>**One float32 step in a corner the own cut makes** decides floors. With the file's value on the shared corner 661, 663, 616, 752 and 753 come out right. The other eight this explained (29_18 msur 202, 204, 1083; 46_52 5037, 5039, 4934, 5441, 5442) came with the [arithmetic by age](#three-arithmetics).
  616, 661, 663, 752, 753, 164, 26, 27 and 3663 came with the builds of 3.0 age.
- 46_52 msur 979 came with [the order of a model's links](#dropped-polygons): a 0.31 yd² polygon that cut it is dropped now. 72, 1425, 2100 and 7752, open until 2026-12-24, needed [the area of a cut's part](#finish), [3D sides](#short-side) and [the graph points](#dropped-polygons).
- **Other tiles** (215 WMO models with rings on two or more placements, without neighbours; `s1bench.py` scratch): 30740 of 31346 different rings (98%). Whole tiles with every object at its real place (29 tiles, `own_z_tile.py` scratch): 49322 of 50692 WMO rings (97.3%), 172 more than before the model's corner pool.

<a id="work"></a>**The work, in order of payoff:**

1. The [own cut's build](#build-53) of the 2.4 age: 15 of 225 places are not exact yet.
2. **The links** ([the link rule](#link-rule)): the last 32 the file lacks and the last 48 lost.
3. **MPRL**: the [contacts](#contact-rule) are done but for 31 missed and 22 too many of 37,258 away from missing objects; what whole files still have wrong comes from the terrain leaves and the extra floors.

More witnesses with coordinates: [history](../Tools/PM4Research/wmo-floor-history.md#own-cut-what-is-still-wrong).

### Open questions

1. MSLK: identical on the five tiles (2026-12-25). Other tiles: the arithmetic of their WMOs' [builds](#three-arithmetics) and models that changed.
2. MPRL: one leaf of 46_52, cells (376, 144) to (379, 147): the ways of msur 2032 cross floor 2034, a strip of 0.17 yd² (0.157 yd inside it, so no rounding), and the file has its contact all the same; swapped contacts in a leaf (49_39).
3. What tells the [builds](#three-arithmetics) apart in the game files. Measured on 199 placements of 137 WMOs that are not of 2.4 age (`zu.py`, `zv.py` scratch), nearly every model has all its corners right in exactly one build. The rule's exceptions:
   - `'expression'` instead of `'24'`: ND_VRYKUL_TOWER_01, TOWER_02 and DWELLING_01, ND_HUMAN_TOWNHALL, ND_WINTERORC_BARRACKS, ND_WINTERTAUREN_GUARDTOWER, ND_IRONDWARF_LARGEBUILDING, ND_NERUBIAN_TEMPLE06, ND_FORSAKEN_SHIPWRECK_CHUNK02, REDRIDGE_BARRACKS, REDRIDGE_TOWNHALL, BLACKROCKORCGREATHALL, SLAUGHTERHOUSE. All of them are in patch.MPQ and in no later one; the 12 of patch-2 and patch-3 are all `'24'`, and 16 of patch.MPQ too: the tool changed while the files of patch.MPQ were made;
   - `'expression'` instead of `'sse'`: SHIPWRECK_A, PIRATESHIP_PLANK, ND_WINTERTAUREN_SMOKEHUT; `'24'` instead of `'expression'`: ND_VRYKUL_CLIFFHANG02.
   - **The export's date would tell, and the client does not have it:** the archives' file times are all 0, the blocks of patch.MPQ stand in alphabetical order. Of 150 numbers from the files (MOHD, MOGP, MOPY, MOBA, MOBN, MOVI's order, the vertex colors, the archive) none parts the 16 from the 13 with fewer than 8 errors. Older versions of the same WMOs in lichking.MPQ have other geometry. The planes of the portals (MOPT) show the exporter's own rounding: products kept in `'expression'` models (75 of 76), rounded in `'sse'` ones (6 of 8), but in patch.MPQ kept in both kinds.
4. Object cover: a chunk of 46_52 the file splits with nothing near it (53 cells), one square of 60_1 (16 cells), and the last bit of a [ray's distance](#first-face) to a WMO's face.
5. Floors under WMO liquid: whether they cut others, and the smallest normal z (between 0.144 and 0.300).
6. WMO floors: why 22_18 breaks the 10 mm and small-corner limits.
7. MSUR order: right on the five tiles (2026-12-25). 29_18 msur 1171 had stood at 2035: a cut leaves a sliver of 0.0043 yd² beside it, which the last merge joins to it, in the sliver's place. We had dropped WMO parts under 0.01 yd² before that merge; only the [finish](#finish) after it does. Other tiles: 47_52 1, 20_38 2, 36_24 2, 49_39 3 polygons out of order.

## Ruled out: do not retry

Each entry was measured and lost against the rule now in place. Scores are matched polygons (32_23 unless noted; M2
scores 32_23 / 29_18 / 29_19). Where a flag is named, it is a `pm4gen` flag left at its default so the test can be
rerun; `pm4gen.reset_flags()` restores the defaults. Functions that only a ruled-out flag calls live in
`Tools/PM4Research/pm4gen_ruled_out.py`.

**A result can flip after a big change** (tested before the present cut and merge rules, a cross-product corner test and merging across groups both lost; both are rules now). After such a change,
rerun the cheap entries that touch the changed stage. The entries under [Older pipelines](#older-pipelines) are the ones to distrust most.

**Terrain (MPRR)**
- Steep test per cell (a triangle crossing the cell's interior) instead of per 2 × 2 square: 0.6% of cells wrong.
  Vertex normals (MCNR or smoothed) per vertex or interpolated: 3× more false steep cells. A 2 × 2 or 3 × 3 opening of the
  walkable cells: explains 15% of the extras. Threshold 0.6 instead of 0.6018: 570 squares wrong.
- **Near, for the last cells** (2026-12-24): the overlap test with the box 0.01 yd smaller, 32_23 18 new wrong cells, 46_45 56; squares also split by triangles up to 1.1 yd higher, 46_52 +53 / −120, 60_1 0 / −71; rays skipped outside a group's box, no cell changes. 16 of 60_1's 23 cells hang on one ray at (835.42, 32264.58): a face looking down (margin −0.0054, 19.175 yd up) comes before one looking up (19.197 yd), the file says inside.
- <a id="cover-tests"></a>**Cover** (cells missed / too many; before each rule was found): a cell-centre test inside the triangles' xy projection (IoU 0.74); the column box with no height limit (2337 extra cells); bands of 1.75 or 2.25 yd; WMO cover from the PM4 polygons instead of the
  collision (worse on all 12 test objects); an odd number of faces overhead (46_52 6023 / 1072, first face alone 67 / 2614).
  - The tree (46_52, 60_1): a square that is inside counts as covered whole 127 / 1629, 16 / 773; a start at 16, 8, 4 cells 60_1 43 / 1018, 1247, 1444; the square's own box from its lowest ground to its highest + 2 yd is the same as its cells' boxes (145 / 389, 40 / 205),
    the box at its centre's ground 192 / 386, 82 / 205.
  - The first face per WMO group: 46_52 118 / 3230; only groups or objects whose box holds the point: 131 / 941, 32_23 201 / 19; the first face over all objects together: 32_23 483 missed.
  - The ray in another direction (6 axes, 24 random, tilts up to 0.3): up is the only one right on every covered square; the facing of the nearest triangle: no.
  - Two faces at one height, the first / the last in the file's order instead of the one facing down: 46_52 255 / 277 wrong for 130. The float32 distance of the client's `NTempest::Intersect` does not decide either: on WINTERORC_FORTRESS, where four faces lie on each other, the file's verdict is known for 101 rays;
    7128 forms (the way into the model, the ray's length from 1 to 10,000 yd, float32 or 64 bit, the order of the sums, the first or the last of equals) give at most 64 right (`y_16.py`, `y_17.py` scratch).
  - Against the [rule that came out of it](#first-face), 286 rays at WMOs, 272 right: Möller–Trumbore 106 of 144, other roundings and forms of the plane 271, 191,000 forms with a ray length 280 without a sharp length, the segment cut at the tree's planes 268, by height 271. Straight up in the model of a tilted WMO: missed cells
    43_24 202 → 351, 48_39 421 → 475, 49_39 311 → 363, 20_38 32 → 35.
  - Before the [slack](#ray-slack), for the squares it explains: whole yards in the model, the edge of the face the ray meets, slopes of the ray up to 0.02 (at best 3 of 35).
  - **The chunk's box higher than its squares'** (32 cells a side; not adopted): 1.1 or 1.15 yd higher it splits that chunk (46_52 73 → 20 wrong, no cell changes on 13 other tiles), 1.07 yd does not, 1.2 yd gives 46_51 76 new wrong cells. One chunk hangs on it and the limit is no number a programmer would write. Grown on every side by 1 yd as bounding boxes: 60_1 20 → 252; from 16 cells a side on 46_51 +90, from 8 on +148.
  - **Two faces at one place, 103,635 rays** of 12 tiles that go through one WMO and whose verdict the file gives: nearest face in the group's tree 63 wrong, all but a few with an up and a down face at the same distance; a nearer face has to be 0.001, 0.01, 0.03, 0.1 yd nearer 59, 90, 140, 305; the first leaf with a hit ends the walk 315; the first hit of the walk 6262; faces outside the leaves the ray goes through: the same 63.
  - Under water: near a WMO covers too 3891 cells too many, inside alone without the rule for 2 × 2 cells 851; the ray from the water's surface 1481 missed; from 0.1 yd higher or lower, half a cell aside, or over the terrain's true height all worse. "Faces up" from normal z 0.05 / 0.3 / 0.6 on: 46_52 983 / 3306 / 5104 wrong for 444.
  - M2 faces from 0.05 / 0.125 / 0.15 yd on: 20_38 241 / 197 / 226 wrong cells against 165 at 0.1; WMO faces from 0.1: 46_52 +56, 60_1 +50. A box smaller at the sides by 0.01 yd: 32_23 53 → 65 wrong.
- Liquid depth with the true ground: ground minimum, maximum or mean over the cell or its 2 × 2 square, the nearest ADT vertex, sample-point offsets: at most 95.5% on 32_23; any one depth 1.45–1.8 yd.

**Contacts (MPRL)**
- Position: the nearest point of the polygon (clamped to the edges) 95.3%; the area centroid instead of the MSCN point
  (9 of 2121 cells wrong); the first or last outward edge 91–93%. The waterline's middle 179 of 925, its point nearest to the graph point, the cell or the leaf 8–18.
- Existence: distance from the polygon or from its unlinked edges to the leaf (Jaccard 0.37); foot within 2.5 cells, edge without a link (0.56).
- The order of the bake's sums: the cell's centre as tile + (cell + 0.5) × step (float32 or 64): 0 to 60% exact; the edge furthest outside 211 wrong, and the ground over the plane or the raised point within 1.5 yd instead of the plane: not sharp.
- **Against the [contact rules](#contact-rule) as they are now** (45 tiles, with the file's polygons and leaves; missed / too many or right + too many):
  - Eye of the line above the ground: 0.33 yd sees 158 other points, 0 sees 79, recorded ones blocked 44 and 43; −0.02 blocks 130. With the old rules, dry edge: eye 0.25 24551 + 912, 0.3 24549 + 921, 0.35 24549 + 925; end 0.95 yd over the point 24518 + 924, 1.05 24552 + 955, 1.33 24494 + 1165. Slack of the faces: M2 0.005 blocks 70 recorded, WMO 0.02 63.
  - Waterline: its contacts put through the redundant pass too 2541 + 56 of 2843 (2842 + 73 without); the part over the water kept 2820 + 48; a line of sight for it 1272. The water's surface as the start of the floor test 2315 + 46, of the line of sight 1229 + 385 on wet edges.
  - One per place, in water (rule 0 / 48 before the clip under water): shortest first 169 / 173; those kept out keep others out 264 / 38; leaves that share a side only 57 / 149; any two leaves 153 / 389; the last match instead of the first 229 / 167; from the end of the list 190 / 170. 0.099 / 0.101 yd: 8 + 406 / 10 + 399, the rule 8 + 399.
  - Redundant pass, wrong in all (the rule 297): a needed one may go when its dependants keep another 1478, passing the dependants on 658 to 1252, all that refuse are needed 4589, from the end of the list 2413 to 6155, those gone still refuse 1125; the way from the leaf's centre for the floor test 615.
  - Only the raised point within 1.5 yd, not the plane: 31,331 too many. A limit on how far a point is raised: none, recorded up to 2.8 yd.
- <a id="contact-tests"></a>**Before the [redundant contacts](#redundant-contacts)** were found, some 5000 measures of the leaf, the way and the two floors alone (distances, angles, sight lines, tree orders, rounding of the side planes) did not separate the ways over another floor: the answer lies in the contacts other leaves have with the
  floor under the way. Refusing by them without a floor on the way: 98% of those are recorded.
- A contact of the terrain leaves on the way within 30°: 97 to 99% recorded; only one at the same place counts.
- **Before the box and the one contact per place: what refuses the last edge points** (60_1, 32_23, 46_52; Jaccard): all limits and sight 0.48; and no link on the edge 0.59; no other polygon on the way 0.65, and at most 2.2 / 2.65 yd 0.64 / 0.68 (the generator's). Not sharp: other open leaves on the way; distances between
  leaf, foot and polygon in any norm (at best 330 of 4357 wrong, at 2.02 yd along the axes); whole cells away; leaf size; rank by distance among the leaf's or the polygon's candidates; the foot in a link's portal; sight from the polygon's graph point (17–81 recorded refused
  on 32_23); a way through another polygon of the leaf (1.05 times as long or less: 16 recorded, 80 others) or through a neighbour leaf (no separation).
- The waterline points: sight at any height (recorded and others blocked alike), and the same list.

**Links (MSLK existence)**
<a id="ruled-links"></a>
- **The second corner raised elsewhere** (floors to the bit; [the rectangle](#rectangle-planes) keeps it). In the cuts, clips and contacts: 29_18 5966 → 5331 (found 5966 → 5851), 46_52 9188 → 8410 (9189 → 9169), 60_1 1030 → 1017, 32_23 −4, no change on 49_51, 54_21, 61_1 and 61_2. In the planes of the link walls and the collinear links' sides: portal corners 46_52 38,080 → 37,244, 29_18 37,866 → 37,652, 32_23 6916 → 6881, two links of 46_52 lost.
- **A WMO's matrix for the sight line** (939 lines near a face, 26 wrong with [the rule](#sight-tests)): the line in the world's or the tile's frame 63 or more; the inverse by the determinant or from the unit axes 28 to 50; its translation in mixed precision 28 to 47. A shift of one or two float32 steps, another for each placement, would put most of them right.
- **The rectangle of a gap portal,** wrong portals of 2292 (four tiles; before 31, now 0): its depth 1 ± 0.000001 yd 33 and 35, ± 0.0001 yd 108 and 133; the sides in any other order 134 or more; the heights first 1338 or more; the back plane parallel to e 33; raised by 1, 3, 4, 100 yd 31, 106, 36, 110; its normal divided or made 1 long otherwise 37 or more; the two short sides cannot tell which corner is raised.
- **A portal's middle:** 18 other ways to sum it, 46_52 at best 8 / 4 wrong for 4 / 2; the recorded graph points are summed from the first corner on (9002 of 9066, from the last 3751). A limit of its own for u + v is a trade.

<a id="sight-tests"></a>**Sight lines at a WMO's slack** (2026-12-24). 717 pairs of links on 34 tiles hang on it alone: 381 clear, 336 blocked. Wrong of them:

- the matrix from the angle f(rot × f(0.0174533)), its translation and the points each in float32 steps, (c x + s y) + t: **25**, the lowest of 1054 ways to write the matrix (next 29, median 57: angle in double or by 180/π, + 90°, 180° or 270° in degrees, radians or as a second rotation, the translation in double) and of 171 to write the points and the ray (next 33; the direction made 1 long or the line turned round: the same 25; the direction turned instead of the end 34);
- the world's frame (17066.67 − x) instead of the file's 63 or more. On the 73 pairs of the five tiles alone a wrong matrix (3.1415926 / 180, −90°) looked best with 1 wrong; on the 717 it has 46;
- without the limit on u alone 29_18's 862-2022 is blocked (u 1.0125, v −0.0054) by every matrix; the leaves of the group's BSP tree change nothing;
- **open:** 19 clear lines of WETLANDSHUMANDOCK01 and NAGRANDDOCKS01 pass 0.09 to 0.17 yd over the top of a pile 19 yd long, inside its slack. A test of the two boxes with 0.056 to 0.093 yd to spare clears them (36 → 17 wrong clear ones, 7 → 8 blocked ones), the client's 0.01 does not (blocked ones 18; 32_23, 29_18 and 29_19 get 16 links too many). It changes nothing on the five tiles and is not in the generator.

- **Against the [cover by every portal](#link-rule)** (140 tiles, or every second one where marked *; right / missing / extra gap pairs):
  - With the portal seen square on, 21723 / 333 / 1003; there the distance off the plane 0.04 yd 21782 / 274 / 1208, 0.06 yd 21514 / 542 / 955, without the shared edges 21765 / 291 / 1646, the portal 0.005 / 0.01 yd wider 21660 / 396 / 861, 21627 / 429 / 831.
  - Collinear links covered as well: 7,116 recorded collinear pairs lost for 186. On the same edge a limit of 0.05 / 0.075 / 0.1 yd*: extra 795 / 733 / 708 against 706. The middle of the portal's extent for the mean of its corners*: 11972 / 146 / 706 against 11974 / 144 / 712.
  - On the generator's own floors (five tiles, directed; gap links lost / too many). Against the covering portal's own plane, sides with a tolerance in yards: 0 40 / 52, 0.003 42 / 45, 0.004 44 / 37 (the rule until 2026-12-24), 0.005 48 / 35, 0.01 76 / 32; as a share of the portal's size 0.001 43 / 53, 0.01 74 / 39; that plane from three corners, from another corner, from the polygon's frame: 44 / 37 at best.
    The sides as planes square to the portal 57 / 72. Against the edge's plane: tolerance 0 36 / 40, 0.004 yd 40 / 25, 0.005 yd 44 / 23; by the cross product in the plane itself and not in two axes 0.01 yd² 38 / 17, 0.011 40 / 15; the middle or the portal moved onto the plane first 58 / 29, 42 / 27.
  - Gap links of later edges cover too: 2 refused against 15 recorded ones under 0.05 yd.
  - The sight line's end (23 tiles; collinear 22208 / 13 / 25 with the last 0.0001 of it left out): to the end 22208 / 13 / 23, 0.0001 of its length past it 22206 / 15 / 22, the last 0.001 left out 22208 / 13 / 72. Whole files: 29_18 44 → 20 collinear and 14 → 6 gap links too many, 29_19 6 → 0, 32_23 two floors less that the file lacks, nothing lost. With 0.000001 more, as in the client's test: 29_18 20 → 12, 46_52 one extra floor less, contacts on 45 tiles 169 → 164 too many for one lost.
    A tolerance at the line's start (53 tiles, collinear and gap links, lost / extra ones gone): 0.005 60 / 9 and 15 / 3, 0.01 121 / 9 and 41 / 0. At the end 0.01: 108 / 7 and 22 / 6. The lines in float32: 3 of 176 extra collinear ones gone.
  - On models (81) the tile's routine by index loses 3 recorded floors, by index from the last 1; the simpler form stays.
- **Portals narrower than 0.1 yd** (140 tiles, before the cover by every portal): half were refused at any width, and none of these split them: clearance of the sight line, the portals' order on the edge, box distances, a graph point outside its polygon or off its plane, the detour over other links, number and kind of common neighbours, the floors the ways cross. The cause was the cover.
- **Against the rule with the [eye at 0.33 and f shared](#link-rule)** (140 tiles, right / missing / extra gap pairs; the rule 21826 / 230 / 2235):
  - A's own edge e shared too 21636 / 420 / 2173. A pair linked by another edge covers there as well 21709 / 347 / 2198, by its gap links alone 21736 / 320 / 2214, by a link of the other kind 21776 / 280 / 2219.
  - A portal out of sight covers too: seen from A alone 19844 / 2212 / 1980, from B alone 21681 / 375 / 2219; only collinear ones 20396 / 1660 / 2070, only gap ones 20332 / 1724 / 2052.
  - Cover by a portal this near, along the edge / in height: 0.005 / 0 21818 / 238 / 2141, 0.05 / 0 21339 / 717 / 1590, 0 / 0.05 21759 / 297 / 2176, 0.05 / 0.05 21280 / 776 / 1554, collinear ones alone 0.05 21596 / 460 / 1881. No sharp step.
  - The gap portals of an edge by area, largest first, instead of the tree's order 20615 / 1441 / 4005; by width 20664 / 1392 / 3789; smallest first 19709 / 2347 / 3434; lowest first 20703 / 1353 / 3854; highest first 20009 / 2047 / 3076.
  - The straight line between the two graph points 0.1 to 1.5 yd up; the number or length of the ways between the two over other links (8–10% extra at 2 to 5 steps); the index of the edges; the end of the sight line longer, shorter or moved; the slack of the faces: at a WMO's 0.0105 instead of 0.01 blocks 102 recorded collinear pairs and 21 others, at an M2's 0.001 40 and 3.
  - BONEWALL_01.M2: none of 30 measures of the two portals (size, corners, heights, distance, area, before and after the move onto the edge), nor the graph point's shift by 0.33333, separates the 3 refused copies from the 10 recorded ones.
- **What refuses the last extra links** (fed with the file's polygons; near extras 211, recorded pairs 10937): covered by other portals (32 of the extras, 114 of the recorded); sight between the two points at 2/3 yd (blocks 59% of the extras, 8.5% of
  the recorded), at other heights and targets; portal area and width, both polygons' areas, their number of links, the point inside the other's polygon, distances, index difference (separation at best 0.21–0.30, 0.5 is none).
  Not tried: the WMO's own doodads as blockers.
- **The rule of the [ground contacts](#redundant-contacts)** (140 tiles, 21,783 right and 3,940 extra gap pairs, 15% extra; share of extra ones in brackets): another link of the floor within 30° of the gap link (graded, 31 / 23 / 20% inside, 11–15% outside); a floor crossed by the way
  between the two graph points, a graph point and a portal or the two portals (30%, without one 10%), whatever the angle to that floor's links or ground contacts: no step at 30° or anywhere from 0 to 180°, counted from the owner, from anybody, in or out, −1 or −2 to 2 yd over its plane. A floor linked with both, by its angle
  (0–5° 33%, 25–30° 14%, more 10%), its distance (nearer than the portal 35%, farther 16%) and whether the way crosses it (39%): no cell is pure.
- **Narrow gap portals** (140 tiles). Under 0.1 yd 58% are extra (1,943 pairs), 0.11 and wider 12%; beside another portal of the edge 80%. But 816 narrow ones are recorded, down to 0.012 yd. No portal under 0.1 yd: right 21,768 → 21,469, extra 3,935 → 3,167; only beside a portal taken before: 21,607 and 3,316
  (five tiles −24 / −47 pairs); 0.05 yd: 21,706 and 3,629. A trade without a sharp limit, so not adopted. All of the portal within 0.05–0.15 yd of one taken before, or less than that left of it: 730–1,400 right ones lost for 540–1,100.
- **What the extra gap pairs do not depend on** (same 140 tiles): the surface classes, the two directions using one pair of edges, a face without a floor on the same edge (M2s: 8% extra with one face in between, 13% without), number of common neighbours (14–18%), step, slope, index distance. They are the same in every copy of a model: of the
  shapes with four copies or more 116 are always extra, 612 never, 33 mixed. Small floors have more of them (M2s with the larger floor of 0.9–1.2 yd² 22%, the smaller one over 4 yd² 1–3%; WMOs 18% to 2–5%). 19% of the extra pairs have a floor the generator does not make (an object that changed since the bake; 37% of such pairs are extra).
  Smallest witness: TS_TARP_BROKEN01.M2 on 50_14, floors 540, 543, 545, 549 round two walkable faces too small for a floor: 540-545 is recorded; 543-549, 543-545 and 540-549 are not, in all five copies.
- **Against the [rule as it is now](#link-rule)** (140 tiles): any overlap along the edge instead of the portal's middle in it; a blocked collinear portal of the pair refuses its gap link (a rule until 2026-12-23, wrong); the WMO's own doodads (MODD) as blockers: 0 of 111 extras, 191 right ones; crossing the portals of
  other links; 2413 other straight lines between graph points, portal middles, bottoms, tops and link points at 9 heights.
- **The order of links on one edge** before the tree: octree and Morton orders of the targets 300 of 499 pairs at best against 289 by index; the C library's qsort with ties, the position along the edge, the portal's size: no.
- Flag 8 by a height of 0.5 yd or by the MSCN points' heights: replaced by the [two-foot rule](#link-rule) (21,774 of 21,799).
- Before [the line of sight](#link-rule) none of these split real from false candidates: offset, overlap, height step, edge length, edge angle, areas, nearest candidate, mutual nearest, another link on the
  edge, walkable collision under the gap, mesh topology.
- **Gap links, after the cover filter** (1205 right, 643 wrong pairs; 0.50 is no separation): clearance round portals, centres and lines 0.48–0.56; turning angle, incidence and path length 0.41–0.59; depth of the centres behind the
  edges 0.66; slope and height of the ground under the gap 0.46–0.56; the two polygons' boxes overlap 892 / 365; one grid cell of 0.26–33 yd no effect; skipped when 2–6 links already join the two 1053 / 495 at best; covered by an accepted
  gap link, eight orders, 1147 / 545 at best; portals at least 0.05 / 0.1 yd wide 1181 / 539, 1129 / 444 (recorded ones go down to 0.012 yd); a third floor's prism in the line 0.36–0.47.
- <a id="gap-copies"></a>**Gap links, copies of one model** (`w_g9.py`–`w_h2.py` scratch). The same pair of polygons in several copies of a WMO is always linked in 34 of 48 cases, never in 11, and only 3 are mixed, so the refusal is geometric and not an order. In the mixed ones (a FARM
  pair, linked in 5 copies of 7; footbridge pairs on 32_23) only the triangles' graph points differ, by up to 0.1 yd, so the test uses them. No single line does it: from any graph point, portal middle, bottom, top or edge middle to any other at heights of 0–2.2 yd
  no combination is right on the farm and both bridges (36 fit the two bridges, 9 the farm). Not it either: the thickness of the lines (recorded links pass faces at 1–3 cm as often as refused ones); the portal's lowest corner over its own floor; the length over the gap
  against the way round through other links (recorded ones are mostly longer than 1.5 times, but no limit separates them).
- The line from portal middle to portal middle clear too: 0 right and 22 wrong refused. The line to MSCN[len(MSUR) + id] (at the floor), at a fixed height, or to 0.4 / 0.6 of the quad's height blocks recorded links. B's edge may
  have a flag-1 link: 14 more right, 38 more wrong. Terrain blocks: 32_23 gap links 239 → 208 of 245.

**MSCN points and normals** — the outline's area centroid, the vertex mean, xy-area weights, the fan from vertex 0, the centroid of the triangles the merge joined, Newell normals: all replaced by the [frame](#frame) (figures: [history](../Tools/PM4Research/wmo-floor-history.md)).

**MSHD** — the extents of the collision (29_18 371 286 216 for 386 286 227), of the PM4's own vertices (32_23 height 69 for 106), the ADT's height range, MH2O extents, terrain regions; MSUR, MSLK, MSVT and leaf counts (all |r| < 0.3).

**Source faces** — render + detail faces (0x24, 0x25, 0x64, 0x65): 8400 extra polygons, 195 matches lost. The BSP face
list (MOBR) adds nothing. The WMO's doodads (MODD) and the terrain cut nothing.

**Removed floor**
- The lone-polygon step-group removal re-applied to the final clipped WMO polygons: 46_52 −12 (exempting the tile-edge gap
  still loses 5 on 29_18, 2 on 29_19, e.g. farm polygon 520). Rule 1 against any geometry (headroom): kept floor under
  leaning walls has 0.01–0.5 yd of room; 1.8 / 2.2 yd instead of 2 worse.
- The inside-solid test (rule 2), whole triangles or cut along crossing walls: 692, 664–679 (716 then).
- Step groups: a 1.65 yd step, a 1.0 / 0.25 yd gap, a slanted wall test, no wall test.
- Whole pieces: reachability (86% of the unreachable area is kept), piece / group / island size, perimeter, face flags,
  material, slope, WMO group flags, MOHD/MOGI boxes, BSP leaves, agent footprint 0.3–1.25 yd, render-only faces as
  cover, a coincident down-facing face, "no point with 1.5 yd of room" (4 kept ones wrong).
- cos 50° on every WMO instead of the [unchanged ones](#tool-versions): 46_52 −710. By tile or by MOHD flags: the same models have the same limit on every tile, and 46 unchanged WMOs break any rule by tile.
- Headroom under the first face above: kept 17–90% in every 0.1 yd band, no limit separates kept from removed.
- Of the floor the cut by others removes, 185 yd² (29_18 + 29_19) is wrongly removed against 11748 right: removal is
  not where the losses are (see the cascade below).

**Own cut and merge** (measured with the polygon clip; the entries say on which base)
- Variants of the polygon clip (2026-12-22, own-cut replay, 8261 or 8315 with the rule then in place): the heights clipped before the sides 8133; the side planes along P's
  normal instead of vertical 7657; the cutter's plane by least squares 8122, Newell through vertex 0 8130, vertices 0-2 8079 (against its real
  corners 8191); P's plane by least squares 8244, the uncut source polygon's Newell plane 8297; no re-merge 8191, once after the last cutter 8323 (on the tiles
  32_23 1098, 29_19 508, huts +7); no height test at all 8303, on the highest corner 7843; the clipped part's small corners dropped (|a × b|² < 0.001) 8192, its short edges
  collapsed at 0.05 yd 8252 (at 0.1 yd 8047 against 8122, with the cutter still on its fit plane); a minimum area for it instead of a width 0.005 / 0.01 / 0.0158 yd² 8247 / 8209 / 8171; the pieces' small
  corners dropped 8257. The re-merge after each cutter in the neighbour cut too (`OTHERS_CLIP_CUT='remerge'`): 29_18 3758, 29_19 501.
- Which of two own cutters cuts first (2026-12-22, hut screen 3420, tiles against the current scores). Replaying both
  orders on every receiver with two effective cutters gives 203 pairs where the order decides how many recorded rings
  match: the list order is right in 127. On the 121 of them where one order matches every piece it is right in 75.
  - `CUT_RECV_ORDER='bsp'` (cutters in the order a query of the group's MOBN / MOBR tree, negative side first, meets
    them, asked per source face of the receiver): right in 150 of 203 and 96 of 121. Screen 3443; 46_52 +164 / −112,
    60_1 +2 / −0, 32_23 +14 / −19, 29_19 +11 / −61, 29_18 +79 / −494. One FARM receiver, the loft floor under the two
    chimney pots, costs 11 rings per copy: the file cuts the pot at x 1.66 before the one at x 0.56, the tree the other
    way. Whole-receiver or fan-triangle queries, positive side first, exact triangle overlap and MOVI order score lower
    or lose other farm witnesses; none fits all seven pairs that many farm copies confirm.
  - `'splits'` (most sides of the overlap inside the receiver first; right in 41 of the 51 pairs where it differs):
    screen 3408, 32_23 +6 / −13, 29_19 +5 / −18, 29_18 +38 / −133. `'splits_bsp'` (ties by the tree): 3391,
    +8 / −17, +15 / −68, +104 / −525.
  - No signal: the recorded polygons' MSUR order (88 right, 94 wrong), area of the removed part, heights, distances,
    whether a cutter was itself cut, or the receiver's own place in the list. When the two orders leave different piece
    counts on a clean pair, the right one always leaves fewer (17 of 17); in all 203 pairs, 18 against 8.
  - The order that leaves the fewest pieces, over two or three acting cutters, ties by the list (not kept in the code):
    screen 3417, 32_23 +0 / −6, 29_19 +0 / −2, 29_18 +2 / −6.

**Dropped polygons** ([the rule](#dropped-polygons))
- The 2 yd clearance along the floor's normal: recorded floor has its step at 2.0 yd straight up on every slope, none along the normal.
- Dropping every unlinked polygon at the very end: 27814 of the corpus' 333388 WMO polygons have no link.
- The link test after the finish: loses 19 rings; with collinear links only: 32_23 −15, 60_1 −7; repeated until nothing changes: no change on 32_23 / 29_19; dropped floors still cutting the neighbours: 29_19 −22, 29_18 −136.
- Rerun after the link rule, all still lose: `WMO_FINAL_LIST_ORDER` 29_18 +9 / −22; `OTHERS_CUTTER_JOINED_LAST=False` 29_18 +36 / −428, 29_19 +11 / −43; `WMO_SOURCE_MIN_AREA=0` 32_23 −10, 29_19 −2; `WMO_CUTTERS_KEPT` no change on 32_23 / 29_19.
- The features tested one by one before the rule was found: [history](../Tools/PM4Research/wmo-floor-history.md#replaced-by-the-link-rule).

<a id="octree-tests"></a><a id="tile-order-tests"></a>**The order of the cutters**: the [tree](#yard-tree) answers it. What was tried before (grids, octrees at 0 or at a box, cells per floor, trees by count, `CAaBsp`, `MOBN`, sizes, distances; on about 1.5 million variants none beat 2138 of the 2433 pairs):
[history](../Tools/PM4Research/wmo-floor-history.md#cutter-order-before-the-tree). With the tree, on the 2433 pairs (2346, cast before the yard): a limit on the polygons in a node of 4 / 8 / 16 / 32 2336 / 2267 / 2152 / 1978, a limit on the depth of 7 / 12 / 20 1935 / 2159 / 2328,
the box of the collision mesh 2329, of the walkable faces 2214, of the floor's group 2215, all three axes halved at once 2326 at best; on the tile a limit of 400 / 1000 polygons +31 / −19, +17 / −0 pairs against +29 / −0.

<a id="merge-f32-tests"></a>**Around the [float32 merge](#merge-f32)** (2026-12-23; gained / lost, five tiles): the corner's height with (x + d) + y or (y + d) + x instead of (x + y) + d 46_52 +62 / −7, +63 / −9 against +84 / −5; the distance measured straight up 46_52 +45 / −124, 29_18 +24 / −338;
the corners of a joint laid down with a division by nz: 29_18 msur 3966 made in another order (its joint turns in by 0.00100434 yd² then, by under 0.001 with the reciprocal; of 25 joints within 5% of the limit that change the outcome the reciprocal has all right, 558 other ways to round at most 24), the
    link points and the contacts on an edge do divide (8896 link points tell the two apart, all for the division); the joint's turn as the cross product's part along the normal, or its z: five tiles 0 / −76, 0 / −104 now, the turn as the cross product's part along the normal 29_18 +8 / −4, 29_19 +2 / −2; corners matched within 10 mm 46_52 +67 / −24, 29_18 +34 / −42; the model's corner pool before the link drop 46_52 +82 / −8 against +83 / −5; another first cutter or a skipped one for a single floor: none explained a miss.

<a id="flag-sweep"></a>**Every limit and switch again, one at a time** (2026-12-23, the corpus models, gained / lost of 30668; none adopted):
- limits: `PLANE_TOL` 0.15 / 0.18 +16 / −1276, +9 / −1377; `M2_CLEARANCE` 1.99 / 2.01 +4 / −1336, +4 / −1313; `CLIP_EPS` 0.045 / 0.055 +5 / −697, +14 / −659; `MERGE_CROSS_STRAIGHT` 0.025 / 0.04 +4 / −239, +8 / −422;
  `MERGE_CROSS_IN` 0.0005 / 0.002 +16 / −101, +33 / −85; `MIN_EDGE` 0.09 / 0.11 +4 / −183, 0 / −314; `CLIP_EDGE_MIN2` 0 / 0.0005 / 0.002 +3 / −126, +2 / −31, 0 / −88; `MIN_AREA_3D` 0.005 +3 / −23;
  `RING_MERGE_TOL` 3 / 10 mm +3 / −40, +36 / −40 (6 mm on the tiles 32_23 +1 / 0, 29_18 +1 / −16, 29_19 0 / −6, 46_52 +8 / −3); `WMO_SOURCE_MIN_AREA` 0 / 0.02 0 / −8, 0 / −122; `WMO_SOURCE_MIN_EDGE` 0 0 / −66; `WMO_CUTTER_MIN_POLY` 0 / 0.02 0, 0 / −3;
- switched off: `CLIP_FINISH` +2 / −373, `WMO_RELEASE_WALKABLE` 0 / −148, `MERGE_WALK` +2 / −127, `WMO_MERGE_CLASS` +4 / −125, `WMO_CUTTER_SOURCE_FILTER` 0 / −122, `STAGE1_RING_MERGE` +4 / −15, `WMO_LINK_DROP` +8 / −4 (but 2600 floors more), `CLIP_PRISM_SIDES` +1 / −1,
  `OWN_CUT_LENGTH_64` (now `OWN_CUT_ARITHMETIC`) +1 / 0: the last two are not decided by rings, but by bits ([the cut in float32](#cut-float32)).

**Inside the clip, with one cutter** (4364 corners of the file, exact ones gained / lost): P's edges from another first edge 0 / −35 to −73, reversed +1 / −110; the heights first +1 / −265; the cutter flattened +5 / −366; the cutter from another
corner +4 / −502; `CLIP_EPS` 0.03 / 0.04 / 0.045 / 0.055 / 0.06 / 0.07 +2 / −142, +2 / −77, 0 / −41, 0 / −108, 0 / −246, 0 / −543, for the heights alone 0.01 / 0.03 / 0.04 / 0.06 / 0.08 +1 / −129, 0 / −66, 0 / −31, 0 / −73, 0 / −261;
the plane from the first three corners +2 / −211. The polygons of one object not cutting each other over the tile: +9 / −20 rings.

**The short side and the one list** (2026-12-22, evening)
- The short side as another validity test (112 WMOs): the writer's finish on the clipped cutter as a test / for the cut +55 / −654, +63 / −880, on the removed part +47 / −671, after every clip +59 / −837; a mean height of 0.05–0.12 yd over the
  floor +15 / −187 and worse; a small corner anywhere refuses +30 / −900; its small corners dropped +13 / −207; the same length test after every clip 0 / −6, on the part removed 0 / −3; the 3D length is the same.
- A short edge collapsed to its end +6 / −344. Collapsed by a loop over the ring, corner i + 1 when the edge from i is short, instead of shortest first: the same on all five tiles and on 116 WMOs, so the files do not decide; the end of a short edge dropped, the closing edge's too, +5 / −92.
- The one list (29_18 / 29_19): merge distance 4 / 6.5 / 10 mm 5262 / 5259 / 5239 of 5267; the [corner test](#join-corners) inward 0.0005 / 0.002 5070 / 639, 4974 / 615, straight 0.02 / 0.045 5068 / 620, 5096 / 640; `CLIP_EPS` 0.045 / 0.055 4924 / 608,
  4973 / 627; `PLANE_TOL` 0.15 / 0.2 5015 / 641, 5071 / 632; `MIN_EDGE` 0.09 / 0.11 5053 / 638, 5025 / 636; the clearance plane needing 6–8 cm 5103–5066 of 5112; the receiver's corners within the donor's plane too 5286 / 685 of 5299 / 689; the corner
  test on 3D edges 4581; the heights clipped before the sides 4796 / 667 of 5318 / 706; no corner pool 4918 / 621; a four-term dot product 5117 / 678.

**Inside the clip, and the own cut's list** (2026-12-22)
- A split corner taking the place of the clipped cutter outline's corner (Fortress polygons 1995 and 194 have our x and y at the cutter plane's height): of the 973 missed corners
  3–100 mm off (32_23, 46_52, 60_1) 14 lie on an outline corner; where the two are 5–100 mm apart the matched and missed rings take ours 468 times, the outline's 27.
- Clip, replay 8384 for the rule: heights before sides 8176; clearance 1.99 / 2.01 8166 / 8158; vertical heights 8360; a clipped part under
  0.05 yd wide or 0.005 / 0.01 yd² refused 8375 / 8375 / 8327; its small corners dropped 8305; float32 in model space 8345 (of 8357);
  the finish keeping an edge's end 8275; no merge 8296 (of 8371). Merging the stage-2 parts at the end: 29_18 +1; per cutter +3, 29_19 -4.
- Source filters rerun with `clip_cut` (32_23 / 29_19; the widths before `WMO_SOURCE_MIN_EDGE`): `WMO_SOURCE_MIN_WIDTH` 0 -9 / -4; `WMO_SOURCE_MIN_AREA` 0.01 -4 / -1, 0 -8 / -1;
  `WMO_CUTTER_MIN_WIDTH` 0 0 / -4; `WMO_RULES=('cut',)` +1 / -2.
- The list in passes with its cutters in list order (32_23 / 29_19 / 46_52 huts, new base 1117 / 534 / 3655): seed order 1144 / 519 / 3755, unjoined
  first 1136 / 532 / 3800, and pieces last by creation 1122 / 521 / 3924. Pieces revisited in the pass, all cutters in
  one pass, pieces kept in place, or cutters as the pass began: all lower on the huts.
- With the [merge rules](#join-corners) (32_23 / 29_19 / Hut03 + Hut04 + Tower; the passes per group 1195 / 583 / 1619): uncut cutters by corner count 1183 / 574 / 1617,
  by member count 1183 / 572 / 1614, all in seed order with the parts last 1199 / 566 / 1558, in their polygon's place 1203 / 566 / 1509; the newest part first
  1195 / 583 / 1607; the parts of a floor merged after each cut, no change.
- **The own cutters in the order a `CAaBsp` lookup meets them** (the floor's box with 2 yd above; [the builder](#cutter-tree); a tree over the list rebuilt each pass). With the
  older merge it looked right: 46_52 without the Fortress 3962 of 4779 against 3924 in list order. With the merge rules it loses to list order (no groups,
  1183 / 554 / 1619): one tree per group, 16 faces, depth 8 1186 / 508 / 1608, polygon boxes or fan triangles; one tree per WMO 1186 / 554 / 1615. First cutter of a
  floor where the file decides it, on the 142 floors with uncut cutters: every triangle of the WMO 121, collidable faces 118, walkable polygons 116, the file's own MOBN
  111, a 2 yd grid 119; upper side first or read from the end is worse. No content stands out.

**Cut by other objects** (stage 2, per placement)
- Around the [corner pool](#corner-pool) (29_18 4978, 29_19 622): corners made one before the last merge too, 10 mm over the tile / per object 4956 / 614, 4964 / 616, 5 mm per
  object 4987 (+40 / -31) / 619 (+3 / -6), the other three tiles 0 (not adopted: +6 net against 37 lost), `WELD` 10 / 2 mm 4940 / 619, 4942 / 622; the last merge in the list's end order (`WMO_FINAL_LIST_ORDER`) 4964 / 622; the corner test's
  limit 0.0015 / 0.002 yd2 4747 / 593, 4624 / 578.
- Around the float32 cut, on the committed base (29_18 / 29_19, 4006 / 534): `OTHERS_MERGED_KEY='poly'` 4000 / 536. The inward-bend limit of the
  last merge (`WMO_FINAL_EPS`) 0.05 / 0.1 / 0.15 mm 4016 / 535, 4028 / 536, 4011 / 536 (32_23 1121 / 1121 / 1119); of every merge
  (`STRICT_EPS`) 0 / 0.05 / 0.1 / 0.14 mm 3361 / 441, 4053 / 541, 4113 / 549, 4028 / 536 (0.1 mm on 32_23: 1119, M2 532): it
  stood in for the [corner test](#join-corners).
- Before it (29_18 3891, 29_19 528): corners rounded to float32 after exact arithmetic 3888-3897 / 521; pieces merged with every polygon
  3871 / 525, first among themselves and then with every polygon 3879 / 525; with float32, `WELD` 1 / 2.5 mm 3909 / 526, 3929 / 527 against 3932 / 527.
- Neighbour cutters, on the passes base (29_18 4544, 29_19 591): cut under all the other objects first (`OTHERS_CUTTER_CASCADE` True / 'merge')
  4443 / 584, 4436 / 584; cut pieces first in the last merge (`WMO_FINAL_CUT_FIRST`) 4526 / 590; list order without joined ones last, parts in
  the order made 4361 / 584.
- Neighbour cutters in the order a `CAaBsp` lookup meets them (4305 / 569 without; [the builder](#cutter-tree)): 16 faces per leaf, depth 8, one tree
  per object, lower / upper side first: stored 4218 / 573, 4250 / 562, model 4236 / 566, 4237 / 557; fan triangles 4219 / 551; smaller leaves
  4170-4203 / 556; one tree for all objects 4218 / 560. 32 faces, depth 9: 4301-4311 / 567-573, near the list because few trees split
  (48 faces give the list itself).
- Neighbour cutters by a uniform 2 yd grid (first cell shared with the receiver's box; 3951 / 527 without): stored, tile and world
  coordinates 3776-3798 / 504-514; the cutter's model coordinates 3739-3764 / 498-502 (1.9 yd 3784, origin moved 1 yd 3787).
- With `clip_cut` and the joined-last order (29_18 3893, 29_19 527, prototype): the height limit (`OTHERS_CLIP_DZ`) 0 / 0.03 / 0.05
  3891 / 3896 / 3889, 29_19 527 each; pieces not merged at all (`OTHERS_MERGED_KEY='piece'`) 3884 / 519; merged after each cutter
  (`OTHERS_CLIP_CUT='remerge'`) 3877 / 529; stage-1 order with uncut polygons first 32_23 -36; cut pieces first in the last
  merge no change. With `clip_cut` alone (3757 / 505): the stage-1 polygons unfanned as cutters 3697 / 505, the finished floors
  cut (`WMO_OTHERS_CUT_POLYGONS='final'`) 3664 / 501, all cutters lowest first 3667 / 491, objects reversed 3756 / 505.

**M2 floors**
- Yaw-only rotation and the other rotation orders (6–129 of 310 corners on the faces, against 249).
- Polygon- or piece-area filters instead of the 1 yd² triangle filter; a width limit for boardwalk slivers.
- Cutters under 1 yd², from all walkable triangles (`CUTTER_MIN_TRI`, `CUTTER_MIN_POLY` 524 / 213 / 82), other objects'
  triangles (527 / 209), their cut floors (528 / 212), the file's polygons (529 / 210 / 82), list order or highest
  first, height plane before edges, any simple order on 1113214 (≤ 2 of 6).
- No 0.005 yd² minimum cut (527 / 211; 0.01: −11); WMO cutters in float32 (528); MDDF or reverse order with finished
  floors (524–530); merging before the cut (`M2_CUT_POLYGONS`: vertex 0 lost on 11 windmills), no merge after (509),
  `M2_FAN_REMERGE` (527 / 201); cut pieces last or reversed (`M2_CUT_PIECES_FIRST`); pieces under 0.01 yd² dropped
  (`M2_PIECE_MIN_AREA`); the tile clip after the merge; a terrain cut; reachability; an animation frame.

**Inputs**
- The 0.6 client's WMOs (`PM4_WMO_ROOT`): 850 / 298, worse on every changed building: the bake used 3.3.5-era models.

<a id="older-pipelines"></a>
**Older pipelines (before the rules of 2026-12-22).** Everything here lost, but against the old cut (`subtract_cut`), the old merge tests or a cut by others that went object by object. Names only; figures and witnesses are
under the same words in [the history](../Tools/PM4Research/wmo-floor-history.md#ruled-out-on-older-pipelines).

- **Merge:** receiver orders (`WMO_PRECUT_ORDER`: reverse, by height, by area, BSP, NvTriStrip) and edge walks (`WMO_PRECUT_EDGE_ORDER`, `WMO_FINAL_EDGE_ORDER`); global orders, breadth- or depth-first, normal-angle limits,
  ear clipping, Hertel–Mehlhorn, Delaunay flips, decimation; plane tolerances other than 1/6 yd (`PLANE_TOL`, `WMO_CUTTER_PLANE_TOL`, `WMO_FINAL_PLANE_TOL`); a corner limit under 10; straightness by distance, sine or span (`STRAIGHT_MODE`,
  `STRAIGHT_TOL`); keeping straight corners, folds or vertex 0 (`FOLD_TOL`, `MERGE_KEEP_V0`, `WMO_PRECUT_STRAIGHT`); refusing joins that make a straight corner (`WMO_FINAL_REFUSE_STRAIGHT`, `WMO_FINAL_REFUSE_TJ`); render seams
  (`WMO_SEAM_ADJACENCY`) and materials (`WMO_MAT_SPLIT`, `WMO_MAT_DONOR`) as borders; qbsp's routines, Tozour's 3→2 merge.
- **Fans:** before the cut, on the cutters or between cutters (`WMO_FAN_REMERGE`, `WMO_FAN_CUTTERS`, `WMO_FAN_EACH`), other fan orders and corners (`WMO_FAN_ORDER`, `WMO_FAN_ROTATE`, `WMO_TRIANGULATION`), fanning M2 floors (`M2_FAN_REMERGE`).
- **Own cut, which cutters:** the raw triangles, only kept floors, bigger or wider faces only, walls, doodads, portals, fanned uncut cutters (`WMO_OWN_CUTTER_TRIS`, `WMO_CUTTERS_KEPT`, `WMO_CUTTER_MIN_POLY`, `WMO_OWN_RAW_FAN`).
- **Own cut, finished or raw cutters:** the cascades (`WMO_OWN_CASCADE`) and the in-place modes `srcorder`, `after`, `near`, `beforerev`, `groupbeforerev`, `before`, `all`, `groupall`, `reach` (`WMO_OWN_INPLACE`). About 230 rings wanted finished cutters and 245 raw ones and no
  feature separated them. The [passes](#own-cut-passes) settled it.
- **Own cut, order:** by height, size, position or tree (`WMO_OWN_ORDER`, `CUT_RECV_ORDER`), the cutter's sides rotated, reversed or by length (`CUTTER_EDGE_ORDER`, `CUT_CHORD_ORDER`), heights before sides (`R_CLIP_HEIGHTS_FIRST`, `WMO_OWN_PLANE_ORDER`), no or partial re-merge (`WMO_REMERGE_EACH`,
  `WMO_REMERGE_SCOPE`).
- **Own cut, planes and limits:** least-squares, mean or three-vertex planes (`WMO_CUT_PLANE`, `CLEAR_REF`), other clearances (`WMO_CLEARANCE`, `WMO_CUT_DZ`), area and width minimums (`WMO_MIN_REMOVED`, `WMO_MIN_REMOVED_WIDTH`, `WMO_MIN_REST_WIDTH`, `THIN_TEST`), thin strips (`STRIP_*`).
- **Snaps and welds:** crossings onto vertices, planes, earlier crossings or a pool (`SPLIT_SNAP*`, `SNAP_SAME_CUTTER`, `SPLIT_ON_ALL`, `CUT_EPS`, `WMO_CUT_SNAP`, `PLANE_SHARE`, `PLANE_AXIS`), collapsing edges over a shared pool (`WMO_FINISH_POOL`), T-junction vertices (`TJUNCTIONS`, `WMO_STAGE1_TJ`, `REMERGE_TJ`). Not the same as the
  [corner pool](#corner-pool), which works.
- **Own cut, other shapes:** the kept part as one polygon re-cut into triangles (`REST_TRIANGULATE`), splitting where nothing is removed (`WMO_SPLIT_KEPT`), clipped outlines (`CHORD_CLIP`, `CHORD_ZERO`), the cells, bends, grazes and rims of the old cut (`WMO_PARTITION_CELLS`).
- **Cut by others:** cutters lowest or highest first (`WMO_OTHERS_ORDER`), neighbours in stage 1 (`WMO_BLOCK_CUT`), neighbours cut first (`OTHERS_CUTTER_CASCADE`, `OTHERS_CASCADE_FINAL`), other cutter shapes (`OTHERS_CUTTER_SOURCE`, `OTHERS_CUTTER_TRIS`, `FANNED_MERGE`), other receivers (`WMO_OTHERS_CUT_POLYGONS`:
  pieces, fan, final), its own planes, orders and widths (`OTHERS_CUT_PLANE`, `OTHERS_CLEAR_REF`, `OTHERS_EDGE_ORDER`, `OTHERS_SUBTRACT_ORDER`, `OTHERS_MIN_REMOVED_WIDTH`), pieces merged per polygon (`OTHERS_MERGED_KEY`, `OTHERS_CUT_KEY`, `OTHERS_REMERGE`).
- **Lead not followed since: mixed materials** (`material_mix.py`). Missed polygons over 5 or more triangles lay on two or more MOPY materials far more often than matched ones; the material marks a shape (thin render strips seeding
  long collision-only fans), not a merge rule.

## Editor support

- **View > Display > Pathing (PM4)**: object floors by class, portals, links to neighbour tiles, terrain cells draped on
  the ADT (walkable pale green, steep red, liquid blue, liquid with an object darker blue, covered amber, liquid under an
  object cyan), and ground contacts (orange for interior points). Files are read from the project folder or the MPQs as
  `World\Maps\<map>\<map>_<xx>_<yy>.pm4` (two digits), then with the ADT naming.
- **World > Pathing Tool** (main toolbar, right of the flight paths; `Tools/WowEditApp/PathingDlg.h`): layers on or off
  (M2 floors, WMO floors, floors under WMO liquid, portals, path graph, ground contacts, terrain cells by kind), fills
  and outlines, portal style, the destructible state, the tile under the camera with its counts and MSHD values, and the
  legend. Its Generate PM4 button is greyed (not implemented).
- Portals are outlines coloured by flag: red for a partial edge or a step down, blue for a step up, pale cyan for a
  non-collinear target. Stairs in WMOs are mostly one sloped polygon each, so their entrances are red flag-2 portals.
- **Camera tools** (View > Display > Camera Position, `WowEdit/Source/App/WowEditCameraTools.h`, `docs/DebugCommands.md`):
  `camGoto x y z yaw pitch`, `camTile 22 18`, read back from `WowEditCamera.txt`. Console: `pathingState n` (destructible
  state, −1 all), `pathingGraph 1` (MSCN path graph).
- `docs/PM4-odd-cases.md` (`Tools/PM4Research/odd_cases.py`) lists unexplained cases with `camGoto` lines.
- The **Impassable** overlay is not the PM4 rule: it is Blizzard's 8.1 editor shader, red where a face is steeper than
  50° per pixel; PM4 terrain uses 53° per 2-cell square.

Not drawn yet: the MSHD rectangle.

