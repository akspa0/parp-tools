# Titi PM4.md upstream delta — 2026-12-17

**Trigger:** AGENTS.md PM4 rule — check at every new PM4 task and at each hour boundary of active
PM4 work. This check accompanies the operator's PM4 deep-dive request (MPRR Z, slack space,
"windows") and the new Spec 324.

## Fetch

| Item | Value |
|---|---|
| Upstream | `https://raw.githubusercontent.com/T1ti/wowdecomp/t1ti_main/docs/PM4.md` |
| Local snapshot | `.secrets/from_Titi/PM4.md` (19,889 bytes, 330 lines, SHA256 `8DB79BAB42A529A3B8E21EC89E9E720E31C5BC0DAC3D545A1EBACF6D8C98D74D`) |
| Fetched copy | `wow-viewer/output/tmp/titi-pm4-upstream-2026-12-17.md` (147,064 bytes, 1,619 lines, SHA256 `8247ED2927BE226968EF3035FD83F67F2DCF429C8FAF3C458526C07FF17C08A6`) |
| Raw diff | [`2026-12-17-development-provenance-pm4-upstream.diff`](2026-12-17-development-provenance-pm4-upstream.diff) (same upstream SHA256, fetched 21:00:51Z) |
| Diff command | `git diff --no-index --stat -- .secrets/from_Titi/PM4.md wow-viewer/output/tmp/titi-pm4-upstream-2026-12-17.md` |
| Diff result | 1 file changed, **1,504 insertions(+), 215 deletions(-)** (exit 1 = differences present) |

The upstream text is unchanged since the 21:00:51Z fetch (same SHA256). The local snapshot is
**not** overwritten (same policy as the 2026-12-10 delta).

## What the upstream now says (delta by section)

The document was rewritten from a field reference into a generator specification. New top-level
sections: **How the data was generated** (recipe, generator build, comparison sources, source
faces, removed floor, merging, cuts inside floors, M2 floors, reference generator and chunk diff),
**What is left** (scores, misses by kind, work in order of payoff, 11 open questions),
**Ruled out: do not retry** (a large measured-negative register), and **Editor support**. The
header now tells agents to start at *What is left* and check *Ruled out* before testing an idea.

### Coordinates and chunk order

- MSVT, MSPV, MSCN: `(17066.67 - worldX, 17066.67 - worldY, worldZ)` yards.
- MPRL position: `(17066.67 - worldY, worldZ, 17066.67 - worldX)` — the ADT placement frame.
- MPRR grid: 512 × 512 cells a tile, 1.0417 yd (4 per ADT outer-vertex spacing); cell x along the
  file's x (world −Y), cell y along world −X; cell (0,0) is the tile corner of largest world X and Y.
- Chunk order verified on 502/502 files:
  `MVER MPRL MPRR MDBH [MDBI MDBF MDBF MDBF]* MSHD MSPV MSPI MSCN MSLK MSVT MSVI MSUR MDOS MDSF`.
  Chunk ids are byte-reversed; MDBI/MDBF appear only on tile `00_00`.

### MPRR (terrain)

- **Terrain heights are not stored: they are the ADT's.** The only Z in MPRR is the leaf's liquid
  height (`i16` at `0x04`, `floor(4 × MH2O)` quarter-yards, `0xFFFF` otherwise).
- Leaf: `0x00 u16` first MPRL index, `0x02 u8` MPRL count, `0x03 u8` type, `0x04 i16` liquid height,
  `0x06 u16` 0, `0x08 u16×2` first cell x/y, `0x0C u16×2` last cell x/y.
- Tree is minimal by type; the builder (256 roots, depth-first, quadrant order) is verified.
- Leaf types: `0x03` walkable, `0x05` steep, `0x09` liquid deep enough to swim, `0x29` liquid with
  an object, `0x11` ground covered by an object, `0x19` liquid under an object floor.
- Steep rule (verified 99.98%): per **2 × 2-cell square**, steep when either ADT triangle has
  normal z < 0.6018.
- Object cover bit `0x10` (working): band (triangle crosses the cell column box from ground at the
  cell centre to 2 yd above) or inside (odd number of triangles over the centre above the ground,
  first up-facing). IoU: 32_23 0.975, 20_38 0.974, 60_1 0.930, 46_52 0.796.
- Liquid depth open: 32_23 river best 1.8 yd, still 6.4% wrong on the shores; 31_22 1.6, 23_18 1.45.

### MPRL (ground contacts)

- `0x00 u16` tile id, `0x02 i16` −1, `0x04 u16` MSUR polygon, `0x06 u16` 0x8000, `0x08 f32[3]`
  position (placement frame), `0x14 i16` edge index or −1, `0x16 u16` 0x3FFF when `0x14 = −1`.
- Each record is a **terrain leaf → object polygon connection**, at most one per (polygon, leaf),
  listed in its leaf's range.
- Position verified: nearest leaf cell centre to the polygon's MSCN point; if inside the polygon it
  is the contact, otherwise drop a perpendicular to the furthest-outside edge line (not clamped).
- Height/existence working: no contact attaches to a covered leaf (`0x11`); interior points at the
  ground height of the cell centre, present when the polygon lies 0–1 yd under the ground; edge
  points at `max(plane, ground)` at the foot, present within a step of the ground (about −1.6 to
  +1.5 yd); best existence rule Jaccard 0.56; in liquid leaves the contact is on the water surface.

### MSUR / MSVT / MSVI / MSLK / MSCN

- MSUR `0x1C` is the WMO's MODF `position[1]` (height), 0 for M2s, and on bit `0x04` surfaces the
  WMO liquid's surface height. `0x04` is the Newell normal; `0x10` the plane distance through
  vertex 0; `0x14` first MSVI index; `0x18` first MSLK index; `0x02` MSLK count; `0x03` 0.
- Class bits: `0x10` WMO surface, `0x02` outdoor, `0x04` floor under WMO liquid, `0x01` working
  (tracks MOGP 0x8000). Walkable means normal z ≥ cos 53° = 0.601815.
- **Layout verified (309 files): MSVI and MSLK windows are back to back in MSUR order.** MSVT holds
  every vertex once, in order of first use in MSVI; the writer shares vertices by position.
- MSLK: `0x00` flags, `0x01` owning polygon's edge index, `0x02` 0, `0x04` connection id dense from
  0, `0x08` first MSPI index (−1 = no portal), `0x0B` MSPI count (4, sometimes 5–6), `0x0C` target
  tile `0xFFFF0000 | y << 8 | x`, `0x10` target MSUR index, `0x12` 0x8000. Flag table: `0x01` edge
  fully shared, `0x02` collinear partly shared (2 yd portal quad), `+0x08` target higher by >0.5 yd,
  `0x04` not collinear (gap 0.3–1.3 yd), `0x10` only between WMO surfaces, never across tiles (open).
- MSCN count = `len(MSUR) + number of MSLK connection ids` (309/309). `MSCN[len(MSUR) + id]` is the
  portal centre within 0.001 yd; `MSCN[i]` is polygon i's centroid (triangles `(a+b+c) × 0.33333`;
  4+ corners = 3D-area-weighted centroid of the merged triangles).

### MSHD

`[u32 a, u32 b, u32 c, 0, 0, 0, 0, 0]`. Open. `a` and `c` are ≤ 534 and follow the object geometry's
extent (r = 0.72, about +28 yd margin); values are shared by groups of neighbouring tiles (`a`, `c`
behave like the overlap of a multi-tile rectangle with the tile; `b` is constant over the group,
e.g. (31,38)…(31,42) `b = 974`). No count, span, height or liquid extent explains them.

### Open questions (11, verbatim list)

1. MSHD a/b/c.
2. MSUR class bit 0x01; MPRR types 0x20/0x29 and 0x19 (not reproduced).
3. MSLK: which candidates become links; flag 4's partner choice; bit 0x10.
4. MPRL edge points: which (polygon, leaf) pairs get one (best Jaccard 0.56).
5. MSCN: the 4+ corner polygons 0.01–0.02 yd off; their z; the 10–28 yd outliers.
6. Object cover on 46_52's big WMOs (IoU 0.80).
7. The swim depth for 0x09 and the exact 1.45–1.61 yd limit for bit 0x04 floors.
8. WMO floors: near-miss corner shifts; which line runs past a corner when several own cutters
   cover a polygon; stage-2 joins across stage-1 polygons; the bench's t452 refusal; the footbridge
   panel; the other-diagonal quads.
9. M2 floors: the order of other objects' cutters; the 29_18 plank and boardwalks; the float32
   crossings.
10. MSUR order: the prefix rule and order, and the WMO head on 29_18/29_19.
11. Why the bake's M2 scales differ from the `_obj0`'s, and why the fences, giant barrels and
    ExcavationRopes were not baked.

## Impact on our open hypotheses

### MPRR Z

The doc states plainly that terrain heights are not stored in PM4; they are the ADT's. MPRR's only
Z is the leaf liquid height. This **confirms** the operator's reading: MPRR has no terrain Z, and
the Z for an object placement comes from the ADT terrain (ground) plus MSUR `0x1C` (WMO MODF
height) and MPRL position (`f32[3]` in the placement frame). The doc's MPRL section gives the exact
contact rule. The "hidden MPRR Z" hypothesis is not in the doc's *Ruled out* list, but the MPRR
section's "heights are not stored" is the current rule; our own Spec 306 T008 already probed MPRR
`+0x06/+0x07` across 4,287,660 blocks (constant zero). What remains testable is whether leaf types
`0x19/0x29/0x20` encode height and whether MPRL Z + ADT terrain Z reconstructs the placement Z.

### Slack / padding space

The doc verifies the chunk order on 502/502 files and lists the constant fields (MSHD's five zero
`u32`s, MSLK `0x02` 0, MPRL `0x02` −1 and `0x06` 0x8000, MSUR `0x03` 0, MPRR leaf `0x06` 0). It
does **not** record a corpus-wide variance test of those constants, and it does not record an
inter-chunk padding/gap test. Our own T008 covered only MPRR `+0x06/+0x07`. So the slack-space
hypothesis is partially tested (MPRR padding) and partially open (the other constant fields and
any inter-chunk bytes). The doc's MSHD section adds a concrete new lead: `a`/`c` follow the object
geometry's extent and behave like the overlap of a multi-tile rectangle with the tile; `b` is
constant over the group.

### "Windows"

The doc **confirms** the window structure: MSUR `0x14` first MSVI index, `0x18` first MSLK index,
`0x02` MSLK count; "MSVI and MSLK windows are back to back in MSUR order"; MSVT holds every vertex
once in first-use order. The operator's "windows of data" observation is real and now verified by
Titi. Our own probe should confirm it on our corpus and check for gaps/overlaps.

## Companion doc: PM4-odd-cases.md

The upstream `docs/PM4-odd-cases.md` also changed: 108 insertions, 165 deletions (local snapshot
30,465 bytes, SHA256 `38749F1F…64EC`; upstream SHA256 `D64A2113…1537`; fetched copy
`wow-viewer/output/tmp/titi-pm4-odd-cases-upstream-2026-12-17.md`). It is now a list of unexplained
cases with `camGoto` lines, grouped by: terrain changed since the bake (MPRL median |dz| > 1 yd),
type `0x19` cells, type `0x29` cells, extra steep cells, liquid cells with no MH2O, liquid cells
whose stored height is off the MH2O height, MSUR bit `0x04`, MSCN polygon points off the area
centroid, MSLK flag `0x04`, MSLK bit `0x10`, MPRL contacts far from the ground, destructible
buildings on `00_00`, cross-tile links to missing or empty tiles, and **MSHD `b` values shared by
several tiles** (the full tile groups, e.g. `b = 974` on 27_38…31_42, `b = 3262` on 35_42…47_51).
The MSHD `b` groups are the concrete input for Spec 324 US5.

## Disposition

- No naming or semantics change to our reader; the doc's new *Ruled out* register must be consulted
  before any new PM4 probe, and the new *What is left* list is the current frontier.
- The local snapshot is not overwritten; the fetched copy stays under `wow-viewer/output/tmp/`.
- The deep-dive hypotheses are captured in Spec 324
  ([`324-pm4-slack-window-audit/spec.md`](../../324-pm4-slack-window-audit/spec.md)).

## Proof limits

This is a document delta record, not a runtime, visual or format-comprehension proof. The upstream
claims are Titi's measurements, not local receipts; every claim we rely on still needs a local
§9.2 receipt.
