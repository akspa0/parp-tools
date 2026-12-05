# PM4 / PD4 — Format Specification, `wowdev.wiki` Deltas & Rendering Guide

**Baseline `wowdev.wiki` Articles:** [PM4](https://wowdev.wiki/PM4) · [PD4](https://wowdev.wiki/PD4)

> **Reconciled 2026-12-04.** Aligned with the [PM4 measured format reference](../research/pm4-format-reference.md), [Spec 279](../../specs/279-decode-pm4-format/spec.md), Specs 288–303, and the **Spec 304 Phase 0 forensic probes** ([receipt](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md), [data](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-probe-data.json)). Confidence labels follow [wowdev-wiki/README.md](README.md): **Verified** (corpus-wide measurement or shared parser behavior), **Working interpretation** (active tooling/viewer interpretation backed by corpus evidence, not final native proof), and **Open** (observed but unclosed). PD4 observations are verified on the WoD garrison v48 sample and are not globally certified across all PD4 builds.
>
> **2026-12-04 correction wave.** Operator-supplied external PM4 research (Titi, `.secrets/from_Titi/PM4.md` and companions) plus the Spec 304 Phase 0 probes overturned several earlier readings in this draft: `MPRR` is a **16-byte quadtree**, not a `4k+3` sentinel list; `MSLK._0x04` is a **dense connection id**, not an object-group id; `MPRL._0x04` is the **touched MSUR polygon index**; `MPRL._0x14` is the **polygon edge ordinal**; `MSUR._0x00` is a **flag byte**, not elevation strata; and `MSCN` is **polygon centroids + portal points**, not a boundary contour chain. Sections 0, 3, 4, 6, 6c, 7, 7a and 9 were corrected in place. These claims are attributed to the operator-supplied research and the local corpus receipt, **not** to `wowdev.wiki` or unnamed "community" sources (`FR-037`).

**Status**: draft for wiki submission. Every claim below cites the command that produced it and the
figure it produced, so an editor can re-run it.

**Corpus**: 616 PM4 files (309 non-empty) of the 4.x-era `development` map, plus 2 PD4 files
(`6or_garrison_workshop_v3_snow`, WoD). Placement ground truth is the companion split `_obj0.adt`
set. All figures measured 2026-08-23/24 through this project's canonical reader — no hand-parsing.

**Scope & file basis.** These are **server-side** files: they never shipped to players and are not read by the game client. The companion ADTs in the observed development corpus are the Cataclysm 4.x split form, and the `MVER` format version word (`0x3010`) is consistent across all 616 files.

Being server-side data explains a good deal of what follows. Nothing here is laid out for fast client consumption or for human editing — index streams are packed to tile exactly, per-record metadata is dense, and several fields carry more than one thing at a time. Fields that look malformed usually turn out to be a different reading rather than an error (see §1a).

**Scope note**: this specification explicitly documents where empirical corpus measurements and rendering requirements diverge from the baseline [PM4](https://wowdev.wiki/PM4) and [PD4](https://wowdev.wiki/PD4) `wowdev.wiki` pages.

## 0. `wowdev.wiki` Assumptions vs. Modifications

| Field / Chunk | `wowdev.wiki` Assumption ([PM4](https://wowdev.wiki/PM4) / [PD4](https://wowdev.wiki/PD4)) | Empirically Verified / Codebase Modification |
|---|---|---|
| **`MVER`** | Shown as build/version `48` on PD4 (`0x3010` PM4 undocumented). | Format version (`16` with `0x30` high byte on PM4 = `12304`; `48` on PD4), not a client build stamp (§2). |
| **PD4 `MSHD` / `MSLK` / `MSVT`** | PD4 lists `MSHD`, 20B `MSLK`, and `(MapOrigin - x, MapOrigin - y, z / 36)` on `MSVT`. | In the v48 PD4 sample (`MVER = 48`), `MSHD` is absent, `MSLK` uses a **24-byte stride**, and `MSVT` is object-local (`y, x, z` swapped, no `MapOrigin` subtraction). PM4 `MSVT.z` matches unscaled yard placements (apply `/36` only when source Z is in inches). |
| **`MSUR._0x00`** | Marked *"bitmask32 flags"*. | **Flag byte** (same bit set as MPRR leaf types): `0x10` = WMO surface, `0x02` = outdoor, `0x04` = too steep, `0x01` = working/unexplained. Classes `16..21` are WMO surfaces, `3` is M2 doodads. Earlier "elevation strata" reading refuted (§3). Located at `+0x00` (not `+0x08`). |
| **`MSUR._0x02`** | Unlabeled `uint8`. | **`mslk_index_count`**: window length into `MSLK` (not an attribute bitmask). |
| **`MSUR._0x10`** | Unlabeled `float`. | **Signed plane distance**: `-dot(normal, v0)` in raw `MSVT` space (`99.998%` exact). |
| **`MSUR._0x18`** | Unlabeled `uint32_t _0x18` (PD4 leaves `_0x18` unlabeled; earlier `wow-viewer` code treated it as an index into `MSCN`). | **`mslk_first_index`:** start of this surface's contiguous window in `MSLK` (`0` overruns vs `6,240` into `MSCN`). |
| **`MSUR._0x1C`** | Unlabeled `uint32_t _0x1c` (earlier `wow-viewer` code read it as packed `CK24`). | **IEEE-754 `float` `Placement.Z`** (`93.58%` bit-exact with `MODF`/`MDDF` `Position.Z`; `0.0f` = unattributed/doodad bucket). Equal-Z objects collide on `_0x1C`. |
| **`MSLK._0x01`** | Unlabeled `uint8`. | **Zero-based source-polygon edge ordinal** (`0..count-1` in `MSVI`-window order, valid on `100%` of `1,273,335` links). |
| **`MSLK._0x04`** | Called *"An index somewhere"*. | **Dense connection id** shared by the two directions of a link; `MSCN[len(MSUR) + id]` is that connection's portal point. Earlier "object-group id matching `MPRL._0x04`" reading refuted (§4). |
| **`MSLK._0x0C` & `_0x10`** | `_0x0C` called *"0xffffffff"*; `_0x10` unlabeled. | `_0x0C` = packed target tile `0xFFFF0000 \| (tileY << 8) \| tileX` (reversed vs filename); `_0x10` = target `MSUR` index in that tile. |
| **`MSCN`** | Noted only as *"n ≠ normals"*. | **Path-graph points**: `MSCN[i]` for `i < len(MSUR)` is polygon `i`'s centroid (68% exact area centroids); `MSCN[len(MSUR) + connectionId]` is the portal point. Count identity verified `309/309` files. Earlier "boundary contour chain" reading refuted (§6). |
| **`MPRL._0x00`, `_0x04`, `_0x14`, `pos`** | `_0x00` called *"Always 0"*; `pos` unpermuted. | `_0x00` = **tile id** `(fileY << 8) \| fileX` (265/265 verified); `_0x04` = **touched MSUR polygon index** (NOT `MSLK._0x04`, NOT a heading angle); `_0x14` = **polygon edge ordinal** (`-1` for interior points, `0x3FFF` marker in `_0x16`); `position` is **permuted** `(Z, X, Y)` terrain-contact points (`MapOrigin - p.Z, MapOrigin - p.X, p.Y`). |
| **`MPRR`** | Unlabeled `uint16[2]`. | **Flat array of 16-byte quadtree nodes**: inner nodes hold four `u32` child node indices; leaves hold an MPRL range, a type byte at `0x03`, a quarter-yard liquid height at `0x04` (`0xFFFF` on non-liquid), and a `512×512` cell rectangle at `0x08..0x0F`. `3,247,873` leaves / `1,039,787` inner nodes; leaf ranges partition all `178,588` MPRL records exactly once. Earlier `4k+3` sentinel reading refuted (§7). |
| **`MDBH`..`MDSF`** | Unexplained subchunk wrapper. | Destructible-building state links (`MDSF.msur_index` → `MDOS` state). |

---

## 1. What these files are

PM4 and PD4 are **navigation-mesh** files produced by Blizzard's toolchain alongside map and model
data. They contain no renderable object geometry; they describe the surfaces characters can stand
on, how those surfaces connect, and what blocks movement between them.

| | PM4 | PD4 |
|---|---|
| unit | one ADT tile (`MVER = 12304 / 0x3010`) | one WMO (`MVER = 48 / 0x0030`) |
| coordinates | distance-from-origin, tile-independent (`MSVT`/`MSPV`/`MSCN` in YXZ; `MPRL` permuted) | object-local, centred near origin (`Pd4ResearchReader` swaps `X/Y` when parsing `MSVT`) |
| chunks | `MVER MSHD MSPV MSPI MSCN MSLK MSVT MSVI MSUR MPRL MPRR MDBH MDBI MDBF MDOS MDSF` | `MVER MCRC MSPV MSPI MSCN MSLK MSVI MSVT MSUR` (`MSHD` is not present/parsed in the v48 sample; `MSLK` is **24 bytes/entry** vs 20 bytes in PM4) |

PD4 is the per-model core; PM4 is that core placed into tile space plus the tile-level structures
(placement lists, destructible-building payloads). The garrison PD4's `MSVT` spans
`(-29.83, -28.16, -2.10) .. (29.79, 23.94, 30.79)` — centred on the model origin, confirming the
object-local frame.

---

## 1a. How to read "misses" in these chunks

A recurring pattern across PM4: a relationship that looks like a partly-broken index is usually a
**mixed population** or a **wrong framing** rather than a failing one. `MPRR` looked like a
`0xFFFF`-delimited list until it was read as fixed 16-byte quadtree nodes — the `0xFFFF` is a
non-liquid leaf's height field, not a sentinel. `MSUR._0x1C` looked like a key with odd byte
structure until it was read as a float. `MSUR._0x18` looked like a partial index into one chunk
until it was read as a window into another, where it partitions the stream exactly.

So when a bounds test reports "fits N, misses M", the M are worth characterising before they are
called errors — they are often sentinels, out-of-band markers, or a second record kind sharing the
stream. Several of the open questions below are stated as populations for exactly this reason.

## 2. `MVER` is a format version, not a build

The PM4 `MVER` payload is `10 30 00 00` (12304 / `0x3010`); PD4 is `30 00 00 00` (48 / `0x0030`).

The PM4 value is **constant across the corpus** — verified on files spanning a 20× size range
(63,628 / 164,952 / 1,267,923 bytes), each with an identical 32-byte `MSHD`. It therefore encodes
neither a size nor any content-derived quantity.

Read consistently from byte 0, that is **PM4 = version 16**, **PD4 = version 48**. PM4's `0x30` high
byte is **undecoded**; it should not be assigned a meaning yet.

12304 resembles the real client build `4.0.1.12304`, which is roughly contemporary with this corpus,
so the build reading deserves a proper answer rather than dismissal. Constancy alone does **not**
settle it — a build stamp would also be constant if every file came from one build, which here it
plausibly did. What settles it is **PD4**: it carries **48**. No WoW build number is 48. A field that
holds 48 in one file of the family cannot be a build stamp in another, so the word is a format
version. The digit resemblance in PM4 is then a coincidence, but the reason is PD4, not the
resemblance itself.

---

## 3. `MSUR` — walkable surfaces

32 bytes per entry.

| offset | type | meaning |
|---|---|---|
| `0x00` | uint8 | **class flag byte** (`0x10` WMO, `0x02` outdoor, `0x04` too steep, `0x01` working). Classes `16..21` are WMO surfaces; class `3` is M2 doodads (100% `_0x1C == 0`). Earlier "elevation strata" reading refuted — see §3.2. **Not** at `+0x08` (`+0x08` is `normal.y`) |
| `0x01` | uint8 | **vertex count** of this surface |
| `0x02` | uint8 | **count of this surface's `MSLK` entries** — see §4 |
| `0x03` | uint8 | padding (always `0`) |
| `0x04` | float[3] | surface normal (`+0x04` X, `+0x08` Y, `+0x0C` Z; matches polygon normal within `5°` for `506,626 / 518,092` surfaces) |
| `0x10` | float | **signed plane distance** (`-dot(normal, v0)` in raw `MSVT` space: `518,080 / 518,092 = 99.998%`, median error `0`) |
| `0x14` | uint32 | **first index into `MSVI`**, window length = `0x01` |
| `0x18` | uint32 | **first index into `MSLK`**, window length = `0x02` — see §4 |
| `0x1C` | float | **Z of the placement that produced this object** (`0.0f` = unattributed/doodad bucket) — see §5 |

A surface is a **polygon fan** over `MSVI[0x14 .. 0x14 + 0x01)` → `MSVT`. Faces = Σ(count − 2).

### 3.2 Correction: `0x00` is a flag byte, not elevation strata

The earlier reading treated values `16..21` as height tiers. The operator-supplied PM4 research
shows they are **flag combinations** on a WMO surface: `0x10` = WMO, `0x02` = outdoor, `0x04` =
too steep, `0x01` = working/unexplained. Class `20` (`0x14`) is the "too steep" class: its mean
normal Z is **0.590** against **0.887** for non-steep classes in the Spec 304 Phase 0 corpus probe
(`518,092` surfaces). Class `3` (M2 doodads) has `_0x1C == 0` for **184,356 / 184,356** surfaces.
Polygons carry **3–24** vertices (the earlier 3–10 bound was a corpus artefact).

Polygon sizes are **not** triangles. In the garrison PD4: 4×2640, 5×385, 3×257, 6×151, 7×7 —
**77% quads**.

### 3.1 Correction: `0x18` indexes `MSLK`, not `MSCN`

PD4/PM4 leave `_0x18` unlabeled (`uint32_t _0x18`); earlier `wow-viewer` code treated it as an index into `MSCN`. Measured over 309 non-empty files (`pm4 msur-window`):

| target | chain fits | Σ window lengths | target count | out of range | coverage |
|---|---|---|---|---|---|
| **`MSLK`** | **517,783 / 517,783 (100.0000%)** | **1,273,335** | **1,273,335** | **0** | **100%** |
| `MSCN` | 100% | 1,273,335 | 1,342,410 | **6,240** | 93.52% |

Against `MSLK` the windows tile the stream exactly, with zero overruns. Against `MSCN` they overrun
6,240 times and cover only 93.52%. The `MSCN` reading is eliminated.

Detector power was established before the claim: a positive control
(`0x14 + 0x01` → `MSVI`, known-true) fits 100%, and two negative controls reusing the same start
field with a wrong length fit 22.25% and 8.46%.

The earlier reading measured `_0x18` as a *single index* and concluded "MSCN is not one boundary
vertex per surface." That conclusion was correct from the wrong model: a single index per surface
cannot reach a stream larger than the surface count. It is a **window**, and its length lives at
`0x02`.

---

## 4. `MSLK` is the surface-adjacency graph

Each `MSUR` owns the contiguous run `MSLK[0x18 .. 0x18 + 0x02)`. Within that run, `MSLK.RefIndex`
names a **neighbouring surface** — not the owning one.

- Owner round trip (`MSLK[j].RefIndex == owning surface`): **18 / 1,273,335 (0.0014%)** — systematically zero.
- Reciprocity (`j ∈ N(i) ⇒ i ∈ N(j)`): **1,257,562 / 1,273,301 = 98.76%**, with 18 self-edges.
- The delta histogram of `RefIndex − owningSurface` is **symmetric** (+1/−1: 1418/1418; +2/−2: 368/368; +3/−3: 286/286).

A directed or accidental relation does not reciprocate. `MSLK` is therefore the **undirected
adjacency graph** of the navmesh.

### 4.1 Correction: `_0x04` is a connection id, not an object-group id

The earlier "object-group id matching `MPRL._0x04` (`98.97%`)" reading is **refuted**. `MSLK._0x04`
is a **dense connection id** shared by the two directions of most links, and
`MSCN[len(MSUR) + connectionId]` is that connection's portal point. `MPRL._0x04` is instead the
**index of the touched MSUR polygon** — the two fields merely overlap numerically because both are
small dense integers. The Spec 304 Phase 0 probe verified the edge-ordinal half of this model:
`672,246 / 672,246` flag-1 links have both source-edge endpoints on the target polygon (§6c).

Link flags (`_0x00`) are connection roles: bit `0` = fully shared edge with no portal; bit `1` =
partly shared edge with a 2-yard vertical portal quad; bit `3` (`0x08`) = target is higher (median
`+0.98` yd); bit `2` (`0x04`) = target edges not collinear; bit `4` (`0x10`) = local WMO-only
(confirmed corpus-wide, `0` cross-tile links).

**47.03%** of adjacency records carry an `MSPI`/`MSPV` path window (598,882 of 1,273,319) — a
**vertical quad** standing on that connection. The other 53% (`MspiFirstIndex < 0`) are **open
passage**, not missing data. Independently, the path windows are 98.05% size-4, 99.6% coplanar, and
**0 of 598,790 have Z as their dominant normal axis** — walls. `MSUR` normals are 91.7% Z-dominant —
floors.

Composed: *walkable polygons, each owning a run of adjacency records naming reciprocal neighbours,
with a vertical quad erected on the blocked subset.*

Connected components of this graph are **finer than objects** — tile `00_00` has 299 components
against 16 objects, 99.00% pure but only **0.33% distinct**. Components are walkable islands inside
an object. **1.19%** of edges cross an object boundary, so the mesh is genuinely stitched between
objects.

---

## 5. Correction: `0x1C` is a placement Z, not a packed key

`MSUR._0x1C` is widely treated as a packed identity field (locally nicknamed "CK24", decomposed into
type/high/low bytes). **It is an IEEE-754 float** holding the **Z coordinate of the ADT placement
that produced the object.**

Measured against `MODF`/`MDDF` placement records:

| \|float − placement Z\| | matched | control (correspondence rotated) |
|---|---|---|
| ≤ 0.001 | **904 / 966 = 93.58%** | 2.10% |
| ≤ 5.0 | 97.00% | 67.61% |
| median \|Δ\| | **0.000000** | 1.963654 |

Bit-exact. The match also yields the **source model filename** —
`0x40AA0A7E = 5.3138 → GuardTower_intact.wmo`.

Three independent confirmations that do not rely on the ADT join:

1. Correlation with each object's bbox floor Z = **0.995227**; controls −0.125 (min X) and 0.011
   (surface count). Subtracting each object's own floor removes **90%** of the variance.
2. The high byte populates **only** float exponent bands `0x3D–0x43` and their **sign-set**
   counterparts `0xBD–0xC3`. **Negative values exist** — impossible for an object id. On one tile,
   16 values confined to three bands is ~10⁻³¹ under a uniform key.
3. Instances of one model share an identical `value − bboxMinZ` offset to three decimals
   (6.03/6.03; −10.11/−10.11; 0.372/0.374/0.374) — the model's origin-to-floor distance.

**It is not a packed vector.** The byte grouping invites reading `AA BB CC` as a quantised XYZ, but
byte-level correlation against object geometry is noise: `BB` and `CC` score |r| < 0.06 against every
axis and every extent, while the whole word as a float scores **0.997** against centre Z. The one
non-trivial byte correlation, `AA` at -0.529 against centre Z, is the float's **exponent** tracking
magnitude - evidence for the float reading, not against it. Decisively, **904 of 904** matched
objects have the whole 32 bits equal the placement's `Position.Z` to within 1e-6; bits identical to a
float in another file cannot also carry X and Y.

**It is not a bounding box.** It coincides with the mesh bbox min in 3 of 904 objects, with max in
**0**, and with centre in **0**. It sits *below* the bbox 57.41% of the time and *inside* it 42.59%,
**never above** — the signature of a model origin at or beneath the walkable floor (median
normalised position −0.037).

**Consequences.** Every "CK24" slice is a slice of a float; the nickname's "type" byte is the float's **exponent band**, which is why a tile appears to have only ~4 "types". Grouping by the value works only because distinct placements sit at distinct heights, and it **must collide for two objects at equal height** (resolved in viewer tooling by using composite `(TileX, TileY, ComponentId)` object identity). `0x1C == 0` (`0.0f`) is not an object: it is the unattributed/doodad bucket, described in §5a.

The field carries **no X or Y**. A full per-object placement is `(placement.X, placement.Y, 0x1C)`,
where X and Y come from the joined `MODF`/`MDDF` record and `0x1C` is both the join key and the
authored Z.

---

## 5a. The `0x1C == 0` bucket is vertically stretched

The two populations `0x1C` splits are not just "attributed" and "unattributed" — they have
**different geometry**. Measured over 502 files, per-surface vertical extent (world units, the Z
range of one `MSUR`'s own vertices):

| | `0x1C == 0` | `0x1C != 0` |
|---|---|---|
| mean surface vertical extent | **2.51** | 1.09 |
| max | **122.7** | 60.6 |
| surfaces taller than 5 | **12.00%** | 3.65% |
| surfaces taller than 20 | **1.38%** | **0.03%** |

The last row is the sharp one: a surface spanning more than 20 world units vertically is **46 times**
more common in the unattributed bucket. A walkable floor quad does not span 122 units of height, so
the bucket is not simply "the floors nobody joined to a placement".

**Reported in-client behaviour.** Objects standing over water, ice, or an open pit — docks are the
clearest case — have collision that runs from the top of the object all the way down to the surface
beneath it, regardless of the object's actual shape. The stated purpose is to stop a player from
getting *behind* or *underneath* such an object: an icy waterfall meant to read as solid permafrost
should not be walk-through-able from the side. This is an observation from playing the maps, recorded
here as the leading explanation, not a decode.

**What the data supports, and what it does not.** If the stretch were a vertical *skirt* sealing an
underside, tall surfaces should be vertical. They skew that way but not decisively: of surfaces taller
than 5, **21.85%** are non-Z-dominant, against **9.86%** of short surfaces — a real 2.2x enrichment,
leaving roughly four out of five tall surfaces still Z-dominant, i.e. **steep ramps and cliff faces**
rather than walls. PM4 already has dedicated vertical geometry in `MSPV`/`MSPI` (0% Z-dominant), and
the unattributed bucket carries a wall quad on 40.69% of its links. So the sealing function is most
likely served by `MSPV` walls, with the stretched `MSUR` polygons being steep terrain-following
collision alongside them.

**The over-water reading was tested, and it does not hold.** Binning these surfaces and the ADT's
`MCNK` cells into one frame - verified exactly, `col == 15 - IndexY` and `row == 15 - IndexX` at
100.00% over 71,680 chunks with nothing off-grid - gives:

| | tall (extent > 5) | short | base rate |
|---|---|---|---|
| over a liquid cell | 26.13% | 29.07% | 14.42% |
| over a hole cell | 0.52% | 0.42% | 0.11% |

Tall surfaces are **not** more likely to sit over water; marginally less. What is real is that the
bucket *as a whole* sits over liquid at roughly twice the base rate, so this collision does cluster
near water - tallness simply adds nothing on top of that. Binning is by surface centroid at 33-unit
cell granularity, so an overhanging skirt whose centroid lands on the shore cell would not register;
the coarse claim is refuted, a per-vertex version is not.

**Consequence for anyone generating these files.** The unattributed bucket is not a bag of leftover
floor quads. It contains geometry whose vertical extent is a deliberate property, so an exporter that
emits only flat walkable surfaces per model will not reproduce it. What sets that extent is still
open.

---

## 6. `MSCN` — path-graph points (centroids + portal points)

> **2026-12-04 correction.** The "ordered boundary contour polyline/ring chain" reading below was
> based on point-set and point-order statistics. The operator-supplied PM4 research identifies the
> actual construction, and the Spec 304 Phase 0 probe confirms the count identity on all `309`
> geometry files:
>
> - `MSCN.Count == len(MSUR) + distinct(MSLK._0x04 connection ids)` — **309/309** files.
> - `MSCN[i]` for `i < len(MSUR)` is polygon `i`'s point: **68%** are exact area centroids within
>   `0.02` yd; the rest are shifted by small near-constant xy offsets (cause open). The local probe
>   measured **96.15%** within `1.0` yd of a vertex-average centroid (24.21% within `0.02` yd —
>   the exact test needs an area-weighted centroid).
> - `MSCN[len(MSUR) + connectionId]` is the connection's portal point: the portal quad's **xy**
>   centre within `0.001` yd in the external research; the local probe measured **54.32%** within
>   `0.01` yd using a reconstructed MSPI→MSPV centre (portal-centre reconstruction needs follow-up).
>
> The repeated, shifted 8-point pattern on tile `00_00` is the two GuardTower placements, whose
> `MODF` positions differ by exactly that shift. The "boundary contour" and "no known index
> consumer" conclusions below are therefore **superseded**; the ordered-chain statistics remain
> valid measurements of a point stream whose ordering follows polygon + connection-id emission.

`MSCN` holds **positions**, in the same coordinate frame as `MSVT` and `MSPV` (all three share axis
order and overlapping ranges; `MPRL` is the only permuted chunk in the file). The viewer draws them
at the correct object locations using the plain canonical transform.

**It is not normals.** 0 of 1,342,410 points have unit length; lengths run 238.7 – 44,773.7, mean
26,566.9 — coordinate magnitudes, not direction vectors. A reading of MSCN as normals, or as ray
directions for navmesh generation, is eliminated.

**It is per-object.** 1,886 of 1,895 object groups carry MSCN — only 9 do not.

**Objects share MSCN nodes with each other.** **1,214** of those 1,886 groups (64.4%) reference MSCN
nodes that another group also references. MSCN is therefore not a private per-object vertex list; it
is a **node network the objects index into**, and node reuse is where objects meet.

**MSCN frequently extends beyond the object's own mesh.** Comparing each group's MSCN bounds against
its `MSVT` bounds: **1,162 fit inside, 724 do not**. Those 724 are objects whose node set reaches
outside their own surface geometry — the expected shape for connective or boundary nodes, and the
population to look at for objects spanning more than one tile. (The XY-swapped variant of the same
test scores 10 / 1,876 and is eliminated, so the frame is not in question.)

Prior art describes MSCN as the per-object **exterior boundary**, which is consistent with all of the
above and is not contradicted by anything measured here.

**The single-index reading of `_0x18` into MSCN is also eliminated.** It appears to hold at
511,891 fits / 6,201 misses, but that fit is an artefact of array size: `MSCN` (1,342,410) is
*larger* than `MSLK` (1,273,335), so almost any valid `MSLK` offset is automatically inside `MSCN`
by coincidence. Dissecting the 6,201 misses settles it — they are **5,158 distinct values** with
**no** `0xFFFF` or `0xFFFFFFFF` sentinel, only 5.26% landing within 16 entries past the array end,
and **50.25% more than 256 past it**. A genuine index overflows rarely and in a tight band; this is
broad scatter, the signature of a field being read against the wrong chunk.

So MSCN currently has **no known index consumer at all**, and every candidate inside the file has now
been eliminated. The reading this most supports is that **the consumer is external** — these are
server-side files, and nothing requires the thing that reads MSCN to be another chunk.

One version of that is testable and does **not** hold: MSCN is *not stored as a spatial acceleration
structure*. Measuring the mean distance between consecutive entries against the mean distance between
random pairs in the same file gives MSCN **0.1578**, against **0.1088** for `MSVT` and **0.0779** for
`MSPV`. MSCN is spatially local, but *less* so than both mesh streams — and a tree, Morton or grid
ordering would be markedly *more* ordered than a mesh accumulated object by object, not less. Nor is
it axis-sorted (50.77% ascending X, i.e. chance; `MSPV` by contrast is 73.01%). MSCN is written in
the same object-walk order as the geometry.

That distinction is worth keeping separate: the data may still *be* a lookup map that a consumer
indexes when it loads, but it is not shipped pre-ordered as one.

(The same dissection disposes of two other supposed relations. `MSLK.RefIndex` read as an index into
`MSUR` misses 4,553 times across **2,996 distinct values**, 86.65% of them more than 256 past the
end — those entries are simply not surface indices. `MSLK`'s group/object field read against `MSUR`
misses **38.6%** of the time across **32,481 distinct values** and is plainly not an index into it.)

**Nodes are their own points, not mesh vertices.** At a 0.25-unit tolerance, only **13.69%** of MSCN
points coincide with a floor vertex (`MSVT`) and **11.53%** with a wall vertex (`MSPV`); **85.09%
coincide with neither**. So MSCN is a separate point set living in the mesh's frame, not a re-listing
of mesh geometry.

**Population is steady per surface.** **2.591** MSCN points per `MSUR` surface corpus-wide, and the
per-file figure stays inside **1.00 .. 3.58** across 309 files. For scale: MSCN 1,342,410 against
MSVT 1,134,074 and MSPV 1,261,769 — comparable in size to both meshes while overlapping neither.
Note that MSCN's count sits close to `MSLK`'s 1,273,335 (ratio 1.054), which is a lead worth testing
rather than a decoded relationship.

**They are NOT on a lattice.** A snap test against candidate steps drawn from WoW's terrain
subdivision (tile 533.33, chunk 33.33, cell 8.33 and 4.17, plus 2.08 / 1.0 / 0.5 / 0.25) shows MSCN
landing on multiples at **0.287% / 0.345% / 0.506% / 0.732% / 1.167% / 2.133% / 4.119% / 8.402%** —
against an `MSVT` control of **0.428% / 0.487% / 0.652% / 0.873% / 1.315% / 2.160% / 4.077% /
8.418%**. The two streams are indistinguishable, and both sit at the rate chance predicts (`2ε/step`:
8% expected vs 8.40% observed at step 0.25, 2% vs 2.13% at step 1.0). Any reading in which nodes are
snapped to a regular grid is eliminated.

### Correction: `MSCN` is ORDERED, and the order is the connectivity

Everything above tests the point SET. None of it tests the point ORDER, and the order carries the
structure. Over 287 files and 1,342,247 points, the distance between **consecutive array entries** has
a median of **4.417** against **161.247** for a random pair drawn from the same file - 37 times tighter
than chance. `MSCN` is a **polyline**, not a cloud.

That also disposes of the open question above. Nothing indexes `MSCN` because nothing needs to: an
ordered chain is its own edge list.

The chain closes into **short rings**. Scanning forward from each point for a return to within 0.5
units in at most 64 steps succeeds for **6.09%** of starts, against **1.79%** on a shuffled copy of the
same points - a shuffle preserves the point set and destroys only the order, so it isolates ordering as
the thing being measured. Real ring lengths decay from three (3x7731, 4x3308, 5x2103, 6x1431, 7x1002),
while the shuffled control is flat across every length (170, 165, 161, 159, 157), which is what chance
produces.

And the rings lie **on the mesh, held off it by about a unit**:

| | median | within 1.0 |
|---|---|---|
| `MSCN` to nearest `MSVT` vertex | **1.245** | 41.7% |
| `MSCN` to nearest `MSPV` vertex | 1.809 | 33.9% |
| control: random point to nearest `MSVT` | 50.188 | 0.1% |

Forty times closer than chance, but not coincident - a consistent standoff rather than a copy.

**Leading reading, not yet proven: a navmesh contour set.** Chained, closing into short rings, lying on
the walkable surface but inset by a roughly constant distance, at two to three points per walkable
polygon - that is the signature of a walkable region eroded by an agent radius, which is what a navmesh
builder emits as its contour stage. A test that would settle it: contour points must hug the BOUNDARY
of a walkable region rather than its interior.

**Not doodad sets.** Tested directly against 58,876 real `MDDF` rows: nearest `MSCN` point to a doodad
has a median of 10.5 units with 15.1% inside one unit, against a random-point control of 25.2 units and
3.3%. The enrichment is real but small, and reflects doodads and collision geometry occupying the same
places; a doodad list would sit at zero.

## 6a. The three point streams are not copies of each other

`MSVT`, `MSPV` and `MSCN` are near-identical in size — 373,517 / 368,323 / 387,163 over 60 files,
within 5% — which invites reading them as parallel copies of one geometry carrying different
attributes. Coincidence at 0.25 units says otherwise:

| | | |
|---|---|---|
| MSVT on MSPV | 32.58% | MSPV on MSVT **43.15%** |
| MSVT on MSCN | 25.05% | MSCN on MSVT 15.76% |
| MSPV on MSCN | 19.46% | MSCN on MSPV 11.84% |

Copies would share nearly all their points; unrelated sets almost none. The measured 12–43% is
structural sharing. The strongest pair follows from §4: a wall quad stands on a blocked adjacency
edge between two floor surfaces, so **43% of wall vertices land on floor vertices** — they share the
junction line by construction rather than by duplication.

## 6b. `MSCN` is not doodad data

Worth stating separately, because the chain-and-ring structure invites the reading that `MSCN` links
sets of props. Tested directly against **58,876 real `MDDF` rows** across 161 tiles: the nearest
`MSCN` point to a doodad has a median distance of **10.5** units with 15.1% inside one unit, against a
random-point control of **25.2** units and 3.3%. The enrichment is real but small, and it is what
co-location produces - doodads and collision geometry occupy the same places. A doodad list would sit
at zero. The axis pairing was confirmed rather than assumed; the crossed pairings score 6,700 and
35,780 units.

Note also that WMO-attached doodads are not `MDDF` rows at all - they come from the WMO's own
`MODS`/`MODD` chunks - so this test says nothing about them either way.

---

## 6c. `MPRL` marks where a model meets the ground

Each `MPRL` point is a **terrain contact**: a position on the ground at the footprint of a placed
model. The component order given in the ledger was measured by exactly this property - the height
component lands inside the cell's own terrain height range 89.38% of the time with a median miss of
zero, and no other component order comes close.

### 6c.1 Corrected field semantics (2026-12-04)

| field | earlier reading | corrected reading | evidence |
|---|---|---|---|
| `0x00` | region/zone parent ID (`265` distinct) | **tile id** `(fileY << 8) \| fileX` | operator-supplied PM4 research, `265/265` verified |
| `0x04` | object-group id equal to `MSLK._0x04` | **index of the touched MSUR polygon** | always `< len(MSUR)`; point lies on that polygon's plane |
| `0x14` | small decaying counter (`0..6+`) | **edge ordinal of the touched polygon** (`-1` = interior point) | Spec 304 Phase 0: nearest polygon edge equals recorded ordinal for **91.23%** of edge points vs **17.07%** shuffled; polygons have up to 24 vertices |
| `0x16` | `0x0000` / `0x3FFF` | **`0x3FFF` exactly when `0x14 == -1`**, else `0` | **48,887 / 48,887** interior points carry the marker |

Interior points sit on the ADT surface inside the polygon (60–75% within `0.01` yd); edge points lie
exactly on the polygon edge with a step-on margin of about `−0.09..+1.33` yd above ground. Their
spacing along an edge is irregular (median `0.92` yd) and the sampling rule remains open.

**It is not an anchor, and it does not carry `_0x1C`.** Both readings fail:

- **Counts.** 178,588 `MPRL` points against 1,598 objects, and the point count equals the object count
  in **0.00%** of files and the `MODF` row count in **0.00%**. It is far denser than one point per
  placement - a contour, not a pin.
- **The float.** Bit-exact over 178,588 points, only **114** `MPRL.Y` values collide with their own
  file's `_0x1C` set, against a control of 6. That is 0.064%, which is coincidence. Every other
  component, and every origin-flipped form, scores **0**.

What is true is geometric rather than encoded: a building meets the ground near its placement height
because of where it stands. Measured against the terrain beneath each object's own footprint, a
placement Z is a **poor** ground estimate - median error 5.267 units, only 20.5% within one unit.

### Recovering terrain height from `MPRL`

Because the points are contacts, they are terrain height samples at known positions, which matters on
tiles whose ADT mesh no longer exists. Scored against 105 tiles that still have mesh:

| source | n | median error | p90 | within 1.0 |
|---|---|---|---|---|
| `MPRL` height | 69,648 | **0.202** | 1.457 | **80.8%** |
| object placement Z | 517 | 5.267 | 109.2 | 20.5% |
| control: terrain elsewhere in tile | 69,648 | 28.192 | 131.4 | 7.7% |

The limit is **coverage, not accuracy**. `MPRL` puts a sample in **9.51%** of a tile's 256 cells and
objects in 1.59%, both clustered where structures are. So terrain near buildings is recoverable to a
fifth of a unit and open ground is not sampled at all: these are high-confidence control points for
constraining or checking a reconstruction, not a reconstruction on their own.

---

## 6d. Reconstructing an `MODF` row from a PM4

Since `_0x1C` is bit-identical to `MODF.Position.Z`, an object already names a specific placement row.
Over 132 paired tiles and 1,061 objects, **99.6%** matched one. What else the geometry yields:

| field | recoverability |
|---|---|
| `Position.Z` | **exact** - it is the join key |
| `Position.X` / `.Y` | median 1.4-1.6 units, p90 ~21 (control 76/63) |
| `BoundsMax.Z` | median **0.028** units, 62.5% within 1 |
| other bounds axes | median 2.7-3.7 units |
| `Rotation`, `NameId`, `UniqueId`, `Flags`, `DoodadSet` | not recovered |

The axes are **not** swapped here: X-to-X scores 1.574 and Y-to-Y 1.397, against 4,932 and 4,931 for
the crossed pairings.

Two things shape that table. `MODF`'s bounding box is the **world-space AABB of the already-placed,
already-rotated model**, which is why `BoundsMax.Z` lands on the nose - the highest walkable surface is
the top of the box - and it means a valid box can be written **without knowing the rotation at all**.
The horizontal axes miss by a couple of units because a PM4 holds only collision-relevant geometry, so
its box is a subset: overhangs and roofs that carry no walkable surface never appear. `Position` misses
for a different reason - `MODF.Position` is the model **origin**, not the box centre - and that offset
is a per-asset constant, so it is learnable from assets placed more than once.

`MDDF` is a harder problem and not symmetric with this one. Doodads live in the `_0x1C == 0` bucket,
which is not split per-instance by the key, so recovering doodad rows means splitting that bucket by
adjacency component first; there is no free join to lean on.

---

## 7. `MPRR` — a 16-byte quadtree over the tile's terrain grid

> **2026-12-04 correction.** The `4k+3` sentinel-delimited reading below was an artefact of splitting
> the stream on `Value1 == 0xFFFF`. That `0xFFFF` is a **leaf's liquid-height field**, not a
> terminator. `MPRR` is a flat array of **16-byte nodes**; every chunk is an exact multiple of 16
> bytes. The Spec 304 Phase 0 probe measured **4,287,660 nodes** across `502` structured files:
> **3,247,873 leaves** and **1,039,787 inner nodes**. The leaf total matches the external research
> exactly (`3,171,410` ordinary leaves + `76,463` liquid leaves).

**Node layout:**

| offset | type | inner node | leaf |
|---|---|---|---|
| `0x00` | u16 | child 0 (low) | first `MPRL` index |
| `0x02` | u16 | child 0 (high) | low byte = `MPRL` count; high byte = **type flags** (never `0` → leaf discriminator) |
| `0x04` | i16 | child 1 (low) | **liquid height in quarter yards**; `0xFFFF` on non-liquid leaves |
| `0x06` | u16 | child 1 (high) | `0` |
| `0x08` | u16 | child 2 (low) | first cell x (`0..511`) |
| `0x0A` | u16 | child 2 (high) | first cell y |
| `0x0C` | u16 | child 3 (low) | last cell x |
| `0x0E` | u16 | child 3 (high) | last cell y |

Inner nodes hold four `u32` child **node indices** (quadrants `(x,y)`, `(x+1,y)`, `(x+1,y+1)`,
`(x,y+1)`); all resolve `< N_blk`. Nodes `0..255` are the tile's ADT chunks, each a `32×32`-cell
square. The tree is **minimal by type**: every inner node whose children are all leaves has children
of differing types — a leaf is a maximal aligned square of one type. Liquid height and `MPRL`
membership never cause a split.

**Verified measurements (Spec 304 Phase 0):**
- Leaf type distribution: `3=1,483,949` (walkable), `5=1,016,226` (too steep), `17=655,672`,
  `9=62,688` (liquid), `41=20,663`, `25=8,675`.
- `76,463` liquid leaves carry a height; `3,155,847 / 3,155,847` non-liquid leaves have `0xFFFF`.
- `3,247,873 / 3,247,873` leaf cell rectangles are ordered and inside the `0..511` grid.
- Leaf `MPRL` ranges cover **178,588 / 178,588** records **exactly once** (`0` gaps, `0` overlaps,
  `0` out-of-range); a permuted-start control covers only `63.62%`.
- Leaf types are flags: `0x03` walkable, `0x05` too steep, `0x08` liquid, `0x10` object-covered,
  `0x20` object-in-liquid. The `0x19` (liquid + object) and `0x29` (liquid with object in it) classes
  remain partly unexplained; the external research catalogues affected tiles.

**Terrain types are regenerable from the ADT** (external research): a cell is steep when an ADT
triangle crossing it has normal Z `< 0.6` (53°), reproducing `99.4%` of cells; liquid height equals
`4 × MH2O` height for `534,752 / 534,786` cells on 14 tiles. The residual `0.6%` extra-steep cells
near cliffs are unexplained (possibly a different bake-time heightmap).

## 7a. State of knowledge, field by field

Most of this format is still undecoded. The sections above describe the parts that are measured; this
table is the honest accounting of the rest, so a reader can tell a result from an assumption.

**MEASURED** = corpus-wide evidence with a control. **PARTIAL** = real evidence, not closed.
**UNKNOWN** = no evidence; any name given to it is a placeholder.

| chunk | field | status | note |
|---|---|---|---|
| `MVER` | word | PARTIAL | low byte = version; **not** a build or size (measured). High byte `0x30` on PM4 UNKNOWN |
| `MSHD` | `0x00`, `0x08` | PARTIAL | clamped at `534` (`ceil(533.333)`) in **502/502** files; external research reads them as the overlap of a multi-tile rectangle with the tile. Values are **shared by groups of neighbouring tiles** (e.g. `b=974` across 13 tiles). `b` is **not** a region id — the same value appears on far-apart tiles. Earlier crossed correlations against point-stream spans (`+0.780`/`+0.847`) did not hold in Phase 3 |
| `MSHD` | `0x04` | PARTIAL | `== 1` marks a tile with **no surfaces**: 140 of 193 empty tiles, **0 of 309** tiles with geometry. Otherwise 207 distinct values over 309 geometry tiles, 62 shared by more than one tile. **All tile-coordinate readings eliminated** (packed XY 0/502, low byte as tile X or Y 1/502). Acts as a scene-region bucket, not a unique cross-tile owner |
| `MSHD` | `0x0C`–`0x1C` | **Verified** | **zero in 502/502 files** — five reserved fields, not five mysteries |
| `MSPV` | positions | **Verified** | wall/step portal vertices (only `43.15%` coincide with `MSVT` at `0.25 yd`, along shared floor-edge junctions) |
| `MSPI` | indices | **Verified** | 2,418,205 fits, 0 misses into `MSPV` |
| `MSCN` | positions | **Verified** | **path-graph points**: `MSCN[i<len(MSUR)]` = polygon centroid (68% exact area centroids); `MSCN[len(MSUR)+connectionId]` = portal point. Count identity verified **309/309** files. The ordered-chain / short-ring statistics below are real measurements of emission order, but the "boundary contour" reading is **superseded** (§6). NOT doodad data (§6b) |
| `MSLK` | `MspiFirstIndex`/`Count` | **Verified** | vertical wall/step quad window (`98.05%` 4-index, `0%` Z-dominant); `MspiFirstIndex == -1` = open passage (`52.97%`) |
| `MSLK` | `RefIndex` | **Verified** | target `MSUR` surface in the tile addressed by `LinkId` (`1,257,562` same-tile `100%` reciprocal; `15,773` cross-tile: `14,659` resolved to 8-neighbors, `1,114` to absent files, `0` out-of-range) |
| `MSLK` | `_0x00` type flags | **Verified** | **a 5-bit connection-role bitfield**: bit `0` = no geometry (`0x01`/`0x11` carry no wall window `100%` across `443,882` records; other 8 values carry one `100%` across `386,351`). Bits `1` and `2` never co-occur. Bit `4` (`0x10`) = local-only (`0` cross-tile links for `17/18/20/26/28`) |
| `MSLK` | `_0x04` | **Verified** | **dense connection id** shared by reciprocal link directions; `MSCN[len(MSUR)+id]` is the portal point. Earlier "object-group id matching `MPRL._0x04`" reading **refuted** (§4.1) |
| `MSLK` | `SystemFlag` | **Verified** | **constant `32768` (`0x8000`)** across `486,819+` records |
| `MSLK` | `_0x02` | **Verified** | **constant `0`** — real padding |
| `MSLK` | `_0x01` (`Subtype`) | **Verified** | **zero-based source-polygon edge ordinal** (`0..count-1` in `MSVI`-window order), valid across all `1,273,335` records (Spec 279 Phase 2A: `674,013` boundary matches vs `137` shifted / `96` one-based; `536,142 / 598,882` vertical-plane alignment) |
| `MSLK` | `LinkId` (`_0x0C`) | **Verified** | **tile address** packed `0xFFFF0000 \| (second << 8) \| first` (`98.74%` off-diagonal vs `0.00%` filename order; high 16 bits `0xFFFF` in `1,273,335 / 1,273,335` records). `82.5%` same tile, `17.5%` adjacent tile, `0%` distant |
| `MSVT` | positions | **Verified** | floor vertices (YXZ pre-subtraction order in PM4; `Pd4ResearchReader` swaps X/Y in PD4) |
| `MSVI` | indices | **Verified** | `1,930,146` fits, `0` misses |
| `MSUR` | `0x01`, `0x02`, `0x14`, `0x18`, `0x1C`, normal | **Verified** | see §3–§5 (`+0x1C` collides for equal-Z objects) |
| `MSUR` | `0x10` | **Verified** | **signed plane distance**: `-dot(normal, v0)` in raw `MSVT` space (`518,080 / 518,092 = 99.998%`, median error `0`) |
| `MSUR` | `0x00` (`GroupKey`) | **Verified** | **surface class**: `0x03` = M2 doodad walkable top (`184,356` surfaces, `100%` `_0x1C == 0`); `0x10..0x15` = placed/WMO surfaces stratified by height (`0x10` lowest, `0x11/0x12` standard, `0x13` upper, `0x14` angled/roof). Located at `+0x00` (not `+0x08`, which is `normal.y`) |
| `MSUR` | `0x03` | **Verified** | **constant `0`** — real padding |
| `MPRL` | position | **Verified** | **only permuted chunk**: height is `Y`, horizontal pair is `(Z, X)`, so ADT placement space is `(MapOrigin - p.Z, MapOrigin - p.X, p.Y)` (`89.38%` inside cell terrain height range, median error `0.202`) |
| `MPRL` | `Unk02`, `Unk06` | **Verified** | **constant `-1` (`0xFFFF`) and `32768` (`0x8000`)** across all `178,588` records |
| `MPRL` | `Unk14`, `Unk16` | **Verified** | `Unk14` = **polygon edge ordinal** (`-1` = interior point); `Unk16 == 0x3FFF` exactly when `Unk14 == -1` (**48,887/48,887** interior points). Nearest-edge match **91.23%** vs **17.07%** shuffled (§6c.1) |
| `MPRL` | `Unk04` | **Verified** | **index of the touched MSUR polygon** (always `< len(MSUR)`; point lies on that polygon's plane). Earlier "object-group id equal to `MSLK._0x04`" and "packed angle" readings both **refuted** (§6c.1) |
| `MPRL` | `Unk00` | **Verified** | **tile id** `(fileY << 8) \| fileX` (`265/265` verified). Earlier "region/zone parent ID" reading refuted |
| `MPRR` | nodes | **Verified** | **16-byte quadtree nodes**: inner = four `u32` child indices; leaf = MPRL range + type byte at `0x03` + quarter-yard liquid height at `0x04` + `512×512` cell rect. `3,247,873` leaves / `1,039,787` inner nodes; leaf ranges partition all `178,588` MPRL records exactly once (§7) |
| `MDSF` | both indices | **Verified** | `2,684` fits, `0` misses; links destructible `MSUR` surfaces to `MDOS` states |
| `MDOS`, `MDBH`, `MDBI`, `MDBF` | | PARTIAL | destructible-building payload (`MDBH=502, MDBI=10, MDBF=30, MDOS=526`); present essentially on one tile in this corpus |
| `MCRC` (PD4) | word | **Open** | `0` in the v48 reference file (`MSHD` absent/unparsed in PD4 `Pd4ResearchReader`) |

### `MSHD.0x00` and `0x08` are clamped spans, not counts

Both are capped at **534**, which is `ceil(533.333)` — the tile size in world units — and they saturate there on `27.5%` of tiles with geometry and `76.2%` of empty ones. Against `MDBH` / content metrics they correlate at `r = 0.7623 / 0.7946` (Phase 3 `Pm4MshdProbe`) and `r = 0.39–0.58` against raw placement spans, whereas against individual point-stream spans (`MSCN`, `MSPV`, `MSVT`) `r = 0.13–0.26` with median differences of `+42` to `+96` units. Whatever they measure is related to tile content span rather than any single geometry stream's bounding box.

Counting fields rather than chunks, much metadata remains open: **`MSHD`'s three live fields and several `MPRL`/`MPRR` details** lack final native names, while the core polygon, adjacency, contour, portal, and placement-Z structure is solidly established.

---

## 7b. How to Render PM4 and PD4 Data

PM4 and PD4 carry non-renderable collision/navmesh geometry, so any renderer should present them as an interpretable debug/curation overlay above terrain and models.

### 1. Coordinate Transforms
- **PM4 surface, portal, and contour streams (`MSVT`, `MSPV`, `MSCN`):**
  ```text
  rendererX = MapOrigin - raw.X     // MapOrigin = 17066.66666 (32 * 533.33333)
  rendererY = MapOrigin - raw.Y
  rendererZ = raw.Z                 // apply /36.0 only if source is in internal inches
  ```
- **PM4 terrain-contact points (`MPRL`):** `MPRL.position` is permuted `(horizY, height, horizX)`:
  ```text
  rendererX = MapOrigin - p.Z
  rendererY = MapOrigin - p.X
  rendererZ = p.Y
  ```
- **PD4 object-local streams:** `Pd4ResearchReader` swaps `X/Y` while reading `MSVT` (`(y, x, z) -> (x, y, z)`). Render PD4 vertices directly around `(0, 0, 0)` (or multiply by a model placement matrix)—do **not** subtract `MapOrigin`.
- **Z-fighting prevention:** Either enable `glPolygonOffset(-1.0, -1.0)` on overlay fills/lines or apply a small `+Z` lift (e.g., `+0.5` yd) above terrain/WMO surfaces.

### 2. Geometry Construction
1. **Walkable/Structural Surfaces (`MSUR` + `MSVI` + `MSVT`):** Skip entries with `IndexCount < 3`. Fan each polygon `[MsviFirstIndex .. +IndexCount)` around `v0`: emit triangles `(v0, v_i, v_{i+1})` for `i = 1..count-2`, and emit closed perimeter wireframe lines `(v_i, v_{(i+1) % count})` deduplicated by undirected vertex-index pair. Drop long artifact edges (e.g., `length > 64` yd).
2. **Vertical Wall/Step Portals (`MSLK` + `MSPI` + `MSPV`):** For links with `MspiFirstIndex >= 0` and `MspiIndexCount >= 3`, read `MSPI[MspiFirstIndex .. +MspiIndexCount]` into `MSPV`, fan-triangulate as vertical quads (`0%` Z-dominant), and draw perimeter edges in a distinct wall color or toggleable layer.
3. **Boundary Contours (`MSCN`):** Draw consecutive entries as polylines (breaking segments longer than a chain threshold, or rendering points as scaled markers/cubes).
4. **Terrain Contact Pins (`MPRL`):** Draw vertical stem+head pins at transformed `MPRL` positions, grouped by `MPRL._0x04`.
5. **3D Envelope Extrusion (Reconstruction Aid):** Compute a 2D convex hull over a component's surface vertices, find `topZ = max(Z)` and `baseZ` (`MSUR._0x1C` → mean `MPRL.Z` → bounds fallback → `topZ - 3.0`), and emit vertical hull wall quads/wireframes. Align doodad candidate models (`MSUR._0x00 == 0x03`) to `topZ - modelTopZ * scale` and WMO candidates to `baseZ`.

### 3. OpenGL Pass Ordering, State & Coloring
- **Render Pass:** Draw PM4/PD4 in **Pass 4 (Debug Overlays)** *after* opaque terrain/WMO/M2, liquids, and transparent models.
- **Draw Order & State:**
  1. **Translucent Fill:** Unlit `vec3 pos + vec4 color` (`alpha ~ 0.20`), `GL_BLEND` (`SRC_ALPHA, ONE_MINUS_SRC_ALPHA`), `glDepthMask(false)`, `glDisable(GL_CULL_FACE)`, optional depth-test toggle (`GL_LEQUAL` vs X-ray).
  2. **Markers (`MSCN`, `MSPV`, `MPRL`):** Solid cubes or pins/polylines.
  3. **Wireframe Lines:** Unlit `vec3 pos + vec3 color`, configurable `glLineWidth`, followed by selection/compound AABB bounds. Restore `glDepthMask(true)`, `glDisable(GL_BLEND)`, `glEnable(GL_CULL_FACE)`, and `glLineWidth(1.0)`.
- **Color Palettes & Selection Preservation:**
  - *Semantic Category:* Key off `MSUR._0x00` (`0x03` doodad, `0x10..0x13` floor elevation tiers, `0x14` angled/roof). Preserve semantic hues on selection (`lerp(color, selectionYellow, 0.25)`) so surface tiers stay readable.
  - *Instance Cluster:* When `_0x1C != 0`, seed HSV hues from `_0x1C`; when `_0x1C == 0`, seed from quantized world anchor `(X, Y, Z)` + topological component so adjacent doodads contrast.
  - *Cross-Tile Compound Assembly:* Stitch elevation-sliced hulls across 533.33-yd tile borders using coincident `MSCN` (`<= 0.5` yd), `MSPV` portal vertices, and `MSLK` cross-tile `LinkId` targets so clicking any piece highlights the whole multi-tile structure.

### 4. Reference Implementation Notes (`wow-viewer`)
- **Overlay renderer & geometry:** `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/Pm4OverlayMeshRenderer.cs`, `Pm4OverlayGeometry.cs`, `Pm4OverlayCoordinates.cs`, `Pm4ColorCodingService.cs`, `Pm4CompoundObjectService.cs`; core algorithms in `WowViewer.Core.PM4` (`Pm4ColorCodingEngine.cs`, `Pm4FootprintExtruder.cs`, `Pm4CentroidCalibration.cs`, `Pm4DirectModelMatcher.cs`, `Pm4SpatialClustering.cs`).
- **Known viewer implementation quirks:**
  - `LoadLoosePm4File` currently routes `.pd4` through `Pm4ResearchReader` instead of `Pd4ResearchReader` and applies `MapOrigin` subtraction rather than object-local rendering.
  - `MSCN`/`MSPV` render as capped solid cubes (`15,000`/`8,000` caps) rather than polylines; `MSPV` wall quads are merged into parent surface VBOs (inheriting surface color instead of `ColorWall` and bypassing the `64`-yd edge filter).
  - Uses `+0.5f` Z-lift rather than `glPolygonOffset`; `obj.Center` is computed after anchor-localization (placing un-transformed centroid pins near `(0, 0, 0)`); `ComputeTileFingerprint` omits several transform/filter states; `RebuildTileMeshGpuBuffer` uses tile-level culling only.

## 8. Reproducing these figures

All commands below run via `WowViewer.Tool.Inspect` (see `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/`), with measurement receipts stored under `wow-viewer/specs/270-pm4-object-association-ledger-and-placement/evidence/` and `wow-viewer/specs/279-decode-pm4-format/evidence/`:

```powershell
# Core inspection & corpus audits
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 inspect --input <file.pm4>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 audit-directory --input <dir>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pd4 inspect --input <file.pd4>

# Structural & format probes
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 msur-window --input <dir> [--describe]
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 adjacency-components --input <dir> [--packed] [--surface-z]
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 placement-z --input <dir>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 mshd --input <dir>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 bounds-audit --input <dir> --by-region
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 mprr --input <dir>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 linkid-order --input <dir>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 mscn-chain --input <dir> --adt-dir <dir>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 mprl-anchor --input <dir> --adt-dir <dir>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 terrain-recovery --input <dir> --adt-dir <dir>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 modf-recovery --input <dir> --adt-dir <dir>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 zero-bucket --input <dir>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 stretch-locality --input <dir> --adt-dir <dir>

# Spec 304 Phase 0 read-only forensic probes (PM4 + WL*)
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- phase0-forensic --pm4-dir <pm4-dir> --wl-dir <wl-dir> --output <receipt.json>
```

The Phase 0 probes and their positive/negative controls are receipted in
[`phase0-forensic-receipt.md`](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md).
Two criteria remain open (WL\* weld-slot overall threshold, MPRR cell-frame containment); all other
experiments reached their positive-control thresholds on the real corpus.

`--adt-dir` wants the directory holding the tiles' ADTs. Two traps there, both of which produce a
clean-looking null rather than an error. A corpus can mix monolithic and split tiles, and for split
ones the root file may exist but be **zero bytes** with the content in `_obj0`/`_tex0`; and `MCNK`
terrain lives only in a monolithic file or a non-empty root, never in an `_obj0`. So the file that
carries a tile's placements is often not the file that carries its terrain.

---

## 9. Open questions

- `MSUR._0x10`'s exact convention.
- `MSCN` centroid shifts: ~32% of polygon points are offset by small near-constant xy amounts
  (about `(-0.20, -0.19)` yd for ~30%); cause open. Portal-centre reconstruction also needs
  follow-up (local probe: `54.32%` XY agreement at `0.01` yd).
- What sets the vertical extent of the stretched `_0x1C == 0` surfaces. The over-water reading is
  refuted at cell granularity (§5a); a per-vertex version is not.
- `MPRR` leaf types `0x19` (liquid + object) and `0x29` (liquid with object in it), the `0.6%`
  extra-steep cells near cliffs, and the exact `MSHD` `a/b/c` rectangle semantics.
- `MVER`'s `0x30` high byte on PM4.
- `MSLK` flag `0x04` (non-collinear target edges) and bit `0x10` (local WMO-only) mechanisms.
- Rotation, for placement reconstruction (§6d). Assets placed more than once can be registered against
  each other, which gives relative rotation; pinning it absolutely needs one instance with a known
  `MODF` row.
- Whether `MSUR` floor surfaces sitting at ground level are a further terrain-height source. They are
  far denser than `MPRL` and would lift the 9.51% coverage in §6c. Untested.
- **Resolved since the previous revision:** `MPRR` framing (§7), `MSLK._0x04` / `MPRL._0x04` /
  `MPRL._0x14` / `MPRL._0x00` semantics (§4.1, §6c.1), `MSUR._0x00` flag bits (§3.2), and the
  `MSCN` construction (§6). The "34.4% unlinked" and "1.24% non-reciprocal" figures were artefacts
  of same-`_0x04` local-only filtering; `MSUR._0x18..+0x02` partitions all `1,273,335` `MSLK`
  records with zero overruns.

---

## 10. Cross-reference: WL\* weld graph (Spec 304 Phase 0)

The `WLW`/`WLM`/`WLL` liquid files are a separate format (see [`wl-draft.md`](wl-draft.md)), but the
Spec 304 Phase 0 probe measured their `Data[0..63]` weld table on the same corpus and the result is
relevant to PM4 terrain/liquid reconstruction:

- `Data[0..63]` is **16 × { int32 neighborBlockIndex, uint32 subIndex }**. Across `3,949` blocks and
  `29,598` non-`-1` links: `0` out-of-range neighbor indices, `0` out-of-range subIndices
  (`0..3`), and `Data[64..79] == 0` in every block.
- **100.00%** of links connect blocks that share a boundary vertex (shuffled-neighbour control:
  **5.77%**). Slots `12..15` are axial edge links (`S/E/N/W`) at **99.89–100%**; slots `0..11` are
  **corner links** connecting a corner vertex to the two axial neighbours and the diagonal neighbour
  around that corner (block-centre offsets include `(-25,-25)`, `(-25,25)`, `(25,25)`, `(25,-25)`).
  The earlier `57.66%` figure came from applying an axial-edge-only model to corner links.
- The MPRR cell frame was also resolved in the same follow-up: `cellX = (MPRL.X - firstIndex*533.333)/1.041667`,
  `cellY = (MPRL.Z - secondIndex*533.333)/1.041667`; MPRL points fall within 3 cells of their owning
  leaf for **98.37%** of records and within 8 cells for **100%**.
- Raw `WL*` vertex Z matches companion `MH2O` Z (`< 0.01` yd); the long-standing "buried water"
  symptom came from `WlLiquidLoader`'s transposed XY mapping, not from a Z scale or offset.

Receipt: [`phase0-forensic-receipt.md`](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md).

---

## 11. Anomaly sweep — data that does not match other data (2026-12-05)

A read-only sweep over all `616` PM4s checked for skipped chunks and cross-data mismatches
([`pm4-anomaly-sweep.md`](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/pm4-anomaly-sweep.md)):

- **No skipped data.** All `502` structured files contain exactly the 16 known chunks; `0` unknown
  signatures and `0` parse diagnostics. `114` files are zero-byte and `140` are `MSHD.b=1` stubs.
- **Cross-tile links.** `15,773` links target another tile; `1,114` (7.1%) target a tile with no PM4
  on disk (top: `29_47` 158, `35_40` 115, `55_23` 82). `0` out-of-range target indices, and
  `14,356` (91.0%) have a reciprocal link back to the owning source `MSUR` index.
- **`MDOS.word0` is a MODF uniqueId, not an MDBH index.** All `24` non-empty `MDOS` entries match an
  `MDBI` uniqueId; `0` are `< MDBH.count`. The legacy audit's "24 invalid" is a field-semantics
  error, not corrupt data.
- **Placement-Z drift.** `230,280 / 271,603` (84.8%) non-zero `MSUR._0x1C` values match a placement
  Z in the tile or its 8 neighbours within `0.001` yd. The `41,323` unmatched (15.2%) are consistent
  with the companion ADTs being newer than the PM4 bake — objects moved or removed since generation.
- **MPRR liquid vs MH2O.** `92,000` liquid leaves across `109` tiles; `79` tiles have companion
  `MH2O`, `30` have none. Those 30 are a genuine cross-data mismatch consistent with the
  operator-supplied odd-case catalogue (water removed since the PM4 bake).
- **Queued follow-up:** MPRL contact heights vs `MCVT`.
  Operator idea recorded: overlay WL\* from donor maps to regenerate missing development-map water
  without copying files into the main map folder.
