# Titi PM4.md upstream delta — recheck 2026-12-06 (second fetch of the day)

Required by root `AGENTS.md` (PM4 naming/semantics authority): at every new PM4 task, fetch the
current upstream text, diff against the local snapshot, and record any delta before relying on it.

## Check result

- Status: **fetched and diffed** (network available).
- Upstream: `https://raw.githubusercontent.com/T1ti/wowdecomp/t1ti_main/docs/PM4.md`
- Fetched copy: `wow-viewer/output/tmp/PM4-upstream-2026-12-06-recheck.md` (101,885 bytes)
- Earlier fetch today: `wow-viewer/output/tmp/PM4-upstream-2026-12-06.md` (90,442 bytes)
- Local snapshot: `.secrets/from_Titi/PM4.md` (19,889 bytes)
- Local SHA-256: `8DB79BAB42A529A3B8E21EC89E9E720E31C5BC0DAC3D545A1EBACF6D8C98D74D`
- Recheck upstream SHA-256: `AC040BEFB671A2549FBC3447F86AF2B31B9C813867F88BF02AED43AEBF5E16EE`
- Earlier fetch upstream SHA-256: `B20FAF041F02E1DC34E74D91F09DA6158E16D9C66DABE7B41ECFE518251BAE68`
- `git diff --no-index --stat` (earlier fetch vs recheck): 1 file changed, 175 insertions(+), 61 deletions(-)
- Delta vs the earlier fetch: **PRESENT**. The upstream text moved again within the day; the recheck
  copy is authoritative for this task. Full diff saved at
  `wow-viewer/output/tmp/PM4-upstream-delta-2026-12-06-recheck.diff`.

## Delta summary (relevant to the M2-terrain-footprint probe)

The changes since the earlier fetch are almost all in the M2/WMO floor generation sections
(MSUR deque order, float32 stored coordinates, the 0.2 mm convexity limit, the least-squares-plane
cutter, clip-before-merge, welding). The terrain classification section relevant to this probe is
**unchanged in substance** and now reads:

- `0x03` walkable ground: every cell has normal z ≥ 0.6 on all ADT triangles crossing its interior
  (2,435,686/2,435,686).
- `0x11` ground covered by an object: the cover rule below (2026-12-06), IoU 0.975 on 32_23, 0.974 on
  20_38. WMOs taken from the WMO collision triangles, not from the PM4 polygons. Working.
- `0x19` liquid under an object floor (0x08 + 0x10, as 0x11 is ground under one): 86–100% under MSUR
  polygons; M2 collision in only 16%. Working.
- `0x29` liquid with an object in it: 93–98% of these cells have M2 collision below or across the
  water surface, against 13–25% of 0x09 cells. Working.
- **Object cover, bit 0x10** (`pm4gen.object_cover`, working 2026-12-06): a cell is covered when, for
  some placed object (its collision triangles, M2 or WMO): (1) **band** — a triangle crosses the
  cell's column box, the full cell square from the ground height at the cell centre to 2 yd above it
  (triangle–box overlap by separating axes); or (2) **inside** — the ground point at the cell centre
  is inside the object (odd number of triangles over the centre above the ground, first one up-facing).
  ADT terrain holes are always covered (3,328/3,328 on 60_1, 46_52, 22_18).
- Note: cells whose type has bit 0x10 are 0x11 and 0x19; **0x29 has no 0x10 bit** (it is liquid +
  cover, but the type byte does not carry 0x10).

## Consequence for this probe

The upstream cover rule confirms the operator's premise at the semantic level: object-covered cells
(0x11/0x19/0x29) are defined by placed-object collision geometry (M2 or WMO) over the terrain. This
probe tests the spatial consequence — that the covered-cell mask aligns with the footprints of the
placements recorded in the companion `_obj0.adt` — which is a different, measurable claim. The
upstream numbers (IoU 0.975 on 32_23) are for the generator's own collision-based rule, not for a
footprint projection from the ADT placements; the probe's recall/precision numbers are therefore not
expected to equal the upstream IoU.

No existing evidence receipt was modified; this file is a new check record.
