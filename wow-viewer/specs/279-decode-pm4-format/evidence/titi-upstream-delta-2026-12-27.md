# Titi PM4.md Upstream Delta — 2026-12-27

Binding check per root `AGENTS.md`: fetched `https://raw.githubusercontent.com/T1ti/wowdecomp/t1ti_main/docs/PM4.md` (HTTP 200, 164,147 bytes) and diffed against local snapshot `.secrets/from_Titi/PM4.md` (123,673 bytes) **before relying on it**.

| Item | Local snapshot | Upstream 2026-12-27 |
|---|---:|---:|
| Lines | 1,131 | 1,271 |
| Added lines | — | 469 |
| Removed lines | — | 329 |

Full upstream text saved at `wow-viewer/specs/279-decode-pm4-format/evidence/PM4-upstream-2026-12-27.md`.

## Notable new/updated facts relevant to our work

1. **Placement matrix bit-exact float32 addition order** (`models.placement_matrix`, `models.place`): `R = Rz(rot[1]) · Ry(rot[0]) · Rx(rot[2])` with angles × 0.017453292 in float32; stored `x,y,z = row·vertex + pos[2], pos[0], pos[1]`. Products added **(y+z)+x for WMO vertices and M2 triangle corner 0, (x+y)+z for M2 corners 1 and 2** — 48,999/48,999 corners of 3,909 tilted M2 placements in all three coordinates; 22,849/22,889 uncut WMO vertices.
2. **Cataclysm `_obj0` scale bake**: `floor(round(s · 9/16) · 16/9)`; `bake_scale` adds 1 back when stored+1 is a two-decimal scale (41 placements on 29_18, 15 on 29_19, 227 on 32_23).
3. **MSCN polygon normal/point computation**: merged polygons use two distinct float32 summation orders (`w` with `(z²+y²)+x²` for normal, `v` with `(x²+z²)+y²` for point); `MIN_CROSS = 0.001` excludes sliver triangles from the normal but not the point. Bit-exact on 1,229/1,229 (32_23), 3,834/3,835 (29_18), 538/538 (29_19), 4,770/4,770 (46_52).
4. **WMO liquid floor faces (bit 0x02)**: up-facing WMO face under its own group's MLIQ by > 1.5 yd is cut at the surface; `0x1C` = `f32(MODF height + MLIQ vertex height)` bit-for-bit (1,057/1,061 against MODF rows, other 4 are bit 0x04). 736/738 polygons on 49_51, 2,822/2,837 on 49_28, 5,010/5,037 on 16_37.
5. **Walkable threshold**: normal z ≥ cos 53° = 0.601815; no polygon smaller than 0.01 yd²; joined polygons have no corner with |a×b|² < 0.001.
6. **MPRR grid frame**: 512×512 cells/tile, 1.0417 yd (4 per ADT outer-vertex spacing); cell x along file x (world −Y), cell y along world −X; cell (0,0) is the tile corner of largest world X and Y.

## Relevance to the no-WDL / ghost-tile problem

The bit-exact placement and MSCN polygon rules mean PM4-derived **object Z and walkable-surface Z** can be reconstructed to float32 precision for tiles with no ADT/WDL. This strengthens the PM4 Z-anchor tier (measured `BoundsMinZ` vs terrain mean Z r = +0.6334 on 25 paired tiles) and may expose additional walkable-surface Z samples from MSCN polygons for ghost tiles. No code changes in this delta check.
