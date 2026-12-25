# Titi Upstream PM4.md Delta — 2026-12-24

- **Upstream:** `https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md`
- **Upstream HEAD checked:** `cb7504b2` (`2026-12-24T00:32:02Z`)
- **Local snapshot updated:** `.secrets/from_Titi/PM4.md` (`330` lines / `19,889 B` → `1,131` lines / `123,673 B`)

## Key Upstream Commits (2026-12-23 – 2026-12-24)
- `cb7504b2` — Gap links: ground contacts' 30° rule does not carry over; narrow portals have no sharp limit (140 tiles: 21,783 right, 3,940 extra pairs).
- `6ebcc2cd` — MPRL redundant ground contacts: edge contact over another floor goes when that floor has a contact within 30° of its XY direction from leaf center (45 tiles dry edges: `17,998 → 24,549 / 25,979`).
- `bbccfc1d` — MPRL ground contacts bit-for-bit: nearest cell in 3D, last edge whose foot is inside (`0.05 yd`), plane within `1.5 yd` height and `2.0 yd` along `s1`, later floor wins on equal ways (`interior 222 → 16 too many`).
- `36eca90c` — No upper limit on polygon corners in merge (`179,696 → 179,823 / 185,312`); model's own cut ran in one of three float32 arithmetics.

## High-Impact Semantics Directly Applicable to MinimapLab / PM4 → WMO Matching
1. **`MSUR+0x1C` (float32) = bit-exact `MODF.position[1]` (WMO world height Z)** (`1,057 / 1,061` bit-exact; `0` for M2s; WMO liquid surface height on class bit `0x04`). This eliminates Z-translation ambiguity during PM4 → WMO matching: `v_pm4.Z - msur.Height` matches the WMO's local `MOVT.Z` directly.
2. **Walkable-only surface filter (`normal.z >= cos(53°) = 0.601815`):** PM4 `MSUR` contains **walkable** surfaces only (floors, roofs, ramps, stairs — never vertical walls, except under-liquid `0x04` floors). WMO geometry indexes for PM4 matching MUST filter to walkable faces (`nz >= 0.601815`) rather than all collidable walls!
3. **Exact `MSUR+0x00` class byte (`185,776 / 185,776` right):** `0x10` = WMO (`class 3` with `0x1C == 0` = M2 doodads with walkable triangles `>= 1.0 yd²`), `0x02` = exterior group (`MOGP 0x8`), `0x01` = `MOGP 0x8000`, `0x04` = under WMO liquid (`> 1.5 yd` deep).
4. **`MSLK` connection & portal rules:** `0x01` shared edge (10 mm pool), `0x02` collinear (`0.1 yd`), `0x04` gap (`0.3–1.3 yd`), `+0x08` 2/3 yd step, `+0x10` destructible building (`MDBH`/`MDOS`/`MDSF`). Connection point lives at `MSCN[len(MSUR) + connectionId]`; WMO ray test uses `0.01` barycentric slack while M2 has `0` slack.
5. **`MPRL` ground contacts (bit-for-bit):** interior contacts (`edge == -1`, `0x16 == 0x3FFF`) record exact terrain cell ground (`0..1 yd` above polygon); edge contacts record `max(polygon_plane_z, ground_cell_z)` within `1.5 yd` of ground, filtered by the 30° redundant-contact cone.
6. **`MSHD` (`[a, b, c]`):** exact `(s1, height, s0)` bounding box extent (`int(size) + 1`) of all `MODF + MDDF` placements on the tile (`534, 1, 534` when empty).
