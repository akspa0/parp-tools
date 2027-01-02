# Titi Upstream Delta — 2027-01-01

Synced from `T1ti/wowdecomp` branch `t1ti_main`:
- `docs/PM4.md` → `.secrets/from_Titi/PM4.md` and [`PM4-upstream-2027-01-01.md`](PM4-upstream-2027-01-01.md)
- `docs/PM4-odd-cases.md` → `.secrets/from_Titi/PM4-odd-cases.md` and [`PM4-odd-cases-upstream-2027-01-01.md`](PM4-odd-cases-upstream-2027-01-01.md)
- `docs/MakePathing.md` unchanged from 2026-12-31 PM.

Previous sync: [`titi-upstream-delta-2026-12-31b.md`](titi-upstream-delta-2026-12-31b.md).

## 1. Snapshot Hashes & Sizes

| File | Previous (2026-12-31 PM) | New (2027-01-01) | Delta |
|---|---|---|---|
| `PM4.md` | 243,112 B (`2BBBBE36…54C237`) | **249,186 B** (`8A18B4E4…E1B2D4`) | +6,074 B, +51/−12 lines |
| `PM4-odd-cases.md` | 30,465 B (`38749F1F…A64EC`) | **25,887 B** (`FCF9C029…3BED4`) | −4,578 B, +110/−167 lines (regrouping + explanations) |
| `MakePathing.md` | 16,213 B (`071630BC…3701F`) | 16,213 B (unchanged) | 0 |

Diffs: [`PM4-delta-2027-01-01.diff`](PM4-delta-2027-01-01.diff), [`PM4-odd-cases-delta-2027-01-01.diff`](PM4-odd-cases-delta-2027-01-01.diff).

## 2. New Verified Mechanics in `PM4.md`

1. **`PATHCELL_FLAGS` — MPRR leaf types are bit flags (2027-01-01, verified on 616 files).** This is the Discord screenshot's table, now authoritative upstream:
   - `0x01` every cell (0 tells an inner node), `0x02` walkable, `0x04` steep, `0x08` deep liquid (then neither 0x02 nor 0x04, whatever the slope), `0x10` closed (under a WMO, in a hole or impassable chunk, or under an M2 on dry ground), `0x20` with `0x08` alone: an object in the water, the cell still open; an M2 in every file.
   - `0x20` is the open counterpart of `0x10`: closed cells are excluded from the contact search, obstructed ones are not. `0x10` is **not** "a WMO" (283,157/283,174 dry M2-covered cells are `0x11`; 221,594/221,595 WMO-covered are `0x11`).
   - Holes under deep liquid are `0x19`, not `0x29` (all 226 cells on `17_51` and `22_18`, no WMO); impassable chunk under deep liquid → `0x19` (inferred).
   - `PATHSURFACE_FLAGS` (MSUR class bits) are a **different** bit set: indoor floors are walkable without `0x02`.
2. **`SMPathRef` — 8-byte surface reference (2027-01-01, inferred naming, verified layout).** MSLK `0x0C..0x13` and MPRL `0x00..0x07` are the same eight bytes: `u32` tile `0xFFFF0000 | y << 8 | x`, `u30` MSUR index + `u2` type `2` (surface). MSLK `0x10` is `u30` target MSUR index + `u2` `2` (all 1,273,335 links); MPRL `0x14` is `i30` edge (`−1` inside) + `u2` `0` (all 178,588 contacts). In a PD4 the tile is `0xFFFFFFFF` (25,668 links).
3. **Link flags are bits (2027-01-01).** `0x01`, `0x02`, `0x04` mutually exclusive; `0x08` only with `0x02` or `0x04`; `0x10` with any — and `0x10` occurs on all 9,458 intra-tile links with both ends in MDSF, none of the other 1,248,104.
4. **PD4 chunk layout (2027-01-01).** `MVER MCRC MSHD MSPV MSPI MSCN MSLK MSVT MSVI MSUR` (both files): no ground, contacts or buildings; MSUR flags `0x00` and `0x02` only, heights `0`; `0x10` and the height are put in when a tile places the model. `MVER` is `0x3010` in a PM4 and `0x30` in a PD4 (`0x30` is the high byte of the first).
5. **"No byte is left without an explanation" (2027-01-01; 502 PM4s + 2 PD4s).** Every chunk size is a multiple of its entry size, nothing stands after the last chunk, all counts agree, no unused MSVT/MSPV vertices. Single-value unknowns: MSHD last 20 bytes, MSUR `0x03`, MSLK `0x02`, leaf `0x06`, ref type `2`, MCRC `0`.
6. **`MOGP 0x8000` most likely "counts as outdoors" (inferred, 2027-01-01).** Client does not read it; `WMOAreaTable.dbc` `FORCE_OUTDOORS (0x4)` on 201/221 indoor groups with it vs 345/5651 without; column is 0 before 3.0.
7. **Under terrain water no floor has MSUR `0x04` (2027-01-01).** 1,013 M2 floors on 29 tiles and 12,556 WMO floors lie >1.5 yd under terrain water yet lack `0x04`; the bit is strictly for floors under **WMO** liquid.
8. **Classic view description** added to the viewer section (Blizzard WoWEdit "Data 1.9.0" Scholomance picture: opaque gray floors, white edges, dark blue under liquid, white portals, red step-up, cyan link point).

`PM4-odd-cases.md` regroups the same odd cases with explanations (`0x19` = liquid under an object floor, `0x29` = M2 collision in water / bit `0x20`, `0x05` extra steep now "none", MSUR `0x04` violet floors under WMO liquid, sloped liquid waterfalls). No new numeric evidence.

## 3. Discord Screenshot Reconciliation

The screenshot (Titi, "cells are bit flags"; `0x01` every cell, `0x02` walkable, `0x04` steep, `0x08` deep liquid, `0x10` closed, `0x20` M2 under deep liquid; "0x20 is water with an obstacle in it, where the cell stays open. 0x10 is the closed version") is **already incorporated** in the 2027-01-01 upstream `PM4.md` §`cell-flags` with full counts and the `0x10`/`0x20` distinction. No new fact beyond the upstream doc; the actionable work is aligning our decoder, master builder, viewer labels/colors and docs with the bit-flag semantics and the other new mechanics above.
