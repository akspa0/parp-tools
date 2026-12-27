# Titi PM4.md Upstream Check — 2026-12-27 (third check, absent-tile/LOS question)

Binding check per root `AGENTS.md` at the start of this PM4 task: fetched
`https://raw.githubusercontent.com/T1ti/wowdecomp/t1ti_main/docs/PM4.md` (HTTP 200, 165,397 bytes,
SHA-256 `620D8E178C14C6BD7F1820A2AF31859245B6A2D110447DD0CB1455FF430D4C65`) and diffed against
`.secrets/from_Titi/PM4.md` (123,673 bytes, SHA-256 `AE597285EC98E0D2679D682B71D2051EC55FE71FA284DA776935E57B53DDA7B2`)
and the saved upstream snapshot `PM4-upstream-2026-12-27.md` (165,402 bytes, SHA-256
`70599D468D51C28AD877B0A7D6B053853E382243727C9F5E21BCA547C8FF7D53`).

| Comparison | Result |
|---|---|
| Upstream vs saved 2026-12-27 upstream snapshot | **No semantic delta**: normalized text (BOM stripped, CRLF→LF, trailing whitespace trimmed) is byte-identical at 164,146 chars; raw 513-line `Compare-Object` difference is BOM + line endings only |
| Upstream vs `.secrets/from_Titi/PM4.md` | Same +469/−329 delta already recorded in `titi-upstream-delta-2026-12-27.md` |

Upstream SHA-256 unchanged from `titi-upstream-check-2026-12-27b.md`. No new delta to record.

## What this check settles for `pm4-pd4-draft.md` §"Relevance to generating new PM4 files and Line-Of-Sight"

- **Five fully documented tiles:** `32_23`, `29_18`, `29_19`, `46_52`, `60_1` (upstream lines 121, 255, 884–891).
- **Titi's generator inputs (line 881):** `pm4gen.py` rebuilds a tile from the ADT, WMOs and M2s, "with the floors of the neighbour tiles for the links over the border". It does **not** consume our recovered absent-tile `MSLK → MSPI → MSPV` portal quads, `MPRL` contacts or `MSUR` anchors as an optimization. Step 7 (line 233) confirms each tile was baked on its own, so cross-tile links dangle (131 of ~2,850).
- **The comparison the draft said was required has already been run by Titi** (`pm4diff.py X_Y FILE`, lines 235–255, 884–889): all links of a tile's floors right on the five tiles, none too many; `46_52` directed links lost/too many 0/0 collinear and 0/0 gap with all rules together; whole files match every chunk but MSHD on `32_23`, every chunk but MPRL/MPRR on `29_18`/`29_19`/`46_52` (missing root ADT), every chunk but MPRR (16 cells) on `60_1`. Remaining misses: 15 collinear + 33 gap links lost on the five tiles, 4 polygons absent; corpus-wide 32 links the file lacks and 48 lost (lines 251, 962).
- **WoWEdit source-level identity remains open:** PM4.md is the reference for WoWEdit's Pathing view (`WowEdit/Source/App/WowEditPathing.{h,cpp}`) and for `pm4gen.py` (line 4), and the *client* uses the same `NTempest::Intersect(ray, triangle, tolerance)` test (line 226). It does not state that WoWEdit's own LOS pre-computation calls `pm4gen.link_floors` step 5; confirming that requires WoWEdit source or binary, which is not in this repository.
