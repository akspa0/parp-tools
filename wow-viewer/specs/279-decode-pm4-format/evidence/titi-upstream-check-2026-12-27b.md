# Titi PM4.md Upstream Check — 2026-12-27 (second check, same day)

Binding check per root `AGENTS.md` at the start of PM4 placement-math implementation: fetched
`https://raw.githubusercontent.com/T1ti/wowdecomp/t1ti_main/docs/PM4.md` (HTTP 200, 165,397 bytes,
SHA-256 `620D8E178C14C6BD7F1820A2AF31859245B6A2D110447DD0CB1455FF430D4C65`) and diffed against
both `.secrets/from_Titi/PM4.md` (123,673 bytes, SHA-256 `AE597285EC98E0D2679D682B71D2051EC55FE71FA284DA776935E57B53DDA7B2`)
and the saved upstream snapshot `PM4-upstream-2026-12-27.md` (1,271 lines) before relying on it.

| Comparison | Result |
|---|---|
| Upstream vs local snapshot | 455 differing lines (same +469/−329 delta already recorded in `titi-upstream-delta-2026-12-27.md`) |
| Upstream vs saved 2026-12-27 upstream snapshot | **No semantic delta**: 1 insertion / 2 deletions = UTF-8 BOM removed on line 1 and one trailing blank line removed at EOF |

The bit-exact placement rules recorded in `titi-upstream-delta-2026-12-27.md` §1–§6 remain current
and are the authority for wiring `Pm4TitiPlacementMath` into M2 matching.

**Recheck at start of Wayfinder T2 (2026-12-27):** upstream SHA-256 unchanged
(`620D8E178C14C6BD7F1820A2AF31859245B6A2D110447DD0CB1455FF430D4C65`, 165,397 bytes) — no delta.

**Recheck at start of viewer PM4 label/alias cleanup (2026-12-27):** upstream SHA-256 unchanged
(`620D8E178C14C6BD7F1820A2AF31859245B6A2D110447DD0CB1455FF430D4C65`, 165,397 bytes) — no delta.
