# Amendment A4 (2026-12-27) — Operator Direction and Observations (Corrected)

**Correction:** the first version of this note turned the operator's observations into hard rules without asking. That was wrong. The two sections below are kept separate; nothing in "Observations" is a constraint unless the operator explicitly says so.

## Directives (what the operator asked for)

- `original_development` is the source.
- Regenerate the **missing tiles, including ghost tiles**, using PM4 `MPRR` + WDL.
- Paint **MCCV minimaps** on outputs that do not contain texturing info.
- Objects come from PM4 or existing data from real donor tiles.
- Train against **3.0.1 and 0.5.3**, not 3.3.5.
- Do **not** run donor pastes or model output on tiles where we already have perfect ADT data.
- Do **not** merge tiles or chunks that have no business being merged, and do **not** carry over texture data from chunks that do not match.

## Observations (not rules)

- Donor tiles sometimes line up 1:1 with a target tile, and sometimes only about 1/3rd of an ADT matches; the matching chunks are the ones that matter. This was an observation about how donor data aligns, **not** a fixed 1:1 / 1/3rd matching rule.
- The `dev-map-trestle-residual-t6` `build-map` output was rejected by the operator; its `GuidedTerrainFusionService` fusion stamped 52.91–55.01 yd corner spikes onto flat tiles (e.g. `42_29`, whose refined NPZ is −1.18…+0.54 yd with exact 0.0 WDL corners) and applied automatic donor surface/object transfer over existing tiles.

## Open

The exact regeneration procedure and donor-matching criteria are **not settled**. Ask the operator before turning any observation into a rule or writing an implementation plan.
