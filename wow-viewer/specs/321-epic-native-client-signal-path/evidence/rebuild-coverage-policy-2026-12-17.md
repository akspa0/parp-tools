# Rebuild coverage policy — donor replacement only for uncovered tiles (2026-12-17)

> **AMENDED 2026-12-18 — the "135 truly missing" count is wrong; the Museum corpus covers all 159
> rebuild-uncovered slots.** Recounting WDT MAIN against both the rebuild output **and**
> `WoWMuseum/335-dev` gives: 1,496 WDT tiles, 1,496 in the Museum (100%), 159 not in the rebuild,
> 159 with a Museum ADT, **0 with neither**. There are **no truly missing WDT-indexed tiles**; the
> donor-replacement lane is void. `development-alpha-donor-transfer` now also takes
> `--museum-root` and refuses `target-covered-by-museum`. See
> [`coverage-museum-correction-2026-12-18.md`](coverage-museum-correction-2026-12-18.md). The list
> below is retained as the superseded 2026-12-17 record.

**Operator decision (verbatim):** "Stop donor replacement for tiles the rebuild already covers;
only fill tiles the rebuild does not cover."

## Why

The T013 staging targeted development `62_2` on the premise that it was an evidenced missing whole
tile. That premise is true only for `test_data/original_development` (466 root ADTs; `62_2` has no
root ADT there). The Spec 317 rebuild output already has a `62_2` tile:

- `output/exports/development-rebuild/v317-lk-museum-smooth-merged/World/Maps/development/development_62_2.adt`
  exists (1,337 tiles merged, 0 failed; `62_2` has `mccvChunks=256`, `wdlAnchorMaeYd=0.83`,
  `wlSource="map:70"`).
- The same tile exists in all seven rebuild output directories (`v317-lk`, `v317-lk-museum`,
  `v317-lk-museum-2`, `v317-lk-museum-merged`, `v317-lk-museum-merged-2`, `v317-lk-museum-smooth`,
  `v317-lk-museum-smooth-2`, `v317-lk-museum-smooth-merged`).

The T013 staged tile was written only under `output/tmp/development-62_2-alpha-2026-12-17/`; it did
not overwrite `original_development` or the rebuild output (base hash unchanged). It is now a
diagnostic control only and must not be integrated.

## Coverage numbers (2026-12-17)

| Set | Count |
|---|---:|
| WDT-indexed slots (`development.wdt` MAIN, 64×64) | 1,496 |
| `original_development` root ADTs (includes 114 zero-byte withheld coordinates) | 466 |
| Spec 317 rebuild output tiles (`v317-lk-museum-smooth-merged`) | 1,337 |
| WDT-indexed slots not in the rebuild output | 159 |
| — of those, with an original root ADT (covered by the original map) | 24 |
| — of those, with neither an original root ADT nor a rebuild tile (truly missing) | 135 |

The 114 zero-byte coordinates are not WDT-indexed and are not in the rebuild output; they are
withheld placeholders, not donor targets.

## Guard added

`inspect development-alpha-donor-transfer` now requires `--rebuild-root <dir>` and refuses a target
that already exists in the rebuild output (`target-covered-by-rebuild`) or in the original base
(`target-covered-by-base`, when `--base-root` is passed). `--allow-covered` is the explicit
diagnostic-control override.

Verified on `62_2`:

- no `--rebuild-root` → error: `--rebuild-root is required; donor replacement is only allowed for
  tiles the rebuild does not cover (pass --allow-covered for a diagnostic control).`
- `--rebuild-root output/exports/development-rebuild/v317-lk-museum-smooth-merged` →
  `"Refused": "target-covered-by-rebuild"`, `Valid: false`, no file written.
- `--allow-covered` → control output SHA-256
  `ae4b5633c96d5fb130238898c1c38b367e4fab8b5598842784bf46fef8949886` (same as the T013 receipt).

## Truly missing WDT-indexed tiles (135)

`0_3, 0_62, 0_63, 1_3, 1_62, 13_46, 13_47, 14_47, 15_46, 15_47, 16_47, 17_47, 18_38, 18_39, 18_40,
18_47, 19_40, 19_41, 19_42, 19_43, 19_44, 19_49, 2_3, 20_36, 20_41, 21_41, 22_14, 22_39, 22_40,
22_41, 23_24, 23_39, 24_39, 25_27, 25_31, 25_39, 26_39, 27_33, 3_2, 3_4, 31_17, 31_34, 33_30,
33_33, 33_51, 33_52, 34_52, 35_17, 35_52, 36_17, 37_17, 37_36, 37_37, 38_37, 39_21, 39_22, 39_36,
39_48, 39_49, 41_29, 41_30, 42_27, 42_29, 42_30, 42_39, 42_48, 42_52, 43_27, 43_44, 43_52, 44_20,
44_30, 44_32, 44_52, 45_19, 45_20, 45_26, 45_27, 45_28, 45_29, 45_52, 46_23, 46_26, 46_32, 47_22,
47_26, 47_30, 48_26, 48_47, 48_52, 49_14, 49_26, 49_60, 50_16, 50_21, 50_22, 50_23, 50_24, 50_25,
50_26, 50_41, 51_61, 51_62, 51_63, 52_60, 52_61, 52_62, 53_60, 53_62, 54_60, 54_61, 54_62, 55_60,
55_61, 55_62, 56_60, 56_62, 57_60, 57_61, 57_62, 58_60, 58_61, 58_62, 59_60, 59_61, 59_62, 60_60,
60_61, 60_62, 61_60, 61_61, 61_62, 62_3, 62_62, 63_62`

## Next

Pick a target from the 135 truly missing tiles, qualify a donor (minimap + WDL + native paint), and
stage it with `--rebuild-root` so the guard proves the target is uncovered. T014 viewer acceptance
then uses that uncovered tile, not `62_2`.
