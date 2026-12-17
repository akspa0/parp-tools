# Epic 321 — Baseline (T001) — 2026-12-17

## Current state before the native client signal path

| Item | Value | Source |
|---|---|---|
| Native PAINT1 donor dump | 20 tiles (`donor-301-native-wide`, 3.0.1 Northrend) | Spec 319 A3 bounded run |
| Matcher donor-field source | zarr `alpha_256` (16×16 per chunk, upsampled 4× to 64×64) | `harvester/v319/paint_regions.py` `donor_region_field` |
| Matcher coarse index | 561,097 painted donor chunks (3.0.1 Northrend + 0.5.3 all maps) | Spec 319 A6 bounded run |
| Bounded matcher run | 466 dev tiles, 153 regions, 18 matched, 113 candidate rows | `specs/319-northrend-prealpha-remix/evidence/paint-region-bounded-2026-12-17.md` |
| Dump command | `inspect adt native-paint-dump --client <root> --map <name> --tiles <x_y,...> --output-dir <dir>` (requires `--tiles`) | `AdtNativePaintDumpSupport.cs` |

## Candidate donor maps (from `plan.md`)

| Build | Map | Tiles |
|---|---|---:|
| 3.0.1 | Northrend | 736 |
| 0.5.3 | all maps | 1,214 |
| 2.0.0 | all maps | 2,292 |
| **Total** | | **4,242** |

## Gap

- The matcher's fine verification reads the downsampled 16×16 `alpha_256` (upsampled to 64×64),
  not the native 64×64 MCAL. The contact sheet donor panel is blocky for that reason.
- The native PAINT1 dump exists for only 20 donor tiles (0.4% of 3.0.1 `alpha_256`; 0.5.3 not
  dumped).
- The dump command requires an explicit `--tiles` list; it cannot cover a whole map or a map list.

## Next bounded step

- T002/T003: widen the dump to a whole map / map list (keep `--tiles`), add the determinism test.
- T007–T010: add the native donor-field source to the matcher, the `donor_source` ledger/summary
  field, the contact-sheet label, and the native-vs-native test.
- T004/T005/T011: operator-owned whole-corpus dump runs and the native-vs-native re-run.
