# Epic 321 T006 — PAINT1 dump parse + catalog count verification

**Script:** [`v319_native_paint_verify.py`](../../../data-harvester/scripts/v319_native_paint_verify.py)

Every `*_paint.bin` in a dump directory must parse strictly with `load_native_paint`, its
header tile coordinates must match the file stem, and the per-map tile count must equal
the catalog's `alpha_256` tile count for the same build/map. The verifier counts **all**
catalog `alpha_256` rows (present and recorded-absent): the dump enumerates every
WDT-occupied tile, while the catalog records which ones had alpha available.

## Commands

```powershell
cd wow-viewer/data-harvester
uv run python scripts/v319_native_paint_verify.py --paint-dir ../output/tmp/v319/donor-301-native-northrend --archive ../output/zarr/donor-archive --build-id 3_0_1_8303 --maps Northrend --out ../output/tmp/v319/dump-verify-301.json
uv run python scripts/v319_native_paint_verify.py --paint-dir ../output/tmp/v319/donor-053-native --archive ../output/zarr/donor-archive --build-id 0_5_3_3368 --out ../output/tmp/v319/dump-verify-053.json
```

## Result (2026-12-17, both exit 0, `ok: true`)

| Build | Files | Parsed | Parse errors | Mismatched maps |
|---|---:|---:|---:|---:|
| `3_0_1_8303` (Northrend) | 736 | 736 | 0 | 0 |
| `0_5_3_3368` (all maps) | 1,872 | 1,872 | 0 | 0 |

Per-map counts for 0.5.3: Azeroth 685, Kalimdor 951, Kalidar 56, PVPZone02 64,
DeadminesInstance 36, Shadowfang 25, PVPZone01 25, RazorfenDowns 24,
RazorfenKraulInstance 6 — all `missing: 0`, `extra: 0`.

## Note

The catalog has 1,214 present + 658 recorded-absent (`not_available_for_tile`) `alpha_256`
rows for 0.5.3 = 1,872 total, matching the dump exactly. The first verifier pass compared
only present rows and reported 658 "extras"; that was a verifier bug, fixed by counting
all catalog rows. No dump data changed.

No runtime/visual proof claimed.
