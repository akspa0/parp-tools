# Quickstart — Epic 321 Native Client Signal Path

**Date**: 2026-12-17
**Input**: [spec.md](spec.md), [plan.md](plan.md)

The [qualified first historical candidate](evidence/paint1-restoration-review-2026-12-17.md#first-early-era-candidate)
is 0.5.3 Azeroth `29_52` → development `62_2`. The C# Alpha transfer still needs to preserve
native layers and paint. The earlier 3.0.1 command reproduces the engineering control.

## Build

```powershell
dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug
```

## Native paint dump (operator-owned MPQ read)

```powershell
# 3.0.1 Northrend (whole map)
dotnet run --project I:/parp/parp-tools/wow-viewer/tools/inspect/WowViewer.Tool.Inspect -- adt native-paint-dump --client <client-root-3.0.1> --map Northrend --output-dir I:/parp/parp-tools/wow-viewer/output/tmp/v319/donor-301-native-northrend

# 0.5.3 all maps (repeat per map)
dotnet run --project I:/parp/parp-tools/wow-viewer/tools/inspect/WowViewer.Tool.Inspect -- adt native-paint-dump --client <client-root-0.5.3> --map Azeroth --output-dir I:/parp/parp-tools/wow-viewer/output/tmp/v319/donor-053-native
```

## Historical matcher run

The saved run selected a one-tile Northrend revision. Use the [coverage audit](evidence/paint1-restoration-review-2026-12-17.md#what-paint1-can-establish)
when interpreting its recorded results.

```powershell
cd I:/parp/parp-tools/wow-viewer/data-harvester
uv run python scripts/v319_paint_region_match.py --dev-paint-dir ../output/tmp/v319/dev-native-paint --archive ../output/zarr/donor-archive --donor-paint-dir ../output/tmp/v319/donor-301-native-northrend --builds 3_0_1_8303 --maps Northrend --out ../output/tmp/v319/paint-region-ledger-native
```

## Contact sheet

```powershell
uv run python scripts/v319_paint_region_contact.py --ledger ../output/tmp/v319/paint-region-ledger-native/paint-region-ledger.parquet --dev-paint-dir ../output/tmp/v319/dev-native-paint --archive ../output/zarr/donor-archive --donor-paint-dir ../output/tmp/v319/donor-301-native-northrend --out ../output/tmp/v319/paint-region-contact-native.png --top 12
```

## Tests

```powershell
cd I:/parp/parp-tools/wow-viewer/data-harvester
uv run pytest tests/v319 -q
uv run ruff check src/harvester/v319 tests/v319 scripts/v319_paint_region_match.py scripts/v319_paint_region_contact.py
```

## Notes

- The client root is a runtime input; never hardcode a machine-local path.
- The dump is deterministic; two runs must be byte-identical.
- The viewer is unchanged.
