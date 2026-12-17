# Contract: Native Paint Dump (Epic 321)

**Producer**: `inspect adt native-paint-dump` (C# `AdtNativePaintDumpSupport`).
**Consumer**: `harvester/v319/paint_regions.py` (the matcher), `v319_paint_region_contact.py`.

## Command

```text
inspect adt native-paint-dump --client <client-root> --map <name> [--tiles <x_y,...>] --output-dir <out-dir>
```

- `--client` is a runtime input (never hardcoded).
- `--map` is the donor map name.
- `--tiles` is optional; empty = the whole map.
- `--output-dir` is under `wow-viewer/output/`.

## Output

One `PAINT1` file per tile: `<map>_<x>_<y>_paint.bin`.

## Obligations

- Deterministic: two runs produce byte-identical files.
- A missing ADT is a named skip (reported in the summary), not a silent hole.
- The dump handles both the alpha-era and the LK-era ADT layouts.
- The dump reads through `IArchiveCatalog` (Epic 320).

## Matcher contract

- The matcher's fine verification uses the native 64×64 donor paint when a PAINT1 dump exists for
  the donor tile; otherwise it falls back to the zarr `alpha_256` (upsampled) with
  `donor_source = "alpha_256"`.
- The contact sheet labels the donor source.
