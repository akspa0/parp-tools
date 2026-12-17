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

One PAINT1 file per tile named `<map>_<x>_<y>_paint.bin`. Each layer stores decoded 64×64
samples and the metadata the era reader exposes. For Alpha dumps the reader can supply a
16×16 field expanded to 64×64 when the native plane is unavailable. The layer flags, offsets,
and effect fields are zero in the current Alpha dump.

## Obligations

- Deterministic: two runs produce byte-identical files.
- A missing ADT is a named skip (reported in the summary), not a silent hole.
- The dump handles both the alpha-era and the LK-era ADT layouts.
- The dump reads through `IArchiveCatalog` (Epic 320).

## Matcher contract

- Resolve PAINT1 by build, map and tile. The existing filenames need a build-specific parent
  or a manifest that attributes every file before a search mixes builds.
- Carry the exact coarse revision ID, catalog presence, and actual fine input resolution into
  the ledger and contact sheet. An upsampled Alpha fallback and Zarr `alpha_256` are coarse
  evidence. Some catalog-present zero fields use sparse storage.
- Use PAINT1 to compare paint shape on an exact footprint. For LK restoration the writer
  obtains original paint from the donor ADT. For Alpha restoration the writer reads the
  native masks through the Alpha WDT reader and encodes them with consistent new layer
  offsets and flags.

[Coverage and conversion audit](../evidence/paint1-restoration-review-2026-12-17.md)
