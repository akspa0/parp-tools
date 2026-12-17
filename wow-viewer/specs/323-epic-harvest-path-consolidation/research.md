# Phase 0 Research — Epic 323 Harvest Path Consolidation

**Date**: 2026-12-17
**Input**: [spec.md](spec.md), [audit report](../../docs/audits/data-harvesting-baseline-2026-12-17.md)

## R1 — The five harvest paths

| Path | Command | Output | Consumer | Status |
|---|---|---|---|---|
| NPZ per tile | `harvest harvest-map-mpq` / `harvest-map` / `harvest-tile` | `<map>_<x>_<y>_harvest.npz` | v50/v60 models | legacy |
| Binary stream | `harvest harvest-stream` | binary stream | v50/v60 models | legacy |
| D316 frames | `inspect donor-archive-export` | `.d316` | `v316_dataset.py build` → zarr | **the single path** |
| PAINT1 | `inspect adt native-paint-dump` | `*_paint.bin` | v319 paint-region matcher | native paint (Epic 321) |
| Chunk/alpha/mcvt/mccv dumps | `inspect adt chunk-dump` / `alpha-dump` / `mcvt-dump` / `mccv-dump` | `*_chunkdump.bin` / `*_alpha.bin` / … | v317/v318/v319 | diagnostics |

**Decision**: the D316 → zarr path is the single harvest path. The PAINT1 and chunk/alpha/mcvt/mccv
dumps are *diagnostic* dumps (not harvest paths); they stay. The legacy NPZ/stream paths are
deprecated.

## R2 — The legacy consumers' signal needs

The v50/v60 models read the NPZ/stream paths. Their signal needs are mapped to the zarr archive
(or a named gap):

| Signal | zarr kind | Status |
|---|---|---|
| height | `mcvt` / `height_257` | present |
| normals | `mcnr` / `normal_xyz` | present |
| alpha | `alpha_256` | present (16×16) |
| layers | `mcly_layer_mask` / `mcly_texture_ids` | present |
| minimap | `minimap_rgb` | present (0.5.3) |
| objects | `mddf` / `modf` | **gap** (reads 0) |
| liquid | `liquid_*` | present |
| WDL | `wdl_outer_17` / `wdl_inner_16` | present |

**Decision**: the `mddf`/`modf` gap is named; the legacy paths are not removed until the gap is
closed or the consumers are migrated.

## R3 — The duplicated contracts

| Python | C# | Contract |
|---|---|---|
| `plainfile.py` (`PlainZarrArray`) | `DonorZarrArray` | the zarr v3 layout |
| `contracts.py` (address grammar) | `DonorArchiveAddress` | the address grammar |

**Decision**: document the zarr v3 layout and the address grammar as the C#/Python contract; the
two implementations reference it.

## R4 — The viewer

No viewer change. The harvest path writes only under `wow-viewer/output/`.
