# T009 — Legacy Harvest Path Deprecation & Removal Condition (Epic 323)

**Date**: 2026-12-17
**Input**: [spec.md](../spec.md) FR-002, [harvest-inventory.md](harvest-inventory.md), [consumer-map.md](consumer-map.md)

## 1. Deprecated paths

The legacy `harvest` tool's NPZ and binary-stream paths are **deprecated** (not deleted):

| Command | Output | Replacement |
|---|---|---|
| `harvest harvest-tile` | `<tile>_harvest.npz` | `inspect donor-archive-export` → `v316_dataset.py build` → zarr |
| `harvest harvest-map` | `<map>_<x>_<y>_harvest.npz` | same |
| `harvest harvest-map-mpq` | `<map>_<x>_<y>_harvest.npz` | same |
| `harvest extract-unified` | `<tile>_harvest.npz` | same |
| `harvest harvest-stream` | `ARRY`/`ENDS` binary stream | same |

**Named replacement**: `inspect donor-archive-export` (C# `DonorArchiveExportSupport`) → D316 frames
→ `v316_dataset.py build` → zarr archive (`output/zarr/donor-archive/`).

## 2. Where the notice lives

- `wow-viewer/tools/harvest/WowViewer.Tool.Harvest/Program.cs`:
  - a stderr deprecation notice emitted at the start of each deprecated command
    (`WriteDeprecationNotice`), naming the replacement and the removal condition;
  - a `Deprecated:` section in `ShowUsage()` (the tool's `--help` text).
- `wow-viewer/docs/audits/data-harvesting-baseline-2026-12-17.md`: the consolidation result block
  and §4.2/§6.4/§8 record the deprecation.

The legacy paths keep working unchanged (deprecated, not deleted).

## 3. Removal condition

The legacy NPZ/stream paths may be removed only when **all** of the following hold:

1. **Signal coverage** — the zarr archive covers the same signals the legacy paths emit for the
   v50/v60 consumers. The named blocker is the **`mddf`/`modf` gap**: the zarr `mddf`/`modf` signals
   read 0 for all donors (T063 finding), so object placements and every object-derived signal
   (`object_mask`, `object_precise_mask`, `object_instance_mask`, `object_geometry_visible_*`) are
   not yet covered. The deferred kinds (`minimap_rgb_1024`, `shadow_mask`/`terrain_shadow_256`,
   `ground_intent_height_257`, `wdl_*_present`, `texture_png`) and the v50 256×256 liquid grid are
   also not covered.
2. **Consumer migration** — the v50/v60 consumers (`build_v50_store_from_npz.py`,
   `v50_build_dataset.py`, `v50_pipeline_runner.py`, `v60_build_dataset.py`, `v61_harvest.py`,
   `harvester/v50/build.py`, `harvester/raw_reader.py`, `v60/real_synthetic_pairs.py`,
   `v60/real_terrain_synthetic.py`, `v60/real_object_mask_model.py`) read the zarr archive (or a
   C# direct path) instead of the NPZ/stream paths.
3. **Verify** — `v316_dataset.py verify --archive <archive> --rev-id <rev>` passes on the covering
   revision (no failures; the verify path catches an incomplete or corrupt revision).
4. **Original tile detail preserved** — the original tile's chunks predate the 3.0.1 tile by about
   10 years (the 0.5.3 alpha chunks are the older source). The zarr `alpha_256` is a 16×16
   downsample and does not preserve that original detail; the native 64×64 MCAL/MCLY (PAINT1) and
   the original chunk bytes must be kept, not replaced by the downsampled zarr view.

Until then the legacy paths stay in place, deprecated, with the notice naming the replacement.

## 4. Not deprecated

- `inspect adt native-paint-dump` (PAINT1) — the native 64×64 MCAL/MCLY dump; the zarr `alpha_256`
  is 16×16 and does not replace it (Epic 321).
- `inspect adt chunk-dump` / `alpha-dump` / `mcvt-dump` / `mccv-dump` — diagnostic dumps.
- `harvest synthetic-minimap`, `capture-objects`, `discover-maps`, `extract-holes`,
  `extract-tilesets`, `split-minimap-image`, `relief-to-map`, `dump-dat`, `sun-diagnostic`,
  `control-corpus`, `inspect-minimap-blp`, `dump-texture-names`, `curate` — not harvest paths.
