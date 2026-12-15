# Handoff — Spec 317: Museum A/B analysis + micro-lattice guide (fresh chat)

**Date**: 2026-12-15
**From**: Spec 317 implementation session (commits `47344bbf`, `bdca1173`, `b51839bb`, `2a273dbe`)
**For**: the next chat — operator asked for a Museum A/B analysis and a "micro-lattice" guide so the
rebuilt terrain stops looking like patchwork, **without any more depth-image GPU runs**.

## Where things stand

- Spec 317 US1–US3 + polish are implemented and committed; T042 (viewer verdict) is operator-owned.
- The whole-corpus rebuild is done on the real `test_data/original_development` base with the
  corrected minimap orientation: **1,337 tiles (264 preserved + 1,073 rebuilt)**, all valid monolithic
  LK v18 ADTs, `adt validate 1337/1337`, two-run determinism 1,337/1,337, all 10 evaluate checks pass.
- Receipt: `wow-viewer/specs/317-development-map-rebuild/evidence/us2-real-pipeline-2026-12-14.md`.

## Artifacts on disk (all real data, no synthetic inputs)

| Artifact | Path |
|---|---|
| Rebuilt map (viewer-ready) | `wow-viewer/output/exports/development-rebuild/v317-lk/World/Maps/development/` (1,337 ADTs + `development.wdt` + `development.wdl`) |
| Rebuild manifest | `wow-viewer/output/exports/development-rebuild/v317-lk/manifest.parquet` |
| Height fields (257×257 NPZ) | `wow-viewer/output/tmp/v317-real/height-fixed/height/<x>_<y>.npz` (1,444) + `height-index.parquet` |
| **Depth cache (no GPU needed)** | `wow-viewer/output/tmp/v317-real/height-fixed/depth-cache/*.npy` (1,444, keyed by minimap bytes + ckpt + resolution + workflow) |
| Minimaps (correct orientation) | `wow-viewer/output/tmp/v317-real/minimaps-fixed/development_<x>_<y>.png` (2,132) |
| Region plan | `wow-viewer/output/tmp/v317-real/regions-fixed/` (`assignments.parquet`, `patches.parquet`, `region-plan.json`) |
| Curation / detail / pairing | `output/tmp/v317-real/curation-fixed/`, `detail-fixed/`, `pairing-fixed/` |
| Tile inventory (ADT span + WDL anchors) | `wow-viewer/output/tmp/v317-real/tile-inventory-all.json` |
| Museum ADTs (the A/B reference) | `wow-viewer/test_data/WoWMuseum/335-dev/World/Maps/development/` |
| Real base ADTs (split family) | `wow-viewer/test_data/original_development/World/Maps/development/` |
| Atlases (colour / height / minimap) | `wow-viewer/output/exports/atlas/v317-lk/` |

## What the operator asked for next

1. **A/B the rebuilt tiles against the Museum ADTs** on the same tile (Museum has ~1,821 tiles; the
   rebuilt set is 1,337). Metrics that matter: height MAE/RMS, neighbour seam continuity (edge delta
   between adjacent tiles), roughness/curvature statistics vs Museum ("blizz-like" vs patchwork),
   per-chunk detail-class agreement, and how much of the map is still regenerated where Museum
   already has terrain.
2. **Use the Museum ADTs as a guide / micro-lattice** to smooth the result: e.g. Museum as the
   low-frequency prior with the minimap-derived detail kept, or a constrained blend, so the output
   stops looking like per-tile plates.
3. **Filter the tooling better**: decide which tiles should be regenerated at all vs kept from
   Museum, and why the current output is patchwork.
4. **Multi-chunk donor pastes**: the operator notes there are "no pastes of multi-chunk data" —
   currently 6 donor patches / 64,988 donor chunks out of 342,272 assignments. Investigate why the
   patch discovery yields so few multi-chunk patches and whether Museum tiles should be the donor
   source for them.

## Hard constraints

- **No more depth-image GPU runs.** The depth cache above covers every minimap; `estimate` now
  writes/reads `<out>/depth-cache` (`ComfyClient(cache_dir=...)`), so re-running the height stage is
  free. Do not re-run `estimate --stage wdl|height` against a fresh out dir.
- Data operations are C# (`WowViewer.Tool.Inspect` / `WowViewer.Core.IO`); Python only for ML under
  `data-harvester/`. Do not parse ADTs in Python.
- Operator owns viewer proof, GPU jobs, harvests and release pushes.
- Spec Kit first for any new design: `spec.md` → `plan.md` → `tasks.md`; record amendments dated.

## Useful commands

```powershell
# validate the rebuilt map
dotnet exec wow-viewer\tools\inspect\WowViewer.Tool.Inspect\bin\Debug\net10.0\WowViewer.Tool.Inspect.dll `
  adt validate --input wow-viewer\output\exports\development-rebuild\v317-lk\World\Maps\development

# render one tile (height hillshade / minimap)
dotnet exec wow-viewer\tools\inspect\WowViewer.Tool.Inspect\bin\Debug\net10.0\WowViewer.Tool.Inspect.dll `
  adt render --input <tile>.adt --output <png> --mode height

# whole-map atlases
dotnet exec wow-viewer\tools\inspect\WowViewer.Tool.Inspect\bin\Debug\net10.0\WowViewer.Tool.Inspect.dll `
  development-atlas --input <adt-dir> --mode colour|height --cell-size 64 --grid 64 --out <png>
```

## Open items from this session

- T042: operator viewer verdict on `output/exports/development-rebuild/v317-lk`.
- WDL MAE 33.41 yd mean / 350.10 yd max (SC-003 threshold is 8 yd) — a real measurement, not a pass.
- 52 stage failures (7 WDL + 45 height) and 107 curation rejections are named, not silent.
- 30 minimap tiles resolved only through the swapped-name fallback (warned on stderr).
- US4 (T034–T037 brush library + visual minimap model) deferred.
