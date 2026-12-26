# Baseline — Development-Map Terrain Lane (Spec 325 T001)

Measured 2026-12-26 on the authentic loose corpus (read-only, no datastore):

- Maps: `wow-viewer/test_data/original_development/World/Maps/development`
- Minimap PNGs: `wow-viewer/test_data/original_development/World/Textures/Minimap`

| Item | Count | Note |
|---|---:|---|
| `development_<x>_<y>.adt` files matching `^development_\d+_\d+\.adt$` | 466 | 114 are 0 bytes and skipped as `empty_adt` |
| Non-empty root ADTs | 352 | all 352 have a matching minimap PNG |
| `_tex0.adt` companions (whole directory) | 333 | 216 belong to the 352 paired root ADTs |
| `_obj0.adt` companions (whole directory) | 426 | 165 belong to the 352 paired root ADTs |
| `development_*.png` minimaps (loose directory) | 2,252 | 2,132 were extracted from the 3.3.5 client MPQ on 2026-12-18 |
| Non-flat paired tiles (`height.std() >= 1e-3`) | 273 | 79 flat, 0 load failures |
| Skipped as `_tex0`/`_obj0` companion | 759 | 333 + 426 |
| Skipped as `invalid_stem` | 0 | — |

Command: `cd wow-viewer/data-harvester && uv run python scripts/v325_development_minimap_ceiling.py --counts-only` (exit 0).

The 352 paired root ADTs match the Spec 325 / plan.md denominator exactly. The loose minimap directory has 2,252 PNGs (120 more than the 2,132 client-MPQ extraction recorded in the spec); the measurement uses only the 352 minimaps paired with non-empty root ADTs.
