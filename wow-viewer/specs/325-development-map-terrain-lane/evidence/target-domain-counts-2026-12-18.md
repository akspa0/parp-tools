# Target-Domain Counts Receipt (Spec 325 T004/T005)

Measured 2026-12-26 (receipt filename retains the Spec 325 task date). Read-only enumeration of the loose `original_development` files; no datastore, no MPQ, no ADT written.

Command: `cd wow-viewer/data-harvester && uv run python scripts/v325_development_minimap_ceiling.py --counts-only` — exit 0.

```json
{
  "counts": {
    "root_adts": 352,
    "with_minimap": 352,
    "with_alpha": 216,
    "with_objects": 165,
    "minimap_png_count": 2252,
    "non_flat": 273,
    "flat": 79,
    "load_failed": 0,
    "skipped": {"companion": 759, "invalid_stem": 0, "empty_adt": 114}
  }
}
```

| Criterion | Evidence | Result |
|---|---|---|
| US1 AC1 — 257×257 height + 256×256 RGB minimap, flat/non-flat reported | `summarize_enumeration` via `DevelopmentGroundTruthExtractor.extract_height_257`; `non_flat=273`, `flat=79`, `load_failed=0` | PASS |
| US1 AC2 — `_tex0` alpha present on a subset, absent tiles still usable | `with_alpha=216` of 352; `load_development_tile` tolerates `alpha_mask=None` | PASS |
| US1 AC3 — reads only development's own files, creates no datastore | `enumerate_development_tiles` reads `maps_dir` + `minimaps_dir` only; no zarr/v60 write | PASS |
| T003 focused tests | `uv run pytest tests/v60/test_development_tile_loader.py -q` → `2 passed`; `ruff check` clean | PASS |
