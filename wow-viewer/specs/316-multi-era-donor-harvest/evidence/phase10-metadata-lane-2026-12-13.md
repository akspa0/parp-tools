# Spec 316 T047 — DBC-resolved metadata lane (receipt)

**Date:** 2026-12-13 · **Branch:** `313-zarr-donor-datastore` · **Task:** T047 (Phase 10)
**Scope:** handoff §3 ("replace the crosswalk dependency with the on-the-fly DBC
cross-reference") and §5 item 3. Python-only; no C# change, no client read, no
operator run.

## 1. What landed

The archive now resolves area/map names from its own DBC lane and builds the
cross-era AreaID mapping as a **derived, labelled** table instead of depending on
the 2012-era `area_crosswalk.csv`.

| Artifact | Path | Content |
|---|---|---|
| Name tables | `metadata/<build_id>/area_names.parquet` | `area_id`, `name`, `parent_id`, `map_id` (AreaTable ContinentID), DBC digest, resolver |
| Name tables | `metadata/<build_id>/map_names.parquet` | `map_id`, `name` (directory), `instance_type`, DBC digest, resolver |
| Crosswalk | `derived/area_crosswalk/<src>__<dst>.parquet` | one row per source area with `dst_area_id`, `match_kind`, `confidence`, `candidate_count`, `derivation="derived:area-crosswalk"` |
| Crosswalk summary | `derived/area_crosswalk/<src>__<dst>.summary.json` | matched / unmatched / ambiguous counts and the match-kind histogram |
| Tile resolution | `area-resolve` output | per-chunk `area_id` → `area_name` / `parent_id` / `map_id` from `area_id_16` (catalog fallback) |

Matching order is exact name → normalized name (case/punctuation insensitive).
When several destination rows share a name, the row whose **parent name** matches
the source parent wins and the kind is suffixed `_parent` (confidence 1.0).
Unmatched rows are recorded with `dst_area_id = -1` — never guessed.

## 2. Files changed

- [`data-harvester/src/harvester/v316/metadata.py`](../../../data-harvester/src/harvester/v316/metadata.py) — new module (`build_name_tables`, `load_name_tables`, `build_area_crosswalk`, `resolve_tile_areas`).
- [`data-harvester/src/harvester/v316/dbc.py`](../../../data-harvester/src/harvester/v316/dbc.py) — additive `map_id` column; AreaTable field 1 (ContinentID) is captured, every other table records `-1`.
- [`data-harvester/scripts/v316_dataset.py`](../../../data-harvester/scripts/v316_dataset.py) — new verbs `names`, `area-crosswalk`, `area-resolve`.
- [`data-harvester/tests/v316/test_metadata.py`](../../../data-harvester/tests/v316/test_metadata.py) — 6 tests.

## 3. Commands and exit status

| # | Command (cwd `wow-viewer/data-harvester`) | Exit | Output |
|---|---|---|---|
| 1 | `uv run pytest tests/v316/test_metadata.py -q` | 0 | `6 passed in 0.74s` |
| 2 | `uv run pytest tests/v316 -q` | 0 | `120 passed in 58.80s` |
| 3 | `uv run ruff check src/harvester/v316 tests/v316 scripts/v316_dataset.py` | 0 | `All checks passed!` |
| 4 | `uv run python scripts/v316_dataset.py names --archive ../output/tmp/v316-metadata-smoke/archive --build-id 0_5_3_3368` | 0 | `{"area_rows": 3, ..., "missing": ["Map"], "written": ["area_names"]}` |
| 5 | `uv run python scripts/v316_dataset.py names --archive ../output/tmp/v316-metadata-smoke/archive --build-id 3_0_1_8303` | 0 | `{"area_rows": 3, ..., "written": ["area_names"]}` |
| 6 | `uv run python scripts/v316_dataset.py area-crosswalk --archive ../output/tmp/v316-metadata-smoke/archive --src-build-id 0_5_3_3368 --dst-build-id 3_0_1_8303` | 0 | `{"ambiguous": 1, "match_kinds": {"exact_name": 2, "normalized_name": 1}, "matched": 3, "rows": 3, "unmatched": 0}` |

Crosswalk rows from the smoke archive (command 6 output file):

```
1 Icecrown  -> 10 Icecrown  exact_name      0.95  1
2 Northrend -> 11 Northrend exact_name      0.95  1
3 Ice Crown -> 10 Icecrown  normalized_name 0.85  2
```

## 4. Criterion → evidence

| Criterion | Evidence |
|---|---|
| Names resolve from the archive's own DBC lane, not the CSV | `build_name_tables` reads `dbc/<build>/AreaTable.parquet` + `Map.parquet`; test `test_build_name_tables_from_dbc` asserts `map_id == 1` and `parent_id == 1`; CLI commands 4–5 wrote `area_names` for both builds. |
| Missing DBC input fails closed, never invents rows | `test_build_name_tables_reports_missing` → `written == []`, `missing == ["AreaTable", "Map"]`; `test_area_crosswalk_requires_dbc` raises `ValueError` naming `AreaTable`. |
| Cross-era mapping is derived and labelled per row | Every row carries `derivation="derived:area-crosswalk"`, `match_kind`, `confidence`, `candidate_count`; summary JSON records the histogram (command 6). |
| Ambiguity is resolved by parent name, not silently | `test_area_crosswalk_labels_matches`: source `Northrend` (parent `Icecrown`) → `dst_area_id 12`, `match_kind exact_name_parent`, `confidence 1.0`; the two-candidate `Icecrown` row keeps `candidate_count 2`. |
| Unmatched areas are recorded, not guessed | `test_area_crosswalk_labels_matches`: `Nowhere` → `dst_area_id -1`, `match_kind unmatched`, `confidence 0.0`. |
| Per-tile AreaIDs resolve to names from the archive alone | `test_resolve_tile_areas` writes an `area_id_16` grid through the store, finalizes, and resolves `Northrend`/`Icecrown` with `source="area_id_16"`, `distinct_areas=2`, `unresolved_chunks=0`. |
| No regression in the existing archive lanes | `pytest tests/v316` 120/120 (114 before + 6 new); ruff clean. |

## 5. Deviations and limits

- `map_id` is captured only for `AreaTable` (field 1 = ContinentID). `Map.dbc`
  field 1 is the directory string offset, so `map_names.instance_type` reuses the
  existing `parent_id` slot (field 2) and `map_id` stays `-1` there.
- The crosswalk is name-based only. It does not use geometry, WDL or minimap
  evidence; those remain the correlation lane's job (T018–T021). A name match is
  a labelled suggestion, not an authority.
- `resolve_tile_areas` prefers the `area_id_16` array and falls back to the
  catalog `area_id` column; it does not read the source ADT.
- The smoke archive is synthetic (`wow-viewer/output/tmp/v316-metadata-smoke/`),
  not a client read. Real-client DBC coverage (which tables exist per build) is
  still operator-owned: `dbc` must run against each client root first.

## 6. Operator-owned / next

- Run `dbc` against each client root, then `names` per build and
  `area-crosswalk` for the era pairs the restoration lane needs.
- `mcly_tileset_ids` still needs the C# DBC loader (3.3.5 `TextureFileData` is a
  DB2, which `dbc.py` records as unsupported rather than guessing).
- Remaining "harvest once" gaps unchanged: `liquid_instances`,
  `mfbo_flight_bounds`, `mcrf` refs, raw custody.
