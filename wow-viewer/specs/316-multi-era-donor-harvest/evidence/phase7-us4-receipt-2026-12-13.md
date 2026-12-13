# Receipt — Spec 316 Phase 7 US4 (T028–T034)

**Date**: 2026-12-13 · **Scope**: FR07 coverage, object/liquid mask math, DBC name tables,
texture-PNG lane, synthesized minimaps, control corpus. **No operator-owned run was executed.**

## 1. Files changed

| file | purpose |
|---|---|
| `data-harvester/src/harvester/v316/coverage.py` | FR07 baseline + `coverage_report` (present / recorded-absent / not-harvested) |
| `data-harvester/src/harvester/v316/dbc.py` | WDBC reader + `dbc/<build_id>/<table>.parquet` writer |
| `data-harvester/src/harvester/v316/textures.py` | content-addressed PNG store + measured `has_alpha`/dimensions + `index.parquet` |
| `data-harvester/src/harvester/v316/minimaps.py` | hillshade synthesis + labeled derived-layer store |
| `data-harvester/src/harvester/v316/control.py` | labeled control corpus (height + synthesized minimap + manifest) |
| `data-harvester/src/harvester/v316/masks.py` | object footprint and liquid-instance mask rasterizers |
| `data-harvester/scripts/v316_dataset.py` | `coverage`, `dbc`, `texture`, `minimap`, `control` verbs |
| `data-harvester/tests/v316/test_phase7.py` | 7 tests across the new modules |

## 2. Commands and exit status

| command | exit | output |
|---|---|---|
| `uv run pytest tests/v316 -q` | 0 | `95 passed in 33.19s` |
| `uv run ruff check src/harvester/v316 tests/v316 scripts/v316_dataset.py scripts/v316_finetune_embedding.py` | 0 | `All checks passed!` |
| `uv run python scripts/v316_dataset.py coverage --archive ... --rev-id ...` | 0 | `{"totals":{"baseline":58,"present":3,"recorded_absent":0,"not_harvested":55}}` |
| `uv run python scripts/v316_dataset.py control --out-dir ... --count 4` | 0 | `{"entries":4}` |

## 3. Criterion → evidence

| criterion | evidence |
|---|---|
| T028 FR07 kind set | `FR07_BASELINE` is every kind in `SIGNAL_SPECS` (58); the coverage report names each as present/recorded-absent/not-harvested |
| T029 object/liquid masks | `test_object_mask` (center disk = 1.0), `test_liquid_mask` (16×16 rect = 1.0, outside = 0.0) |
| T030 DBC names | `test_dbc_read_and_build`: synthetic WDBC → `Icecrown`/`Northrend` rows, `AreaTable.parquet` written, missing tables listed |
| T031 texture PNG | `test_texture_store_measures_alpha`: 8×4 RGBA PNG stored, `has_alpha=true`, content-addressed file + index row |
| T032 coverage report | CLI output above; `test_coverage_report` asserts `mcvt`/`height_257` present and `mcnr` not-harvested |
| T033 synthesized minimaps | `test_minimap_synthesis_and_store`: 256×256×3 hillshade, `derivation=derived:synthesized-minimap`, PNG + index row in `derived/minimaps/` |
| T034 control corpus | `test_control_corpus`: 2 entries, `height_257.npy` + `minimap.png` + manifest with `derivation=derived:control-corpus` |

## 4. Deviations and dated notes

- **The exporter still emits a subset of FR07.** The coverage report makes the gap explicit
  (`not_harvested`), never zero-filled. The remaining kinds land as their decoders are wired
  (liquid, MCCV, minimap, placements, PM4).
- **Mask math is implemented; ragged storage is not.** `mddf`/`modf`/`liquid_instances` are
  ragged kinds whose writer lands with the Phase 7 storage work; the mask functions are
  tested independently and are ready to consume those rows.
- **DBC support is WDBC only.** Cataclysm+ DB2 tables are recorded as missing; the C#
  `DbcTableLoader` remains the authority for those.
- **BLP decode is C#/operator.** The Python lane stores decoded PNGs and measures alpha; the
  actual BLP→PNG decode uses the frozen C# reader.
- **Synthesized minimaps carry `similarity_to_source=0.0`.** They are derived, labeled, and
  never written into the source signal layer (A2).

## 5. Operator-owned work still open

T015/T016 (real harvest runs), T024 (GPU fine-tune), the real-client ADT parity and Spec 315
gates, and every real-client G5 proof remain operator-owned.
