# Receipt — Spec 316 Phase 11 (A12 signal right-sizing), 2026-12-13

**Scope:** T050, T051, T052, T053, T056, T055 (source/evidence level).
**Not included:** T054 (operator real-tile proof) and T016 (full seven-revision harvest) remain operator-owned.

## Files changed

| File | Change |
|---|---|
| `data-harvester/src/harvester/v316/contracts.py` | `REQUIRED_KINDS` (33), `DERIVED_OPTIONAL_KINDS` (6), `DEFERRED_KINDS` (26), `SignalSpec.required`, `validate_signal_classification()` called at import |
| `data-harvester/src/harvester/v316/coverage.py` | Four-state report (`present` / `recorded-absent` / `deferred` / `derived-optional` / `not-harvested`), `tier`, `is_gap`, required-set baseline, new totals |
| `data-harvester/src/harvester/v316/minimap_real.py` | New: real authored-minimap frame import (`real_minimap_frame`, `write_real_minimap_stream`) |
| `data-harvester/scripts/v316_dataset.py` | New CLI verb `minimap-real` |
| `tools/inspect/WowViewer.Tool.Inspect/DonorArchiveExportSupport.cs` | `--kinds required` default, `raw_adt` default-on, `kind_set`/`kinds` summary, real BLP `minimap_rgb` lane, LK/Cata `normal_xyz` decode + `normal_mask`/`mcnr_mask_257`, `WriteGrid` derivation parameter |
| `data-harvester/tests/v316/test_contracts.py` | `test_a12_signal_tiers` |
| `data-harvester/tests/v316/test_phase7.py` | `test_coverage_a12_tiers` |
| `data-harvester/tests/v316/test_minimap_real.py` | New: 3 tests for the real minimap frame lane |
| `tests/WowViewer.Core.Tests/DonorArchiveNormalGridTests.cs` | New: 3 tests for LK MCNR → non-flat `normal_xyz` + validity masks, and the required default kind set |
| `quickstart.md` §0 (Spec 316 and Spec 313 active quickstarts) | Fixed the environment pre-flight probe: `tensorstore` has no `__version__`; use `importlib.metadata.version('tensorstore')` |

## Commands and exit status

All commands run from `I:/parp/parp-tools` unless noted.

| Command | Exit | Result |
|---|---|---|
| `python -c "...from harvester.v316.contracts import ..."` (from `wow-viewer/data-harvester`) | 0 | `required 33 derived 6 deferred 26 total 65`; `mcvt.required True`, `mcsh.required False` |
| `python -m pytest tests/v316/test_contracts.py tests/v316/test_phase7.py -q` | 0 | `24 passed` |
| `python -m pytest tests/v316/test_minimap_real.py -q` | 0 | `3 passed` |
| `dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~DonorArchiveNormalGridTests"` | 0 | `Failed: 0, Passed: 3, Skipped: 0` |
| `python -m pytest tests/v316 -q` | 0 | `130 passed in 60.07s` |
| `dotnet build wow-viewer/WowViewer.slnx -c Debug` | 0 | `Build succeeded. 0 Error(s)` |
| `python scripts/v316_dataset.py minimap-real ... --out-frames smoke-minimap.d316` (from `wow-viewer/data-harvester`) | 0 | `{"kind": "minimap_rgb", "shape": [256, 256, 3]}`; frame re-read: `bytes 197277 frames 1 kind minimap_rgb shape [256, 256, 3] payload 196608` (smoke files removed after) |
| `uv run python -c "import importlib.metadata as m, tensorstore, zarr, numpy, pyarrow; ..."` (from `wow-viewer/data-harvester`) | 0 | `tensorstore 0.1.87 \| zarr 3.1.6 \| numpy 2.4.4 \| pyarrow 24.0.0` — corrected pre-flight probe |

## Criterion → evidence

| Criterion (task) | Evidence |
|---|---|
| T050: registry classification, 33/6/26, `required` flag, no kind removed | `contracts.py` sets + import-time `validate_signal_classification()`; `test_a12_signal_tiers` asserts counts, disjointness, `SIGNAL_SPECS == 65`, and `required` on `mcvt`/`normal_xyz` vs `mcsh`/`texture_png` |
| T051: four coverage states, required-only gap baseline | `coverage.py` `_tier()` + status ladder; `test_coverage_a12_tiers` asserts all 26 deferred are `deferred`/not-gap, all 6 derived-optional are not-gap, `mcnr` (required, no rows) is `not-harvested`/gap, `totals.deferred == 26`, `totals.baseline == 33` |
| T052: `--kinds required` default, `raw_adt` on, `raw_wdt`/`raw_wdl` opt-in | `ParseKinds` + `RequiredDefaultKinds()` + `OptInCustody`; summary emits `kind_set` and sorted `kinds`; usage text updated; `RequiredDefaultKindsHasRawAdtButNotWholeWdtCustody` asserts 31 kinds with `raw_adt`/`minimap_rgb`/`normal_xyz` and without `raw_wdl`/`raw_wdt`/`mcsh`. Solution build 0 errors |
| T053: real `minimap_rgb` from client BLP, bounded test, CLI verb | `WriteMinimap` reads `MinimapService.GetMinimapTilePath` + two variants, decodes via `BlpRgbReader`, nearest-neighbour resamples to 256×256×3, records `minimap_blp_missing`/`minimap_blp_decode_failed` absent; `minimap_real.py` + `minimap-real` CLI verb; 3 Python tests round-trip the frame and reject a wrong shape |
| T056: LK/Cata `normal_xyz` decode + validity masks, non-flat test | `BuildLkNormalGrid` uses the measured LK component order `(b0,b1,b2)/127`, `TerrainVertexLattice.ResolveDenseCoordinates`, neutral fallback where no MCNR; `normal_mask`/`mcnr_mask_257` written with `derived:*` derivation; 2 C# tests assert 145 masked vertices, non-flat X, positive Z, and all-zero fallback |
| T055: doc sync | `data-model.md` §13.10, `quickstart.md` §12, `spec.md` A12 and `contracts/signal-requirements.md` already described the target; `tasks.md`, `STATUS.md`, `activeContext.md`, `progress.md` updated in this pass |

## Open / operator-owned

- **T054:** end-to-end real-tile proof (`--kinds required` export → ingest → finalize → `verify --no-source-reads` → `coverage` shows 26 deferred and 0 required `not-harvested`). Commands prepared in `quickstart.md` §12; not executed by the agent.
- **T016:** full seven-revision harvest; long job, operator-owned.
- Real authored minimap BLPs are not present on the synthetic fixtures; the C# lane records `minimap_blp_missing` there. Real-client proof is operator-owned.
- No runtime, visual, FPS, audio or real-client claim is made by this receipt; it covers source and unit/CLI evidence only.
