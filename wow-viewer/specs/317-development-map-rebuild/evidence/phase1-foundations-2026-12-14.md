# Receipt — Spec 317 Phase 1 foundations (T001–T011)

**Date:** 2026-12-14. **Scope:** package skeleton, CLI, test fixtures, C# plan model + writer surface,
height IO, model identity, manifest, curation wrapper, evaluation harness.

## Files changed

| Task | Files |
|---|---|
| T001 | `data-harvester/src/harvester/v317/__init__.py`, `cli.py` |
| T002 | `data-harvester/scripts/v317_rebuild.py` |
| T003 | `data-harvester/tests/v317/conftest.py` |
| T004 | `src/core/WowViewer.Core.IO/Maps/RegionPlan.cs`, `ContiguousRegionWriter.cs` |
| T005 | `tools/inspect/WowViewer.Tool.Inspect/DevelopmentRebuildSupport.cs`, `Program.cs` (one dispatch case) |
| T006 | `data-harvester/src/harvester/v317/heightio.py` |
| T007 | `data-harvester/src/harvester/v317/model_identity.py` |
| T008 | `data-harvester/src/harvester/v317/manifest.py` |
| T009 | `data-harvester/src/harvester/v317/curation.py` |
| T010 | `data-harvester/src/harvester/v317/evaluate.py` |
| T011 | `data-harvester/tests/v317/test_heightio.py`, `test_model_identity.py`, `test_manifest.py`, `test_curation.py`, `test_evaluate.py`; `tests/WowViewer.Core.Tests/RegionPlanTests.cs` |

## Commands and exit status

| Command | Exit | Output |
|---|---|---|
| `uv run pytest tests/v317 -q` (cwd `wow-viewer/data-harvester`) | 0 | `36 passed in 0.21s` |
| `uv run ruff check src/harvester/v317 tests/v317 scripts/v317_rebuild.py` | 0 | `All checks passed!` |
| `uv run python scripts/v317_rebuild.py --help` | 0 | 7 verbs listed: `pair, objects, estimate, curate, plan-regions, corpus, evaluate` |
| `dotnet build wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug` | 0 | `Build succeeded. 12 Warning(s) 0 Error(s)` |
| `dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~RegionPlan"` | 0 | `Passed! - Failed: 0, Passed: 6, Skipped: 0, Total: 6` |

## Criterion → evidence

| Task | Criterion | Evidence |
|---|---|---|
| T001 | 7 verbs, dry-run default, `--comfyui-url`/`--vlm-url` defaults | `--help` output above; `cli.py` `build_parser` |
| T002 | wrapper dispatches and maps exit codes | `scripts/v317_rebuild.py` imports `harvester.v317.cli.main`; `--help` ran through it |
| T003 | synthetic fixtures exist and are used | `conftest.py` fixtures consumed by all 36 tests |
| T004 | plan model + writer surface compile; plan validation enforces coverage and patch rules | `RegionPlanTests` 6/6: full coverage accepted, missing chunk named, 3×3 patch rejected, detail mismatch rejected, donor without patch rejected, JSON mirror loads |
| T005 | verb parses args, loads the plan, validates, dry-runs | `DevelopmentRebuildSupport.Run`; build 0 errors; `--apply` path throws `NotSupportedException` naming T025 |
| T006 | canonical float32 bytes, stable SHA-256, shape/finite/bounds/range validation, index round-trip | `test_heightio.py` 7/7 |
| T007 | ComfyUI family requires workflow + node; fine-tune requires dataset/hyperparameters/adapter; key format | `test_model_identity.py` 5/5 |
| T008 | manifest round-trip; named failures for missing chunks, chunk-source sum, silent drop, preserved hash, missing MCCV; path-independent fingerprint | `test_manifest.py` 8/8 |
| T009 | required gates always run; optional gates absent do not block; named reasons; silent-drop guard; relief classes | `test_curation.py` 10/10 |
| T010 | clean manifest passes; missing chunks, preservation, determinism failures named; JSON + Markdown report | `test_evaluate.py` 6/6 |
| T011 | tests exist for T006–T010 | 36 Python tests + 6 C# tests, all green |

## Honest limits

- No runtime, visual, FPS or client-load claim. The writer's `WriteTile` is a declared
  `NotSupportedException` until T025; the verb therefore exits 2 on `--apply`.
- The curation wrapper implements the gate semantics natively; it does not yet import
  `harvester.mismatch_detector` (the adapter is a later task). The reason strings match the existing
  detector's vocabulary.
- `region-plan.json` is the C# mirror; the Parquet ledgers are the Python authority.
