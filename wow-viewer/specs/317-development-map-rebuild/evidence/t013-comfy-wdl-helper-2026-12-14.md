# Receipt — Spec 317 T013 ComfyUI client + Phase 2a WDL helper + fused estimator

**Date:** 2026-12-14. **Scope:** the ComfyUI adapter, the versioned depth workflow, the Phase 2a
minimap→17×17 WDL helper, and the Phase 2b fused estimator (analytic normals + depth prior + anchored
solve).

## Files changed

| File | Purpose |
|---|---|
| `data-harvester/src/harvester/v317/comfy.py` | `ComfyClient` over `ComfyUIOrchestrator`: health, object info, typed `{{placeholder}}` substitution, upload, prompt, history, image fetch; failures become `ComfyUnavailableError` |
| `data-harvester/workflows/depthanything_v2.json` | `LoadImage` → `DepthAnythingV2Preprocessor` → `SaveImage` |
| `data-harvester/src/harvester/v317/wdl_helper.py` | Phase 2a: block-mean downsample to 17×17, affine fit against the real anchors, MAE score, `wdl-estimate.parquet` |
| `data-harvester/src/harvester/v317/depth_model.py` | Phase 2b: `depth_prior_257`, `minimap_normals_257`, `anchor_points`, `fuse_height` (v60 `refine_heightmap` + `solve_native_height`), `estimate_tile` |
| `data-harvester/src/harvester/v317/cli.py` | `estimate --stage wdl` wired; `--stage height` still declared for T013b |
| `data-harvester/tests/v317/test_comfy.py`, `test_wdl_helper.py`, `test_depth_model.py` | 15 tests |

## Commands and exit status

| Command | Exit | Output |
|---|---|---|
| `uv run pytest tests/v317 -q` (cwd `wow-viewer/data-harvester`) | 0 | `56 passed in 7.29s` |
| `uv run ruff check src/harvester/v317 tests/v317` | 0 | `All checks passed!` |
| `uv run python scripts/v317_rebuild.py estimate --help` | 0 | `--stage {wdl,height}`, `--limit`, `--ckpt-name`, `--resolution` |
| `uv run python ../output/tmp/spec317_comfy_smoke.py` | 0 | `comfy 0.48.0` · `depth (512, 512) float32 0.0 1.0` |

The smoke script generated a synthetic 256×256 minimap, uploaded it, ran the versioned workflow on the
live ComfyUI server, and decoded the returned depth image. This is a real end-to-end run of the client
and workflow, not a mock.

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| Typed placeholder substitution (INT stays INT) | `test_substitute_preserves_types_and_embedded_strings` |
| Missing placeholder fails closed | `test_substitute_rejects_a_missing_placeholder` |
| The repo workflow uses the verified node | `test_repo_workflow_loads_and_uses_the_verified_node` |
| An unreachable endpoint raises `ComfyUnavailableError` | `test_unreachable_endpoint_raises_comfy_unavailable` |
| Live ComfyUI run returns a depth map | smoke output above |
| Block-mean downsample to 17×17 | `test_downsample_to_grid_is_block_mean` |
| Affine fit recovers a known line | `test_fit_affine_recovers_a_known_line` |
| Helper recovers an affine depth map with MAE ≈ 0 | `test_estimate_wdl_recovers_an_affine_depth_map` |
| Flat anchors use the profile path | `test_flat_anchors_use_the_profile_path` |
| Depth prior resamples to 257×257 | `test_depth_prior_resamples_to_the_lattice` |
| Minimap normals are unit length on the lattice | `test_minimap_normals_are_unit_length_on_the_lattice` |
| 545 anchors at the right dense coordinates | `test_anchor_points_cover_545_samples` |
| Fused field keeps the anchors exact | `test_fuse_height_keeps_the_anchors_exact` (`anchor_max_error_yd == 0`) |

## Honest limits

- **No real-tile MAE yet.** The helper and the fused estimator are proven on synthetic inputs and one
  live ComfyUI depth run. The first real minimap→WDL score is T022 (operator-owned: it needs the
  development minimap directory and WDL path).
- **`--stage height` is not wired to the CLI yet** (T013b): `depth_model.estimate_tile` exists and is
  tested, but the per-tile loop that writes `height/<x>_<y>.npz` is the next slice.
- **The light direction is not solved per build yet.** `minimap_luminance_gradient_normals` uses the
  fixed v60 proxy (`slant=4.0`); the per-build `solve_minimap_lighting` profile is a later refinement.
- **Confidence is a residual proxy** (`1 - |height - fan| / relief`), not a calibrated probability.
- No runtime, visual, FPS or client-load claim.
