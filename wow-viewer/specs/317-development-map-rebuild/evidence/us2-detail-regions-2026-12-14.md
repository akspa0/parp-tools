# Receipt — Spec 317 T023 + T024 (detail classification + chunk assignment / donor patches)

**Date**: 2026-12-14
**Tasks**: T023 (`detail.py`), T024 (`regions.py`), partial T027 (tests)
**Status**: source + unit tests landed. No real-tile run, no ADT written, no viewer proof.

## Files changed

| File | Change |
|---|---|
| `data-harvester/src/harvester/v317/detail.py` | **new** — per-chunk `detail_class` 0–3 from the shadow-stripped albedo minimap (16×16-px chunk luminance std) plus optional MCAL/MCLY/MPRR evidence; `DetailEvidence`, `detail_grid`, `detail_rows`, `build_detail`, `write_detail`/`read_detail` (`detail.parquet`) |
| `data-harvester/src/harvester/v317/regions.py` | **new** — `DonorTile`/`DonorPatch`/`ChunkAssignment`; `discover_patches` (4-connected same-detail components with a ≥4×4 bounding box); `assign_tile` (every one of 256 chunks gets `donor`/`estimate`/`prior`/`preserved`, per-chunk Z fit); `build_region_plan` writes `assignments.parquet`, `patches.parquet`, `region-plan.json`; `load_donors` |
| `data-harvester/src/harvester/v317/cli.py` | new `detail` verb; `plan-regions` wired to `build_region_plan` with `--pairing`, `--donors`, `--run-id` |
| `data-harvester/src/harvester/v317/__init__.py` | exports the new detail/region symbols |
| `data-harvester/tests/v317/test_detail.py` | **new** — 8 tests (flat/noisy/gradient, evidence promotion, 256 rows, round-trip, ledger build) |
| `data-harvester/tests/v317/test_regions.py` | **new** — 10 tests (≥4×4 gate, 4-connectivity, full coverage, preservation, donor-requires-patch, Z fit, chunk window, artifact write, rejected-curation skip) |

## Commands and exit status

| Command | Exit | Output |
|---|---|---|
| `uv run pytest tests/v317 -q` (cwd `wow-viewer/data-harvester`) | 0 | `105 passed in 10.66s` (was 87; +18) |
| `uv run ruff check src/harvester/v317 tests/v317` | 0 | `All checks passed!` |
| `uv run python scripts/v317_rebuild.py detail --help` | 0 | usage printed (`--minimap-dir`, `--out`, `--apply`) |
| `uv run python scripts/v317_rebuild.py plan-regions --help` | 0 | usage printed (`--height-index`, `--height-dir`, `--curation`, `--base-dir`, `--detail`, `--pairing`, `--donors`, `--run-id`, `--out`, `--apply`) |
| `uv run python scripts/v317_rebuild.py detail --minimap-dir ../output/tmp/v317-detail-smoke/minimaps --out ../output/tmp/v317-detail-smoke/out --apply` | 0 | `{"chunks": 256, "class_histogram": {"0": 0, "1": 0, "2": 0, "3": 256}, "dry_run": false, "tiles": 1}` |

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| `detail_class` is 0–3 and driven by the minimap (ADR 317 D14) | `test_flat_minimap_is_flat_class` (all 0), `test_noisy_minimap_is_high_detail` (all ≥2, max 3), `test_smooth_shadow_gradient_is_stripped` (≤1) |
| Evidence only promotes, never fabricates | `test_evidence_promotes_flat_minimap` (flat minimap + 3 layers → 3 at chunk 0, 0 at chunk 1), `test_class_from_evidence_uses_max_signal` |
| Every tile has 256 detail rows | `test_detail_rows_cover_every_chunk` |
| Donor patch requires ≥4×4 in both axes (D13) | `test_discover_patches_requires_4x4` (3×3 → no class-2 patch), `test_discover_patches_accepts_4x4` (4×4 → one patch, 16 chunks, 32-byte mask) |
| Patch is 4-connected | `test_discover_patches_4_connected` (two separated 4×4 blocks → two patches) |
| Every chunk is assigned a source (D12) | `test_assign_tile_full_coverage_without_donors` (256 `estimate`), `test_assign_tile_preserved` (256 `preserved`) |
| A donor chunk always cites a matching patch (D13/D14) | `test_assign_tile_donor_requires_patch` (16 donor rows, all with `patch_id`/`donor_ref`, `detail_class == 2`; 240 estimate) |
| Per-chunk Z fit | `test_fit_chunk_z_recovers_affine` (`2·d + 5` → scale 2, offset 5), `test_chunk_heights_window` |
| Plan artifacts match the C# mirror | `test_build_region_plan_writes_artifacts` — `assignments.parquet` 256 rows, `patches.parquet` 1 row (`min_extent_chunks 4`, 32-byte mask), `region-plan.json` 256 assignments / 1 patch, `chunk_mask_base64` decodes to 32 bytes |
| Rejected curation is skipped with a named reason | `test_build_region_plan_skips_rejected_curation` (`skipped == [{"tile": "0_0", "reason": "curation:rejected"}]`) |

## Design notes

- **Detail class** = `max(minimap_class, evidence_class)`. The minimap signal is always present
  (Amendment A2: the minimaps are the authored record); layer/MPRR evidence is optional and never
  fabricated. Thresholds: shadow-stripped luminance std `< 2` → 0, `< 8` → 1, `< 20` → 2, else 3.
- **Patch discovery** runs on donor tiles: 4-connected components of one detail class, kept only when
  the bounding box is ≥4 chunks in both axes. A patch authorises per-chunk assignments; it is never
  written as a block.
- **Assignment** maps a target chunk to the donor chunk at the same `(row, col)` inside the patch,
  falling back to the patch's first chunk. This is a bounded, deterministic heuristic; spatial
  alignment of donor patches is a later refinement.
- **Z fit** is least-squares `z = a·d + b` per chunk against the target height field; identity when
  the donor height is absent or the donor chunk is flat.
- **Donor source** is supplied by the caller (`--donors` JSON ledger). The Spec 316 archive reader is
  C#, so the planner does not read the archive itself; with no donor ledger every chunk is `estimate`
  (a height field exists) or `prior` (no height field), never empty.

## Honest limits

- **No real-tile run.** All tests use synthetic 16×16 detail grids and a synthetic 257×257 height
  field. The bounded real proof is T028 (operator-owned).
- **No donor archive wiring.** `--donors` reads a JSON ledger; generating that ledger from the Spec
  316 archive is a later step. The pure `discover_patches`/`assign_tile` functions are fully tested.
- **No perimeter blend / per-chunk paste in the writer.** That is T025 (`ContiguousRegionWriter.cs`);
  this slice produces the plan the writer consumes.
- **No coverage/patch gate in `evaluate.py`.** That is T026.
- **No ADT written, no viewer/client-load proof.** `pytest` and `ruff` only.
- The `cli.md` contract still names `regions.parquet`; the newer `region-plan.md` (Amendment A3)
  names `assignments.parquet` + `patches.parquet` + `region-plan.json`, which is what this slice
  writes. The divergence is recorded here; `cli.md` should be updated in the spec-sync pass (T041).
