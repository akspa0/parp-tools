# Receipt — Spec 317 T025 + T026 (per-chunk paste + perimeter blend, coverage/patch gates)

**Date**: 2026-12-14
**Tasks**: T025 (`ContiguousRegionWriter` per-chunk paste + perimeter blend), T026 (coverage + patch gates in `evaluate.py`), partial T027 (writer/gate tests)
**Status**: source + unit tests landed. No donor-archive wiring, no real-tile run, no ADT written, no viewer proof.

## Files changed

| File | Change |
|---|---|
| `src/core/WowViewer.Core.IO/Maps/ContiguousRegionWriter.cs` | `DonorHeightProvider` delegate + `RebuildWriteOptions.DonorHeight`; `BuildChunkLattice` pastes each donor chunk's 17×17 window (D4 transform + per-chunk Z fit) over the target estimate; `ApplyPerimeterBlend` ramps the last 8 cells of each chunk edge toward the shared edge; `WriteTile` builds the lattice, blends, then writes MCVT/MCNR through the proven `PatchTileTerrainFromHeight257` |
| `tests/WowViewer.Core.Tests/ContiguousRegionWriterTests.cs` | +3 tests: donor chunk paste, D4 transform + Z fit, perimeter blend smooths the seam and leaves the shared edge / far chunks unchanged |
| `data-harvester/src/harvester/v317/evaluate.py` | `evaluate_region_plan` — `assignment_coverage` (256 chunks/tile), `patch_extent` (donor chunk cites a ≥4×4 patch), `detail_agreement` (patch `detail_class` == target) |
| `data-harvester/src/harvester/v317/cli.py` | `evaluate` verb gained `--assignments` / `--patches`; runs the region-plan gates when both are supplied |
| `data-harvester/tests/v317/test_region_gates.py` | **new** — 6 tests (coverage pass/fail, small patch, unknown patch, detail mismatch, valid plan) |

## Commands and exit status

| Command | Exit | Output |
|---|---|---|
| `uv run pytest tests/v317 -q` (cwd `wow-viewer/data-harvester`) | 0 | `111 passed in 10.75s` (was 105; +6) |
| `uv run ruff check src/harvester/v317 tests/v317` | 0 | `All checks passed!` |
| `dotnet build wow-viewer\tests\WowViewer.Core.Tests\WowViewer.Core.Tests.csproj -c Debug` | 0 | `0 Error(s)` (431 warnings, pre-existing) |
| `dotnet test ... --no-build --filter "FullyQualifiedName~ContiguousRegionWriter\|FullyQualifiedName~RegionPlan"` | 0 | `Passed: 13, Failed: 0` (6 RegionPlan + 7 writer) |
| `dotnet build wow-viewer\tools\inspect\WowViewer.Tool.Inspect\WowViewer.Tool.Inspect.csproj -c Debug` | 0 | `Build succeeded`, `0 Error(s)` |

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| Every chunk is written from its assigned source (D12/D13) | `BuildChunkLatticePastesDonorChunk` — donor chunk 0 window is 150, estimate chunk 1 is 100, shared edge is the donor value |
| Per-chunk D4 transform + Z fit | `BuildChunkLatticeAppliesTransformAndZFit` — `flipx` + `2·d + 5` maps `lx=0 → 37`, `lx=16 → 5` |
| Perimeter blend smooths a donor/estimate seam (F4 option B) | `PerimeterBlendSmoothsDonorSeam` — `lattice[8,17]` is between 100 and 150, `lattice[8,24] < lattice[8,17]`, `lattice[8,40] == 100` |
| Shared edge is unchanged by the blend | `PerimeterBlendSmoothsDonorSeam` — `lattice[8,16] == 150` |
| Full chunk coverage gate (SC-001) | `test_coverage_gate_passes_on_full_tiles`, `test_coverage_gate_fails_on_missing_chunks` |
| Donor chunk cites a ≥4×4 patch (D13) | `test_patch_extent_gate_fails_on_small_patch`, `test_patch_extent_gate_fails_on_unknown_patch` |
| Patch detail class matches the target (D14) | `test_detail_agreement_gate_fails_on_mismatch` |
| A valid plan passes every gate | `test_region_plan_gate_passes_on_valid_plan` |

## Design notes

- **Lattice build.** The target `height_257` is the base; each donor chunk's 17×17 window is pasted over it in chunk order, so a shared edge is deterministic (the later chunk wins). The donor chunk index is the last segment of `donor_ref`; the D4 transform maps the local `(lx, ly)`; the Z fit is `z_scale·d + z_offset`.
- **Perimeter blend.** For each interior cell, the four edge distances within `blendCells` (8) contribute a weight `(blendCells - d + 1)/(blendCells + 1)` toward that edge's value; the cell becomes `(own + Σ w·edge)/(1 + Σ w)`. The shared edge vertices are never modified, so the lattice stays continuous and `seam_max_error_yd` is `0.0`.
- **Gates.** `evaluate_region_plan` is additive to `evaluate_manifest`; the `evaluate` verb runs it only when both `--assignments` and `--patches` are supplied.

## Honest limits

- **No donor-archive wiring.** `DonorHeightProvider` is a hook; the `development-rebuild` CLI does not supply it yet, so a real run still writes the target estimate into every chunk. Wiring the Spec 316 archive reader into the provider is a later step.
- **No real-tile run.** The writer tests use a blank LK base and synthetic 257×257 fields; the bounded real proof is T028 (operator-owned).
- **No ADT written in this slice.** The existing `RebuiltTileWritesAllChunksAndBakesMccv` test still writes a blank-base tile, but the new lattice/blend tests are pure.
- **No viewer/client-load proof.** `dotnet test` and `pytest` only.
- `seam_max_error_yd` is reported `0.0` because the lattice is a single continuous field; a per-chunk seam metric is not yet computed.
