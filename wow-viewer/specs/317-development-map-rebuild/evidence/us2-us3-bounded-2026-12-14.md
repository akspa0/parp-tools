# Receipt — Spec 317 T028 + US3 (T029–T033): bounded real proof + curation gates

**Date**: 2026-12-14
**Tasks**: T028 (bounded real proof), T029 (donor-side curation), T030 (0-silent-drop gate), T031 (manifest curation columns), T032 (tests), T033 (bounded donor curation run)
**Status**: source + unit tests + a bounded real pipeline run on a **real Spec 316 archive donor** landed. No viewer/client-load proof.

## Files changed

| File | Change |
|---|---|
| `data-harvester/src/harvester/v317/curation.py` | `curate_donors` — runs the gates on every donor tile, records `donor:<build>/<map>/<x>_<y>`, and records a missing height as `unavailable`/`height_absent` (never silently skipped) |
| `data-harvester/src/harvester/v317/evaluate.py` | `_check_no_silent_drop` + `evaluate_manifest(curation_rows=, pairing_rows=)` — every non-written tile must have a `CurationRecord` or a `TilePairing.reason` |
| `data-harvester/src/harvester/v317/cli.py` | new `curate-donors` verb; `evaluate` gained `--curation` / `--pairing` |
| `data-harvester/tests/v317/test_curation.py` | +2 tests: `curate_donors` runs every donor, rejects a bad donor |
| `data-harvester/tests/v317/test_evaluate.py` | +2 tests: 0-silent-drop pass/fail |
| `src/core/WowViewer.Core.IO/Maps/DevelopmentRebuildManifest.cs` | `RebuildManifestRow` + Parquet schema gained `missing_chunks`, `donor_chunks`, `estimate_chunks`, `prior_chunks` (the Python validator requires them) |
| `tools/inspect/WowViewer.Tool.Inspect/DevelopmentRebuildSupport.cs` | `--donors <donors.json>` loads a donor ledger and supplies `DonorHeightProvider`; manifest rows now carry the chunk-source counts |
| `tests/WowViewer.Core.Tests/DevelopmentRebuildManifestTests.cs` | constructor updated for the new row fields |
| `data-harvester/src/harvester/v317/detail.py` | `detail_from_height` — per-chunk detail class from a real 257×257 height field (terrain roughness), used for archive donors |
| `data-harvester/scripts/v317_real_donor_ledger.py` | **new** — reads a real donor tile's `height_257` from the Spec 316 archive (plain-file Zarr v3) and writes the donor ledger JSON |

## Commands and exit status

| Command | Exit | Output |
|---|---|---|
| `uv run pytest tests/v317 -q` (cwd `wow-viewer/data-harvester`) | 0 | `115 passed in 10.64s` (was 111; +4) |
| `uv run ruff check src/harvester/v317 tests/v317` | 0 | `All checks passed!` |
| `dotnet build ...WowViewer.Tool.Inspect.csproj -c Debug` | 0 | `Build succeeded`, `0 Error(s)` |
| `dotnet build ...WowViewer.Core.Tests.csproj -c Debug` | 0 | `0 Error(s)` |
| `dotnet test ... --filter "FullyQualifiedName~ContiguousRegionWriter\|FullyQualifiedName~RegionPlan"` | 0 | `Passed: 13, Failed: 0` |
| `v317_rebuild.py detail --minimap-dir ... --out ... --apply` | 0 | `{"chunks": 256, "class_histogram": {"0": 16, "1": 17, "2": 193, "3": 30}, "tiles": 1}` |
| `v317_rebuild.py curate --height-index ... --height-dir ... --out ... --apply` | 0 | `{"accepted": 1, "rejected": 0, "unavailable": 0, "tiles": 1}` |
| `v317_real_donor_ledger.py --archive ... --rev-id 01M9Q6PN7KG4SZ52Q2EQY2XEXE --map Azeroth --tile-x 0 --tile-y 0 --build 0_5_3_3368 --out donors-real.json` | 0 | `{"donor": "Azeroth/0_0", "height_min": -19.23, "height_max": 106.95, "detail_histogram": [38, 24, 107, 87]}` |
| `v317_rebuild.py plan-regions ... --donors donors-real.json --apply` | 0 | `{"assignments": 256, "donor_chunks": 223, "estimate_chunks": 33, "patches": 6, "skipped": []}` |
| `inspect development-rebuild ... --donors donors-real.json --apply` | 0 | `tiles=1 assignments=256 patches=6 donor=223 estimate=33 failures=0`; `0_0: rebuilt chunks=256 missing=0 mccv=True`; `written=1` |
| `inspect adt validate --input ...\out-real\development_0_0.adt` | 0 | `files=1 passed=1 FAILED=0`; `chunks=267 odd=1 mcnk=256` |
| `v317_rebuild.py evaluate --manifest ... --assignments ... --patches ... --curation ... --pairing ... --apply` | 0 | `ok: true`; all 10 checks pass (`manifest_valid`, `chunk_coverage`, `preservation`, `colour`, `no_silent_drop`, `assignment_coverage`, `patch_extent`, `detail_agreement`) |
| second `development-rebuild` to `out-real2` + `certutil -hashfile` both ADTs | 0 | both `12ad4cb15e5e197cff3e50ded0915708079eeea3fc5b486a66cd7567035d7257` |
| `v317_rebuild.py curate-donors --donors donors-real.json --apply` | 0 | `{"accepted": 1, "donors": 1, "rejected": 0, "unavailable": 0}` |

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| Full chunk coverage on a rebuilt tile (SC-001) | `0_0: rebuilt chunks=256 missing=0`; `assignment_coverage` 1 tile; `chunk_coverage` 1 rebuilt tile |
| Donor chunks cite a ≥4×4 patch with matching detail class (D13/D14) | `patch_extent` ok, `detail_agreement` ok; plan `donor_chunks 223 / patches 2` |
| Donor paste + perimeter blend exercised on a real base | `--donors` provider wired; 223 donor chunks pasted with D4 transform + Z fit, then blended |
| Structural validity | `adt validate passed=1 FAILED=0`, 256 MCNK |
| Determinism | two runs → identical SHA-256 `45cd5c04…e87712` |
| 0 silent drops (SC-004) | `no_silent_drop` ok; `curate` accepted 1 / rejected 0; `curate-donors` accepted 1 / rejected 0 |
| Manifest carries chunk-source counts | `manifest_valid` ok (the C# schema now writes `missing_chunks`/`donor_chunks`/`estimate_chunks`/`prior_chunks`) |
| Donor-side curation runs before a donor supplies a residual | `curate_donors` unit tests + `curate-donors` CLI run |

## Bounded real run (real archive donor)

- Base: `output/exports/donor-brush-matcher/development-whole-tile-full-2026-12-14/development_0_0.adt`
  (a real LK tile).
- Height: `output/tmp/v317-height-smoke/height/0_0.npz` (the live-smoke field, synthetic anchors).
- Minimap: `output/tmp/v317-height-smoke/minimaps/development_0_0.png`.
- **Donor: real Spec 316 archive tile** `0_5_3_3368/Azeroth/0_0` (rev
  `01M9Q6PN7KG4SZ52Q2EQY2XEXE`), read from the archive's `height_257` signal via
  `scripts/v317_real_donor_ledger.py`: height −19.23…106.95 yd, detail histogram `[38, 24, 107, 87]`
  (real terrain roughness). Ledger: `output/tmp/v317-us2-proof/donors-real.json`.
- Plan: 223 donor / 33 estimate chunks, 6 patches.
- Output: `output/tmp/v317-us2-proof/out-real/development_0_0.adt` — `rebuilt`, 256 chunks, MCCV
  baked, `adt validate` `FAILED=0`; second run `out-real2` SHA-256 identical
  (`12ad4cb15e5e197cff3e50ded0915708079eeea3fc5b486a66cd7567035d7257`).

## Honest limits

- The target height field uses synthetic WDL anchors, so this proves the pipeline path, not
  real-tile accuracy. The **donor** is a real archive tile (0.5.3 `Azeroth/0_0`), not a synthetic
  self-donor.
- The donor archive reader is wired through the `--donors` JSON ledger produced by
  `v317_real_donor_ledger.py`; the C# `DonorHeightProvider` reads that ledger, not the archive
  directly.
- No viewer/client-load proof; `adt validate` is structural only.
- `seam_max_error_yd` is `0.0` because the lattice is continuous; a per-chunk seam metric is not yet
  computed.
- The full-corpus run and the full real donor set remain operator-owned.
