# Receipt — Spec 316 Phase 1 + Phase 2 (T001–T010)

**Date**: 2026-12-12 · **Scope**: package skeleton, contracts, CLI, C# address mirror,
`donor-stream-v1`, TensorStore Zarr v3 writer, A2 verification gate, addressing resolver,
plain-file reader, T010 gate. **No operator-owned run was executed.**

## 1. Files changed

New Python package `wow-viewer/data-harvester/src/harvester/v316/`:

| file | purpose |
|---|---|
| `__init__.py` | package surface |
| `contracts.py` | layout constants, seven-revision registry, FR07 signal registry, `CatalogRow`, counters |
| `stream.py` | `donor-stream-v1` frame reader/writer + header validation |
| `store.py` | TensorStore Zarr v3 writer, staging/finalize, `catalog.parquet`, `revisions.parquet`, resume |
| `verify.py` | A2 gate (structural / round-trip / plausibility / cross-signal) + `verify_archive` |
| `addressing.py` | address grammar, O(1) index resolution, `fetch`, revision resolution |
| `plainfile.py` | dependency-free Zarr v3 reader (`read`, `read_prefix`, `read_region`) |
| `correlate.py`, `embed.py` | declared Phase 4/5 stubs (raise `NotImplementedError`) |

New tests `wow-viewer/data-harvester/tests/v316/`: `fixtures.py` (synthetic alpha/LK/Cata
ADTs), `conftest.py`, `test_contracts.py`, `test_stream.py`, `test_verify.py`,
`test_store.py`, `test_plainfile.py`, `test_addressing.py`, `test_gate_t010.py`.
`tests/__init__.py` added so `tests.v316.*` imports resolve.

New CLI: `wow-viewer/data-harvester/scripts/v316_dataset.py`
(`build`, `finalize`, `verify`, `fetch`, `correlate`, `embed`, `query`; write verbs dry-run
by default).

New C#: `wow-viewer/src/core/WowViewer.Core.IO/Maps/DonorArchiveAddress.cs` and
`wow-viewer/tests/WowViewer.Core.Tests/DonorArchiveAddressTests.cs`.

Dependency: `tensorstore==0.1.87` added to `wow-viewer/data-harvester/pyproject.toml`
(it was already imported by `harvester/v60` but absent from the manifest).

## 2. Commands and exit status

| command | exit | output |
|---|---|---|
| `uv add tensorstore` (cwd `wow-viewer/data-harvester`) | 0 | `+ tensorstore==0.1.87`, `+ ml-dtypes==0.7.0` |
| `uv run pytest tests/v316 -q` | 0 | `58 passed in 4.72s` |
| `uv run ruff check src/harvester/v316 tests/v316 scripts/v316_dataset.py` | 0 | `All checks passed!` |
| `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug` | 0 | `Build succeeded.` |
| `dotnet test .../WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~DonorArchiveAddress"` | 0 | `Passed! - Failed: 0, Passed: 14, Skipped: 0, Total: 14` |

## 3. T010 gate — real CLI output

Synthetic stream: 256 MCVT frames + 1 `height_257` frame (257 frames, 575,565 bytes).

```text
uv run python scripts/v316_dataset.py build --archive ../output/zarr/donor-archive-316-gate `
  --build-id 3_0_1_8303 --frames ../output/tmp/donor316/synthetic-3_0_1_8303.d316 --apply
{"absent_recorded": 0, "chunk_count": 256, "dry_run": false, "frames_read": 257,
 "map_count": 1, "objects_failed": 0, "objects_skipped_unchanged": 0,
 "objects_written": 257, "rev_id": "01M9P56PD2V7QT15GPT78GBN01",
 "signal_kinds": ["height_257", "mcvt"], "tile_count": 1, "unavailable_signals": []}
```

```text
uv run python scripts/v316_dataset.py finalize --archive ../output/zarr/donor-archive-316-gate `
  --build-id 3_0_1_8303 --rev-id 01M9P56PD2V7QT15GPT78GBN01 --apply
{"chunk_count": 256, "objects_written": 257, "state": "complete", "tile_count": 1,
 "wall_clock_s": 0.036, ...}
```

```text
uv run python scripts/v316_dataset.py fetch --archive ../output/zarr/donor-archive-316-gate `
  --build-id 3_0_1_8303 --map Northrend --tile 12_28 --chunk 3,5 --kinds mcvt
{"addresses": [{"address": "3_0_1_8303/Northrend/12_28/53/mcvt", "dtype": "float32",
 "kind": "mcvt", "payload_sha256": "105b28bfa51d1656ebc8bbb8c21f6f6739d655362145c4f6b930e70d1a48ed9b",
 "shape": [145], ...}], "rev_id": "01M9P56PD2V7QT15GPT78GBN01"}
```

```text
uv run python scripts/v316_dataset.py verify --archive ../output/zarr/donor-archive-316-gate `
  --rev-id 01M9P56PD2V7QT15GPT78GBN01 --no-source-reads
{"checked": 257, "failures": [], "no_source_reads": true, "ok": true, "source_reads": 0}
```

Corrupted fixture (denormal base height) is rejected and recorded absent:

```text
uv run python scripts/v316_dataset.py build --archive ../output/zarr/donor-archive-316-corrupt `
  --build-id 3_0_1_8303 --frames ../output/tmp/donor316/corrupted-3_0_1_8303.d316 --apply
{"absent_recorded": 1, "objects_written": 0,
 "unavailable_signals": [{"kind": "mcvt",
   "reason": "plausibility.denormal: payload contains denormal floats (< 1e-30)"}]}
```

Resume (10-frame staging revision, then the full 257-frame stream):

```text
build subset  -> {"objects_written": 10, "rev_id": "01M9P57YN65T32GCR36MYVNER3"}
build resume  -> {"frames_read": 257, "objects_skipped_unchanged": 10,
                  "objects_written": 257, "rev_id": "01M9P57YN65T32GCR36MYVNER3"}
finalize      -> {"chunk_count": 256, "objects_written": 257, "state": "complete"}
```

Dry-run default writes nothing:

```text
build (no --apply) -> {"dry_run": true, "objects_written": 257, "chunk_count": 256}
```

## 4. Criterion → evidence

| criterion | evidence |
|---|---|
| T001 package + synthetic era fixtures | `tests/v316/fixtures.py`; `test_era_fixtures_have_expected_shape` (alpha 148,480 bytes; LK > 148,480; Cata `{root,obj0,tex0}`) |
| T002 layout constants + revision registry | `test_registry_has_seven_revisions`, `test_era_resolution` (7 builds), `test_dense_shapes` |
| T003 CLI verbs + dry-run default | CLI run above; `build` without `--apply` reports `dry_run: true` and creates no archive |
| T004 C# address mirror | `DonorArchiveAddressTests` 14/14; `ResolveIndex` = `[28,12,53]`, `[28,12]`, `[28,12,53,7]` |
| T005 D316 frames | `test_stream.py` 8/8 (round-trip, sentinel, sha mismatch, truncation, bad magic, shape contract) |
| T006 TensorStore writer + catalog | `test_store.py` 8/8; catalog row `chunk=53`, `present=true`; presence grid `(28,12,53)=1` |
| T007 A2 gate | `test_verify.py` 12/12; denormal → `plausibility.denormal`; NaN → `plausibility.finite`; wrong position → `plausibility.position`; MCNR/MCLY/MCCV checks |
| T008 addressing resolver | `test_addressing.py` 8/8; `fetch` returns payload + metadata; missing address raises `AddressNotFoundError` |
| T009 plain-file reader | `test_plainfile.py` 4/4; TensorStore and plain-file bytes identical; missing chunk returns fill |
| T010 gate | `test_gate_t010.py` 3/3 + CLI output above: 257 objects round-trip byte-identically, `verify_archive` 257/257, corrupted fixture rejected with named check |

## 5. Deviations and dated notes

- **`catalog.parquet` shape (T006 vs data-model §1).** T006 names per-object
  `CatalogRow` fields (`build_id/map/tile/chunk/kind/sha256`), so `catalog.parquet` is the
  per-object index. Data-model §1's per-revision rows are written to `revisions.parquet`.
  Both are additive; no consumer is ambiguous.
- **Additive catalog columns.** `area_id`, `mcnk_flags`, `liquid_type`, `absent_reason` are
  stored so `fetch` metadata and absent-with-reason survive a resume. T006's named columns
  are unchanged.
- **Additive optional header fields.** `pos_x`, `pos_y`, `pos_z`, `layer_count`,
  `chunk_kind` were added to `donor-stream-v1` so the A2 plausibility/cross-signal checks
  can run. Required fields are unchanged.
- **MCVT↔WDL anchor rule.** A chunk covers one WDL cell, so the check compares the four
  MCVT corner vertices with the four WDL samples at `(row,col)…(row+1,col+1)`, not a 9×9
  subsample. The fixture generates the 9×9 outer grid by bilinear interpolation of those
  corners.
- **Fail-closed for later-phase forms.** `ragged`, `blob` and `table` kinds are registered
  but `supported=False`; the gate records them absent with `structural.kind` rather than
  writing unverified bytes. Raw custody (`raw_chunk`/`raw_adt`) therefore lands in Phase 3.
- **TensorStore dependency.** `harvester/v60` already imported `tensorstore`; the manifest
  did not list it. `uv add tensorstore` pins `0.1.87`.

## 6. Operator-owned work still open

T015 (bounded real 0.5.3 run), T016 (full seven-revision harvest), T024 (GPU fine-tune),
and every real-client G5 proof remain operator-owned. This receipt proves the Phase 1/2
machinery on synthetic fixtures only.
