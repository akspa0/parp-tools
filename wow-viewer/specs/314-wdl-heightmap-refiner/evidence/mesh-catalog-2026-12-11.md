# Spec 314 T011 receipt — WDL descriptor + chunk mesh catalog — 2026-12-11

**Scope.** Bounded implementation slice S2. Fills a new OCDBT/TensorStore Zarr v3 catalog with
WDL-derived descriptors and exact per-chunk mesh rows, ranks native WDL shapes by vertically-centered
MAE, reads full donor arrays back byte-identically, and reports replay determinism. No client MPQ
read, harvest, training, GPU job, build, C# source, spec, task or memory-bank edit was performed.
No runtime, visual, FPS, audio or real-client claim is made.

**Premise check.** The task's "Wrath store may be unreachable" premise did not hold in this session:
`G:/wow-model-training-temps/v16/datasets/v16/3_3_5_12340.zarr` was reachable and one Northrend row
was ingested. Absence is still handled as a recorded gap, not a failure (criterion C7 below).

## Files changed

| File | Lines | Role |
| --- | ---: | --- |
| [`wdl_mesh_catalog.py`](../../../data-harvester/src/harvester/v60/wdl_mesh_catalog.py) | 868 | Catalog, geometry/hashing helpers, ingest/rank/read/verify |
| [`wdl_mesh_catalog.py`](../../../data-harvester/scripts/wdl_mesh_catalog.py) | 144 | CLI: `ingest`, `rank`, `read`, `verify` |
| [`test_wdl_mesh_catalog.py`](../../../data-harvester/tests/v60/test_wdl_mesh_catalog.py) | 238 | 8 focused tests |
| [`mesh-catalog-2026-12-11.md`](mesh-catalog-2026-12-11.md) | this file | §9.2 receipt |

Generated data (not source): `wow-viewer/output/zarr/wdl-mesh-catalog.ocdbt` and diagnostic logs under
`wow-viewer/output/tmp/`. No file outside the four above was created or edited by this slice.

## Environment

- Python: `wow-viewer/data-harvester/.venv/Scripts/python.exe`
- `PYTHONPATH`: `wow-viewer/data-harvester/src` plus
  `wow-viewer/output/tmp/wdl-refiner-deps/packages` (TensorStore 0.1.87, ml_dtypes 0.7.0)
- Versions observed: numpy 2.4.4, tensorstore 0.1.87, zarr 3.1.6, pyarrow 24.0.0
- All commands run from `i:/parp/parp-tools` in `cmd.exe`.

## Commands executed and exit status

Every command below exited **0** unless stated. Outputs are persisted in the cited log under
`wow-viewer/output/tmp/`.

1. Focused tests (final run):
   ```
   set PYTHONPATH=I:/parp/parp-tools/wow-viewer/data-harvester/src;I:/parp/parp-tools/wow-viewer/output/tmp/wdl-refiner-deps/packages && wow-viewer\data-harvester\.venv\Scripts\python.exe -m pytest wow-viewer/data-harvester/tests/v60/test_wdl_mesh_catalog.py -q --basetemp=wow-viewer/output/tmp/pytest-mesh-catalog
   ```
   Exit 0 — `........ [100%]`, **8 passed in 506.37s (0:08:26)**.
   Log: [`mesh-catalog-pytest-final.log`](../../../output/tmp/mesh-catalog-pytest-final.log).
   An earlier run exited 1 with `1 failed, 7 passed` because the synthetic tie fixture produced two
   zero-centered-MAE candidates; the assertion was corrected to the real value and the final run is
   the one above.

2. Bounded Alpha ingest (4 rows):
   ```
   ...\python.exe wow-viewer\data-harvester\scripts\wdl_mesh_catalog.py ingest --limit 4 --build 0_5_3_3368
   ```
   Exit 0 — `declared_rows: 4, written: 4, unchanged: 0, unavailable_donors: []`,
   `elapsed_ms: 158970.908`. Per-tile: rows 0–3 of Kalidar (`30_23` … `30_26`), all
   `descriptor_source: wdl-store`, `normal_frame: alpha-xzy`, 34.7–47.6 s each.
   Log: [`mesh-catalog-ingest-alpha.log`](../../../output/tmp/mesh-catalog-ingest-alpha.log).

3. Bounded Wrath ingest (1 row):
   ```
   ...\python.exe wow-viewer\data-harvester\scripts\wdl_mesh_catalog.py ingest --limit 1 --build 3_3_5_12340
   ```
   Exit 0 — `declared_rows: 1, written: 1`, tile `3_3_5_12340/Northrend/11_9`, source row 3344,
   `normal_frame: standard-xyz`, `elapsed_ms: 52551.062`.
   Log: [`mesh-catalog-ingest-wrath.log`](../../../output/tmp/mesh-catalog-ingest-wrath.log).

4. Idempotence replay, Alpha:
   ```
   ...\python.exe wow-viewer\data-harvester\scripts\wdl_mesh_catalog.py ingest --limit 4 --build 0_5_3_3368
   ```
   Exit 0 — `written: 0, unchanged: 4`, `elapsed_ms: 174.919`; all four `tile_sha256` values identical
   to command 2. Log: [`mesh-catalog-reingest-alpha.log`](../../../output/tmp/mesh-catalog-reingest-alpha.log).

5. Idempotence replay, Wrath:
   ```
   ...\python.exe wow-viewer\data-harvester\scripts\wdl_mesh_catalog.py ingest --limit 1 --build 3_3_5_12340
   ```
   Exit 0 — `written: 0, unchanged: 1`, `elapsed_ms: 140.825`, same `tile_sha256`.
   Log: [`mesh-catalog-reingest-wrath.log`](../../../output/tmp/mesh-catalog-reingest-wrath.log).

6. Rank sampled query:
   ```
   ...\python.exe wow-viewer\data-harvester\scripts\wdl_mesh_catalog.py rank --tile 0_5_3_3368/kalidar/30_23 --top 5
   ```
   Exit 0 — `candidate_count: 4`, `excluded_self: true`, `best_centered_mae_yd: 1.3616631596666946`,
   `ambiguous_count: 1`, `elapsed_ms: 39.28`. Best donor is the Wrath row with
   `absolute_mae_yd: 651.297247706422` and `offset_yd: -651.297247706422`, demonstrating that the
   centered metric removes a large DC offset. Log: [`mesh-catalog-rank.log`](../../../output/tmp/mesh-catalog-rank.log).

7. Read top-ranked donor (Wrath, chunk 33):
   ```
   ...\python.exe wow-viewer\data-harvester\scripts\wdl_mesh_catalog.py read --tile 3_3_5_12340/northrend/11_9 --chunk 33
   ```
   Exit 0 — `normal_frame: standard-xyz`, `source_row: 3344`, all three full arrays
   `byte_identical: true` with matching SHA-256, `chunk_mcvt_byte_identical: true`,
   `chunk_mcnr_byte_identical: true`, `elapsed_ms: 307.447`.
   Log: [`mesh-catalog-read-wrath.log`](../../../output/tmp/mesh-catalog-read-wrath.log).

8. Read Alpha donor (chunk 33):
   ```
   ...\python.exe wow-viewer\data-harvester\scripts\wdl_mesh_catalog.py read --tile 0_5_3_3368/kalidar/30_23 --chunk 33
   ```
   Exit 0 — `normal_frame: alpha-xzy`, `source_row: 0`, all three full arrays and both chunk arrays
   byte-identical, `elapsed_ms: 124.108`.
   Log: [`mesh-catalog-read-alpha.log`](../../../output/tmp/mesh-catalog-read-alpha.log).

9. Verify:
   ```
   ...\python.exe wow-viewer\data-harvester\scripts\wdl_mesh_catalog.py verify --samples 3
   ```
   Exit 0 — counts `descriptors: 5, indices: 5, mcvt_chunks: 1280, mcnr_chunks: 1280,
   full_arrays: 15`; `normal_frame_samples: {"alpha-xzy": 3}`; replay
   `{"descriptor": true, "chunk": true, "rank": true}`; `elapsed_ms: 124.125`.
   Log: [`mesh-catalog-verify.log`](../../../output/tmp/mesh-catalog-verify.log).

10. Worktree check:
    ```
    git status --porcelain
    ```
    Exit 0. Before and after are identical except for the three new source/test files listed above;
    the evidence file is inside the already-untracked `specs/314-wdl-heightmap-refiner/` directory.
    After-state: [`mesh-catalog-git-status-after.txt`](../../../output/tmp/mesh-catalog-git-status-after.txt).

## Criterion → evidence

| # | Criterion | Evidence (real output) |
| --- | --- | --- |
| C1 | 545-value descriptor, dense anchors exact | Test `test_descriptor_anchors_and_digest`: shape `(545,)`, outer equals `H[::16,::16]`, inner equals `H[8::16,8::16]`, 64-hex digest. Real ingest produced 5 descriptor keys with 64-hex digests (command 9). |
| C2 | 256 chunks × 145 packed records; MCNR 145×3 | Test `test_packed_layout_matches_relationship_map`: `packed_local(72) == (8,8)`, chunk 33 vertex 72 → dense `(24,40)`, 145 unique vertices. Verify counted 1280 `mcvt` and 1280 `mcnr` arrays for 5 tiles (command 9). |
| C3 | `mcvt` absolute yards, `mcnr` grid frame ch2 up, `base_height` | `extract_chunk` stores donor `height_257` at native vertices and `round(normal*127)` clipped to i8; `base_height: 0.0` because donor `height_257` is already absolute. Test `test_extract_chunk_grid_frame_and_mask` and read reports (commands 7–8). |
| C4 | Explicit `normal_frame` on every object | Alpha rows `alpha-xzy`, Wrath row `standard-xyz` (commands 2–3); descriptor/chunk/full-array attributes asserted in `test_ingest_is_content_addressed_and_idempotent`; verify sampled `{"alpha-xzy": 3}` (command 9). This resolves Q1. |
| C5 | Keys per relationship map §5 | Descriptor `wdl/v1/native/<build>/<map>/<x>_<y>/<digest>/descriptor`; chunk `mesh/v1/<build>/<map>/<x>_<y>/<chunk>/{mcvt,mcnr,base_height}`; index `mesh/v1/<build>/<map>/<x>_<y>/index` (JSON KV publication record, same pattern as `wdl_store.record.json`). Key samples in command 9. Full rows additionally under `.../full/<name>` to satisfy byte-identical reads. |
| C6 | Content-addressed / idempotent | Commands 2/4 and 3/5: `written: 4→0`, `written: 1→0`, identical `tile_sha256`, replay 175 ms / 141 ms. |
| C7 | Missing donor recorded, not silently skipped | Test `test_missing_donor_store_is_recorded_as_gap`: `gaps[0]["reason"] == "store missing"` and ingest still writes the available donor. In this session the Wrath store was reachable, so its gap is recorded as *not applicable* with the real ingest in command 3. |
| C8 | Centered MAE, absolute MAE and offset reported; self excluded; ties exposed | Command 6: `centered_mae 1.3617`, `absolute_mae 651.2972`, `offset -651.2972`, `excluded_self: true`, `ambiguous_count: 1`. Test `test_rank_excludes_identity_and_exposes_ties` covers two zero-centered ties and `--include-self`. |
| C9 | Full mesh read byte-identical to source row | Commands 7–8: `height_257`, `normal_xyz`, `normal_mask` all `byte_identical: true` with equal SHA-256; chunk `mcvt`/`mcnr` byte-identical. |
| C10 | Catalog counts, key samples, normal frames, replay determinism | Command 9: counts, samples, frames and all three replay flags `true`. |
| C11 | Focused tests | Command 1: 8 passed, exit 0. |
| C12 | Write containment / no unrelated edits | All generated data under `wow-viewer/output/`; command 10 diff shows only the three new files plus the pre-existing dirty set. |

## Bounded-run rationale and residual gaps

- A full ingest would be 56 Alpha + 1,131 Northrend rows. Each tile writes 770 Zarr v3 arrays
  (descriptor + 256×3 chunk arrays + 3 full arrays) and took 34.7–52.2 s in this environment, so the
  receipt uses a deterministic subset: **4 Alpha rows and 1 Wrath row (5 tiles, 1,280 chunk rows)**.
  The remaining rows are not indexed yet; that is a capacity decision, not a correctness failure.
- A single atomic transaction over ~770 arrays deadlocked TensorStore's OCDBT scheduler; writes are
  now batched (16 arrays) with the index record as a CAS-guarded publication barrier. This is
  documented in the module and does not change the content-addressed contract.
- `rank` currently compares descriptors only; D4 transforms, integer offsets and taper calibration
  (relationship map Q3) remain a T012 concern and were not invented here.
- The operator's note about fractal generators in height and texture layers is recorded as future
  context. It is outside the T011 contract; no fractal identification or synthesis was attempted.

## PowerShell 7 replay equivalents

```powershell
$env:PYTHONPATH = "I:/parp/parp-tools/wow-viewer/data-harvester/src;I:/parp/parp-tools/wow-viewer/output/tmp/wdl-refiner-deps/packages"
$py = "I:/parp/parp-tools/wow-viewer/data-harvester/.venv/Scripts/python.exe"
$cli = "I:/parp/parp-tools/wow-viewer/data-harvester/scripts/wdl_mesh_catalog.py"
& $py -m pytest I:/parp/parp-tools/wow-viewer/data-harvester/tests/v60/test_wdl_mesh_catalog.py -q
& $py $cli ingest --limit 4 --build 0_5_3_3368
& $py $cli ingest --limit 1 --build 3_3_5_12340
& $py $cli rank --tile 0_5_3_3368/kalidar/30_23 --top 5
& $py $cli read --tile 3_3_5_12340/northrend/11_9 --chunk 33
& $py $cli verify --samples 3
```

## Correction — 2026-12-12: compact per-tile layout (S6 re-run)

**Measured negative.** The layout above wrote **12.2 GB for five tiles** (~2.44 GB/tile) for
~1.4 MB/tile of actual payload. It filled `I:` to 0 GB free and made full-corpus ingest impossible
(1,187 tiles ≈ 2.8 TB). The catalog was deleted to reclaim 12.21 GB. The WDL store
(`wdl-refiner.ocdbt`) is only 3.109 MB, so the 12.2 GB was the catalog alone.

**Root cause: per-array OCDBT metadata, not chunk payload.** A diagnostic probe
([`mesh-catalog-overhead-probe.py`](../../../output/tmp/mesh-catalog-overhead-probe.py)) wrote the
same 260,864-byte tile payload two ways into scratch OCDBT databases:

| Layout | Arrays | On-disk bytes | Overhead / array |
| --- | ---: | ---: | ---: |
| per-chunk, 1 tile | 768 | 20,606,606 | 26,491.85 B |
| per-chunk, 2 tiles | 1,536 | 80,047,838 | 51,774.81 B |
| per-chunk + full arrays, 1 tile | 771 | 21,926,410 | 28,100.58 B |
| per-tile chunk axis, 1 tile | 3 | 263,288 | 808.00 B |

The three large full arrays add only ~1.3 MB, so they are not the cause. The cost is the 768
per-chunk Zarr arrays: each array carries its own `zarr.json` and data key, and OCDBT rewrites
copy-on-write b-tree nodes as the key count grows (26.5 KB/array at 1 tile → 51.8 KB/array at 2
tiles). The real five-tile catalog's ~3.16 MB/array is the same mechanism amplified by 3,860 arrays;
the 1–2 tile probe samples the growth but does not reproduce the full 12.2 GB.

**New layout.** Three per-tile arrays with the chunk axis leading, plus the unchanged index record,
descriptor and full arrays:

| Key | Shape / type |
| --- | --- |
| `mesh/v1/<build>/<map>/<x>_<y>/mcvt` | f32[256,145] absolute yards |
| `mesh/v1/<build>/<map>/<x>_<y>/mcnr` | i8[256,145,3] grid frame, ch2 up |
| `mesh/v1/<build>/<map>/<x>_<y>/base_height` | f32[256] |
| `mesh/v1/<build>/<map>/<x>_<y>/index` | JSON KV record (unchanged, now also carries `layout` and `array_shapes`) |
| `mesh/v1/<build>/<map>/<x>_<y>/full/<name>` | unchanged |
| `wdl/v1/.../descriptor` | unchanged |

`read_tile` slices `[chunk_index]` from the per-tile arrays; `verify` counts per-tile arrays
(`mcvt_tiles`, `mcnr_tiles`, `base_height_tiles`) and reports `chunks = tiles × 256`. The public
helpers the T012 refiner imports (`DESCRIPTOR_LEN`, `RECORDS_PER_CHUNK`, `centered_mae`,
`chunk_vertices`, `descriptor_from_height`, `descriptor_key_for_tile`, `full_key`, `index_key`) are
unchanged; `chunk_key` was replaced by `mesh_array_key`.

**New size.** 16 Alpha tiles (`30_23` … `31_30`) occupy **24.352 MB** = **1.522 MB/tile**. The
five-tile equivalent is **7.61 MB**, about **1,600× smaller** than 12.2 GB. Projected full corpus:
**1.764 GB for 1,187 tiles**, which is viable.

**Files changed in this correction.** [`wdl_mesh_catalog.py`](../../../data-harvester/src/harvester/v60/wdl_mesh_catalog.py)
(913 lines), [`scripts/wdl_mesh_catalog.py`](../../../data-harvester/scripts/wdl_mesh_catalog.py)
(145 lines), [`test_wdl_mesh_catalog.py`](../../../data-harvester/tests/v60/test_wdl_mesh_catalog.py)
(270 lines), this receipt, and short notes in the T012 and S5 receipts. No other source, spec, task,
memory-bank or C# file was edited.

### Commands and exit status (all exit 0)

Run from `wow-viewer/data-harvester` with
`PYTHONPATH=src;../output/tmp/wdl-refiner-deps/packages` and the existing `.venv`.

```powershell
# Focused tests
& $py -B -m pytest -p no:cacheprovider --basetemp ../output/tmp/pytest-mesh-catalog `
    tests/v60/test_wdl_mesh_catalog.py -q

# Ingest 16 Alpha tiles, then replay
& $py -B scripts/wdl_mesh_catalog.py ingest --limit 16 --build 0_5_3_3368
& $py -B scripts/wdl_mesh_catalog.py ingest --limit 16 --build 0_5_3_3368

# Verify, read one chunk, rank the target
& $py -B scripts/wdl_mesh_catalog.py verify --samples 3
& $py -B scripts/wdl_mesh_catalog.py read --tile 0_5_3_3368/kalidar/30_23 --chunk 33
& $py -B scripts/wdl_mesh_catalog.py rank --tile 0_5_3_3368/kalidar/30_26 --top 5
```

- Focused pytest: **9 passed in 41.07 s** (was 8 passed in 506.37 s on the per-chunk layout).
- Ingest: `declared_rows: 16, written: 16, unchanged: 0`, `elapsed_ms: 6462.555`.
- Replay: `written: 0, unchanged: 16`, `elapsed_ms: 426.15`.
- Verify: `descriptors: 16, indices: 16, mcvt_tiles: 16, mcnr_tiles: 16, base_height_tiles: 16,
  chunks: 4096, full_arrays: 48`; `normal_frame_samples: {"alpha-xzy": 3}`; replay
  `{"descriptor": true, "chunk": true, "rank": true}`.
- Read `30_23` chunk 33: tile shapes `{"mcvt":[256,145],"mcnr":[256,145,3],"base_height":[256]}`,
  `mcvt_shape [145]`, `mcnr_shape [145,3]`, `base_height 0.0`; all three full arrays and both chunk
  arrays `byte_identical: true`.
- Rank `30_26`: 15 candidates, best donor `30_28` at centered MAE **20.8545 yd**, absolute
  **16.0128 yd**, offset **−14.5009 yd**, `ambiguous_count: 1`.

Logs: [`mesh-catalog-ingest-compact.log`](../../../output/tmp/mesh-catalog-ingest-compact.log),
[`mesh-catalog-reingest-compact.log`](../../../output/tmp/mesh-catalog-reingest-compact.log),
[`mesh-catalog-verify-compact.log`](../../../output/tmp/mesh-catalog-verify-compact.log),
[`mesh-catalog-read-compact.log`](../../../output/tmp/mesh-catalog-read-compact.log),
[`mesh-catalog-rank-compact.log`](../../../output/tmp/mesh-catalog-rank-compact.log).

### End-to-end chain re-run on the compact catalog

Rank-selected transfer `30_26 ← 30_28` (no explicit donor), then the S5 ADT patch on
`development_30_26.adt`:

| Gate | Value |
| --- | --- |
| Donor selection | `rank` (best of 15) |
| Match centered / absolute / offset | 20.8545 / 16.0128 / −14.5009 yd |
| Transform / offset cells | `identity` / `(0, 0)` |
| Anchor max error | **0.0 yd** |
| Perimeter max error | **0.0 yd** |
| Residual abs max / MAE | 237.2385 / 1.3566 yd |
| Height SHA-256 | `65f83bea865d77a874359e09d15565b9bbf4834420a89fac7d4a393f8b0d6917` |
| Normal SHA-256 | `c119cfc1459cbb78ae982e9178c4247ddb62f096d3ed3febcd722542824616e5` |
| Patch SHA-256 | `9bc1f36593ed5c864eb068959fd7da4715b65fd86008091c19f6d1ebd8c9d37f` |
| Two-run transfer determinism | height and patch SHA-256 identical |
| `verify` anchors / perimeter / deterministic | true / true / true |
| Shared edge (axis y, neighbor `30_27`) | 28.5687 yd |
| ADT chunks changed / kept | **256 / 0** |
| MCVT floats / MCNR bytes changed | 37,106 / 17,372 |
| Non-mesh identity | **true**, 0 violations |
| `--propose` ADT files written | **0** (both runs) |
| Output ADT SHA-256 (run A / run B) | `b85d0b09906d958168934ae6ba69e38d8b5679dd070f6e80ce2bddf89fd617c1` (identical) |
| `adt validate` | `files=1 passed=1 FAILED=0`, `chunks=266 odd=0 mcnk=256`, 2 world-model placements |

The transfer and patch commands are the same shape as
[`mesh-refiner-2026-12-11.md`](mesh-refiner-2026-12-11.md) and
[`adt-donor-patch-2026-12-11.md`](adt-donor-patch-2026-12-11.md), with `transfer-compact`,
`propose-compact` and `apply-compact` output roots. Logs:
[`mesh-refiner-transfer-compact.log`](../../../output/tmp/mesh-refiner-transfer-compact.log),
[`mesh-refiner-verify-compact.log`](../../../output/tmp/mesh-refiner-verify-compact.log).

### Criterion → evidence (correction)

| # | Criterion | Evidence |
| --- | --- | --- |
| C13 | Per-tile arrays with a chunk axis | `read` reports `mcvt [256,145]`, `mcnr [256,145,3]`, `base_height [256]`; test `test_per_tile_arrays_have_chunk_axis` slices chunk 33 and matches `extract_chunk`. |
| C14 | Index, descriptor and full arrays unchanged | `verify` counts 16 descriptors, 16 indices, 48 full arrays; `read` full arrays byte-identical. |
| C15 | `read_tile` slices; `verify` counts per-tile arrays | `read` chunk 33 byte-identical; `verify` reports `mcvt_tiles/mcnr_tiles/base_height_tiles = 16` and `chunks = 4096`. |
| C16 | Refiner-facing helpers unchanged | T012 `transfer` and `verify` ran against the compact catalog without edits to `wdl_mesh_refiner.py`. |
| C17 | Space target | 24.352 MB / 16 tiles = 1.522 MB/tile; 5-tile equivalent 7.61 MB; projected 1,187 tiles 1.764 GB. |
| C18 | Replay idempotence | `written: 0, unchanged: 16`; identical `tile_sha256` values. |
| C19 | Chain re-proven | Rank → transfer → propose → apply → validate table above; two-run ADT SHA-256 identical. |
| C20 | Focused tests | 9 passed, exit 0. |
| C21 | Write containment / no unrelated edits | All generated data under `wow-viewer/output/`; `git status --porcelain` after is the same pre-existing dirty set plus one unrelated untracked `specs/305-.../evidence/a2-test-output/` directory that appeared during the build and was left untouched. |

### Residual gaps (correction)

- The probe isolates the per-array metadata mechanism and its growth; it does not reproduce the full
  12.2 GB because OCDBT node rewrites compound with database size beyond the 1–2 tile sample.
- No runtime, visual, FPS, audio or client proof. The patched ADT was not loaded by a client or the
  viewer; `adt validate` is a structural walk.
- The ADT target is a real LK ADT at `30_26` from the reconstructed development map while the field
  is the Alpha Kalidar `30_26` transfer, exactly as in the original S5 receipt.
- The v1 transfer contract (transforms, taper, 28.0 yd threshold) still awaits operator ratification.
