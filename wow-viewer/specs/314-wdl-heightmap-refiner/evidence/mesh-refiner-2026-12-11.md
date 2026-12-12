# Donor fine-detail transfer and 4×4 MCNK pack — 2026-12-11

**Result** · Spec 314 T012 is implemented as a bounded slice. An explicit matched donor
(`0_5_3_3368/Kalidar` 30_25) transfers its fine residual onto a held-out target (30_26), producing a
canonical 257×257 float32 height field, a 16-bit viewer PNG/JSON, a `(16,145)` packed MCVT patch and
its `(16,145,3)` MCNR patch. The 545 target anchors and the preview perimeter are exact (0 yd), the
output is byte-identical across two runs, and the transfer adds **zero** seam error beyond the WDL's
own edge disagreement. On the held-out target the transfer's native-vertex MAE is **3.360 yd** versus
**28.046 yd** for copying the donor, and its recomputed normals track the target's known MCNR at mean
`|dot|` **0.9611** versus **0.7940** for the donor's own MCNR.

No runtime, visual, FPS, audio or client behaviour is claimed. No client MPQ read, harvest, training,
GPU job or operator-owned run was performed. CPU only.

## Files changed

New files only; no existing source, spec, task, memory-bank or C# file was edited.

- Transfer and pack library: [`wdl_mesh_refiner.py`](../../../data-harvester/src/harvester/v60/wdl_mesh_refiner.py)
- CLI (`transfer`, `pack`, `verify`): [`scripts/wdl_mesh_refiner.py`](../../../data-harvester/scripts/wdl_mesh_refiner.py)
- Focused tests: [`test_wdl_mesh_refiner.py`](../../../data-harvester/tests/v60/test_wdl_mesh_refiner.py)
- This receipt.

Line counts: library 665, CLI 205, tests 389 — all under the ~2,000-line ceiling.

## v1 transfer contract (declared, ratification pending)

The contract is a module docstring constant block (`TRANSFER_CONTRACT`) and is echoed into every
`transfer.json`. It is **not** a new spec amendment; the operator ratifies or replaces it.

| Parameter | v1 value |
| --- | --- |
| Transforms | 8 D4 dihedral transforms (`identity`, `rot90`, `rot180`, `rot270`, `flipx`, `flipy`, `transpose`, `antitranspose`) |
| Offsets | Integer dense-cell offsets, edge-clamped to `[0, 256]` |
| Taper | Cosine over the outer 16 dense cells (`t=0` on the perimeter, `t=1` at 16 cells inward) |
| Order of operations | Warp → taper → compose → hard-restore 545 anchors → recompute normals |
| Acceptance | Centered MAE ≤ **28.0 yd** |

**Calibration derivation.** Centered MAE between adjacent Alpha Kalidar calibration descriptors in the
catalog: 30_24↔30_25 = **16.397 yd**, 30_25↔30_26 = **27.573 yd**, 30_23↔30_24 = **4.430 yd**. The
threshold is the ceiling of the maximum, `ceil(27.573) = 28.0 yd`. A donor at or below that value is
"matched". The chosen donor (30_25 → 30_26) sits at 27.573 yd, i.e. exactly the calibration maximum.

## Commands and exit status

Run from `wow-viewer/data-harvester` with
`PYTHONPATH=src;../output/tmp/wdl-refiner-deps/packages` and the existing `.venv`
(TensorStore 0.1.87 + ml_dtypes 0.7.0 wheels). All commands exited 0.

```powershell
$env:PYTHONPATH = 'src;../output/tmp/wdl-refiner-deps/packages'
$py = '.venv/Scripts/python.exe'

# Focused tests
& $py -B -m pytest -p no:cacheprovider --basetemp ../output/tmp/pytest-mesh-refiner `
    tests/v60/test_wdl_mesh_refiner.py -q

# Two identical transfers (determinism)
foreach ($run in @('transfer-a', 'transfer-b')) {
    & $py -B scripts/wdl_mesh_refiner.py transfer `
        --target-build 0_5_3_3368 --target-map Kalidar --target-x 30 --target-y 26 `
        --donor-build 0_5_3_3368 --donor-map Kalidar --donor-x 30 --donor-y 25 `
        --output "../output/wdl-refiner/mesh-refiner/$run"
}

# Reverse transfer for the shared-edge probe
& $py -B scripts/wdl_mesh_refiner.py transfer `
    --target-build 0_5_3_3368 --target-map Kalidar --target-x 30 --target-y 25 `
    --donor-build 0_5_3_3368 --donor-map Kalidar --donor-x 30 --donor-y 26 `
    --output ../output/wdl-refiner/mesh-refiner/transfer-reverse

# Verify anchors, perimeter, seam and determinism
& $py -B scripts/wdl_mesh_refiner.py verify `
    --target-build 0_5_3_3368 --target-map Kalidar --target-x 30 --target-y 25 `
    --donor-build 0_5_3_3368 --donor-map Kalidar --donor-x 30 --donor-y 26 `
    --neighbor-height ../output/wdl-refiner/mesh-refiner/transfer-a/height_257.npy `
    --neighbor-axis x --output ../output/wdl-refiner/mesh-refiner/verify-30_25

# Pack a 4x4 block from the transferred height field
& $py -B scripts/wdl_mesh_refiner.py pack `
    --height ../output/wdl-refiner/mesh-refiner/transfer-a/height_257.npy `
    --block-x 1 --block-y 1 --output ../output/wdl-refiner/mesh-refiner/pack-block-1_1

# Rank-selected donor path (no explicit donor)
& $py -B scripts/wdl_mesh_refiner.py transfer `
    --target-build 0_5_3_3368 --target-map Kalidar --target-x 30 --target-y 26 `
    --output ../output/wdl-refiner/mesh-refiner/transfer-rank
```

- Focused pytest: **22 passed**, exit 0.
- `transfer-a` / `transfer-b`: exit 0, identical digests.
- `transfer-reverse`, `verify`, `pack`, `transfer-rank`: exit 0.

## Numeric results

### Explicit transfer — target 30_26 ← donor 30_25

| Field | Value |
| --- | --- |
| Target descriptor | `wdl/v1/native/0_5_3_3368/kalidar/30_26/65c70407…e4e94` |
| Donor descriptor | `wdl/v1/native/0_5_3_3368/kalidar/30_25/76be187f…5d91b` |
| Target tile SHA-256 | `94379a8dffb2d1534889c6e1154d3381e59787c90f2b40c80f56d58433f5cac2` |
| Donor tile SHA-256 | `1b4cd1362324e9e554104df61eb148230b08506ab1860321d0028285d936955d` |
| Match centered MAE | 27.5725 yd (accepted, threshold 28.0) |
| Match absolute MAE | 26.2312 yd |
| Match offset | −4.0624 yd |
| Transform / offset cells | `identity` / `(0, 0)` |
| Anchor max error | **0.0 yd** |
| Perimeter max error | **0.0 yd** |
| Donor residual abs max / MAE | 142.2163 / 2.0480 yd |
| Height SHA-256 | `7b7d754fb32941190951c9cc981f12a30957f7510a3afc66df9d55e1daede9a7` |
| Normal SHA-256 | `738d52138274ea0528b30c93ed3949ee32ebbf0d898bc6e7790dbcdb4025f740` |
| Patch SHA-256 | `d2ca78e59986d9cf3da11732cfd5b548c28de8a8fd45b9b2327de4dde99daac5` |
| MCVT / MCNR SHA-256 | `a03a9826…8a13e5` / `4afc6631…3eff81` |
| Elapsed | 128.737 ms |

### Determinism

`transfer-a` and `transfer-b` produced byte-identical `height_257.npy` and
`patch_mcvt_16x145.npy`; both `height_sha256` and `patch_sha256` match. `verify` independently ran
the transfer twice and reported `deterministic: true`.

### Verify gates (target 30_25 ← donor 30_26)

| Gate | Value |
| --- | --- |
| `anchors_exact` | true (max error 0.0 yd) |
| `perimeter_matches_fan` | true (max error 0.0 yd) |
| `deterministic` | true |
| `shared_edge_max_yd` (axis x) | 28.0 yd |
| Height / normal SHA-256 | `6036276b…3fc3e9` / `ea28f9e5…63fc17` |

**Shared-edge interpretation.** The catalog holds five tiles and **no adjacent pair has matching WDL
edges** (measured outer/inner east-west disagreement: 30_23↔30_24 = 28/20 yd, 30_24↔30_25 = 28/51 yd,
30_25↔30_26 = 28/85 yd). The Stage 1 "21 matching native WDL edges" set therefore cannot be
reproduced from this catalog. The implemented check is generic; on the one available adjacent pair the
output seam (28.0 yd) equals the fan seam (28.0 yd) exactly, so the transfer contributes **0 yd** of
seam error and preserves whatever edge the WDL already defines.

### Held-out target error and donor-vs-target MCNR

Scored on the 33,025 native vertices of target 30_26 against its own known `height_257`:

| Predictor | MAE | RMSE |
| --- | ---: | ---: |
| Transferred output | **3.360 yd** | 12.997 yd |
| Raw donor copy (retrieved donor) | 28.046 yd | 45.258 yd |

Normals, mean `|dot|` against the target's known MCNR bytes (37,120 packed records):

| Normal source | Mean `|dot|` |
| --- | ---: |
| Recomputed from transferred height | **0.9611** |
| Donor's own MCNR | 0.7940 |

This distinguishes a retrieved donor (0.7940) from the target's known MCNR (0.9611).

### 4×4 pack — block (1, 1)

| Field | Value |
| --- | --- |
| MCVT shape | `(16, 145)` |
| MCNR shape | `(16, 145, 3)` |
| Packed records | 2,320 |
| Unique vertices | 2,113 |
| Chunk indices | 68, 69, 70, 71, 84, 85, 86, 87, 100, 101, 102, 103, 116, 117, 118, 119 |
| Packed values match dense field at native vertices | true |
| Patch SHA-256 | `100975b1b08d5580617fc480b0284b490b4700a6fe92ed395f08502faed3b010` |

### Rank-selected donor path

With no explicit donor, the T011 catalog `rank` selected 30_24 for target 30_26 at centered MAE
21.5308 yd (accepted), confirming the retrieval path.

### Viewer interchange

`tile_30_26_height_257.png` is 16-bit (`I;16`), 257×257. Sidecar:
`{"Version": 1, "Resolution": 257, "MinHeight": -48.0, "MaxHeight": 162.0, "Normalization": "per_tile"}`
— the Stage 1 interchange format, reused unchanged.

## Criterion to evidence (A3)

| Criterion | Actual evidence |
| --- | --- |
| Explicit matched donor produces a canonical 257×257 output | `transfer-a/height_257.npy` is finite float32 `(257,257)`; SHA-256 `7b7d754f…ede9a7`; match centered MAE 27.5725 yd ≤ 28.0. |
| `(16,145)` patch plus corresponding normals | `pack-block-1_1/patch_mcvt_16x145.npy` `(16,145)`, `patch_mcnr_16x145x3.npy` `(16,145,3)`, 2,320 records, 2,113 unique; packed values equal the dense field at native vertices. |
| Exact query anchors and preview perimeter agree with the fan | Anchor max error 0.0 yd; perimeter max error 0.0 yd; `verify` reports both gates true. |
| Error on a held-out donor target | 3.360 yd MAE / 12.997 yd RMSE on 33,025 native vertices versus 28.046 / 45.258 for the raw donor. |
| Distinguish retrieved donor from known target MCNR | Mean `|dot|` 0.9611 (recomputed) vs 0.7940 (donor MCNR) against target MCNR. |
| v1 contract parameters and calibration threshold | 8 D4 transforms, integer offsets, cosine taper over 16 cells, threshold 28.0 yd from calibration MAEs 16.397 / 27.573 / 4.430. |
| Determinism | Two runs byte-identical; `verify` two-run check true. |

## Proof gaps

- No runtime, visual, FPS, audio or client proof. The viewer import action remains operator-owned.
- The Stage 1 21-pair seam set is not reproducible from the 5-tile catalog; the generic seam check is
  implemented and the single available adjacent pair shows zero added seam error.
- The Wrath v16 store is external (`G:/…`) and the catalog holds one Northrend tile, so no Wrath
  donor→target pair exists in this slice; the Alpha pair is the real transfer.
- The v1 contract (transforms, offsets, taper width, 28.0 yd threshold) awaits operator ratification.

## Artifacts

- [Transfer A report](../../../output/wdl-refiner/mesh-refiner/transfer-a/transfer.json) · [height NPY](../../../output/wdl-refiner/mesh-refiner/transfer-a/height_257.npy) · [viewer PNG](../../../output/wdl-refiner/mesh-refiner/transfer-a/tile_30_26_height_257.png)
- [Transfer B report](../../../output/wdl-refiner/mesh-refiner/transfer-b/transfer.json) · [Reverse transfer](../../../output/wdl-refiner/mesh-refiner/transfer-reverse/transfer.json)
- [Verify report](../../../output/wdl-refiner/mesh-refiner/verify-30_25/verify.json)
- [Pack sidecar](../../../output/wdl-refiner/mesh-refiner/pack-block-1_1/patch.json) · [Rank-selected transfer](../../../output/wdl-refiner/mesh-refiner/transfer-rank/transfer.json)

## Re-proof on the compact catalog — 2026-12-12

The T011 catalog was rebuilt with per-tile chunk-axis arrays (see the correction in
[`mesh-catalog-2026-12-11.md`](mesh-catalog-2026-12-11.md)). The transfer path was re-run unchanged
against the compact catalog: rank selected `30_28` for target `30_26` at centered MAE **20.8545 yd**,
the transfer produced anchor and perimeter errors of **0.0 yd**, residual abs max / MAE
**237.2385 / 1.3566 yd**, height SHA-256 `65f83bea…0d6917`, normal SHA-256 `c119cfc1…4616e5`, patch
SHA-256 `9bc1f365…c9d37f`, and two runs were byte-identical. `verify` reported `anchors_exact`,
`perimeter_matches_fan` and `deterministic` all true, with a shared edge of 28.5687 yd (axis y,
neighbor `30_27`). No change to `wdl_mesh_refiner.py` was needed; the refiner-facing catalog helpers
are unchanged. Artifacts: [transfer report](../../../output/wdl-refiner/mesh-refiner/transfer-compact/transfer.json)
and [verify report](../../../output/wdl-refiner/mesh-refiner/verify-compact/verify.json).
