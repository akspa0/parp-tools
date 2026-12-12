# Donor `height_257` → LK ADT terrain patch (S5) — 2026-12-11

**Result** · Spec 314 S5 is implemented as a bounded slice. A T012 `height_257.npy` is applied to a
real LK ADT by patching **only** the 145 MCVT floats and 448 MCNR bytes of each MCNK, behind a
propose/apply review gate. On the real run the patch changed **256/256** chunks, **37,106** MCVT
floats and **17,373** MCNR bytes, left **every** non-MCVT/MCNR byte byte-identical (0 violations),
passed `adt validate` (266 chunks, 0 odd-sized, 256 MCNK), and produced a **byte-identical** output
across two independent propose→apply runs (`49d066bd…ca64a7`). `--propose` wrote **zero** ADTs.

No runtime, visual, FPS, audio or client behaviour is claimed. No client MPQ read, harvest, training,
GPU job or operator-owned run was performed. CPU only.

## Scope boundary (operator note)

This slice is **downstream of the inference stage**. It consumes whatever 257×257 field T012 emits and
applies it byte-for-byte; it does not assume the WDL→heightmap step is deterministic. Whether that
step must be generational is a property of T010/T012 and does not change this applier.

## Files changed

New files only, plus one dispatch registration. No frozen reader/writer, Python file, spec, task or
memory-bank file was edited.

- Core support class: [`WdlDonorAdtPatchSupport.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/WdlDonorAdtPatchSupport.cs) (677 lines)
- CLI command: [`WdlDonorPatchCommand.cs`](../../../tools/converter/WowViewer.Tool.Converter/WdlDonorPatchCommand.cs) (238 lines)
- Focused tests: [`WdlDonorAdtPatchSupportTests.cs`](../../../tests/WowViewer.Core.Tests/WdlDonorAdtPatchSupportTests.cs) (384 lines)
- CLI registration (2 lines + 2 usage lines): [`Program.cs`](../../../tools/converter/WowViewer.Tool.Converter/Program.cs)
- This receipt.

All three new files are under the ~2,000-line ceiling. `WorldScene` and `ViewerApp` were not touched.

## Reuse, not fork

The byte-level write is the existing
[`MuseumPm4MapMerger.PatchTileTerrainFromHeight257`](../../../src/core/WowViewer.Core.IO/PM4Terrain/MuseumPm4MapMerger.cs:506),
which samples through
[`DonorHeight257Sampler.SampleTile`](../../../src/core/WowViewer.Core.IO/PM4Terrain/DonorHeight257Sampler.cs:219)
and preserves each chunk's own MCNK base height at `0x70`. The new class adds only the review
artifact, the non-mesh identity assertion and the determinism gate.

**NPY read path.** The CLI reads the field with the existing
[`NpyFloatArrayReader`](../../../tools/converter/WowViewer.Tool.Converter/NpyFloatArrayReader.cs:7).
That type is `internal` to `WowViewer.Tool.Converter`, and `WowViewer.Core.IO` must not reference a
tool assembly, so the core class also carries an equivalent reader
([`ReadHeight257Npy`](../../../src/core/WowViewer.Core.IO/PM4Terrain/WdlDonorAdtPatchSupport.cs:196))
with the same header rules. The real run uses `NpyFloatArrayReader`; the core reader exists so the
class is self-sufficient and testable.

## Mapping recorded in every review file

| Field | Value |
| --- | --- |
| Dense size | 257 |
| Chunks per axis | 16 |
| MCVT per chunk | 145 |
| MCNR bytes per chunk | 448 |
| Chunk index | `cx=min(floor(gx/16),15); cy=min(floor(gy/16),15); chunk_index=16*cy+cx` |
| Outer sample | `ly even: sample=(ly/2)*17+lx/2` (outer 9×9 at even/even dense nodes) |
| Inner sample | `ly odd: sample=((ly-1)/2)*17+9+(lx-1)/2` (inner 8×8 at odd/odd dense nodes) |
| MCNR byte | `normal_byte_offset(v)=mcnr_payload_start+3*v`, `v=0..144`; bytes 435..447 are padding |
| Base height | MCVT stores `donorAbsolute - sourceChunkBaseHeight`; MCNK `0x70` is never rewritten |
| Kernel | `AdtTriangles` (piecewise-linear over the 4 triangles of each 2×2 outer cell) |

## Commands and exit status

All commands run from `i:/parp/parp-tools`. Every command exited 0.

```powershell
# Build
dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug

# Focused tests
dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj `
    -c Debug --filter "FullyQualifiedName~WdlDonorAdtPatchSupport"

# Propose (writes review only, zero ADTs)
dotnet run --project wow-viewer/tools/converter/WowViewer.Tool.Converter/WowViewer.Tool.Converter.csproj `
    -c Debug --no-build -- wdl-donor-patch --propose `
    --height wow-viewer/output/wdl-refiner/mesh-refiner/transfer-a/height_257.npy `
    --adt wow-viewer/output/development_reconstructed_lk/World/Maps/development/development_30_26.adt `
    --out wow-viewer/output/wdl-refiner/adt-patch/propose-a `
    --map development --tile 30_26 `
    --match-json wow-viewer/output/wdl-refiner/mesh-refiner/transfer-a/transfer.json

# Apply (accepted review only)
dotnet run --project wow-viewer/tools/converter/WowViewer.Tool.Converter/WowViewer.Tool.Converter.csproj `
    -c Debug --no-build -- wdl-donor-patch --apply `
    --height wow-viewer/output/wdl-refiner/mesh-refiner/transfer-a/height_257.npy `
    --adt wow-viewer/output/development_reconstructed_lk/World/Maps/development/development_30_26.adt `
    --out wow-viewer/output/wdl-refiner/adt-patch/apply-a `
    --review wow-viewer/output/wdl-refiner/adt-patch/propose-a/wdl-donor-patch-review.json `
    --map development --tile 30_26 --accept

# Second identical run for determinism (propose-b → apply-b), same arguments with -b paths.

# Structural validation
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj `
    -c Debug --no-build -- adt validate `
    wow-viewer/output/wdl-refiner/adt-patch/apply-a/development_30_26.adt
```

- Build: **exit 0**, `Build succeeded. 0 Error(s)` (608 pre-existing warnings).
- Focused tests: **exit 0**, `Passed! - Failed: 0, Passed: 7, Skipped: 0, Total: 7`.
- Propose / apply / second run / validate: **exit 0**.

## Numeric results

### Inputs

| Field | Value |
| --- | --- |
| Height field | `wow-viewer/output/wdl-refiner/mesh-refiner/transfer-a/height_257.npy` |
| Height file SHA-256 | `9581a58ac961ba9df94317c85fb3f4cb1ee83e647a300f9721c9b2ee388994ea` |
| Target ADT | `wow-viewer/output/development_reconstructed_lk/World/Maps/development/development_30_26.adt` |
| Target ADT SHA-256 | `8d68b66eecb1ce50c11ad2f41cbc269cea5009b2e0511b6eb98132f07c5b7701` |
| Target ADT bytes | 465,236 |
| Donor descriptor | `wdl/v1/native/0_5_3_3368/kalidar/30_25/76be187f…5d91b/descriptor` |
| Target descriptor | `wdl/v1/native/0_5_3_3368/kalidar/30_26/65c70407…e4e94/descriptor` |
| Match centered MAE | 27.5725 yd |
| Match absolute MAE | 26.2312 yd |
| Match offset | −4.0624 yd |
| Transform / offset cells | `identity` / `(0, 0)` |

The review records the **file** SHA-256 of `height_257.npy` (`9581a58a…`). T012's `height_sha256`
(`7b7d754f…`) is a digest of the array content, not of the `.npy` container, so the two differ by
construction.

### Patch result

| Field | Value |
| --- | --- |
| Chunks changed / kept | **256 / 0** |
| MCVT floats changed | **37,106** of 37,120 |
| MCNR bytes changed | **17,373** of 114,688 |
| Non-mesh identity | **true**, 0 violations |
| Output ADT | `wow-viewer/output/wdl-refiner/adt-patch/apply-a/development_30_26.adt` |
| Output SHA-256 (run A) | `49d066bdb2329e1acf7474fc3809d151bf0a36ebbd884fa26c49715231ca64a7` |
| Output SHA-256 (run B) | `49d066bdb2329e1acf7474fc3809d151bf0a36ebbd884fa26c49715231ca64a7` |
| Output bytes | 465,236 (identical to source) |

### `adt validate`

```
files=1   passed=1   FAILED=0
ok    development_30_26.adt   chunks= 266 odd=  0 mcnk= 256  ok, 2 world-model placements
      top-level chunks: MVER MHDR MCIN MTEX MMDX MMID MWMO MWID MDDF MODF
```

### Review gate

- `--propose` wrote `wdl-donor-patch-review.json` and **0** `.adt` files (verified by directory count
  in both `propose-a` and `propose-b`).
- `--apply` without `--accept` throws `InvalidOperationException` and writes no ADT (pinned by
  `Apply_WithoutAccept_WritesNothing`).
- `--apply` re-verifies both input SHA-256 values against the review, re-runs the patch, and refuses
  to keep the output if any per-chunk after-digest differs from the review.

## Criterion to evidence (A3)

| Criterion | Actual evidence |
| --- | --- |
| Terrain-only: every non-MCVT/MCNR top-level chunk and every non-height/normal MCNK sub-chunk byte-identical | `nonMeshIdentity=true`, `nonMeshViolations=[]` on the real run; `VerifyNonMeshIdentity` walks both files chunk-by-chunk and compares every byte outside the MCVT/MCNR payloads. Pinned by `Apply_WithAccept_WritesPatchedAdtAndPreservesEveryNonMeshByte` and `VerifyNonMeshIdentity_DetectsTamperedNonMeshByte`. |
| Preserve each MCNK base height and header; never clear HoleMask | The writer passes `existingChunkBaseHeights`; the test asserts `0x70` equals the source base height and `0x3C` (HoleMask) is unchanged for all 256 chunks. |
| Never touch MH2O/MCLQ/MCLY/MCAL/MCSH/MCCV/MDDF/MODF/MTEX | Those chunks are outside the MCVT/MCNR payload ranges, so the identity walk covers them; `adt validate` reports the same top-level inventory (`MVER MHDR MCIN MTEX MMDX MMID MWMO MWID MDDF MODF`). |
| `--propose` writes zero ADTs | 0 `.adt` files under `propose-a` and `propose-b`; `Propose_WritesReviewOnlyAndNoAdt` asserts the same. |
| `--apply` writes only accepted reviews | `Apply_WithoutAccept_WritesNothing`; the real apply required `--accept`. |
| Deterministic: two runs byte-identical | Run A and run B both `49d066bd…ca64a7`; `Apply_TwoRuns_AreByteIdentical` compares full bytes. |
| Record dense→chunk→sample mapping and source/donor identities | `mapping` and `inputs` blocks in every review file; table above. |
| Review file carries match metrics | `matchCenteredMaeYd=27.5725`, `matchAbsoluteMaeYd=26.2312`, `matchOffsetYd=-4.0624`, `matchTransform=identity`, offset cells `(0,0)`; `Apply_PreservesReviewedMatchMetricsAndDescriptors` pins that apply does not drop them. |

## Proof gaps

- No runtime, visual, FPS, audio or client proof. The patched ADT was not loaded by a client or the
  viewer; `adt validate` is a structural walk, not a render.
- The target is a real LK ADT at tile `30_26` from the reconstructed development map, while the field
  is the Alpha Kalidar `30_26` transfer. The patch is byte-level and map-agnostic, so this proves the
  applier, not a semantically matched donor→target pair.
- 14 of 37,120 MCVT floats were already equal to the sampled value and therefore unchanged; that is
  expected, not a skipped chunk (all 256 chunks changed).
- The v1 transfer contract (transforms, taper, 28.0 yd threshold) still awaits operator ratification.

## Artifacts

- [Review A (apply)](../../../output/wdl-refiner/adt-patch/propose-a/wdl-donor-patch-review.json) · [Patched ADT A](../../../output/wdl-refiner/adt-patch/apply-a/development_30_26.adt)
- [Review B (apply)](../../../output/wdl-refiner/adt-patch/propose-b/wdl-donor-patch-review.json) · [Patched ADT B](../../../output/wdl-refiner/adt-patch/apply-b/development_30_26.adt)
- [Source height field](../../../output/wdl-refiner/mesh-refiner/transfer-a/height_257.npy) · [T012 transfer report](../../../output/wdl-refiner/mesh-refiner/transfer-a/transfer.json)

## Re-proof on the compact catalog — 2026-12-12

The T011 catalog was rebuilt with per-tile chunk-axis arrays (see the correction in
[`mesh-catalog-2026-12-11.md`](mesh-catalog-2026-12-11.md)). The same propose → apply → validate
chain was re-run on the compact catalog with the rank-selected `30_26 ← 30_28` transfer:
`--propose` wrote **0** ADTs; `--apply --accept` changed **256/256** chunks, **37,106** MCVT floats
and **17,372** MCNR bytes, kept `nonMeshIdentity=true` with **0** violations, and produced
`b85d0b09…fd617c1` on both runs. `adt validate` passed (`chunks=266 odd=0 mcnk=256`, 2 world-model
placements). Artifacts: [review](../../../output/wdl-refiner/adt-patch/propose-compact/wdl-donor-patch-review.json)
and [patched ADT](../../../output/wdl-refiner/adt-patch/apply-compact/development_30_26.adt).
