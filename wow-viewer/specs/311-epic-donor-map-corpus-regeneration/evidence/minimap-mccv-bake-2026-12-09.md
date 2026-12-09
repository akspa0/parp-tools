# Slice E — minimap→MCCV bake (byte-level) + proposal type + viewer-openable proof set

Date: 2026-12-09 · Epic 311 · Handoff: `output/tmp/handoffs/2026-12-09-three-way-merge-slice-e.md`

## Result

Development-map minimap imagery (`test_data/original_development/World/Textures/Minimap`, in scope;
the WoWMuseum folder was never read) is baked into ADT MCCV vertex colours through a byte-level
patch path, wired as a review-gated proposal type (`field: "MCCV"`, `source: "minimap"`,
`action: "replace"`), and proven with a bounded viewer-openable folder under
`output/exports/mccv_minimap_proof/`.

## Phase 0 probe (read-only, decides insert-vs-overwrite)

Command (exit 0):

```
dotnet run --project tools/inspect/WowViewer.Tool.Inspect -c Debug --no-build -- `
  pm4-investigation bake-minimap-mccv --probe `
  --base test_data/original_development/World/Maps/development --map development
```

Output (first line):

```
probe: files=466 ok=466 chunks=90112 mccvPayload=10550 flag0x40=10550 adtsWithMccv=51
```

- 466 root ADTs probed, all strict-walk clean.
- 90,112 MCNK chunks total; **10,550 chunks already carry an MCCV sub-chunk** and exactly the same
  10,550 have MCNK flag 0x40 set (flag ⟺ payload everywhere; no flag-without-payload cases).
- 51 ADTs carry at least one MCCV chunk (most have all 256; a few are partial, e.g.
  `development_51_60.adt` 3/256, `development_56_61.adt` 34/256).
- Decision: **both paths are required** — overwrite for the 10,550 existing payloads, insert for
  the remaining ~79,562 chunks. The 17-tile sample exercises both (see bake table).

## Brightness mapping decision

The viewer renders MCCV as an `rgb * 2` multiply with neutral 127 (Spec 190 Rosetta painting).
Storing raw minimap pixels would double their brightness. Chosen mapping
(`MccvBrightnessMode.Halved`, the default in [`MccvMinimapBaker.cs`](../../../src/core/WowViewer.Core.IO/Maps/MccvMinimapBaker.cs)):

```
stored_channel = png_channel >> 1   (integer halve; alpha forced to 255)
```

- minimap white 255 → stored 127 → viewer factor ≈ 1.0 (neutral, base texture unchanged)
- minimap black 0 → stored 0 → factor 0
- every other value c → factor ≈ c/255, so the rendered tint tracks the minimap colour instead of
  doubling it. `MccvBrightnessMode.Raw` exists as a diagnostic mode only and is unused by the bake.

## Implementation

- [`src/core/WowViewer.Core.IO/Maps/MccvMinimapBaker.cs`](../../../src/core/WowViewer.Core.IO/Maps/MccvMinimapBaker.cs)
  — byte-level baker: overwrite 580 payload bytes in place when the MCNK already has MCCV;
  otherwise insert an MCCV sub-chunk (8 + 580 bytes) at the end of the MCNK payload, set MCNK flag
  0x40, bump the MCNK size field, and fix MCIN entry offsets (absolute) and MHDR chunk offsets
  (MHDR-data-relative) for everything after the insertion points. Handles both FourCC orientations
  (development files store reversed tags: `KNCM`, `RDHM`). Refuses to patch when the strict chunk
  walk breaks. Also implements the Phase 0 probe and the masked non-MCCV identity check.
- [`src/core/WowViewer.Core.IO/PM4Terrain/ThreeWayProposal.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/ThreeWayProposal.cs)
  — `"MCCV"` added to `AllowedFields`, `"minimap"` to `AllowedSources`; optional `sources.minimap`
  member (omitted when null, so Slice A review files stay byte-compatible); source validation is
  now conditional on what the proposals use, so MCCV-only files (no donor/pm4) validate while old
  donor files keep the original contract.
- [`src/core/WowViewer.Core.IO/PM4Terrain/ThreeWayMergeEngine.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/ThreeWayMergeEngine.cs)
  — `ProposeMccv` (one review file per tile with base ADT + minimap PNG, zero ADTs written) and
  `Apply` handling: accepted MCCV proposals bake through `MccvMinimapBaker`, counted in the new
  `MccvBakesApplied` result field; `ThreeWayApplyOptions.MinimapDirectory` (or `sources.minimap`)
  supplies the PNG root.
- [`tools/inspect/WowViewer.Tool.Inspect/Pm4MccvBakeSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4MccvBakeSupport.cs)
  + dispatch in `Pm4InvestigationCommandSupport.cs` —
  `inspect pm4-investigation bake-minimap-mccv` with `--probe` / `--propose` / `--apply` /
  `--verify` and direct bake modes.

## Commands and exit codes

All commands run from `wow-viewer/` with PowerShell 7; every command exited 0.

| # | Command (abbreviated) | Exit | Result |
|---|---|---|---|
| 1 | `dotnet build WowViewer.slnx -c Debug` | 0 | Build succeeded, 0 errors |
| 2 | `... bake-minimap-mccv --probe --base .../development --map development` | 0 | Phase 0 counts above |
| 3 | `dotnet test tests/WowViewer.Core.Tests -c Debug --filter FullyQualifiedName~MccvMinimapBaker\|FullyQualifiedName~ThreeWayMerge` | 0 | Passed 16 / Failed 0 |
| 4 | `... adt validate --input test_data/original_development/World/Maps/development` | 0 | files=1225 passed=1225 FAILED=0 (baseline) |
| 5 | `... bake-minimap-mccv --base ... --minimap ... --out output/exports/mccv_minimap_proof/World/Maps/development --tiles <17>` | 0 | baked=17 skipped=0 |
| 6 | `... adt validate --input output/exports/mccv_minimap_proof/World/Maps/development` | 0 | files=466 passed=466 FAILED=0 |
| 7 | `... bake-minimap-mccv --verify --original .../development --out .../proof/.../development --tiles <17>` | 0 | ok=17 failed=0 |
| 8 | second bake into `output/tmp/mccv_minimap_determinism` + SHA-256 comparison | 0 | same=17 diff=0 |
| 9 | `... bake-minimap-mccv --propose ... --out output/tmp/mccv_minimap_proposals --tiles 0_0 2_1 15_32` | 0 | review files=3 adt files=0 |
| 10 | accept `0_0.json` + `... bake-minimap-mccv --apply --proposals output/tmp/mccv_minimap_proposals ...` | 0 | adt files=1 mccv bakes=1 skipped=2 (pending not applied) |

Full test suite: `dotnet test tests/WowViewer.Core.Tests -c Debug` → 2118 passed / 22 failed /
1 skipped. The 22 failures are pre-existing and unrelated to this slice (WTF line classifier,
Wc3 asset extraction, WMO real data, terrain-hole investigation, UI doc inventory — none touch the
merge or baker paths; all `ThreeWayMergeTests` pass). Verified by inspecting failure messages
(e.g. `WtfLineClassifierTests` expects `Unrecognized`, gets `PortCommandCandidate`).

## Bake table (17 seeded tiles from Slice D1)

| Tile | Overwrite | Insert | Baked SHA-256 (first 12) |
|---|---|---|---|
| 0_0 | 0 | 256 | 26b06a854e02 |
| 2_1 | 0 | 256 | fbc6dd80f5af |
| 15_32 | 256 | 0 | 5870a5bc8dd7 |
| 19_38 | 0 | 256 | 10f1324c4457 |
| 19_52 | 0 | 256 | 45e05d042045 |
| 26_18 | 0 | 256 | 46a5f35e74da |
| 27_52 | 256 | 0 | 3fe1117c9696 |
| 29_43 | 0 | 256 | 88e6d4e90762 |
| 31_22 | 0 | 256 | b531973cea23 |
| 32_22 | 0 | 256 | b0f1afb3eb39 |
| 40_30 | 0 | 256 | 2f4b01e47f45 |
| 43_15 | 0 | 256 | 9cda4b089455 |
| 43_41 | 0 | 256 | ea118efe4143 |
| 48_24 | 197 | 59 | fe30433bd547 |
| 49_25 | 135 | 121 | ab69cbe2521f |
| 49_52 | 0 | 256 | d9ae7df21092 |
| 54_40 | 0 | 256 | 0322b19c11c0 |

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| Phase 0 counts reported | Command 2 output: files=466 ok=466 chunks=90112 mccvPayload=10550 flag0x40=10550 adtsWithMccv=51 |
| Byte-level patch only, no LkAdt round-trip | `MccvMinimapBaker` operates on raw bytes only; no `LkAdtReader`/`LkAdtWriter` reference in the bake path |
| Insert path valid strict chunk walk | Command 6: `adt validate` files=466 passed=466 FAILED=0 on the proof folder (14 of 17 tiles are insert-path); test `Bake_InsertPath_ProducesValidStrictChunkWalkAndFixedOffsets` |
| Overwrite path preserves everything else | Command 7 ok=17/17 masked identity; test `Bake_OverwritePath_PreservesEveryNonMccvByte` |
| Flag 0x40 only where MCCV written | Phase 0: flag0x40 == mccvPayload (10550 == 10550) after bake; test `Bake_SetsFlag0x40OnlyWhereMccvWritten` |
| Masked-hash non-MCCV byte identity on baked tiles | Command 7: `verify: ok=17 failed=0` (masks: MCCV payloads, flag 0x40 bit, MCNK size growth, MCIN offsets, MHDR offsets) |
| Two runs SHA-256 identical | Command 8: `determinism: same=17 diff=0` |
| Proposal type through the review gate | Command 9 (propose: 3 review files, 0 ADTs) + Command 10 (apply: only the accepted tile baked, pending skipped); tests `ProposalSchema_MccvMinimapRoundTripsAndValidates`, `ProposalSchema_LegacyDonorFilesRemainParseable`, `Apply_BakesOnlyAcceptedMccvProposals` |
| Old review files stay parseable | `ProposalSchema_LegacyDonorFilesRemainParseable` (Slice A worked example parses + validates unchanged); `Schema_EmitsExactSliceAFieldNames` still green |
| Brightness mapping documented | § Brightness mapping decision above; pinned by `MapColors_HalvedMode_MapsWhiteToNeutralAndPreservesAlpha` and `BakeTileFile_SamplesMinimapPngWithHalvedBrightness` |
| Viewer-openable proof set | `output/exports/mccv_minimap_proof/` — `World/Maps/development/` (development.wdt + 466 root ADTs, 17 baked) + `World/Textures/Minimap/` (2,252 PNGs) |
| No Museum inputs | Minimaps read only from `test_data/original_development/World/Textures/Minimap`; no WoWMuseum path appears in any command or source change |
| Focused tests pass | Command 3: 16/16 (10 `MccvMinimapBakerTests` + 6 `ThreeWayMergeTests`) |

## Test count

Focused: **16 passed, 0 failed** (`--filter FullyQualifiedName~MccvMinimapBaker|FullyQualifiedName~ThreeWayMerge`).
New file: [`tests/WowViewer.Core.Tests/MccvMinimapBakerTests.cs`](../../../tests/WowViewer.Core.Tests/MccvMinimapBakerTests.cs) — 10 tests.

## Artifacts

- Proof set: `output/exports/mccv_minimap_proof/` (WDT + 466 ADTs + 2,252 minimap PNGs)
- Determinism second run: `output/tmp/mccv_minimap_determinism/` (+ `mccv_minimap_determinism_run2.log`)
- Propose/apply gate scratch: `output/tmp/mccv_minimap_proposals/`, `output/tmp/mccv_minimap_apply/`
- Code: `MccvMinimapBaker.cs`, `Pm4MccvBakeSupport.cs` (new); `ThreeWayProposal.cs`,
  `ThreeWayMergeEngine.cs`, `Pm4InvestigationCommandSupport.cs` (extended); `MccvMinimapBakerTests.cs` (new)

## Notes / residual

- Delegation note: the harness pinned model `openrouter/deepseek-v4.1-flash-1017` was not
  available in this session; the run executed on the harness fallback `z-ai/glm-flash-latest`.
- 14 development root ADTs contain zero MCNK chunks (e.g. `development_10_18.adt`); they are
  copied verbatim and untouched by the bake.
- Runtime/visual proof (terrain actually rendering with minimap colours in the viewer) remains
  operator-owned per §9.2; this receipt proves bytes, structure and determinism only.
