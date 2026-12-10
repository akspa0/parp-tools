# Receipt — Epic 311 T012/T013: ghost reconstruction as a low-res terrain source (2026-12-10)

**Type:** §9.2 implementation + file-based proof receipt. **Owning spec:** Epic 311. **Phase:** Foundational (Phase 2). **Tasks:** T012, T013.

**Operator direction honoured:** ghost-tile reconstruction is a **low-res terrain source** that runs before the merge and is patched through the same byte-level MCVT/MCNR path as WDL / original / PM4 MPRR terrain. It is **not** a separate output lane. No writer fork, no `LkAdtReader`→`LkAdtWriter` round-trip, no split `_tex0`/`_obj0`, no Cataclysm output.

**Model / delegation note.** Requested delegate model `openrouter/deepseek/deepseek-v4.1-flash-1017` at high reasoning effort was unavailable in this harness; the active fallback `tencent/hy4-flash` was used. No sub-agent delegation tool that can pin the requested model was exposed, so the bounded verification slice ran in the primary context. This is recorded rather than implied to have been delegated.

---

## 1. Files changed (disjoint write scope)

| File | Role |
|---|---|
| [`GhostPortalAdtTests.cs`](../../../tests/WowViewer.Core.Tests/GhostPortalAdtTests.cs) | One focused test added: `SharedByteLevelPatch_ChangesOnlyMcvtAndMcnrOnGhostLayout` proves the shared `MuseumPm4MapMerger.PatchTileTerrainFromHeight257` path patches the ghost ADT chunk layout and preserves every non-mesh byte. |
| [`tasks.md`](../tasks.md) | T012/T013 marked `[x]` with a link to this receipt. |
| This receipt | §9.2 evidence. |

**No production source changed.** `GhostPortalAdtWriter.cs`, `GhostPortalAdtSupport.cs`, `MuseumPm4MapMerger.cs` and all frozen files are untouched. No `WorldScene`/`ViewerApp` member added; no source file above ~2,000 lines. The four dirty spec-305 a2-output manifests were left untouched.

## 2. Roots, fingerprints and environment

| Item | Value |
|---|---|
| Workspace | `i:/parp/parp-tools` |
| SDK | `dotnet` 11.0.100, Debug configuration |
| PM4 corpus (runtime arg) | `wow-viewer/test_data/development/World/Maps/development` — 616 `.pm4` files |
| Byte-template base (runtime arg) | `wow-viewer/test_data/WoWMuseum/335-dev/World/Maps/development` — byte template only, **never a height source** |
| WDL (runtime arg) | `wow-viewer/test_data/original_development/World/Maps/development/development.wdl` |
| Fresh output root (T012) | `wow-viewer/output/exports/ghost_portal_adt_311_t012` — 272 files |
| Determinism root | `wow-viewer/output/exports/ghost_portal_adt_311_t012_run2` — 272 files |
| Verification script | `wow-viewer/output/tmp/verify-ghost-mcvt-mcnr.ps1` |
| Logs | `wow-viewer/output/exports/ghost_portal_adt_311_t012/logs/` |

Client roots are runtime arguments only; no machine-local client path is hardcoded in source. All generated files are under `wow-viewer/output/`.

## 3. Exact commands and exit status

All commands run from `i:/parp/parp-tools`.

1. `dotnet build wow-viewer/WowViewer.slnx -c Debug` → **exit 0**, `583 Warning(s)`, `0 Error(s)`, `Time Elapsed 00:00:23.60`.
2. `dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- pm4-investigation ghost-portal-adt --pm4-src wow-viewer/test_data/development/World/Maps/development --base wow-viewer/test_data/WoWMuseum/335-dev/World/Maps/development --out wow-viewer/output/exports/ghost_portal_adt_311_t012 --wdl wow-viewer/test_data/original_development/World/Maps/development/development.wdl --map development` → **exit 0**.
3. `... pm4-investigation ghost-portal-adt --verify --base wow-viewer/test_data/WoWMuseum/335-dev/World/Maps/development --out wow-viewer/output/exports/ghost_portal_adt_311_t012` → **exit 0**.
4. `... adt validate --input wow-viewer/output/exports/ghost_portal_adt_311_t012` → **exit 0**.
5. `... pm4-investigation ghost-portal-wdl --pm4-src wow-viewer/test_data/development/World/Maps/development --wdl wow-viewer/test_data/original_development/World/Maps/development/development.wdl` → **exit 0**.
6. `powershell -NoProfile -ExecutionPolicy Bypass -File wow-viewer/output/tmp/verify-ghost-mcvt-mcnr.ps1` → **exit 0**.
7. `dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~GhostPortalAdtTests"` → **exit 0**, `Passed: 5, Failed: 0, Total: 5`.
8. Command 2 repeated with `--out wow-viewer/output/exports/ghost_portal_adt_311_t012_run2` → **exit 0**; combined SHA-256 comparison → **exit 0**.

**Harness note:** redirecting `dotnet run` stdout to a file inside this harness produced a file-sharing exception (`The process cannot access the file ... because it is being used by another process`) even though the tool itself succeeded when run without redirection. Commands were therefore run with stdout captured by the harness and the real output written to the log files named in §2. This is a harness artifact, not a tool failure; no command result was fabricated.

## 4. Criterion → evidence table

| Criterion | Real output | Result |
|---|---|---|
| Build | `583 Warning(s)` / `0 Error(s)` / `Time Elapsed 00:00:23.60` (`build.log`) | **PASS exit 0** |
| T012 reconstruction counts | `PM4 tiles: 616`, `referenced absent tiles: 59`, `rebuilt ghost tiles: 44`, `no-geometry ghost tiles: 15`, `problem tiles: 0`, `authored neighbour anchors: 251` (`generate.log`) | **PASS 44/15/0** |
| Manifest provenance | `spec=311-G`; `heightSource=PM4 MSLK->MSPI->MSPV portal ground samples + adjacent-tile shared edges; Museum is a byte template only, never a height source`; `method=MuseumPm4MapMerger.Merge (Spec 306): CollectGhostSamples, IDW 257x257, neighbour Coons field, WriteGhostTile precedence, byte-level WriteTerrain` | **PASS — shared byte-level path recorded** |
| T013 structural validity | `files=269 passed=269 FAILED=0` (`adt-validate.log`) | **PASS 269/269** |
| T013 MCVT/MCNR present | `ghostAdts=44 mcnkChunks=11264 mcvtOk=11264 mcnrOk=11264 bad=0` (`mcvt-mcnr.log`) — 44 × 256 MCNKs, each with MCVT(580) and MCNR | **PASS 11,264/11,264** |
| T013 non-mesh bytes preserved | `non-mesh identity: tiles=44 failures=0` (`non-mesh-identity.log`); manifest `rebuiltTrue=44 nonMeshIdentityTrue=44` | **PASS 44/44** |
| T013 shared-path patchability | `SharedByteLevelPatch_ChangesOnlyMcvtAndMcnrOnGhostLayout`: `replaced=1 kept=0`, non-mesh hash unchanged, MCVT first float `0.0 → 10.0` (`focused-tests.log`, `Passed: 5`) | **PASS** |
| 15 no-geometry tiles recorded, not dropped | `noGeometryTileIds=61_0,40_19,40_21,45_28,37_29,39_29,48_29,32_38,35_38,35_47,20_48,22_49,43_49,18_50,24_50`; `noGeometryTiles=15` in manifest; `without portal geometry: 15` (`ghost-portal-wdl` output) | **PASS 15 anchor-only** |
| Two-run determinism | `run1Files=272 run2Files=272`, both `combined=72983f5bb07635c0cbfdb38d1c67703c54656943531719c248210129a18de06f`, `identical=True` (`determinism.log`) | **PASS** |

## 5. Notes and residual gaps

- The shipped merger's internal counter warns `shipped merger rebuilt 43 ghost tiles; expected 44`. One tile's computed terrain matched its byte template exactly, so `WriteGhostTile` returned `false`; `Merge` step 1 had already copied that ADT. All 44 tiles are present, validate, and pass non-mesh identity. This is the same known warning as the prior Slice G receipt.
- All 11,264 MCNR chunks declare size `435` (`mcnrDeclaredSizes=size=435:11264`). This is **pre-existing in the Museum byte template** — the base `development_15_49.adt` also declares `RNCM/435` — and is preserved byte-for-byte by the writer. The shared `WriteTerrain` writes the full 448-byte normal payload at the same offset; `adt validate` walks the declared size and passes 269/269. No new structural change was introduced by this slice.
- The output WDT is copied from the Museum byte template and declares the full map, not just the 269 ADTs in this focused proof folder.
- **Builds and unit tests are not runtime, visual, FPS, audio or real-client proof.** Live-viewer confirmation that the 44 rebuilt low-res tiles look coherent when patched into the final map remains operator-owned (G5). This receipt proves structure, byte identity and patchability only.
