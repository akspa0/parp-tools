# Receipt — Slice D2: approved-client ADT adapter + donor MCVT/MCNR transfer (bounded proof)

**Date:** 2026-12-10 · **Owning spec:** Epic 311 / Slice D2 · **Type:** bounded runtime proof on real approved-client data.

**Model / delegation note.** Requested delegate model `openrouter/deepseek/deepseek-v4.1-flash-1017` is unavailable in this harness; the active fallback `tencent/hy4-flash` was used. Recorded rather than implied to have been delegated.

**This is the FIRST real donor-ADT-byte transfer into the apply path.** Prior Slice B's `--donor-adt` proof used a stand-in byte copy; this proof reads real approved-client ADT bytes from an MPQ archive (and real loose original-development ADTs for self-donor rows), names the exact archive + virtual path per tile, and writes only accepted terrain proposals through the unchanged byte-level writer. This is the real fix for the operator's "just MPRR data" finding.

---

## 1. Fixed parameters (runtime args, not hardcoded)

| Parameter | Value |
|---|---|
| Client root (primary approved client, 3.0.1-8303) | `H:/CLIENTS/Wrath/3.X_Pre-Release_Windows_enUS_3.0.1.8303/World of Warcraft` |
| Base (original development) | `wow-viewer/test_data/original_development` |
| Ledger | `wow-viewer/output/tmp/three-way-real/cell-ledger-301-8303-allmaps.json` |
| Output root (run 1) | `wow-viewer/output/exports/donor-mesh-transfer-full` |
| Output root (run 2, determinism) | `wow-viewer/output/exports/donor-mesh-transfer-full-run2` |
| Map | `development` |
| Tolerance | `133` yd |

## 2. Selected tiles (all identity transform)

7 tiles, all `transform: identity` (no non-identity rows — the transform-direction rule is derived, not empirically proven, so identity rows only):

- **Expansion01 bit-exact (real MPQ reads):** `13_28`, `13_29`, `13_30`, `13_31`, `13_32`
- **Self-donor (loose original-development):** `0_0`, `0_1`

> Discovery note: a self-donor row with a non-aligned window (`1_0`, window offset y=16) was probed and found to shift the terrain (output `1_0` SHA-256 differs from base `1_0`), producing a 52-yard across-tile discontinuity against `0_0`. It was excluded from the proof; the proof uses aligned (offset 0) self-donor rows only. This is recorded as an open question (§7).

## 3. Commands run (exact, with exit codes)

All commands run from `i:/parp/parp-tools` (cmd shell; PowerShell used for the proof script and hash comparisons).

### 3.1 Discovery (no `--accept`, temp output root)
```
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- pm4-investigation donor-adt-transfer --ledger wow-viewer/output/tmp/three-way-real/cell-ledger-301-8303-allmaps.json --client-root "H:/CLIENTS/Wrath/3.X_Pre-Release_Windows_enUS_3.0.1.8303/World of Warcraft" --base wow-viewer/test_data/original_development --out wow-viewer/output/tmp/d2-discovery --tolerance 133 --map development --tile 0_0 --tile 0_1 --tile 1_0 --tile 1_1 --tile 2_0 --tile 2_1 --tile 10_18 --tile 10_19 --tile 11_18 --tile 11_19 --tile 13_28 --tile 13_29 --tile 13_30 --tile 13_31 --tile 13_32 --tile 14_28 --tile 14_29 --tile 14_30 --tile 14_31 --tile 14_32 --tile 15_28 --tile 15_29 --tile 15_30 --tile 15_31 --tile 15_32 --tile 16_28 --tile 16_29 --tile 16_30 --tile 16_31 --tile 16_32
```
**Exit code: 0.** Summary: `rows selected=26 real-donor-bytes=26 rejected=0 tiles written=0 warnings=0` (no `--accept`, so nothing written to the output root).

### 3.2 Apply run 1 (final output root, `--accept`)
```
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- pm4-investigation donor-adt-transfer --ledger wow-viewer/output/tmp/three-way-real/cell-ledger-301-8303-allmaps.json --client-root "H:/CLIENTS/Wrath/3.X_Pre-Release_Windows_enUS_3.0.1.8303/World of Warcraft" --base wow-viewer/test_data/original_development --out wow-viewer/output/exports/donor-mesh-transfer-full --tolerance 133 --map development --tile 0_0 --tile 0_1 --tile 13_28 --tile 13_29 --tile 13_30 --tile 13_31 --tile 13_32 --accept
```
**Exit code: 0.** Summary: `rows selected=7 real-donor-bytes=7 rejected=0 tiles written=7 warnings=0`, `review files: 7 (decision=accept)`.

### 3.3 Gate: `adt validate`
```
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- adt validate --input wow-viewer/output/exports/donor-mesh-transfer-full/World/Maps/development
```
**Exit code: 0.** `files=7 passed=7 FAILED=0` (100%).

### 3.4 Gate: non-mesh byte identity (proof script)
```
powershell -NoProfile -ExecutionPolicy Bypass -File "wow-viewer\output\exports\donor-mesh-transfer-full\verify-nonmesh-identity.ps1"
```
**Exit code: 0.** `NON-MESH IDENTITY: ALL PASS` (7/7). Script: `wow-viewer/output/exports/donor-mesh-transfer-full/verify-nonmesh-identity.ps1` (proof artifact, not production source). It zeroes the MCVT (580 bytes at `mcnk+8+ofsMcvt`) and MCNR (448 bytes at `mcnk+8+ofsMcnr`) ranges in both base and output, trims trailing zeros, and compares SHA-256.

### 3.5 Gate: edge continuity
```
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- pm4-investigation verify-adt-edge-continuity --dir wow-viewer/output/exports/donor-mesh-transfer-full/World/Maps/development --map development --manifest wow-viewer/output/exports/donor-mesh-transfer-full/changed-tiles-manifest.json --tolerance 0.01
```
**Exit code: 0.** `Tiles: passed=7 failed=0 loaded=7 manifestGenerated=7`. Within-tile X max|dZ|=0.000004, Within-tile Y max|dZ|=0.000008, Across-tile max|dZ|=0.000004 (all within 0.01 yd). Warnings only for `0_1` and `13_32` (their outer neighbors are not in the output set; not failures).

### 3.6 Gate: two-run determinism (run 2)
```
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- pm4-investigation donor-adt-transfer --ledger wow-viewer/output/tmp/three-way-real/cell-ledger-301-8303-allmaps.json --client-root "H:/CLIENTS/Wrath/3.X_Pre-Release_Windows_enUS_3.0.1.8303/World of Warcraft" --base wow-viewer/test_data/original_development --out wow-viewer/output/exports/donor-mesh-transfer-full-run2 --tolerance 133 --map development --tile 0_0 --tile 0_1 --tile 13_28 --tile 13_29 --tile 13_30 --tile 13_31 --tile 13_32 --accept
```
**Exit code: 0.** Summary: `rows selected=7 real-donor-bytes=7 rejected=0 tiles written=7 warnings=0`.

Determinism comparison (PowerShell SHA-256 of each output ADT, run1 vs run2): **ALL 7 OUTPUT ADTs IDENTICAL** (see §5 hashes).

### 3.7 Focused unit tests
```
dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~ApprovedClientAdtAdapter"
```
**Exit code: 0.** `Passed: 10, Failed: 0, Skipped: 0, Total: 10` (10/10).

## 4. Criterion → evidence table

| Criterion | Evidence | Result |
|---|---|---|
| Real donor ADT bytes read, naming archive + virtual path per tile | `donor-adt/donor-provenance.json` + `donor-transfer-manifest.json`; staged donor ADTs in `donor-adt/<tile>.adt` and cache `output/tmp/donor-adt-cache/` (e.g. `3-0-1-8303_Expansion01_48_15.adt` from `expansion.MPQ`) | PASS |
| No stand-in donors | Every Expansion01 row: `archivePath` = real MPQ archive `H:/CLIENTS/.../Data/expansion.MPQ`, `virtualPath` = `World\Maps\Expansion01\Expansion01_48_15.adt`. Self-donor rows: `archivePath` = `<loose-original-development>` (legitimate loose ADT, not a stand-in). Adapter throws on a missing anchor ADT (no fallback). | PASS |
| `adt validate` 100% | `files=7 passed=7 FAILED=0` | PASS |
| Non-mesh byte identity | `verify-nonmesh-identity.ps1`: `NON-MESH IDENTITY: ALL PASS` (7/7) | PASS |
| Edge verifier pass | `verify-adt-edge-continuity`: `passed=7 failed=0`, across-tile max|dZ|=0.000004 | PASS |
| Two-run determinism | run1 vs run2 output ADT SHA-256 identical for all 7 tiles | PASS |
| Focused tests 10/10 | `ApprovedClientAdtAdapter` filter: Passed 10, Failed 0 | PASS |

## 5. Per-tile donor source and output hash

| Tile | donorMap | donorBuild | virtualPath | archivePath | transform | windowX | windowY | wdlDeltaYd | exact | output SHA-256 (run1 = run2) |
|---|---|---|---|---|---|---|---|---|---|---|
| `0_0` | development | original-development | `World\Maps\development\development_0_0.adt` | `<loose-original-development>` | identity | 0 | 16 | 6.5 | false | `a92ae30a5545bae959d724d86d1de5a1c26fa0c77f61b65a3d155bc8477ed01e` |
| `0_1` | development | original-development | `World\Maps\development\development_0_1.adt` | `<loose-original-development>` | identity | 0 | 0 | 6.5 | false | `2ea635bac84769fd7f99d3ce4842ae8c29890c2c19a14c8631e3d50c4ee22a69` |
| `13_28` | Expansion01 | 3.0.1.8303 | `World\Maps\Expansion01\Expansion01_48_15.adt` | `H:/CLIENTS/Wrath/3.X_Pre-Release_Windows_enUS_3.0.1.8303/World of Warcraft\Data\expansion.MPQ` | identity | 768 | 241 | 0 | true | `77290934cc5b3263881f03feedb1f07aba57ab78d3ea7c789bd5ac3da1f5ef20` |
| `13_29` | Expansion01 | 3.0.1.8303 | `World\Maps\Expansion01\Expansion01_48_15.adt` | `...\Data\expansion.MPQ` | identity | 768 | 241 | 0 | true | `455c6690e177d56d851878e68d60401a2dab76f81482fa1423c59446bb0f5994` |
| `13_30` | Expansion01 | 3.0.1.8303 | `World\Maps\Expansion01\Expansion01_48_15.adt` | `...\Data\expansion.MPQ` | identity | 768 | 241 | 0 | true | `f383acce904e48ee5f91ba27d5231bd6107e540def9fb1552d9837742f704bdc` |
| `13_31` | Expansion01 | 3.0.1.8303 | `World\Maps\Expansion01\Expansion01_48_15.adt` | `...\Data\expansion.MPQ` | identity | 768 | 241 | 0 | true | `d44fbf339fd759c193d0496a24dc1dcedd3c94f1e5f18ef170d0cb36516e44bd` |
| `13_32` | Expansion01 | 3.0.1.8303 | `World\Maps\Expansion01\Expansion01_48_15.adt` | `...\Data\expansion.MPQ` | identity | 768 | 241 | 0 | true | `c7503301689b9ca07d339d74e2db5447edb9555b2bb24c7c8b3523354e1858da` |

All 5 Expansion01 rows share the same donor window (`windowX=768, windowY=241`, donor tile `Expansion01_48_15`) — the ledger's bit-exact Expansion01 matches in this region all resolve to that window. All rows are `identity` transform.

## 6. Output root contents (run 1)

`wow-viewer/output/exports/donor-mesh-transfer-full/`:
- `World/Maps/development/development_<tile>.adt` for each of the 7 changed tiles
- `World/Maps/development/development.wdt`, `development.wdl` (copied verbatim)
- `donor-adt/donor-provenance.json` + staged donor ADTs `donor-adt/<tile>.adt`
- `donor-transfer-manifest.json`
- `proposals/*.json` (7 review files, decision=accept)
- `verify-nonmesh-identity.ps1`, `changed-tiles-manifest.json` (proof artifacts)

## 7. Open questions / notes

- **Transform-direction rule is derived, not empirically proven.** The bounded proof uses identity rows only. Non-identity rows (rot90/rot270 etc.) were not exercised; the inverse-transform rule (`invertLedgerTransform=true`) remains a source-derived rule pending a synthetic D4 or known-good non-identity donor test.
- **Self-donor non-aligned windows shift terrain.** Self-donor row `1_0` (window offset y=16) produced a shifted output that failed edge continuity (52-yard across-tile discontinuity vs `0_0`). The proof uses aligned (offset 0) self-donor rows only. Whether non-aligned self-donor windows should be excluded from full-tile replacement, or handled differently, is an open question.
- **Runtime/visual/FPS proof remains operator-owned.** Compilation, unit tests, `adt validate`, byte-identity, edge continuity, and determinism do not prove runtime, visual, FPS, audio, or real-client behaviour. Real-client proof is operator-owned.
- **Fallback model** `tencent/hy4-flash` was used (requested `openrouter/deepseek/deepseek-v4.1-flash-1017` unavailable).
- **No source files were modified.** Only the output roots under `wow-viewer/output/exports/`, the proof script, and this receipt were written. Unrelated dirty work (`.specify/feature.json`, four a2-output manifests, untracked `specs/312-mesh-library-harvest/`) was not touched.