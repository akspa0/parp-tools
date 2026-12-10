# Receipt — Epic 311 T007–T009: self-donor anchor fix + non-vacuous proof on tile 16_40

**Date:** 2026-12-10 · **Owning spec:** Epic 311 · **Type:** §9.2 bounded runtime proof on real approved-client / original-development ADT bytes.

**Model / delegation note.** Requested delegate model `openrouter/deepseek/deepseek-v4.1-flash-1017` is unavailable in this harness; the active fallback `tencent/hy4-flash` was used. Recorded rather than implied to have been delegated.

---

## 1. What changed (T007 / T008)

- **T007** — [`ApprovedClientAdtAdapter.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/ApprovedClientAdtAdapter.cs): the anchor for **every** ledger row is now `FloorDiv(windowX, 16)` / `FloorDiv(windowY, 16)`. The forced development-tile anchor for self-donor rows was removed, along with the now-dead `ParseTileId` helper. The no-stand-in-donor guarantee is unchanged: a missing anchor ADT still throws `FileNotFoundException` / `InvalidOperationException`.
- **T008** — [`ApprovedClientAdtAdapterTests.cs`](../../../tests/WowViewer.Core.Tests/ApprovedClientAdtAdapterTests.cs): added `ResolveAndSample_SelfDonorCrossTileWindow_SamplesWindowTileNotDevelopmentTile`. It uses the real ledger row for `16_40` (`windowX=257, windowY=630` → anchor `(16,39)` ≠ development tile `(16,40)`), synthetic 256-MCNK ADTs with a globally continuous height field, and asserts both the provenance path and the sampled lattice.

**Root cause confirmed:** the ledger's `windowX`/`windowY` are absolute positions in the donor WDL field. Forcing `anchorX = devX, anchorY = devY` on self-donor rows sampled the wrong ADT for 709 of 1,095 self-donor rows.

---

## 2. Fixed parameters (runtime args, never source defaults)

| Parameter | Value |
|---|---|
| Ledger | `wow-viewer/output/tmp/three-way-real/cell-ledger-301-8303-allmaps.json` |
| Client root (3.0.1-8303, approved library) | `H:/CLIENTS/Wrath/3.X_Pre-Release_Windows_enUS_3.0.1.8303/World of Warcraft` |
| Base corpus | `wow-viewer/test_data/original_development` → `painted/` subset (see §3) |
| Staged base root (proof) | `wow-viewer/output/tmp/311-t009-base-repaired` |
| Output root (proof) | `wow-viewer/output/tmp/311-t009-nonvacuous-16_40-repaired` |
| Map / tolerance / tile | `development` / `133` yd / `16_40` |
| Ledger row | `windowX=257, windowY=630, transform=identity, exact=true, wdlDeltaYd=0, ssd=0` |
| Resolved donor anchor | `World\Maps\development\development_16_39.adt` (window tile, **not** development tile) |

---

## 3. Data preparation — flat-header ADTs in the base corpus (measured, not assumed)

The requested tile's ADTs are **not** under `test_data/original_development/World/Maps/development`. They exist only in the `painted/` and `WDT-ADT/` subsets, and all 256 MCNK headers there carry `ofsHeight=0, ofsNormal=0` while the real `TVCM`/`RNCM` subchunks sit at payload offsets 136 / 724. The byte-level writer therefore reports `no MCNK chunks, copied verbatim` and the output is byte-identical to base — a **vacuous** result. This was measured first:

```
output=81ffd38ffc3035b8c32c634448950ddfc24c53fb086c73a447a930587e26ef0b
base  =81ffd38ffc3035b8c32c634448950ddfc24c53fb086c73a447a930587e26ef0b
equal = True
```

To run the proof on the requested tile, a **staged copy under `wow-viewer/output/tmp/`** was prepared: 12 real ADTs (tiles `15..17 × 38..41`) copied from `test_data/original_development/painted`, with only the two MCNK header offset fields repaired to their actual subchunk positions (`ofsHeight=136`, `ofsNormal=724`). No source file, frozen reader/writer, or test-data file was modified; no synthetic terrain was introduced. The repair is a byte-level header fix on a staged copy, not a `LkAdtReader`→`LkAdtWriter` round-trip.

---

## 4. Commands run (exact, with exit codes and real output)

All commands run from `i:/parp/parp-tools` (cmd.exe; PowerShell 7 used for staging and hash checks).

### 4.1 Build
```
dotnet build wow-viewer/WowViewer.slnx -c Debug
```
**Exit 0.** `Build succeeded.` / `624 Warning(s)` / `0 Error(s)` (warnings are pre-existing NU1902/CS8600/xUnit analyzer noise, unrelated to this slice).

### 4.2 Focused tests (fixed code)
```
dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~ApprovedClientAdtAdapter"
```
**Exit 0.** `Passed!  - Failed: 0, Passed: 11, Skipped: 0, Total: 11, Duration: 212 ms - WowViewer.Core.Tests.dll (net10.0)`

### 4.3 Non-vacuity control — regression test against the OLD anchor
The anchor lines were temporarily restored to the old `selfDonor ? devX/devY : FloorDiv(...)` form, then:
```
dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~ResolveAndSample_SelfDonorCrossTileWindow"
```
**Exit 1 (expected).**
```
[xUnit.net] WowViewer.Core.Tests.ApprovedClientAdtAdapterTests.ResolveAndSample_SelfDonorCrossTileWindow_SamplesWindowTileNotDevelopmentTile [FAIL]
 Assert.Equal() Failure: Strings differ
   Expected: ···"ld\\Maps\\development\\development_16_39.adt"
   Actual:   ···"ld\\Maps\\development\\development_16_40.adt"
Failed!  - Failed: 1, Passed: 0, Skipped: 0, Total: 1
```
The fix was then restored and §4.2 re-run green. The test is therefore non-vacuous.

### 4.4 Stage the base root (real ADTs + header repair)
```
powershell -NoProfile -Command "$src='wow-viewer/test_data/original_development/painted'; $dst='wow-viewer/output/tmp/311-t009-base/World/Maps/development'; New-Item -ItemType Directory -Force -Path $dst | Out-Null; foreach($ty in 38..41){ foreach($tx in 15..17){ $n='development_{0}_{1}.adt' -f $tx,$ty; Copy-Item (Join-Path $src $n) (Join-Path $dst $n) -Force } }; $wd='wow-viewer/test_data/development/World/Maps/development'; foreach($e in @('wdt','wdl')){ Copy-Item (Join-Path $wd ('development.'+$e)) (Join-Path $dst ('development.'+$e)) -Force }"
```
**Exit 0.** `staged files = 14` (12 ADTs + `development.wdt` + `development.wdl`).

```
powershell -NoProfile -Command "$src='wow-viewer/output/tmp/311-t009-base/World/Maps/development'; $dst='wow-viewer/output/tmp/311-t009-base-repaired/World/Maps/development'; New-Item -ItemType Directory -Force -Path $dst | Out-Null; foreach($fi in Get-ChildItem $src -Filter 'development_*.adt'){ $b=[System.IO.File]::ReadAllBytes($fi.FullName); $pos=0; while($pos+8 -le $b.Length){ $t=[System.Text.Encoding]::ASCII.GetString($b,$pos,4); $s=[BitConverter]::ToInt32($b,$pos+4); if($s -le 0){break}; if($t -in @('MCNK','KNCM') -and $s -ge 128){ $off=$pos+8; [BitConverter]::GetBytes(136).CopyTo($b,$off+0x14); [BitConverter]::GetBytes(724).CopyTo($b,$off+0x18) }; $pos+=8+$s }; [System.IO.File]::WriteAllBytes((Join-Path $dst $fi.Name),$b) }; foreach($e in @('wdt','wdl')){ Copy-Item (Join-Path $src ('development.'+$e)) (Join-Path $dst ('development.'+$e)) -Force }"
```
**Exit 0.** `repaired ADTs (256 chunks each) = 12`; `16_40 repaired: ofsH=136 ofsN=724`.

### 4.5 Non-vacuous transfer (the G0 proof)
```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4-investigation donor-adt-transfer --ledger wow-viewer/output/tmp/three-way-real/cell-ledger-301-8303-allmaps.json --client-root "H:/CLIENTS/Wrath/3.X_Pre-Release_Windows_enUS_3.0.1.8303/World of Warcraft" --base wow-viewer/output/tmp/311-t009-base-repaired --out wow-viewer/output/tmp/311-t009-nonvacuous-16_40-repaired --tolerance 133 --map development --tile 16_40 --accept
```
**Exit 0.**
```
donor-adt-transfer: rows selected=1 real-donor-bytes=1 rejected=0 tiles written=1 warnings=0
  output: wow-viewer/output/tmp/311-t009-nonvacuous-16_40-repaired
  review files: 1 (decision=accept)
```
`donor-transfer-manifest.json` records `virtualPath = World\Maps\development\development_16_39.adt`, `archivePath = <loose-original-development>`, `windowX=257, windowY=630, exact=true, wdlDeltaYd=0` — the **window** tile, proving the anchor fix reached the real output path.

### 4.6 Output ≠ base (SHA-256)
```
powershell -NoProfile -Command "$o=(Get-FileHash 'wow-viewer/output/tmp/311-t009-nonvacuous-16_40-repaired/World/Maps/development/development_16_40.adt' -Algorithm SHA256).Hash.ToLowerInvariant(); $b=(Get-FileHash 'wow-viewer/output/tmp/311-t009-base-repaired/World/Maps/development/development_16_40.adt' -Algorithm SHA256).Hash.ToLowerInvariant(); 'output={0}' -f $o; 'base  ={0}' -f $b; 'DIFFERENT = {0}' -f ($o -ne $b)"
```
**Exit 0.**
```
output=dcbe56a9c3f100ddbd7f7346f73d124dd5c146f5b21d0da4ecf63241f5192de2
base  =0d7d401712127698ec75b2f7a1f1550300e523bb6fc17b9d3cd13bc97c7a4fd4
DIFFERENT = True
```
Size delta = 0 bytes (byte-level patch, no chunk insertion).

### 4.7 `adt validate`
```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll adt validate --input wow-viewer/output/tmp/311-t009-nonvacuous-16_40-repaired/World/Maps/development
```
**Exit 0.**
```
WowViewer.Tool.Inspect ADT structural validation
  files=1   passed=1   FAILED=0
  ok    development_16_40.adt              chunks= 258 odd=  0 mcnk= 256  ok, carries no placement chunks
```

### 4.8 `verify-adt-edge-continuity` (single-tile output)
```
powershell -NoProfile -Command "$m='wow-viewer/output/tmp/311-t009-nonvacuous-16_40-repaired/changed-tiles-manifest.json'; [System.IO.File]::WriteAllText($m, '{\"tiles\":[{\"tile\":\"16_40\"}]}')"
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4-investigation verify-adt-edge-continuity --dir wow-viewer/output/tmp/311-t009-nonvacuous-16_40-repaired/World/Maps/development --map development --manifest wow-viewer/output/tmp/311-t009-nonvacuous-16_40-repaired/changed-tiles-manifest.json --tolerance 0.01
```
**Exit 0.**
```
Within-tile X: edges=2160 exact=2160 max|dZ|=0.000000
Within-tile Y: edges=2160 exact=2160 max|dZ|=0.000000
Across-tile  : edges=0 exact=0 max|dZ|=0.000000
Tiles: passed=1 failed=0 loaded=1 manifestGenerated=1
WARN 16_40: no across-tile neighbour ADT found
```

### 4.9 `verify-adt-edge-continuity` with real neighbours (non-vacuous across-tile)
Four unmodified repaired base neighbours (`15_40`, `17_40`, `16_39`, `16_41`) were copied into a **copy** of the output map dir at `wow-viewer/output/tmp/311-t009-edge-with-neighbors/World/Maps/development`, then:
```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4-investigation verify-adt-edge-continuity --dir wow-viewer/output/tmp/311-t009-edge-with-neighbors/World/Maps/development --map development --manifest wow-viewer/output/tmp/311-t009-nonvacuous-16_40-repaired/changed-tiles-manifest.json --tolerance 0.01
```
**Exit 0.**
```
Within-tile X: edges=2160 exact=2160 max|dZ|=0.000000
Within-tile Y: edges=2160 exact=2160 max|dZ|=0.000000
Across-tile  : edges=576 exact=565 max|dZ|=0.000004 failMax|dZ|=0.000004
Tiles: passed=1 failed=0 loaded=5 manifestGenerated=1
```

---

## 5. Criterion → evidence table

| Criterion | Evidence (real output) | Result |
|---|---|---|
| T007: anchor derived from window for all rows | `donor-transfer-manifest.json`: `virtualPath = ...development_16_39.adt` for development tile `16_40` (window tile, not dev tile) | PASS |
| T007: no stand-in donor guarantee kept | Adapter still throws on missing anchor (observed in §3: `Self-donor ADT missing ... No stand-in donors are permitted.`); `archivePath = <loose-original-development>` is the real loose ADT | PASS |
| T008: regression test asserts window tile | New test passes (11/11); fails on old anchor with `Expected ...16_39.adt / Actual ...16_40.adt` | PASS |
| Build | `Build succeeded. 0 Error(s)` | PASS |
| Focused tests | `Passed: 11, Failed: 0` | PASS |
| G0: output ≠ base | `dcbe56a9…` vs `0d7d4017…`, `DIFFERENT = True`, size delta 0 | PASS |
| `adt validate` | `files=1 passed=1 FAILED=0`, 256 MCNK, 0 odd chunks | PASS |
| Edge continuity (within tile) | 2160/2160 exact on both axes, max\|dZ\|=0 | PASS |
| Edge continuity (across tile) | 576 edges, 565 exact, max\|dZ\|=0.000004 < 0.01 | PASS |
| Byte-level patch only | Size delta 0; no `_tex0`/`_obj0` or Cataclysm output; no `LkAdtReader`→`LkAdtWriter` round-trip | PASS |
| Write containment | All generated files under `wow-viewer/output/tmp/`; client root passed as runtime arg only | PASS |

---

## 6. Notes / residual uncertainty

- **The requested tile needed staged header repair.** The base corpus's `16_39`/`16_40` ADTs have zeroed MCNK offsets; without the staged repair the proof is vacuous (§3). The repair touches only two header offset fields on staged copies and is fully documented above. A future slice should decide whether those corpus ADTs are authoritative inputs or should be replaced by proper-header originals.
- **Builds and unit tests do NOT prove runtime, visual, FPS, audio or real-client behaviour** (AGENTS §9.2). This receipt proves byte-level structural correctness and non-vacuous terrain change only. Operator owns the live viewer confirmation.
- **Transform direction remains a derived rule.** This proof uses an `identity` row only; non-identity D4 rows were not exercised.
- **No frozen files, `WorldScene`, `ViewerApp`, or other spec's `tasks.md` were edited.** Unrelated dirty work was left untouched. No commit was made.
