# Receipt — Epic 311 T020: G2 harvest verification gate (US1)

**Date:** 2026-12-10 · **Owning spec:** Epic 311 / T020 · **Type:** bounded read-only runtime proof on the real T015–T019 harvest output roots.

**Model / delegation note.** Requested delegate model `openrouter/deepseek/deepseek-v4.1-flash-1017` at high reasoning effort is unavailable in this harness (no model-pinning tool is exposed). The active fallback `tencent/hy4-flash` performed the implementation and verification directly. Recorded rather than implied to have been delegated to the requested model.

## 1. Task and premise check

T020 is the G2 gate for US1: before US2 merge work begins, every harvest lane must be shown to have produced candidate data with non-target fields byte-identical to source. The plan's G2 pass condition is "Per-lane: non-target fields byte-identical to source"; the harvest lanes are read-only on the output ADT set and emit candidate blobs + manifests, never merged ADTs. No premise was wrong. One clarification is recorded: the two terrain roots stage no ADTs (they read source ADTs directly), so check C is vacuous there; the field root stages 12 source ADTs under `cache/`, where check C is exercised in full.

## 2. Files changed

| File | Change |
|---|---|
| [`HarvestVerificationSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/HarvestVerificationSupport.cs) | NEW (510 lines) — `verify-harvest` CLI. Four checks per root: (A) merged-ADT containment, (B) manifest hash/size integrity, (C) staged-source byte identity, (D) candidate shapes. Reads the two existing manifest formats with `JsonDocument`; reuses `FieldHarvestPayload.Sha256` and `MpqArchiveCatalog.ReadFile`. No manifest format fork, no candidate/manifest/ADT writes. |
| [`Pm4InvestigationCommandSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4InvestigationCommandSupport.cs) | EDIT — `verify-harvest` dispatch branch (after `harvest-fields`) + usage line. |

No frozen files, no `WorldScene`/`ViewerApp` members, no source file above 2,000 lines (largest new file: 510 lines). Unrelated dirty work (four spec-305 a2-output manifests, `imgui.ini`) was not touched. The negative-control copy lives under `wow-viewer/output/tmp/311-t020-negative-control/`; no harvest output root was modified.

## 3. Commands and exit codes

All commands run from `i:/parp/parp-tools` (cmd shell).

### 3.1 Build
```
dotnet build wow-viewer/WowViewer.slnx -c Debug
```
**Exit code: 0.** `583 Warning(s), 0 Error(s)`, `Time Elapsed 00:00:33.90` (first full build); incremental rebuild after the framing fix: `28 Warning(s), 0 Error(s)`, `Time Elapsed 00:00:06.73`.

### 3.2 Real G2 verification — three harvest output roots
```
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug --no-build -- pm4-investigation verify-harvest --root wow-viewer/output/exports/terrain-harvest-311-t015 --root wow-viewer/output/exports/terrain-harvest-311-t015-16_40 --root wow-viewer/output/exports/field-harvest-311-t016-t019-final --source-root wow-viewer/test_data/original_development --client-root "H:/CLIENTS/Wrath/3.X_Pre-Release_Windows_enUS_3.0.1.8303/World of Warcraft"
```
**Exit code: 0.** Real output:

```
=== root: wow-viewer/output/exports/terrain-harvest-311-t015 ===
[A] merged-adt containment: allAdt=0 stagedSourceInCache=0 mergedAdtOutsideCache=0
[A] PASS
[B] terrain candidate hashes: checks=16 mismatches=0 missing=0
[B] PASS
[C] staged-source identity: no cache directory; stagedAdt=0 (vacuous for this root)
[C] PASS
[D] terrain shapes: lattice=8 expect=264196B mcnr=8 expect=114688B shapeFailures=0
[D] PASS
--- root verdict: PASS (A_containment=True B_hashes=True C_sourceIdentity=True D_shapes=True) ---
=== root: wow-viewer/output/exports/terrain-harvest-311-t015-16_40 ===
[A] merged-adt containment: allAdt=0 stagedSourceInCache=0 mergedAdtOutsideCache=0
[A] PASS
[B] terrain candidate hashes: checks=2 mismatches=0 missing=0
[B] PASS
[C] staged-source identity: no cache directory; stagedAdt=0 (vacuous for this root)
[C] PASS
[D] terrain shapes: lattice=1 expect=264196B mcnr=1 expect=114688B shapeFailures=0
[D] PASS
--- root verdict: PASS (A_containment=True B_hashes=True C_sourceIdentity=True D_shapes=True) ---
=== root: wow-viewer/output/exports/field-harvest-311-t016-t019-final ===
[A] merged-adt containment: allAdt=12 stagedSourceInCache=12 mergedAdtOutsideCache=0
[A] PASS
[B] field candidate hashes: checks=48 mismatches=0 missing=0 sizeMismatches=0
[B] PASS
[C] staged-source identity: stagedAdt=12 checks=12 mismatches=0 unverified=0 parseFailures=0
[C] PASS
[D] field framing: checks=48 failures=0 magics=TX16/MC17/OB18/LQ19
[D] PASS
--- root verdict: PASS (A_containment=True B_hashes=True C_sourceIdentity=True D_shapes=True) ---
G2 VERDICT: PASS roots=3
```

### 3.3 Negative control — one corrupted manifest hash in a COPY
```
powershell -NoProfile -Command "$src='wow-viewer/output/exports/field-harvest-311-t016-t019-final'; $dst='wow-viewer/output/tmp/311-t020-negative-control'; if(Test-Path $dst){Remove-Item $dst -Recurse -Force}; New-Item -ItemType Directory -Path $dst -Force | Out-Null; Copy-Item (Join-Path $src 'field-harvest-manifest.json') $dst; Copy-Item (Join-Path $src 'candidates') $dst -Recurse; $m=Join-Path $dst 'field-harvest-manifest.json'; $t=[System.IO.File]::ReadAllText($m); $rx=[regex]'\"payloadSha256\":\s*\"([0-9a-f]{64})\"'; $match=$rx.Match($t); $idx=$match.Groups[1].Index; $len=$match.Groups[1].Length; $orig=$match.Groups[1].Value; $t2=$t.Substring(0,$idx) + ('0'*64) + $t.Substring($idx+$len); [System.IO.File]::WriteAllText($m,$t2,(New-Object System.Text.UTF8Encoding($false))); Write-Output ('corrupted exactly one payloadSha256: ' + $orig + ' -> all-zeros')"
```
**Exit code: 0.** `corrupted exactly one payloadSha256: 9d2b34d5e848327a36612c3c3ffdf9133e5ef1a29639aa02ed94d0b7f932763a -> all-zeros`

```
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug --no-build -- pm4-investigation verify-harvest --root wow-viewer/output/tmp/311-t020-negative-control --source-root wow-viewer/test_data/original_development --client-root "H:/CLIENTS/Wrath/3.X_Pre-Release_Windows_enUS_3.0.1.8303/World of Warcraft"
```
**Exit code: 1 (expected).** Real output:

```
=== root: wow-viewer/output/tmp/311-t020-negative-control ===
[A] merged-adt containment: allAdt=0 stagedSourceInCache=0 mergedAdtOutsideCache=0
[A] PASS
[B] FAIL hash candidates/0_0.texture.bin: manifest=0000000000000000000000000000000000000000000000000000000000000000 disk=9d2b34d5e848327a36612c3c3ffdf9133e5ef1a29639aa02ed94d0b7f932763a
[B] field candidate hashes: checks=48 mismatches=1 missing=0 sizeMismatches=0
[B] FAIL
[C] staged-source identity: no cache directory; stagedAdt=0 (vacuous for this root)
[C] PASS
[D] field framing: checks=48 failures=0 magics=TX16/MC17/OB18/LQ19
[D] PASS
--- root verdict: FAIL (A_containment=True B_hashes=False C_sourceIdentity=True D_shapes=True) ---
G2 VERDICT: FAIL roots=1
```

The verifier is non-vacuous: one wrong hash in a copied manifest flips B from PASS to FAIL and the process exit from 0 to 1, while A/C/D remain PASS.

## 4. Criterion → evidence table

| Criterion | Evidence | Result |
|---|---|---|
| G2 (a) zero merged ADTs outside staged-source cache | §3.2 [A]: terrain roots `allAdt=0`; field root `allAdt=12 stagedSourceInCache=12 mergedAdtOutsideCache=0` | PASS |
| G2 (b) every manifest payload hash matches on-disk file | §3.2 [B]: terrain `checks=16+2 mismatches=0`; field `checks=48 mismatches=0 sizeMismatches=0` | PASS |
| G2 (c) staged source ADTs byte-identical to originals | §3.2 [C]: field root `stagedAdt=12 checks=12 mismatches=0 unverified=0 parseFailures=0`; 6 `original-development_*` copies matched the loose corpus, 6 `3-0-1-8303_*` copies matched a fresh `MpqArchiveCatalog.ReadFile` from the approved client MPQ. Terrain roots stage 0 ADTs (vacuous). | PASS |
| G2 (d) candidate shapes correct | §3.2 [D]: 9 lattice files at 264,196 B (257×257×4), 9 MCNR files at 114,688 B (256×448), `shapeFailures=0`; 48 framed field payloads parse to EOF with magics `TX16`/`MC17`/`OB18`/`LQ19`, `failures=0` | PASS |
| Verifier is non-vacuous | §3.3: one corrupted hash in a copied manifest → `mismatches=1`, exit 1, B=FAIL while A/C/D=PASS | PASS |
| Verification is read-only on harvest outputs | No candidate, manifest or ADT write in `HarvestVerificationSupport.cs`; negative control writes only under `wow-viewer/output/tmp/` | PASS |
| Reuses existing helpers; no manifest fork | `FieldHarvestPayload.Sha256`, `MpqArchiveCatalog.ReadFile`; existing `terrain-harvest-manifest.json` / `field-harvest-manifest.json` read via `JsonDocument` | PASS |
| Build | §3.1 exit 0, 0 errors | PASS |

## 5. Counts summary

| Root | ADTs outside cache | Hash checks | Source-identity checks | Shape checks |
|---|---:|---:|---:|---:|
| `terrain-harvest-311-t015` | 0 | 16 | 0 (vacuous) | 16 (8 lattice + 8 MCNR) |
| `terrain-harvest-311-t015-16_40` | 0 | 2 | 0 (vacuous) | 2 (1 lattice + 1 MCNR) |
| `field-harvest-311-t016-t019-final` | 0 | 48 | 12 | 48 (framed payloads) |
| **Total** | **0** | **66** | **12** | **66** |

All 66 hash checks, 12 staged-source identity checks and 66 shape checks passed; 0 merged ADTs outside cache.

## 6. Notes / open items

- **Framing validator corrections during implementation.** The first verifier run reported 21 false framing failures: no-signal payloads are magic-only (4 B for `TX16`/`OB18`, 8 B for `LQ19` with era 0), and `FourCC.ToFileBytes()` stores `MMDX` as `XDMM` (little-endian integer bytes). The validator was corrected to accept magic-only no-signal bodies and to compare reversed FourCC ASCII; the real payloads were never modified. The final run is the one recorded in §3.2.
- **Donor source identity uses the approved client MPQ.** The 6 staged `3-0-1-8303_*` ADTs were re-read by virtual path from `expansion.MPQ` through the existing `MpqArchiveCatalog`; `--client-root` is a runtime argument, never a source default. Without it the verifier reports those rows as `unverified` and fails C rather than passing vacuously.
- **G2 is a source/byte gate, not a visual gate.** Builds and unit tests do not prove runtime, visual, FPS, audio or real-client behaviour (AGENTS §9.2). This receipt proves manifest/candidate integrity, staged-source byte identity, output containment and candidate byte shapes only. Operator owns live viewer confirmation; US2 merge gates (G3/G3s) remain separate.
- Output roots verified: `wow-viewer/output/exports/terrain-harvest-311-t015/`, `wow-viewer/output/exports/terrain-harvest-311-t015-16_40/`, `wow-viewer/output/exports/field-harvest-311-t016-t019-final/`.
