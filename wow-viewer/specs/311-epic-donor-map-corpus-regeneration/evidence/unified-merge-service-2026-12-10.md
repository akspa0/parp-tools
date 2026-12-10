# Receipt — Epic 311 T021–T024: unified merge service (US2 safe crossing)

**Date:** 2026-12-10 · **Owning spec:** Epic 311 / T021–T024 · **Type:** source + focused tests + bounded real runtime proof on the 12-tile US1 harvest set.

**Model / delegation note.** Requested delegate model `openrouter/deepseek/deepseek-v4.1-flash-1017` at high reasoning effort is unavailable in this harness (no model-pinning tool is exposed). The active fallback `tencent/hy4-flash` performed all three delegated slices and the integration. Recorded rather than implied to have used the requested model. Per AGENTS §2 the work was decomposed into three disjoint sub-agent slices (A: service + schema; B: propose; C: CLI); the primary agent kept architecture, integration, conflict resolution and this receipt.

## 1. Task and premise check

T021–T024 are the US2 convergence: one owned service resolves field precedence from the US1 candidate manifests, one review file per tile covers all fields with a zero-ADT propose contract, and apply writes in a fixed byte-level order. `plan.md` carries a DRAFT/scope-freeze header, but the operator's explicit task here authorises these four tasks, so that header was treated as superseded for this scope only. No other premise was wrong. T025–T027 remain open and are **not** claimed here.

## 2. Files changed

| File | Change |
|---|---|
| [`UnifiedMergeService.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/UnifiedMergeService.cs) | NEW (938 lines) — `UnifiedFields` (28 fields), `UnifiedPrecedence.Table` + `Resolve`, `UnifiedFieldWinner`, `UnifiedApplyOptions/Result`, `ResolveFromManifests`, `FindChunk`, `ReplaceTopLevelChunk`, `Apply` with fixed stage order. Reuses `MuseumPm4MapMerger.PatchTileTerrainFromHeight257`, `FillMissingMh2oFromPm4` and `MccvMinimapBaker.BakeTileFile`. No members added to the 1,485-line merger. |
| [`ThreeWayProposal.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/ThreeWayProposal.cs) | EDIT — `AllowedFields`, `AllowedSources`, `AllowedActions` expanded to supersets. Record shapes, JSON names, `CurrentSchemaVersion`, `Validate` and serializer options unchanged; old review files still validate. |
| [`ThreeWayMergeEngine.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/ThreeWayMergeEngine.cs) | EDIT — added `UnifiedProposeOptions` + `ProposeUnified` (527 → 659 lines). No existing method edited. |
| [`UnifiedMergeSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/UnifiedMergeSupport.cs) | NEW — `merge-unified` argument parser and propose/apply runners; no source defaults for any path. |
| [`Program.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Program.cs) | EDIT — one `case "merge-unified"` registration. |
| [`UnifiedMergeServiceTests.cs`](../../../tests/WowViewer.Core.Tests/UnifiedMergeServiceTests.cs) | NEW — 16 tests. |
| [`ThreeWayMergeEngineUnifiedTests.cs`](../../../tests/WowViewer.Core.Tests/ThreeWayMergeEngineUnifiedTests.cs) | NEW — 4 tests. |
| [`UnifiedMergeSupportTests.cs`](../../../tests/WowViewer.Core.PM4.Tests/UnifiedMergeSupportTests.cs) | NEW — 7 parser tests. |

Integration fixes made by the primary agent after the slices landed: terrain lattices are resolved from the terrain manifest's own directory (US1 wrote them to a sibling root, not the field `--candidates` root); PM4 tile matching compares parsed coordinates so zero-padded `development_00_00.pm4` matches tile `0_0` without letting `0_0` match `10_0`; MCCV falls back to the proven `MccvMinimapBaker` when the base has no equal-length MCCV subchunk.

No frozen files, no `WorldScene`/`ViewerApp` members, no source file above 2,000 lines (largest new file 938). Unrelated dirty work (four spec-305 a2-output manifests, `imgui.ini`) was not touched. Nothing was staged or committed.

## 3. Commands and exit codes

All commands run from `i:/parp/parp-tools` (cmd shell).

### 3.1 Build
```
dotnet build wow-viewer/WowViewer.slnx -c Debug
```
**Exit code: 0.** `72 Warning(s), 0 Error(s)`, `Time Elapsed 00:00:09.83` (all warnings pre-existing: NU1902, CS86xx, CA2014, UI_REFERENCE_CHECK).

### 3.2 Focused tests
```
dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~UnifiedMergeService|FullyQualifiedName~ThreeWayMergeEngineUnified"
```
**Exit code: 0.** `Passed: 20, Failed: 0, Skipped: 0, Total: 20, Duration: 266 ms`.

```
dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --filter "FullyQualifiedName~UnifiedMergeSupportTests"
```
**Exit code: 0.** `Passed: 7, Failed: 0, Skipped: 0, Total: 7, Duration: 28 ms`.

### 3.3 Real 12-tile propose (zero-ADT contract)
```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll merge-unified --propose --terrain-manifest wow-viewer/output/exports/terrain-harvest-311-t015/terrain-harvest-manifest.json --field-manifest wow-viewer/output/exports/field-harvest-311-t016-t019-final/field-harvest-manifest.json --candidates wow-viewer/output/exports/field-harvest-311-t016-t019-final --base wow-viewer/test_data/original_development --out wow-viewer/output/exports/unified-merge-311-t021-t024/reviews --map development
```
**Exit code: 0.** Real output:
```
merge-unified propose: reviewFiles=12 adtFiles=0 tiles=12 warnings=0
```
On-disk scan: 12 review JSON, 0 `.adt`, 336 `pending` items, 0 `accept` items. Two runs produced byte-identical review files (asserted by `ThreeWayMergeEngineUnifiedTests`).

### 3.4 Bounded accepted set and real apply
A 2-tile accepted set (`0_0`, `13_28`) was produced by flipping 11 fields per tile (`MCVT MCNR MTEX MCCV MDDF MODF MMDX MMID MWMO MWID MH2O`) from `pending` to `accept` in a **copy** under `wow-viewer/output/exports/unified-merge-311-t021-t024/accepted/`. The 12-tile review set was not modified.

```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll merge-unified --apply --terrain-manifest wow-viewer/output/exports/terrain-harvest-311-t015/terrain-harvest-manifest.json --field-manifest wow-viewer/output/exports/field-harvest-311-t016-t019-final/field-harvest-manifest.json --candidates wow-viewer/output/exports/field-harvest-311-t016-t019-final --base wow-viewer/test_data/original_development --out wow-viewer/output/exports/unified-merge-311-t021-t024/merged-final --map development --proposals wow-viewer/output/exports/unified-merge-311-t021-t024/accepted --pm4 wow-viewer/test_data/original_development/World/Maps/development --minimap wow-viewer/output/exports/mccv_minimap_proof_full/World/Textures/Minimap
```
**Exit code: 0.** Real output:
```
merge-unified apply: accepted=22 skipped=34 written=2 tiles=2 warnings=5
winner: tile=0_0 field=MCVT source=donor decision=replaced before=n/a after=c541efa45931cde9aee47a3bccaf62c8e7eca94cebb533c9d412c7006a215107
winner: tile=0_0 field=MH2O source=pm4 decision=kept-base before=n/a after=f34256ca621dbc97ffc18e9cc36d490b75b6ef968be53900738c37ddec488163
winner: tile=0_0 field=MTEX source=donor decision=replaced before=n/a after=9d2b34d5e848327a36612c3c3ffdf9133e5ef1a29639aa02ed94d0b7f932763a
winner: tile=0_0 field=MDDF source=donor decision=replaced before=n/a after=f6a4e37d9c33ce173749e535aa9f92dae150d9c438ff724ab5c4978acf8fa01b
winner: tile=0_0 field=MCCV source=minimap decision=filled-missing before=n/a after=8bc0af08d08c512af5c93fb3e05e87aa5cef3271b96de7229f2267c27ff5a0de
winner: tile=13_28 field=MCVT source=donor decision=replaced before=n/a after=0106188248501b2c2398c8b9fa5dc0584bb60cdb888be9a25109a6ec9296432d
winner: tile=13_28 field=MH2O source=pm4 decision=kept-base before=n/a after=f048c3803ea58177e64dba75fd50dfeb1d7c7d2729112134857f9b1e2df8903e
winner: tile=13_28 field=MCCV source=minimap decision=filled-missing before=n/a after=05a37ecf17dc198dc92b2188b130363f00fc27eb164a65d6633b93b9b726b953
warning: development_00_00.pm4: no grounded MPRR liquid, MH2O not filled
warning: 0_0: MCLY/MCAL/MCSH are per-MCNK subchunks; this byte-level stage preserves them from base and defers their rewrite to the dedicated texture lane
warning: development_13_28.pm4: no grounded MPRR liquid, MH2O not filled
warning: 13_28.texture.bin: unexpected texture payload magic; MTEX skipped
warning: 13_28.objects.bin: object payload unreadable (Unable to read beyond the end of the stream.); objects skipped
```
The last two warnings are honest: `13_28.*.bin` are 4-byte magic-only candidates (no signal harvested for that tile). No surface was fabricated.

A control apply with **no** accepted proposals (Slice C verification) returned `accepted=0 skipped=336 written=0 tiles=0 warnings=0` and wrote 0 ADTs.

### 3.5 `adt validate` on merged output
```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll adt validate --input wow-viewer/output/exports/unified-merge-311-t021-t024/merged-final/World/Maps/development
```
**Exit code: 0.** Real output:
```
  files=2   passed=2   FAILED=0
  ok    development_0_0.adt                chunks= 266 odd=  2 mcnk= 256  ok, 15 world-model placements
        top-level chunks: MVER MHDR MFBO MTEX MMDX MMID MWMO MWID MDDF MODF
```
(The first invocation against the parent export root reported `files=0` because the validator scans one directory level; the ADTs are under `World/Maps/development`.)

### 3.6 Non-target byte identity
```
python wow-viewer/output/tmp/verify_unified_identity.py
```
**Exit code: 0.** Real output:
```
tile=0_0 topLevelPreservedSame=1 topLevelPreservedDiff=0 writableTopChanged=9 mcnkStructuralSame=256 mcnkStructuralDiff=0 nonTargetSubSame=256 nonTargetSubDiff=0
tile=13_28 topLevelPreservedSame=1 topLevelPreservedDiff=0 writableTopChanged=2 mcnkStructuralSame=256 mcnkStructuralDiff=0 nonTargetSubSame=256 nonTargetSubDiff=0
```
The check canonicalises byte-reversed chunk tags, compares all non-writable top-level chunk payloads by SHA-256, compares 256 MCNK structural headers per tile (offsets `0x14–0x2F`, MCCV flag `0x40` and object-table `MapObjRefs` excluded as intended changes), and compares all non-writable MCNK subchunk payloads. `writableTopChanged` counts intended insertions/replacements (MTEX/MMDX/MMID/MWMO/MWID/MDDF/MODF/MH2O/MCNK).

### 3.7 Two-run determinism
The apply command of §3.4 was repeated into `merged-final-run2`; SHA-256 of both ADTs:
```
tile=0_0 run1=7ce5b4a7f96708e87effce9c1755b3e836ee46dd2a4c09dfc8c8a0f734bee768 run2=7ce5b4a7f96708e87effce9c1755b3e836ee46dd2a4c09dfc8c8a0f734bee768 identical=True
tile=13_28 run1=9b64feb9ea851d6349a64183ea71b43ceee7aaf67c0cb5a7fa8e5bcab1a68d6f run2=9b64feb9ea851d6349a64183ea71b43ceee7aaf67c0cb5a7fa8e5bcab1a68d6f identical=True
```

## 4. Per-field winning source across the 12-tile set

From the 12 propose review files (336 proposals, 28 fields × 12 tiles). `base` = kept-base/deferred structural or no-signal field.

```
python wow-viewer/output/tmp/summarize_unified_proposals.py
tiles=12 fields=28 proposals=336
AreaId         {'base': 12}
HoleMask       {'base': 12}
MCAL           {'base': 9, 'original': 3}
MCBB           {'base': 12}
MCCV           {'minimap': 10, 'original': 2}
MCLQ           {'base': 12}
MCLV           {'base': 12}
MCLY           {'base': 9, 'original': 3}
MCMS           {'base': 12}
MCMT           {'base': 12}
MCNK-flags     {'base': 12}
MCNR           {'base': 4, 'donor': 6, 'original': 2}
MCRW           {'base': 12}
MCSE           {'base': 12}
MCSH           {'base': 9, 'original': 3}
MCVT           {'base': 4, 'donor': 6, 'original': 2}
MDDF           {'base': 7, 'original': 5}
MFBO           {'base': 12}
MH2O           {'base': 12}
MMDX           {'base': 7, 'original': 5}
MMID           {'base': 7, 'original': 5}
MODF           {'base': 7, 'original': 5}
MTEX           {'base': 9, 'original': 3}
MWID           {'base': 7, 'original': 5}
MWMO           {'base': 7, 'original': 5}
NLayers        {'base': 12}
ghost-geometry {'base': 9, 'original': 2, 'pm4': 1}
object-anchor  {'base': 7, 'original': 5}
```
This matches the operator precedence: original wins where present (3 texture, 5 object, 2 MCCV, 2 terrain tiles), donor fills the 6 missing terrain tiles, minimap fills the 10 missing MCCV tiles, and every structural field is kept from base. Museum is never a winner.

## 5. Criterion → evidence

| Criterion | Evidence | Result |
|---|---|---|
| T021 precedence table covers every signal-inventory field with keep-existing flags | `UnifiedPrecedence.Table` (28 rows); `UnifiedMergeServiceTests` | PASS — 16/16 tests; 28 fields × 12 tiles resolved |
| T022 `AllowedFields` expanded, old review files still valid | `ThreeWayProposal.cs` superset arrays; `ProposeUnified` validates all 12 files | PASS — 336/336 proposals validate |
| T023 one review file per tile, all fields, zero ADTs | §3.3 | PASS — 12 files, 28 fields each, `adtFiles=0`, 0 `.adt` on disk |
| T024 fixed byte-level write order, accepted-only | §3.4 + `Apply` stage sequence | PASS — 22 accepted → 2 ADTs; 34 skipped → 0 writes; control apply 0 accepted → 0 ADTs |
| Reuse existing byte-level helpers, no writer fork | `PatchTileTerrainFromHeight257`, `FillMissingMh2oFromPm4`, `MccvMinimapBaker.BakeTileFile` | PASS — no `LkAdtReader`→`LkAdtWriter` round-trip, no split `_tex0`/`_obj0`, no Cataclysm output |
| `adt validate` on merged output | §3.5 | PASS — 2/2 |
| Non-target fields byte-identical | §3.6 | PASS — 0 non-target top-level, 0 MCNK structural, 0 non-target subchunk diffs |
| Two-run determinism | §3.7 | PASS — 2/2 ADTs byte-identical |
| Build + focused tests | §3.1–3.2 | PASS — exit 0; 27/27 tests |

## 6. Limitations and proof boundary

- **Builds and unit tests do not prove runtime, visual, FPS, audio or real-client behaviour.** The bounded CLI runs in §3.3–§3.7 are file-level runtime proof only. Operator live-viewer confirmation remains owed (G5).
- `MCLY`/`MCAL`/`MCSH` are per-MCNK subchunks; this byte-level stage preserves them from base and emits an explicit warning. Their rewrite belongs to the dedicated texture lane (T016) and is not claimed here.
- Liquid: both sampled PM4 files have no grounded MPRR liquid, so `MH2O` was kept from base; no surface was fabricated. Era-specific MCLQ↔MH2O conversion (T026) is out of scope.
- `BeforeSha256` is `n/a` because the US1 manifests carry candidate hashes but no base-field hashes; `AfterSha256` is the real candidate hash. Full per-field lineage (T029) is out of scope.
- Only 2 of the 12 tiles have a root base ADT in the bounded source corpus; the other 10 were resolved at propose level only. The 12-tile apply is not claimed.
- T025 (structural validity check G3s), T026 (era-specific liquid), T027 (G3 gate) and all US3 tasks remain open.

## 7. Output roots

- Reviews: `wow-viewer/output/exports/unified-merge-311-t021-t024/reviews/`
- Accepted control set: `wow-viewer/output/exports/unified-merge-311-t021-t024/accepted/`
- Merged ADTs: `wow-viewer/output/exports/unified-merge-311-t021-t024/merged-final/World/Maps/development/`
- Determinism copy: `wow-viewer/output/exports/unified-merge-311-t021-t024/merged-final-run2/`
- Verifier scripts: `wow-viewer/output/tmp/verify_unified_identity.py`, `wow-viewer/output/tmp/summarize_unified_proposals.py`
