# Evidence — Review-gated three-way merge CLI (Slice B, Epic 311 E-05)

Date: 2026-12-09 · Slice: B (implementation + bounded real proof) · Status: evidence only; no spec status promotion, no ADT in the base corpus modified.

## 0. Model and scope notes

- Requested delegate model `openrouter/deepseek/deepseek-v4.1-flash-1017` was not available in this harness; this slice ran on the active fallback `tencent/hy4-flash` (code mode). Recorded per handoff constraint.
- Read only: `test_data/original_development/World/Maps/development` (base), `test_data/development/World/Maps/development` (PM4), the Slice A regenerated cell ledger under `output/tmp/slice-a-wdl/`, and the explicit `--donor-adt` argument. No zarr store, no WoWMuseum folder, no other client root, no GPU/billed/long run.
- The ledger's hardcoded `donorWdl` metadata field (which still names the forbidden Museum WDL) is **never read**. Donor identity comes only from explicit `--donor-build`, `--donor-map`, `--donor-archive`, `--donor-wdl` arguments.
- `--apply` gained an optional `--donor-adt` argument (and optional `--pm4-src`): the terrain byte-level writer needs a donor height lattice, which cannot be derived from the review-file schema. Without it, accepted terrain proposals are skipped with a warning rather than guessed.
- Bounded proof donor ADT is a **stand-in**: a real ADT byte copy of base tile `development_1_1.adt` placed at `output/tmp/three-way-real/donor-adt/donor_0_0.adt`. No approved-client ADT extraction was performed in this slice. This proves the byte-level mechanics only; it is not a claim of donor-map lineage.
- The real ledger row for `0_0` has no `wdlDeltaYd`/`meanAbsZd` field, so the review file emits `wdlDeltaYd: null` rather than a fabricated value. `cellSsd` is the ledger's measured `ssd` (10831.765625).
- Accepted PM4 `ghost-geometry` / `object-anchor` proposals are reported as deferred (no byte-level writer in this slice). Accepted PM4 `MH2O` fill uses the existing `MuseumPm4MapMerger` byte-level helper. No PM4 proposal ever writes raw height.

## 1. Changed files

| File | Change |
|---|---|
| `src/core/WowViewer.Core.IO/PM4Terrain/ThreeWayProposal.cs` | new — Slice A schema records, exact JSON field names, validation, deterministic serialisation (153 lines) |
| `src/core/WowViewer.Core.IO/PM4Terrain/ThreeWayMergeEngine.cs` | new — propose/apply engine; apply routes terrain through the existing byte-level writer (373 lines) |
| `src/core/WowViewer.Core.IO/PM4Terrain/MuseumPm4MapMerger.cs` | surgical addition of public `FillMissingMh2oFromPm4` reusing existing private `BuildMh2oFromMprr`/`AppendMh2o`; no writer fork |
| `tools/inspect/WowViewer.Tool.Inspect/Pm4ThreeWayMergeSupport.cs` | new — thin CLI wrapper (116 lines) |
| `tools/inspect/WowViewer.Tool.Inspect/Pm4InvestigationCommandSupport.cs` | surgical dispatch + two usage lines |
| `tests/WowViewer.Core.Tests/ThreeWayMergeTests.cs` | new — 6 focused tests (333 lines) |

No `WorldScene`/`ViewerApp` change. No source file above 2,000 lines. Unrelated dirty work was left untouched.

## 2. Commands and real output

### C1 — solution build (exit 0)

```
dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug
```

```
    610 Warning(s)
    0 Error(s)

Time Elapsed 00:00:44.08
```

### C2 — focused tests (exit 0)

```
dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~ThreeWayMerge"
```

```
Passed!  - Failed:     0, Passed:     6, Skipped:     0, Total:     6, Duration: 137 ms - WowViewer.Core.Tests.dll (net10.0)
```

An earlier run failed one assertion (`AcceptedTerrainProposals` expected 2, actual 1) because the synthetic sample review file carries one terrain proposal; the assertion was corrected to 1 and the re-run above is clean.

### C3 — bounded real `--propose` (exit 0)

```
I:/parp/parp-tools/wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.exe pm4-investigation merge-three-way --propose --base I:/parp/parp-tools/wow-viewer/test_data/original_development/World/Maps/development --pm4-src I:/parp/parp-tools/wow-viewer/test_data/development/World/Maps/development --cell-ledger I:/parp/parp-tools/wow-viewer/output/tmp/slice-a-wdl/cell-ledger-301-8303.json --donor-adt I:/parp/parp-tools/wow-viewer/output/tmp/three-way-real/donor-adt --out I:/parp/parp-tools/wow-viewer/output/tmp/three-way-real/propose-out --map development --tile 0_0 --donor-build 3.0.1.8303 --donor-map EmeraldDream --donor-archive common-2.MPQ --donor-wdl "World\Maps\EmeraldDream\EmeraldDream.wdl"
```

```
propose: review files=1 adt files=0
  review: 0_0.json
```

Review file `output/tmp/three-way-real/propose-out/0_0.json` (real output, excerpt):

```json
{
  "schemaVersion": 1,
  "map": "development",
  "sources": {
    "base": "I:/parp/parp-tools/wow-viewer/test_data/original_development/World/Maps/development",
    "pm4": "I:/parp/parp-tools/wow-viewer/test_data/development/World/Maps/development",
    "donor": {
      "clientBuild": "3.0.1.8303",
      "map": "EmeraldDream",
      "archive": "common-2.MPQ",
      "wdlVirtualPath": "World\\Maps\\EmeraldDream\\EmeraldDream.wdl"
    }
  },
  "tile": "0_0",
  "proposals": [
    {
      "id": "donor-mcv-0_0-emeralddream-3018303",
      "field": "MCVT",
      "source": "donor",
      "action": "replace",
      "evidence": {
        "cellSsd": 10831.765625,
        "wdlDeltaYd": null,
        "transform": "identity",
        "anchorResidualYd": null
      },
      "decision": "pending"
    },
    {
      "id": "donor-mcnr-0_0-emeralddream-3018303",
      "field": "MCNR",
      "source": "donor",
      "action": "replace",
      "evidence": {
        "cellSsd": 10831.765625,
        "wdlDeltaYd": null,
        "transform": "identity",
        "anchorResidualYd": null
      },
      "decision": "pending"
    }
  ]
}
```

### C4 — operator copy with `accept` (exit 0)

```
powershell -NoProfile -Command "$r='I:/parp/parp-tools/wow-viewer/output/tmp/three-way-real'; $j=Get-Content \"$r/propose-out/0_0.json\" -Raw; $j=$j -replace '\"decision\": \"pending\"','\"decision\": \"accept\"'; Set-Content -NoNewline -Encoding UTF8 \"$r/proposals/0_0.json\" $j; Select-String -Path \"$r/proposals/0_0.json\" -Pattern '\"decision\"'"
```

```
wow-viewer\output\tmp\three-way-real\proposals\0_0.json:27:      "decision": "accept"
wow-viewer\output\tmp\three-way-real\proposals\0_0.json:40:      "decision": "accept"
```

### C5 — bounded real `--apply` (exit 0)

```
I:/parp/parp-tools/wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.exe pm4-investigation merge-three-way --apply --proposals I:/parp/parp-tools/wow-viewer/output/tmp/three-way-real/proposals --base I:/parp/parp-tools/wow-viewer/test_data/original_development/World/Maps/development --out I:/parp/parp-tools/wow-viewer/output/tmp/three-way-real/apply-out --map development --donor-adt I:/parp/parp-tools/wow-viewer/output/tmp/three-way-real/donor-adt --pm4-src I:/parp/parp-tools/wow-viewer/test_data/development/World/Maps/development
```

```
apply: adt files=1 terrain proposals=2 deferred pm4=0 skipped=0
  written: development_0_0.adt
```

### C6 — `adt validate` on the applied output (exit 0)

```
I:/parp/parp-tools/wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.exe adt validate --input I:/parp/parp-tools/wow-viewer/output/tmp/three-way-real/apply-out
```

```
WowViewer.Tool.Inspect ADT structural validation
Input: I:/parp/parp-tools/wow-viewer/output/tmp/three-way-real/apply-out
  files=1   passed=1   FAILED=0

Walked strictly as offset + 8 + size, no padding assumed and no recovery attempted -
the contract a client relies on. Real ADTs have no odd-sized chunks at all.

  ok    development_0_0.adt                chunks= 259 odd=  0 mcnk= 256  ok, carries no placement chunks
        top-level chunks: MVER MHDR MFBO
```

### C7 — non-selected bytes byte-identical (exit 0)

PowerShell walk of both ADTs, zeroing each MCNK's 580 MCVT float bytes and 448 MCNR bytes before hashing:

```
baseLen=304256 outLen=304256
rawDiffBytes=218355
maskedBaseSha256=E7407C85A77C31A11A8B8FBB68E45DEF219E3353C157A1C92733D117F003AA2C
maskedOutSha256=E7407C85A77C31A11A8B8FBB68E45DEF219E3353C157A1C92733D117F003AA2C
nonTerrainIdentical=True
```

`rawDiffBytes` is confined to the masked MCVT/MCNR regions (256 chunks × up to 1028 bytes = 263,168 possible bytes); all other bytes hash identically.

### C8 — determinism and pending-only gate (exit 0)

Re-ran C3 and C5 into second output directories, and applied the unmodified `pending` review file into a third directory:

```
apply: adt files=1 terrain proposals=2 deferred pm4=0 skipped=0
  written: development_0_0.adt
propose: review files=1 adt files=0
  review: 0_0.json
apply: adt files=0 terrain proposals=0 deferred pm4=0 skipped=1
applyAdtSha1=26001E3FBD18210A13E0DC42E571F67E088D572686D7902048DC171E597A7D56
applyAdtSha2=26001E3FBD18210A13E0DC42E571F67E088D572686D7902048DC171E597A7D56
applyDeterministic=True
proposeJsonSha1=669830235F4589A9AF2415C8214ED496DBA6E1A8581F10F30E28DF5BCEBA4A24
proposeJsonSha2=669830235F4589A9AF2415C8214ED496DBA6E1A8581F10F30E28DF5BCEBA4A24
proposeDeterministic=True
pendingOutAdtCount=0
```

## 3. Criterion → evidence

| Criterion | Evidence | Result |
|---|---|---|
| Solution builds with 0 errors | C1: `0 Error(s)` | pass |
| Focused tests pass, exact count reported | C2: `Passed: 6`, `Total: 6` | pass |
| `--propose` writes zero ADTs | C3: `adt files=0`; C8: `propose: review files=1 adt files=0` | pass |
| Review file has `decision: pending` | C3 JSON: both proposals `"decision": "pending"` | pass |
| Schema field names match Slice A §3 | C2 test `Schema_EmitsExactSliceAFieldNames` (root/sources/donor/proposal/evidence property sets + Slice A worked example validated) | pass |
| `--apply` writes only accepted proposals | C5: `adt files=1` from two accepted donor proposals; C8 pending-only: `adt files=0`, `pendingOutAdtCount=0` | pass |
| Non-selected bytes byte-identical | C7: masked SHA-256 equal, `nonTerrainIdentical=True` | pass |
| Deterministic SHA-256 | C8: `applyDeterministic=True`, `proposeDeterministic=True` with real hashes | pass |
| `adt validate` passes | C6: `files=1 passed=1 FAILED=0` | pass |
| No writer fork / no re-serialisation | Terrain writes call `MuseumPm4MapMerger.PatchTileTerrainFromHeight257`; MH2O fill calls existing private helpers via one new public method on the same class | pass |
| No status promotion | No spec status, task checklist or release tag changed | pass |

## 4. Residual gaps (operator-owned / later slices)

1. Donor ADT format: the byte-level height reader assumes development-format MCNK (reversed tags, MCVT relative to chunk base). Approved-client LK ADTs need a separate adapter before real donor terrain can be applied.
2. Donor selection policy across the whole approved-client corpus is still unset (Slice A open item 2).
3. `anchorResidualYd` stays `null` until a G3 anchor passes (Slice A open item 3).
4. Accepted `ghost-geometry` / `object-anchor` PM4 proposals are deferred; they need their own byte-level writers.
5. The real ledger's `wdlDeltaYd` is absent; regenerate with the fast matcher (`wdl_cell_matcher_fast.py`, which emits `meanAbsZd`) to populate it.
