# PM4 research drive/spec — automation slice receipt (2026-12-07)

**Type:** §9.2 receipt for the Spec 279 research-driver automation slice.
**Model pin:** `tencent/hy4-flash` (fallback; `openrouter/deepseek/deepseek-v4.1-flash-1017` unavailable).
**Scope:** tooling only. The harness's report/recommend-only contract and every probe's measurement are
unchanged. No status, task, register, reference, memory-bank, UI, viewer-service or frozen reader file
was edited.

## Question and rivals

**Question:** Can the PM4 research loop (`next` -> run probe -> receipt -> manifest `probed` flag, or
emit a probe spec) run without the operator saying "do it" at each step, while keeping the harness
report-only and the probes' measurements untouched?

**Rivals:**

- (a) The loop must stay hand-driven because any automation would edit statuses or the register.
- (b) A separate orchestration layer can automate selection/execution/receipt-stub/spec emission while
  leaving statuses, the register and probe measurement untouched.

Rival (b) is the implemented position. The driver never promotes a status; the receipt disposition is a
placeholder.

## Files changed

| File | Change |
|---|---|
| [`Pm4ResearchDriveSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4ResearchDriveSupport.cs) | New orchestration layer: `drive` loop, `spec` emitter, receipt stub, manifest `probed` flag, opt-in git commit, containment. |
| [`Pm4ResearchHarnessSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4ResearchHarnessSupport.cs) | Added `drive`/`spec` dispatch, `RunSingleProbe`, `EnsureRepoContained`; made `FindRepoRoot`, `IsOpenOrPartial`, `IsClosed` internal. `RunProbes` now calls the shared containment helper (same behavior). |
| [`Pm4ResearchDriveTests.cs`](../../../tests/WowViewer.Core.PM4.Tests/Pm4ResearchDriveTests.cs) | New focused tests: spec shape, receipt-stub shape, dry-run, max-iterations, stop-on-failure, no-probe spec, no-commit, containment rejection. |
| [`research-harness-README.md`](research-harness-README.md) | New `drive`/`spec` commands, flags, stop conditions, and "what is now automated vs still hand-guided". |
| This receipt | §9.2 evidence. |

No frozen reader, `MpqArchiveCatalog.cs`, `IArchiveReader.cs`, `AlphaWdtWriter.cs`, `WorldScene`,
`ViewerApp`, UI, About-box, Special-Thanks, menu or viewer-service file was touched.

## Exact commands and exit status

| # | Command | Exit |
|---|---|---|
| 1 | `dotnet build wow-viewer/WowViewer.slnx -c Debug` | 0 (0 errors, 28 warnings — all pre-existing) |
| 2 | `dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --filter "FullyQualifiedName~ResearchDrive"` | 0 (10 passed, 0 failed) |
| 3 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 research drive --dry-run --max-iterations 2` | 0 |
| 4 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 research spec` | 0 |
| 5 | `git status --short` (scoped to named files) | 0 |

## Criterion -> evidence table

| Criterion | Evidence | Verdict |
|---|---|---|
| Build is clean | Command 1: `0 Error(s)`, `28 Warning(s)` (all pre-existing NU1902/CS/xUnit/UI-reference warnings). | PASS |
| Focused tests pass | Command 2: `Passed! - Failed: 0, Passed: 10, Skipped: 0, Total: 10`. | PASS |
| `drive --dry-run` writes nothing and reports the next action | Command 3 output: `mode: DRY RUN (no writes, no commits)`, `[1] Q07 emit-spec`, `note: dry-run: would write the probe spec (no file written)`, `stop: no implemented probe for Q07; probe spec emitted for mechanical implementation`. No `probe-spec.json` or receipt was created. | PASS |
| `spec` emits the structured probe spec for the next unregistered question | Command 4 output: JSON with `"id": "Q07"`, `"rivals"` (4), `"controls"` (4), `"expectedOutput"`, `"suggestedProbeName": "q07-remaining-mslk-0x00-bits"`, `"suggestedCommand"`, and `registration.registeredProbesEntry` (`command`, `rowId`, `invocation`, `fixtures`, `description`). | PASS |
| Receipt stub has all §9.2 sections and a placeholder disposition | Test `BuildReceiptStub_HasRequiredSectionsAndPlaceholderDisposition`: `MissingRequiredSections(stub)` is empty; `ExtractDisposition` returns `Partially answered`; stub contains `placeholder`. | PASS |
| Stop conditions work | Tests `Drive_MaxIterations_StopsAtLimit` (1 execution, `max-iterations 1`), `Drive_StopOnFailure_StopsAfterFailedProbe` (1 execution, exit 1, `--stop-on-failure`), `Drive_NoProbe_EmitsSpecAndStops` (spec written, no receipt). | PASS |
| `--no-commit` writes receipt + manifest but does not commit | Test `Drive_NoCommit_WritesReceiptAndManifestWithoutCommitting`: receipt exists, manifest contains `"probed": true`, commit field `skipped (--no-commit)`. | PASS |
| Output-root containment is enforced | Tests `EnsureRepoContained_RejectsPathOutsideRepository` and `Drive_RejectsOutputRootOutsideRepository` both throw `InvalidOperationException` for an OS-temp path. | PASS |
| No frozen/god-class/UI file modified | Command 5: only the five files above appear; no `WorldScene`, `ViewerApp`, UI, reader or `AlphaWdtWriter.cs` entry. | PASS |

### Real dry-run output (command 3, verbatim)

```text
PM4 research drive - orchestration layer (harness stays report-only)
mode: DRY RUN (no writes, no commits)
max iterations: 2

  [1] Q07 emit-spec
      spec:     i:\parp\parp-tools\wow-viewer\output\pm4-research\probe-spec.json
      note:     dry-run: would write the probe spec (no file written)
      spec json:
        {
          "schemaVersion": 1,
          "generatedBy": "pm4 research spec",
          "seed": 20261206,
          "id": "Q07",
          "question": "Remaining MSLK._0x00 bits",
          "status": "Partially answered",
          "priority": "Med",
          "kind": "format-question",
          "rivals": [
            "flag 1 fully shared edge",
            "flag 2 partly shared collinear",
            "flag 4 non-collinear",
            "+8 higher target"
          ],
          "nextTest": "Re-derive flag semantics from geometry: for each flag value, measure endpoint-on-target rate, collinearity within 0.1 yd, edge separation and target height delta. Positive control: flag-1 full-share set (672,246/672,246); negative: shuffled flag labels and wrong-target links. Fixtures: existing PM4 plus companion ADTs on the 29 tiles listed in external research. Read-only probe.",
          "fixtures": [
            "corpus",
            "companion-adt"
          ],
          "controls": [
            "positive: the discriminating population named in the register next test",
            "negative: shuffled labels/addresses using the manifest seed (20261206)",
            "wrong-target: repeat the measurement against a deliberately wrong target/group",
            "fixture: a zero-byte or missing companion file must not crash the probe"
          ],
          "expectedOutput": "JSON report at <output-root>/q07-remaining-mslk-0x00-bits.json with per-group counts, rates and control deltas; no status change.",
          "suggestedProbeName": "q07-remaining-mslk-0x00-bits",
          "suggestedCommand": "pm4 q07-remaining-mslk-0x00-bits --input <corpus> --output <json>",
          "suggestedReceiptPath": "research-drive-Q07-<yyyy-MM-dd>.md",
          "registration": {
            "manifestRow": "Q07",
            "registeredProbesEntry": {
              "command": "q07-remaining-mslk-0x00-bits",
              "rowId": "Q07",
              "invocation": "support-class",
              "fixtures": [
                "corpus",
                "companion-adt"
              ],
              "description": "Read-only probe for Q07: Remaining MSLK._0x00 bits"
            }
          },
          "note": "No registered read-only probe exists for this row. Implement the probe, register it in research-manifest.json, then re-run `pm4 research drive`."
        }

stop: no implemented probe for Q07; probe spec emitted for mechanical implementation
```

### Real `spec` output (command 4, verbatim)

```json
{
  "schemaVersion": 1,
  "generatedBy": "pm4 research spec",
  "seed": 20261206,
  "id": "Q07",
  "question": "Remaining MSLK._0x00 bits",
  "status": "Partially answered",
  "priority": "Med",
  "kind": "format-question",
  "rivals": [
    "flag 1 fully shared edge",
    "flag 2 partly shared collinear",
    "flag 4 non-collinear",
    "+8 higher target"
  ],
  "nextTest": "Re-derive flag semantics from geometry: for each flag value, measure endpoint-on-target rate, collinearity within 0.1 yd, edge separation and target height delta. Positive control: flag-1 full-share set (672,246/672,246); negative: shuffled flag labels and wrong-target links. Fixtures: existing PM4 plus companion ADTs on the 29 tiles listed in external research. Read-only probe.",
  "fixtures": [
    "corpus",
    "companion-adt"
  ],
  "controls": [
    "positive: the discriminating population named in the register next test",
    "negative: shuffled labels/addresses using the manifest seed (20261206)",
    "wrong-target: repeat the measurement against a deliberately wrong target/group",
    "fixture: a zero-byte or missing companion file must not crash the probe"
  ],
  "expectedOutput": "JSON report at <output-root>/q07-remaining-mslk-0x00-bits.json with per-group counts, rates and control deltas; no status change.",
  "suggestedProbeName": "q07-remaining-mslk-0x00-bits",
  "suggestedCommand": "pm4 q07-remaining-mslk-0x00-bits --input <corpus> --output <json>",
  "suggestedReceiptPath": "research-drive-Q07-<yyyy-MM-dd>.md",
  "registration": {
    "manifestRow": "Q07",
    "registeredProbesEntry": {
      "command": "q07-remaining-mslk-0x00-bits",
      "rowId": "Q07",
      "invocation": "support-class",
      "fixtures": [
        "corpus",
        "companion-adt"
      ],
      "description": "Read-only probe for Q07: Remaining MSLK._0x00 bits"
    }
  },
  "note": "No registered read-only probe exists for this row. Implement the probe, register it in research-manifest.json, then re-run `pm4 research drive`."
}
```

## Controls

- **Positive control:** the focused tests use a synthetic manifest with a registered probe and a fake
  executor, so the loop's run/receipt/manifest path is exercised without touching the real corpus.
- **Negative control:** `Drive_RejectsOutputRootOutsideRepository` and
  `EnsureRepoContained_RejectsPathOutsideRepository` pass an OS-temp path and require rejection.
- **Dry-run control:** `Drive_DryRun_WritesNothingAndAdvancesInMemory` asserts the manifest file is
  byte-identical before/after and that no output directory, spec or receipt is created.
- **No-probe control:** `Drive_NoProbe_EmitsSpecAndStops` uses an executor that throws if called,
  proving no probe runs when the recommendation has none.
- **Fixed seed:** every spec/control uses the manifest seed `20261206`.

## Limitations

- The driver's **live** probe-run + git-commit path was not exercised against a real probe in this
  slice: the current `next` recommendation (Q07) has no registered probe, so `drive` correctly stopped
  at spec emission. The live path is covered by synthetic tests with a fake executor and `--no-commit`.
- The receipt stub is not a research conclusion. It records the probe command, exit status and report
  path; it does not interpret the numbers. The disposition is a placeholder.
- Read-only probe output only: no runtime, visual, FPS, audio or real-client proof (SC-005).
- `spec` describes the measurement; it does not implement the probe. Implementing and registering the
  probe remains hand-guided.
- No status was promoted and no register/task/memory-bank file was edited.

## Disposition

**Partially answered.** The orchestration layer (`drive`/`spec`), receipt-stub writer, manifest
`probed` flag, containment and focused tests are implemented and validated by build + 10 passing tests
+ real dry-run/spec output. The live probe-run/commit path remains unexercised against a real probe
because the current next question (Q07) has no registered probe; that is the next bounded step
(implement `q07-remaining-mslk-0x00-bits`, register it, then run `drive` without `--dry-run`).
