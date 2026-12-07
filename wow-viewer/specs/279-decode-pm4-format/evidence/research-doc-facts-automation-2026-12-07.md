# PM4 research doc-facts automation — receipt — 2026-12-07

**Type:** §9.2-style automation receipt. **Scope:** read-only on PM4/ADT/WMO/M2 source data and client roots. **Owning spec:** 279 (`FR-005`, `SC-005`).
**Model pin:** `tencent/hy4-flash` (fallback; `openrouter/deepseek/deepseek-v4.1-flash-1017` unavailable).
**Operator instruction:** update PM4 documentation automatically after each probe/driver run with new intel; facts only, no editorial.

## Question and rivals

- **Task:** make measured PM4 findings flow from §9.2 receipts into the PM4 docs automatically, idempotently and without hand editing.
- **Constraint:** no status promotion, no open questions, no next-test text, no client path, no frozen reader or UI change.

## Exact commands and exit status

All commands run from `i:/parp/parp-tools`.

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `dotnet build wow-viewer/WowViewer.slnx -c Debug --nologo -m:1` | 0 | `Build succeeded. 0 Error(s)` (568 pre-existing warnings) |
| 2 | `dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --no-build --filter "FullyQualifiedName~DocFactsUpdater" --nologo` | 0 | `Passed! - Failed: 0, Passed: 8, Skipped: 0, Total: 8` (`28/28` across `DocFactsUpdater\|ResearchHarness\|ResearchDrive`) |
| 3 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 research docs --dry-run` | 0 | `chunks: 16; rows with findings: 15; receipts missing: 0`; section printed for `wow-viewer/docs/research/pm4-format-reference.md`, no write |
| 4 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 research docs --check` | 0 | `current wow-viewer/docs/research/pm4-format-reference.md` |
| 5 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 research drive --dry-run --max-iterations 2` | 0 | `stop: no unprobed question remains; next recommendation Q02 is already probed`; `docs: skipped (--dry-run)` |
| 6 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 research status` | 0 | `37` rows, `DRIFT: none` |
| 7 | `git status --ignore-submodules -sb` | 0 | only the eight named automation files plus synced continuity docs; nothing staged or committed |

## Criterion → evidence (real output)

| Criterion | Measured output | Verdict |
|---|---|---|
| Idempotent marker replacement | first run `Changed=true, HasMarkers=false`; second run `Changed=false, HasMarkers=true`; byte-identical doc; one BEGIN and one END marker in `pm4-format-reference.md` | PASS |
| Facts-only formatting | generated section contains no `what`, `why`, `how`, `whether`, `next test`, `we believe`, `not inflated`, `open question` or `?`; measured values `1,272,221/1,272,221 = 1.0000` and `delta 0.0000` retained | PASS |
| All-chunk coverage | 16 chunk rows emitted; `MVER` row is `no probe finding recorded \| n/a \| n/a` | PASS |
| Dry-run no write | sentinel doc unchanged after `--dry-run` while result reports stale | PASS |
| Check detects stale then current | synthetic `--check` exits non-zero when stale and 0 when current; real `pm4 research docs --check` exits 0 (`current wow-viewer/docs/research/pm4-format-reference.md`) | PASS |
| Missing receipt handled | curated receipt `phase-2z-mdbh-payloads-2026-12-07.md` absent in synthetic fixture is listed in `MissingReceipts`; MDBH falls back to `no probe finding recorded` | PASS |
| Driver reports docs state | `drive --dry-run --max-iterations 2` prints `docs: skipped (--dry-run)`; live path prints `updated`/`unchanged`/`skipped (--no-docs)` | PASS |
| Managed doc synced | 16 chunks (15 rows with findings, `0` missing receipts) current in `wow-viewer/docs/research/pm4-format-reference.md`; wiki drafts untouched | PASS |

## Controls

- **Positive:** synthetic §9.2 receipt with a criterion/evidence table produces measured rows with denominators and control deltas.
- **Negative:** question words and editorial phrases in synthetic criterion cells are stripped before emission; driver-generated receipt stubs are excluded because their criterion cell is the register's next test.
- **Fixture:** missing curated receipt yields a factual fallback row and is reported, not an exception.
- **Containment:** all writes are repo-contained; no client root, GPU, training, viewer runtime or real-client proof used.

## Limitations

1. The generated section is a facts table, not a status authority; the coverage-gap register and manifest statuses are unchanged.
2. Curated chunk→receipt mapping covers the current 16 chunks; new `phase-*.md` receipts with a `**Question:**` header are discovered automatically, but a new chunk name requires a code entry.
3. Compilation and focused tests prove wiring and formatting only; the real-file numbers in the section come from the existing §9.2 receipts, not from these tests.

## Disposition

**Automation delivered; no status change.** `pm4 research docs` regenerates the managed section from receipts with `--dry-run`, `--check` and default write modes; `pm4 research drive` calls the same updater after each successful probe unless `--no-docs`, reports the docs state and includes changed docs in its opt-in commit. No status in the coverage-gap register is changed by this receipt.

## Write containment

Created: this receipt, `Pm4DocFactsUpdater.cs`, `Pm4DocFactsUpdaterTests.cs`. Modified: `Pm4ResearchDriveSupport.cs`, `Pm4ResearchHarnessSupport.cs`, `Program.cs` (one help line), `research-harness-README.md`, `CLI-TOOLS.md` (and `wow-viewer/docs/research/pm4-format-reference.md`, already committed in `f2da322a`, generated section only; hand-curated wiki drafts never written). No frozen reader, `MpqArchiveCatalog.cs`, `IArchiveReader.cs`, `AlphaWdtWriter.cs`, `WorldScene`, `ViewerApp`, UI, About-box, Special-Thanks or menu file was touched. Nothing was staged or committed.
