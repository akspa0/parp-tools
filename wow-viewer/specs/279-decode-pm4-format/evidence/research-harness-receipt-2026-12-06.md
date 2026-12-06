# PM4 Research Harness — build and first-run receipt — 2026-12-06

**Type:** §9.2-style implementation receipt. **Scope:** read-only harness + docs + register drift fix.
**Owning spec:** 279 (`FR-005`, `FR-006`, `SC-004`, `SC-005`). **Operator request:** "construct some sort of
automatic testing harness to dig through this further and just solve it all through analysis."

## Premise check

The request's "solve it all through analysis" premise is only partly sound. The harness automates the
**read-only investigation loop** — run all registered probes, validate §9.2 receipt shape, detect status
drift, rank the next test — but it cannot generate hypotheses, resolve the 3 operator-blocked rows
(editor screenshots, Museum fixtures, second client build / real-client proof), or prove runtime/visual
behavior. SC-005 still forbids a full-comprehension claim. This is stated in the harness README.

## Files changed

Created:
- `wow-viewer/specs/279-decode-pm4-format/evidence/research-manifest.json` — 37 register rows + 10-entry
  probe registry; seed `20261206`; 20 `format-question` rows, 17 `task` rows.
- `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/Pm4ResearchHarnessSupport.cs` — `status`, `validate`,
  `run`, `next` plus pure APIs for tests.
- `wow-viewer/tests/WowViewer.Core.PM4.Tests/Pm4ResearchHarnessTests.cs` — 9 focused tests.
- `wow-viewer/specs/279-decode-pm4-format/evidence/research-harness-README.md` — commands, schema,
  adding questions, seed rule, explicit CANNOT list.
- This receipt.

Modified:
- `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/Program.cs` — 4 lines (one dispatch case, one help line).
- `wow-viewer/specs/279-decode-pm4-format/evidence/coverage-gap-register-2026-12-06.md` — Q11 row
  Partially answered → **Resolved** (drift fix), status counts updated (Resolved 4 / Refuted 3 /
  Partially answered 16 / Open 11 / Operator-blocked 3).
- `wow-viewer/specs/279-decode-pm4-format/evidence/research-manifest.json` — Q11 status and nextTest
  synced to the register; `kind` field added to all 17 §2 task/residual rows.

## Exact commands and exit status

All commands run from `i:/parp/parp-tools`.

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `dotnet build wow-viewer/WowViewer.slnx -c Debug --nologo` | 0 | `Build succeeded.` `0 Error(s)` |
| 2 | `dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --filter "FullyQualifiedName~Pm4ResearchHarnessTests" --nologo` | 0 | `Passed! - Failed: 0, Passed: 9, Skipped: 0, Total: 9` |
| 3 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 research status` | 0 | 37 rows; counts `Resolved 4 / Refuted 2 + 1 compound / Partially answered 16 / Open 11 / Operator-blocked 3`; **0 drift** after fix |
| 4 | `... pm4 research validate` | 0 | `receipts checked: 37; hard errors: 0; soft warnings: 166`; Q02 and Q19 receipts `OK` |
| 5 | `... pm4 research run` | 0 | `passed: 10; failed: 0; skipped: 32`; reports under `wow-viewer/output/pm4-research/` |
| 6 | `... pm4 research next` | 0 | `Q02` — `MSHD._0x00/_0x04/_0x08 exact meaning`, `Partially answered (Med)`, probe `mshd-rectangle` |

## Criterion → evidence

| Criterion | Evidence | Verdict |
|---|---|---|
| Manifest covers all register rows with faithful statuses | `rows=37`; counts match register after Q11 fix | PASS |
| Harness builds and focused tests pass | build 0 errors; 9/9 tests | PASS |
| `status` detects and reports drift | before fix: `Q11: manifest='Partially answered' receipt='Resolved'`; after fix: 0 drift | PASS |
| `validate` checks §9.2 shape without failing on old receipts | 37 receipts, 0 hard errors, 166 soft warnings; Q02/Q19 `OK` | PASS |
| `run` executes all implemented probes deterministically | `passed: 10; failed: 0; skipped: 32`; three consecutive runs byte-identical (sub-agent verification) | PASS |
| `next` recommends a concrete format question, not bookkeeping | before: `T024` (High-priority task); after `kind` filter: `Q02` (Med format question with probe) | PASS |
| Operator-blocked rows skipped with explicit reasons | 5 operator-blocked rows + 27 unimplemented rows skipped; `run` reports reasons | PASS |
| Write containment | all reports under `wow-viewer/output/pm4-research/`; no client roots, GPU, training or operator runs | PASS |

## Q11 drift fix (authority reconciliation)

The harness's first `status` run reported a real inconsistency: the Q11 register row said
`Partially answered` while [`phase-2e-mprl-0x14-2026-12-06.md:75`](phase-2e-mprl-0x14-2026-12-06.md:75)
has a decisive **Resolved** disposition and `activeContext.md` already treated it as resolved. The
register is the status authority, so the row and counts were updated to Resolved with the receipt's
evidence and residual (56 on-edge wrong-ordinal points). The manifest was synced. No semantic claim
changed — the receipt already decided the field.

## Limitations

1. The harness is report/recommend-only: it does not auto-promote statuses, auto-check tasks, or edit
   the register, reference, spec, tasks or memory bank.
2. 166 soft receipt-shape warnings remain, mostly older receipts that predate §9.2; they are triage
   signals, not failures.
3. `mprl-0x14`'s own JSON writer throws on NaN rates from zero-denominator files; the harness wraps its
   deterministic console output instead. No existing source was changed for this.
4. 27 rows have no implemented probe; 5 are operator-blocked. The harness cannot close them.
5. Builds, unit tests and read-only probes are not runtime, visual, FPS, audio or real-client proof.

## Proof gate

This receipt establishes harness implementation and read-only probe output only. No runtime, visual,
FPS, audio or client behaviour is claimed. SC-005 remains governed by operator-owned T042 evidence.
