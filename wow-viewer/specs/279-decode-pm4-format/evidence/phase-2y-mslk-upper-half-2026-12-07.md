# Phase 2Y — `MSLK._0x0c` upper half: constant marker vs target-presence bit field — 2026-12-07

**Type:** §9.2-style research receipt. **Scope:** read-only. **Owning spec:** 279 (`FR-005`, `SC-005`).
**Question:** Q08 — `MSLK._0x0c` upper half.
**Harness origin:** the `pm4 research spec` output for Q08, verbatim: "Compare upper-half bits across present-target, absent-target and out-of-range groups with a shuffled-address control; then reconcile reference section 4.2 with section 4.13. Read-only probe."

## Authority and premise check

- **Field authority:** [`Pm4ResearchChunkModels.cs`](../../../src/core/WowViewer.Core.PM4/Models/Pm4ResearchChunkModels.cs) `Pm4MslkEntry` and `Pm4ResearchReader.ParseMslk` (20-byte stride): `0x0c` is u32 `LinkId`; the upper half is `(LinkId >> 16) & 0xFFFF`. The low half is the target tile address (X = low byte, Y = next byte, reference §4.2).
- **Carried-forward register state:** [`coverage-gap-register-2026-12-06.md:31`](coverage-gap-register-2026-12-06.md:31) records Q08 as Partially answered with the constant census `1,273,335/1,273,335` already established and `1,114` links to absent files, `0` out-of-range target indices. The register's next test asks for the group comparison and the §4.2/§4.13 reconciliation; this receipt runs both.
- **Premise check:** the task brief's "high word `0xFFFF` for cross-tile" is a description of the observed value, not a decoded semantic. The probe therefore classifies target presence from the LOW 16 bits plus `RefIndex` only, so the upper half under test is never used to form the groups. A varying upper half cannot hide from the grouping.

## Question and rivals

- **Q:** Is the upper half of `MSLK._0x0c` a constant `0xFFFF` marker, or a bit field varying by target presence?
- **(a) constant `0xFFFF` marker:** every record's upper half is `0xFFFF` regardless of whether its addressed target is present, absent or out of range. Per-group `0xFFFF` rates are all `1.0`; the 3x2 contingency has zero spread and zero chi-square; shuffled-address and wrong-target controls leave the rates unchanged.
- **(b) bit field varying by target presence:** the upper half takes different values across the three groups; per-group rates differ, the contingency is nonzero, and shuffling or mis-targeting collapses the association.

## Method

New read-only core probe [`Pm4MslkUpperHalfProbe.cs`](../../../src/core/WowViewer.Core.PM4/Research/Pm4MslkUpperHalfProbe.cs) loads every `*.pm4`, skips zero-byte files, and for each `MSLK` record extracts the upper 16 bits of `LinkId` and classifies target presence from the low 16 bits plus `RefIndex` against the addressed tile's `MSUR` count:

1. **present-target:** addressed tile exists in the corpus and `RefIndex` is in range.
2. **absent-target:** addressed tile is missing from the corpus.
3. **out-of-range:** addressed tile exists but `RefIndex >= MSUR.Count`.

For each group the probe reports the full upper-half value distribution (count and rate per value, capped at 16 rows), the `0xFFFF` count and rate, the non-`0xFFFF` count, and the distinct-value count. A 3x2 contingency (group x {`0xFFFF`, other}) yields the rate spread, chi-square (df=2) and Cramér's V. Groups below 100 links are marked inconclusive.

Controls: present-target positive; fixed-seed (`20261206`) shuffled target-group labels; wrong-target reclassification with X = (X+1) mod 256; and a zero-byte/missing companion-file census that must not crash. A guard skips any group with zero real or zero control denominator so an empty group cannot manufacture a delta.

Thin CLI [`Pm4MslkUpperHalfSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4MslkUpperHalfSupport.cs) exposes `pm4 q08-mslk-0x0c-upper-half`; focused tests [`Pm4MslkUpperHalfProbeTests.cs`](../../../tests/WowViewer.Core.PM4.Tests/Pm4MslkUpperHalfProbeTests.cs) cover each group, the contingency, the distribution, the controls and the empty-group guard with synthetic fixtures. `Program.cs` received one dispatch case and one help line; `Pm4ResearchHarnessSupport.InvokeSupportClass` received one in-process case so `pm4 research drive` can run the probe. No production reader, writer, viewer, client root, GPU or training path is touched.

## Exact commands and exit status

All commands run from `i:/parp/parp-tools`.

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `dotnet build wow-viewer/WowViewer.slnx -c Debug --nologo` | 0 | `BUILD_EXIT=0`; `0 Error(s)`; 568 pre-existing warnings |
| 2 | `dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --filter "FullyQualifiedName~MslkUpperHalf" --nologo` | 0 | `Passed! - Failed: 0, Passed: 9, Skipped: 0, Total: 9, Duration: 44 ms` |
| 3 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 q08-mslk-0x0c-upper-half --input wow-viewer/test_data/development/World/Maps/development --output wow-viewer/specs/279-decode-pm4-format/evidence/q08-mslk-upper-half-2026-12-07.json` | 0 | 502 files read; 1,273,335 MSLK records; JSON written |
| 4 | `dotnet ... pm4 research drive --dry-run --max-iterations 2` | 0 | `[1] Q08 run-probe` (probe `q08-mslk-0x0c-upper-half`, exit 0 dry-run), then `[2] Q13 emit-spec`; stop reason: no implemented probe for Q13 |
| 5 | `git status --short` | 0 | exactly the named paths below; no frozen, god-class or UI file modified |

No client roots, GPU, training, viewer runtime, screenshots or real-client proof were used.

## Criterion → evidence (real output)

| Criterion | Measured output | Verdict |
|---|---|---|
| Corpus loaded | `files: 502 (zero-byte 114, with MSLK 305)`; `MSLK records: 1,273,335` | PASS |
| present-target group | `1,272,221` links; `0xFFFF = 1,272,221`; other `0`; rate `1.0000`; distinct upper halves `1` | constant |
| absent-target group | `1,114` links; `0xFFFF = 1,114`; other `0`; rate `1.0000`; distinct upper halves `1` | constant |
| out-of-range group | `0` links; marked inconclusive (below denominator 100) | no population |
| Overall upper half | `0xFFFF = 1,273,335 / 1,273,335`; other `0`; rate `1.0000` | constant |
| Contingency | `rateSpread=0.0000; chiSquare=0.0000; CramersV=0.0000; variesWithPresence=False` | rival (b) refuted |
| Positive control | `positive_presentTargetFFFF` `1,272,221/1,272,221 = 1.0000`, delta `0.0000`, pass | PASS |
| Negative: shuffled addresses | `negative_shuffledAddresses` `1,273,335/1,273,335 = 1.0000`, delta `0.0000`, pass | PASS |
| Wrong-target control | `negative_wrongTarget` `1,273,335/1,273,335 = 1.0000`, delta `0.0000`, pass | PASS |
| Fixture: zero-byte/missing companion | `fixture_zeroByteMissingCompanion` pass; `zero-byte PM4 skipped=114`; companion absent; probe completed | no crash |

Full per-group distributions, controls and notes are in [`q08-mslk-upper-half-2026-12-07.json`](q08-mslk-upper-half-2026-12-07.json).

## Controls

- **Positive (present-target):** the discriminating population named in the register next test is `1,272,221/1,272,221 = 1.0000`.
- **Negative — shuffled addresses (seed `20261206`):** permuting the target-group labels while holding upper-half values fixed leaves every per-group rate unchanged (max delta `0.0000`). A bit field varying by presence would have collapsed under this permutation.
- **Wrong-target:** reclassifying every record with X = (X+1) mod 256 also leaves the rates unchanged (max delta `0.0000`). The upper half is a record property and does not follow the addressed target.
- **Fixture — zero-byte/missing companion:** 114 zero-byte PM4 files were skipped and a missing companion directory was censused without a crash. The synthetic test also covers a present companion with zero-byte files.
- **Empty-group guard:** a group with zero real links is excluded from the control delta. Without this guard the empty out-of-range group produced a spurious delta of `1.0000` on the first real run; the corrected run reports `0.0000`. A focused regression test covers the case.

## Reconciliation of reference §4.2 and §4.13

- [`pm4-format-reference.md:338`](../../../docs/research/pm4-format-reference.md:338) §4.2 states: "The upper half of `_0x0c` is `0xFFFF` in 1,273,335/1,273,335 records (Spec 279 phase 5); its semantic role is not established."
- [`pm4-format-reference.md:551`](../../../docs/research/pm4-format-reference.md:551) §4.13 states: "Q08 `MSLK._0x0c` upper half | 1,273,335 / 1,273,335 are `0xFFFF` | answered".

Both sections agree on the census. The measured difference is only in the status wording. **§4.13 is correct for the Q08 rival set:** the question "constant marker or bit field varying by target presence?" is answered — the upper half is constant `0xFFFF` in all three groups, the contingency has zero spread and zero chi-square, and both negative controls have zero delta. **§4.2's "semantic role is not established" remains correct but narrower:** this probe does not establish what the `0xFFFF` marker denotes, only that it does not vary with target presence. The register's note at [`coverage-gap-register-2026-12-06.md:124`](coverage-gap-register-2026-12-06.md:124) that §4.2 "still says 'The upper half of `_0x0c` is unknown'" is stale — §4.2 already carries the census. The recorded discrepancy is a documentation artifact, not a live contradiction. Neither reference section is edited in this slice.

## Limitations

1. **The out-of-range group is empty on this corpus.** Its rate is reported as `0` with an inconclusive flag; the conclusion rests on the present-target and absent-target groups, whose denominators are `1,272,221` and `1,114`.
2. **The constant census is necessary but not sufficient for "marker".** The probe rules out a bit field varying by target presence; it does not identify what the `0xFFFF` value marks. That remains outside Q08's rival set.
3. **Controls are permutation/reclassification checks, not a generative null.** Shuffled labels preserve group sizes; wrong-target uses a fixed X+1 offset. Both are deterministic and both pass with zero delta, which is the expected result for a constant field.
4. **Target presence is classified from the low 16 bits plus `RefIndex`.** This follows reference §4.2 and the receipted anomaly sweep. If the low-half address decode were wrong, the group assignment would be wrong too; that decode is separately receipted and not re-tested here.
5. **Compilation and synthetic tests prove wiring only.** The real-file numbers come from command 3, not from the tests. No runtime, visual, FPS, audio or client behaviour is claimed (SC-005).

## Disposition

**Constant `0xFFFF` marker supported; bit field varying by target presence refuted.** The upper half is `0xFFFF` in `1,273,335/1,273,335` records, with `1,272,221/1,272,221` in the present-target group and `1,114/1,114` in the absent-target group. The 3x2 contingency has rate spread `0.0000`, chi-square `0.0000` and Cramér's V `0.0000`; shuffled-address and wrong-target controls both have delta `0.0000`. The out-of-range group has no members on this corpus.

The coverage-gap register Q08 row and reference §7 Q08 are **deliberately not edited**: the driver spec's `expectedOutput` says "no status change", the census was already established and recorded before this probe, and the semantic role of the marker is still unestablished, so "Partially answered" remains accurate. Replacing the §7 next-test wording would require a new discriminating test design, which is outside this bounded probe. The reconciliation above is recorded here as requested.

## Write containment

Created: this receipt, [`q08-mslk-upper-half-2026-12-07.json`](q08-mslk-upper-half-2026-12-07.json),
[`Pm4MslkUpperHalfProbe.cs`](../../../src/core/WowViewer.Core.PM4/Research/Pm4MslkUpperHalfProbe.cs),
[`Pm4MslkUpperHalfSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4MslkUpperHalfSupport.cs),
[`Pm4MslkUpperHalfProbeTests.cs`](../../../tests/WowViewer.Core.PM4.Tests/Pm4MslkUpperHalfProbeTests.cs).
Modified: [`research-manifest.json`](research-manifest.json) (one `registeredProbes` entry and the Q08 `probeCommand`),
[`Pm4ResearchHarnessSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4ResearchHarnessSupport.cs) (one dispatch
case), [`Program.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Program.cs) (one dispatch case, one help line),
[`pm4-pd4-draft.md`](../../../docs/wowdev-wiki/pm4-pd4-draft.md) and
[`pm4-data-relationships.md`](../../../docs/wowdev-wiki/pm4-data-relationships.md) (finding notes only).
No other existing file was edited, staged or committed. `git status --short` after the run showed only these paths; no
frozen reader, `MpqArchiveCatalog.cs`, `IArchiveReader.cs`, `AlphaWdtWriter.cs`, `WorldScene`, `ViewerApp` or
viewer-service file was modified.
