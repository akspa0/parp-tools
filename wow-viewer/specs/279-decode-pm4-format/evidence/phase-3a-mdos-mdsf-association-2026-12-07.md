# Phase 3A — MDOS/MDSF association rules — 2026-12-07

**Type:** §9.2-style research receipt. **Scope:** read-only. **Owning spec:** 279 (`FR-005`, `SC-005`).
**Model pin:** `tencent/hy4-flash` (fallback; `openrouter/deepseek/deepseek-v4.1-flash-1017` unavailable).
**Question:** Q14 — `MDOS`/`MDSF` association rules.
**Harness origin:** the `pm4 research spec` output for Q14, verbatim: "Validate MDSF->MSUR and MDSF->MDOS in both directions with wrong-domain controls (random MSUR index, random state index) on tile 00_00. Read-only probe."

## Authority and premise check

- **Field authority:** [`Pm4ResearchReader.cs`](../../../src/core/WowViewer.Core.PM4/Services/Pm4ResearchReader.cs) `ParseMdos`/`ParseMdsf`/`ParseMsur` and [`Pm4ResearchChunkModels.cs`](../../../src/core/WowViewer.Core.PM4/Models/Pm4ResearchChunkModels.cs): MDOS and MDSF are 8-byte records; MSUR is 32 bytes with `GroupKey` at byte 0. Reference §5.6 ([`pm4-data-relationships.md:273`](../../../docs/wowdev-wiki/pm4-data-relationships.md:273)) names `MDOS.word0` = MODF uniqueId, `MDOS.word1` = state (0 intact, 1 damaged, 2 destroyed, 3 rebuilding), `MDSF.word0` = MSUR index, `MDSF.word1` = MDOS index, each 2,684/2,684 fit. These are external claims, not local receipts; the probe measures them but decides nothing by itself.
- **Carried-forward register state:** [`coverage-gap-register-2026-12-06.md:37`](coverage-gap-register-2026-12-06.md:37) records Q14 as Partially answered: "One direction corrected; §7's 'validate both directions with wrong-domain controls' not run. No MDSF-specific finding in any Spec 304 receipt."
- **Premise check — corrected.** The brief says "whether the addressed MDOS.word0 matches the MSUR's placement uniqueId". PM4 carries no per-surface MODF placement id, so the probe uses the tile's (plus eight neighbours') MDBI word set as the pool of valid placement uniqueIds — Q13 established MDBI = MODF uniqueIds. This is a **pool-membership proxy**, not a per-surface identity check; the limitation is carried into §Limitations and is why the result is not promoted.
- **Premise check — fixture.** The driver spec's `registration.registeredProbesEntry` lists only `corpus` as a fixture. The probe therefore reads no companion ADT bytes; the optional `--companion-dir` is census-only.

## Question and rivals

- **Q:** Do MDSF.word0 and MDSF.word1 index MSUR and MDOS respectively, in both directions, or does the legacy invalid-index reading explain the fit?
- **(a) MDSF -> MSUR index:** word0 is in range and addresses a destructible-building surface (class `0x10..0x15`); each such surface receives at most one MDSF reference.
- **(b) MDSF -> MDOS index:** word1 is in range and addresses an MDOS record whose word0 is a placement uniqueId; the association is functional per surface.
- **(c) legacy invalid-index reading:** `MDOS.word0 < MDBH.count` (the refuted reading from the Spec 304 anomaly sweep). A low rate supports (a)/(b).

## Method

New read-only core probe [`Pm4MdosMdsfAssociationProbe.cs`](../../../src/core/WowViewer.Core.PM4/Research/Pm4MdosMdsfAssociationProbe.cs) loads every non-zero-byte `*.pm4`, keeps all tiles with MDSF, and measures: word0 range and destructible-class membership; word1 range and placement-pool membership; the state-enum diagnostic (`word1 <= 3`); modal-pair consistency (word1 equals the unique modal word1 for its word0); and the legacy `MDOS.word0 < MDBH.count` reading. Both directions are reported as incoming-reference counts per MDOS record and per destructible MSUR surface.

Controls: positive (both index groups ≥ 0.90); negative (fixed-seed `20261206` shuffles of the word0 and word1 label arrays, including the modal-pair statistic); wrong-domain (a deterministic random in-range but different MSUR index, a random in-range but different MDOS index, and a random MDOS index's state agreement); wrong-target (the placement pool of a deterministically different tile); fixture (missing or zero-byte companion file is a census only and must not crash).

Thin CLI [`Pm4MdosMdsfAssociationSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4MdosMdsfAssociationSupport.cs) exposes `pm4 q14-mdos-mdsf-association-rules`; focused tests [`Pm4MdosMdsfAssociationProbeTests.cs`](../../../tests/WowViewer.Core.PM4.Tests/Pm4MdosMdsfAssociationProbeTests.cs) cover both rivals, both directions, out-of-range indices, the legacy reading and every control on synthetic fixtures. `Program.cs` received one dispatch case and one help line; `Pm4ResearchHarnessSupport.InvokeSupportClass` received one in-process case so `pm4 research drive` can run the probe. No production reader, writer, viewer, client root, GPU or training path is touched.

## Exact commands and exit status

All commands run from `i:/parp/parp-tools`.

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 research spec` | 0 | Q14 spec emitted; `suggestedProbeName: q14-mdos-mdsf-association-rules`; registration entry captured verbatim |
| 2 | `dotnet build wow-viewer/WowViewer.slnx -c Debug --nologo` | 0 | `Build succeeded.` `0 Error(s)` (pre-existing warnings only) |
| 3 | `dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --filter "FullyQualifiedName~MdosMdsfAssociation" --nologo` | 0 | `Passed! - Failed: 0, Passed: 10, Skipped: 0, Total: 10, Duration: 83 ms` |
| 4 | `dotnet ... pm4 q14-mdos-mdsf-association-rules --input wow-viewer/test_data/development/World/Maps/development --output wow-viewer/specs/279-decode-pm4-format/evidence/q14-mdos-mdsf-association-rules-2026-12-07.json` | 0 | 502 files read (114 zero-byte skipped); 1 tile with MDSF; 2,684 MDSF + 526 MDOS records; JSON written |
| 5 | `dotnet ... pm4 research drive --dry-run --max-iterations 2` | 0 | `[1] Q14 run-probe` (probe `q14-mdos-mdsf-association-rules`, exit 0 dry-run); stop: no unprobed question remains |
| 6 | `git status --short` scoped to the named files | 0 | 3 modified (`research-manifest.json`, `Pm4ResearchHarnessSupport.cs`, `Program.cs`), 4 new (probe, tests, CLI support, evidence JSON) plus this receipt |

No client roots, GPU, training, viewer runtime, screenshots or real-client proof were used.

## Criterion → evidence (real output)

| Criterion | Measured output | Verdict |
|---|---|---|
| Corpus loaded | `files: 502 (zero-byte 114, tiles with MDSF 1)`; `MDSF 2684, MDOS 526, MSUR 518092 (destructible 333736)` | PASS |
| MDSF.word0 in MSUR range | `2,684/2,684 = 1.0000` | rival (a) necessary condition holds |
| MDSF.word0 -> destructible MSUR class | `2,684/2,684 = 1.0000` | rival (a) supported on the positive group |
| MDSF.word1 in MDOS range | `2,684/2,684 = 1.0000` | rival (b) necessary condition holds |
| MDSF.word1 -> placement uniqueId | `2,684/2,684 = 1.0000` | rival (b) supported on the positive group |
| MDSF.word1 in state enum 0..3 | `681/2,684 = 0.2537` | word1 is not a state value for 75% of records |
| Modal-pair consistency | `2,684/2,684 = 1.0000` | degenerate: one MDSF record per addressed surface |
| MDOS direction | `referenced 24/526 = 0.0456`; `unreferenced 502`; `total refs 2,684`; `max/target 250` | 24 MDOS records absorb all references |
| Destructible MSUR direction | `referenced 2,684/333,736 = 0.0080`; `unreferenced 331,052`; `max/target 1` | one reference per addressed surface |
| Legacy invalid-index reading | `1/526 = 0.0019` | rival (c) refuted |
| Positive controls | both `2,684/2,684 = 1.0000`, pass | PASS |
| Wrong-target control | `0/2,684 = 0.0000`, delta `1.0000`, pass | PASS |
| Random MDOS state control | `676/2,684 = 0.2519`, delta `0.7481`, pass | PASS |
| Shuffled-label controls (3) | all `2,684/2,684 = 1.0000`, delta `0.0000`, fail | NO SEPARATION |
| Random MSUR / MDOS index controls | `2,678/2,684 = 0.9978` (delta `0.0022`) / `2,575/2,684 = 0.9594` (delta `0.0406`), fail | NO SEPARATION |
| Fixture: zero-byte/missing companion | pass; `companion present=False, files=0, zero-byte=0`; `PM4 zero-byte skipped=114`; probe completed | no crash |

Full groups, direction counts, controls and notes are in [`q14-mdos-mdsf-association-rules-2026-12-07.json`](q14-mdos-mdsf-association-rules-2026-12-07.json).

## Controls

- **Positive:** both index groups `2,684/2,684 = 1.0000`, the discriminating populations named in the register next test.
- **Negative — shuffled labels (seed `20261206`):** all three shuffles stay at `1.0000` (delta `0.0000`). Two are distribution-preserving by construction (a marginal class rate and a pool-membership rate do not change under a permutation). The modal-pair shuffle also stays at `1.0000` because the real corpus has exactly one MDSF record per addressed surface (`max/target 1`), so every shuffled label is trivially its own modal value. The synthetic fixture with two records per surface does separate (focused test passes), so the statistic is sound; this corpus simply cannot exercise it.
- **Wrong-domain — random MSUR index:** `2,678/2,684 = 0.9978`, delta `0.0022`. The populated tile's MSUR population is overwhelmingly destructible (333,736 of 518,092 corpus-wide are class `0x10..0x15`, and tile 00_00 is a WMO interior), so a random in-range index is almost always a destructible surface. No separation.
- **Wrong-domain — random MDOS index:** `2,575/2,684 = 0.9594`, delta `0.0406`. Nearly every MDOS.word0 is a valid placement uniqueId, so a random MDOS index also passes the pool-membership test. No separation.
- **Wrong-domain — random MDOS state:** `676/2,684 = 0.2519`, delta `0.7481`. A random MDOS record rarely reproduces the recorded record's state; this control does separate.
- **Wrong-target — wrong tile:** `0/2,684 = 0.0000`, delta `1.0000`. The placement pool of a different tile rejects every reference.
- **Legacy invalid-index reading:** `1/526 = 0.0019`, delta `0.9981` from the positive placement group. Refuted, consistent with the Spec 304 anomaly sweep.
- **Fixture — zero-byte/missing companion:** 114 zero-byte PM4 files skipped; no companion directory supplied; probe completed without crash. Synthetic tests additionally cover a present zero-byte companion census.

## Limitations

1. **Weak negative controls.** Three of the four negative/wrong-domain controls fail to separate because the target populations are homogeneous (nearly all MSUR on the populated tile are destructible; nearly all MDOS.word0 are placement ids) and each addressed surface has exactly one MDSF record. The `1.0000` positive rates are therefore necessary but not sufficient to prove that word1 is specifically an MDOS index rather than any index into a homogeneous MDOS table. This is the main reason the status is not promoted.
2. **Placement truth is a pool, not a per-surface identity.** The probe checks `MDOS.word0 ∈ MDBI(3x3)`, not that the MDOS record belongs to the specific MODF placement owning the addressed MSUR surface. PM4 has no such per-surface field; establishing it needs companion-ADT geometry or authored ground truth, outside this bounded probe.
3. **Single populated tile.** Only `development_00_00.pm4` has MDSF (2,684 records). All rates have that one tile's denominator; the family remains unrepresentative, as the register already notes.
4. **State-enum diagnostic is ambiguous at word1 == 0.** 681 records have `word1 <= 3`, but 0 is also a valid MDOS index; the state-enum group is a diagnostic, not a decision criterion. The random-state control is the discriminating measurement.
5. **Modal-pair statistic is degenerate on this corpus.** With `max/target 1`, modal-pair consistency is `1.0000` by construction. The synthetic two-records-per-surface fixture demonstrates the statistic can separate, but no real-data separation is claimed.
6. **Compilation and synthetic tests prove wiring only.** The real-file numbers come from command 4, not from the tests. No runtime, visual, FPS, audio or client behaviour is claimed (SC-005).

## Disposition

**Both directions of the index associations hold on the positive groups; the legacy invalid-index reading is refuted; but the result is not discriminating enough to change status.** MDSF.word0 is in range and addresses a destructible MSUR in `2,684/2,684 = 1.0000` cases; MDSF.word1 is in range and addresses an MDOS record whose word0 is a placement uniqueId in `2,684/2,684 = 1.0000` cases. The wrong-target control (`0/2,684`) and the random-state control (`676/2,684 = 0.2519`) separate strongly, and the legacy reading is `1/526 = 0.0019`. However, the shuffled-label and random-index controls do not separate (deltas `0.0000`, `0.0022`, `0.0406`) because the target populations are homogeneous and each surface has one MDSF record. The positive rates are consistent with the reference §5.6 claim but do not independently discriminate it from a homogeneous-index alternative.

The coverage-gap register Q14 row and reference §7 are **deliberately not edited**: (1) the driver spec's `expectedOutput` says "no status change"; (2) three of four negative/wrong-domain controls fail to separate, so the discriminating test named in the register is only partially satisfied; (3) the placement check is a pool-membership proxy, not a per-surface placement identity; and (4) the family is single-tile. "Partially answered" remains accurate. Reference §7 has no Q14 row at all ([`pm4-data-relationships.md:304`](../../../docs/wowdev-wiki/pm4-data-relationships.md:304)), so there is nothing to update there. This matches the Q13 precedent in [`phase-2z-mdbh-payloads-2026-12-07.md:86`](phase-2z-mdbh-payloads-2026-12-07.md:86). The measured numbers above are the record; a status promotion would need a heterogeneous control population or per-surface placement ground truth, both outside this bounded probe.

## Write containment

Created: this receipt, [`q14-mdos-mdsf-association-rules-2026-12-07.json`](q14-mdos-mdsf-association-rules-2026-12-07.json),
[`Pm4MdosMdsfAssociationProbe.cs`](../../../src/core/WowViewer.Core.PM4/Research/Pm4MdosMdsfAssociationProbe.cs),
[`Pm4MdosMdsfAssociationSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4MdosMdsfAssociationSupport.cs),
[`Pm4MdosMdsfAssociationProbeTests.cs`](../../../tests/WowViewer.Core.PM4.Tests/Pm4MdosMdsfAssociationProbeTests.cs).
Modified: [`research-manifest.json`](research-manifest.json) (one `registeredProbes` entry exactly as the driver spec's `registration.registeredProbesEntry`, and the Q14 `probeCommand`),
[`Pm4ResearchHarnessSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4ResearchHarnessSupport.cs) (one in-process dispatch case),
[`Program.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Program.cs) (one dispatch case, one help line).
No frozen reader, `MpqArchiveCatalog.cs`, `IArchiveReader.cs`, `AlphaWdtWriter.cs`, `WorldScene`, `ViewerApp`, UI, About-box or menu file was edited. Nothing was staged or committed.
