# Phase 2Z — MDBH/MDBI/MDBF raw payloads vs companion-ADT MODF — 2026-12-07

**Type:** §9.2-style research receipt. **Scope:** read-only. **Owning spec:** 279 (`FR-005`, `SC-005`).
**Model pin:** `tencent/hy4-flash` (fallback; `openrouter/deepseek/deepseek-v4.1-flash-1017` unavailable).
**Question:** Q13 — `MDBH`/`MDBI`/`MDBF` payloads.
**Harness origin:** the `pm4 research spec` output for Q13, verbatim: "Decode the full raw payloads of the 10 MDBI and 30 MDBF records on tile 00_00 and cross-check against _obj0.adt MODF uniqueIds with a wrong-tile control. Read-only probe."

## Authority and premise check

- **Field authority:** [`Pm4ResearchReader.cs`](../../../src/core/WowViewer.Core.PM4/Services/Pm4ResearchReader.cs) `ParseMdbh`/`ParseMdbi`/`ParseMdbf` and [`Pm4ResearchChunkModels.cs`](../../../src/core/WowViewer.Core.PM4/Models/Pm4ResearchChunkModels.cs): MDBH is one u32 count, MDBI payloads are 4-byte little-endian words (stride 4), each MDBF payload is one NUL-terminated ASCII path. The reader keeps only the first MDBF string and its raw length, so this probe re-reads raw chunk payloads to expose every record, including zero-length payloads and bytes after the first NUL.
- **Companion authority:** [`pm4-data-relationships.md:45`](../../../docs/wowdev-wiki/pm4-data-relationships.md:45) §4/§5.6 names MDBI as "MODF uniqueIds", MDBF as "alternate WMO paths", and records `MDOS.word0` matching MDBI 24/24. These are external claims, not local receipts; the probe measures them but decides nothing by itself.
- **Carried-forward register state:** [`coverage-gap-register-2026-12-06.md:36`](coverage-gap-register-2026-12-06.md:36) records Q13 as Partially answered with counts already established (MDBH 502, MDBI 10, MDBF 30, MDOS 526, MDSF 2,684) and the gap "§7's 'inspect complete raw payloads' not done. MDBF multi-string payload not decoded."
- **Premise check:** the brief's "MDBF = alternate WMO paths" is a description, not a decoded semantic. The probe therefore tests path resolution against MODF-referenced WMO paths without assuming the alternate-state reading; the 0.5 exact rate is reported as measured, not inflated into a full match.

## Question and rivals

- **Q:** Do the MDBI/MDBF payloads carry MODF uniqueIds and alternate WMO paths, or another raw payload encoding?
- **(a) MODF uniqueId payload:** every MDBI word equals a MODF uniqueId in the companion `_obj0.adt` (same tile or its eight neighbours); MDBF payloads are WMO path strings that resolve to MODF-referenced paths. Shuffled-uniqueId and wrong-tile controls collapse the match rate.
- **(b) other raw payload encoding:** MDBI words are indices/hashes rather than MODF uniqueIds, and/or MDBF payloads are not WMO paths. Match rates stay near zero and controls do not separate.

## Method

New read-only core probe [`Pm4MdbhPayloadProbe.cs`](../../../src/core/WowViewer.Core.PM4/Research/Pm4MdbhPayloadProbe.cs) loads every `*.pm4`, skips zero-byte files, keeps only tiles with `MDBH > 0`, and decodes the raw MDBI/MDBF chunk payloads with bounded compact hex. Companion ADTs are an older split format with reversed fourCC tags (`FDOM`/`OMWM`/`DIWM`) and no MHDR; a minimal top-level scanner reads MODF entries (64 bytes, uniqueId at +0x04, WMO-path selector at +0x00 resolved through MWID into MWMO) following [`Pm4MsurPlacementZProbe`](../../../src/core/WowViewer.Core.PM4/Research/Pm4MsurPlacementZProbe.cs).

Groups: MDBI words against same-tile and 3x3-tile MODF uniqueIds; non-empty MDBF paths against same-tile and 3x3-tile MODF WMO paths (case-insensitive, `/` and `\` alike); MDOS.word0 against the same tile's MDBI set with zero-word records excluded to match the prior receipt's non-empty denominator.

Controls: positive (MDBI 3x3 rate ≥ 0.90); negative (fixed-seed `20261206` permutation of the corpus-wide MODF uniqueId pool, truncated to the true set size — a plain permutation of a set would leave membership unchanged and prove nothing); wrong-target (first companion tile outside the correct 3x3 neighbourhood, ordered by tile id); fixture (missing or zero-byte companion ADT is a census only and must not crash).

Thin CLI [`Pm4MdbhPayloadSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4MdbhPayloadSupport.cs) exposes `pm4 q13-mdbh-mdbi-mdbf-payloads`; focused tests [`Pm4MdbhPayloadProbeTests.cs`](../../../tests/WowViewer.Core.PM4.Tests/Pm4MdbhPayloadProbeTests.cs) cover both rivals, same-tile vs 3x3 separation, path normalisation, zero-length MDBF, the MDOS cross-check and its zero-word guard, all controls and JSON serialisability with synthetic fixtures. `Program.cs` received one dispatch case and one help line; `Pm4ResearchHarnessSupport.InvokeSupportClass` received one in-process case so `pm4 research drive` can run the probe. No production reader, writer, viewer, client root, GPU or training path is touched.

## Exact commands and exit status

All commands run from `i:/parp/parp-tools`.

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 research spec` | 0 | Q13 spec emitted; `suggestedProbeName: q13-mdbh-mdbi-mdbf-payloads`; registration entry captured verbatim |
| 2 | `dotnet build wow-viewer/WowViewer.slnx -c Debug --nologo` | 0 | `Build succeeded.` `0 Error(s)` (pre-existing warnings only) |
| 3 | `dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --filter "FullyQualifiedName~MdbhPayload" --nologo` | 0 | `Passed! - Failed: 0, Passed: 10, Skipped: 0, Total: 10, Duration: 77 ms` |
| 4 | `dotnet ... pm4 q13-mdbh-mdbi-mdbf-payloads --input wow-viewer/test_data/development/World/Maps/development --adt-dir wow-viewer/test_data/development/World/Maps/development --output wow-viewer/specs/279-decode-pm4-format/evidence/q13-mdbh-mdbi-mdbf-payloads-2026-12-07.json` | 0 | 616 files read; 1 tile with MDBH>0; 10 MDBI + 30 MDBF records decoded; JSON written |
| 5 | `dotnet ... pm4 research drive --dry-run --max-iterations 2` | 0 | `[1] Q13 run-probe` (probe `q13-mdbh-mdbi-mdbf-payloads`, exit 0 dry-run), then `[2] Q14 emit-spec`; stop reason: no implemented probe for Q14 |
| 6 | `git status --short` scoped to the named files | 0 | 3 modified (`research-manifest.json`, `Pm4ResearchHarnessSupport.cs`, `Program.cs`), 4 new (probe, tests, CLI support, evidence JSON) plus this receipt |

No client roots, GPU, training, viewer runtime, screenshots or real-client proof were used.

## Criterion → evidence (real output)

| Criterion | Measured output | Verdict |
|---|---|---|
| Corpus loaded | `files: 616 (zero-byte 114, tiles with MDBH>0 1)`; `MDBH total: 10` | PASS |
| Full raw payload decode | `MDBI records: 10; MDBF records: 30 (non-empty 16)`; all 10 MDBI hex words and all 30 MDBF hex/path records printed in the CLI output and stored in the JSON | PASS |
| MDBI = MODF uniqueIds (same tile) | `10/10 = 1.0000` | rival (a) supported |
| MDBI = MODF uniqueIds (3x3) | `10/10 = 1.0000` | rival (a) supported |
| MDBF path resolution (same tile) | `8/16 = 0.5000` | partial: exact MODF paths |
| MDBF path resolution (3x3) | `8/16 = 0.5000` | partial: exact MODF paths |
| MDOS.word0 → MDBI cross-check | `24/24 = 1.0000 (raw records 25)`; 1 zero-word record excluded | prior finding reproduced |
| Positive control | `positive_mdbiNineTile` `10/10 = 1.0000`, delta `0.0000`, pass | PASS |
| Negative: shuffled uniqueIds | `negative_shuffledUniqueIds` `0/10 = 0.0000`, delta `1.0000`, pass | rival (b) refuted |
| Wrong-target: wrong tile | `wrongTarget_wrongTileMdbi` `0/10 = 0.0000`, delta `1.0000`, pass | rival (b) refuted |
| MDBF wrong-target | `wrongTarget_wrongTileMdbf` `0/16 = 0.0000`, delta `0.5000`, pass | PASS |
| Fixture: zero-byte/missing companion | `fixture_zeroByteMissingCompanion` pass; `companion files=3, zero-byte=0, missing=6, with MODF=2`; `PM4 zero-byte skipped=114`; probe completed | no crash |

Full per-record raw hex, groups, controls and notes are in [`q13-mdbh-mdbi-mdbf-payloads-2026-12-07.json`](q13-mdbh-mdbi-mdbf-payloads-2026-12-07.json).

## Controls

- **Positive (MDBI 3x3):** `10/10 = 1.0000`, the discriminating population named in the register next test.
- **Negative — shuffled uniqueIds (seed `20261206`):** `0/10 = 0.0000`, delta `1.0000`. The control draws a same-size subset from the corpus-wide MODF uniqueId pool (956 distinct ids on this corpus) rather than permuting the true set, because set membership is invariant to a plain shuffle. The first implementation used the 3x3 companions as the pool, which made the control identical to the true set and produced a spurious `1.0000` shuffled rate; the global-pool fix is covered by the focused test and the corrected real run above.
- **Wrong-target (wrong tile):** `0/10 = 0.0000`, delta `1.0000`. The comparison tile is the first companion outside the correct 3x3 neighbourhood ordered by tile id.
- **MDBF wrong-target:** `0/16 = 0.0000` vs true `8/16 = 0.5000`, delta `0.5000`.
- **Fixture — zero-byte/missing companion:** 114 zero-byte PM4 files skipped; 6 missing and 0 zero-byte companion ADTs censused; probe completed without crash. Synthetic tests additionally cover a present zero-byte companion.

## Limitations

1. **Single populated tile.** Only `development_00_00.pm4` has `MDBH > 0` (10), so every rate has denominator 10 (MDBI) or 16 non-empty MDBF records. The register already notes the family is unrepresentative; this probe does not change that.
2. **MDBF exact resolution is 0.5.** Eight non-empty paths match MODF-referenced WMO paths exactly; the other eight are destruction-state variants (`*_damaged`, `*_destroyed`, `WG_Gate01C`) not present in the companion MODF path list. All 16 are valid WMO path strings, so "other raw payload encoding" is refuted, but the alternate-state role is inferred from path naming rather than a separate ground-truth fixture.
3. **14 of 30 MDBF payloads are zero-length.** They are reported in the raw record list but excluded from path-resolution rates; the reader's `RawLength` field confirms them.
4. **Companion MODF path selector is corpus-specific.** The u32 at MODF +0x00 indexes MWID in these older development ADTs; the probe falls back to a byte offset into MWMO when MWID is absent. A different ADT era could use a different selector and would need a separate adapter.
5. **MDOS denominator definition.** The corpus has 25 MDOS records, one all-zero. The cross-check excludes zero words to reproduce the prior receipt's 24/24 non-empty denominator; the raw count is reported alongside it.
6. **Compilation and synthetic tests prove wiring only.** The real-file numbers come from command 4, not from the tests. No runtime, visual, FPS, audio or client behaviour is claimed (SC-005).

## Disposition

**MODF uniqueId payload supported for MDBI; alternate WMO paths supported for MDBF; "other raw payload encoding" refuted for both.** All 10 MDBI words equal a MODF uniqueId in the companion `_obj0.adt` (`10/10 = 1.0000` on both same-tile and 3x3 groups), with shuffled-uniqueId and wrong-tile controls both at `0/10 = 0.0000` (delta `1.0000`). All 16 non-empty MDBF payloads are WMO path strings; 8 resolve exactly to MODF-referenced paths and 8 are destruction-state variants. The prior MDOS↔MDBI finding is reproduced at `24/24 = 1.0000` on the non-empty denominator.

The coverage-gap register Q13 row and reference §7 Q13 are **deliberately not edited**: the driver spec's `expectedOutput` says "no status change"; the counts were already established before this probe; the family remains single-tile; and MDBF's alternate-state role is inferred from path naming rather than an independent fixture. "Partially answered" therefore remains accurate. This matches the Q08 precedent in [`phase-2y-mslk-upper-half-2026-12-07.md:91`](phase-2y-mslk-upper-half-2026-12-07.md:91). The measured numbers above are the record; a status promotion would need a multi-tile corpus or an alternate-state ground-truth fixture, both outside this bounded probe.

## Write containment

Created: this receipt, [`q13-mdbh-mdbi-mdbf-payloads-2026-12-07.json`](q13-mdbh-mdbi-mdbf-payloads-2026-12-07.json),
[`Pm4MdbhPayloadProbe.cs`](../../../src/core/WowViewer.Core.PM4/Research/Pm4MdbhPayloadProbe.cs),
[`Pm4MdbhPayloadSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4MdbhPayloadSupport.cs),
[`Pm4MdbhPayloadProbeTests.cs`](../../../tests/WowViewer.Core.PM4.Tests/Pm4MdbhPayloadProbeTests.cs).
Modified: [`research-manifest.json`](research-manifest.json) (one `registeredProbes` entry exactly as the driver spec's `registration.registeredProbesEntry`, and the Q13 `probeCommand`),
[`Pm4ResearchHarnessSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4ResearchHarnessSupport.cs) (one in-process dispatch case),
[`Program.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Program.cs) (one dispatch case, one help line).
No frozen reader, `MpqArchiveCatalog.cs`, `IArchiveReader.cs`, `AlphaWdtWriter.cs`, `WorldScene`, `ViewerApp`, UI, About-box or menu file was edited. Nothing was staged or committed.
