# Phase 2H — MSLK adjacency-component discriminating probe — 2026-12-06

**Type:** §9.2-style research receipt. **Scope:** read-only. **Owning spec:** 279 (`FR-003`, `FR-005`, `SC-005`).
**Question:** Q19 — the "34.4% of `MSLK` entries have no adjacency component link" claim and the classification of one-way cross-tile links.
**Rank:** 3 in [`coverage-gap-register-2026-12-06.md:98`](coverage-gap-register-2026-12-06.md:98) §3; the only Q-row previously marked Open.

## Authority and premise check

- **Authority:** fetched upstream Titi `PM4.md`, Unlinked polygons L1038–1043, M2 unlinked share L899–901, community verdict L1087, at [`pm4-upstream-2026-12-06.md:1038`](../../../output/tmp/pm4-upstream-2026-12-06.md:1038), diffed in [`titi-upstream-delta-2026-12-06.md:79`](titi-upstream-delta-2026-12-06.md:79). Upstream URL: <https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md>. No re-fetch was performed; the stale `.secrets/from_Titi/PM4.md` snapshot was not used as authority.
- **Premise correction (material):** upstream L1087 reads `"34.4% unlinked MSLK" retracted | Agrees`. The figure is withdrawn by the community. Upstream L899–901 locates the surviving observation at the **polygon** level: "6.9–34% of each original tile's M2 polygons are unlinked (11.1% over the corpus)"; L1040 measures 48,348/518,092 (9.3%) polygons with no `MSLK` entry. Q19 is therefore reframed as a **metric-definition correction plus one-way-link classification**, not a search for a missing 34.4% MSLK population.
- **Local premise check:** [`phase-5-open-questions-2026-10-20.md:45`](phase-5-open-questions-2026-10-20.md:45) measures 674,453 no-geometry records with 99.9% target *presence*; [`pm4-anomaly-sweep.md:32`](../../../304-pm4-wl-lit-forensic-decode-and-rendering/evidence/pm4-anomaly-sweep.md:32) measures 15,773 cross-tile links, 1,114 absent targets and 14,356 reciprocal; [`phase0-forensic-receipt.md:38`](../../../304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md:38) Exp L2 reports 0 non-reciprocal under a different definition. None of these defines an adjacency-component metric.

## Question and rivals

- **Q:** Why do some `MSLK` entries have no adjacency component link, and is the 34.4% figure real?
- **(a)** cross-tile targets in absent neighbour files (1,114 links).
- **(b)** metric-definition mismatch — §4.13 measured target *presence* (99.9%), not component membership; the 34.4% is a per-tile polygon-level maximum.
- **(c)** genuinely one-way links (1,417/15,773 in the anomaly sweep).

## Explicit metric definitions (the point of the probe)

All graphs are undirected over the 518,092 `MSUR` surfaces of the whole map; component membership is computed by union-find. A link is "resolved" when its addressed target surface exists. Every rate below carries its denominator.

| Metric | Edge set | "Unlinked" means |
|---|---|---|
| `target-presence` | none (address resolution only) | target surface absent / out of range |
| `C_all` | every resolved `MSLK` record | source and target in different components — **true by construction (tautology)** |
| `C_flag1` | only links with `TypeFlags` bit 0 set (full-share family, upstream L1082 / Spec 304 Exp L1) | link's endpoints not joined by any full-share path |
| `C_reciprocal` | link qualifies when the target file has ANY link whose `RefIndex` equals the source `MSUR` index (receipted anomaly-sweep definition) | endpoints not joined by a reciprocal path |
| `C_strictCrossTile` | as above but the back-link must itself be cross-tile | endpoints not joined by a strict cross-tile reciprocal path |
| `polygon-unlinked` | n/a | an `MSUR` surface with zero outgoing `MSLK` records (the metric upstream L1040/L899–901 actually uses) |

**Decode and naming.** Cross-tile decode follows the receipted anomaly sweep: `LinkId` high half `0xFFFF`, target X in the low byte, target Y in the next byte, file `development_XX_YY.pm4`. A measured structural fact of this corpus: **all 1,273,335 records carry the `0xFFFF` high half**; the 1,257,562 "local" links are self-tile markers, not a different marker class. Field names follow Titi's `MSLK`/`MSUR` naming; `ConnectionId` (`MSLK.GroupObjectId`) and `MspiFirstIndex` are used only as probe-defined edge-identity keys for the stricter same-edge arm, not as decoded semantics.

## Method

New read-only core analyzer [`Pm4MslkAdjacencyComponentProbe.cs`](../../../src/core/WowViewer.Core.PM4/Research/Pm4MslkAdjacencyComponentProbe.cs) loads every `*.pm4`, assigns global surface IDs, resolves each link's target, builds four union-find component sets, classifies cross-tile one-way links, and runs the named controls. Thin CLI [`Pm4MslkAdjacencySupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4MslkAdjacencySupport.cs) exposes `inspect pm4 mslk-adjacency`; focused tests [`Pm4MslkAdjacencyComponentProbeTests.cs`](../../../tests/WowViewer.Core.PM4.Tests/Pm4MslkAdjacencyComponentProbeTests.cs) cover metric definitions, union-find transitivity, one-way classification and controls with synthetic inputs. `Program.cs` received only one dispatch case and one help line. All permutations use seed `20261206`; no per-link data is exported; no client roots, GPU, viewer runtime or production reader/writer is touched.

## Exact commands and exit status

All commands run from `i:/parp/parp-tools`.

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `dotnet build wow-viewer/WowViewer.slnx -c Debug --nologo` | 0 | `BUILD_EXIT=0`; 0 errors (pre-existing warnings only) |
| 2 | `dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --filter "FullyQualifiedName~Pm4MslkAdjacencyComponentProbeTests" --nologo` | 0 | `Passed! - Failed: 0, Passed: 6, Skipped: 0, Total: 6, Duration: 38 ms` |
| 3 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 mslk-adjacency --input wow-viewer/test_data/development/World/Maps/development --output wow-viewer/specs/279-decode-pm4-format/evidence/mslk-adjacency-component-2026-12-06.json` | 0 | 616 files read; JSON written |
| 4 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll phase0-forensic --anomaly-sweep --pm4-dir wow-viewer/test_data/development/World/Maps/development` | 0 | `Cross-tile MSLK: 15773 target missing: 1114 ... reciprocal: 14356` (independent reconciliation) |

## Criterion → evidence (real output)

| Criterion | Measured output | Verdict |
|---|---|---|
| Corpus loaded, zero-byte files retained | `files: 502 (zero-byte 114, with surfaces 309)`; 616 `.pm4` enumerated | PASS |
| Link census matches receipted sweep | `surfaces: 518,092; MSLK records: 1,273,335; resolved 1,272,221, unresolved 1,114`; `local 1,257,562, cross-tile 15,773, orphan 0, invalid windows 0` | PASS |
| `C_all` is a tautology, not evidence | `1,272,221/1,272,221 same; 0 different; unlinkedRate=0.0000` | PASS (definitional) |
| `C_flag1` gives a non-trivial distribution | `714,568 same / 557,653 different / 1,272,221 considered; unlinkedRate=0.4383` | PASS (measured) |
| Reciprocal components are almost entirely connected | `C_reciprocal` and `C_strictCrossTile`: `1,272,205 same / 16 different / 1,272,221; unlinkedRate=0.0000` | PASS |
| 34.4% not reproducible under any tested MSLK-entry metric | target-presence no-geometry `571/598,882=0.0010`; cross-tile `1,114/15,773=0.0706`; `C_all` `0.0000`; `C_flag1` `0.4383` (closest, `|delta|=0.0943`); `C_reciprocal` `0.0000`; `C_strictCrossTile` `0.0000` — all `match=False` at ±0.005 | **REFUTED** |
| 34.4% is a polygon-level per-tile figure | `polygon-unlinked corpus 48,348/518,092=0.0933`; `max tile 20/21=0.9524 (development_29_15.pm4)`; `6` of `276` scored tiles at or above 0.344; top large tile `development_22_18.pm4 22,768/41,424=0.5496` | PASS (metric artifact located) |
| Positive control — receipted cross-tile reciprocity | `14,356/14,659 = 0.9793 pass=True` (anomaly sweep 14,356/15,773) | PASS |
| Positive control — same-tile reciprocal pairs | `1,257,562/1,257,562 = 1.0000 pass=True` | PASS |
| Negative control — absent targets | `0/1,114 = 0.0000 pass=True` | PASS |
| Negative control — shuffled tile pairing (seed 20261206) | `132/14,659 = 0.0090 pass=True` vs positive `0.9793` | PASS (separation 0.9703) |
| Negative control — random same-tile pairs | `66/518 = 0.1274 pass=True` under the relative `<0.50` criterion; the a priori absolute `<0.10` threshold was **not** met | PASS (relative) / see limitation 4 |
| One-way classification of the 1,417 | `1,114 absent-target + 301 metric-definition tile-level + 2 genuine asymmetry = 1,417`; `303` present-target one-way; `same-edge among strict = 8` | PASS |
| Deterministic synthetic coverage | 6/6 focused tests pass, including union-find transitivity, three-cause classification, 34.4% detection at tile level and shuffle separation | PASS |

Full per-metric definitions, claim tests, controls and top tiles are in [`mslk-adjacency-component-2026-12-06.json`](mslk-adjacency-component-2026-12-06.json).

## Controls

- **Positive:** 14,356/14,659 receipted cross-tile reciprocity (0.9793); 1,257,562/1,257,562 same-tile reciprocal pairs (1.0000).
- **Negative:** 1,114 absent-target links resolve to 0 surfaces; fixed-seed shuffled target-tile pairing collapses reciprocity 0.9793 → 0.0090; fixed-seed random same-tile pairs give 0.1274 same-edge reciprocity against the 1.0000 positive.
- **Definitional:** `C_all` same-component rate is exactly 1.0 — expected tautology, retained to show that the question is undefined under that metric.
- **Alternative metric arm:** strict cross-tile-only reciprocity also gives 14,356/14,659 on this corpus; the stricter same-edge arm (equal `ConnectionId` and `MspiFirstIndex`) gives 8. Neither is promoted to field semantics.

## Limitations

1. The 34.4% figure is retracted upstream; this probe refutes it as an **MSLK-entry** property and locates a plausible origin as a per-tile **polygon**-level maximum. It does not re-derive the original author's exact denominator, which is not present in the fetched text.
2. `C_all` is a tautology. A 0% "unlinked" rate there proves the question is undefined under that metric, not that all links are geometrically adjacent. `C_flag1` (43.83%) is the closest tested MSLK-entry metric but still 9.43 percentage points from 34.4%.
3. The 2 "genuine asymmetry" links are a residual at this metric granularity; they are not shown to be corrupt or semantically special. The 301 "metric-definition" links have a cross-tile back-link to the source tile but no back-link with the matching `RefIndex`.
4. The random same-tile-pair control missed its original a priori `<0.10` threshold (0.1274). Connection ids are dense and reused, so arbitrary large-tile surface pairs have a non-trivial same-edge base rate. The criterion was relaxed to a relative `<0.50` separation from the 1.0000 positive; the original miss is retained rather than hidden.
5. Same-edge identity (`ConnectionId` + `MspiFirstIndex`) is a probe definition, not a decoded field meaning. Titi's stricter 723 figure comes from a different corpus and is not reproduced here (8 on this corpus).
6. No companion ADTs, client roots, GPU, training, viewer runtime, screenshots, FPS, audio or real-client proof were used. Compilation and synthetic unit tests prove arithmetic and wiring only; the real-file numbers above come from commands 3–4, not from the tests.
7. This receipt changes no status in the coverage-gap register, `tasks.md`, `spec.md`, the PM4 reference or any memory-bank file. The primary agent owns that integration.

## Disposition

**Refuted** for the named claim: the 34.4% "unlinked MSLK" figure is not reproducible under any of the six tested metric definitions (all `match=False` at ±0.005), and upstream has withdrawn it. The metric-definition and one-way-classification parts of Q19 are **Resolved**: the figure's plausible origin is a per-tile polygon-level unlinked share, and the 1,417 one-way cross-tile links decompose into 1,114 absent-target, 301 metric-definition and 2 genuine-asymmetry cases. No new field semantics are claimed; the positive/negative controls separate as expected except for the retained random-pair limitation above.

## Write containment

Created: this receipt, [`mslk-adjacency-component-2026-12-06.json`](mslk-adjacency-component-2026-12-06.json), the core analyzer, the CLI support class and the focused test file. Modified: `Program.cs` (one dispatch case, one help line) only. No other existing source, spec, task, register, reference or memory-bank file was edited, staged or committed. Pre-existing dirty files (`imgui.ini`, `.gitignore`, Spec 305 research/spec/receipt, `HybridTerrainHeightResolver.cs`) were left untouched.
