# Phase 2T — MSLK `_0x00` flag-bit geometry probe — 2026-12-07

**Type:** §9.2-style research receipt. **Scope:** read-only. **Owning spec:** 279 (`FR-003`, `FR-005`, `SC-005`).
**Question:** Q07 — the remaining `MSLK._0x00` bits.
**Model pin:** `tencent/hy4-flash` (fallback; `openrouter/deepseek/deepseek-v4.1-flash-1017` unavailable).
**Probe:** `pm4 q07-remaining-mslk-0x00-bits` (registered in [`research-manifest.json`](research-manifest.json), `rowId: "Q07"`, `invocation: "support-class"`).

## Question and rivals

- **Q:** What do the remaining `MSLK._0x00` bits mean?
- **(a)** flag `0x01` = fully shared edge.
- **(b)** flag `0x02` = partly shared collinear edge.
- **(c)** flag `0x04` = non-collinear edge.
- **(d)** bit `0x08` = higher target.
- **Prior (not a rival):** bit `0x10` = local/same-tile (phase-5 §Results; not tested by this geometry probe).

The register's named next test is exactly this four-way geometry measurement, with a flag-1 full-share positive control (`672,246/672,246`) and shuffled-label / wrong-target negatives.

## Field layout (verified against the reader)

`Pm4ResearchReader.ParseMslk` reads a 20-byte stride: `0x00` u8 `TypeFlags`; `0x01` u8 `Subtype` (source-polygon edge ordinal, reference §4.3); `0x02` u16 zero; `0x04` u32 `GroupObjectId`; `0x08` i24 `MspiFirstIndex`; `0x0B` u8 `MspiIndexCount`; `0x0C` u32 `LinkId` (target tile id); **`0x10` u16 `RefIndex`** (target `MSUR` index); `0x14` u16 `SystemFlag`. The task brief's "`0x10` u32 target MSUR index" is a mis-width; the reader is the authority and reads a u16 at `0x10` plus a u16 at `0x14`.

## Method

New read-only core probe [`Pm4MslkFlagBitProbe.cs`](../../../src/core/WowViewer.Core.PM4/Research/Pm4MslkFlagBitProbe.cs) loads every `*.pm4`, builds each `MSUR` polygon from its `MSVI`→`MSVT` window, resolves each `MSLK` record's source surface (first owning `MSUR` window) and target surface (same tile or cross-tile via the `LinkId` marker), and measures four geometric quantities per link:

1. **Endpoint-on-target** — both source-edge endpoints within 0.1 yd of the target polygon boundary (3D point-to-segment distance). Reproduces the register's Exp L1 full-share measurement.
2. **Collinearity** — all four endpoints of the source and nearest target edge within 0.1 yd of both infinite edge lines (angle and offset together).
3. **Edge separation** — 3D distance between the source and nearest target edge midpoints, plus the minimum endpoint-to-segment gap.
4. **Target height delta** — signed `targetMid.Z - sourceMid.Z`.

The target edge is defined as the target-polygon edge nearest the source edge midpoint (minimum point-to-segment distance). This is a probe definition, not a decoded field: it asks "does the target polygon have an edge that shares this line?", which is exactly the rival set.

Thin CLI [`Pm4MslkFlagBitSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4MslkFlagBitSupport.cs) exposes `inspect pm4 q07-remaining-mslk-0x00-bits`; focused tests [`Pm4MslkFlagBitProbeTests.cs`](../../../tests/WowViewer.Core.PM4.Tests/Pm4MslkFlagBitProbeTests.cs) cover each metric and the controls with synthetic geometry. `Program.cs` received one dispatch case and one help line; the harness's `InvokeSupportClass` received one case so `pm4 research drive` can run the probe in-process. All permutations use seed `20261206`; no per-link data is exported; no client roots, GPU, viewer runtime or production reader/writer is touched. The companion ADT is a census-only fixture — no ADT bytes are read.

## Exact commands and exit status

All commands run from `i:/parp/parp-tools`.

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `dotnet build wow-viewer/WowViewer.slnx -c Debug --nologo -m:1` | 0 | `Build succeeded. 564 Warning(s) 0 Error(s)` (warnings pre-existing) |
| 2 | `dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --filter "FullyQualifiedName~MslkFlagBit" --nologo` | 0 | `Passed! - Failed: 0, Passed: 9, Skipped: 0, Total: 9, Duration: 44 ms` |
| 3 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 q07-remaining-mslk-0x00-bits --input wow-viewer/test_data/development/World/Maps/development --adt-dir wow-viewer/test_data/development/World/Maps/development --output wow-viewer/specs/279-decode-pm4-format/evidence/mslk-flag-bits-2026-12-07.json` | 0 | 502 files read (114 zero-byte, 309 with geometry); 1,273,335 MSLK records; JSON written |
| 4 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 research drive --dry-run --max-iterations 2` | 0 | `[1] Q07 run-probe` (not `emit-spec`); `[2] Q09 emit-spec`; stop at Q09 |

## Criterion → evidence (real output)

| Criterion | Measured output | Verdict |
|---|---|---|
| Corpus loaded, zero-byte files retained | `files: 502 (zero-byte 114, with geometry 309)`; 616 `.pm4` enumerated | PASS |
| Link census matches the receipted adjacency probe | `MSLK records: 1,273,335; resolved targets 1,272,221, unresolved 1,114; invalid source ordinals 0; invalid source geometry 0` | PASS |
| Only the 10 documented flag values occur | exact groups: `0x01, 0x02, 0x04, 0x0A, 0x0C, 0x11, 0x12, 0x14, 0x1A, 0x1C` | PASS |
| **Rival (a) flag `0x01` = fully shared edge** | `0x01`: `669,956/669,956 = 1.0000` on-target, `1.0000` collinear, mean separation `0.0000`, mean dZ `0.0000`; `0x11` (`0x01+0x10`): `3,954/3,954 = 1.0000` on-target and collinear, separation `0.0000`; bit `0x01` set: `673,910/673,910 = 1.0000` | **SUPPORTED** |
| **Rival (b) flag `0x02` = partly shared collinear** | `0x02`: `158,369/450,670 = 0.3514` on-target, `244,470/450,670 = 0.5425` collinear, mean separation `1.5038` (median `0.6971`), mean gap `0.2080`, mean dZ `-0.1595`, `37.90%` target higher | **PARTIALLY SUPPORTED** (collinear 54.25% vs 0.27% for `0x04` and 41.11% for the non-flag-1 base; not uniform) |
| **Rival (c) flag `0x04` = non-collinear** | `0x04`: `1,028/54,696 = 0.0188` on-target, `145/54,696 = 0.0027` collinear, mean separation `1.5974`, mean dZ `-0.4242`; bit `0x04` set: `145/78,672 = 0.0018` collinear | **SUPPORTED** |
| **Rival (d) bit `0x08` = higher target** | bit `0x08` set: `0/88,465` on-target, `0` collinear, mean dZ `+1.0808`, `84,860/88,465 = 0.9592` target higher; exact `0x0A` `97.57%` higher (mean dZ `+1.0992`), `0x0C` `91.33%` (`+1.0270`), `0x1A` `97.85%` (`+1.1852`), `0x1C` `97.87%` (`+1.0064`) | **SUPPORTED** |
| Bit `0x10` geometry is mixed, not a geometry bit | bit `0x10` set: `4,681/9,458 = 0.4949` on-target, `5,280/9,458 = 0.5583` collinear; clear: `0.6568` / `0.7243`; the set population is a mix of `0x11` (full share), `0x12` (partly shared), `0x14` (non-collinear), `0x1A`, `0x1C` | **INCONCLUSIVE** (locality not tested) |
| Positive control — flag-1 full-share set | `673,910/673,910 = 1.0000 pass=True`; exact `0x01` arm `669,956/669,956 = 1.0000` | PASS |
| Negative control — shuffled flag labels (seed 20261206) | `441,770/673,910 = 0.6555`, separation `0.3445`; a priori absolute `<0.50` arm **fails**; relative `>0.20` arm passes | PASS (relative) / see limitation 3 |
| Negative control — wrong-target links | `523/1,272,219 = 0.0004 pass=True` | PASS |
| Fixture — companion ADT census | `present=True, files=1,225, zero-byte=342`; probe completed, no crash | PASS |
| Deterministic synthetic coverage | 9/9 focused tests pass, including each metric, cross-tile resolution, shuffled-label separation, wrong-target collapse, missing-ADT and small-denominator inconclusive | PASS |
| Q07 is now runnable by the driver | `drive --dry-run --max-iterations 2` prints `[1] Q07 run-probe` and advances to `[2] Q09 emit-spec` | PASS |

Full per-flag and per-bit rows, controls and notes are in [`mslk-flag-bits-2026-12-07.json`](mslk-flag-bits-2026-12-07.json).

## Controls

- **Positive:** bit-`0x01` full-share set `673,910/673,910 = 1.0000` on-target and collinear, zero separation and zero height delta. The exact-`0x01` arm is also `1.0000` (`669,956/669,956`).
- **Negative (shuffled labels):** fixed-seed label shuffle gives `0.6555` against the real `1.0000`, a separation of `0.3445`. The a priori absolute `<0.50` threshold is **not** met because the corpus base rate of "both endpoints on target" is `834,034/1,272,221 = 0.6556` (dominated by the full-share populations). The relative arm (`>0.20` separation) passes; both arms are reported.
- **Negative (wrong target):** pairing each source edge with a random same-tile polygon other than itself collapses the rate to `523/1,272,219 = 0.0004`.
- **Fixture:** the companion-ADT directory is a census only (`1,225` files, `342` zero-byte); a missing or zero-byte directory does not crash the probe (covered by a focused test).

## Limitations

1. The target edge is a **probe definition** (nearest target-polygon edge to the source edge midpoint), not a decoded field. An `MSLK` record carries only the source edge ordinal.
2. Collinearity is a 3D test (all four endpoints within 0.1 yd of both infinite edge lines). A target that is collinear in XY but offset in Z is correctly reported as non-collinear; this is why the `0x08` population has `0%` collinearity.
3. The shuffled-label control's a priori absolute `<0.50` threshold is not met (`0.6555`). The corpus base rate of "both endpoints on target" is `65.56%`, so an absolute threshold below the base rate is not achievable by any label permutation. The relative separation (`0.3445`) is the meaningful control and is reported alongside the failed absolute arm rather than hidden.
4. The register's Exp L1 denominator (`672,246`) is not exactly reproduced: the bit-`0x01` population is `673,910` valid links (`674,453` total, `543` unresolved) and the exact-`0x01` population is `669,956`. The rate is `1.0000` in all three; the difference is a denominator-definition / corpus-snapshot difference, not a contradiction.
5. Bit `0x10` is **not** tested for locality. The probe resolves cross-tile targets but does not stratify by tile locality, so the phase-5 "local/same-tile" prior is neither confirmed nor refuted. Its geometry is mixed because its population is a mix of the other bits.
6. Flag `0x02` is only **partially** supported: `54.25%` collinear is enriched relative to flag `0x04` (`0.27%`) and the non-flag-1 base (`41.11%`), but `45.75%` of flag-2 links are not collinear within 0.1 yd. The rival is directionally supported, not confirmed.
7. The gap metric is the minimum endpoint-to-segment distance; it is exact for disjoint/collinear edges and approximate for crossing edges.
8. No companion ADT bytes, client roots, GPU, training, viewer runtime, screenshots, FPS, audio or real-client proof were used. Compilation and synthetic unit tests prove arithmetic and wiring only; the real-file numbers above come from command 3, not from the tests.
9. This receipt changes no status in the coverage-gap register, `tasks.md`, `spec.md`, the PM4 reference or any memory-bank file. The primary agent owns that integration.

## Disposition

**Partially answered (status unchanged), materially advanced.** The geometry rivals for bits `0x01`, `0x04` and `0x08` are resolved with decisive separation: flag `0x01` is a fully shared edge (`1.0000` on-target and collinear, zero separation), flag `0x04` is non-collinear (`0.27%` collinear), and bit `0x08` marks a higher target (`95.92%` higher, mean `+1.08` yd). Flag `0x02` is directionally supported as "partly shared collinear" (`54.25%` collinear vs `0.27%` for flag `0x04`) but is not uniform. Bit `0x10` remains untested for locality, so the row is **not** promoted to Resolved: the register's "remaining bits" question still has one open bit. The register and reference §7 Q07 are therefore left unchanged; the "what remains" text is now narrower (bit `0x10` locality, and the `45.75%` non-collinear flag-2 population) and should be updated by the primary agent when bit `0x10` is measured.

## Write containment

Created: this receipt, [`mslk-flag-bits-2026-12-07.json`](mslk-flag-bits-2026-12-07.json), the core probe, the CLI support class and the focused test file. Modified: `Program.cs` (one dispatch case, one help line), `Pm4ResearchHarnessSupport.cs` (one `InvokeSupportClass` case so `drive` can run the probe) and `research-manifest.json` (one `registeredProbes` entry plus Q07's `probeCommand`). No frozen reader, `MpqArchiveCatalog.cs`, `IArchiveReader.cs`, `AlphaWdtWriter.cs`, `WorldScene`, `ViewerApp`, UI, About-box, Special-Thanks, menu or viewer-service file was touched. Nothing was staged or committed.
