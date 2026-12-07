# Phase 2W — MSUR floor vertices as a terrain-height source probe — 2026-12-07

**Type:** §9.2-style research receipt. **Scope:** read-only. **Owning spec:** 279 (`FR-003`, `FR-005`, `SC-005`).
**Question:** Q20 — Whether `MSUR` floor surfaces are a further terrain-height source.
**Harness origin:** the `pm4 research drive` loop after Q18. The driver emitted
[`probe-spec.json`](../../../output/pm4-research/probe-spec.json) for Q20 with the next test
"Compare MSUR floor vertices to companion ADT/MCVT heights and to MPRL samples on the same tiles, with a
shuffled-vertex control; report coverage and median error for all three sources. Read-only probe."
**Model pin:** `tencent/hy4-flash` (fallback; `openrouter/deepseek/deepseek-v4.1-flash-1017` unavailable).

## Authority and premise check

- **Authority:** Titi's PM4 document, upstream
  <https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md>, the phase-2j placement-Z receipt
  [`phase-2j-msur-placement-z-2026-12-06.md`](phase-2j-msur-placement-z-2026-12-06.md) and the phase-2v
  stretched-surface receipt [`phase-2v-stretched-surface-vertical-extent-2026-12-07.md`](phase-2v-stretched-surface-vertical-extent-2026-12-07.md).
  `MPRL` is the ground-contact stream; `MPRR` is the 16-byte adaptive quadtree with classification and a
  quarter-yard liquid height but no terrain Z. These are external/earlier claims, not re-derived here.
- **Premise carried forward:** the register's Q20 row records 1,930,146 `MSUR` vertices, 180,588 (9.4%)
  within 1.0 yd of an `MPRL` sample, median height error 1.08; `MPRL` is the better-supported terrain-height
  source (median 0.202 yd vs terrain, 80.8% within 1 yd) and `MPRR` carries no terrain Z. The named
  per-vertex comparison of `MSUR` floor vertices to companion ADT/MCVT heights and to `MPRL` samples had not
  been run. This receipt runs it.
- **Corpus premise:** the development root ADTs are an older format with reversed fourCC tags and absolute,
  non-interleaved MCVT heights; the same `Pm4CompanionAdtTerrain` parser used by the Q18 probe handles both
  forms. The real run resolved 123 companion ADT tiles out of 309 MSUR-bearing PM4 tiles.

## Question and rivals

- **Q:** Are `MSUR` floor surfaces a further terrain-height source?
- **(a) MSUR floor vertices as terrain-height samples:** each class-`0x03` floor vertex Z tracks the
  companion ADT MCVT ground height at its XY.
- **(b) MPRL samples as terrain-height source:** each `MPRL` ground contact Z tracks the companion ADT MCVT
  ground height at its XY.
- **(c) MPRR has no terrain Z:** `MPRR` is structurally inapplicable as a terrain-height source.

## Method

New read-only core analyzer
[`Pm4MsurTerrainHeightSourceProbe.cs`](../../../src/core/WowViewer.Core.PM4/Research/Pm4MsurTerrainHeightSourceProbe.cs)
loads every `*.pm4`, extracts each class-`0x03` `MSUR` floor polygon with at least three indices, and
collects its distinct `(file, MSVT index)` vertices. Each vertex is converted to ADT placement space with
`Pm4CoordinateService.Pm4LocalToAdtPlacement`, and the companion MCVT ground height is sampled bilinearly
from the 9×9 outer grid at its XY. Every `MPRL` record on the same tile is converted with
`Pm4CoordinateService.MprlToAdtPlacement` and sampled the same way. The report gives each source's total
samples, companion-ADT denominator, coverage, median/mean absolute residual and the fraction within 0.1 yd,
and names the source with the lower median. `MPRR` is reported as structurally not applicable.

The probe runs shuffled-vertex (seed `20261206`), wrong-tile companion-ADT and missing/zero-byte companion
controls. Thin CLI
[`Pm4MsurTerrainHeightSourceSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4MsurTerrainHeightSourceSupport.cs)
and focused tests
[`Pm4MsurTerrainHeightSourceProbeTests.cs`](../../../tests/WowViewer.Core.PM4.Tests/Pm4MsurTerrainHeightSourceProbeTests.cs)
were added; [`Program.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Program.cs) received one dispatch
case and one help line, and
[`Pm4ResearchHarnessSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4ResearchHarnessSupport.cs)
received one in-process dispatch case. The probe is registered in
[`research-manifest.json`](research-manifest.json) exactly as the driver spec's
`registration.registeredProbesEntry` says, and the Q20 row's `probeCommand` is set. Every permutation uses
the fixed seed; ordering is stable; the JSON has no timestamps.

## Exact commands and exit status

All commands run from `i:/parp/parp-tools`.

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `dotnet build wow-viewer/WowViewer.slnx -c Debug --nologo` | 0 | `Build succeeded.` `0 Error(s)` (567 pre-existing warnings) |
| 2 | `dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --filter "FullyQualifiedName~MsurTerrainHeightSource" --nologo` | 0 | `Passed! - Failed: 0, Passed: 9, Skipped: 0, Total: 9, Duration: 65 ms` |
| 3 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 q20-whether-msur-floor-surfaces-are-a-further-te --input wow-viewer/test_data/development/World/Maps/development --adt-dir wow-viewer/test_data/development/World/Maps/development` | 0 | 616 files read; 123 companion ADT tiles; per-source numbers below |
| 4 | command 3 with `--output wow-viewer/specs/279-decode-pm4-format/evidence/msur-terrain-height-source-2026-12-07.json` | 0 | JSON written |
| 5 | command 4 repeated to `wow-viewer/output/tmp/q20-rerun.json`, then `Get-FileHash ... -Algorithm SHA256` on both | 0 | `375B638FD3CB01A218926EDE11EB874ECA34362B1FCF8D80492A2F5F735FACED` both runs — byte-identical; temporary rerun file deleted |
| 6 | `dotnet ... pm4 research drive --dry-run --max-iterations 2` | 0 | `[1] Q20 run-probe` (not `emit-spec`) |
| 7 | `git status --short` scoped to the named files | 0 | 3 modified (`research-manifest.json`, `Pm4ResearchHarnessSupport.cs`, `Program.cs`), 5 new (probe, tests, CLI support, evidence JSON, this receipt) |

No client roots, GPU, training, viewer runtime, screenshots or real-client proof were used.

## Criterion → evidence (real output)

| Criterion | Measured output | Verdict |
|---|---|---|
| Corpus loaded | `files: 616 (zero-byte 114, with MSUR 309, companion ADT tiles 123)` | PASS |
| Floor population | `floor surfaces (class 0x03): 184356; distinct floor vertices: 366632; MPRL contacts: 178588` | PASS |
| **(a) MSUR floor vertices as terrain-height samples** | `total=366632 den=108785 cov=0.2967 within=129 rate=0.0012 median=53.3060 mean=91.4668` | does-not-support |
| **(b) MPRL contacts as terrain-height source** | `total=178588 den=69652 cov=0.3900 within=1450 rate=0.0208 median=24.7246 mean=67.8322` | does-not-support |
| **(c) MPRR terrain quadtree** | `total=0 den=0 median=-` — `not-applicable (no terrain Z)` | structurally inapplicable |
| Better source (lower median) | `MPRL contacts (MPRL median 24.7246 < MSUR median 53.3060 (den 69652/178588 vs 108785/366632))` | MSUR is worse than MPRL |
| **Negative: shuffled vertex Z (seed 20261206), MSUR** | true `median=53.3060`; shuffled `median=130.4717`; delta `+77.1657` | control separates |
| **Negative: shuffled vertex Z (seed 20261206), MPRL** | true `median=24.7246`; shuffled `median=57.7735`; delta `+33.0489` | control separates |
| **Negative: wrong-tile companion ADT, MSUR** | true `median=53.3060`; wrong-tile `median=65.5520`; delta `+12.2460` | control separates weakly |
| **Negative: wrong-tile companion ADT, MPRL** | true `median=24.7246`; wrong-tile `median=27.9285`; delta `+3.2039` | control separates weakly |
| Fixture: missing/zero-byte companion | `den=0`; no crash | PASS |
| Determinism | SHA-256 identical across two runs | PASS |

Full per-source detail, controls and notes are in
[`msur-terrain-height-source-2026-12-07.json`](msur-terrain-height-source-2026-12-07.json).

## Controls

- **Positive:** the discriminating population is the class-`0x03` floor set (184,356 surfaces, 366,632
  distinct vertices) and the `MPRL` contact set (178,588 contacts) on the same tiles. The probe measures
  both named sources on the same companion-ADT terrain.
- **Negative — shuffled vertex Z (seed `20261206`):** the MSUR median rises `53.3060 → 130.4717`
  (delta `+77.1657`) and the MPRL median rises `24.7246 → 57.7735` (delta `+33.0489`) on the same XY
  samples. The pairing is meaningful; the true medians are not an artefact of the sample set.
- **Negative — wrong-tile companion ADT:** the MSUR median rises `53.3060 → 65.5520` (delta `+12.2460`)
  and the MPRL median rises `24.7246 → 27.9285` (delta `+3.2039`). The separation is real but weaker than
  the shuffled control, because terrain heights recur across tiles.
- **Fixture — missing/zero-byte companion:** a tile without a companion ADT contributes no samples and
  does not crash the probe (`den=0`).

## Limitations

1. **Neither source is usable at 0.1 yd.** The MSUR floor median residual is `53.3060` yd
   (`129/108785` within 0.1 yd) and the MPRL median is `24.7246` yd (`1450/69652` within 0.1 yd). MSUR is
   worse than MPRL, but neither is a terrain-height source at the reporting tolerance.
2. **The MPRL figure does not reproduce the register's prior 0.202-yd median.** The register's
   `pm4-anomaly-sweep` evidence reports MPRL median error 0.202 yd vs terrain and 80.8% within 1 yd; this
   probe measures `24.7246` yd median and 2.08% within 0.1 yd. The two use different corpora, companion
   denominators and height sources, so the prior figure is not certified here and the discrepancy is not
   resolved by this probe.
3. **Coverage is partial.** Only 123 of the 309 MSUR-bearing PM4 tiles have a matching root ADT. The MSUR
   denominator is `108785/366632` (29.67%) and the MPRL denominator is `69652/178588` (39.00%). Tiles
   without a companion contribute no evidence.
4. **MCVT ground is bilinear from the 9×9 outer grid.** The inner 8×8 vertices are not used. The
   development ADTs are absolute, non-interleaved MCVT; standard ADTs are relative to the MCNK base height
   at `0x70`. Both are handled, but only the development form is exercised by the real run.
5. **Population conventions.** The floor population is `MSUR._0x00 == 0x03` with at least three indices;
   vertices are deduplicated by `(file, MSVT index)`; every `MPRL` record on the tile is counted. A
   different class filter or dedupe changes the denominators; the JSON records the construction.
6. **The wrong-tile MPRL control separates weakly** (`+3.2039`), because ground heights recur across
   tiles. The shuffled control is the decisive separation for both sources.
7. **No status change.** The register's Q20 row and the reference §7 Q20 remain **Partially answered**.
   The probe measures a relative comparison and does not identify a usable terrain-height source, so it
   does not resolve Q20. The register's "MSUR floors never evaluated as terrain-height samples" note is now
   stale, but that is not a status change; the register/reference were deliberately not edited and the
   primary agent owns that integration.
8. **Compilation and synthetic unit tests prove arithmetic, parsing and control wiring only.** The
   real-file numbers above come from command 3, not from the tests. No runtime, visual, FPS, audio or
   client behaviour is claimed.

## Disposition

**Partially answered (unchanged).** The per-vertex comparison was run on 184,356 class-`0x03` floor
surfaces (366,632 distinct vertices) and 178,588 `MPRL` contacts. MSUR floor vertices are a **worse**
terrain-height source than MPRL: median absolute residual `53.3060` yd (`129/108785` within 0.1 yd,
coverage 29.67%) versus MPRL `24.7246` yd (`1450/69652` within 0.1 yd, coverage 39.00%). `MPRR` is
structurally not applicable (no terrain Z). The shuffled-vertex controls (`53.3060 → 130.4717` MSUR,
`24.7246 → 57.7735` MPRL) and the wrong-tile controls (`53.3060 → 65.5520` MSUR, `24.7246 → 27.9285`
MPRL) both separate, so the relative comparison is meaningful. Neither source is usable at the 0.1-yd
tolerance, the MPRL figure does not reproduce the register's prior 0.202-yd median, and coverage is
partial, so Q20 is not resolved. The register and reference statuses are unchanged; the primary agent owns
any integration. No status in the coverage-gap register is changed by this receipt.

## Write containment

Created: this receipt,
[`msur-terrain-height-source-2026-12-07.json`](msur-terrain-height-source-2026-12-07.json),
[`Pm4MsurTerrainHeightSourceProbe.cs`](../../../src/core/WowViewer.Core.PM4/Research/Pm4MsurTerrainHeightSourceProbe.cs),
[`Pm4MsurTerrainHeightSourceSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4MsurTerrainHeightSourceSupport.cs),
[`Pm4MsurTerrainHeightSourceProbeTests.cs`](../../../tests/WowViewer.Core.PM4.Tests/Pm4MsurTerrainHeightSourceProbeTests.cs).
Modified: [`research-manifest.json`](research-manifest.json) (one `registeredProbes` entry and the Q20
row's `probeCommand`), [`Program.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Program.cs) (one
dispatch case, one help line), [`Pm4ResearchHarnessSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4ResearchHarnessSupport.cs)
(one in-process dispatch case). No frozen reader, `MpqArchiveCatalog.cs`, `IArchiveReader.cs`,
`AlphaWdtWriter.cs`, `WorldScene`, `ViewerApp`, UI, About-box, Special-Thanks, menu or viewer-service
file was edited. Nothing was staged or committed. The temporary determinism-rerun JSON under
`output/tmp/` was deleted.
