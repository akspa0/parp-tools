# Phase 2V — stretched `MSUR._0x1C == 0` vertical-extent probe — 2026-12-07

**Type:** §9.2-style research receipt. **Scope:** read-only. **Owning spec:** 279 (`FR-003`, `FR-005`, `SC-005`).
**Question:** Q18 — What sets the vertical extent of stretched `_0x1c == 0` surfaces.
**Harness origin:** the `pm4 research drive` loop after Q09. The driver emitted
[`probe-spec.json`](../../../output/pm4-research/probe-spec.json) for Q18 with the next test
"Per-vertex over-water test: for each `_0x1c == 0` surface vertex, compare Z to companion MH2O surface
and ADT ground, with a shuffled-vertex control. Read-only probe."
**Model pin:** `tencent/hy4-flash` (fallback; `openrouter/deepseek/deepseek-v4.1-flash-1017` unavailable).

## Authority and premise check

- **Authority:** Titi's PM4 document, upstream
  <https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md>, and the phase-2j placement-Z receipt
  [`phase-2j-msur-placement-z-2026-12-06.md`](phase-2j-msur-placement-z-2026-12-06.md). The phase-2j
  receipt establishes `MSUR._0x1C` as the placement Z for ordinary floors and `0.0f` as the
  unattributed/doodad bucket. These are external/earlier claims, not re-derived here.
- **Premise carried forward:** the register's Q18 row records 32,567 tall surfaces, 9,789 non-Z-dominant
  (30.1%), 485,525 short surfaces, 55,700 non-Z-dominant (11.5%), a 2.6× enrichment, and 70% still
  Z-dominant. §7's per-vertex over-water test had not been run. This receipt runs it.
- **Corpus premise correction (material):** the development root ADTs are an older format with reversed
  fourCC tags (`REVM`/`RDHM`/`KNCM`/`TVCM`/`O2HM`) and absolute, non-interleaved MCVT heights. A scan of
  the 466 root ADTs found 352 starting with `REVM`, 0 standard-first-tag files, and 151 carrying an
  `MH2O`/`O2HM` chunk. The probe handles both the reversed and normal tag forms; the development corpus
  is the reversed form.

## Question and rivals

- **Q:** What sets the vertical extent of stretched `_0x1c == 0` surfaces?
- **(a) water surface height (MH2O):** the vertex Z tracks the companion MH2O water-surface height at
  the vertex's XY.
- **(b) companion ADT ground height (MCVT):** the vertex Z tracks the companion ADT ground height at the
  vertex's XY.
- **(c) other vertical extent source:** neither (a) nor (b) explains the vertex Z; the extent comes from
  the surface's own geometry (for example a vertical wall) or another source.

## Method

New read-only core analyzer
[`Pm4StretchedSurfaceVerticalExtentProbe.cs`](../../../src/core/WowViewer.Core.PM4/Research/Pm4StretchedSurfaceVerticalExtentProbe.cs)
loads every `*.pm4`, extracts each `MSUR._0x1C == 0` surface whose vertex Z extent exceeds 1 yd, and
compares every vertex to the companion root ADT:

- **Ground:** bilinear interpolation of the 9×9 MCVT outer grid at the vertex's placement-space XY.
- **Water:** nearest-cell sample of the MH2O heightmap vertex formats (LVF 0/1) at the vertex's XY.

The coordinate mapping is the measured placement-space convention: for a PM4 filename
`map_<first>_<second>`, `rawX = MapOrigin - placement.X = second*TileSize + chunkY*ChunkSize +
rowOuter*SubCell` and `rawY = MapOrigin - placement.Y = first*TileSize + chunkX*ChunkSize +
col*SubCell`; the MCNK header's `indexX` is the column and `indexY` the row. The probe reports each
rival's denominator, median/mean absolute residual and the fraction within 0.1 yd, and names the rival
with the lower median. Thin CLI
[`Pm4StretchedSurfaceVerticalExtentSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4StretchedSurfaceVerticalExtentSupport.cs)
and focused tests
[`Pm4StretchedSurfaceVerticalExtentProbeTests.cs`](../../../tests/WowViewer.Core.PM4.Tests/Pm4StretchedSurfaceVerticalExtentProbeTests.cs)
were added; [`Program.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Program.cs) received one
dispatch case and one help line, and
[`Pm4ResearchHarnessSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4ResearchHarnessSupport.cs)
received one in-process dispatch case. The probe is registered in
[`research-manifest.json`](research-manifest.json) exactly as the driver spec's
`registration.registeredProbesEntry` says, and the Q18 row's `probeCommand` is set. Every permutation
uses the fixed seed `20261206`; ordering is stable; the JSON has no timestamps.

## Exact commands and exit status

All commands run from `i:/parp/parp-tools`.

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `dotnet build wow-viewer/WowViewer.slnx -c Debug --nologo` | 0 | `Build succeeded.` `0 Error(s)` (567 pre-existing warnings) |
| 2 | `dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --filter "FullyQualifiedName~StretchedSurfaceVerticalExtent" --nologo` | 0 | `Passed! - Failed: 0, Passed: 10, Skipped: 0, Total: 10, Duration: 93 ms` |
| 3 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 q18-what-sets-the-vertical-extent-of-stretched-0 --input wow-viewer/test_data/development/World/Maps/development --adt-dir wow-viewer/test_data/development/World/Maps/development` | 0 | 616 files read; 123 companion ADT tiles; 62 with MH2O; per-rival numbers below |
| 4 | command 3 with `--output wow-viewer/specs/279-decode-pm4-format/evidence/stretched-surface-vertical-extent-2026-12-07.json` | 0 | JSON written |
| 5 | command 4 repeated to `wow-viewer/output/tmp/q18-rerun.json`, then `Get-FileHash ... -Algorithm SHA256` on both | 0 | `26034E01EB2F33B57AFCA6A2629FAE6F2D6F5C1C90E59735A872D442B59E325D` both runs — byte-identical; temporary rerun file deleted |
| 6 | `dotnet ... pm4 research drive --dry-run --max-iterations 2` | 0 | `[1] Q18 run-probe` (not `emit-spec`); `[2] Q20 emit-spec` |
| 7 | `git status --short` scoped to the named files | 0 | 3 modified (`research-manifest.json`, `Pm4ResearchHarnessSupport.cs`, `Program.cs`), 4 new (probe, tests, CLI support, evidence JSON) |

No client roots, GPU, training, viewer runtime, screenshots or real-client proof were used.

## Criterion → evidence (real output)

| Criterion | Measured output | Verdict |
|---|---|---|
| Corpus loaded | `files: 616 (zero-byte 114, with MSUR 309, companion ADT tiles 123, with MH2O 62)` | PASS |
| Stretched population | `zero-_0x1C surfaces: 186060; stretched (> 1 yd): 100920; stretched vertices: 352219` | PASS |
| **(a) water surface height (MH2O)** | `den=21684 within=120 rate=0.0055 median=18.8221 mean=40.5718` | does-not-support-water |
| **(b) companion ADT ground height (MCVT)** | `den=111229 within=105 rate=0.0009 median=42.0979 mean=76.4696` | does-not-support-ground |
| Better rival (lower median) | `water surface height (water median 18.8221 < ground median 42.0979)` | water is marginally better, but both fail the 0.1-yd tolerance |
| **Negative: shuffled vertex Z (seed 20261206), ground** | true `median=42.0979`; shuffled `median=107.2771`; delta `+65.1791` | control separates |
| **Negative: shuffled vertex Z (seed 20261206), water** | true `median=18.8221`; shuffled `median=101.2439`; delta `+82.4218` | control separates |
| **Negative: wrong-tile companion ADT, ground** | true `median=42.0979`; wrong-tile `median=47.8155`; delta `+5.7176` | control separates weakly |
| **Negative: wrong-tile companion ADT, water** | true `median=18.8221`; wrong-tile `median=27.9645`; delta `+9.1424` | control separates weakly |
| Fixture: missing/zero-byte companion | `den=0`; no crash | PASS |
| Determinism | SHA-256 identical across two runs | PASS |

Full per-rival detail, controls and notes are in
[`stretched-surface-vertical-extent-2026-12-07.json`](stretched-surface-vertical-extent-2026-12-07.json).

## Controls

- **Positive:** the discriminating population is the stretched `_0x1C == 0` surface set (100,920
  surfaces, 352,219 vertices). The probe measures both named rivals on the same vertices.
- **Negative — shuffled vertex Z (seed `20261206`):** the ground median rises `42.0979 → 107.2771`
  (delta `+65.1791`) and the water median rises `18.8221 → 101.2439` (delta `+82.4218`) on the same
  XY samples. The pairing is meaningful; the true medians are not an artefact of the sample set.
- **Negative — wrong-tile companion ADT:** the ground median rises `42.0979 → 47.8155` (delta
  `+5.7176`) and the water median rises `18.8221 → 27.9645` (delta `+9.1424`). The separation is real
  but weaker than the shuffled control, because terrain and water heights recur across tiles.
- **Fixture — missing/zero-byte companion:** a tile without a companion ADT contributes no samples and
  does not crash the probe (`den=0`).

## Limitations

1. **Neither rival explains the vertex Z.** The ground median residual is `42.0979` yd and the water
   median is `18.8221` yd, both far above the 0.1-yd tolerance. The water surface is marginally better
   (`18.8221 < 42.0979`), but the result supports rival (c), "other vertical extent source", not (a) or
   (b). The probe does not identify that source.
2. **Coverage is partial.** Only 123 of the 309 MSUR-bearing PM4 tiles have a matching root ADT, and
   only 62 of those carry MH2O. The ground denominator is `111229/352219` vertices and the water
   denominator is `21684/352219`. Tiles without a companion contribute no evidence.
3. **MH2O sampling is nearest-cell, not bilinear.** The MH2O heightmap vertex formats (LVF 0/1) are
   sampled at the cell containing the vertex XY. A LiquidObject id or a texture-map format is skipped
   rather than misread as heights. The development corpus's MH2O is the reversed `O2HM` form.
4. **The MCVT ground is bilinear from the 9×9 outer grid.** The inner 8×8 vertices are not used. The
   development ADTs are absolute, non-interleaved MCVT; standard ADTs are relative to the MCNK base
   height at `0x70`. Both are handled, but only the development form is exercised by the real run.
5. **The 1-yd "stretched" threshold and 0.1-yd tolerance are reporting conventions**, not semantic
   decisions. A different threshold changes the population; the JSON records both values.
6. **No status change.** The register's Q18 row and the reference §7 Q18 remain **Partially answered**.
   The per-vertex over-water test has now been run, but it does not identify the actual vertical-extent
   source, so the status is unchanged. The register/reference were deliberately not edited.
7. **Compilation and synthetic unit tests prove arithmetic, parsing and control wiring only.** The
   real-file numbers above come from command 3, not from the tests. No runtime, visual, FPS, audio or
   client behaviour is claimed.

## Disposition

**Partially answered (unchanged).** The per-vertex over-water test was run on 100,920 stretched
`_0x1C == 0` surfaces (352,219 vertices). Neither named rival explains the vertex Z: the companion ADT
ground height has median absolute residual `42.0979` yd (`105/111229` within 0.1 yd) and the MH2O water
surface has median `18.8221` yd (`120/21684` within 0.1 yd). The water surface is marginally better, but
both are far above the 0.1-yd tolerance, so the result supports the "other vertical extent source"
rival. The shuffled-vertex control (`42.0979 → 107.2771` ground, `18.8221 → 101.2439` water) and the
wrong-tile control (`42.0979 → 47.8155` ground, `18.8221 → 27.9645` water) both separate, so the
measurement is meaningful. The actual source of the vertical extent remains unidentified; the register
and reference statuses are unchanged. No status in the coverage-gap register is changed by this receipt;
the primary agent owns that integration.

## Write containment

Created: this receipt,
[`stretched-surface-vertical-extent-2026-12-07.json`](stretched-surface-vertical-extent-2026-12-07.json),
[`Pm4StretchedSurfaceVerticalExtentProbe.cs`](../../../src/core/WowViewer.Core.PM4/Research/Pm4StretchedSurfaceVerticalExtentProbe.cs),
[`Pm4StretchedSurfaceVerticalExtentSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4StretchedSurfaceVerticalExtentSupport.cs),
[`Pm4StretchedSurfaceVerticalExtentProbeTests.cs`](../../../tests/WowViewer.Core.PM4.Tests/Pm4StretchedSurfaceVerticalExtentProbeTests.cs).
Modified: [`research-manifest.json`](research-manifest.json) (one `registeredProbes` entry and the Q18
row's `probeCommand`), [`Program.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Program.cs) (one
dispatch case, one help line), [`Pm4ResearchHarnessSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4ResearchHarnessSupport.cs)
(one in-process dispatch case). No frozen reader, `MpqArchiveCatalog.cs`, `IArchiveReader.cs`,
`AlphaWdtWriter.cs`, `WorldScene`, `ViewerApp`, UI, About-box, Special-Thanks, menu or viewer-service
file was edited. Nothing was staged or committed. The temporary determinism-rerun JSON under
`output/tmp/` was deleted.
