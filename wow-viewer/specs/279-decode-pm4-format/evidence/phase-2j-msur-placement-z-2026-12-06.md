# Phase 2J — `MSUR._0x1C` placement-Z / liquid-height discriminating probe — 2026-12-06

**Type:** §9.2-style research receipt. **Scope:** read-only. **Owning spec:** 279 (`FR-003`, `FR-005`, `SC-005`).
**Question:** Q05 — `MSUR._0x1c` when it is not a placement Z.
**Harness origin:** the `next` recommendation from the 2026-12-06 research-program continuation, verbatim: "Build a counterexample set of equal-elevation and scaled placements from _obj0.adt MDDF/MODF rows; test whether _0x1c tracks the WMO MODF height bit-exactly for those cases. Positive: 1,057/1,061 bit-exact external claim; negative: shuffled placement rows. Read-only probe."

## Authority and premise check

- **Authority:** fetched upstream Titi `PM4.md` at
  [`pm4-upstream-2026-12-06.md:1056`](../../../output/tmp/pm4-upstream-2026-12-06.md:1056) (community claim:
  `MSUR 0x1C = placement Z`, WMO MODF height, 0 for M2s),
  [`:1086`](../../../output/tmp/pm4-upstream-2026-12-06.md:1086) (tile + 8 neighbours gives 1057/1061 objects;
  4 unmatched are bit-0x04 floors with a WMO liquid height),
  [`:1147`](../../../output/tmp/pm4-upstream-2026-12-06.md:1147) (class-20/21 bit-0x04 floors under WMO liquid;
  canals 95.474, moonwell 94.321, ziggurat slime) and
  [`:1150`](../../../output/tmp/pm4-upstream-2026-12-06.md:1150) (ziggurat `167.567 + 4.709`). Diffed in
  [`titi-upstream-delta-2026-12-06.md:89`](titi-upstream-delta-2026-12-06.md:89). Upstream URL:
  <https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md>. The primary agent re-fetched at task start
  (101,885 bytes, byte-identical to the earlier fetch). **No re-fetch was performed here** and the stale
  `.secrets/from_Titi/PM4.md` snapshot was not used as authority. These are external claims, not local receipts.
- **Premise carried forward:** the register's Q05 row records 332,032 nonzero values, 196,016 (59.0%) matching a
  placement Z in-file, 231,383 (69.7%) anywhere, and 230,280/271,603 (84.8%) within 0.001 yd. The named
  equal-height/scaled counterexample test had not been run. This receipt runs it.
- **Corpus premise correction (material):** the development ADTs are an older format with reversed fourCC tags
  (`REVM`/`XDMM`/`FDDM`/`FDOM`) and no MHDR; PM4 names are zero padded (`development_01_00.pm4`) while ADT names
  are not (`development_1_0_obj0.adt`). The minimal top-level chunk scanner follows
  [`Pm4MshdRectangleOriginProbe.cs:725`](../../../src/core/WowViewer.Core.PM4/Research/Pm4MshdRectangleOriginProbe.cs:725).
  A first run that stripped at the second underscore resolved 0 ADTs and 0 placement rows; it was discarded, not
  receipted. The corrected run resolves 263 companion ADTs and 64,388 placement rows.

## Question and rivals

- **Q:** Does nonzero `MSUR._0x1C` track a WMO MODF placement height bit-exactly, including equal-elevation and
  scaled placements, and do bit-0x04 class-20/21 floors instead carry a WMO liquid height?
- **(a) placement Z:** `_0x1C` is the IEEE-754 Z of the producing MODF placement; bit-exact identity should survive
  equal-Z and scaled counterexamples and collapse under shuffled/wrong-tile controls.
- **(b) independent surface height:** `_0x1C` is a floor/liquid height unrelated to the placement; bit-exact
  placement matching should be no better than the shuffled control, and bit-0x04 floors should match named liquid
  heights.
- **(c) ADT/PM4 build drift:** unmatched values are a build mismatch, not a decode failure. This probe measures the
  unmatched residual population but cannot distinguish build drift from moved/deleted objects without a
  build-matched client root (operator-owned).

## Method

New read-only core analyzer
[`Pm4MsurPlacementZProbe.cs`](../../../src/core/WowViewer.Core.PM4/Research/Pm4MsurPlacementZProbe.cs) loads every
`*.pm4`, extracts each nonzero `_0x1C` with its surface footprint in ADT placement space, groups by
`(file, raw)` into objects, and matches against MODF/MDDF rows from the tile and its eight neighbours using a
64-yard spatial grid and ±1-yard footprint padding. It reports two denominators: grouped objects and **distinct
WMO placement rows selected by a surface** (the arm directly comparable to upstream's 1,061 "objects"). It builds
the named counterexample sets (≥2 bit-exact-equal-Z candidates; scale word ≠ 1024), separates bit-0x04 class-20/21
floors, and runs shuffled-row (seed `20261206`), wrong-tile and non-bit04 controls. Thin CLI
[`Pm4MsurPlacementZSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4MsurPlacementZSupport.cs) and
focused tests [`Pm4MsurPlacementZProbeTests.cs`](../../../tests/WowViewer.Core.PM4.Tests/Pm4MsurPlacementZProbeTests.cs)
were added; [`Program.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Program.cs) received only one dispatch case
and one help line. Every permutation uses the fixed seed; ordering is stable; the JSON has no timestamps.

## Exact commands and exit status

All commands run from `i:/parp/parp-tools`.

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `dotnet build wow-viewer/WowViewer.slnx -c Debug --nologo` | 0 | `Build succeeded.` `0 Error(s)` (pre-existing warnings only) |
| 2 | `dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --filter "FullyQualifiedName~Pm4MsurPlacementZProbeTests" --nologo` | 0 | `Passed! - Failed: 0, Passed: 6, Skipped: 0, Total: 6, Duration: 77 ms` |
| 3 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 msur-placement-z --input wow-viewer/test_data/development/World/Maps/development --adt-dir wow-viewer/test_data/development/World/Maps/development --output wow-viewer/specs/279-decode-pm4-format/evidence/msur-placement-z-2026-12-06.json` | 0 | 616 files read; 263 companion ADTs; 64,388 placement rows; JSON written |
| 4 | command 3 repeated to `wow-viewer/output/tmp/msur-placement-z-rerun.json`, then `Get-FileHash ... -Algorithm SHA256` on both | 0 | `10F3DD15B16B0237B5DCDE89596FDC52C84E22F2A3035BBD23262B637C14DCA4` both runs — byte-identical; temporary rerun file deleted |
| 5 | `powershell -NoProfile -Command "$j=Get-Content <json> -Raw \| ConvertFrom-Json; ..."` | 0 | `criteria=20 residuals=25 notes=9` |

No client roots, GPU, training, viewer runtime, screenshots or real-client proof were used.

## Criterion → evidence (real output)

| Criterion | Measured output | Verdict |
|---|---|---|
| Corpus loaded | `files: 616 (zero-byte 114, with MSUR 309, ADT tiles 263)`; `nonzero surfaces: 332032; distinct (file, raw) objects: 1638; placement rows: 64388` | PASS |
| **(a) grouped-object bit-exact** | `den=993 matches=920 rate=0.9265 mae=1.7031`; within-0.001 `920/993` | supports placement Z |
| **(a) placement-object bit-exact (external-claim arm)** | `den=1066 matches=1052 rate=0.9869`; within-0.001 `1052/1066`; external `1057/1061 = 0.9962` | supports placement Z; exact external figure **not reproduced** (5 fewer matches, 5 larger denominator) |
| (a) non-bit04 contrast | `den=991 matches=920 rate=0.9284 mae=1.6970` | supports placement Z |
| **Counterexample: equal-elevation** | `den=509 matches=453 rate=0.8900 mae=2.6677`; within-0.001 `453/509` | weakens placement Z (below the 0.9 descriptive threshold) |
| **Counterexample: scaled** | `den=993 matches=920 rate=0.9265 mae=1.7031` — identical to baseline | placement Z survives scaling |
| **(b) bit-0x04 class-20/21 vs placement** | `den=2 matches=0 rate=0.0000 mae=4.7087`; `bit04-unmatched-by-placement den=2 matches=2 rate=1.0000` vs non-bit04 `0.9284` | supports liquid height on a tiny denominator |
| (b) named liquid heights (±0.001 yd) | canals `4/10 = 0.4000`; moonwell `1/10 = 0.1000`; ziggurat `1/10 = 0.1000`; bit-exact-to-decimal-literal `0` for all three | supports liquid height; decimal literals are rounded, so bit-exact-to-literal is not expected |
| (b) bit-0x04 height domain | `den=10 distinct=8 min=4.709 median=95.474 max=172.275` | descriptive; reproduces upstream's named values to 3 decimals |
| **Negative: shuffled placement rows (seed 20261206)** | true `920/993 = 0.9265`; shuffled `1/993 = 0.0010`; MAE `1.7031 → 84.8237` | control separates (925× rate ratio) |
| **Negative: wrong-tile placements** | true `0.9265`; wrong-tile `35/49 = 0.7143`; MAE `1.7031 → 4.3031` | control separates weakly (den=49) |
| Negative: wrong-tile bit-0x04 | `den=0` — no bit-0x04 object had a wrong-tile footprint candidate | inconclusive control |
| Determinism | 20 criteria, 25 residuals, 9 notes; SHA-256 identical across two runs | PASS |

Full per-criterion detail, the 25 bounded residuals and all notes are in
[`msur-placement-z-2026-12-06.json`](msur-placement-z-2026-12-06.json).

## Controls

- **Positive:** the placement-object arm reproduces the external claim directionally — `1052/1066 = 0.9869` against
  upstream `1057/1061 = 0.9962`. The grouped-object arm (`920/993 = 0.9265`) uses a different denominator because
  grouping by `(file, raw)` merges distinct objects that share a Z; both denominators are reported rather than
  selecting the more flattering one.
- **Negative — shuffled placement rows (seed `20261206`):** bit-exact collapses `0.9265 → 0.0010` and MAE rises
  `1.7031 → 84.8237` yd on the same 993 objects and the same footprints. This is the decisive control for rival (b).
- **Negative — wrong-tile placements:** bit-exact falls `0.9265 → 0.7143` on the 49 objects that had a wrong-tile
  footprint candidate. The separation is real but weaker than the shuffled control because many placement Z values
  recur across tiles.
- **Negative — non-bit04 contrast:** non-bit04 objects match at `0.9284`, bit-0x04 class-20/21 objects at `0.0000`
  (2 with candidates). The contrast supports the liquid-height reading but rests on a small population.
- **Named positive controls:** four bit-0x04 objects sit within 0.001 yd of the upstream canal height 95.474, one at
  moonwell 94.321 and one at ziggurat 172.276; the domain median is 95.474 and maximum 172.275.

## Limitations

1. The external `1057/1061` figure is **not reproduced exactly**: this corpus gives `1052/1066`. The difference is
   plausibly ADT coverage (263 resolved companion ADTs here vs the external research's 29 tiles) and the footprint
   candidate rule, but the external author's exact denominator is not in the fetched text. The directional claim
   (near-bit-exact placement Z) is supported; the exact count is not certified.
2. The grouped-object denominator (`993`) merges distinct objects sharing a Z, which is why its rate (`0.9265`) is
   lower than the placement-object arm (`0.9869`). Neither is called "the" object count; both are reported with
   their construction.
3. The equal-elevation counterexample rate `453/509 = 0.8900` falls below the probe's descriptive 0.9 threshold,
   so its verdict label is `does-not-support-placement-z`. That threshold is a reporting convention, not a semantic
   decision; 89.0% is still a high bit-exact rate. The 56 unmatched equal-elevation objects are not individually
   classified (plausibly moved/deleted objects or build drift).
4. The bit-0x04 class-20/21 population is small: 10 objects overall, only 2 with a footprint candidate in the 3×3
   neighbourhood, and the wrong-tile bit-0x04 control has denominator 0. The liquid-height reading is supported but
   not decisive. No MLIQ/MH2O bytes were read (no client root); the test is against upstream's named decimal heights
   within ±0.001 yd, not against in-file liquid records.
5. Candidate admission uses a ±1-yard footprint padding and a 64-yard spatial grid. Objects whose ADT placement
   moved outside their baked footprint are counted as unmatched; this is a measurement convention, not proof of
   decode failure. 263 companion ADTs were resolved; the remaining tiles contribute no placement evidence.
6. Compilation and synthetic unit tests prove arithmetic, matching and control wiring only. The real-file numbers
   above come from command 3, not from the tests. No runtime, visual, FPS, audio or client behaviour is claimed.

## Suggested functional names (operator request)

The probe confirms two distinct roles that should be named by function rather than offset:

| Current label | Suggested functional name | Evidence |
|---|---|---|
| `MSUR._0x1C` when nonzero and not bit-0x04 | `PlacementHeight` (or `SourcePlacementZ`) | bit-exact to MODF Z in `1052/1066` placement objects; collapses under shuffled rows |
| `MSUR._0x1C` on bit-0x04 class-20/21 | `UnderLiquidSurfaceHeight` | 0/2 placement matches; 4/10, 1/10, 1/10 within 0.001 yd of named canal/moonwell/ziggurat heights |
| `MSUR._0x00` bit `0x04` | `UnderWmoLiquidFloorFlag` | class-20/21 population separates from non-bit04 at `0.0000` vs `0.9284` |
| MODF scale word (`0x3E`) | `PlacementScale` | scaled placements keep the `0.9265` bit-exact rate |

These are proposals only. No field is renamed in code or documentation by this receipt; the primary agent owns that
integration and Titi's names remain authoritative for upstream-facing text.

## Disposition

**Partially answered.** Rival (a), placement Z, is strongly supported: `1052/1066 = 0.9869` bit-exact on the
placement-object denominator (external claim `1057/1061 = 0.9962`, not exactly reproduced), `920/993 = 0.9265` on
the grouped-object denominator, and the shuffled-row control collapses to `1/993 = 0.0010` with a 50× MAE increase.
The scaled-placement counterexample does not break the match (`0.9265`, identical to baseline); the
equal-elevation counterexample weakens it modestly (`453/509 = 0.8900`). Rival (b) is supported for the narrow
bit-0x04 class-20/21 population: 0/2 bit-exact placement matches, 2/2 unmatched by placement, and 6 of 10 objects
within 0.001 yd of one of the three upstream named liquid heights — but the population is small and the wrong-tile
bit-0x04 control has denominator 0. Rival (c), build drift, is not tested: no build-matched client root is available
and that remains operator-owned. The exact external count is not reproduced, the 56 equal-elevation residuals are
unclassified, and no MLIQ/MH2O bytes were read. No status in the coverage-gap register is changed by this receipt;
the primary agent owns that integration.

## Write containment

Created: this receipt,
[`msur-placement-z-2026-12-06.json`](msur-placement-z-2026-12-06.json),
[`Pm4MsurPlacementZProbe.cs`](../../../src/core/WowViewer.Core.PM4/Research/Pm4MsurPlacementZProbe.cs),
[`Pm4MsurPlacementZSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4MsurPlacementZSupport.cs),
[`Pm4MsurPlacementZProbeTests.cs`](../../../tests/WowViewer.Core.PM4.Tests/Pm4MsurPlacementZProbeTests.cs).
Modified: [`Program.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Program.cs) (one dispatch case, one help line).
No other existing file was edited, staged or committed. `git status --short` after the run showed those five paths
plus pre-existing dirty files (`imgui.ini`, `research-harness-README.md`, `research-manifest.json`,
`Pm4ResearchHarnessTests.cs`, `Pm4ResearchHarnessSupport.cs`), all left untouched. The temporary determinism-rerun
JSON under `output/tmp/` was deleted.
