# Phase 2I — MSHD rectangle stored-vs-computed follow-up — 2026-12-06

**Type:** §9.2-style research receipt. **Scope:** read-only. **Owning spec:** 279 (`FR-003`, `FR-005`, `SC-005`).
**Question:** Q02 follow-up — is the shared multi-tile MSHD rectangle STORED as a rectangle object or COMPUTED from shared geometry extent?
**Harness origin:** the `next` recommendation in [`research-harness-receipt-2026-12-06.md`](research-harness-receipt-2026-12-06.md), verbatim: "Decide stored-vs-computed rectangle: test whether fitted interval endpoints equal a stored rectangle object or are recomputed from shared geometry extent, using tiles with companion ADTs and a wrong-group control; reconcile the cross-axis correlations."

## Authority and premise check

- **Authority:** fetched upstream Titi `PM4.md` MSHD section L488–504 at
  [`pm4-upstream-2026-12-06.md:488`](../../../output/tmp/pm4-upstream-2026-12-06.md:488), diffed in
  [`titi-upstream-delta-2026-12-06.md:62`](titi-upstream-delta-2026-12-06.md:62). Upstream URL:
  <https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md>. The primary agent re-fetched at task
  start (101,885 bytes, byte-identical to the earlier fetch). **No re-fetch was performed here** and the
  stale `.secrets/from_Titi/PM4.md` snapshot was not used as authority.
- **Premise carried forward:** the delta receipt's L67 paraphrase conflates `a` and `c`; the fetched
  authority L499 has `a = 209` constant and `c = 376/534/534/534/440`. Expectations are transcribed
  from the fetched text. Axis convention: `a` uses the filename's first number (stored y), `c` the
  second (stored x), per [`Pm4CoordinateService.cs:25`](../../../src/core/WowViewer.Core.PM4/Services/Pm4CoordinateService.cs:25).
- **New premise correction (material):** the first run resolved 0 companion ADTs because the development
  ADTs are an older format with **reversed fourCC tags** (`REVM`, `XDMM`, `FDDM`, `FDOM`) and **no MHDR**
  chunk. The reader was corrected to scan top-level chunks with reversed aliases and no odd-size padding;
  the receipted run resolves **218** companion ADTs. The earlier 0-ADT run is superseded, not receipted.

## Question and rivals

- **Q:** Are the fitted interval endpoints (`Lo`/`Hi` per axis per `b` group in
  [`mshd-rectangle-2026-12-06.json`](mshd-rectangle-2026-12-06.json)) a fixed stored rectangle, or recomputed
  from shared geometry extent?
- **(a) STORED rectangle:** endpoints are a fixed world rectangle independent of current geometry.
  Testable predictions: endpoints are round/tile-aligned; they stay constant across groups with the same
  `b`; they do not track group geometry extrema after controlling for tile span.
- **(b) COMPUTED from geometry:** endpoints equal the group's geometry extent (MSVT/MSCN/MPRL spans and,
  where available, companion-ADT MODF/MDDF extents) plus a margin, clamped at 534. Testable predictions:
  endpoints regress on geometry extrema; endpoints move when geometry changes; cross-axis correlations
  are explainable by shared geometry.

## Method

New read-only core analyzer
[`Pm4MshdRectangleOriginProbe.cs`](../../../src/core/WowViewer.Core.PM4/Research/Pm4MshdRectangleOriginProbe.cs)
loads every `*.pm4`, extracts `A`/`B`/`C`, per-stream min/max extents in raw MSVT distance-from-origin
space, and companion-ADT MODF/MDDF extents. It **reuses** `Pm4MshdRectangleProbe.Analyze` for the group
fit and reads its public `Lo`/`Hi`; a local helper replicates the same interval formula only for
per-connected-component fits. `LoResidual = Lo - tileMin*534`, `HiResidual = Hi - tileMax*534` control
for tile span. Endpoint-vs-geometry MAE uses **absolute world coordinates** so a wrong-group partner in
another tile region cannot accidentally fit (a residual-space pilot produced a false separation when
geometry was constant and was discarded). Thin CLI
[`Pm4MshdRectangleOriginSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4MshdRectangleOriginSupport.cs)
and focused tests [`Pm4MshdRectangleOriginProbeTests.cs`](../../../tests/WowViewer.Core.PM4.Tests/Pm4MshdRectangleOriginProbeTests.cs)
were added; [`Program.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Program.cs) received only one
dispatch case and one help line. Every permutation uses seed `20261206`; ordering is stable; the JSON
has no timestamps.

## Exact commands and exit status

All commands run from `i:/parp/parp-tools`.

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `dotnet build wow-viewer/WowViewer.slnx -c Debug --nologo` | 0 | `Build succeeded.` `0 Error(s)` (pre-existing warnings only) |
| 2 | `dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --filter "FullyQualifiedName~Pm4MshdRectangleOriginProbeTests" --nologo` | 0 | `Passed! - Failed: 0, Passed: 8, Skipped: 0, Total: 8, Duration: 193 ms` |
| 3 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 mshd-rectangle-origin --input wow-viewer/test_data/development/World/Maps/development --adt-dir wow-viewer/test_data/development/World/Maps/development --output wow-viewer/specs/279-decode-pm4-format/evidence/mshd-rectangle-origin-2026-12-06.json` | 0 | 616 files read; 218 companion ADTs; JSON written |
| 4 | `powershell -NoProfile -Command "$j=Get-Content <json> -Raw \| ConvertFrom-Json; ..."` | 0 | `valid-json criteria=14 crossAxis=24 samples=127 tilesWithAdt=218` |
| 5 | command 3 repeated, then `Get-FileHash <json> -Algorithm SHA256` | 0 | `F446157FF4650C93BBEB1D00B3ED1F0780E587DD87C2C737F84BB5635CD55FE0` both runs — byte-identical |

No client roots, GPU, training, viewer runtime, screenshots or real-client proof were used.

## Criterion → evidence (real output)

| Criterion | Measured output | Verdict |
|---|---|---|
| Corpus loaded, including zero-byte files | `files: 616 (zero-byte 114, with MSHD 502, with companion ADT 218)`; `fitted group/axis endpoints: 127` | PASS |
| Positive group `(31,38)…(31,42)` reproduces fetched L499 | `present 5/5; B expected 974 match=True; A expected [209,209,209,209,209] found [209,209,209,209,209] match=True; C expected [376,534,534,534,440] found [376,534,534,534,440] match=True` | PASS |
| Positive group `(30,38)` reproduces fetched L500 | `present 1/1; B expected 974 match=True; A expected [534] found [534] match=True; C expected [376] found [376] match=True` | PASS |
| Positive group `(27–29,49–50)` reproduces fetched L501 | `present 6/6; B expected 3285 match=True` (found `A=534×6`, `C=534,534,534,477,477,477`) | PASS |
| Baseline fit unchanged from phase 2G | `axes=125 pairs=377 exact=340 rate=0.9019 mae=17.60` | PASS |
| **(a) tile-aligned endpoints** | `den=254 matches=100 rate=0.3937 mae=75.6063`; mean distance to 534-grid `75.61 yd` | STORED prediction refuted |
| **(a) discrete endpoint set** | `den=127 matches=57 rate=0.4488`; `distinct-lo-residuals=72; top-5-coverage=0.4488` | STORED prediction refuted |
| **(a) constant endpoints across same-`b` components** | `den=6 matches=2 rate=0.3333`; `b-values-with-multiple-components=6` | STORED prediction refuted |
| **(b) MSVT endpoints track geometry** | `den=121 mae=559.5739 r=0.9776`; `wrongGroupMae=7245.46`; `rHi=0.8941`; median margins `+14.67/+40.18 yd` | COMPUTED supported (13× control separation) |
| **(b) MSVT margin within one tile span** | `den=242 matches=223 rate=0.9215`; `median-margin=28.53 yd; p10=-153.81; p90=354.85` | COMPUTED supported; reproduces upstream `+28 yd` |
| **(b) MSCN endpoints track geometry** | `den=121 mae=561.2280 r=0.9776`; `wrongGroupMae=7245.52`; margin `den=242 matches=223 rate=0.9215`, median `28.67 yd` | COMPUTED supported |
| **(b) ADT-MODF endpoints track geometry** | `den=82 mae=2152.9331 r=0.8471`; `wrongGroupMae=7053.77`; margin `den=164 matches=109 rate=0.6646`, median `31.78 yd` | COMPUTED supported, weaker (3.3× separation) |
| **(b) MPRL raw components** | `den=111 mae=9719.6468 r=-0.0216`; `wrongGroupMae=7690.33`; margin `7/222 = 0.0315` | Inconclusive — raw components are not in MSVT raw space |
| **(b) ADT-MDDF points** | `den=106 mae=7379.4356 r=0.0815`; `wrongGroupMae=7249.49`; margin `13/212 = 0.0613` | Inconclusive — MDDF has a position, no extent |
| **(b) shuffled-group labels (seed 20261206)** | `Msvt: true=559.57 shuffled=2812.14`; `Mscn: true=561.23 shuffled=2813.02`; `AdtModf: true=2152.93 shuffled=3972.88`; `Mprl: true=9719.65 shuffled=9800.25`; `AdtMddf: true=7379.44 shuffled=6383.30` | COMPUTED supported for MSVT/MSCN/MODF; no separation for MPRL/MDDF |
| Cross-axis `A~MprlSpanX` (geometry, n=309) | `original=0.5678 wrongGroup=0.1450 withinGroup=0.3925` | Does **not** survive wrong-group; survives within-group |
| Cross-axis `C~MscnSpanY` (geometry, n=309) | `original=0.4904 wrongGroup=0.1302 withinGroup=0.3386` | Does **not** survive wrong-group; survives within-group |
| Cross-axis `C~MsvtSpanY` (geometry, n=309) | `original=0.4885 wrongGroup=0.1376 withinGroup=0.3289` | Does **not** survive wrong-group; survives within-group |
| Matching-axis arms reproduced | `C~MsvtSpanX=0.7298`, `A~MsvtSpanY=0.7242` (n=309); both collapse to `0.1585`/`0.1667` under wrong-group | PASS; same explanation |
| Determinism | 14 criteria, 24 cross-axis checks, 127 samples; SHA-256 identical across two runs | PASS |

Full per-group endpoints, all 14 criteria, all 24 cross-axis checks and the three positive-group checks are
in [`mshd-rectangle-origin-2026-12-06.json`](mshd-rectangle-origin-2026-12-06.json).

## Controls

- **Positive:** all three documented neighbouring groups reproduce bit-exactly on `a`, `c` and `b`; the
  phase-2G baseline fit (`0.9019`, MAE `17.60`) is unchanged.
- **Negative — wrong-group geometry:** each group is paired with a different-`b` group deterministically in
  sorted `(B, axis, tileMin)` order. MSVT MAE rises `559.57 → 7245.46`, MSCN `561.23 → 7245.52`, ADT-MODF
  `2152.93 → 7053.77`. MPRL and MDDF do not separate and are retained as inconclusive.
- **Negative — shuffled group labels (seed `20261206`):** MSVT MAE rises `559.57 → 2812.14`, MSCN
  `561.23 → 2813.02`, ADT-MODF `2152.93 → 3972.88`.
- **Negative — zero-byte files:** 114 files with no MSHD are counted and excluded from all 127 fits.
- **Named arms:** the `r ≈ 0.72` matching-axis correlations and the three cross-axis correlations reproduce
  phase 2G exactly on the same `n=309` geometry denominator.

## Cross-axis reconciliation

The three cross-axis associations that exceeded the upstream `|r| < 0.3` claim are **not** independent
evidence for a stored rectangle. On the phase-2G geometry denominator (n=309) each loses 72–74% of its
absolute correlation when the tile is given a different group's geometry: `0.5678 → 0.1450`,
`0.4904 → 0.1302`, `0.4885 → 0.1376`. They retain roughly a third under within-group demeaning
(`0.3925`, `0.3386`, `0.3289`), so a per-tile residual relation remains inside groups, but the headline
associations are group-level shared-geometry effects. The matching-axis arms behave identically
(`0.7298 → 0.1585`, `0.7242 → 0.1667`). This resolves the phase-2G limitation that cross-axis
correlations were "not reconciled here": they are explained by the same shared geometry that drives the
computed rectangle, not by a separate stored object.

## Limitations

1. The fit is a 1-D interval per axis derived from the group's extreme tiles. It tests the *origin* of the
   endpoints, not the existence of a byte-level rectangle record; any mechanism producing the same
   clamped-overlap pattern fits equally well.
2. The COMPUTED fit is loose in absolute terms: MAE `559.57 yd` after removing the median margin, driven by
   19/242 margins outside ±534 yd (up to ±20,000 yd). The core 223/242 population is tight (median
   `+28.53 yd`, p10 `−153.81`, p90 `+354.85`); the outliers are plausibly the 55/227 non-contiguous groups
   but were not classified individually.
3. MPRL raw components 0/1 are not in MSVT raw space (the converted horizontal pair is `Z,X`, height `Y`),
   so its absolute-coordinate criterion is inconclusive by construction. MDDF carries a position and no
   extent, so its degenerate point extent cannot test a margin. Neither result is promoted.
4. ADT-MODF bounds are converted from placement space with `MapOrigin - placement`; the older reversed-tag
   ADTs have no MHDR, so a minimal top-level chunk scanner is used instead of the full `AdtPlacementReader`
   (which lives in a project the PM4 core cannot reference). 218/502 tiles have a companion ADT; the other
   284 contribute no ADT evidence.
5. The STORED rival is refuted only in its three *tested* forms (tile-aligned, small discrete set, constant
   per `b`). A stored rectangle with arbitrary world endpoints and per-component identity is not excluded
   by those three tests alone; the wrong-group and shuffled-label results are what favour COMPUTED.
6. Compilation and synthetic unit tests prove arithmetic and wiring only; the real-file numbers above come
   from command 3, not from the tests. No runtime, visual, FPS, audio or client behaviour is claimed.

## Disposition

**Partially answered**, leaning COMPUTED. All three STORED predictions are refuted on the real corpus
(tile-alignment `100/254 = 0.3937`, discrete endpoints `72` distinct values over `127` samples, same-`b`
component constancy `2/6 = 0.3333`). All three COMPUTED predictions are supported for MSVT, MSCN and
companion-ADT MODF: endpoints regress on group geometry extrema (`r = 0.9776`/`0.9776`/`0.8471`), the
fit degrades 3.3–13× under wrong-group geometry and 1.8–5× under shuffled labels, and `223/242 = 0.9215`
of MSVT margins fall within one tile span with a median of `+28.53 yd`, reproducing the upstream `+28 yd`
claim. The three cross-axis correlations are reconciled as group-level shared-geometry effects: each
collapses under the wrong-group control. Two geometry sources (MPRL raw components, MDDF points) remain
inconclusive, 19 margin outliers are unclassified, and no byte-level rectangle object was located. The
exact semantic origin of `a`/`b`/`c` therefore remains **U**; no field is promoted to a decoded name and no
status in the coverage-gap register is changed by this receipt. The primary agent owns that integration.

## Write containment

Created: this receipt, [`mshd-rectangle-origin-2026-12-06.json`](mshd-rectangle-origin-2026-12-06.json),
[`Pm4MshdRectangleOriginProbe.cs`](../../../src/core/WowViewer.Core.PM4/Research/Pm4MshdRectangleOriginProbe.cs),
[`Pm4MshdRectangleOriginSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4MshdRectangleOriginSupport.cs),
[`Pm4MshdRectangleOriginProbeTests.cs`](../../../tests/WowViewer.Core.PM4.Tests/Pm4MshdRectangleOriginProbeTests.cs).
Modified: [`Program.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Program.cs) (one dispatch case, one
help line). No other existing file was edited, staged or committed. `git status --short` after the run
showed only those five paths plus the pre-existing dirty `wow-viewer/imgui.ini`, which was left untouched.
