# Phase 2G — MSHD multi-tile-rectangle discriminating probe — 2026-12-06

**Type:** §9.2-style research receipt. **Scope:** read-only. **Owning spec:** 279 (`FR-003`, `FR-005`, `SC-005`).
**Question:** Q02 — exact meaning of `MSHD._0x00`/`_0x04`/`_0x08` (Titi's `a`/`b`/`c`).
**Rank:** 2 in [`coverage-gap-register-2026-12-06.md:87`](coverage-gap-register-2026-12-06.md:87) §3; rank 1 (Q11) was resolved locally first.

## Authority and premise check

- **Authority:** fetched upstream Titi `PM4.md` MSHD section L488–504 at
  [`pm4-upstream-2026-12-06.md:488`](../../output/tmp/pm4-upstream-2026-12-06.md:488), diffed in
  [`titi-upstream-delta-2026-12-06.md:62`](titi-upstream-delta-2026-12-06.md:62). Upstream URL:
  <https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md>. No re-fetch was performed; the stale
  local snapshot was not used as authority.
- **Premise correction (material):** the delta receipt's L67 paraphrase says
  `(31,38)–(31,42) a = 209/534/534/534/440`. The fetched authority L499 says
  `a = 209, b = 974, c = 376 / 534 / 534 / 534 / 440` — the paraphrase **conflates `a` and `c`**.
  This probe transcribes expectations from the fetched text, not the paraphrase. The delta receipt is
  **not edited** here (write containment); the primary agent owns that correction.
- **Axis correction (material):** "a: stored y, c: stored x" maps `a` to the filename's **first**
  number and `c` to the **second** (measured MSVT band pairing in
  [`Pm4CoordinateService.cs:25`](../../../src/core/WowViewer.Core.PM4/Services/Pm4CoordinateService.cs:25)).
  An initial run with the axes reversed produced a false negative on the positive control; the
  corrected run below is the one receipted.

## Question and rivals

- **Q:** What do the three carrying MSHD words encode?
- **(a)** overlap of a shared multi-tile axis-aligned rectangle with each tile (`a`/`c` clamped at 534,
  `b` constant over the group) — external claim, not a local receipt.
- **(b)** clamped point-stream / geometry spans (local conflicting `r = 0.09–0.18` vs `0.39–0.58`).
- **(c)** Mdbh count proxy (local `r ≈ 0.76–0.79` under the earlier `Mdbh` metric).

## Method

New read-only core analyzer [`Pm4MshdRectangleProbe.cs`](../../../src/core/WowViewer.Core.PM4/Research/Pm4MshdRectangleProbe.cs)
loads every `*.pm4`, extracts `Field00/04/08`, tile coordinates, MSVT/MSCN/MPRL stored-component spans,
MSUR count and `MDBH.DestructibleBuildingCount`. Tile `t` occupies `[t*534,(t+1)*534]`; each `b` group
gets one fitted interval per axis from its lowest/highest covered tile, and predicted overlap is the
clamped intersection. `a` uses the first filename number, `c` the second. A group/axis is fittable only
with ≥2 distinct covered indices and `lo <= hi`; unfittable pairs are excluded from **all** summaries
equally. Every permutation uses seed `20261206`. Thin CLI
[`Pm4MshdRectangleSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4MshdRectangleSupport.cs)
and focused tests [`Pm4MshdRectangleProbeTests.cs`](../../../tests/WowViewer.Core.PM4.Tests/Pm4MshdRectangleProbeTests.cs)
were added; `Program.cs` received only a dispatch case and one help line.

## Exact commands and exit status

| # | Command (run from `i:/parp/parp-tools`) | Exit | Result |
|---|---|---|---|
| 1 | `dotnet build wow-viewer/WowViewer.slnx -c Debug --nologo` | 0 | `Build succeeded.` `0 Error(s)`, 592 pre-existing warnings |
| 2 | `dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --filter "FullyQualifiedName~Pm4MshdRectangleProbeTests" --nologo` | 0 | `Passed! - Failed: 0, Passed: 10, Skipped: 0, Total: 10, Duration: 123 ms` |
| 3 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 mshd-rectangle --input wow-viewer/test_data/development/World/Maps/development --output wow-viewer/specs/279-decode-pm4-format/evidence/mshd-rectangle-2026-12-06.json` | 0 | 616 files read; JSON written |

No client roots, GPU, training, viewer runtime, screenshots or real-client proof were used.

## Criterion → evidence (real output)

| Criterion | Measured output | Verdict |
|---|---|---|
| Corpus loaded, including zero-byte files | `files: 616 (nonzero 502, zero-byte 114, with MSHD 502)` | PASS |
| Positive group `(31,38)…(31,42)` reproduces fetched L499 | `present 5/5; B expected 974 match=True; A expected [209,209,209,209,209] found [209,209,209,209,209] match=True; C expected [376,534,534,534,440] found [376,534,534,534,440] match=True` | PASS |
| Positive group `(30,38)` reproduces fetched L500 | `present 1/1; B expected 974 match=True; A expected [534] found [534] match=True; C expected [376] found [376] match=True` | PASS |
| Positive group `(27–29,49–50)` reproduces fetched L501 | `present 6/6; B expected 3285 match=True` (found `A=534×6`, `C=534,534,534,477,477,477`) | PASS |
| Shared-rectangle fit beats shuffled-group-label control | observed `pairs=377 exact=340 rate=0.9019 mae=17.60` (B=1 excluded) vs shuffled `pairs=692 exact=510 rate=0.7370 mae=65.48` | PASS (separation 0.1649) |
| Shared-rectangle fit beats random-rectangle control | observed `0.9019` vs random `pairs=657 exact=327 rate=0.4977 mae=111.63` | PASS (separation 0.4042) |
| Raw observed rate is not inflated by the degenerate B=1 group | raw `axes=127 pairs=657 exact=620 rate=0.9437 mae=10.10`; B=1 alone `140/140` exact on both axes with `A=C=534`; no-B1 `0.9019` | PASS (reported separately) |
| `b = 1` no-geometry arm | `B=1 tiles: 140; with zero surfaces: 140; zero-surface tiles: 193; zero-surface with B=1: 140; B=1 with A/C nonzero: 140` | PASS (140/140 zero surfaces) |
| `r = 0.72` MSVT-span arm | `C ~ MsvtSpanX [geometry]: r=0.7298 (n=309)`; `A ~ MsvtSpanY [geometry]: r=0.7242 (n=309)` | PASS (reproduces external 0.72) |
| Rival (c) Mdbh count proxy | `MdbhCount` nonzero in 1/502 files (`development_00_00.pm4`, count 10); `A ~ MdbhCount [all]: r=-0.0031`, `C ~ MdbhCount [all]: r=-0.0264` | Refuted under this metric |
| `b` is not a region id | `b=249` on `24_20, 24_35, 24_36, 26_51, 42_49` (far apart); `b=974` group is 1 connected component, `b=3285` group is 2 | PASS (reproduces external claim) |
| Group spatial coherence | `groups total: 227`; `groups with 1 component: 172` (75.8%); `b=974` A `13/13` exact, C `12/13`; `b=3285` A `8/8`, C `8/8` | Partial (55 groups non-contiguous) |
| Zero-byte files are a negative control | 114 files carry no MSHD and are excluded from all 227 groups; counted in `FilesZeroByte` | PASS |
| Fit logic and controls are deterministic | 10/10 synthetic tests pass, including exact positive-group fit, shuffled/random separation, zero-byte exclusion, b=1 arm, both correlation arms | PASS |

Full per-file observations, all 227 groups, all 32 correlations and the three fit summaries are in
[`mshd-rectangle-2026-12-06.json`](mshd-rectangle-2026-12-06.json).

## Controls

- **Positive:** all three documented neighbouring groups reproduce bit-exactly on `a`, `c` and `b`.
- **Negative — shuffled tile-group labels:** `B` values permuted across the same 502 tiles with seed
  `20261206`; exact rate falls `0.9019 → 0.7370`, MAE rises `17.60 → 65.48`.
- **Negative — random rectangle placement:** same groups, random sub-rectangle inside each group's
  tile span; exact rate falls `0.9019 → 0.4977`, MAE rises `17.60 → 111.63`.
- **Negative — zero-byte files:** 114 files with no MSHD are counted and excluded from grouping.
- **Named arms:** `r = 0.72` MSVT span reproduced (`0.7242`/`0.7298`); `b = 1` no-geometry arm
  reproduced (140/140 zero surfaces).

## Limitations

1. The fit is a 1-D interval per axis derived from the group's extreme tiles. It tests the *shape* of
   the shared-rectangle claim, not the existence of a stored rectangle object; any mechanism producing
   the same clamped-overlap pattern fits equally well.
2. Rival (b) is **not** eliminated: the matching-axis MSVT span correlations (`0.7242`/`0.7298`) are as
   strong as the external claim and are compatible with a rectangle derived from shared geometry extent.
   This probe does not decide whether the rectangle is stored or computed.
3. 55/227 groups have >1 connected component, so `b` is not always spatially contiguous; the
   "shared rectangle over neighbouring tiles" reading is incomplete for those groups.
4. Cross-axis associations exceed the upstream's `|r| < 0.3` "not explained" claim:
   `A ~ MprlSpanX [geometry] = 0.5678`, `C ~ MscnSpanY = 0.4904`, `C ~ MsvtSpanY = 0.4885`. Axis
   convention for MPRL (stored horizontal pair is `Z,X`) may differ; not reconciled here.
5. Rival (c) was tested with `MDBH.DestructibleBuildingCount`, nonzero in 1/502 files. The earlier
   `0.76–0.79` figure used a different `Mdbh` metric in `Pm4MshdProbe`; the metric definitions are not
   equivalent, so this is a metric-definition discrepancy, not a re-derivation of that earlier number.
6. ADT height range, MH2O extents, terrain connected regions and MODF objects were **not** re-tested —
   outside this bounded read-only slice. No runtime, visual, FPS, audio or client behaviour is claimed.
7. Compilation and synthetic unit tests prove arithmetic and wiring only; the real-file numbers above
   come from command 3, not from the tests.

## Disposition

**Partially answered.** The rectangle-overlap *description* is strongly supported: all three
documented positive groups reproduce exactly, the observed fit separates cleanly from both negative
controls, `b` recurs on far-apart tiles, and both named arms (`r ≈ 0.72`, `b = 1` no-geometry) reproduce.
Rival (c) is refuted under the count metric. However, rival (b) is not excluded — the matching-axis
geometry-span correlations are equally strong — and 55 groups are non-contiguous. The exact semantic
origin of `a`/`b`/`c` therefore remains **U**; no field is promoted to a decoded name and no status in
the coverage-gap register is changed by this receipt. The primary agent owns that integration.

## Write containment

Created: this receipt, `mshd-rectangle-2026-12-06.json`, `Pm4MshdRectangleProbe.cs`,
`Pm4MshdRectangleSupport.cs`, `Pm4MshdRectangleProbeTests.cs`. Modified: `Program.cs` (one dispatch
case, one help line). No other existing file was edited, staged or committed. Pre-existing dirty files
(`imgui.ini`, `.gitignore`, Spec 305 research/spec/receipt, `HybridTerrainHeightResolver.cs`) were left
untouched.
