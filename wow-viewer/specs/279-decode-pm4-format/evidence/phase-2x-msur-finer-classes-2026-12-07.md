# Phase 2X — `MSUR._0x00` finer classes: placement vs addressed topology — 2026-12-07

**Type:** §9.2-style research receipt. **Scope:** read-only. **Owning spec:** 279 (`FR-005`, `SC-005`).
**Question:** Q03 — `MSUR._0x00` finer classes beyond `0x03`/`0x10`–`0x15`.
**Harness origin:** the `pm4 research spec` output for Q03, verbatim: "Join each class to addressed MSLK targets and WMO group flags with wrong-class controls; include the 348 class-20/21 surfaces. Read-only probe."
**Model pin:** `tencent/hy4-flash` (fallback; `openrouter/deepseek/deepseek-v4.1-flash-1017` unavailable).

## Authority and premise check

- **Authority:** Titi's PM4 document, upstream <https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md>, diffed locally in
  [`titi-upstream-delta-2026-12-06.md:87`](titi-upstream-delta-2026-12-06.md:87): L1057/L1084 say `0x10`–`0x15` are flag bits
  (WMO, outdoor, not placed by the ADT), not height strata; L1147/L1150 say class-20/21 are bit-`0x04` floors under WMO liquid.
  These are external claims, not local receipts. No re-fetch was performed in this slice; the primary agent owns the hourly
  upstream check.
- **Premise correction (material):** the corpus has **no WMO files** (616 `.pm4`, 1,225 `.adt`, 64 `.wlw`, 4 `.wlm`, 2 `.wll`,
  1 `.wdt`, 1 `.wdl`; no `.wmo`). The requested join to **WMO group flags** cannot read `MOGP` flags read-only. The probe
  therefore reports the class↔`MODF` placement-`flags` contingency and explicitly leaves the `0x01`↔`MOGP 0x8000` claim
  undecided. That is a narrower measurement than the register's next-test wording, not a substitute for it.
- **Carried-forward register state:** [`coverage-gap-register-2026-12-06.md:26`](coverage-gap-register-2026-12-06.md:26) records
  7 classes: `3 = 184,356` surfaces (all `_0x1c == 0`), `16 = 87,243`, `17 = 13,493`, `18 = 161,359`, `19 = 71,293`,
  `20 = 105`, `21 = 243`. Classes were enumerated and tested against authored placements, **not** against addressed
  topology; class 20/21 were unexplained. This receipt runs that test.

## Question and rivals

- **Q:** Are the finer `MSUR._0x00` classes (beyond `0x03` and `0x10`–`0x15`) a placement category or an addressed-topology
  category?
- **(a) placement category:** a surface's class predicts the companion-ADT `MODF` (WMO) or `MDDF` (M2) placement it belongs
  to. The class should show a concentrated placement-kind share and separate from a shuffled-origin control.
- **(b) addressed-topology category:** a surface's class predicts the class of the `MSUR` surfaces its `MSLK` window
  addresses. Same-class link rate should be high and collapse under shuffled class labels and wrong-target links.

## Method

New read-only core analyzer [`Pm4MsurClassProbe.cs`](../../../src/core/WowViewer.Core.PM4/Research/Pm4MsurClassProbe.cs)
loads every `*.pm4`, extracts every `MSUR` surface (no `_0x1c` filter, so class-3 doodads are included), and:

1. **Placement arm.** Computes each surface's footprint from its `MSVI` window vertices in ADT placement space, then counts
   `MODF`/`MDDF` placement origins inside the footprint (tile plus eight neighbours, ±1 yd padding, 64-yard spatial grid).
   The measure is the reference §4.8 one-point test, not a placement-bounds containment test.
2. **Topology arm.** For each surface, resolves every `MSLK` record in its window
   `MSLK[MSUR._0x18 .. + MSUR._0x02)` through `LinkId` (target tile) and `RefIndex` (target `MSUR`), and counts same-class
   links plus the target-class distribution.
3. **Group-flag arm.** For each surface covering a `MODF` placement, records the union of the covering placements' `flags`
   word (`MODF +0x38`) and the per-bit contingency. `MOGP` flags are not available.
4. **Controls.** Fixed-seed (`20261206`) shuffled class labels; fixed-seed shuffled placement origins; wrong-target links
   (deterministic random same-tile surface excluding the true target); a missing/zero-byte companion-ADT fixture.
5. **Explicit class 20/21.** Both are always emitted in `LiquidFloorClasses`, even when absent, with their denominators.

Thin CLI [`Pm4MsurClassSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4MsurClassSupport.cs), focused tests
[`Pm4MsurClassProbeTests.cs`](../../../tests/WowViewer.Core.PM4.Tests/Pm4MsurClassProbeTests.cs), a manifest
`registeredProbes` entry plus Q03 `probeCommand`, and one dispatch case in
[`Pm4ResearchHarnessSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4ResearchHarnessSupport.cs) and
[`Program.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Program.cs) (one help line). No production reader, writer,
viewer, client root, GPU or training path is touched.

## Exact commands and exit status

All commands run from `i:/parp/parp-tools`.

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `dotnet build wow-viewer/WowViewer.slnx -c Debug --nologo` | 0 | `Build succeeded.` `0 Error(s)`; pre-existing warnings only (21 on the final incremental build) |
| 2 | `dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --filter "FullyQualifiedName~MsurClassProbe" --nologo` | 0 | `Passed! - Failed: 0, Passed: 6, Skipped: 0, Total: 6, Duration: 71 ms` |
| 3 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 q03-msur-0x00-finer-classes-beyond-0x03-0x10-0x1 --input wow-viewer/test_data/development/World/Maps/development --adt-dir wow-viewer/test_data/development/World/Maps/development --output wow-viewer/specs/279-decode-pm4-format/evidence/q03-msur-classes-2026-12-07.json` | 0 | 616 files; 263 companion ADTs; 64,388 placements; 518,092 surfaces; 1,272,221 resolved links; JSON written |
| 4 | command 3 repeated to `wow-viewer/output/tmp/q03-rerun.json`, then `Get-FileHash ... -Algorithm SHA256` on both and `Compare-Object` | 0 | `922C245D113B5EA9E035A1A16FAE1BC14D73548775066F16640E7704098C2D3D` both runs; `Compare-Object` difference count `0`; temporary rerun file deleted |
| 5 | `dotnet ... pm4 research drive --dry-run --max-iterations 2` | 0 | `[1] Q03 run-probe` (probe `q03-msur-0x00-finer-classes-beyond-0x03-0x10-0x1`, exit 0 dry-run), then `[2] Q08 emit-spec`; stop reason: no implemented probe for Q08 |
| 6 | `dotnet ... pm4 research spec` | 0 | spec id `Q08`, `suggestedProbeName` `q08-mslk-0x0c-upper-half`; Q03 no longer emitted |
| 7 | `git status --short` | 0 | only the seven named paths below; no frozen, god-class or UI file modified |

No client roots, GPU, training, viewer runtime, screenshots or real-client proof were used.

## Criterion → evidence (real output)

| Criterion | Measured output | Verdict |
|---|---|---|
| Corpus loaded | `files: 616 (zero-byte 114, with MSUR 309)`; `companion ADTs: 263 (zero-byte 14, tiles with data 249)`; `placements: 64388 (MODF 1127, MDDF 63261)` | PASS |
| Surfaces / links | `surfaces: 518092; links: 1273335; resolved: 1272221; invalid link windows: 0` | PASS |
| **(b) topology, global** | same-class `1,259,724/1,272,221 = 0.9902`; shuffled labels `345,664/1,272,221 = 0.2717` (Δ `0.7185`); wrong-target `718,614/1,272,218 = 0.5649` (Δ `0.4253`) | strongly supports addressed topology |
| **(b) topology, per class** | same-class `0.9916 / 0.9913 / 0.9953 / 0.9888 / 0.9872 / 0.8442 / 0.9060` for `0x03/0x10/0x11/0x12/0x13/0x14/0x15`; shuffled `0.2741 / 0.2687 / 0.2689 / 0.2712 / 0.2724 / 0.3117 / 0.2771`; Δ `0.7175 / 0.7226 / 0.7264 / 0.7176 / 0.7147 / 0.5325 / 0.6288` | every class supports topology |
| **(a) placement, global** | MODF-keyed `7,433/518,092 = 0.0143`; shuffled origins `27/518,092 = 0.0001`; Δ `0.0143` | sparse; surface-level absolute control fails (Δ < 0.20), by-class relative control passes |
| **(a) placement, per class** | MODF-keyed `526 / 1,325 / 23 / 4,260 / 1,292 / 7 / 0` (rates `0.0029 / 0.0152 / 0.0017 / 0.0264 / 0.0181 / 0.0667 / 0.0000`); MDDF-keyed `45,200 / 1,055 / 4 / 5,706 / 1,778 / 0 / 0` | kind share is mixed; not a fine placement partition |
| Placement-kind verdicts | `0x03` MDDF; `0x10` MODF; `0x11` inconclusive (covered den 26); `0x12`/`0x13` MDDF-majority; `0x14` inconclusive (covered den 7); `0x15` no coverage | rival (a) not supported as a fine category |
| **Class 20/21 explicit** | `0x14`: 105 surfaces, 7 MODF-keyed (`0.0667`), same-class `260/308 = 0.8442` vs shuffled `0.3117` (Δ `0.5325`); `0x15`: 243 surfaces, 0 MODF-keyed, same-class `559/617 = 0.9060` vs shuffled `0.2771` (Δ `0.6288`) | topology-associated; placement reading unsupported |
| Class↔MODF flag contingency | `0x10`: `0x0001 = 8`; `0x12`: `0x0001 = 45`; `0x13`: `0x0001 = 33`; all classes `open0x8000 = 0` | no `MOGP 0x8000` evidence; `MOGP` unavailable |
| Negative: shuffled class labels | den `1,272,221`, hits `345,664`, rate `0.2717`, Δ `0.7185` | control separates |
| Negative: shuffled placement origins (surface-level) | den `518,092`, hits `27`, rate `0.0001`, Δ `0.0143` | absolute arm fails; sparse-event measure |
| Negative: shuffled placement origins (by class) | den `7` classes, hits `4`, rate `0.5714` | relative arm separates (4 of 7 classes) |
| Negative: wrong-target links | den `1,272,218`, hits `718,614`, rate `0.5649`, Δ `0.4253` | control separates |
| Fixture: missing/zero-byte companion ADT | den `263`, hits `249`, rate `0.9468`; probe completed | no crash |
| Determinism | SHA-256 identical across two runs (`922C245D…`); `Compare-Object` count 0 | PASS |

### Per-class detail

| Class | Surfaces | Footprint | MODF (rate) | MDDF | Any | Links | Resolved | Same | Same rate | Shuffled | Wrong | Δ same | Δ MODF | Placement | Topology | Hint |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `0x03` | 184,356 | 184,356 | 526 (0.0029) | 45,200 | 45,327 | 412,244 | 411,489 | 408,029 | 0.9916 | 0.2741 | 0.7266 | 0.7175 | 0.0027 | supports-MDDF | supports | both-support |
| `0x10` | 87,243 | 87,243 | 1,325 (0.0152) | 1,055 | 2,266 | 257,140 | 257,029 | 254,801 | 0.9913 | 0.2687 | 0.4940 | 0.7226 | 0.0152 | supports-MODF | supports | both-support |
| `0x11` | 13,493 | 13,493 | 23 (0.0017) | 4 | 26 | 39,666 | 39,666 | 39,481 | 0.9953 | 0.2689 | 0.3599 | 0.7264 | 0.0017 | inconclusive (covered 26) | supports | topology-leaning |
| `0x12` | 161,359 | 161,359 | 4,260 (0.0264) | 5,706 | 9,443 | 427,788 | 427,565 | 422,786 | 0.9888 | 0.2712 | 0.5343 | 0.7176 | 0.0264 | supports-MDDF | supports | both-support |
| `0x13` | 71,293 | 71,293 | 1,292 (0.0181) | 1,778 | 2,828 | 135,572 | 135,547 | 133,808 | 0.9872 | 0.2724 | 0.3682 | 0.7147 | 0.0181 | supports-MDDF | supports | both-support |
| `0x14` | 105 | 105 | 7 (0.0667) | 0 | 7 | 308 | 308 | 260 | 0.8442 | 0.3117 | 0.0260 | 0.5325 | 0.0667 | inconclusive (covered 7) | supports | topology-leaning |
| `0x15` | 243 | 243 | 0 (0.0000) | 0 | 0 | 617 | 617 | 559 | 0.9060 | 0.2771 | 0.0162 | 0.6288 | 0.0000 | no coverage | supports | topology-leaning |

Target-class distributions (resolved links):

| Source class | Target classes |
|---|---|
| `0x03` | `0x03=408,029`, `0x10=319`, `0x11=4`, `0x12=2,252`, `0x13=885` |
| `0x10` | `0x03=319`, `0x10=254,801`, `0x11=76`, `0x12=1,719`, `0x13=66`, `0x14=48` |
| `0x11` | `0x03=4`, `0x10=76`, `0x11=39,481`, `0x12=34`, `0x13=13`, `0x15=58` |
| `0x12` | `0x03=2,252`, `0x10=1,718`, `0x11=34`, `0x12=422,786`, `0x13=775` |
| `0x13` | `0x03=885`, `0x10=66`, `0x11=13`, `0x12=775`, `0x13=133,808` |
| `0x14` | `0x10=48`, `0x14=260` |
| `0x15` | `0x11=58`, `0x15=559` |

Full per-class records, controls and notes are in [`q03-msur-classes-2026-12-07.json`](q03-msur-classes-2026-12-07.json).

## Controls

- **Positive (topology):** every class's same-class rate is `0.8442`–`0.9953`; the global rate is `1,259,724/1,272,221 = 0.9902`.
- **Negative — shuffled class labels (seed `20261206`):** the global same-class rate collapses to `0.2717` (Δ `0.7185`),
  and every class's shuffled rate is `0.2687`–`0.3117`. This is the decisive control for rival (b): the true class
  assignment, not class frequency or link density, carries the same-class signal.
- **Negative — wrong-target links:** re-pointing each resolved link at a deterministic random surface in the same tile
  (excluding the true target) drops the global same-class rate to `0.5649` (Δ `0.4253`); per-class wrong-target rates are
  `0.0162`–`0.7266`, all below the true rate by `0.2650`–`0.8898`. The `0x03` wrong-target rate is the highest because
  class 3 dominates the target population; it still separates by `0.2650`.
- **Negative — shuffled placement origins (seed `20261206`):** the surface-level MODF-keyed rate falls from `0.0143` to
  `0.0001`, but the absolute Δ (`0.0143`) is below the probe's 0.20 threshold because the placement measure is a sparse
  one-point test. The by-class relative arm separates 4 of 7 classes (`0.5714`), which is why the placement verdict is
  reported as a kind share rather than a refutation.
- **Fixture — missing/zero-byte companion ADT:** the probe completed with 263 companion files, 14 zero-byte, 249 with data;
  no crash. The synthetic test also calls `Analyze([], [])` and asserts the fixture control passes with denominator 0.
- **Determinism:** two real runs produced byte-identical JSON (SHA-256 `922C245D…`); the report carries no timestamps.

## Limitations

1. **The placement measure is sparse by construction.** It asks whether a placement *origin* lies inside a surface
   footprint (the reference §4.8 one-point test). A large WMO has many surfaces and only a few contain its origin, so a
   low MODF-keyed rate does not refute a broader placement association (for example, a surface centroid inside the
   `MODF` lower/upper bounds). The probe reports the kind share (`0x10` MODF-majority; `0x12`/`0x13` MDDF-majority) rather
   than claiming rival (a) is refuted.
2. **No WMO source.** The corpus has no `.wmo` files, so `MOGP` group flags cannot be read. The class↔`MODF` placement-flag
   contingency is reported (`0x0001 = 8/45/33` for `0x10/0x12/0x13`; `0x8000 = 0` everywhere), but the `0x01`↔`MOGP 0x8000`
   claim is **not decided**. That join remains operator-owned.
3. **The class is a strong but not perfect topology partition.** Same-class rates are `0.8442`–`0.9953`, not 1.0; the
   cross-class links are reported (e.g. `0x12→0x03 = 2,252`, `0x10→0x12 = 1,719`) but not individually classified.
4. **Small covered denominators.** Class `0x11` has 26 covered surfaces (< 30) and class `0x14` has 7; class `0x15` has
   none. Their placement verdicts are marked inconclusive or no-coverage. Their topology denominators are large
   (`39,666`, `308`, `617` resolved links) and conclusive.
5. **Control definitions are not null models.** Shuffled class labels preserve class frequencies and the link graph but not
   the tile-local target-class distribution; wrong-target links preserve the target tile but use a uniform random
   same-tile surface. Both separate strongly, but neither is a full generative null.
6. **Companion-ADT coverage.** 263 `_obj0.adt` files were resolved across the tile and its eight neighbours (14 zero-byte,
   249 with data). Tiles without a companion ADT contribute no placement evidence. The report's resolved paths are
   drive-case normalized (`I:`) for byte-stable output; this is not a corpus-root claim.
7. **Compilation and synthetic tests prove wiring only.** The real-file numbers come from command 3, not from the tests.
   No runtime, visual, FPS, audio or client behaviour is claimed (SC-005).

## Disposition

**Partially answered, leaning addressed-topology.** The addressed-topology rival is strongly supported for every observed
class: same-class link rates `0.8442`–`0.9953` against shuffled-label `0.2687`–`0.3117` (Δ `0.5325`–`0.7264`) and
wrong-target `0.0162`–`0.7266` (Δ `0.2650`–`0.8898`); the global same-class rate is `1,259,724/1,272,221 = 0.9902`
against `0.2717` shuffled (Δ `0.7185`) and `0.5649` wrong-target (Δ `0.4253`). The placement rival is not supported as a
fine partition: the one-point MODF-keyed rate is `0.0017`–`0.0667` (global `0.0143`), the placement-kind share is mixed
(`0x10` MODF-majority; `0x12`/`0x13` MDDF-majority), and class 20/21 have almost no MODF coverage (`7/105` and `0/243`)
while remaining topology-associated (`0.8442`/`0.9060`). The status stays **Partially answered** because the placement
measure is sparse by construction, the `MOGP 0x8000` group-flag join could not be read (no WMO source), and the class is
not a perfect partition. The register and reference §7 are **deliberately not edited**: the driver spec's
`expectedOutput` says "no status change", and the primary agent owns status/reference integration. The register's
"What remains" is now narrowed to a placement-bounds association test and an operator-supplied WMO `MOGP` flag join.

## Write containment

Created: this receipt, [`q03-msur-classes-2026-12-07.json`](q03-msur-classes-2026-12-07.json),
[`Pm4MsurClassProbe.cs`](../../../src/core/WowViewer.Core.PM4/Research/Pm4MsurClassProbe.cs),
[`Pm4MsurClassSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4MsurClassSupport.cs),
[`Pm4MsurClassProbeTests.cs`](../../../tests/WowViewer.Core.PM4.Tests/Pm4MsurClassProbeTests.cs).
Modified: [`research-manifest.json`](research-manifest.json) (one `registeredProbes` entry, Q03 `probeCommand`),
[`Pm4ResearchHarnessSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4ResearchHarnessSupport.cs) (one dispatch
case), [`Program.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Program.cs) (one dispatch case, one help line).
No other existing file was edited, staged or committed. `git status --short` after the run showed exactly those seven
paths; no frozen reader, `MpqArchiveCatalog.cs`, `IArchiveReader.cs`, `AlphaWdtWriter.cs`, `WorldScene`, `ViewerApp` or
viewer-service file was modified. The temporary determinism-rerun JSON under `output/tmp/` was deleted.
