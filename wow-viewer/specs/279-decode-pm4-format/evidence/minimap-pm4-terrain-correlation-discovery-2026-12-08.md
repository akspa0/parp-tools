# Minimap / PM4 / terrain-refinement correlation — discovery receipt — 2026-12-08

**Type:** §9.2-style research receipt. **Scope:** read-only surveys + two existing zero-code CLI probes.
**Owning specs:** 264 (shadow-to-height), 265 (residual elevation), 279 (PM4 format), 305 (PM4
investigation/regeneration). **No production code, spec status, memory-bank or registry change.**

## Operator question

Use PM4 data + minimap data to find a correlation with actual terrain refinement. MPRR "looks like
WDL" but may carry more/less detail to extrapolate a simple deterministic full-res terrain model
from minimap correlation alone. We have object-mask tooling; if PM4s can be matched to their WMOs,
omit those WMOs from the minimaps.

## Premise corrections (stated before probing)

1. **MPRR is a 512×512 classification quadtree, not a heightmap.** Leaves are walkable/steep/liquid/
   object-covered; height exists only as quarter-yard liquid surface. WDL is a coarse heightmap.
   The testable claim is "MPRR is a coarse terrain segmentation correlated with slope and cover".
2. **"Minimap alone → full-res terrain" is already refuted** (Spec 264/265/V24): minimap-only val
   L1 190.31 vs block-reduce baseline 1.31 (158× worse); land-only Pearson r=0.3345, MAE 31.74 yd;
   single-stage net regressed to mean (MAE 81.07 yd). Treat as falsifiable hypothesis, not premise.
3. **PM4↔WMO matching is partly built** (Spec 270 ledger; Spec 279 phase-2f footprint signal).

## Method

- Mandatory Titi upstream check: fetched 72,665-byte PM4.md, byte-identical to the 03:40 fetch;
  delta recorded in `titi-upstream-delta-2026-12-08.md`. No new delta.
- Two disjoint read-only sub-agent surveys, both verified against source/receipts by the lead:
  `output/tmp/handoffs/2026-12-08-survey-A-minimap-height.md` and
  `output/tmp/handoffs/2026-12-08-survey-B-pm4-wmo-masks.md`.
- Built `WowViewer.Tool.Inspect` (`0` errors), then ran two existing read-only CLI probes.

## Probe 1 — steep↔shadow (MPRR segmentation ↔ minimap shading): BLOCKED

Command (exit 0):
```
dotnet wow-viewer/tools/inspect/.../WowViewer.Tool.Inspect.dll pm4-investigation steep-shadow \
  --root I:/parp/parp-tools/wow-viewer/test_data/development --map development \
  --tile 14_50 --tile 13_28 --out .../output/tmp/steep-shadow-survey
```
Real output:
```
14_50: skipped - WDT has no tile (50,14) or (14,50)
13_28: skipped - WDT has no tile (28,13) or (13,28)
```
Cause: `SteepShadowCorrelationProbe.Run` reads tile data embedded in the WDT via
`AlphaWdtReader.TryReadTile`; the development WDT is a 32,836-byte stub with no MAIN tile offsets.
The Spec 305 A2 regenerated WDT (`evidence/a2-output/development.wdt`, 32,844 bytes) is also a stub.
The PM4 files and minimap PNGs for both tiles exist. **No correlation claim can be made** — the
central untested link remains untested, now with a named fixture blocker. Survey A's assumption
that `14_50` had a WDT entry was wrong; corrected here.

## Probe 2 — MPRR object-covered ↔ MDDF/MODF footprints: REPRODUCED

Command (exit 0): `inspect pm4 m2-terrain-footprint --input .../World/Maps/development --tiles
32_23,20_38,46_52,19_39,48_39,43_24,29_18,29_19,22_20,42_49 --output .../m2-terrain-footprint-surveyB.json`

Real aggregate output (10 real tiles, 560,429 footprint / 204,908 covered / 1,935,749 walkable cells):
```
covered-in-footprint recall : micro=0.6191 macro=0.7197
footprint object-covered    : micro=0.2264 macro=0.2937
walkable-in-footprint       : micro=0.1942 macro=0.1856
CONTROL shuffled-placement  : recall micro=0.1035 walkable micro=0.2220
CONTROL shuffled-label      : recall micro=0.2956
DIAGNOSTIC transposed-axis  : recall micro=0.2862
```
This reproduces the Spec 279 phase-2f numbers bit-for-bit in the current checkout. Strong tiles
`29_18` 0.9320, `29_19` 0.9227, `42_49` 0.9395, `32_23` 0.8912; degenerate `46_52` recall 1.0000
but walkable-in-footprint 0.8181 (WMO bounds cover ~84% of grid — uninformative). JSON at
`output/tmp/m2-terrain-footprint-surveyB.json`. **Scope:** union-level placement/scale constraint,
NOT per-object identity (Q16 unchanged).

## Findings

1. The "MPRR ≈ WDL" premise is false as stated; MPRR is segmentation, not height.
2. The deterministic-minimap-only premise is already refuted by three independent local lines.
3. The steep↔shadow signal — the cheapest gate on "MPRR segmentation + minimap" — is **unmeasured**
   and currently **unrunnable** on the available fixtures because both WDTs are stubs.
4. The PM4↔placement footprint signal is real and reproduced (0.6191 vs 0.1035/0.2956 controls),
   but it is union-level; no integrated "match PM4 → WMO → omit from minimap" path exists.
5. Cross-grid alignment (MPRR 512² ↔ minimap 256² ↔ dense 257²) is assumed, never measured.

## Next bounded phases (operator chooses; no code written yet)

- **P1 (zero new code, needs a fixture):** obtain or build a WDT with embedded Alpha tile data for
  `14_50`/`13_28`, then re-run Probe 1. Without this, the MPRR↔minimap link cannot be tested.
- **P2 (small read-only harness):** MPRR-conditioned refinement vs plain bilinear upsample against
  `height_257`, with shuffled/flipped/wrong-tile controls. Decisive for "does MPRR help height".
- **P3 (small read-only harness):** split the footprint probe into M2-only vs WMO-only overlap
  against `ObjectRoofMask256`/`ObjectContaminationMask256`, with the 512²→256² alignment measured.
  Decisive for "can PM4 identify WMOs to omit from minimaps".

## Residual gaps

- No training, GPU, harvest, capture, runtime, visual or real-client proof claimed.
- No local status promoted in the coverage-gap register; all external numbers are Titi's or quoted
  from named local receipts.
- The two survey reports and this receipt are under the gitignored `output/` root except this
  evidence file; no source/spec/memory-bank change was made in this research pass.
