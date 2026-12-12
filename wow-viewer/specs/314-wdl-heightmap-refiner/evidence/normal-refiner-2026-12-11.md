# Native-vertex normal refiner — 2026-12-11

**Result** · Spec 314 T010 is implemented. [`wdl_normal_refiner.py`](../../../data-harvester/src/harvester/v60/wdl_normal_refiner.py)
solves a 257×257 height field on the 33,025 native MCNK vertices by CPU least squares from a
raster-frame normal field, hard-anchored at the 545 WDL samples and the tile perimeter, then
densifies the native graph back to the interchange with the Stage 1 triangle-fan formula. On the six
held-out tiles of each build, MCNR guidance cuts native-vertex MAE from **2.661 → 0.855 yd** (Alpha)
and **2.325 → 1.618 yd** (Wrath), and slope MAE from **0.284 → 0.079** and **0.268 → 0.144 yd/yd**.
All 545 anchors and all 11 adjacent shared edges are exact (0 yd). The analytic plane is exact to
1.1e-5 yd and the curvature surface to 0.0125 yd MAE.

**Measured correction to the task premise.** The task states the stored `normal_xyz` is grid-frame
for both builds. That holds for Alpha v50.1 but **not** for the legacy Wrath v16 store: its
`normal_xyz` is the renderer-frame normal `(-ny, -nx, nz)`. Correlation against the donor height
gradients gives `corr(p_n, p_h) ≈ 0.93–0.97` for Alpha but `corr(p_n, q_h) ≈ -0.6…-0.98` and
`corr(q_n, p_h) ≈ -0.4…-0.94` for Wrath. The solver therefore takes an explicit `stored_frame`
(`grid` or `renderer`) and converts renderer→grid before computing gradients. Without that
conversion the Wrath MCNR-guided MAE was **3.458 yd**, worse than the fan; with it, **1.618 yd**.

## Files changed

- Solver: [`wdl_normal_refiner.py`](../../../data-harvester/src/harvester/v60/wdl_normal_refiner.py).
- Focused tests: [`test_wdl_normal_refiner.py`](../../../data-harvester/tests/v60/test_wdl_normal_refiner.py).
- Benchmark driver and report (generated under `output/`):
  [`run_benchmark.py`](../../../output/tmp/normal-refiner/run_benchmark.py),
  [`benchmark.json`](../../../output/tmp/normal-refiner/benchmark.json),
  [`diagnose.py`](../../../output/tmp/normal-refiner/diagnose.py).
- This receipt. No existing source, spec, task, memory-bank or C# file was edited.

## Commands and exit status

Run from `wow-viewer/data-harvester` with the TensorStore dependency path on `PYTHONPATH`.

```powershell
$env:PYTHONPATH = (Resolve-Path '../output/tmp/wdl-refiner-deps/packages').Path
$py = '.venv/Scripts/python.exe'
& $py -B -m pytest -p no:cacheprovider --basetemp '../output/tmp/pytest-normal-refiner' `
    tests/v60/test_wdl_normal_refiner.py -q
& $py -B -m ruff check src/harvester/v60/wdl_normal_refiner.py tests/v60/test_wdl_normal_refiner.py
& $py -B -m ruff format --check src/harvester/v60/wdl_normal_refiner.py tests/v60/test_wdl_normal_refiner.py
& $py -B '../output/tmp/normal-refiner/run_benchmark.py'
& $py -B '../output/tmp/normal-refiner/diagnose.py'
```

- `pytest` exited **0** and reported **16 passed in 6.03s**.
- `ruff check` exited **0** with `All checks passed!`; `ruff format` reformatted the two new files
  and the re-check passed.
- `run_benchmark.py` exited **0** and wrote `benchmark.json` with `gaps: []`.
- `diagnose.py` exited **0** and printed the per-tile normal/height gradient correlations.

## Solver contract

- **Native graph.** Same-parity dense nodes `(gx & 1) == (gy & 1)`: 129² even/even + 128² odd/odd =
  **33,025** vertices. Axial native edges span two dense cells (`2Δ`); diagonal native edges span
  `(Δ, Δ)`. The least-squares rows are `h[b] − h[a] = 0.5·(g[a] + g[b])·step` (trapezoidal rule) for
  `+x`, `+y`, `+x+y` and `−x+y` edges, with `Δ = 533.33333/256 ≈ 2.0833 yd`.
- **Gradients.** `p = −nx/nz`, `q = −ny/nz` (world yd per world yd). Valid normals supply `p, q`;
  mask-false or `|nz| < 0.05` vertices contribute the fan gradient at weight 0.25.
- **Hard constraints.** The 545 WDL anchors and every native vertex on the dense border are fixed to
  the fan values. This fixes the additive datum that normals alone cannot (bas-relief ambiguity).
- **Densification.** The solved 129×129 even/even and 128×128 odd/odd grids are expanded with the
  same four-triangle fan as [`wdl_refiner._triangle_fan`](../../../data-harvester/src/harvester/v60/wdl_refiner.py:119)
  at cell size 2, so every native vertex is reproduced exactly.
- **Frames.** `alpha-xzy` raw bytes are `(X, Z, Y)` with up `b1`; `standard-xyz` raw bytes are
  `(X, Y, Z)` with up `b2`. `stored_frame="renderer"` converts the legacy Wrath `(-ny, -nx, nz)`
  array back to grid frame.

## Analytic fixtures

| Fixture | Fan native MAE | Normal native MAE | Normal inner MAE | Max error | Anchor max | Perimeter max | Iterations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plane (`p=0.3`, `q=−0.2`) | — | 1.26e-6 yd | — | **1.12e-5 yd** | 0.0 | 0.0 | 201 |
| Curvature (8 yd, λ=128/96 cells) | 0.2453 yd | **0.01253 yd** | **0.002382 yd** | 0.5626 yd | 0.0 | 0.0 | 140 |

The curvature fixture defines the surface on dense indices, so its per-index gradient is divided by
`Δ` before building normals. The plane is exact to float32 round-off; the curvature interior is
0.0024 yd MAE, 100× better than the fan.

## Held-out native-tile comparison

Six holdout tiles per build from
[`native-wdl-donor-benchmark-2026-12-11.md`](native-wdl-donor-benchmark-2026-12-11.md:23). Each row
scores 33,025 native vertices. `slope` is the mean absolute axial-gradient error (stride 2).

| Build | Tile | Fan MAE | MCNR MAE | Fan slope | MCNR slope | Anchor max | Perimeter max |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5.3.3368 | (34,25) | 2.487 | **0.825** | 0.2430 | **0.0701** | 0.0 | 0.0 |
| 0.5.3.3368 | (34,26) | 4.101 | **1.232** | 0.4603 | **0.1226** | 0.0 | 0.0 |
| 0.5.3.3368 | (34,27) | 3.898 | **1.230** | 0.4335 | **0.1226** | 0.0 | 0.0 |
| 0.5.3.3368 | (34,28) | 1.602 | **0.491** | 0.1652 | **0.0459** | 0.0 | 0.0 |
| 0.5.3.3368 | (35,26) | 2.088 | **0.712** | 0.2257 | **0.0654** | 0.0 | 0.0 |
| 0.5.3.3368 | (35,27) | 1.794 | **0.637** | 0.1784 | **0.0502** | 0.0 | 0.0 |
| 3.3.5.12340 | (36,21) | 2.146 | **1.983** | 0.2322 | **0.1619** | 0.0 | 0.0 |
| 3.3.5.12340 | (36,22) | 1.729 | **1.128** | 0.1971 | **0.0936** | 0.0 | 0.0 |
| 3.3.5.12340 | (37,21) | 2.166 | **1.810** | 0.2711 | **0.1893** | 0.0 | 0.0 |
| 3.3.5.12340 | (37,22) | 1.302 | **0.856** | 0.1729 | **0.1055** | 0.0 | 0.0 |
| 3.3.5.12340 | (39,24) | 2.569 | **2.440** | 0.3063 | **0.1986** | 0.0 | 0.0 |
| 3.3.5.12340 | (39,25) | 4.040 | **1.492** | 0.4266 | **0.1177** | 0.0 | 0.0 |

Mean per build:

| Build | Fan MAE | MCNR MAE | Fan slope | MCNR slope | Valid normal fraction |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.5.3.3368 | 2.6614 | **0.8547** | 0.2843 | **0.07947** | 1.0000 |
| 3.3.5.12340 | 2.3253 | **1.6182** | 0.2677 | **0.14446** | 0.99994 |

Every one of the 12 tiles improves on both MAE and slope. The Wrath improvement is smaller because
its normals are noisier and its terrain is flatter (`nz` mean 0.74–0.97).

## Authored minimap luminance-gradient proxy (separate lane)

The fixed proxy mirrors `minimap_to_wdl_model._prepare_features`: luminance
`0.299R + 0.587G + 0.114B`, Sobel gradients `/8`, `nx = −gx·4`, `ny = −gy·4`, normalised with up = 1.
It is a separate input, not MCNR.

| Metric | Value |
| --- | ---: |
| Holdout tiles | 12 |
| Authored minimap tiles | 6 (all Alpha; Wrath has no `minimap_rgb_authored`) |
| Coverage | 50% |
| Native MAE | 9.7392 yd |
| Native slope MAE | 1.3614 yd/yd |

The proxy is far worse than both the fan and MCNR, as expected for a luminance-only estimate. It is
reported separately and is not used in the MCNR-guided numbers.

## Anchor and shared-edge exactness

- All 12 tiles report `anchor_max_yd = 0.0` and `perimeter_max_yd = 0.0`.
- 11 adjacent holdout pairs (6 Alpha, 5 Wrath) report `fan_max_yd = 0.0` and `mcnr_max_yd = 0.0`
  across the shared edge. The native perimeter is fixed to the fan, and the fan preserves shared WDL
  edges, so the normal-refined shared edges are byte-identical.

## Criterion to evidence

| Criterion | Actual evidence |
| --- | --- |
| A1 · Analytic plane | Max error **1.12e-5 yd**, native MAE 1.26e-6 yd, anchors and perimeter 0.0. |
| A1 · Analytic curvature | Normal native MAE **0.01253 yd** vs fan 0.2453 yd; inner MAE 0.002382 yd; anchors and perimeter 0.0. |
| A1 · Both real normal profiles | Alpha grid-frame and Wrath renderer-frame both checked against donor slopes; per-tile table above. |
| A1 · WDL anchors exact | `anchor_max_yd = 0.0` on all 12 holdout tiles. |
| A1 · Matching borders exact | 11 adjacent pairs, `mcnr_max_yd = 0.0` on every shared edge. |
| A1 · Six held-out tiles per build | 6 Alpha + 6 Wrath, fan vs MCNR MAE and slope in the table above. |
| A1 · Minimap proxy separate | 6/12 authored coverage, 9.7392 yd MAE, 1.3614 yd/yd slope, reported apart from MCNR. |
| Focused tests | `16 passed in 6.03s`, exit 0. |
| Lint/format | `ruff check` and `ruff format --check` exit 0. |
| Write containment | All generated artifacts under `wow-viewer/output/`; no existing file edited. |

## Gaps and operator-owned items

- The Wrath v16 store's renderer-frame `normal_xyz` is a measured property of that legacy export.
  The catalog's `normal_frame = standard-xyz` still describes the raw MCNR byte order; the solver's
  `stored_frame` describes the stored array. A future re-export should normalise it to grid frame.
- The minimap proxy is a diagnostic baseline only. Training and visual workbench acceptance remain
  operator-owned.
- No client MPQ read, harvest, training, GPU job or operator-owned run was performed. This receipt
  proves CPU solver behaviour and measured donor-tile error, not runtime, visual, FPS, audio or
  client behaviour.

[Relationship map](wdl-adt-mcnr-relationship-map-2026-12-11.md) ·
[Amendment](../amendment-2026-12-11-mesh-normals.md) ·
[Stage 1 benchmark](native-wdl-donor-benchmark-2026-12-11.md) ·
[Benchmark report](../../../output/tmp/normal-refiner/benchmark.json)
