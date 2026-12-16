# Receipt — Phase A: real lighting provenance wired (2026-12-16)

**Status**: Phase A landed at source/evidence level. The C# `MinimapShadingMatch` path now
produces per-tile azimuth/elevation and the inversion CLI consumes it. On tile 1_1 the real
lighting agrees on azimuth with the coarse grid but uses the traced 20–37° elevation band; the
height is still not viewer-ready. No training, no depth regeneration, no viewer proof.

## Changes

- `specs/318-wdl-refiner-v7/evidence/lighting-provenance-note-2026-12-16.md` — one-page note
  mapping `ShadingMatchedTimeOfDayHours` → azimuth/elevation via `TerrainSolarDirection`, citing
  the Spec 111 contract and `MinimapShadingMatch.cs`. Records the 0.5.3.3368 build gate and the
  corrected `SweepSolarAzimuth` path for 3.3.5 tiles.
- `tools/inspect/WowViewer.Tool.Inspect/AdtLightingMatchSupport.cs` — new
  `inspect adt lighting-match --input <adt> --minimap <png> --out <json> [--build <version>]`.
  Calls `MinimapShadingMatch.Evaluate` (contract status/confidence/hour) and
  `MinimapShadingMatch.SweepSolarAzimuth` (not build-gated), writes `status`, `hour`,
  `confidence`, `azimuth_deg`, `elevation_deg`, `lighting_source`, and the sweep block.
- `tools/inspect/WowViewer.Tool.Inspect/Program.cs` — dispatch case under `adt`.
- `data-harvester/src/harvester/v318/lighting.py` — `load_lighting_match(json)` returning a
  `LightingMatch(azimuth_deg, elevation_deg, status, hour, confidence, source)`.
- `data-harvester/tests/v318/test_lighting.py` — 3 tests (matched JSON, sweep JSON from file,
  missing angles rejected).
- `data-harvester/scripts/v318_invert.py` — `--lighting-json` flag; overrides `--infer-lighting`;
  records `lighting_source` in the output JSON.

## Verification

| Command | Exit | Result |
|---|---:|---|
| `dotnet build wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug` | 0 | 0 errors |
| `dotnet .../WowViewer.Tool.Inspect.dll adt lighting-match --input .../development_1_1.adt --minimap .../development_1_1.png --out .../development_1_1.json` | 0 | `status=not_evaluated`, `sweep=225deg/4h`, `azimuth=225`, `elevation=24.3` |
| `uv run pytest tests/v318/test_lighting.py -q` | 0 | 3 passed |
| `uv run python scripts/v318_invert.py ... --lighting-json .../development_1_1.json --mccv ... --fan-weight 0.02 --iterations 300 --device cpu` | 0 | photo MAE 0.0673, lighting 225°/24.25° |
| `uv run python scripts/v318_invert.py ... --infer-lighting --mccv ... --fan-weight 0.02 --iterations 300 --device cpu` | 0 | photo MAE 0.0473, lighting 225°/65° |

The C# JSON for tile 1_1 (`output/tmp/v318/lighting/development_1_1.json`):

```json
{
  "build": "3.3.5.12340",
  "status": "not_evaluated",
  "hour": null,
  "confidence": null,
  "azimuth_deg": 225,
  "elevation_deg": 24.25,
  "lighting_source": "azimuth_sweep",
  "sweep": { "evaluable": true, "best_azimuth_deg": 225, "best_hour": 4,
             "best_score": 0.7712, "azimuth_margin": 0.1042, "signal_strength": 0.0144 }
}
```

`status=not_evaluated` is the Spec 111 FR-006 build gate (0.5.3.3368 only); the 3.3.5 tile gets
its angles from the non-build-gated `SweepSolarAzimuth`.

## Tile 1_1 comparison (MCCV albedo division, fan_weight 0.02, 300 iterations)

| Lighting | Azimuth | Elevation | Photo MAE | Mean Laplacian | Converged |
|---|---:|---:|---:|---:|---|
| Coarse grid (`--infer-lighting`) | 225° | 65° | 0.0473 | 1.89 | yes |
| **Real lighting JSON (sweep)** | **225°** | **24.25°** | **0.0673** | **1.62** | **yes** |

The sweep and the coarse grid agree on azimuth (225°). The difference is elevation: the sweep
uses the traced client band (20–37°), the coarse grid picked 65°. The real lighting gives a
slightly worse photometric fit (0.0673 vs 0.0473) but a slightly smoother height (Laplacian 1.62
vs 1.89). Both are far from viewer-ready (target Laplacian < 1.5; Museum ~0.42).

## Honest limits

- The real lighting provenance is wired and works, but it does not by itself make the height
  viewer-ready. The Python forward model (`render_hillshade_torch`, analytic normals from height)
  and the C# compositor (`MinimapShadingMatch`, MCNR normals) are different forward models, so the
  sweep's best lighting is not guaranteed to be the inversion's best lighting.
- The sweep correlates against the raw authored minimap luma, not the albedo-divided target.
- `Evaluate` is 0.5.3-only; a 3.3.5 tile cannot get a `matched` hour from it. The sweep is the
  provenance path for 3.3.5.
- No object mask was applied on tile 1_1.
- No training, no depth regeneration, no viewer proof.

## Next

Phase B: dump MCCV + lighting JSON for 8 development tiles with authored MCCV, run the inversion
with real lighting + MCCV, and write `deterministic-bounded-2026-12-17.md` with per-tile photo MAE,
height MAE vs Museum, Laplacian and converged. If mean height MAE < 2 yd and mean Laplacian < 1.5,
stop and hand to the operator for viewer proof; otherwise proceed to Phase C (learned refiner,
operator-owned training).
