# Note — Lighting provenance: `ShadingMatchedTimeOfDayHours` → azimuth/elevation

**Date**: 2026-12-16. **Spec**: 318 (deterministic inversion, Phase A step 1).
**Sources cited**:
- `wow-viewer/specs/archived/111-minimap-lighting-calibration/contracts/minimap-lighting-calibration-contract.md`
  (Shading-match inference contract, items 1–5).
- `wow-viewer/src/core/WowViewer.Core.IO/Maps/MinimapShadingMatch.cs`
  (`Evaluate`, `SweepSolarAzimuth`, `Classify`, `IsRequiredBuild`).
- `wow-viewer/src/core/WowViewer.Core/Terrain/TerrainSolarDirection.cs`
  (`Evaluate`, `EvaluateElevationDegrees`, `FromSpherical`, `TracedSourceAzimuthDegrees`).

## What the C# shading match actually produces

`MinimapShadingMatch.Evaluate` sweeps `hour = 0..23` (step `TimeStepHours`, default 1) and, for
each hour, renders a candidate through the production `TerrainMinimapCompositor` /
`TerrainSolarDirection` path (contract item 1) and correlates luma patterns (contract item 2).
It returns a `MinimapLightingProvenance` with:

- `ShadingMatchStatus` — exactly one of `matched`, `low_confidence_ambiguous`,
  `low_confidence_flat_terrain`, `not_evaluated` (contract item 3).
- `ShadingMatchedTimeOfDayHours` — the best hour, or `null` for `low_confidence_flat_terrain`
  and `not_evaluated`.
- `ShadingMatchConfidence` — margin-derived confidence in `[0, 1]`.
- `ShadingMatchBuildFingerprint` — the build the result was computed against (contract item 5).

**Build gate (contract item 4):** `Evaluate` calls `IsRequiredBuild(buildFingerprint)`, which
requires `ClientBuildKey == 0.5.3.3368`. Any other build returns `not_evaluated` without rendering
a candidate. The development map is 3.3.5, so `Evaluate` on a development tile is `not_evaluated`
by design — this is a named reason, not a failure.

## Mapping hour → azimuth/elevation

`TerrainSolarDirection` holds a **constant source bearing** all day and only cycles elevation:

- Azimuth: `TerrainSolarDirection.TracedSourceAzimuthDegrees = 45°` (north-west; measured from
  +X = North toward +Y = West). `Evaluate(gameTime)` uses this constant.
- Elevation: `TerrainSolarDirection.EvaluateElevationDegrees(gameTime)` with
  `gameTime = hour / 24f`, a smooth peak at solar noon between
  `TracedMinimumElevationDegrees = 20°` (midnight) and `TracedMaximumElevationDegrees = 37°`
  (noon).
- Light vector: `TerrainSolarDirection.FromSpherical(azimuth, elevation)` =
  `(cos(el)·cos(az), cos(el)·sin(az), sin(el))`.

So for a `matched` result:

```
azimuth_deg   = TerrainSolarDirection.TracedSourceAzimuthDegrees        // 45
elevation_deg = TerrainSolarDirection.EvaluateElevationDegrees(hour / 24f)
```

The same numeric convention is used by the Python forward model
`harvester.v50.terrain_lighting_torch.sun_vector_torch(azimuth_deg, elevation_deg)`
(`(cos(el)·cos(az), cos(el)·sin(az), sin(el))`), so the C# angles can be passed straight into
`invert_shading` with no conversion. (The doc-comment labels differ — `sun_vector_torch` calls
90° "east" while `TerrainSolarDirection` calls 90° "west" because +Y is West in WoW world axes —
but the vector formula is identical, so the numeric azimuth is directly compatible.)

## The 3.3.5 gap and the corrected path

Because `Evaluate` is 0.5.3-only, a 3.3.5 development tile cannot get a `matched` hour from it.
`MinimapShadingMatch.SweepSolarAzimuth` is **deliberately not build-gated** (its doc-comment says
it is "a measurement instrument and is useful precisely on the builds whose model is unknown").
It sweeps azimuth (default 15° step) × hour (1 h step) and returns:

- `BestAzimuthDegrees`, `BestHour`, `BestScore01`, `AzimuthMargin`, `SignalStrength`, `Evaluable`.

For a 3.3.5 tile the provenance-backed lighting is therefore:

```
azimuth_deg   = sweep.BestAzimuthDegrees
elevation_deg = TerrainSolarDirection.EvaluateElevationDegrees(sweep.BestHour / 24f)
```

The `inspect adt lighting-match` verb (Phase A step 2) calls **both**: `Evaluate` for the
contract status/confidence/hour (which is `not_evaluated` on 3.3.5) and `SweepSolarAzimuth` for
the actual azimuth/hour on any build. The JSON carries both, plus top-level `azimuth_deg` /
`elevation_deg` derived from the sweep when `Evaluate` did not match.

## Limits

- The shading match is an inference, not proof of the historical capture time
  (`EvidenceDirectionalStructureMatch = "directional_structure_match_not_capture_proof"`).
- `SweepSolarAzimuth` uses the traced 20–37° elevation band; it does not search elevations outside
  that band. The earlier coarse grid (25/45/65°) was a guess, not provenance.
- No viewer proof; the operator owns the visual verdict.
