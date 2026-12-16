# Handoff — Spec 318 deterministic inversion (2026-12-16)

**For**: next fresh chat. **Branch**: `318-wdl-refiner-v7`. **Operator owns**: training, GPU jobs, viewer proof. **Never**: regenerate depth maps, run training without operator approval.

## Where we are

The v7-lineage ONNX model + corpus + writer are landed (commits `3452ba09`…`785ac663`). The operator then redirected to a deterministic, lighting-aware path: the authored minimap is albedo × baked hillshade (LIT / Light DBC), and the hillshade is the real signal. We implemented photometric inversion (`inversion.py`), lighting grid search, WDL-fan attraction, MCCV albedo division, and an `inspect adt mccv-dump` C# tool.

**Honest state**: the inversion converges photometrically (MAE 0.03–0.08) but the recovered height is NOT viewer-ready (Laplacian 1.3–3.2 vs Museum ~0.42; some tiles flat and offset). The earlier "MCCV breakthrough" was a flat-target artifact and was retracted in `specs/318-wdl-refiner-v7/evidence/mccv-albedo-division-correction-2026-12-16.md`. The inverse problem is underdetermined; neither weight tuning nor raw MCCV division fixes it.

## Key files

- `data-harvester/src/harvester/v318/inversion.py` — `invert_shading`, `infer_lighting`, `clean_minimap_luma`
- `data-harvester/src/harvester/v318/albedo.py` — `divide_albedo`, `mccv_luma_from_npy`
- `data-harvester/scripts/v318_invert.py` — CLI (`--mccv`, `--infer-lighting`, `--fan-weight`, `--tv-weight`)
- `tools/inspect/WowViewer.Tool.Inspect/AdtMccvDumpSupport.cs` — `inspect adt mccv-dump`
- Evidence: `specs/318-wdl-refiner-v7/evidence/` (read `inversion-weight-sweeps-2026-12-16.md` and the correction first)

## Next plan — bite-sized, one concern per step

### Phase A — Real lighting provenance (no training)

1. Read `wow-viewer/specs/111-minimap-lighting-calibration/contracts/minimap-lighting-calibration-contract.md` and `MinimapShadingMatch.cs`. Deliverable: a one-page note mapping `ShadingMatchedTimeOfDayHours` → azimuth/elevation via `TerrainSolarDirection`. Verify: note exists and cites both files.
2. Add a C# verb `inspect adt lighting-match --input <adt> --minimap <png> --out <json>` that calls `MinimapShadingMatch.Evaluate` and writes `hour`, `confidence`, `status`. Verify: tool build 0 errors; run on `development_1_1.adt` + its minimap, JSON has `status: matched` or a named reason.
3. Add `harvester.v318.lighting.load_lighting_match(json)` returning azimuth/elevation from the C# JSON. Verify: unit test with a synthetic matched JSON returns finite angles.
4. Wire `--lighting-json` into `v318_invert.py` so it overrides `--infer-lighting`. Verify: run on tile 1_1 with the real JSON; record photo MAE + Laplacian vs the coarse-grid run in a new evidence file.

### Phase B — Bounded deterministic proof (no training)

5. Dump MCCV + lighting JSON for 8 development tiles that have authored MCCV (tile 1_1 is known good; find others via `mccv-stats`). Verify: 8 `.rgb` + 8 `.json` files under `output/tmp/v318/`.
6. Run `v318_invert.py` on those 8 tiles with real lighting + MCCV; write `evidence/deterministic-bounded-2026-12-17.md` with per-tile photo MAE, height MAE vs Museum, Laplacian, converged. Verify: table has 8 rows and honest limits.
7. If mean height MAE < 2 yd and mean Laplacian < 1.5: the deterministic path works — stop and hand to operator for viewer proof. If not: proceed to Phase C.

### Phase C — Learned refiner only if Phase B fails

8. Amend `spec.md` with the measured Phase B failure and the refiner scope (input = clean light variant + lighting + WDL; output = bounded residual). Verify: amendment committed.
9. Extend `v318` corpus builder to store `clean_light_variant` and lighting params per sample. Verify: `pytest tests/v318` green, manifest has the new columns.
10. Retrain the 30M ONNX model on the clean signals (operator-owned GPU command in quickstart). Verify: operator runs it; agent does not.

## Constraints

- No depth regeneration. No training without operator approval.
- C# owns ADT parsing; Python never reads ADT binaries.
- One concern per step; validate after each step.
- Update `activeContext.md` + `progress.md` at session end.
