# Handoff — Spec 318 deterministic inversion (2026-12-16)

**For**: next fresh chat. **Branch**: `318-wdl-refiner-v7`. **Operator owns**: training, GPU jobs, viewer proof. **Never**: regenerate depth maps, run training without operator approval.

## Where we are

**Deterministic donor-tile / paste route (2026-12-16, operator-directed).** The operator rejected the learned minimap→height converter (it failed repeatedly on real data: Spec 114/117/121/139/317) and pointed at the deterministic donor-tile tooling already in the codebase. Deep audit (`evidence/deterministic-donor-audit-2026-12-16.md`) · ADR (`docs/architecture/adr-318-deterministic-donor-2026-12-16.md`): the deterministic tooling is Spec 314 `wdl_normal_refiner.py` (0.855 yd Alpha / 1.618 yd Wrath), Spec 314 `wdl_mesh_refiner.py` donor residual transfer (3.36 yd), Spec 315 `DevelopmentSwathReconstructSupport.cs` whole-tile swath paste, and `harvester/v316/pastes.py` **paste atlas** (the "rosetta map of swaths/pastes"). **Operator reframing**: WDL is unreliable (a low-res index only); the terrain is made of swaths/"pastes" (MCVT+MCNR+MCLY patterns copied everywhere); index them into a rosetta paste atlas. **Grill decisions (ADR 318)**: donor residual transfer for the 1,144 blanks; normal refiner for the 271 real-terrain tiles (fill only missing chunks; `stored_frame=renderer`); swath paste as the donor matcher; flat-WDL blanks use the donor's full height anchored to the target's flat WDL value; unmatched flat-minimap blanks stay flat, no-donor-cleared-gate blanks use the best donor; paste atlas per-revision first (0.5.3, 3.0.1) then cross-era merge; query = WDL prefilter + minimap high-res match; block size 2. **Landed**: adapted `v316/pastes.py` to read `height_257`/`normal_xyz` and sample the 145 chunk vertices (`_chunk_arrays_from_dense`), added `--out` for per-revision atlases; `pytest tests/v316/test_pastes.py` 4/4, ruff clean. **Built**: 0.5.3 Azeroth paste atlas (685 tiles, 1,620 patterns, 55,604 instances, 1,003 blocks); 3.0.1 Northrend in progress. Next: finish the per-revision atlases, merge into the cross-era rosetta atlas, then query it for the development map's blank tiles. No training, no depth regeneration.

**Fresh route (2026-12-16, superseded by the deterministic donor-tile route above).** The operator rejected the deterministic-inversion / clean-light-variant / bounded-residual route and asked for a fresh look at the existing zarr data. Audit (`evidence/fresh-route-2026-12-16.md`): the 0.5.3 revision is the only paired supervision (1,758 tiles with minimap + height + normals + WDL; **no MCCV**); 3.0.1 has height + normals but no minimap/height_257; the 3.0.1 `development_nonweighted` is 9 blank tiles. Two bugs fixed: (1) the corpus builder accepted blank tiles with all-zero minimaps — now rejects `absent_signal:minimap_rgb`/`height_257` via the `present_*` flags; (2) the model input fed real 0.5.3 normals at training but a flat normal at inference — `IN_CHANNELS` is now 8 (wdl_outer, wdl_inner, minimap RGB, depth, object, liquid), normals dropped. Verified: `pytest tests/v318` 22/22, ruff clean, real-archive check 9 written / 10 absent-minimap / 1 missing-height.

**Source policy corrected 2026-12-16** (`evidence/source-policy-correction-2026-12-16.md`): the development map is the **target** (it does not exist in any game build); `original_development` is the base on hand; the zarr archive (game data) fills the gaps; `335-dev` and the Museum are **not** sources.

**Route**: learned universal converter (minimap + WDL → height) trained on the 0.5.3 paired supervision, applied to the development map's minimaps + WDL (`original_development/World/Textures/Minimap` + `original_development/World/Maps/development/development.wdl`); 3.0.1 is a donor-residual source; evaluation reference is the 271 real-terrain `original_development` tiles + WDL anchors.

**Superseded (do not extend)**: the deterministic photometric inversion (`inversion.py`), lighting grid search, MCCV albedo division, the "clean light variant" corpus columns, and the bounded-residual refiner scope. The earlier "MCCV breakthrough" was a flat-target artifact and was retracted in `specs/318-wdl-refiner-v7/evidence/mccv-albedo-division-correction-2026-12-16.md`.

## Key files

- `data-harvester/src/harvester/v318/inversion.py` — `invert_shading`, `infer_lighting`, `clean_minimap_luma`
- `data-harvester/src/harvester/v318/albedo.py` — `divide_albedo`, `mccv_luma_from_npy`
- `data-harvester/scripts/v318_invert.py` — CLI (`--mccv`, `--infer-lighting`, `--fan-weight`, `--tv-weight`)
- `tools/inspect/WowViewer.Tool.Inspect/AdtMccvDumpSupport.cs` — `inspect adt mccv-dump`
- Evidence: `specs/318-wdl-refiner-v7/evidence/` (read `inversion-weight-sweeps-2026-12-16.md` and the correction first)

## Next plan — bite-sized, one concern per step

### Phase A — Real lighting provenance (no training) — LANDED 2026-12-16

1. [x] Note mapping `ShadingMatchedTimeOfDayHours` → azimuth/elevation via `TerrainSolarDirection` — `specs/318-wdl-refiner-v7/evidence/lighting-provenance-note-2026-12-16.md`. Records the 0.5.3.3368 build gate and the `SweepSolarAzimuth` path for 3.3.5 tiles.
2. [x] C# `inspect adt lighting-match --input <adt> --minimap <png> --out <json>` (`AdtLightingMatchSupport.cs` + dispatch) calls `Evaluate` + `SweepSolarAzimuth`; tool build 0 errors; tile 1_1 JSON `status=not_evaluated`, `azimuth=225`, `elevation=24.25`.
3. [x] `harvester.v318.lighting.load_lighting_match(json)` + `tests/v318/test_lighting.py` (3 tests).
4. [x] `v318_invert.py --lighting-json` overrides `--infer-lighting`; tile 1_1: coarse grid 225°/65° photo 0.0473 lap 1.89 vs real lighting 225°/24.25° photo 0.0673 lap 1.62. Evidence: `specs/318-wdl-refiner-v7/evidence/lighting-provenance-wired-2026-12-16.md`.

### Phase B — Bounded deterministic proof (no training) — LANDED 2026-12-16

5. [x] Dumped MCCV + lighting JSON for 8 development tiles with authored MCCV (`1_1, 3_0, 3_3, 60_1, 62_3, 62_4, 62_5, 63_5`) + Museum lattices under `output/tmp/v318/phaseB/`.
6. [x] Ran the inversion on the 8 tiles; wrote `evidence/deterministic-bounded-2026-12-16.md`. 6 real-terrain tiles: mean height MAE vs Museum **1.24 yd** (pass < 2), mean Laplacian **2.57** vs Museum **0.20** (fail < 1.5).
7. [x] Gate failed on roughness → proceeded to Phase C.

### Phase C — Learned refiner only if Phase B fails — LANDED 2026-12-16

8. [x] Amended `spec.md` (Amendment A1) with the Phase B failure and the bounded-residual refiner scope.
9. [x] Extended `v318` corpus builder: `clean_light_variant` + `lighting_azimuth_deg`/`lighting_elevation_deg`/`lighting_source` (`--lighting-dir`); `pytest tests/v318` 21/21, ruff clean. Evidence: `evidence/phase-c-corpus-and-training-2026-12-16.md`.
10. [ ] Operator-owned: build the clean-signal corpus and retrain the 30M ONNX model (quickstart §1/§2). The agent does not run training.

## Constraints

- No depth regeneration. No training without operator approval.
- C# owns ADT parsing; Python never reads ADT binaries.
- One concern per step; validate after each step.
- Update `activeContext.md` + `progress.md` at session end.
