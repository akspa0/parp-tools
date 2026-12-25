# Active Context — wow-viewer

**Updated 2026-12-24.** Registry: [`specs/STATUS.md`](../specs/STATUS.md). Release `v0.7.3` (prepared 2026-12-17, awaiting tag/push). Full pre-compression detail: [`archive/2026-12-17-pre-compression-active-context.md`](archive/2026-12-17-pre-compression-active-context.md).

## Live state

- **Spec 327 Core-Set Curation, Leak-Free Splits, and Buried-Plane-Safe `WL*` Waterway Priors (`T001`–`T014`) LANDED 2026-12-24.** Added C# `curate-coreset` (`CoreSetCuratorService.cs`), `TileCurationEvaluator` step-cliff filter (`< 64` levels) + compressed-rich rescue, Python `--manifest` support + `4×4` spatial-block leak-free default splits across Stage 1/2/3C, and `GuidedWaterwayPriorService.cs` with empirical buried-`WL*` hillside gating (`curZ < surfZ + 2.667 yd` after measuring 57.2% of `original_development` `WL*` pixels sit under dry hills). Also landed strict WDL adherence (`GuidedWdlFidelityService.cs`, commit `a0e72325`), Stage 1 object-erase + C# harmonic flattening + Titi-exact `PM4.md` (`cb7504b2`) WMO matcher (commit `2c480b3b`). Verified: C# `Debug` + `Release` `MinimapLab.Tests` **103/103**; Python `ruff` clean + `pytest tests/minimap_lab` **43/43**; real `curate-coreset` over 5,624 local tiles took **13.20s** (`cross_build=2352`, `step_cliff=81`, `visual_or_flat=152`, `selected=432`, `K=144 R^2=0.8383`, `train=379 / val=53` → `output/minimap-lab/coreset-all-v1.json`). **Next (operator-owned):** train Stage 1 on `coreset-all-v1.json`, run `match-pm4-objects` + `minimap_lab_stage3c_infer.py --stage1-dir` + `build-map`, and inspect in `WoWViewer`. [Spec 327](../specs/327-coreset-curation-and-waterway-priors/spec.md) · [Tasks](../specs/327-coreset-curation-and-waterway-priors/tasks.md)
- **Spec 326 Minimap-to-ADT Factor Workbench — Phases 1, 2, and 3 (`T001`–`T007d`, `T009`–`T010c`, `T012`, `T013b`) LANDED 2026-12-23.** Standalone C# workbench [`tools/minimap-lab/`](../tools/minimap-lab/) (`probe`, curated `export-factors`, binary `build-wdl` via `WdlWriter`) + viewer layered `md5translate`, `MPHD & 0x04` weighted blending, and `AdtMcalDecoder` RLE fixes + greenfield PyTorch CUDA suite [`data-harvester/src/minimap_lab/`](../data-harvester/src/minimap_lab/) (Stage 1 Canonicalizer `I_real → I_clean, M_obj, M_water`, Stage 2 Intrinsic Decomposer `I_clean → A_albedo, S_shade, N_mcnr` hitting `ShR = +0.794` global / `0.91–0.98` gallery by Epoch 10 on curated 3.0.1, and Stage 3B DCT-II Poisson `N_hat → h_mcvt` + sparse least-squares border stitcher). Verified: `MinimapLab.Tests` 41/41; `pytest tests/minimap_lab` 16/16; `ruff` clean. **Next (operator-owned):** run `minimap_lab_recover_height.py --stitch` + `MinimapLab build-wdl` on finished `stage2-curated-v3/best.pt`, and train Stage 1 (`minimap_lab_stage1_train.py`) on `curated-301`. [Spec 326](../specs/326-minimap-factor-workbench/spec.md) · [Phase 1](../specs/326-minimap-factor-workbench/evidence/phase1-build-test-2026-12-23.md) · [Phase 2](../specs/326-minimap-factor-workbench/evidence/phase2-cuda-trainer-2026-12-23.md) · [Phase 3](../specs/326-minimap-factor-workbench/evidence/phase3-stage1-height-wdl-2026-12-23.md)
- **Spec 324 PM4 Slack, Window and MPRR-Z Audit — read-only probes landed 2026-12-17, corrected for the split-ADT companions.** Five new probes (`pm4 slack-field-audit`, `chunk-coverage`, `mprr-z`, `msur-window`, `mprr-terrain-signal`) + 19 focused tests over the authentic `test_data/original_development` corpus (616 PM4, 466 root ADTs, 333 `_tex0.adt`, 426 `_obj0.adt`). **Correction:** the development map is Cataclysm split-format — the root ADT carries MCVT/MCNR only; MCLY/MCAL live in `_tex0.adt` and MDDF/MODF in `_obj0.adt`; the probes now read the companions (72 `_tex0`, 297 `_obj0` parsed). **MPRR:** no terrain Z beyond the leaf liquid height (leaf-type correlations `0x19` 0.0049, `0x29` 0.0002, `0x20` 0 records; liquid height 0.0158); leaf types are classification only; MPRL Z − ADT terrain Z `medianAbs=24.7246` yd (reproduces Q20), MSUR placement Z − terrain `15.7929`, MODF placement Z − terrain `49.1558` (255 samples), MPRL Z − placement Z `3.1397`; MPRR steep vs MCNR `r=-0.0290`, vs terrain mesh `r=-0.0240`, vs minimap gradient `r=0.1771` (shuffled 0.0001, wrong-tile 0.0159); MPRR walkable vs `_tex0` MCAL/MCLY `r=-0.0133` (shuffled 0.0008, wrong-tile -0.0100, 6,340,608 samples); MPRR covered vs `_obj0` object placements `frac=0.0342` (shuffled 0.0473, wrong-tile 0.0236, 58,338 samples); MPRR steep 10.02% vs WDL steep 11.90% (delta −1.88 pp; MPRR higher on 176 tiles, WDL higher on 246). **Slack/window:** every constant field is constant; `uncovered=0` of 177,290,071 bytes; MSVI/MSLK windows back-to-back `517,783/517,783`, MSVT first-use `309/309`; MSHD shared rectangle holds `620/657` exact. [MPRR-Z receipt](../specs/324-pm4-slack-window-audit/evidence/mprr-z-2026-12-17.md) · [MPRR terrain-signal receipt](../specs/324-pm4-slack-window-audit/evidence/mprr-terrain-signal-2026-12-17.md) · [claim reconciliation](../specs/324-pm4-slack-window-audit/evidence/claim-reconciliation-2026-12-17.md)
- **Restoration target is `development`.** Use `test_data/original_development` as the base and C# reads from the original 3.0.1 Northrend MPQs for matched donor tiles. The 736-tile direct-remix export planned every donor back onto its own coordinates and repacked alpha incorrectly. Tile `40_16` passed validation while 150 of 284 overlays changed. The direct-remix output is historical diagnostic evidence. [Scope correction and proof](../specs/321-epic-native-client-signal-path/evidence/development-target-correction-2026-12-17.md)
- **Epic 321 T013 landed 2026-12-17.** `AlphaToLkConverter` now reads the native 1024×1024 alpha pack and `[cx, cy]` layer/hole indexing; new `inspect development-alpha-donor-transfer` staged 0.5.3.3368 Azeroth `29_52` → development `62_2` (SHA-256 `ae4b5633…9886`, `adt validate` 1/1, PAINT1 readback 0 layer/texture/mask diffs across 895 layers, 256 MCNK on target, 663 MDDF + 10 MODF rebased, base files unchanged). [T013 receipt](../specs/321-epic-native-client-signal-path/evidence/t013-alpha-transfer-2026-12-17.md)
- **Data tooling receipts.** Epic 320 consolidated the MPQ reader and passed T011 byte-equality 1/1. Epic 321 native paint dumps succeeded for 736 Northrend, 1,872 Alpha, and 466 development tiles. Epic 322 byte-preserving writer passed T012 6/6 and T013 structural validation 1,225/1,225. Epic 323 D316→zarr T006 wrote 1,555 frames with `ok:true`.
- **Automation scripts:** [`scripts/verify-all.ps1`](../scripts/verify-all.ps1) (agent gates: build, focused C#, pytest, ruff) and [`scripts/run-operator-runs.ps1`](../scripts/run-operator-runs.ps1) (operator MPQ reads, writes receipts). Receipt: [`specs/323-.../evidence/verify-all-2026-12-17.md`](../specs/323-epic-harvest-path-consolidation/evidence/verify-all-2026-12-17.md).
- **Spec 319 A6 paint-region matcher:** same-coordinate preference added (dev `2_0` → Azeroth `2_0`, not `31_49`); 98 pytest, ruff clean. Evidence: [`specs/321-.../evidence/native-match.md`](../specs/321-epic-native-client-signal-path/evidence/native-match.md).
- **Disk:** ~137 GB freed 2026-12-17; only `output/zarr/donor-archive/` kept as zarr store; `output/exports/development-rebuild/` kept.
- **PM4 deep dive (Spec 324):** Titi's PM4.md upstream delta 2026-12-17 recorded (1,504 insertions, 215 deletions; 330 → 1,619 lines). The doc now states terrain heights are not stored in PM4 (they are the ADT's), verifies the chunk order on 502/502 files and the MSVI/MSLK window layout on 309 files, and adds a large *Ruled out* register plus an 11-item *What is left* list. Spec 324 (slack/window/MPRR-Z audit) authored; plan/tasks queued. [Delta](../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-17.md)

## Next bounded action

**THE MINIMAP → HEIGHT REGRESSION IS STOPPED — the wall is the input, not the trainer
(2026-12-18).** The operator killed the 200-epoch run at epoch 164; it plateaued at
`val_total = 2.1033` from epoch 134 (`grad_rel ≈ 1.07`, `grad_corr ≈ 0.16`). Measured on the
0.5.3 paired tiles: the minimap luma vs the true hillshade correlates **0.20 at best** (az 225° /
el 60°), 0.01–0.14 at the detail scale, and the luma vs the height is **−0.07**; the hillshade
modulation (~0.0015) is 24× smaller than the albedo high-pass std (0.036). Alignment is correct
(D4 k=0 best, best shift (0,−1) 0.224 vs 0.204). The model's plateau is the optimum: it predicts
the low-frequency elevation prior and zero detail. No trainer, loss or architecture recovers
information that is not in the minimap. The only strong minimap→height correlation is tile
identity (the 2026-12-16 minimap-donor match, 170 tiles at corr 0.8–0.997) — a lookup, not a
regression. [Information-limit receipt](../specs/318-wdl-refiner-v7/evidence/minimap-to-height-information-limit-2026-12-18.md) ·
[Trainer receipt](../specs/318-wdl-refiner-v7/evidence/minimap-to-height-trainer-2026-12-18.md) ·
[One-shot receipt](../specs/318-wdl-refiner-v7/evidence/minimap-to-height-oneshot-2026-12-18.md)

**Do not restart the minimap→height training.** The trainer, model and one-shot pipeline remain
in the tree (`harvester/v318/minimap_to_height.py`, `scripts/v318_minimap_to_height_train.py`,
`scripts/minimap_to_adt.py`, `inspect minimap-to-adt`); the checkpoint at
`models/v318-minimap-to-height/best.pt` is a low-frequency prior, not a terrain reconstruction.

**Approach audit + final decision (2026-12-18):** [`docs/WoWViewer/reconstruction-approach-audit.md`](../docs/WoWViewer/reconstruction-approach-audit.md)
— 22 approaches with measured outcomes and 11 untried gaps. **Final decision: the development-map
lane uses development-map data only; 0.5.3 is the pre-alpha restoration lane's data and is out of
scope here.** The audit was 0.5.3-heavy because 0.5.3 is the only revision in the archive with
paired `minimap_rgb` + `height_257` (1,749 tiles); that is a data-availability bias, not a property
of the development map. The development map's own paired supervision is its 352 root ADTs + 2,132
minimaps (development minimaps carry ~2× the shading signal of 0.5.3: raw 0.386 vs 0.2035,
high-pass 0.44 vs 0.21 at k=41). Development-map gaps: **G2** the target-domain paired set was
never used; **G3** the alpha-decoupled shadow signal (Spec 264: 78–82 % of minimap luminance is
MCAL albedo, not shading) was never fed to the model. Next bounded step: a read-only target-domain
measurement on the 352 root ADTs + minimaps with the alpha-decoupled shadow signal; if held-out
r ≥ 0.7, train a target-domain model on the 352 tiles; if not, the development map's terrain is
the Museum base + the 1,337-tile rebuild. G1/G5 are reclassified as pre-alpha-lane gaps.

**Parked (do not extend):** the paste atlas lane, the whole-tile donor lane, the `42_52` staging.

## Proof owner

Operator owns all live viewer smoke, screenshots, FPS/audio, release ZIP/tag pushes, training/GPU, broad harvests, long captures, real-client proof. Builds and unit tests are not runtime proof (§9.2).

## Gaps

- No live visual confirmation for PM4 Terrain, WL* weld editing, v0.7.0 UI refactor, or the 320–322 viewer smoke.
- Release ZIP must contain `data/population/{0.5.3,3.3.5a}/dialogue_flavor.json`.
- Pre-alpha Northrend paint (dev `15_34`/`16_34`/`17_34`/`48_24`/`53_41`) has no distinctive donor yet.

## Constraints

Preserve working format readers and `AlphaWdtWriter`; Spec Kit first; `[x]` needs a §9.2 receipt; no new `WorldScene`/`ViewerApp` members; no file above ~2,000 lines; data tooling is C# (Python only for ML under `data-harvester/`); client roots are runtime config, never hardcoded; never route work to Terra; default sub-agent model `deepseek/deepseek-v4.1-flash-1017` via OpenRouter; Titi's PM4 doc is the naming authority. **No new datastores (operator 2026-12-18): read client data from the MPQs directly (`MpqArchiveCatalog` + `Md5TranslateResolver`), read the development map from the loose `original_development` files, train against that; do not recompress into a zarr/v60 store.** Worktree: `imgui.ini` is a pre-existing dirty change — leave it.
