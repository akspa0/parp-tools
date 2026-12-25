# Feature Specification: Core-Set Curation, Leak-Free Splits, and 5.333-yd Waterway Priors

**Feature Branch**: `development-branch` (Spec `327-coreset-curation-and-waterway-priors`)

**Created**: 2026-12-24

**Status**: Active — Approved by Operator

**Input**: User description: "use speckit, and also fix all those bugs [50x paste/cross-build redundancy, step-cliff poison tiles, 99.6% train/val leakage, ~144 canonical brush core-set curation], plus preserve compressed-rich WoWEdit tiles scaled into ±2.778 Z (3.33x scale factor) and model the canonical 5.333-unit (±2.667 Z) WL* water-plane channel band relative to local terrain for waterway reconstruction."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Stratified 144-Brush Diversity Core-Set Curation (Priority: P1)

As an operator training Stage 1 (object detect/erase) and Stage 3C (terrain refiner) models across multi-era WoW factor packs (`0.5.3`, `3.0.1`, `3.3.5`), I can run one fast C# command (`curate-coreset`) that deduplicates cross-build copies, filters out degenerate step-cliff poison tiles while preserving compressed-rich scaled terrain, clusters the ~144 canonical D4-invariant terrain brush archetypes, and outputs a compact ~432-tile zero-copy manifest (`coreset-manifest.json`) with a leak-free spatial-block + paste-group train/val split.

**Why this priority**: Eliminates ~13× redundant training work (5,624 heavily duplicated tiles → ~432 maximally diverse prototypes), cuts GPU training time by an order of magnitude, prevents flat rolling-plains dominance in Stage 1, and fixes the 99.6% train/val leakage proved in Spec 116.

**Independent Test**: Run `WowViewer.Tool.MinimapLab curate-coreset` over synthetic multi-root factor packs containing duplicate `(map, x, y)` tiles, near-duplicate D4-rotated pastes, step-cliff poison tiles, compressed-rich `±2.778 yd` tiles, object-rich towns, and diverse biomes; verify deterministic manifest output, cluster counts, explained variance report, zero train/val block or paste-group overlap, and zero disk copying.

**Acceptance Scenarios**:

1. **Given** multiple client factor-pack roots containing overlapping `(map, x, y)` tiles and D4-rotated Paste copies, **When** `curate-coreset` runs, **Then** duplicate `(map, x, y)` entries are collapsed (keeping an earlier build only when terrain/minimap genuinely diverges) and near-duplicate Paste tiles share a `paste_group_id` so they cannot straddle train and validation.
2. **Given** a corpus containing step-cliff poison tiles (`<= 64` distinct heights across a large range) and compressed-rich sculpted tiles (`0.35–1.0 yd` range with `>= 128` distinct smooth height levels), **When** curation evaluates them, **Then** step-cliff tiles are rejected with `"step_cliff"` and compressed-rich tiles are retained and tagged `is_compressed_rich = true`.
3. **Given** default quotas (`144` terrain-prefab medoids, `144` visible-object-rich prototypes, `144` biome/cliff/shoreline prototypes), **When** `curate-coreset` finishes, **Then** it writes a valid JSON manifest reporting cluster count, explained variance $R^2$, tight-Paste cluster count, and disjoint spatial-block + paste-group `train` and `val` lists.

---

### User Story 2 - Manifest Consumption & Leak-Free Default Splits in ML Trainers (Priority: P1)

As an operator running Stage 1, Stage 2, or Stage 3C training in `data-harvester`, I can pass `--manifest <coreset-manifest.json>` to train directly on the C#-curated core set with its exact leak-free split, and even without `--manifest`, default train/val splitting groups tiles by spatial blocks `(map, tile_x // 4, tile_y // 4)` instead of per-tile SHA-256 hashes so edge-adjacent and cross-build duplicate tiles never leak across splits.

**Why this priority**: Closes the live 99.6% edge/cross-build validation leak across all MinimapLab trainers and makes the C# core-set manifest immediately usable with zero workflow friction.

**Independent Test**: Run `pytest tests/minimap_lab` verifying (a) `--manifest` loads exact `train`/`val` splits in both Stage 1 and Stage 3C trainers and trains/evaluates cleanly, and (b) default `split_tiles` places identical `(map, x, y)` tiles from multiple roots and tiles sharing the same `4×4` spatial block strictly on the same side of the split.

**Acceptance Scenarios**:

1. **Given** a `coreset-manifest.json` produced by `curate-coreset`, **When** passed via `--manifest` to `minimap_lab_stage1_train.py` or `minimap_lab_stage3c_train.py`, **Then** only the manifest's `train` and `val` tile directories are loaded and used verbatim for training and validation.
2. **Given** multiple `--data-root` directories without `--manifest` containing overlapping `(map, x, y)` tiles and adjacent tiles inside a `4×4` spatial block, **When** `split_tiles` partitions them, **Then** no `(map, tile_x // 4, tile_y // 4)` block appears in both `train` and `val`.

---

### User Story 3 - Canonical 5.333-yd (`±2.667 yd`) `WL*` Waterway Channel Reconstruction (Priority: P2)

As an operator reconstructing `development` with `build-map`, any tile covered by a `WL*` liquid file (whether WDL-less or WDL-backed) has its waterway bed smoothly carved using WoWEdit's canonical `5.333 yd` (`16/3 yd`, `±2.667 yd` around `surfaceZ`) water-plane band — descending smoothly from the waterline at the `WL*` boundary down into the submerged channel bed while keeping surrounding dry banks smoothly at or above `surfaceZ` without disturbing dry WDL terrain, `RealAdt`s, or verbatim donor tiles.

**Why this priority**: Previously, `WL*` liquid bodies were ignored completely whenever a coarse 33.3-yd WDL existed (allowing dry WDL terrain to bridge across narrow creeks/rivers) and used a flat single-depth step on WDL-less tiles instead of a smooth bank-to-bed channel profile.

**Independent Test**: Run C# xUnit tests with synthetic `WLW` river/lake footprints on both WDL-backed and WDL-less tiles; verify smooth signed-distance channel carving inside `WL*` strictly below `surfaceZ`, zero dry-terrain distortion outside `WL*` on WDL-backed tiles, smooth bank transition on WDL-less tiles, and `0.00000 yd` seam error across tile borders.

**Acceptance Scenarios**:

1. **Given** a WDL-backed tile crossed by a narrow `WL*` river whose coarse WDL height sits above `surfaceZ`, **When** `GuidedTerrainFusionService.Fuse` runs, **Then** vertices inside the `WL*` footprint are carved smoothly below `surfaceZ` into the canonical `±2.667 yd` bed band (deeper in the channel center, tapering cleanly to `surfaceZ` at the shore) while dry vertices outside the `WL*` footprint preserve strict WDL adherence (`MAE < 1 yd`).
2. **Given** a WDL-less tile covered by a `WL*` lake/river and an adjacent `MinimapOnly` neighbor, **When** `Fuse` runs, **Then** the submerged bed sits smoothly in the canonical `[surfaceZ - 3.8, surfaceZ - 0.5]` channel band, the dry shoreline bank rises smoothly into `[surfaceZ, surfaceZ + 2.667]`, and shared tile borders remain watertight (`maxSeamErr <= 1e-4 yd`).

---

### Edge Cases

- What happens when fewer eligible tiles exist than the requested `144` quota for a bucket (e.g., small test corpus)? The curator scales cluster count `K = min(requestedK, availableCount)` gracefully without crashing or emitting duplicates.
- What happens when a tile has `heightRange < 1.0f` because it is a flat ocean/seabed vs a compressed-rich `3.33×`-scaled terrain tile? Ocean/flat tiles have very few distinct height levels (`< 128`) and/or flat gradient energy, so they stay rejected as `"flat"`, whereas genuinely sculpted compressed tiles (`range >= 0.35 yd`, `distinctLevels >= 128`, non-trivial normalized gradient std) are rescued and tagged `is_compressed_rich`.
- What happens when a `WL*` river crosses a tile boundary between two reconstructed tiles or next to a `RealAdt`? Post-carve border and corner synchronization preserves `RealAdt` dominance and exact `0.00000 yd` continuity across reconstructed seams.
- What happens when a `coreset-manifest.json` contains a tile path that was moved or deleted? Python manifest loader fails clearly with the exact missing path rather than silently dropping tiles.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: `TileCurationEvaluator` MUST compute `DistinctHeightLevels` on `Height257`, reject step-cliff poison tiles (`heightRange >= 1.0f` and `distinctHeightLevels < 64`) with reason `"step_cliff"`, and rescue compressed-rich scaled tiles (`0.35f <= heightRange < MinHeightRange` with `distinctHeightLevels >= 128` and non-degenerate normalized slope richness) from `"flat"` rejection with `IsCompressedRich = true`.
- **FR-002**: `WowViewer.Tool.MinimapLab` MUST provide a `curate-coreset` CLI command accepting repeatable `--root <dir>`, `--out <manifest.json>`, `--brush-clusters` (default `144`), `--object-quota` (default `144`), `--biome-quota` (default `144`), `--val-fraction` (default `0.12`), `--block-size` (default `4`), and `--seed` (default `42`).
- **FR-003**: `curate-coreset` MUST deduplicate identical `(map, tile_x, tile_y)` tiles across roots (retaining cross-build variants only when terrain or minimap differs significantly), assign D4-invariant terrain brush descriptors and `paste_group_id`s, run deterministic k-means++ medoid selection for terrain archetypes, and report explained variance $R^2$ and tight-Paste cluster counts.
- **FR-004**: `curate-coreset` MUST partition selected tiles into disjoint `train` and `val` sets using connected components of `(spatial_block_id, paste_group_id)` so no spatial block or Paste group ever spans train and validation.
- **FR-005**: Python MinimapLab trainers (`minimap_lab_stage1_train.py`, `minimap_lab_stage3c_train.py`, and shared `minimap_lab/dataset.py`) MUST support `--manifest <coreset-manifest.json>` and MUST use spatial-block grouping (`4×4` tile blocks per map) as the default `split_tiles` strategy whenever `--manifest` is omitted.
- **FR-006**: `GuidedTerrainFusionService` MUST apply signed-distance canonical `5.333 yd` (`16/3 yd`, `±2.667 yd` half-band) `WL*` waterway channel carving via a dedicated `GuidedWaterwayPriorService` on both WDL-less and WDL-backed reconstructed tiles, without altering `RealAdt`, verbatim `DonorAdt` interior vertices, or dry WDL terrain outside the `WL*` footprint.
- **FR-007**: All modified and newly created C# source files MUST remain strictly under ~2,000 lines, and frozen readers/writers/viewer files MUST remain untouched.

### Key Entities

- **CoreSetManifest (`coreset-manifest.json`)**: Versioned JSON manifest holding curation statistics, 144-brush cluster diagnostics (explained variance $R^2$, tight-Paste count), and leak-free `train` / `val` arrays of `CoreSetTileEntry` records.
- **CoreSetTileEntry**: References an existing factor-pack tile directory (zero-copy) with `map`, `tile_x`, `tile_y`, selection `role` (`terrain_medoid`, `object_rich`, `biome_edge`), `brush_cluster_id`, `paste_group_id`, `spatial_block_id`, `distinct_height_levels`, `is_compressed_rich`, `object_fraction`, and `height_range`.
- **Canonical Waterway Channel Profile**: Distance-graded bed/bank elevation prior anchored to `WL*` `surfaceZ` with canonical `16/3 = 5.3333 yd` vertical band (`±2.667 yd` around `surfaceZ`).

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Running `curate-coreset` on the 5,624 exported multi-era tiles produces a compact ~400–450 tile manifest (`<= 500` tiles) in under 30 seconds on CPU with `0` spatial-block or paste-group overlaps between `train` and `val`.
- **SC-002**: Automated unit tests verify step-cliff poison rejection (2-level and 16-level step cliffs rejected), compressed-rich `±2.778 yd` rescue (256-level smooth 0.8-yd hill accepted and tagged), and zero train/val spatial-block leakage across both C# and Python suites.
- **SC-003**: Automated unit tests verify `WL*` waterway carving on a WDL-backed river tile carves submerged vertices strictly below `surfaceZ` (smooth bank-to-center profile) while keeping dry WDL error `< 1.0 yd` and cross-tile seam error `<= 1e-4 yd`.
- **SC-004**: Full C# `WowViewer.Tool.MinimapLab.Tests` passes (`Debug` + `Release`, 0 errors) and full Python `pytest tests/minimap_lab` + `ruff check` passes with zero regressions.

## Assumptions

- Existing C# factor packs (`curated-301`, `curated-335`, `curated-053`) remain the source of truth on disk; `curate-coreset` references them by path in `coreset-manifest.json` rather than duplicating gigabytes of PNG/NPY files.
- All data curation, clustering, and terrain fusion live in C# (`WowViewer.Tool.MinimapLab`); Python under `wow-viewer/data-harvester/` is strictly ML loading/training/inference.
- Operator owns running `curate-coreset` on the real multi-era packs, GPU training, and live viewer inspection.


## Empirical Verification & Amendment (2026-12-24)

Measured directly against real corpus data on disk (never assumed from speculation):

1. **Real `WL*` vs Real `original_development` `MCVT` (`107` overlapping tiles, `n = 2,314,353` pixels):**
   - **57.2%** of pixels inside `WL*` footprints have real ADT terrain **above** `WL*` `surfaceZ` (`p25 = -10.72 yd`, `med = +4.23 yd`, `p75 = +64.38 yd`, `p90 = +262.25 yd`; e.g., `00_01` has `wlZ = 13.87` sitting `55–75 yd` underground beneath a dry hill; `17_51` has `wlZ = 92.85` extending beneath a `+98 yd` mountain).
   - Among submerged pixels (`h < wlZ`, `n = 982,721`), median depth is **`-15.13 yd`** (`p25 = -74.29`, `p75 = -8.14`, `p90 = -0.51`); only **19.2%** fall in `[-5.333, 0]` and only **12.1%** of all `WL*` pixels fall in `[-2.778, +2.778]`.
   - **Cross-check on real client `MCLQ`/`MH2O` (`curated-053`, `n = 229` water tiles; `curated-301`, `n = 223` water tiles):** median submerged depth below shoreline is **`9.54 yd` (0.5.3, IQR `3.86–26.46 yd`)** and **`10.56 yd` (3.0.1, IQR `4.14–39.29 yd`)**, with p80 dry shoreline edge `+4.24` / `+4.73 yd`.
   - **Binding engineering amendment to FR-006:** There is **no** universal fixed `5.333 yd` water band on real Blizzard water bodies, and blind downward carving on WDL-backed `WL*` footprints would crater the 57.2% of `WL*` pixels buried underneath dry hills. Therefore, on WDL-backed tiles (`hasWdl == true`), `GuidedWaterwayPriorService.ApplyPostSolveWaterwayCarving` MUST strictly gate carving to near-waterline terrain (`curZ < surfZ + 2.667 yd`) with a SmoothStep taper to `0.0` at `surfZ + 2.667 yd`, leaving every dry hill above a buried `WL*` plane 100% untouched. On WDL-less tiles, `WL*` remains a valid world-Z anchor (`surfaceZ - 2.67..3.6 yd` shallow-channel default).
2. **Real step-cliff poison & compressed-rich counts across `5,888` exported factor tiles on disk:**
   - **Step-cliff poison tiles (`range >= 1.0 yd`, `< 64` distinct quantized heights): 110 confirmed live on disk** — `curated-053`: **11** (`DeadminesInstance/32_33` 406.8 yd / 3 levels), `curated-301`: **41** (`Northrend/17_14` 687.2 yd / 13 levels; `Expansion01/12_27..30` 4.85 yd / 3 levels), `curated-335`: **42** (`Kalimdor/47_20` 518.8 yd / **2 levels**), `dev-real-factors`: **16** (`development/16_34` 712.4 yd / 4 levels).
   - **Compressed-rich (`0.35..6.0 yd` range, `>= 128` distinct levels): `0` present** in already-curated packs (`curated-053`/`301`/`335`/`dev-real-factors` already filtered `< 1.0 yd` at export time, and none exist in `1.0..6.0 yd`). The compressed-rich rescue in `TileCurationEvaluator` remains as a clean safeguard for future uncurated raw exports, without claiming any rescued count in existing packs.
