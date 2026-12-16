# Feature Specification: WDL-to-ADT Height Refiner (v7 successor)

**Feature Branch**: `318-wdl-refiner-v7`

**Created**: 2026-12-15

**Status**: Draft

**Input**: User description: "Build a new version of the v7 WDL refiner model using clean data signals and the existing depth map data as a prior; break the development terrain reconstruction issue into smaller pieces."

## Context

The original v7 height regressor (February 2026, `gillijimproject_refactor/docs/V7_HEIGHT_REGRESSOR.md`) was an 11-channel U-Net trained on 0.5.3 minimap/normal/WDL/water/object inputs to predict a 512×512 heightmap. It worked as a proof of concept but was trained on dirty, upscaled heightmap images and produced spiky, over-amplified heights. The v8 planning document was rejected by the operator ("not v8, v7 only!").

The current Spec 317 development rebuild has the opposite problem: the A5b Museum-anchored residual filter was so strong that the output is essentially the Museum terrain (rebuilt MAE 0.55 yd, roughness ratio 1.15), the generated height data is discarded, the donor tiles are not used, and the rebuilt tiles have no textures (only the blank base's ocean texture). The operator wants the generated data used as higher-resolution terrain, with the pointy bits fixed at the source, the donor tiles present, and the textures present.

This spec breaks the problem into independent pieces: (1) a clean paired corpus, (2) a new WDL→ADT refiner model trained on clean signals plus the depth-map prior, (3) inference and integration into the rebuild, (4) donor tiles and textures, and (5) evaluation gates.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Clean paired training corpus from the donor archive (Priority: P1)

As a terrain model operator, I can build a paired training corpus from the Spec 316 donor archive and the existing depth-map prior, so the new model trains on clean 257×257 height fields instead of the dirty upscaled heightmap images the v7 model used.

**Why this priority**: The v7 model's spiky output came from dirty, upscaled targets. A clean paired corpus is the prerequisite for any model that learns the WDL→ADT mapping.

**Independent Test**: Build the corpus for a bounded set of tiles and verify every sample has the WDL lattice, minimap, normal map, depth prior, masks, and a finite 257×257 target height field, with a recorded source identity and digest.

**Acceptance Scenarios**:

1. **Given** a donor-archive tile with `height_257`, `normal_xyz`, `minimap_rgb`, `wdl_outer_17`, `wdl_inner_16`, `alpha_256`, `mcly_texture_ids`, `mddf`/`modf`, `mccv_rgb` and `liquid_*`, **When** the corpus builder runs, **Then** it writes one sample with all required signals and a recorded source identity.
2. **Given** a tile with a depth-map prior in the depth cache, **When** the corpus builder runs, **Then** the depth prior is attached to the sample as an input channel.
3. **Given** a tile missing a required signal, **When** the corpus builder runs, **Then** the sample is rejected with a named reason and never silently dropped.

---

### User Story 2 - WDL→ADT refiner model at native resolution (Priority: P1)

As a terrain model operator, I can train a model that takes the WDL lattice, the minimap, the normal map, the depth-map prior and the object/water masks, and predicts the 257×257 ADT height field (or a residual on the WDL fan), at native resolution, so the output is higher-resolution terrain without the v7 spikes.

**Why this priority**: This is the core of the operator's request: a model between the WDL and the ADT mesh we expect, refining the WDL to the appropriate ADT meshes.

**Independent Test**: Train on the clean corpus and evaluate on held-out tiles; the predicted height field is finite, its roughness is bounded relative to the target, and its MAE against the target is below the agreed threshold.

**Acceptance Scenarios**:

1. **Given** a clean training sample, **When** the model trains, **Then** the loss decreases and the validation loss is recorded per epoch.
2. **Given** a held-out tile, **When** the model predicts, **Then** the output is a finite 257×257 height field in world yards with the WDL anchors preserved.
3. **Given** a predicted height field, **When** the roughness and gradient are measured, **Then** the pointy-bit amplification is bounded (no isolated spikes above the agreed Laplacian threshold).

---

### User Story 3 - Inference and integration into the development rebuild (Priority: P2)

As a terrain tool operator, I can run the trained model on the development map tiles, write the 257×257 height field, and feed it into the existing rebuild writer, so the generated height field is the terrain (not the Museum as the base).

**Why this priority**: The operator rejected the A5b output because it replaced the generated data with the Museum. The model's output must be the terrain.

**Independent Test**: Run inference on a bounded tile set, write the height fields, run the rebuild, and confirm the output terrain matches the predicted height field (not the Museum) and passes `adt validate`.

**Acceptance Scenarios**:

1. **Given** a development tile and the trained model, **When** inference runs, **Then** a 257×257 height field is written with a recorded model identity and digest.
2. **Given** the predicted height field, **When** the rebuild runs, **Then** the output terrain is the predicted field (not the Museum base) and all 256 chunks are written.
3. **Given** a tile with no model prediction, **When** the rebuild runs, **Then** the tile is preserved or rejected with a named reason, never silently replaced by the Museum.

---

### User Story 4 - Donor tiles and textures restored (Priority: P2)

As a terrain tool operator, I can see the donor tiles appear where the plan says donor, and the donor textures (MCLY/MCAL/MTEX) applied to the donor chunks, so the rebuilt tiles are textured and the donor data is used.

**Why this priority**: The operator reported "texturing is missing entirely, no donor tiles appear where we expect donor tiles". The A5/A5b path removed the donor paste and the rebuilt tiles kept the blank base's ocean texture.

**Independent Test**: Run the rebuild on a bounded tile set with donor assignments; confirm the donor chunks carry the donor height and the donor MCLY/MCAL/MTEX, and the output tile has more than the blank base's single ocean texture.

**Acceptance Scenarios**:

1. **Given** a tile with donor assignments, **When** the rebuild runs, **Then** the donor chunks appear at the planned positions with the donor height and the donor textures.
2. **Given** a rebuilt tile, **When** the output is inspected, **Then** the MTEX/MCLY/MCAL reflect the donor layers, not only the blank base's ocean texture.
3. **Given** a donor chunk with a missing texture, **When** the rebuild runs, **Then** the missing texture is recorded with a named reason and not fabricated.

---

### User Story 5 - Evaluation gates (Priority: P3)

As a terrain tool operator, I can measure the predicted height field against the Museum and the WDL anchors, and run the roughness, seam, detail-agreement and visual gates, so the output is judged on the same terms as the previous attempts.

**Why this priority**: The previous attempts passed structural validation but were visually wrong. The gates must measure the terrain quality, not just structural validity.

**Independent Test**: Run the evaluation on a bounded tile set and confirm the report contains the MAE, roughness ratio, seam, detail agreement, anchor error and visual gate results.

**Acceptance Scenarios**:

1. **Given** a predicted height field and the Museum reference, **When** the evaluation runs, **Then** the report contains the height MAE, roughness ratio, seam mean, detail agreement and anchor max error.
2. **Given** a predicted height field, **When** the visual gate runs, **Then** the SSIM/gradient correlation and the VLM verdict are recorded.

---

### Edge Cases

- A tile with no depth-map prior: the model must fall back to the WDL + minimap + normal inputs and record the missing prior.
- A tile with no Museum reference: the evaluation must record the gap and not fabricate a comparison.
- A tile with a flat WDL (ocean/void): the model must produce a flat tile, not a fabricated hill.
- A donor chunk whose texture is missing: record the missing texture, do not fabricate.
- A tile whose WDL anchors disagree with the Museum: the model must preserve the WDL anchors and the evaluation must record the divergence.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The system MUST build a paired training corpus from the donor archive with the clean signals (`height_257`, `normal_xyz`, `minimap_rgb`, `wdl_outer_17`, `wdl_inner_16`, `alpha_256`, `mcly_texture_ids`, `mddf`/`modf`, `mccv_rgb`, `liquid_*`) and the depth-map prior.
- **FR-002**: The system MUST train a WDL→ADT refiner model at native resolution (257×257 or 145×145) that predicts the height field (or a residual on the WDL fan) from the WDL lattice, minimap, normal map, depth prior and masks.
- **FR-003**: The model MUST preserve the WDL anchors and MUST NOT produce isolated spikes above the agreed Laplacian threshold.
- **FR-004**: The system MUST run inference on the development map tiles and write the 257×257 height field with a recorded model identity and digest.
- **FR-005**: The rebuild MUST use the predicted height field as the terrain, not the Museum as the base.
- **FR-006**: The rebuild MUST apply the donor height and the donor textures (MCLY/MCAL/MTEX) to the donor chunks where the plan says donor.
- **FR-007**: The system MUST record every missing signal, missing texture and rejected tile with a named reason; no silent drops.
- **FR-008**: The system MUST evaluate the predicted height field against the Museum and the WDL anchors (MAE, roughness ratio, seam, detail agreement, anchor error) and run the visual gate.
- **FR-009**: The system MUST keep the training, GPU jobs and real-client proof operator-owned; the agent prepares the exact commands and does not run training.

### Key Entities *(include if feature involves data)*

- **Training sample**: One tile's clean inputs (WDL lattice, minimap, normal map, depth prior, masks) and the 257×257 target height field, with a source identity and digest.
- **WDL lattice**: The 17×17 outer and 16×16 inner WDL samples for a tile.
- **Depth prior**: The DepthAnything depth map for a tile, calibrated to yards.
- **Height field**: The 257×257 float32 terrain height in world yards.
- **Donor patch**: A ≥4×4-chunk region assigned to a donor tile, with the donor height and textures.
- **Texture layer**: The donor MCLY/MCAL/MTEX data for a chunk.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: The paired corpus contains at least 1,000 tiles with all required signals and a recorded source identity; every rejected tile has a named reason.
- **SC-002**: On held-out tiles, the predicted height field has a height MAE against the Museum below 8 yd (the Spec 317 SC-003 threshold) and a roughness ratio below 2.0 (the Museum is 1.0).
- **SC-003**: The predicted height field has no isolated spikes above the agreed Laplacian threshold and preserves the WDL anchors exactly.
- **SC-004**: The rebuilt output uses the predicted height field as the terrain (not the Museum base), passes `adt validate` on every tile, and is deterministic across two runs.
- **SC-005**: The rebuilt output contains the donor tiles at the planned positions and the donor textures (more than the blank base's single ocean texture) on the donor chunks.
- **SC-006**: The evaluation report contains the MAE, roughness ratio, seam, detail agreement, anchor error and visual gate results for the bounded tile set.

## Assumptions

- The Spec 316 donor archive (`output/zarr/donor-archive`) has the clean signals for the training corpus.
- The existing depth-map prior (the DepthAnything depth cache) is available for the development tiles.
- The v7 model architecture (11-channel U-Net) is the starting point; the new model may change the input channels, resolution and loss.
- Training, GPU jobs and real-client proof are operator-owned; the agent prepares the exact commands and does not run training.
- The evaluation reference is the 271 real-terrain `original_development` tiles and the WDL anchors; the Museum and `335-dev` are **not** sources (source-policy correction 2026-12-16).
- The donor archive's 0.5.3 revision is the paired supervision (minimap + height); the 3.0.1 revisions are a donor-residual source; the development map's minimaps + WDL (`original_development/World/Textures/Minimap` + `original_development/World/Maps/development/development.wdl`) are the inference input.

## Amendment A1 — Deterministic inversion failed the roughness gate; learned residual refiner scope (2026-12-16)

**Measured failure.** The deterministic photometric inversion (albedo-divided minimap + real
lighting provenance from `inspect adt lighting-match` + WDL-fan attraction + exact WDL anchors)
was run on 8 development tiles with authored MCCV. On the 6 real-terrain tiles the mean height
MAE vs Museum was **1.24 yd** (gate < 2 yd, pass) but the mean Laplacian was **2.57** vs the
Museum's **0.20** (gate < 1.5, **fail**). The height is close in absolute terms because the WDL
fan is the initial condition, but the inversion adds high-frequency roughness. Receipt:
`evidence/deterministic-bounded-2026-12-16.md`.

**Refiner scope (Phase C).** The learned model is a **bounded residual refiner** on the
deterministic/WDL baseline, not a from-scratch height predictor:

- **Inputs**: the clean light variant (albedo-divided hillshade, `divide_albedo(minimap, mccv)`),
  the per-tile lighting parameters (azimuth/elevation from `inspect adt lighting-match`), the WDL
  lattice (`wdl_outer_17`, `wdl_inner_16`), and the existing optional depth prior.
- **Output**: a bounded residual on the WDL fan / deterministic height, with the 545 WDL anchors
  restored exactly and the Laplacian spike gate applied.
- **Corpus**: the `v318` corpus builder stores `clean_light_variant` and the lighting parameters
  per sample (new manifest columns).
- **Training**: operator-owned GPU run; the agent prepares the exact command and does not run it.

The deterministic inversion remains the initial condition and the fallback for tiles where the
refiner is not applied. No depth maps are regenerated.
