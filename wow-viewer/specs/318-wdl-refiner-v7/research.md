# Research — Spec 318 WDL-to-ADT Height Refiner

## R1 — Depth prior is optional; no regeneration

**Decision**: The depth-map prior is an optional input channel. The corpus attaches it only when the operator recovers the ComfyUI output copies; otherwise the sample records `depth_prior: absent` and the model trains on WDL + minimap + normal + masks.

**Rationale**: The operator explicitly does not consent to regenerating depth maps. The depth cache under `output/tmp/v317-real/height-fixed/depth-cache/` is missing; the operator will look in the ComfyUI output folder. Blocking the whole model on a missing optional prior is unnecessary — the v7 model worked without depth.

**Alternatives considered**: (a) regenerate depth — rejected, no consent; (b) block the spec until depth is found — rejected, wastes the lane; (c) optional prior — chosen.

## R2 — Native resolution, not 512×512 upscaled targets

**Decision**: Train at 257×257 (or 145×145 native ADT vertices) and output a 257×257 height field.

**Rationale**: The original v7 commit says its 512×512 upscaled heightmap images caused spiky, over-amplified output. The v8 planning doc's "V7 Lessons Learned" recommends native-resolution training to avoid upsampling artifacts.

**Alternatives considered**: 512×512 (v7) — rejected, known spikes; 257×257 — chosen, matches the heightio contract and the C# writer.

## R3 — Clean targets from the donor archive

**Decision**: Use `height_257` from the Spec 316 donor archive as the training target, with `normal_xyz`, `minimap_rgb`, `wdl_outer_17`, `wdl_inner_16`, `alpha_256`, `mcly_texture_ids`, `mddf`/`modf`, `mccv_rgb` and `liquid_*` as inputs/auxiliary signals.

**Rationale**: The operator wants clean data signals. The donor archive has canonical float32 257×257 height fields with source identity and digests; the v7 dataset used dirty upscaled 16-bit PNGs.

**Alternatives considered**: reuse the v7 dataset — rejected, dirty; donor archive — chosen.

## R4 — v7 lineage, not v8

**Decision**: Start from the v7 11-channel U-Net architecture; change input channels, resolution and loss. Do not implement the v8 universal translator.

**Rationale**: The operator's note on the v8 doc is "not v8, v7 only!". The v8 doc is useful as a lessons-learned reference only.

**Alternatives considered**: v8 multi-task translator — rejected by operator; v7 successor — chosen.

## R5 — Residual on the WDL fan, anchors preserved

**Decision**: The model predicts a residual on the WDL-refined fan (`refine_heightmap`), and the output restores the 545 WDL anchors exactly.

**Rationale**: Spec 314's deterministic refiner already preserves anchors; a residual is a smaller learning target and keeps the output consistent with the WDL lattice. The operator wants the WDL refined to the ADT mesh, not replaced.

**Alternatives considered**: absolute height prediction — rejected, larger target and anchor drift; residual — chosen.

## R6 — `original_development` real terrain + WDL anchors are the evaluation reference; the Museum is not a source

**Decision**: The evaluation reference is the 271 real-terrain `original_development` tiles and the WDL anchors (MAE, roughness, seam, detail agreement). The rebuilt terrain is the model's predicted height field. The Museum and `335-dev` are **not** sources or references (source-policy correction 2026-12-16).

**Rationale**: The operator rejected A5b because it "threw out all the data we generated in favor of the museum's terrain entirely"; the development map does not exist in any game build, `335-dev` is a converted-to-LK copy of `original_development`, and the Museum is a fan-made 2021 recreation.

**Alternatives considered**: Museum base + residual (A5/A5b) — rejected by operator; model output as terrain — chosen.

## R7 — Donor tiles and textures

**Decision**: The rebuild applies the donor height and the donor MCLY/MCAL/MTEX to the donor chunks where the plan says donor. Missing textures are recorded with a named reason.

**Rationale**: The operator reported "texturing is missing entirely, no donor tiles appear where we expect donor tiles". The blank-base tiles only have the ocean texture.

**Alternatives considered**: keep the A5/A5b no-donor path — rejected; donor height + textures — chosen.

## R8 — Future batch contact-sheet depth lane (operator-owned, not now)

**Decision**: Record the operator's batching idea as a future lane: pack 4–8 of the 256×256 minimaps into a single contact sheet, run DepthAnything once per sheet, then split the depth output back into per-tile priors. This is **not** part of this plan and will not be executed without explicit operator approval.

**Rationale**: The operator said: "we are not going to run that again unless you batch a ton of them into a single contact sheet at a time, since they are only 256x256 tiles, you can probably fit 4-8 and depthanything will be happy to obligue, instead of 1 tile at a time for eternity."

**Alternatives considered**: one GPU run per tile — rejected by operator; batch contact sheet — recorded for a future lane.

## R9 — Spike gate

**Decision**: The model output must satisfy a Laplacian bound (no isolated spikes above the agreed threshold) and preserve the WDL anchors exactly.

**Rationale**: The current height field `0_2` has a mean Laplacian of 4.67 yd and max 122.9 yd, with isolated spikes at high-contrast minimap features. The operator called these "pointy bits that didn't conform to reality".

**Alternatives considered**: post-hoc filtering (A5b) — rejected, discards the generated data; train-time Laplacian gate — chosen.
