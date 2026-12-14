# Glossary — Spec 317 development map rebuild

**Date:** 2026-12-14. One authority for the terms used by Spec 317, its plan, contracts and tasks.
Terms already defined by Spec 315 keep their 315 meaning and are cross-referenced, not redefined.

## Terrain and formats

- **Tile** — one 533.33 × 533.33 yd map cell, addressed `(tile_x, tile_y)` in `0..63`. One ADT file.
- **Chunk (MCNK)** — one of 256 sub-blocks per tile, 16×16 cells. The engine's streaming granularity.
- **Cell** — one 33.33 yd terrain quad; a chunk holds 8×8 cells.
- **Height lattice (`height_257`)** — the 257×257 float32 absolute-Z grid for one tile, in yards, cell
  size `533.3333 / 256`. The interchange format between the Python estimator and the C# writer.
- **WDL anchors** — the 545 WDL samples per tile: 289 outer (17×17) + 256 inner (16×16). Hard
  constraints; `restore_anchors` makes their error exactly 0.
- **MCCV** — per-vertex colour (145 vertices per chunk) used as a lighting/shadow multiplier.
- **MCLY / MCAL / MTEX** — texture layer definitions, alpha maps, and the texture-name table.
- **MCNR** — per-vertex normals; recomputed from the written heights.

## Estimation

- **Minimap tile** — the 256×256 authored overhead image for one tile (`development_<x>_<y>.png`).
- **Depth map** — the normalized relative-depth `IMAGE` returned by ComfyUI's
  `DepthAnythingV2Preprocessor`. Not yards; not absolute.
- **Calibration** — the per-tile affine fit `z = a·d + b` mapping depth to yards against the 545 WDL
  anchors. `kind: anchors` when fitted, `kind: profile` when the anchors are flat.
- **Prior lattice** — the 257×257 field produced by `refine_heightmap` from the WDL anchors.
- **Donor residual** — the vertically-centred difference between a curated donor tile and the target
  prior (`donor_residual`), added by `compose_transfer`. Optional; provenance `donor`.
- **Object mask** — the SAM 3.1 soft mask of pixels that are objects obscuring the ground, not terrain.
- **Object instance** — one segmented object: `bbox`, `area_px`, `confidence`, `label`. The first-pass
  detector output.

## Chunks, patches and writing

- **Chunk coverage** — the output invariant: every one of the 256 chunks in every rebuilt tile is
  written. `missing_chunks == 0`. (ADR 317 D12)
- **Chunk assignment** — one row per chunk naming its source: `donor`, `estimate`, `prior` or
  `preserved`. The unit of output. (ADR 317 D13)
- **Donor patch** — a ≥4×4-chunk region of a donor whose MCAL/MCLY mask imagery and `detail_class`
  agree with the target. It **authorises** donor chunks; it is never pasted as a block. (ADR 317 D13)
- **Detail class** — per-chunk `0..3` (flat/void, low, medium, high) derived from MCAL/MCLY mask
  imagery, the albedo minimap and MPRR. (ADR 317 D14, research R15)
- **Per-chunk paste** — writing one chunk at a time from its assigned source, with a per-chunk D4
  transform and Z fit. Replaces the rejected 3×3 block paste.
- **Perimeter blend** — blending the last 8 cells of each chunk edge toward the neighbouring chunk's
  edge. Anchor exactness holds outside this band. (ADR 317 F4 option B)
- **Preserved tile** — a base tile with terrain span ≥ 1 yd, copied byte-for-byte.
- **Rebuilt tile** — a tile with no base ADT or a base with span < 1 yd, written from the height field
  with full chunk coverage.

## Models and prompting

- **VLM** — the operator's local vision-language model at `http://localhost:8090/v1`
  (`qwen4-35b-a3b-deckard-q4-k-m`), used for terrain description, object concept prompts, detail
  classification and the visual gate.
- **Two-stage prompting** — (1) a meta-prompt asks the VLM for the optimal system prompt for the task;
  (2) that system prompt plus the image produces the structured answer. The system prompt is cached and
  hashed. (ADR 317 D15)
- **Concept prompt** — a short text phrase ("building", "tree", "rock", "doodad") produced by the VLM
  and fed to SAM 3.1's text encoder.
- **SAM path** — which segmentation path ran: `sam3-text` (Python SAM 3.1 text encoder),
  `comfyui-fallback` (`SAMDetectorCombined` with a point hint), or `unavailable`.
- **Visual gate** — `inspect adt render` hillshade vs the minimap: numeric SSIM/gradient correlation
  plus a VLM `visual_qa` verdict. (ADR 317 F8)

## Curation and provenance

- **Curation gate** — one of the v50/v60 checks (height/normal mismatch, non-finite, has-flag
  truthfulness, bucket). A rejection always carries a named reason.
- **Difficulty bucket / relief class** — recorded classifications from `v25` and `spec103`; not
  rejections by themselves.
- **Provenance** — `depth` (minimap estimate), `prior` (WDL lattice), `donor:<build>/<map>/<x>_<y>`
  (curated donor residual), `base` (preserved). Never conflate a generated surface with a verified
  historical original.
- **Model identity** — `model_key` + `family` + `checkpoint_sha256` + (`workflow_sha256`, `node_class`
  for ComfyUI) + fine-tune fields when applicable.

## Gates

- **SC-001** — 0 isolated regions; every written region ≥4×4 chunks.
- **SC-002** — 100% of output tiles carry MCCV; 0 gray tiles.
- **SC-003** — height MAE ≤ 8 yd on tiles with a real ADT (see ADR 317 F1 for the honesty caveat).
- **SC-004** — 100% of rejected donors carry a named reason; 0 silent drops.
- **SC-005** — two runs produce byte-identical outputs (writer half; see ADR 317 D7).
- **SC-006** — operator visual acceptance in the viewer.

## Cross-references

- **CellMatch, D4 transform, Z scale/offset, shape key, BrushInstance, terrain-art prefab** — defined in
  [`adr-315-brush-matching-2026-12-12.md`](adr-315-brush-matching-2026-12-12.md) §Glossary.
- **Donor archive, revision, signal kind, coverage state** — defined in
  [`../specs/316-multi-era-donor-harvest/data-model.md`](../specs/316-multi-era-donor-harvest/data-model.md).
