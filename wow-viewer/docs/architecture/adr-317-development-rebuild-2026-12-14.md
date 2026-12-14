# ADR 317 — Development map rebuild: estimator, contiguity, and the honesty of the gates

**Status:** Proposed (2026-12-14). **Owner:** Spec 317. **Supersedes:** nothing.
**Related:** [`adr-315-brush-matching-2026-12-12.md`](adr-315-brush-matching-2026-12-12.md),
[`glossary-317-development-rebuild-2026-12-14.md`](glossary-317-development-rebuild-2026-12-14.md),
Spec 314 (WDL refiner), Spec 316 (donor archive), Spec 311 (donor corpus).

## Context

Five reconstruction attempts were rejected by the operator between 2026-12-13 and 2026-12-14
(`brush-fill --same-tile`, `brush-apply --from-datastore`, LK whole-tile copy, preserve+0.5.3+Z-fit,
preserve+3.0.1+Z-fit). Every one passed `adt validate`; none was visually acceptable. The operator's
target is a **converter**: minimap (and WDL) in, complete ADT out, with the WDL as a geometric prior,
donor detail as a residual, and smoothing that keeps the mesh consistent with the WDL lattice.

Spec 317 was authored from that statement, planned, and tasked. This ADR records the decisions that
survive scrutiny and the questions that do not yet have an answer. It exists because the plan's gates
are structural and the operator's rejection was visual — that gap is the main risk.

## Decisions

### D1 — The minimap is the observation; the WDL is a prior, not an observation

The depth estimator reads only the minimap. The WDL supplies the 545 anchors used for calibration and
the prior lattice. The real ADT height is never an input (it is the evaluation target). **Consequence:**
if the development minimaps are themselves synthesized from the real ADT, the MAE gate is circular and
must be replaced (see Fork F1).

### D2 — DepthAnything-v2 runs in the operator's ComfyUI, and calibration is mandatory

Verified 2026-12-14: `DepthAnythingV2Preprocessor` (`vitg/vitl/vitb/vits`, default `vitl`,
`resolution` 512) on `localhost:8199`. The node returns a **relative** depth image, so the per-tile
affine fit `z = a·d + b` against the 545 WDL anchors is not optional. **Consequence:** a tile whose
anchors are flat cannot be calibrated from its own data and falls back to a per-build profile; that
tile's height is a guess and must be labelled as one.

### D3 — Prior fusion reuses Spec 314 math, in a fixed order

`refine_heightmap` → optional `donor_residual` + `compose_transfer` → `restore_anchors`. The anchor
restore is exact (max error 0). **Consequence:** the output is always WDL-consistent at 545 points per
tile, and nowhere else guaranteed.

### D4 — Contiguity is enforced by the planner, not by the writer

A region is 4-connected, and a region smaller than 4×4 chunks is merged or dropped. The writer writes
the whole region and feathers only the outer ring. **Consequence:** the writer cannot create an
isolated patch, but the planner can still create a 4×4 island surrounded by empty chunks — see Fork F3.

### D5 — Real terrain is preserved byte-for-byte at tile granularity

A base tile with terrain span ≥ 1 yd is copied, not rewritten. **Consequence:** "byte-for-byte" is a
tile-level invariant. A partially written tile rebuilds its container (MCIN/MHDR offsets, MCNK size
fields), so its non-written *chunks* are payload-identical but not file-identical. The manifest must
say which invariant applies (see Fork F6).

### D6 — SAM 3.1 masks objects out of the depth fit and yields a detector

`SAMLoader` (`sam3.1_multiplex_fp16.safetensors`) + `SAMDetectorCombined` on the same ComfyUI. Masked
pixels are excluded from the fit and inpainted. **Consequence:** `SAMDetectorCombined` needs a
detector or a detection hint; SAM alone does not propose objects (see Fork F5).

### D7 — Determinism is gated on cached artifacts, not on re-inference

ComfyUI inference is not guaranteed bit-identical across runs (GPU kernels, model caching, node
versions). The depth output is therefore cached per tile and hashed; the two-run determinism gate
compares the writer's output from the cached height fields. **Consequence:** FR-009 is proven for the
deterministic half of the pipeline; the estimator's reproducibility is a separate, weaker claim
(same checkpoint + same workflow + same input → same cached artifact, verified once).

### D8 — The rejected verbs are not extended

`development-whole-tile-reconstruct` and `development-swath-reconstruct` stay as failure evidence. The
new writer is a separate file. **Consequence:** no copy/paste semantics leak into the converter.

## Open forks (need operator decision)

### F1 — Are the development minimaps authored or synthesized?

If they are the client's authored BLPs, the MAE gate is honest. If they were synthesized from the real
ADT (`v316/minimaps.synthesize_minimap`), then for the 976 real tiles the "observation" is derived from
the answer, and MAE ≤ 8 yd proves nothing. **This gates the entire evaluation design.**

### F2 — Depth model vs analytic shape-from-shading

A minimap is a **lit hillshade**, not a photograph. DepthAnything was trained on photographs and will
read baked lighting as geometry. The repo already has the analytic alternative:
`v60/minimap_lighting_solver.solve_minimap_lighting` (known light direction → normals),
`v60/minimap_shadow_stripper` (albedo removal), and `v60/wdl_normal_refiner.solve_native_height`
(normals → height with anchors). Options:

- **A.** DepthAnything only (current plan).
- **B.** Shape-from-shading only (analytic, deterministic, no GPU).
- **C.** Both, fused: analytic normals as the primary, DepthAnything as a low-frequency prior.
- **D.** DepthAnything first, analytic as the fallback when the depth map's gradient disagrees with
  the minimap's luminance gradient.

### F3 — Is "≥4×4 chunks" the right contiguity invariant?

A 4×4 region surrounded by empty chunks is still a patch. The stronger invariant is: the union of
written chunks in a tile is connected **and** touches either the tile edge or another written region.
Options: keep 4×4; replace with connected-and-not-isolated; require the written set to cover the whole
tile unless the tile has real terrain.

### F4 — Does the rebuilt tile have to match its preserved neighbour along the full 257-edge?

The WDL anchors give 17 shared points per edge. Between anchors the rebuilt edge can differ from the
preserved neighbour by yards — a visible cliff that no current gate catches. Options: (a) accept and
rely on the Coons feather inside the tile; (b) resample the rebuilt edge to the preserved neighbour's
257 heights (breaks anchor exactness); (c) blend the last 8 cells toward the neighbour (breaks anchor
exactness only at the perimeter).

### F5 — What provides SAM's prompts?

`SAMDetectorCombined` needs a detector (`segm_detector_opt`) or a detection hint. Options: a
GroundingDINO/YOLO detector node; a dense point grid (slow, many masks); the existing
`v60/sam_minimap_sieve` + `object_marker` pipeline; or skip SAM for P1 and use the analytic
shadow/edge mask.

### F6 — Which preservation invariant is binding?

Tile-level byte identity (current) or chunk-payload identity inside a partially written tile? The
manifest currently claims `adt_sha256 == base_sha256` only for `preserved` tiles, which is honest, but
the plan's prose says "non-written chunks byte-identical" — that needs to be stated as payload-level.

### F7 — Is the donor residual in P1 at all?

The operator rejected donor copy five times. The plan keeps a curated donor residual as optional. If
P1 is meant to prove the converter, the residual should be deferred until minimap+WDL alone produces an
acceptable tile. Otherwise a bad P1 result is ambiguous: converter or donor?

### F8 — What is the visual gate?

Every structural gate passed on all five rejected outputs. A render-similarity gate is available:
`inspect adt render` produces a hillshade PNG; compare it to the minimap (SSIM or gradient
correlation). Options: add it as a hard gate; add it as a report only; rely on the operator.

## Consequences

- The plan's Phase 2 is not safe to implement until F1 and F2 are answered; T013 as written assumes
  option A.
- The plan's Phase 4 is not safe to implement until F3 and F4 are answered; the current writer cannot
  satisfy a full-edge match.
- The plan's Phase 5 MCCV bake may double-count lighting (minimap shading baked into a lighting
  multiplier). This is not yet a fork because the operator accepted the same bake in the museum/merge
  lanes, but it should be watched in the first visual review.
- The determinism claim is narrowed to the writer (D7), which is the honest scope.
