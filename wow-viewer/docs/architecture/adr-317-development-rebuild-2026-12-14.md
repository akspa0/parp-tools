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

### D9 — Fused estimator: analytic shape-from-shading primary, DepthAnything as the low-frequency prior

**Operator decision 2026-12-14 (Fork F2, option C).** The estimator is a fusion, not a single model:

1. **Analytic normals** from the minimap using the known light direction
   (`v60/minimap_lighting_solver.solve_minimap_lighting`), after albedo/shadow stripping
   (`v60/minimap_shadow_stripper`).
2. **DepthAnything-v2** through ComfyUI as the low-frequency prior (the coarse shape a single lit image
   cannot recover analytically).
3. **Integration** of the normals to height with the WDL anchors as hard constraints
   (`v60/wdl_normal_refiner.solve_native_height`), then `restore_anchors`.

**Consequence:** the estimator is deterministic except for the depth prior, which is cached (D7). The
analytic half needs the minimap's light direction; if it is unknown, it is solved per build from the
minimap/height pairs on real tiles and recorded as a calibration profile.

### D10 — The minimap→WDL helper ships before the full height field

**Operator decision 2026-12-14.** The first deliverable is a **minimap → 17×17 WDL** helper: estimate
the coarse lattice from the minimap and score it against the real WDL on the 976 real tiles. It is
cheap, fast, and validates the estimator before the 257×257 field, segmentation and inpainting exist.
**Consequence:** Phase 2 splits into 2a (WDL helper) and 2b (full height field). A bad 2a result stops
2b before any ADT is written.

### D11 — ComfyUI-first for every image operation that has a node

**Operator directive 2026-12-14:** "why not use lots of comfyui tooling to help us along the way?"
Verified available on `localhost:8199`: `GrowMask`, `MaskToImage`, `ImageToMask`, `ImageCompositeMasked`,
`ImageBlur`, `ImageSharpen`, `ImageScale`, `ImagePadForOutpaint`, `ImageInvert`, `ImageBlend`,
`ImageBatch`, `ImageCrop`, `ImageStitch`, `ImageGrid`, `SolidMask`, `ImageColorToMask`, `ImageQuantize`,
`VAEEncodeForInpaint`, `InpaintModelConditioning`, `SetLatentNoiseMask`, `KSampler`,
`DifferentialDiffusion`. **Consequence:** mask growth, feathering, compositing and inpainting run as
ComfyUI workflows where a node exists; Python keeps only the numeric height math (calibration,
integration, anchor restore) and the artifact IO.

## Open forks (need operator decision)

### F1 — RESOLVED 2026-12-14: the minimaps are authored, not synthesized

Operator: "the development minimaps are our only full record of what exists in that map." They are the
authored client record, not a `v316/minimaps.synthesize_minimap` derivative. **Consequence:** the MAE
gate is honest — the minimap is an independent observation of the real tile, so scoring the estimate
against the real ADT is not circular.

### F2 — RESOLVED 2026-12-14: option C, fused estimator

Operator chose **C**: analytic shape-from-shading normals as the primary estimator, DepthAnything as the
low-frequency prior. Recorded as D9. Rejected: A (depth only — reads baked lighting as geometry),
B (analytic only — cannot recover the coarse shape from one lit image), D (depth first with analytic
fallback — the fallback would fire on most tiles).

### F3 — RESOLVED 2026-12-14: every chunk is written; 4×4 is a donor-identification rule, not an output rule

Operator: "I expect one chunk for every chunk, no missing chunks… we currently lose a ton of data
because you copy and paste not a single chunk at a time, but 9… I don't think I said 4x4, I meant that
we need to identify patches of 4x4 or more, since we seem unable to do terrain-cell-level mesh matching
so we can find proper donors guided by MCAL/MCLY mask image data."

So the two rules are separate and both binding:

- **Output coverage (D12):** every one of the 256 chunks in every output tile is written. Zero empty
  chunks. The unit of output is the **chunk**, not a 3×3 paste and not a region.
- **Donor identification (D13):** because cell-level mesh matching is not available, a donor is
  accepted only as a **patch of ≥4×4 chunks** whose MCAL/MCLY mask imagery agrees. The patch is how we
  *find* the donor; the paste is still per chunk.

### F4 — RESOLVED 2026-12-14: option B, blend the perimeter band

Operator chose **B**: blend the last 8 cells of a rebuilt chunk edge toward the neighbouring chunk's
edge. Anchor exactness holds everywhere except the perimeter band, which is where the seam lives
anyway. Because every chunk is written (D12), the blend is chunk-to-chunk inside a tile and
tile-to-tile only at the map edge or against a preserved tile.

### D12 — Full chunk coverage: one chunk for every chunk

Every output tile carries all 256 chunks. A chunk with no donor and no confident estimate is filled
from the WDL prior lattice, never left empty. **Consequence:** the "empty surroundings" failure mode is
structurally impossible; the gate is `missing_chunks == 0` per tile, not a region-size threshold.

### D13 — Per-chunk paste, patch-level donor acceptance

The writer pastes **one chunk at a time** from the best available source. A donor is accepted only as a
≥4×4-chunk patch whose MCAL/MCLY mask imagery agrees with the target's, because cell-level matching is
not available. **Consequence:** the 3×3 block paste is gone; the patch is an identification unit, and
its chunks may be pasted individually with per-chunk Z fit.

### D14 — Detail-guided donor search: MCAL/MCLY masks, albedo minimap, MPRR

Donor search is guided by the signals that encode where the artists put detail:

- **MCAL/MCLY mask imagery** — alpha layers and texture layers are a visual depiction of the 3D brush
  work; high layer count / alpha variance marks detail.
- **Albedo-processed minimap** — shadow-stripped luminance variance marks detail.
- **MPRR** — the PM4 region data marks important detail regions by construction.

These produce a per-chunk `detail_class`; donor patches are required to match the target's detail
class, and high-detail chunks get the strictest match. **Consequence:** the matcher stops treating all
chunks as interchangeable and stops relying on a single WDL-shape score.

### F5 — RESOLVED 2026-12-14: the local VLM writes the prompts; SAM 3.1's text encoder segments

Operator: "use our local vlm to do visual analysis. we like to interrogate the model first, to have it
give us the optimal system prompt for the task, and then use the system prompt it generates for the
task… Also, make sure you target SAM31's text encoder and any prompt guidance for the model."

Verified 2026-12-14: the VLM is live at `http://localhost:8090/v1` (OpenAI-compatible, model
`qwen4-35b-a3b-deckard-q4-k-m`). No ComfyUI node exposes SAM3 text prompting (probed: no
`SAM3TextPrompt`/`SAM3Segment`; `ImpactSAM3VideoDetectorSEGS` needs a `BBOX_DETECTOR`, and no
Ultralytics/GroundingDINO provider is installed). So the text-encoder path is **Python-side SAM 3.1**
with the checkpoint at `j:\fresh\models\sam3.1\sam3.1_multiplex_fp16.safetensors`, driven by the VLM's
concept prompts. ComfyUI `SAMDetectorCombined` (point/center hint) is the fallback.

### D15 — Two-stage VLM prompting

Every VLM call is two-stage: (1) a **meta-prompt** asks the model for the optimal system prompt for the
task; (2) that system prompt plus the image produces the structured answer. The generated system prompt
is cached per task and hashed into the run manifest. **Consequence:** the prompt is reproducible and
auditable; a prompt change is a new hash, not a silent drift.

### D16 — SAM 3.1 text-prompted segmentation in Python

`objects.py` calls SAM 3.1 with its **text encoder** using the VLM's concept prompts (e.g. "building",
"tree", "rock", "doodad"), producing the object mask and instance list. If the Python SAM3 path is
unavailable, it falls back to ComfyUI `SAMDetectorCombined` with a center/point hint and records
`sam_path: "comfyui-fallback"`. **Consequence:** mask quality depends on the concept prompts, so they
are part of the recorded provenance.

### D17 — Museum terrain is the base surface (2026-12-15)

The operator rejected the per-chunk paste output as a "minecraft" patchwork and directed: "compare our
outputs with existing Museum terrain, and find some way to enhance the Museum terrain with our
results." For every tile with a Museum ADT, the output starts from the Museum's MCVT/MCNR/BaseHeight —
the authored, coherent reference. Tiles without a Museum ADT keep the existing base path.
**Consequence:** the Museum is no longer an unused reference; it is the geometric base.

### D18 — Our result is a smooth residual with cross-tile continuity, not a per-chunk paste (2026-12-15)

`ContiguousRegionWriter.BuildChunkLattice` pastes each donor chunk's 17×17 window one at a time and
`ApplyPerimeterBlend` only blends 8 cells inside each chunk, so every chunk stays a plate with a soft
rim; the target height field is also per-tile with no cross-tile constraint. The output path is
replaced: `R = H_v317 − H_museum` (or a low-frequency correction) is smoothed with a global continuous
operator and applied as one continuous 257×257 field per tile, solved on the tile-neighbourhood graph
with shared-edge constraints so adjacent tiles agree on their common edge, then WDL anchors are
restored exactly. D13's per-chunk paste is superseded for the output path; donor data, if used, enters
only as a smooth residual field. **Consequence:** no chunk-boundary discontinuity by construction.

### D19 — A/B against the Museum is the acceptance evidence (2026-12-15)

The enhancement is measured against the Museum ADTs on the same tiles: height MAE/RMS, neighbour seam
continuity (edge delta between adjacent tiles), roughness/curvature statistics, per-chunk detail-class
agreement, and coverage. The A/B metrics are the evidence that the enhancement is an improvement; the
operator still owns final acceptance (SC-006).

### D20 — The minimap method is merged with the PM4/WL*/objects reconstruction (2026-12-15)

The operator asked whether the minimap method was merged with the other reconstruction methods and
expects all the objects, a copy of the PM4 and WL* data, and verification that the transposition/merge
and resolution match the low-res data. The A5 output carries the base's objects/textures and the
Museum-anchored terrain, but not the PM4 (MPRR/MPRL/liquid) or WL* (`.wlw`/`.wlm`/`.wll`) data. The
minimap terrain is merged with the existing `UnifiedMergeService` 28-field precedence: objects from
the base `_obj0`, the Museum and the PM4 MPRL; PM4 MPRR/MPRL/liquid; WL* liquid; with per-tile
provenance and no silent drop.

### D21 — Low-res data is the verification authority (2026-12-15)

The merge is verified against the low-res data we already have: the WDL 17×17 anchors, the PM4 MPRR
resolution and the minimap 256×256. A transposition or resolution mismatch is a named failure, not a
silent pass.

### D22 — The terrain stays the A5 smooth residual (2026-12-15)

The A6 merge does not change the terrain authority: the Museum-anchored smooth residual (A5) remains
the terrain, and the A5 A/B gates still apply. The PM4 MPRR is a verification/overlay, not a terrain
replacement.

### F6 — Which preservation invariant is binding?

Tile-level byte identity (current) or chunk-payload identity inside a partially written tile? The
manifest currently claims `adt_sha256 == base_sha256` only for `preserved` tiles, which is honest, but
the plan's prose says "non-written chunks byte-identical" — that needs to be stated as payload-level.

### F7 — Is the donor residual in P1 at all?

The operator rejected donor copy five times. The plan keeps a curated donor residual as optional. If
P1 is meant to prove the converter, the residual should be deferred until minimap+WDL alone produces an
acceptable tile. Otherwise a bad P1 result is ambiguous: converter or donor?

### F8 — RESOLVED 2026-12-14: the VLM is the visual judge, plus a numeric SSIM gate

Operator: use the local VLM for visual analysis. The visual gate is two-part: (1) numeric —
`inspect adt render` hillshade vs the minimap, SSIM/gradient correlation; (2) VLM — the same two-stage
prompting asks the model to compare the rendered tile to the minimap and return a structured verdict
(`contiguous`, `patchwork`, `cliff`, `gray`, `confidence`). Both are recorded per tile; the operator
still owns final acceptance (SC-006).

## Consequences

- **Phase 2 is now two phases.** 2a is the minimap→WDL helper (D10); 2b is the full height field with
  segmentation and inpainting (D9, D11). 2a must pass before 2b starts.
- **Phase 4 is unblocked (F3/F4 resolved).** The writer now targets full chunk coverage (D12), per-chunk
  paste (D13) and a perimeter blend (F4 option B). The 4×4 rule moved to donor identification (D13).
- **Phase 3 gains a detail-guided donor search (D14).** MCAL/MCLY mask imagery, the albedo minimap and
  MPRR produce a per-chunk `detail_class`; donor patches must match it.
- **Phase 5 MCCV bake may double-count lighting** (minimap shading baked into a lighting multiplier).
  The operator accepted the same bake in the museum/merge lanes, but it should be watched in the first
  visual review; `minimap_shadow_stripper` is the fallback if it looks wrong.
- **The determinism claim is narrowed to the writer** (D7), which is the honest scope.
- **The donor residual is still in scope** (F7 unresolved), but it is now clearly secondary: the
  operator's stated first need is the minimap→WDL helper, then the segmented/inpainted height field.
- **The visual gate is still missing** (F8). Every structural gate passed on all five rejected outputs.
- **The output path is Museum-anchored and smooth (D17–D19).** The per-chunk paste (D13) and the
  8-cell perimeter blend (F4 option B) are superseded for the output path; the A/B harness against the
  Museum is the acceptance evidence.
