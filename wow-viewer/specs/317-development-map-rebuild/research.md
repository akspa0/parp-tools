# Research — Spec 317 Development Map Rebuild from Minimaps

**Date**: 2026-12-14. Every decision below is grounded in code or data already in the repository or
on the operator's disk; nothing is invented. Open items are named at the end.

---

## R1 — Depth model: DepthAnything-v2 through the local ComfyUI server

**Amended 2026-12-14 (operator decision C).** DepthAnything is the **low-frequency prior** in a fused
estimator; the primary estimator is analytic shape-from-shading (R14). Everything below still holds for
the depth half.

**Decision.** Run DepthAnything-v2 through the operator's **ComfyUI** server, not in-process. The
server is live on this machine (verified 2026-12-14: ComfyUI `0.48.0`, RTX 4070 Ti SUPER, models root
`J:\fresh\models`, `--port 8199`). The node is `DepthAnythingV2Preprocessor` from
`comfyui_controlnet_aux`:

| Input | Values (verified from `/object_info`) |
|---|---|
| `image` | the 256×256 minimap PNG |
| `ckpt_name` | `depth_anything_v2_vitg.pth`, `depth_anything_v2_vitl.pth` (default), `depth_anything_v2_vitb.pth`, `depth_anything_v2_vits.pth` |
| `resolution` | INT, default `512`, min 64, max 16384, step 64 |
| output | `IMAGE` — a normalized relative-depth map |

The endpoint is a runtime argument (`--comfyui-url`, default `http://localhost:8199`), never a source
constant. The workflow JSON is versioned in the repo and its SHA-256 is recorded in the model
identity.

**Rationale.** The operator runs ComfyUI on this machine and asked for it to be used directly. It
removes the in-process `torch`/`transformers` load, keeps the GPU work in the operator's existing
service, and gives a reproducible workflow artifact. The preprocessor emits a **relative** depth map,
so the per-tile affine calibration in R2 is mandatory rather than optional — which is exactly the
design already chosen.

**Alternatives considered.**

- *In-process `transformers` `DepthAnythingForDepthEstimation`* (the v23 pattern): kept as the
  offline/test fallback only; it duplicates the model load the operator already serves.
- *Metric checkpoints in-process* (`depth_anything_v2_metric_hypersim_vitl_fp32.safetensors`): not
  exposed by the ComfyUI node; the affine fit makes the metric/relative distinction moot.
- *From-scratch supervised U-Net* (the v50 `direct_geometry_model.py` lineage): rejected for P1
  because it needs a training run before any output exists; it remains the P3/learned-converter
  option once the paired corpus exists.
- *Photometric normals only* (`v60/trestle_dataset.compute_photometric_normals`): rejected as the
  primary because it yields gradients, not absolute Z; it is a useful auxiliary channel later.

**Client.** Reuse [`v60/comfyui_orchestrator.py`](../../data-harvester/src/harvester/v60/comfyui_orchestrator.py)
(`ComfyUIOrchestrator`: `check_health`, `get_object_info`, `upload_image`, queue/prompt/history) rather
than writing a second HTTP client. The depth lane adds only the workflow JSON and the depth-image
decode.

---

## R2 — Height lattice and calibration

**Decision.** The estimator emits a **257×257 float32** height field in yards, the same dense grid
Spec 314 uses (`GRID = 257`, cell size `533.3333 / 256` yd). Calibration is a per-tile affine fit
`z = a·d + b` solved by least squares against the tile's **545 WDL anchors** (289 outer + 256 inner),
with a per-build fallback profile when the anchors are flat (span < 1 yd).

**Rationale.** The 257×257 lattice is the interchange format every existing consumer already reads
(`wdl_mesh_refiner`, `wdl_normal_refiner`, `MccvMinimapBaker` sampling, `LkAdtWriter`). Fitting to the
WDL anchors makes the estimate consistent with the prior by construction and gives a measurable
residual (the MAE gate). A flat tile has no anchor signal, so a per-build profile is the only honest
fallback; the tile is flagged `calibration: "profile"` rather than silently fitted.

**Alternatives considered.** Fitting to the real ADT where one exists (rejected: that is the
evaluation target, not an input — using it would leak the answer); a global single affine fit
(rejected: relief range varies by an order of magnitude across the map).

---

## R3 — Prior fusion: WDL prior → donor residual → anchor restore

**Decision.** Compose the field in three steps, reusing Spec 314 math:

1. **Prior lattice** — `wdl_refiner.refine_heightmap(outer, inner)` densifies the 545 anchors to
   257×257.
2. **Donor residual (optional)** — when a curated donor exists,
   `wdl_mesh_refiner.donor_residual(donor_height, target_outer, target_inner)` extracts the
   vertically-centred residual and `compose_transfer(...)` adds it to the prior.
3. **Anchor restore** — `wdl_mesh_refiner.restore_anchors(height, outer, inner)` hard-restores the
   545 anchors exactly, so the output is always consistent with the WDL lattice.

The depth-model estimate enters as the **detail field** blended into the prior (cosine-tapered
interior, `wdl_mesh_refiner.cosine_taper`), not as an independent absolute surface.

**Rationale.** This is exactly the operator's stated target ("build a prior ADT mesh and then patch it
with donor data and then smooth that data out so it sorta links back to the original WDL data"). The
functions already exist and are proven (Spec 314: donor residual 3.36 vs raw-copy 28.05 yd MAE;
anchors/seams exact). Reimplementing them would be a second authority for the same math.

**Donor source order.** `original_development` self-donor first, then 0.5.3 (`0_5_3_3368`), then the
3.0.1 revisions (`8303`, `8334`), matching the operator's "use the 3.0.1 builds" directive and the
swath verb's priority rule (a lower-priority source must beat the higher by >5% MAE to win).

**Alternatives considered.** Pure depth-model output with no prior (rejected: drifts off the WDL
lattice and breaks tile seams); pure donor copy (rejected five times by the operator).

---

## R4 — Region planning: ≥4×4 chunks, 4-connected, no isolated output

**Decision.** A region is a set of 4-connected chunks within one tile (or a multi-tile swath) whose
bounding box is at least **4×4 chunks** (64×64 cells). Seeds are chunks with a confident height
estimate; growth is 4-connected and stops at a confidence/curation boundary. A region whose grown
size is below 4×4 is **merged into a neighbour region or dropped**, never written alone. The planner
emits a `RegionPlan` (region id, tile set, chunk mask, seam edges, source, confidence).

**Rationale.** The engine reads terrain in 4×4-chunk granularity, and the operator's rejection is
specifically "isolated 3x3 chunk pastes with empty surroundings". A 4×4 minimum with 4-connected
growth makes an isolated patch structurally impossible. `DonorBrushRegionPasteSupport.ExpandRegions`
already demonstrates bounding-box expansion from matched members; the planner generalises that idea
from brush members to confidence seeds.

**Alternatives considered.** Per-chunk writes with a post-hoc "fill the holes" pass (rejected: the
hole-filling is what produced the 3×3 patches); whole-tile-only writes (rejected: a tile with a
partial real base would be overwritten).

---

## R5 — Writer: whole-region write, Coons seam feather, byte-preserving interior

**Decision.** New `ContiguousRegionWriter` in `WowViewer.Core.IO/Maps/`:

- Writes every chunk in the region from the 257×257 field (not just matched members).
- Feathers the **outer ring** of the region with the existing Coons-patch math
  (`DonorBrushTransfer.FeatherNeighbourRing`): the shared edge is the written field, the far edge is
  the preserved base, the interior is a smooth Coons blend — no cascade, no cliff.
- Recomputes MCNR from the written heights (analytic normals, `N = normalize(-dh/dx, -dh/dy, 1)`).
- Leaves every non-written chunk byte-for-byte untouched (the terrain writer already preserves
  non-mesh bytes; the writer must also preserve non-written chunks).
- Emits a per-region write record (chunks written, seam max error, hash).

**Rationale.** The 2026-12-14 root-cause analysis proved the "chunk spike" came from writing each
chunk into the shared 257×257 lattice and then rewriting neighbours with the donor edge + base
interior. Keeping written chunks fixed and rebuilding only the non-written ring as a Coons patch fixed
it (focused `DonorBrush` 45/45, `spikeTiles=0`). The same math applies at region granularity.

**Alternatives considered.** Reusing `PatchTileTerrainFromHeight257` per chunk (rejected: that is the
defect); a global smoothing pass over the whole tile (rejected: it would mar preserved terrain).

---

## R6 — Preservation rule: real terrain is byte-copied

**Decision.** A base tile whose terrain span is ≥ 1 yd is **byte-copied** to the output and only
MCCV-baked if it lacks colour. A tile with no base ADT, or a base with span < 1 yd, is rebuilt. The
rule is evaluated per tile from the base ADT, recorded in the manifest as
`action: preserved | rebuilt | skipped`.

**Rationale.** FR-004 and the operator's "must not mar the real landscape we already have". The
existing swath/whole-tile verbs already use the span ≥ 1 yd test; it is the measured discriminator
between real terrain and a blank/flat base (976 of 1,496 tiles are real).

**Alternatives considered.** Rebuilding every tile (rejected: destroys real terrain); preserving only
tiles with a WDT entry (rejected: the WDT does not distinguish flat-real from blank).

---

## R7 — Curation: one wrapper over the existing v50/v60 gates

**Decision.** `curation.py` calls the existing gates and normalises their verdicts into one
`CurationRecord` with a **named reason**:

| Gate | Source | Rejects |
|---|---|---|
| Height/normal mismatch | [`harvester/mismatch_detector.py`](../../data-harvester/src/harvester/mismatch_detector.py) | normals inconsistent with the height gradient |
| Non-finite / denormal | [`harvester/v16_curation.py`](../../data-harvester/src/harvester/v16_curation.py) | NaN/Inf/denormal heights |
| Has-flag truthfulness | [`harvester/v50/verify_v18.py`](../../data-harvester/src/harvester/v50/verify_v18.py) | a flag claims content that is empty (or vice versa) |
| Difficulty bucket | [`harvester/v25/dataset.py`](../../data-harvester/src/harvester/v25/dataset.py) | records the bucket; does not reject by itself |
| Relief bucket | [`harvester/spec103/prefab_curation.py`](../../data-harvester/src/harvester/spec103/prefab_curation.py) | records the relief class |

**Rationale.** The spec says "use the v50/v60 dataset curation tooling"; these modules are that
tooling and are already tested. A second implementation would drift. Fail-closed: a gate that cannot
run records `curation: "unavailable"` and the tile is not written.

**Alternatives considered.** A new curation module (rejected: duplicate authority); skipping curation
for the depth-model output (rejected: FR-005 applies to rebuilt tiles too).

---

## R8 — MCCV: bake from the minimap at full brightness

**Decision.** `MccvMinimapBaker.BakeTileFile(baseAdt, minimapPng, outAdt, MccvBrightnessMode.Full,
warnings)` on every written and preserved tile. `Halved` is not used.

**Rationale.** The viewer renders MCCV without a 2× multiply, so `Halved` bakes dark output (recorded
as a G5 defect in `ThreeWayMergeEngine`/`UnifiedMergeService` comments). `Full` is the proven mode.
The sampler (`AdtMccvImageSampler.SampleMccvFromPng`) already maps a 256×256 PNG onto the 145-vertex
chunk layout.

**Alternatives considered.** Donor MCCV (rejected: it belongs to the donor's lighting, not the target
minimap); no MCCV (rejected: gray tiles, SC-002).

---

## R9 — Determinism

**Decision.** Fixed seeds; sorted iteration over tiles/chunks/regions; no timestamps or absolute paths
in payloads (only in the run header); float32 canonical little-endian arrays; SHA-256 per output file.
The determinism gate re-runs the writer into a second directory and compares hashes.

**Rationale.** FR-009 and the Spec 315/316 precedent (two-run SHA-256 identical). The existing
`RunDeterminismGate` in `DonorBrushApplySupport` is the pattern.

**Alternatives considered.** Comparing decoded arrays instead of bytes (rejected: byte identity is the
stronger claim and catches header drift).

---

## R10 — DepthAnything vs the v50 forbidden-source guard (recorded tension)

**Decision.** `harvester.v317` uses DepthAnything-v2. The v50 guard in
[`v50/direct_geometry_model.py`](../../data-harvester/src/harvester/v50/direct_geometry_model.py)
(`_DEPTH_ANYTHING_MARKER` refusal) is **not** relaxed and **not** imported by v317. The exception is
scoped to this spec and recorded here and in the plan's Complexity Tracking.

**Rationale.** Spec 317 FR-002 names DepthAnything explicitly and the operator's model library ships
the checkpoints. The v50 guard exists to keep the *direct-geometry* lane from leaning on a pretrained
depth backbone; that lane's contract is unchanged. Silently importing the guard into v317 would
contradict the spec; silently relaxing it would contradict v50. Recording the scoped exception is the
honest resolution.

**Operator action.** If the operator wants the exception written into the spec, that is a dated
amendment (AGENTS §9.1); this pass does not edit `spec.md`.

---

## R11 — Training lane (operator-owned)

**Decision.** P1/P2 use the frozen pretrained checkpoint plus calibration; no training is required to
produce output. The paired corpus from Phase 1 (`minimap_rgb` → `height_257` with WDL anchors) is the
input to an optional fine-tune. The fine-tune command is prepared in
[`quickstart.md`](quickstart.md) §7 and is **operator-owned** (GPU, billed).

**Rationale.** The operator owns training and GPU jobs (AGENTS §5). A frozen model plus calibration
gets a measurable MAE now; a fine-tune is an improvement, not a prerequisite.

**Model identity.** Any fine-tune records base model id + revision, dataset digest, hyperparameters
and adapter digest, and produces a new `model_key` (the Spec 316 `embed.model_key` pattern).

---

## R12 — Brush database and visual minimap model (P3, deferred)

**Decision.** Defer to Phase 7. Reuse `v316/pastes.py` (chunk-pattern paste blocks),
`v316/minimap_atlas.py` (tileset signatures) and `v60/fractal_brush_extractor.py` (archetypal brush
library) as the starting points. The visual model is a minimap→brush classifier trained on the paired
corpus.

**Rationale.** US4 is P3 and depends on P1/P2 being correct. Building it now would repeat the mistake
of building on an unaccepted base.

---

## R13 — SAM 3.1 object-occlusion masks (operator directive, 2026-12-14)

**Decision.** Add an object-occlusion lane that runs **SAM 3.1** over each minimap tile and segments
anything it classifies as an object standing on / obscuring the ground (buildings, trees, doodads,
props). The output is a per-tile `object_mask_256` (binary/soft mask) plus an instance list
(`bbox`, `area_px`, `confidence`, `label`). The mask is used three ways:

1. **Before depth estimation** — masked pixels are excluded from the depth→height fit and inpainted
   from the surrounding terrain (`v60/minimap_shadow_stripper.multiscale_laplacian_inpaint` pattern),
   so a building's roof is not read as terrain height.
2. **As a curation signal** — a rebuilt tile whose object mask disagrees with its placement rows is
   flagged (the `v50/verify_v18` has-flag truthfulness pattern).
3. **As a basic object detector** — the instance list is the first-pass detector the operator asked
   for; it feeds the P3 visual model and, later, placement synthesis.

**Rationale.** The operator's words: "use SAM31 to segment things based on if it thinks they are
objects obscuring the ground beneath, and then we will have something that resembles a basic detector
for objects?" A minimap is a shaded relief image; buildings and trees are exactly the pixels that
corrupt a depth estimate. Masking them improves FR-002 and produces a detector as a by-product.

**Verified ComfyUI nodes (2026-12-14, `/object_info`).**

| Node | Inputs | Notes |
|---|---|---|
| `SAMLoader` (Impact Pack) | `model_name`, `device_mode` (`AUTO`/`Prefer GPU`/`CPU`) | `model_name` includes `sam3.1\sam3.1_multiplex_fp16.safetensors`; the node's own tooltip says "A file whose name starts with `sam3` is loaded as SAM3" |
| `SAMDetectorCombined` (Impact Pack) | `sam_model`, `segm_detector_opt`, `image`, `detection_hint`, `dilation`, `threshold`, `bbox_expansion`, `mask_hint_threshold`, `mask_hint_use_negative` | emits `MASK` + `SEGS` (the instance list) |

So SAM 3.1 **is** reachable through ComfyUI on this machine; no custom node needs to be written.

**Existing pieces to reuse (do not reimplement).**

- [`v60/sam_minimap_sieve.py`](../../data-harvester/src/harvester/v60/sam_minimap_sieve.py) —
  `SamMinimapSieve`, `compute_mask_iou`, `refine_mask_morphology`.
- [`v60/comfyui_orchestrator.py`](../../data-harvester/src/harvester/v60/comfyui_orchestrator.py) —
  `ComfyUIOrchestrator` dispatches the SAM workflow to the operator's ComfyUI endpoint.
- [`v60/object_marker.py`](../../data-harvester/src/harvester/v60/object_marker.py) and
  [`v60/real_object_mask_model.py`](../../data-harvester/src/harvester/v60/real_object_mask_model.py) —
  mask projection (`project_mask_257_to_256`) and the learned mask head for later.
- The operator's model library ships `j:\fresh\models\sam3.1` (runtime path, never a source constant).

**Boundary.** SAM 3.1 inference is GPU-heavy and **operator-owned** (AGENTS §5). The pipeline accepts
precomputed masks from disk and fails closed (`object_mask: "unavailable"`) when they are absent; it
never fabricates a mask. A CPU smoke path uses a tiny synthetic mask fixture in tests only.

**Alternatives considered.** A learned object-mask U-Net (`real_object_mask_model`) as the primary
(rejected for P1: it needs training; it stays the P3 refinement); thresholding bright minimap pixels
(rejected: roofs and snow both read bright, so it is not a detector).

---

## R14 — Fused estimator: analytic normals primary, depth prior, ComfyUI inpainting

**Decision (operator, 2026-12-14, option C).** The height estimator is a fusion:

1. **Albedo/shadow strip** the minimap (`v60/minimap_shadow_stripper.MinimapShadowStripper`,
   `multiscale_laplacian_inpaint`) so lighting is not mistaken for geometry.
2. **Analytic normals** from the stripped image with the known light direction
   (`v60/minimap_lighting_solver.solve_minimap_lighting`, `render_synthetic_shadow`,
   `compute_photometric_mae`). The light direction is solved per build from minimap/height pairs on
   real tiles and stored as a calibration profile.
3. **Depth prior** from ComfyUI `DepthAnythingV2Preprocessor` (R1), used only for the low-frequency
   shape the analytic normals cannot recover from one lit image.
4. **Integrate** normals to height with the WDL anchors as hard constraints
   (`v60/wdl_normal_refiner.solve_native_height`, `refine_native_height`), then `restore_anchors`.

**Rationale.** A minimap is a lit hillshade. DepthAnything was trained on photographs and reads baked
lighting as geometry; the analytic solver uses the actual light direction. Fusing them keeps the
deterministic, physically-grounded half as the primary signal and the learned model as a coarse prior.

**ComfyUI-first image operations (operator directive, verified nodes).** Mask growth, feathering,
compositing and inpainting run as ComfyUI workflows where a node exists: `GrowMask`, `MaskToImage`,
`ImageToMask`, `ImageCompositeMasked`, `ImageBlur`, `ImageSharpen`, `ImageScale`, `ImagePadForOutpaint`,
`ImageInvert`, `ImageBlend`, `ImageBatch`, `ImageCrop`, `ImageStitch`, `ImageGrid`, `SolidMask`,
`ImageColorToMask`, `ImageQuantize`, `VAEEncodeForInpaint`, `InpaintModelConditioning`,
`SetLatentNoiseMask`, `KSampler`, `DifferentialDiffusion`. Python keeps the numeric height math and the
artifact IO.

**Minimap→WDL helper first (operator directive).** Before the 257×257 field, estimate the **17×17 WDL**
from the minimap and score it against the real WDL on the 976 real tiles. It is cheap, fast, and proves
the estimator before segmentation and inpainting exist. A bad helper result stops the full field.

**Alternatives considered.** Depth-only (rejected: reads lighting as geometry); analytic-only
(rejected: cannot recover the coarse shape); depth-first with analytic fallback (rejected: the fallback
would fire on most tiles).

---

## R15 — Detail-guided donor search: MCAL/MCLY masks, albedo minimap, MPRR

**Decision (operator, 2026-12-14).** Donor search is guided by the signals that encode where the
artists put detail, not by a single WDL-shape score:

1. **MCAL/MCLY mask imagery** — the alpha layers and texture layers are a visual depiction of the 3D
   brush work. High layer count, high alpha variance and many distinct texture ids mark detail.
2. **Albedo-processed minimap** — `minimap_shadow_stripper` removes lighting; the residual luminance
   variance marks detail.
3. **MPRR** — the PM4 region data marks important detail regions by construction (Spec 279/304/306).

These produce a per-chunk `detail_class` (0 = flat/void, 1 = low, 2 = medium, 3 = high). A donor is
accepted only as a **≥4×4-chunk patch** whose `detail_class` matches the target's, because cell-level
mesh matching is not available. The paste itself is **per chunk** (ADR 317 D13).

**Rationale.** The operator's words: "we need to identify patches of 4x4 or more, since we seem unable
to do terrain-cell-level mesh matching so we can find proper donors guided by MCAL/MCLY mask image
data, which literally gives us a visual depiction of the 3d brush data the artists left behind… use
minimap processed via albedo as a guide to 'detail' areas… or use the MPRR to guide us to these detail
areas."

**Alternatives considered.** WDL-shape-only matching (rejected: treats all chunks as interchangeable
and produced the rejected patchwork); cell-level mesh matching (not available); texture-id-only
matching (rejected: ignores alpha/brush structure).

---

## R16 — Local VLM two-stage prompting and SAM 3.1 text-prompted segmentation

**Decision (operator, 2026-12-14).** Visual analysis runs on the operator's local VLM, and every call is
two-stage:

1. **Meta-prompt** — ask the model for the optimal system prompt for the task (terrain description,
   object detection, detail classification, visual QA).
2. **Task call** — use the generated system prompt plus the minimap (or the rendered hillshade) to get
   a structured JSON answer.

The generated system prompt is cached per task and hashed into the run manifest (ADR 317 D15).

**Verified endpoint.** `http://localhost:8090/v1` (OpenAI-compatible), model
`qwen4-35b-a3b-deckard-q4-k-m`. Runtime argument `--vlm-url`; never a source constant.

**SAM 3.1 text encoder.** No ComfyUI node exposes SAM3 text prompting (probed 2026-12-14: no
`SAM3TextPrompt`/`SAM3Segment`; `ImpactSAM3VideoDetectorSEGS` requires a `BBOX_DETECTOR` and no
Ultralytics/GroundingDINO provider is installed). The text-encoder path is therefore **Python-side
SAM 3.1** with `j:\fresh\models\sam3.1\sam3.1_multiplex_fp16.safetensors`, driven by the VLM's concept
prompts. ComfyUI `SAMDetectorCombined` (center/point hint) is the fallback, recorded as
`sam_path: "comfyui-fallback"` (ADR 317 D16).

**Visual gate.** `inspect adt render` hillshade vs the minimap: numeric SSIM/gradient correlation plus a
VLM structured verdict (`contiguous`, `patchwork`, `cliff`, `gray`, `confidence`). Recorded per tile;
the operator owns final acceptance (ADR 317 F8).

**Alternatives considered.** Florence2 open-vocabulary detection (available, but it is a detector, not
SAM3's text encoder); dense point grid into SAM (slow, many masks); analytic shadow/edge mask only (not
a detector).

---

## R17 — Museum-anchored smooth enhancement (operator directive, 2026-12-15)

**Decision.** The operator rejected the per-chunk paste output as a "minecraft" patchwork and directed:
"compare our outputs with existing Museum terrain, and find some way to enhance the Museum terrain with
our results, without introducing the horrific chunk-only patchwork."

**Measured root cause.** `ContiguousRegionWriter.BuildChunkLattice` pastes each donor chunk's 17×17
window one at a time in chunk order (the later chunk wins the shared edge); `ApplyPerimeterBlend` only
blends the last 8 cells *inside* each chunk toward that chunk's own edge, so the shared edge is
unchanged and every chunk remains a plate with a soft rim. The target height field is estimated and
calibrated per tile with no cross-tile continuity constraint, and the Museum terrain is not used at
all. The patchwork is structural, not a tuning defect.

**Approach.** (1) A/B the current rebuilt tiles against the Museum ADTs on the same tile: height
MAE/RMS, neighbour seam continuity (edge delta between adjacent tiles), roughness/curvature statistics,
per-chunk detail-class agreement, coverage. (2) Museum terrain is the base for every tile with a Museum
ADT. (3) Our height field is a smooth residual `R = H_v317 − H_museum` (or a low-frequency correction),
smoothed with a global continuous operator and applied as one continuous 257×257 field per tile — no
per-chunk pastes. (4) Solve the residual on the tile-neighbourhood graph with shared-edge constraints
so adjacent tiles agree on their common edge, then restore the WDL anchors exactly. (5) Write all 256
chunks through the proven `PatchTileTerrainFromHeight257`; keep the MCCV bake.

**Gates.** No chunk-boundary discontinuity (second difference across every chunk boundary at or below
the Museum's own boundary statistics); tile-to-tile seam continuity; WDL anchor max error 0;
`adt validate`; determinism; MCCV present; A/B metrics improve against the current per-chunk output and
the Museum baseline.

**Alternatives considered.** Keeping the per-chunk paste and only widening the perimeter blend (does
not remove the shared-edge discontinuity or the per-tile independence); using the Museum as a
low-frequency prior only (still leaves per-tile plates); a learned converter (deferred, operator-owned
training).

---

## R18 — Minimap + PM4 + WL* + objects merge (operator directive, 2026-12-15)

**Decision.** The operator asked whether the minimap method was merged with the other reconstruction
methods and expects all the objects, a copy of the PM4 and WL* data, and verification that the
transposition/merge and resolution match the low-res data.

**Gap.** The A5 output carries the base's objects/textures (via `CataclysmSplitToLkConverter`) and the
Museum-anchored terrain, but not the PM4 (MPRR/MPRL/liquid) or WL* (`.wlw`/`.wlm`/`.wll`) data, and it
does not verify the transposition/resolution against the low-res data.

**Approach.** Keep the A5 terrain; merge objects from the base `_obj0`, the Museum and the PM4 MPRL
(deduplicated, with MMDX/MWMO names); merge PM4 MPRR/MPRL/liquid and WL* liquid; copy the PM4/WL*
data or a provenance sidecar; verify the low-res data (WDL 17×17, PM4 MPRR, minimap 256×256) and the
A5 A/B gates. Reuse `UnifiedMergeService`, `MuseumPm4MapMerger.Merge`, `MixedSignalBaseBuilder`,
`Pm4OnlyAdtCoverageExporter`, `LiquidHarvestLane`, `WlTerrainPrior`.

**Alternatives considered.** Terrain-only output (the A5 state — rejected by the operator); replacing
the terrain with PM4 MPRR (rejected: the A5 terrain is the minimap method and the MPRR is a
verification/overlay); a new merge service (rejected: the 28-field precedence already exists).

---

## Open items (resolved by implementation, not by this pass)

1. **Relative-depth scale on shaded relief.** The ComfyUI preprocessor emits a normalized relative
   depth map, so the affine fit is mandatory. The residual distribution is unmeasured until Phase 2
   runs on real tiles. If MAE > 8 yd, the fallbacks are `vitg` at `resolution 1024`, the in-process
   metric checkpoint, or the P3 fine-tune.
2. **Minimap coverage vs tile grid.** 2,252 minimaps vs 1,496 tiles: the extra minimaps are
   non-development maps or out-of-grid tiles. Phase 1 records the exact pairing and the unmatched
   minimaps with a reason.
3. **Multi-tile swath seams.** The Coons feather is proven per tile; a region crossing a tile boundary
   needs the shared edge to be manifold on both tiles. Phase 4 tests this explicitly.
4. **Texture resolution.** Donor MTEX names may not resolve to client BLPs (the swath receipt's gray
   cause). MCCV is the guaranteed colour path; textures are best-effort and recorded per tile.
5. **SAM 3.1 mask quality on shaded relief.** A minimap is not a photograph; SAM 3.1 may segment
   terrain shading as an "object". Phase 2b measures mask precision on a labelled sample and records
   the threshold; a mask that covers more than a set fraction of a tile is rejected as
   `mask_implausible` rather than blanking the tile.
