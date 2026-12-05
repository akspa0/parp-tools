# Phase 0 Research Ledger — PM4 Field Investigation and Terrain Regeneration

**Spec:** [`spec.md`](spec.md) | **Plan:** [`plan.md`](plan.md)
**Date:** 2026-12-05
**Status:** Design research complete. Fixture inventory and digests below were measured directly from the repository on 2026-12-05; all other entries are design decisions and control plans, not measured results. No implementation or §9.2 receipt is claimed.

---

## 1. Fixture Inventory (measured 2026-12-05)

Primary corpus root: `wow-viewer/test_data/development/World/Maps/development/`. Digests are the first 16 hex characters of SHA-256; sizes are bytes.

| Tile | File | Size | SHA-256 (16) | Role in Spec 305 |
|---|---|---:|---|---|
| `33_38` | `development_33_38.pm4` | 207,212 | `BDFBCDB1B359D2FD` | Screenshot tile; viewer tile `(38,33)` |
| `33_38` | root `development_33_38.adt` | — | — | **Absent in primary corpus**; see alternate roots below |
| `14_50` | `development_14_50.pm4` | 576,228 | `C67080005777DD1F` | Native ADT control |
| `14_50` | `development_14_50.adt` | 337,107 | `2E78E3E088A393F2` | Native ADT control companion |
| `42_49` | `development_42_49.pm4` | 4,117,692 | `87E22EB2FBFFED5D` | WDL fallback control |
| `42_49` | root `development_42_49.adt` | — | — | **Absent in primary corpus**; only `_obj0.adt` present |
| `13_28` | `development_13_28.pm4` | 4,256 | `F048C3803EA58177` | No-object-geometry / terrain-only control |
| `13_28` | `development_13_28.adt` | 304,256 | `1039A4F4D3FA91CE` | Terrain-only companion |
| map | `development.wdl` | 1,719,068 | `1161BC93895C6381` | WDL fallback source |

Alternate roots holding the missing companions (all repo-relative, no machine-local paths):

- `wow-viewer/test_data/development/WDT-ADT/` — root ADTs plus `_obj0`, `_obj1`, `_tex0`, `_tex1` for all four tiles.
- `wow-viewer/test_data/development/painted/` — root ADTs for all four tiles.
- `wow-viewer/test_data/original_development/World/Maps/development/` — PM4s and companions for all four tiles.
- `wow-viewer/test_data/WoWMuseum/335-dev/`, `335-pm4/`, `orig-pm4/` — additional PM4/ADT variants for all four tiles.
- `wow-viewer/test_data/development/World/Textures/Minimap/` and `original_development/.../Minimap/` — `development_{33_38,14_50,42_49,13_28}.png` for camera/scene reference.

**Decision:** Phase 0 uses the primary corpus root as the default and records the exact alternate root whenever a companion is resolved from elsewhere. A missing companion is a recorded condition, never silently substituted.
**Rationale:** The spec requires source custody and a missing-input condition that explains a pass with no mesh; the four controls deliberately span present/absent companions.
**Alternatives considered:** Treating all roots as interchangeable (rejected — loses build/lineage provenance); copying companions into the primary root (rejected — violates read-only source rule and §9.3 write containment).

---

## 2. Coordinate Frames and Tile Mapping

Established by Spec 304 Phase 0 and retained unchanged:

- Viewer tile `(tx, ty)` maps to filename `development_{ty}_{tx}`; the screenshot label `33_38` is file-order `(33,38)` and viewer-order `(38,33)`.
- World placement uses `533.33333` yd per tile; `StandardTerrainAdapter` places tile `(tx,ty)` at `worldX = MapOrigin - tx * 533.33333`, `worldY = MapOrigin - ty * 533.33333` (swapped relative to WoW `MCNK.posX/posY`).
- MPRR is a `512 × 512` classification grid at `1.041667` yd per cell; the confirmed optional MPRR height is for liquid surfaces only.
- The overlay can draw the 512×512 class grid over native companion ADT geometry or over the 17×17 outer plus 16×16 inner fallback lattice; the recorded fallback case publishes 1,024 triangles ([Spec 304 Phase 4E receipt](../304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase4e-independent-terrain-receipt.md)).

**Decision:** Every Phase 0 receipt records both file-order and viewer-order coordinates, the selected path or archive member, and the digest from §1, alongside the mesh topology actually drawn.
**Rationale:** FR-001 and SC-001 require a fixed-camera pair of isolated passes to identify the visible terrain, or a recorded missing-input condition.
**Alternatives considered:** Reporting only the HUD label (rejected — the `33_38` vs `(38,33)` swap is a known defect source); reporting only vertex counts (rejected — does not identify source or topology).

---

## 3. Terrain Source and Topology Decisions

### 3.1 Classification versus height

**Decision:** MPRR supplies classification and quarter-yard liquid height only. Ground elevation comes from native companion ADT `MCVT`, else WDL, else MPRL mean as last fallback; each sample retains its source and the missing-height mask.
**Rationale:** Spec 304 Phase 4D proved MPRR has no terrain Z and that the operator-selected hybrid supplies it; 280/280 companion-ADT tiles resolved complete meshes ([Phase 4D receipt](../304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase4d-mprr-adt-terrain-receipt.md)).
**Alternatives considered:** Treating MPRR liquid height as ground Z (rejected — conflates liquid surface with terrain); discarding classification when a native ADT exists (rejected — the 512×512 grid is the investigation subject).

### 3.2 Native topology versus fallback lattice

**Decision:** Prefer native companion ADT MCNK topology when the companion is present; use the 17×17/16×16 lattice only when it is absent, and record which was drawn plus its triangle count.
**Rationale:** SC-001 requires native and fallback counts to match the selected topology against the actual submitted mesh and hole mask.
**Alternatives considered:** Always using the fallback lattice for uniform comparison (rejected — hides the native/fallback distinction the spec asks to identify); always using native (rejected — `33_38` and `42_49` lack primary-root companions).

### 3.3 Independent ground detail recovery

**Decision:** Open. Phase 1 tests whether any registered PM4 field or nested record carries repeatable ground elevation beyond WDL/MPRL fallback; no decode is assumed.
**Rationale:** FR-004 requires direct PM4 elevation support to be measured separately from incremental value over source WDL or admissible MPRL contacts.
**Alternatives considered:** Assuming packed detail exists from the coarse appearance (rejected — appearance is not evidence); assuming none exists (rejected — would foreclose the registered hypotheses).

---

## 4. Field Hypothesis and Control Design

Each registered hypothesis is recorded with exact byte/bit ranges, owning records, candidate interpretation, positive signal, and a falsifying control. The frozen validation set is held out by tile and by lineage group before any candidate is examined.

| ID | Candidate | Owning record | Positive signal | Negative / falsifying control |
|---|---|---|---|---|
| `H-01` | MPRR leaf high flags (`0x08` family) as ground-class modifier | `MPRR` 16B leaf | Repeatable class-to-slope agreement on held-out tiles with native ADT heights | Shuffled flags within the same tile; flat/noise height control |
| `H-02` | MPRR quadtree leaf bounds as sub-cell elevation support | `MPRR` leaf `min/max` | Held-out absolute-Z agreement with untouched `MCVT` at cell centres | Permuted leaf-to-cell assignment; parent-box control |
| `H-03` | MPRL contact Z / edge ordinal as ground anchor | `MPRL` | Repeatable Z and position agreement on held-out contacts | Location-shifted and water/object-stratified controls |
| `H-04` | MSLK step/ledge flags (`0x08`) as terrain step evidence | `MSLK._0x00` | Held-out dZ agreement with native ADT slope | Mirrored reversed edges; random same-tile surface pairs |
| `H-05` | MSCN contour points as ground contact samples | `MSCN` | Held-out Z agreement with `MCVT` at coincident XY | Shuffled MSCN point array within tile |

**Decision:** A claim is promoted to decode only with repeatable units, position and absolute Z on held-out heights; otherwise it is tracked as a predictive feature or retired.
**Rationale:** SC-002 and FR-003 require explicit disposition including unresolved outcomes.
**Alternatives considered:** Promoting on in-sample correlation (rejected — no held-out evidence); dropping inconclusive results (rejected — spec requires them retained).

---

## 5. M2 Footprint Evidence Design

**Decision:** Cell overlap and instance correspondence use separate denominators. Eligible labeled placements are authenticated MDDF/MODF records; controls cover WMO coverage, local density, asset size, isolated/overlapping/changed/absent-M2 cases.
**Rationale:** SC-003 requires cell-level precision/recall/overlap and instance-level precision/recall/abstention coverage, with transform and identity errors only where a verified match exists.
**Alternatives considered:** A single combined accuracy number (rejected — hides abstention and unmatched placements); evaluating proposals on the same cohort used for terrain fitting (rejected — FR-005 requires independent evaluation).

Existing owners reused without modification: `Pm4FootprintExtruder`, `Pm4GeometricShapeDescriptor`, `Pm4AssetMatchScorer`, `Pm4ObjectSegmentBuilder`, `Pm4ShapeMatchAnalysisService` (all under `wow-viewer/src/core/WowViewer.Core.PM4/`).

---

## 6. Dataset and Split Design

**Decision:** Sample IDs are content-derived from source digest plus tile and coordinate; group, halo and lineage assignments are frozen before feature selection, fitting or retrieval. Availability masks record which channels exist on a tile with missing terrain.
**Rationale:** SC-004 requires reproducible IDs, ordered split manifests, zero forbidden target dependencies, and separate counts for missing/stale targets.
**Alternatives considered:** Random row splits (rejected — spatial and lineage leakage); deriving groups after feature selection (rejected — leakage through selection).

---

## 7. Regeneration Baseline and Model Design

**Decision:** Compare source WDL, WDL plus admissible PM4 contacts, and one bounded PM4-conditioned residual on common grouped holdouts with companion terrain withheld. Score at identical valid native sample positions in world yards. Require improvement over the strongest applicable deterministic method and the matched PM4-free model, with no gain retained by the shuffled-PM4 control.
**Rationale:** FR-007 and SC-005 define the comparison, the control and the promotion rule.
**Alternatives considered:** Training before deterministic baselines (rejected — explicit gate); using all tiles including missing targets for scoring (rejected — errors scored only where a verified target exists).

Training and GPU runs are operator-owned; this research authorizes design only, not execution.

---

## 8. Open Questions (resolved to design decisions, not left as NEEDS CLARIFICATION)

| Question | Resolution |
|---|---|
| Which mesh was drawn at `33_38`? | Phase 0 receipt determines it from camera/layer state, path, digest and topology; not assumed here. |
| Does PM4 carry independent ground Z? | Open hypothesis set `H-01`..`H-05`; no claim until held-out evidence exists. |
| Which M2 placements leave measurable footprints? | Phase 2 measurement against authenticated MDDF/MODF with abstention. |
| Can a staged export be produced? | Only for a supported candidate with admissible input roles; native ADT readback and seam checks required. |

---

## 8b. Operator visual evidence — M2 anchoring (2026-12-05)

The operator observed yellow MPRR splotches directly beneath placed M2 objects in the live viewer and asked whether this answers how the M2 bucket data is anchored to objects. It does, and is consistent with the decoded chain:

- The overlay palette maps class 4 to `MprrTerrainCell.IsObjectCovered`, i.e. MPRR `HighFlags` bit `0x10` (`Pm4TerrainTileMesh.BuildClassification`).
- Each MPRR leaf carries an MPRL range (`MprlFirstIndex`, `MprlCount`); MPRL records reference MSUR polygons and edge ordinals.
- Spec 304 Phase 0 measured `MSUR._0x1C` matching `MODF/MDDF.Position.Z` bit-exact for `904/966` joined objects, and class `3` as the merged M2 bucket.

So the yellow cells are the visible MPRR object-covered leaves whose MPRL contacts anchor the M2 doodad to the terrain. This is operator-originated visual evidence for the anchoring relationship; the byte-level chain was already measured in Spec 304. It does **not** by itself prove a new decode — the format claim ledger remains Spec 279's ownership.

## 8c. Model design analysis — WDL/PM4 signals and the steep↔shading hypothesis (2026-12-05)

**Operator prompt (verbatim):** "we now have competing signals, WDL and PM4 seems to be similar data if not the very same, unless we can figure out the direct correlation mapping - minimaps and shading and steep levels seem to correlate to my eye. That's a huge thing, I think."

### Premise correction

WDL and MPRR are not the same data. WDL is 545 absolute height samples (17×17 outer + 16×16 inner). MPRR is a 512×512 classification grid with a steep bit (`normal.z < 0.6018`, ~53°) and quarter-yard liquid height, and **no ground Z** (Spec 304 Phase 4D). Both are functions of the same authored terrain `H(x,y)`: WDL samples `H` coarsely; MPRR classifies `∇H` and object/liquid coverage. The only elevation PM4 carries is MPRL contact Z. Mapping MPRL contacts onto the WDL lattice is the real "direct correlation" question.

### Why the steep↔shading observation is plausible

- MPRR steep is a slope classification from `∇H`.
- Minimap shading is a Lambert term from MCNR normals × `(1 − MCSH_shadow × strength)` — also a function of `∇H`.
- [`terrain_augment.py`](../../data-harvester/src/harvester/terrain_augment.py) records that baked minimap RGB has fixed-direction lighting/shadows, so D4 augmentation is not shadow-safe. A gradient-derived channel like MPRR steep is orientation-free where the minimap is not.
- [`synthesize_authored_height_shadow`](../../data-harvester/src/harvester/spec103/terrain_lighting.py) already bakes a deterministic height-ray shadow from `height_257`.

Refined hypothesis: MPRR steep cells should correlate with minimap shadow **edges / hillshade gradients**, not necessarily shadow interiors. Raw overlap would likely understate the signal.

### Confound to resolve first

Four grids describe one tile: MPRR 512×512, minimap 256×256, MCSH 64×64 per MCNK, WDL 17×17+16×16. Spec 304 established the MPRR cell frame (`cellX = (MPRL.X − firstIndex×533.333)/1.041667`), but MPRR-steep → minimap alignment has not been measured. It must be measured before any correlation claim.

### Proposed bounded probe (A1.3, no training)

1. Align MPRR steep cells to the 256×256 minimap grid on real `development` tiles with both PM4 and minimap fixtures.
2. Compare against (a) MCSH shadow, (b) authored height-ray shadow, (c) minimap luminance gradient — with shuffled-steep and tile-flip controls.
3. Report correlation separately for shadow edges vs interiors.

If that holds, the refiner input contract is: cleaned minimap RGB + upsampled WDL 545 + MPRR class/steep grid → detrended `height_257`, with the absolute datum handled by the existing H0 offset model (V25 established the datum is not learnable from a top-down minimap). This fits the existing V25/LapNet architecture rather than requiring a new one. Training and GPU runs remain operator-owned (FR-007).

## 8d. Titi-provided PM4 decode findings (2026-12-05, operator-relayed)

Operator relayed verified or strong findings from Titi. Recorded as external evidence; format-claim ownership stays Spec 279.

- **MSUR plane**: Newell normal, `d` through vertex 0. Walkable = `normal.z >= cos(53°) = 0.601815` for objects and terrain.
- **Source faces**: client collidable set — `F_COLLISION`, or `F_RENDER` without `F_DETAIL` (`MapObjRender.cpp`). `MOBR` adds nothing (references every face). Adding detail faces is wrong.
- **Floor merge**: greedy in WMO triangle order (group, then MOVI). Seed = lowest unused walkable triangle; vertex 0 = seed's vertex 0. Grow across the polygon's own edges in order from vertex 0. Convex in XY with inward-bend tolerance sine 0.001. At most 10 vertices after dropping collinear ones. Corners within 0.08 yd of the plane. Groups stay split; doorway seams linked by MSLK like any seam. Score: 2467/3427 polygons on 16 objects (barracks 69%, walls ~90%).
- **Removed floor**: walkable face < 2 yd above → removed. "Inside a solid" (≥6 of 8 horizontal rays from +0.5 yd hit back faces) flags 35% of removed points, 1.8% of kept. Pieces with no 1.5 yd of room anywhere are dropped (14/653 kept pieces wrong). Removed area: 67% whole pieces, 27% trims (63% explained), 6% single triangles. Floor at terrain level kept except WG_Gate01 ramps (collision-only 0x08 faces whose ground is marked 0x11 but have no floor).
- **MSCN**: triangles use `(a+b+c)*0.33333` (the old "shift", scale `1-1e-5`); larger polygons use the area centroid. Computed on the final, trimmed polygon.
- **MPRL contacts**: one per (polygon, MPRR leaf). Leaf cell nearest the polygon's MSCN point. Inside polygon → that cell centre at ground height when the polygon is 0–1 yd under ground. Otherwise → perpendicular foot (unclamped) on the line of the edge the centre is furthest outside of; exists within about −1.6..+1.5 yd of ground (step height). Liquid leaves → water-surface points. Never on 0x11 leaves. 98% placed.
- **MPRR 0x11 footprint**: follows raw WMO collision triangles 0–2.5 yd over ground (98–100%), not PM4 polygons.

Relevance to A2: the MPRL contact rule explains why fallback Z is noisy — contacts are step-height samples, not a dense height field. The explicit edge-snap pass is therefore necessary for inferred tiles.

## 8e. MSCN/MSPV node visualization assessment (2026-12-05)

**Operator prompt:** "figure out how the visual 'nodes' we have for MSCN and MSVI tie in to this knowledge, and whether or not they should even be a visual toggle in the ui at all" and "consolidate and only show the different leaf types as colors, maybe?"

### What the nodes actually are (Titi-provided, §8d)

- **MSCN**: polygon centroids for triangles, area centroids for larger polygons, computed on the final trimmed polygon. Also carries connection-id portal points. It is not a mysterious scene-graph node — it is derived geometry from the same surfaces the overlay already draws.
- **MSPV**: wall/step vertices reached via MSPI from MSLK links. Also derived geometry from the same surfaces.

### Assessment

Both node streams are **derivable from the PM4 surface data already drawn**. They are not independent observations. As standalone cube toggles they produce a field of identical markers that hides the geometry underneath — the same problem already documented for `ShowPm4PlacementZForAllObjects` in `Pm4OverlayScene.cs`.

Recommendation: remove the standalone MSCN/MSPV node toggles from the default UI. Keep the underlying data available for selection and cross-tile stitching (Spec 301/303), but do not render it as a separate cube layer. The operator's "consolidate and only show the different leaf types as colors" direction is the better visual: the MPRR leaf classification already encodes walkable / steep / object-covered / liquid, and the overlay shader already does this.

### UI change made

- Removed the "Mirror PM4 N/S" toggle (`Pm4FlipAllObjectsY`) — decode is verified, no longer needed.
- MSCN/MSPV node toggles retained pending operator confirmation of this assessment; no data path removed.

## 8f. Titi findings → concrete decoder/writer changes (2026-12-05)

**Operator directives:** "let's use the research we learned from Titi to enhance our decoder and make things look perfect in the ADT writer for that PM4 terrain mesh data." and "the MPRL footprints are 'holes' for the map chunks to be flagged properly". Titi: "working on regenerating the convex polygons, floor cuts etc".

### Mapping

| Titi finding | Current code | Required change |
|---|---|---|
| MPRL contacts are step-height samples within about −1.6..+1.5 yd of ground, one per (polygon, MPRR leaf) | `HybridTerrainHeightResolver.FromFallback` treats every MPRL point as a ground sample with a 24-yard influence radius | Filter liquid-surface contacts and 0x11-leaf contacts; bound residual to ±1.6 yd |
| Liquid leaves → water-surface points, never ground Z | Same resolver treats them as ground | Exclude liquid-leaf contacts from ground Z |
| Never on 0x11 leaves | Same resolver treats them as ground | Exclude 0x11-leaf contacts |
| MPRR 0x11 footprint follows WMO collision triangles 0–2.5 yd over ground | `Pm4AdtTerrainExporter` writes `HoleMask = source.HoleMask` (always 0 from blank) | **No hole flagging.** Operator corrected: MPRL contacts are ground contact points where an object passes through the mesh, not holes. Record as reference data in the manifest. |
| Walkable = normal.z ≥ cos(53°) = 0.601815 | `MprrTerrainGrid.SteepNormalZThreshold = 0.6018f` | Already aligned; no change |
| MSCN = centroids on final trimmed polygon; convex polygon / floor-cut regeneration | Not implemented | Titi is working on it; record as open research, do not fabricate |

### Bounded first slice

Implement the MPRL contact filtering and the 0x11 hole flagging. Leave convex polygon / floor-cut regeneration open pending Titi's result — it is a separate decode problem and must not be guessed.

## 8g. MPRL footprints as object bounding boxes (2026-12-05, operator hypothesis)

**Operator wording:** "you can build an m2 object bounding box selection from the mprl footprint and the m2 data nearest the center of the footprint data, pretty reliably, I think, and perhaps there's something that indexes the two together so the m2 data is matched to mprl footprint data, as its 'object bounding box' for m2 data, at the least. I did see that footprint data exists for WMO's as well, so this may be part of the same 'object selection' or 'object outline' system for storing the collections of surfaces as objects."

Hypothesis: MPRL footprint centroid + nearest M2 placement gives a reliable object bounding-box selection; the same mechanism may cover WMOs, suggesting a shared object-selection/outline system. This is a research direction, not an established decode. It connects to the yellow-splotch → M2-bucket question in §8b and the M2 anchoring work in US3. Record for a future bounded probe; do not implement without a spec amendment.

## 9. Operator-Owned Gates

Live viewer visual proof, real-client witnessing, GPU/training runs, broad harvests and release actions remain operator-owned (spec assumptions and boundaries; AGENTS.md §5, §9.2). Spec 304 retains T073 live timing ownership; this spec references that receipt rather than duplicating it.
