# Feature Specification — PM4 Field Investigation and Terrain Regeneration

**Feature ID** 305-pm4-investigation-regeneration  
**Created** 2026-12-05  
**Status** Planning complete, implementation pending operator selection  
**Operator input** Investigate the coarse-looking PM4 terrain, test whether PM4 contains additional packed detail and M2 placement bases, and ground regeneration and model training in the decoded data.

## Evidence entering the spec

- The operator's WoWViewer screenshot shows `development.wdt` at HUD tile `33_38` with Terrain, PM4, Doodads and WMOs enabled. The matching PM4 fixture is `development_33_38.pm4`, viewer tile `(38,33)`. The image gives a scene and camera reference. The submitted terrain mesh and loaded height source still need a receipt.
- The current overlay can draw 512×512 MPRR classification cells on either native companion ADT geometry or the 17×17 outer plus 16×16 inner fallback lattice. The confirmed optional MPRR height is for liquid surfaces. Real exports populated 280 of 280 tiles with companion ADT height data. Independent ground detail recovery is open. [Spec 304 terrain receipts](../304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase4e-independent-terrain-receipt.md), [ADT export receipt](../304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase4d-mprr-adt-terrain-receipt.md).
- The PM4 research builds on the operator's repository work and collaboration with Titi. Titi shared output from Titi's own renderer of decoded PM4. The local format reference records the renderer provenance and the current interpretation of contact records and object-covered cells. [PM4 format reference](../../docs/wowdev-wiki/pm4-pd4-draft.md).

## User Scenarios & Testing

### User Story 1 — Account for visible terrain resolution (Priority P1)

As a viewer operator, I can identify which surface supplies a visible slope and how many independent height samples support it, so I can distinguish coarse rendering from limits in the source data.

**Independent test** Use `33_38` and its resolved sources, `14_50` as the native ADT control, `42_49` as the WDL fallback control, and `13_28` as the no-object-geometry control.

1. **Given** a fixed camera and the same map revision, **when** base terrain and PM4 Terrain are isolated, **then** each recorded pass identifies its actual source, topology, classification coverage and vertex elevation provenance.
2. **Given** a fallback or missing source, **when** that tile is resampled for analysis or export, **then** the report retains source sample density and the missing-height mask alongside the output vertex count.

### User Story 2 — Test packed and nested field hypotheses (Priority P1)

As a format investigator, I can trace a candidate signal from file bytes through nested PM4 records to its spatial support, then test whether it carries repeatable ground elevation or geometry information.

**Independent test** Evaluate a small registered hypothesis set using known PM4 fields and geometry, untouched ADT elevations as reference, and matched negative controls on held-out regions.

1. **Given** a candidate packed value, index, flag or offset, **when** the probe follows its connections, **then** the report records the exact byte and bit ranges, owning records, candidate interpretation and unresolved cases.
2. **Given** a better fit to ADT elevations, **when** the candidate is tested against existing fallback heights and controls for location, water, object geometry and spatial structure, **then** the report states the supported claim, spatial coverage, uncertainty and whether the evidence supports a decode, a predictive feature or neither.

### User Story 3 — Test M2 placement bases and recoverable attributes (Priority P1)

As an investigator, I can tell which M2 placements leave measurable PM4 footprints, whether overlapping footprints can be separated, and which placement attributes the evidence supports recovering.

**Independent test** Compare exact class masks, class-3 surfaces and contact geometry to authenticated ADT placements, including isolated, overlapping, changed and absent-M2 examples.

1. **Given** verified M2 and WMO placements, **when** their projected geometry is aligned to PM4, **then** cell overlap and instance correspondence have separate denominators, with controls for WMO coverage, local density and asset size.
2. **Given** an unmatched PM4 component, **when** the existing proposal pipeline is evaluated with authorized inputs, **then** it reports candidate footprint, anchor, asset and transform evidence separately and can abstain. The result includes M2 placements that leave no detectable footprint.

### User Story 4 — Ground a reproducible dataset (Priority P2)

As a dataset builder, I can trace each sample and label to its exact build and source, hold out entire spatial and lineage groups, and tell which channels would be available on a tile with missing terrain.

**Independent test** Reproduce a bounded real-fixture dataset, verify coordinate parity and source custody, then run a split and input-role audit before fitting anything.

1. **Given** same-build and alternate terrain or placement sources, **when** the dataset is assembled, **then** each source is identified by content and assigned an explicit role and availability mask. Unmatched and changed sources retain their disposition.
2. **Given** a missing-companion evaluation, **when** inference reads a held-out tile, **then** neither its companion target nor derivatives or lineage copies of the target are available as inputs. Errors are scored only where a verified target exists.

### User Story 5 — Evaluate bounded regeneration models (Priority P3)

As a terrain researcher, I can measure how much PM4 adds to geometry reconstruction, compare deterministic and learned methods on identical tiles, and inspect a staged result with uncertainty and source provenance.

**Independent test** On a frozen cohort, withhold companion terrain from the input, compare source WDL, WDL plus admissible PM4 contacts and a PM4-conditioned residual against their controls, then read back a staged terrain export.

1. **Given** the same supported target and prior availability for every method, **when** a candidate is scored, **then** its elevation, slope, relief, seam error and support coverage are comparable to the strongest applicable baseline on held-out groups.
2. **Given** a candidate with sufficient support, **when** a copy is exported, **then** the native terrain lattice, normals and seam checks pass and the output records measured versus inferred heights. When evidence is missing, the report shows which areas are unsupported.

### Edge cases

- File-order versus viewer-order tile axes, populated swapped WDL slots, partial or stale streams, multiple build revisions and companion assets available only through a configured source.
- Terrain-only PM4, missing WDL, flat diagnostic geometry, invalid indices, chunk bounds and packed reserved or sentinel values. An unavailable observation is distinct from a valid zero.
- Cliffs, liquid surface Z, holes, terraces, edges, and small or raised contacts. Sparse collision and navigation surfaces can diverge from authored ground.
- Repeated, tiny, scaled, rotated, overlapping, cross-tile or non-colliding M2s, WMO interiors and doodads, and model changes after bake. Ambiguous cases retain provenance and uncertainty.

## Requirements

### Functional requirements

- **FR-001** Produce a source and topology receipt for the screenshot tile and controls, with camera and layer state, PM4/file/viewer coordinates, selected paths or archive members, their digests, native and fallback support, and mesh counts.
- **FR-002** Preserve independent PM4 Terrain visibility and geometry and reference the existing Spec 304 T073 receipt for its live acceptance. Keep research inspection outside frame maintenance.
- **FR-003** Register and test candidate encodings with a byte/bit trace, known layout and sentinel controls, a frozen independent validation set, and criteria for promoting or retiring each claim, including unresolved outcomes.
- **FR-004** Measure direct PM4 elevation support separately from incremental value over source WDL or admissible MPRL contacts. Keep raw observations, inferred elevations, liquids and classification independently attributable.
- **FR-005** Measure M2 footprint coverage and one-to-one placement association against authenticated placement data, with WMO, missing-object, ambiguity and changed-bake controls. Evaluate staged placement proposals independently of terrain learning and preserve the existing object pipeline owners.
- **FR-006** Produce a versioned, reproducible experiment dataset with exact source identities, coordinate transforms, availability masks and authored labels. Freeze group, halo and lineage assignments before feature selection, fitting or retrieval. Require explicit admission for investigated signals.
- **FR-007** Compare terrain baselines and one bounded residual architecture with and without PM4 on common grouped holdouts. Report unsupported strata, baseline-relative metrics, input ablations, uncertainty and data roles. Start training only after the data and deterministic baseline gates pass and the operator authorizes the run.
- **FR-008** Stage one supported terrain candidate with native ADT readback and seam evidence. Keep the result separate from source files. Record final model disposition and any unresolved live-viewer or real missing-terrain verification.

### Key entities

- **SourceAsset and TileWitness** record origin, digest, coordinate frame, layer state and mesh support.
- **FieldHypothesis and FieldObservation** connect controlled claims to the byte spans and decoded spatial support that were tested.
- **DatasetTile and PlacementEvidence** record source roles, availability, terrain labels, authenticated MDDF/MODF records and candidate associations.
- **ExperimentRun and RegenerationArtifact** record the frozen input set, scores, coverage, provenance and staged output.

## Success criteria

- **SC-001** Every first-pass control has a reproducible source trace. A fixed-camera pair of isolated passes identifies the terrain visible at `33_38`, or a recorded missing-input condition explains why a pass produces no mesh. Native and fallback counts match the selected topology, evaluated against the actual submitted mesh and hole mask. Spec 304 retains live timing ownership.
- **SC-002** Every registered hypothesis has real fixture, held-out and negative-control results with explicit sample support and disposition. Any accepted elevation decode has repeatable units, position and absolute Z evidence on held-out heights. A predictive-only result has held-out incremental value and is tracked as inferred.
- **SC-003** Report cell-level precision, recall and overlap plus instance-level precision, recall and abstention coverage for all eligible labeled placements in each cohort. Report candidate transform and identity errors only where a verified placement and match exist, and account for the eligible placements with no visible footprint.
- **SC-004** Recreated fixture runs produce the same content-derived sample IDs, ordered split manifest and input roles. The leakage audit finds zero forbidden target dependencies across model inputs, split groups, retrieval sources and fitted preprocessing. Missing and stale targets are counted separately from scored labels.
- **SC-005** Score each method at the same valid native terrain sample positions in world yards. A promoted PM4-conditioned candidate must improve on the strongest applicable deterministic method and its matched PM4-free model on grouped holdout error, with pre-registered limits on seam, steep and hole-edge regressions and no gain retained by the shuffled-PM4 control. Record inconclusive or negative results against the same metrics.
- **SC-006** One supported staged output parses through the existing ADT reader, preserves the expected 256 MCNKs with 145 MCVT heights per chunk and reports shared-edge, normal and hole verification after readback. The original inputs retain their recorded digests. A lack of admissible support blocks export of that candidate.

## Assumptions and boundaries

- The first pass uses a bounded real-fixture cohort. Broader harvests, GPU and training jobs, and live client witnessing are operator-owned. A planning or headless receipt supports only its recorded layer.
- Spec 304 retains rendering and format-fix ownership. Spec 279 retains the format claim ledger, Spec 270 owns placement matching and restoration, and Epic 254 owns production dataset and model integration.
- Terrain regeneration is the training target here. M2 results feed an offline proposal evaluation and can ground a later placement-model decision. Asset creation, authored placement writes, whole-map propagation and runtime deployment are outside this spec.
- Existing readers and archive inputs remain read-only. Preserve the standard and Alpha terrain adapters and use the existing writer for copied test output.

---

## Amendment A1 — Non-clipping overlay, MPRR interpolation and steep/shadow refiner (2026-12-05)

**Operator-originated wording (verbatim, 2026-12-05):**
> "Let's improve the overlay so it doesnt clip the terrain data, just overlays it. Also, it's pretty obvious that we need to further interpolate the mesh data, if we can, from the raw mprr data, and, the 'steep' data is a great bit of data that we didn't have before that correlates with the terrain shadow data signal that we've been trying to isolate. That's this data, literally. We should be able to build a refiner model that upscales the mesh data from this point, and reconstructs what is missing, fully."

**Operator clarification (2026-12-05):** the overlay must be "always-on-top translucent classification: disable depth test so the MPRR grid draws over every surface regardless of depth, with lower alpha so terrain detail stays visible".

**Operator visual evidence (2026-12-05):** yellow MPRR splotches appear under placed M2 objects; these are `IsObjectCovered` cells (bit `0x10`) whose MPRL contacts anchor the doodad. Recorded in [`research.md §8b`](research.md).

### Added scope

- **A1.1 Non-clipping overlay.** The PM4 Terrain classification draws on top of the base terrain with depth test disabled and low alpha. It annotates rather than replaces the surface. Rendering ownership stays with Spec 304; this amendment records the operator-selected behaviour.
- **A1.2 MPRR-driven interpolation.** Register and test interpolation of the reconstructed height field from raw MPRR classification and steep cells. MPRR has no ground Z; any interpolated elevation is inferred and must be labelled as such against native ADT heights.
- **A1.3 Steep↔shadow hypothesis.** Register the operator's claim that MPRR steep cells are the terrain-shadow signal previously sought. Test correlation against the existing minimap shadow / MCCV shadow corpora with held-out tiles and shuffled controls. A claim is promoted only with held-out evidence.
- **A1.4 Bounded refiner.** Design a refiner that upsamples the coarse mesh using MPRR class + steep channels and reconstructs unsupported regions. Training and GPU runs remain operator-owned (FR-007); this amendment authorizes design and deterministic baselines only.

### Boundaries

- No frozen reader changes; no new `WorldScene`/`ViewerApp` members; no source file above ~2,000 lines.
- Format claims remain Spec 279's ownership; this amendment records operator evidence, not a new decode.
- Live visual proof remains operator-owned; headless receipts never claim visual or runtime behaviour.

---

## Amendment A2 — Regenerate WDT/ADT/WDL from PM4 terrain (2026-12-05)

**Operator-originated wording (verbatim, 2026-12-05):**
> "we have pm4 tiles for tiles the WDT does not have tiles for, there are mis-matches, which is why we want to regen the WDT based on the terrain that the PM4 provides/has data for. We need something that samples the PM4 terrain data and converts it into xyz terrain mesh data and exports that to a proper LK ADT + WDT + WDL folder, with any existing data we have to patch the gaps"

### Added scope

- **A2.1** Sample PM4 terrain (MPRR classification + steep + MPRL contacts + donor/WDL fallback) into XYZ terrain mesh data for every PM4 tile, including tiles absent from the source WDT.
- **A2.2** Export a proper LK ADT + WDT + WDL folder from that sampled mesh. Reuse the existing `Pm4AdtTerrainExporter` and `LkAdtWriter` for ADTs; add WDT tile registration and WDL lattice synthesis.
- **A2.3** Patch gaps from existing data: where a companion ADT/WDL/WDT tile exists, prefer its real heights and carry its provenance; where it does not, use the PM4-derived mesh and label the sample inferred.
- **A2.4** Record a manifest of source roles, digests, and which tiles were regenerated vs patched.

### Boundaries

- Existing readers stay read-only; `LkAdtWriter` and `AlphaWdtWriter` are reused, not modified unless a proven compatibility bug is opened separately.
- Output is a copied test/regeneration folder under a project-managed root; source files are never overwritten.
- No claim that regenerated terrain is client-authentic; provenance distinguishes measured from inferred samples.
- The steep↔shadow correlation probe (A1.3) remains blocked on tiles whose WDT has no entry — exactly the mismatch this amendment addresses.

---

## Amendment A3 — Titi-derived decoder refinements (2026-12-05)

**Operator-originated wording (verbatim, 2026-12-05):**
> "let's use the research we learned from Titi to enhance our decoder and make things look perfect in the ADT writer for that PM4 terrain mesh data."
> Titi: "working on regenerating the convex polygons, floor cuts etc"

**Operator correction (2026-12-05):** the MPRL footprints are **ground contact points**, not holes. Do not flag holes for that data.

### Added scope

- **A3.1** Filter MPRL contacts in `HybridTerrainHeightResolver.FromFallback`: exclude liquid-surface contacts and 0x11-leaf contacts from ground Z; bound the remaining step-height residual to ±1.6 yd.
- **A3.2** Record MPRL contacts as ground contact points in the terrain manifest — never as holes. The operator explicitly corrected this: they are reference data for where an object passes through the terrain mesh, and are likely the only data anchoring an M2 to a batch of PM4 data if the yellow-splotch → M2-bucket mapping is not yet resolved.
- **A3.3** Record convex polygon / floor-cut regeneration as open research pending Titi's result. Do not fabricate a decode.

### Boundaries

- Titi-provided findings are external evidence, not Ghidra-derived. No machine-local paths in docs.
- Walkable threshold `normal.z >= 0.601815` is already aligned; no change.
- No runtime, visual or client-authentic claim from headless receipts.
