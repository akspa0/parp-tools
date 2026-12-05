# Implementation Plan: PM4 Field Investigation and Terrain Regeneration

**Branch**: `305-pm4-investigation-regeneration` | **Date**: 2026-12-05 | **Spec**: [`spec.md`](spec.md)

**Input**: Feature specification from [`spec.md`](spec.md), quality gate from [`checklists/requirements.md`](checklists/requirements.md), and the Spec 304 terrain/export receipts named in the spec's evidence section.

**Status**: Planning complete. Every phase below awaits explicit operator selection before implementation starts (spec status: "implementation pending operator selection"; AGENTS.md §9.1).

---

## Summary

Investigate the coarse-looking PM4 terrain at screenshot tile `33_38`, test whether PM4 carries additional packed ground detail and M2 placement bases, and ground any regeneration or model training in decoded, attributable data. The work is ordered so that each claim is measured before it is used:

1. **Phase 0 — Source and topology receipt (US1, FR-001/FR-002, SC-001):** Identify which surface actually supplies the visible slope at `33_38` and at the `14_50` (native ADT), `42_49` (WDL fallback) and `13_28` (no-object-geometry) controls. Record camera and layer state, PM4/file/viewer coordinates, selected paths or archive members and digests, native and fallback support, and mesh counts. Keep research inspection outside frame maintenance and reference Spec 304 T073 for live acceptance.
2. **Phase 1 — Packed and nested field hypotheses (US2, FR-003/FR-004, SC-002):** Register a bounded hypothesis set over known PM4 fields and geometry. Trace each candidate from byte/bit range through owning records to spatial support, then test it against untouched ADT elevations, existing fallback heights, and location/water/object/spatial negative controls. Promote only repeatable elevation decodes; track predictive-only value as inferred.
3. **Phase 2 — M2 placement bases and recoverable attributes (US3, FR-005, SC-003):** Compare exact class masks, class-3 surfaces and contact geometry to authenticated ADT placements, including isolated, overlapping, changed and absent-M2 examples. Report cell-level and instance-level metrics with separate denominators, and evaluate staged placement proposals independently of terrain learning while preserving the existing object pipeline owners.
4. **Phase 3 — Reproducible dataset (US4, FR-006, SC-004):** Assemble a bounded real-fixture dataset with content-derived sample IDs, exact source identities and roles, coordinate transforms, availability masks and authored labels. Freeze group, halo and lineage assignments before feature selection, fitting or retrieval, and audit for zero forbidden target dependencies.
5. **Phase 4 — Bounded regeneration models (US5, FR-007/FR-008, SC-005/SC-006):** On a frozen cohort with companion terrain withheld, compare source WDL, WDL plus admissible PM4 contacts, and a PM4-conditioned residual against their controls on common grouped holdouts. Start training only after the data and deterministic baseline gates pass and the operator authorizes the run. Stage at most one supported candidate for native ADT readback and seam verification, kept separate from source files.
6. **Phase 5 — Documentation sync and operator gates:** Record dispositions, unresolved cases and operator-owned proof in the spec evidence directory and the existing PM4 reference docs. Live viewer, real-client, GPU/training and release actions remain operator-owned (spec assumptions and boundaries).

---

## Technical Context

**Language/Version**: C# / `.NET 10` (`net10.0` / `net10.0-windows`, solution `wow-viewer/WowViewer.slnx`) for readers, probes, owned services and CLI; Python 3.11 via `uv` for dataset assembly and bounded model work under `wow-viewer/data-harvester/`.

**Primary Dependencies**: `WowViewer.Core`, `WowViewer.Core.IO`, `WowViewer.Core.PM4`, `WowViewer.Core.Editor`, `WowViewer.Core.Runtime`, `Silk.NET.OpenGL`, `ImGui.NET`, `SharedUiWidgets`; `WowViewer.Tool.Inspect` for read-only probes; `pytest`/`numpy`/`zarr` in the `data-harvester` `uv` environment. No new runtime dependency is assumed.

**Storage**: Loose real fixtures (`.pm4`, `.pd4`, `.adt`, `.wdt`, `.wdl`, `.wl*`) under the repository's existing test-data and operator-configured source roots; no MPQ/CASC writes. Reports, manifests, split manifests and staged exports are written only under `wow-viewer/specs/305-pm4-investigation-regeneration/evidence/` or a project-managed output root (AGENTS.md §9.3).

**Testing**: `xUnit` across `WowViewer.Core.Tests`, `WowViewer.Core.PM4.Tests` and `WowViewer.Core.Editor.Tests`; `pytest` under `wow-viewer/data-harvester/`; UI registry verification via `wow-viewer/eng/ui/Verify-UiReference.ps1` if any control is added; real-fixture CLI probes via `WowViewer.Tool.Inspect`.

**Target Platform**: Windows (`net10.0-windows`) and cross-platform `.NET 10` viewer/CLI builds; commands handed to the operator are PowerShell 7 compatible (AGENTS.md §5).

**Project Type**: Modular multi-library .NET desktop 3D world viewer with a CLI inspector suite and a sibling Python dataset/model workspace.

**Performance Goals**: Research inspection must not enter frame maintenance; the Spec 304 PM4 Terrain draw pass and its T073 ownership are unchanged. Probes and dataset assembly are bounded offline runs. No FPS, GPU or training-time claim is made from compilation or unit tests.

**Constraints**:
- Implement exactly the named spec text; believed omissions are proposed as dated amendments and await operator approval before code (AGENTS.md §9.1).
- `[x]` requires a §9.2 receipt: files changed, exact commands and exit status, and a criterion→real-output evidence table. Build/test output alone never proves runtime, visual or data behavior.
- Zero new members in `WorldScene` or `ViewerApp`; no source file above ~2,000 lines; new behavior lives in owned services (AGENTS.md §10).
- Existing MPQ/ADT/WMO/M2/MDX readers and `AlphaWdtWriter.cs` stay unmodified; Alpha and Standard terrain adapters stay separate (AGENTS.md §4).
- `gillijimproject_refactor/` is read-only reference code. No machine-local client paths in source, portable tests or docs (AGENTS.md §5).
- Spec 304 retains rendering and format-fix ownership; Spec 279 retains the format claim ledger; Spec 270 owns placement matching and restoration; Epic 254 owns production dataset and model integration (spec assumptions and boundaries).
- Terrain regeneration is the training target. M2 results feed an offline proposal evaluation only; asset creation, authored placement writes, whole-map propagation and runtime deployment are outside this spec.

---

## Constitution Check

*GATE: Must pass before Phase 0 and be re-checked after Phase 1 design.*

| Rule / Principle | Compliance Strategy in Spec 305 | Status |
|---|---|---|
| **I. Repo Independence** | All code and artifacts stay inside `wow-viewer/src/`, `tools/`, `tests/`, `data-harvester/` and the spec evidence directory. `gillijimproject_refactor/` is never modified or referenced at compile time. | PASS |
| **II. Library-First** | Source receipts, hypothesis traces, footprint measurements and dataset manifests are owned services/models in `WowViewer.Core.IO`/`WowViewer.Core.PM4`; the viewer keeps only existing rendering adapters. Python dataset/model code stays under `data-harvester/src/harvester/`. | PASS |
| **III. Real-Data Validation** | Every claim is measured on the named real fixtures (`33_38`, `14_50`, `42_49`, `13_28`) with held-out regions, shuffled/negative controls and untouched ADT elevations as reference. Unsupported, inconclusive and negative results are retained, not hidden. | PASS |
| **IV. Model Architecture & Signal Discipline** | Each hypothesis and each method reports its own support, coverage and disposition. Training starts only after data and deterministic baseline gates pass and the operator authorizes the run; shuffled-PM4 control must not retain a gain. | PASS |
| **VI. No Hardcoded Client Paths** | Fixture and source roots come from CLI/env or repo-relative paths; tests skip gracefully when a source is absent. No machine-local drive/root literals in source or docs. | PASS |
| **VII. Blizzard Containers Read-Only** | Inputs are loose files and configured archive members read through existing readers. Any staged export is a copied test output under a project-managed root; no MPQ/CASC write. | PASS |
| **`AGENTS.md §4` Frozen Readers** | Zero edits to `MpqArchiveCatalog.cs`, `NativeMpqService.cs`, ADT/WMO/M2/MDX readers, or `AlphaWdtWriter.cs`. New probes consume existing readers. | PASS |
| **`AGENTS.md §9` Governance** | Operator selection before each phase's code; §9.2 receipt per completed phase; §9.3 repo-contained artifacts; spec text kept in sync with implementation. | PASS |
| **`AGENTS.md §10` God-Class Freeze** | No new `WorldScene`/`ViewerApp` members; all new behavior in owned services; files kept under ~2,000 lines. | PASS |
| **`AGENTS.md §11` UI Standardization** | No new UI surface is required by this spec. If a control is added later it must use `SharedUiWidgets` and register in `ui-controls.json`. | PASS |

---

## Project Structure

### Documentation (Spec 305)

```text
wow-viewer/specs/305-pm4-investigation-regeneration/
├── spec.md                      # User stories US1–US5, FR-001..FR-008, SC-001..SC-006
├── plan.md                      # This architecture and phased roadmap
├── checklists/
│   └── requirements.md          # SpecKit quality gate (all checks green 2026-12-05)
├── research.md                  # Fixture inventory, coordinate frames, control design (authored 2026-12-05)
├── data-model.md                # Key entity contracts and availability-mask schema (authored 2026-12-05)
├── tasks.md                     # Dependency-ordered tasks with §9.2 receipts (authored 2026-12-05)
└── evidence/                    # [CREATE] Phase receipts, manifests, split manifests, staged readback
```

### Source Code File Map (Target Owned Services & Modules)

```text
wow-viewer/src/core/
├── WowViewer.Core.IO/
│   └── PM4Terrain/                       # Existing: MprrTerrainGrid.cs, HybridTerrainHeightResolver.cs,
│                                         # Pm4AdtTerrainExporter.cs — reused, not modified unless a
│                                         # proven format bug is opened under a separate spec
│   └── PM4Investigation/                 # [NEW] SourceAsset/TileWitness receipt models and writer
├── WowViewer.Core.PM4/
│   ├── Research/                         # Existing probes to extend/read: Pm4MprrAnalyzer.cs,
│   │                                     # Pm4FieldDomainProbe.cs, Pm4FieldSemanticsProbe.cs,
│   │                                     # Pm4PlacementGroundTruthProbe.cs, Pm4Phase0ForensicProbe.cs
│   │                                     # [NEW] FieldHypothesis/FieldObservation trace service
│   ├── Footprint/                        # Existing: Pm4FootprintExtruder.cs, Pm4GeometricShapeDescriptor.cs
│   │                                     # [NEW] PlacementEvidence measurement service
│   ├── Matching/                         # Existing: Pm4AssetMatchScorer.cs, Pm4ObjectSegmentBuilder.cs,
│   │                                     # Pm4ShapeMatchAnalysisService.cs — proposal evaluation only
│   └── Models/                           # DatasetTile, ExperimentRun, RegenerationArtifact contracts
├── WowViewer.Core.Editor/                # Existing placement/terrain restoration owners stay untouched

wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/
├── Pm4OverlayScene.cs                    # Existing; no new members
└── Services/                             # Existing: Pm4TerrainOverlayService.cs, Pm4OverlayMeshRenderer.cs,
                                          # Pm4CompoundObjectService.cs, Pm4ObjectOverlaySet.cs,
                                          # Pm4TerrainOverlayRenderer.cs, Pm4TerrainTileMesh.cs
                                          # Read-only source for Phase 0 mesh identification

wow-viewer/tools/inspect/WowViewer.Tool.Inspect/
├── Program.cs                            # Thin CLI wrappers only
├── Phase0ForensicCommandSupport.cs       # Existing read-only probe pattern
├── Pm4AdtTerrainCommandSupport.cs        # Existing export pattern
└── [NEW] Pm4InvestigationCommandSupport.cs  # Receipt, hypothesis, footprint and dataset commands

wow-viewer/data-harvester/
├── src/harvester/                        # [NEW] dataset assembly, split/leakage audit, bounded models
├── tests/                                # [NEW] pytest coverage for dataset and audit contracts
└── pyproject.toml                        # Existing uv environment; no new global install

wow-viewer/tests/
├── WowViewer.Core.Tests/                 # Receipt, hypothesis and dataset contract tests
└── WowViewer.Core.PM4.Tests/             # Footprint and proposal-evaluation tests
```

**Structure Decision**: Reuse the existing layered .NET layout and the `data-harvester` `uv` workspace. New C# behavior lives in owned services under `WowViewer.Core.IO`/`WowViewer.Core.PM4` with thin `inspect` wrappers; new Python behavior lives under `data-harvester/src/harvester/`. No new project, no god-class members, and no changes to working format readers.

---

## Phased Execution Roadmap & Verification Gates

Each phase is gated on explicit operator selection before code starts and on a §9.2 receipt before its tasks are checked.

- **Phase 0 — Source and topology receipt (`FR-001`, `FR-002`, `SC-001`).** Produce a source/topology receipt for `33_38` and the `14_50`, `42_49`, `13_28` controls: camera and layer state, PM4/file/viewer coordinates, selected paths or archive members and digests, native and fallback support, and mesh counts. Identify the actual submitted mesh and hole mask, including the 512×512 MPRR class grid versus the 17×17 outer plus 16×16 inner fallback lattice and the 1,024-triangle case. Retain source sample density and missing-height masks on resample/export. **Gate:** fixed-camera isolated passes identify the visible terrain or record a missing-input condition; native and fallback counts match the selected topology; `evidence/phase0-source-topology-receipt.md`; zero frame-maintenance inspection; Spec 304 T073 remains the live-acceptance owner.

- **Phase 1 — Packed and nested field hypotheses (`FR-003`, `FR-004`, `SC-002`).** Register a bounded hypothesis set over known PM4 fields and geometry. For each candidate record exact byte/bit ranges, owning records, interpretation and unresolved cases; follow its connections to spatial support; test against untouched ADT elevations, existing fallback heights, and controls for location, water, object geometry and spatial structure. Measure direct PM4 elevation support separately from incremental value over WDL or admissible MPRL contacts. **Gate:** every registered hypothesis has real-fixture, held-out and negative-control results with explicit sample support and disposition; any accepted elevation decode has repeatable units, position and absolute Z on held-out heights; predictive-only results are marked inferred; `evidence/phase1-field-hypotheses-receipt.md`.

- **Phase 2 — M2 placement bases and recoverable attributes (`FR-005`, `SC-003`).** Compare exact class masks, class-3 surfaces and contact geometry to authenticated MDDF/MODF placements, including isolated, overlapping, changed and absent-M2 examples. Keep cell overlap and instance correspondence on separate denominators with WMO, missing-object, ambiguity and changed-bake controls. Evaluate staged placement proposals with authorized inputs, reporting footprint, anchor, asset and transform evidence separately and allowing abstention. **Gate:** cell-level precision/recall/overlap and instance-level precision/recall/abstention coverage for all eligible labeled placements in each cohort; transform and identity errors only where a verified match exists; placements with no visible footprint are accounted for; `evidence/phase2-m2-footprint-receipt.md`; existing object pipeline owners unchanged.

- **Phase 3 — Reproducible dataset (`FR-006`, `SC-004`).** Assemble a bounded real-fixture dataset with content-derived sample IDs, exact source identities and roles, coordinate transforms, availability masks and authored labels. Freeze group, halo and lineage assignments before feature selection, fitting or retrieval. Require explicit admission for investigated signals. **Gate:** recreated runs produce identical sample IDs, ordered split manifest and input roles; leakage audit finds zero forbidden target dependencies across model inputs, split groups, retrieval sources and fitted preprocessing; missing and stale targets counted separately from scored labels; `evidence/phase3-dataset-receipt.md`.

- **Phase 4 — Bounded regeneration models (`FR-007`, `FR-008`, `SC-005`, `SC-006`).** Only after Phase 3 and deterministic baseline gates pass and the operator authorizes the run: on a frozen cohort with companion terrain withheld, compare source WDL, WDL plus admissible PM4 contacts, and one bounded PM4-conditioned residual against controls on common grouped holdouts. Score at the same valid native terrain sample positions in world yards with pre-registered limits on seam, steep and hole-edge regressions; require the shuffled-PM4 control to retain no gain. Stage at most one supported candidate through the existing ADT writer into a copied test output. **Gate:** baseline-relative elevation, slope, relief, seam error and support coverage with uncertainty and input ablations; staged output parses through the existing ADT reader with 256 MCNKs × 145 MCVT heights, normals and seam checks; original input digests unchanged; lack of admissible support blocks export; `evidence/phase4-regeneration-receipt.md`.

- **Phase 5 — Documentation sync and operator gates.** Record final dispositions, unresolved cases and operator-owned proof in the spec evidence directory; sync validated findings into `wow-viewer/docs/wowdev-wiki/pm4-pd4-draft.md` and related PM4 references without changing format claims owned by Spec 279. **Gate:** code and spec agree at session end (§9.4); operator-owned live viewer, real-client, GPU/training and release actions are listed explicitly and not claimed from headless receipts.

---

## Complexity Tracking

No constitution violations. No complexity-tracking entries are required.
