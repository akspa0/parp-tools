# Tasks: PM4 Format Comprehension and Evidence-Based Reference

**Input**: [spec.md](spec.md), [plan.md](plan.md), [research.md](research.md),
[data-model.md](data-model.md), [evidence contract](contracts/evidence-contract.md).

**Rule**: One validated phase at a time; every checked task needs a receipt containing files,
exact commands/status and criterion → real evidence. A research outcome can be inconclusive.

## Phase 0 — US1: Current reference (Gate R0)

- [x] T001 [US1] Audit all 16 parsed PM4 chunk signatures/raw fields against unchanged reader/models;
  inventory stale assertions in the old draft and adopt the Spec 270 evidence links.
- [x] T002 [US1] Write `docs/research/pm4-format-reference.md`: overview, confidence legend,
  structure/relationships, every supported layout, implications and complete unknown register.
- [x] T003 [US1] Route the old PM4/PD4 wiki draft and epic/status/triage to the new reference/spec,
  retaining old research as history rather than competing current authority.
- [x] T004 [US1] Validate chunk/field/evidence/local-link coverage and write the Phase 0 receipt.
- [x] T005 [US1] Synchronize live memory-bank handoff; certify Gate R0 only after the receipt exists.

T001–T005 receipt: [phase-0-reference-2026-10-20.md](evidence/phase-0-reference-2026-10-20.md).
**Gate R0 passed:** source/evidence-backed reference and continuity are validated; no full-decode claim.

## Phase 1 — US2: Raw link +0x04 experiment (Gate R1)

- [x] T010 [US2] Add `src/core/WowViewer.Core.PM4/Research/Pm4FieldDomainProbe.cs` and
  `tests/WowViewer.Core.PM4.Tests/Pm4FieldDomainProbeTests.cs` for explicit index/reverse-link
  alternatives with true/wrong-domain/missing-target controls. Requires Gate R0.
- [x] T011 [US2] Add a thin runner under this spec's `evidence/field-domain-probe/`; capture same-byte
  hashes and compact chunk/header/version inventory, not a large decoded-data export.
- [x] T012 [US2] Run focused controls and bounded full-map probe; report range fits separately from
  back-reference evidence and retain all incomplete/absent target cases.
- [x] T013 [US2] Update reference/research ledger with the supported/refuted/inconclusive result and
  exact receipt; certify Gate R1 without requiring a positive semantic discovery.

T010–T013 receipt: [phase-1-raw-04-2026-10-20.md](evidence/phase-1-raw-04-2026-10-20.md).
**Gate R1 passed:** general reverse-link-pointer hypothesis rejected; several range domains fit,
so meaning remains unknown. Phase 2 is planned, not certified or started by this checkbox.

## Phase 2 — US2: Authored-point/reference layer (Gate R2)

- [x] T020 [US2] Select and specify one next point/reference concern from the unknown register after
  Gate R1; give exact read/write scope, control and validation commands before coding.
  Receipt: [sub-step 2A](evidence/phase-2a-edge-ordinal-2026-10-20.md).
- [ ] T021 [US2] Test MSCN/MPRL point-domain/coordinate relationships against the addressed graph,
  with rival domains/axes; do not assume their legacy aliases identify editor path nodes.
  Active bounded sub-step 2A: `Pm4PointReferenceProbe` point/segment and independent subtype-edge
  controls, defined in plan.md. Completing 2A does not check all point-layer questions or Gate R2.
- [x] T021A [US2] Complete source-edge ordinal/point-candidate sub-step 2A with full-map spatial
  controls and auxiliary-geometry follow-up. [Receipt](evidence/phase-2a-edge-ordinal-2026-10-20.md).
- [x] T021B [US2] Test +0x04 reciprocal-edge value/reuse alternatives in selected sub-step 2B,
  independently resolving reverse records and retaining ambiguous/missing targets; see plan.md.
  [Receipt](evidence/phase-2b-edge-identity-2026-10-20.md): not a unique edge ID (889,594 reused
  values); type-1 reciprocal records share the value 98.92%, type 17 100%.
- [x] T021C [US2] Test MPRL/MPRR as the authored path-node layer.
  [Receipt](evidence/phase-3-path-nodes-2026-10-20.md): MPRL 178,588 points, 99.4% inside the mesh,
  `Unk02 = −1` and `Unk06 = 0x8000` constant; MPRR 17,150,640 records is a spatial grid, not an
  MPRL edge list (39.5%/62.4% in range), with `4k+3` run lengths and a `(0, 0x0300)` terminator.
- [x] T022 [US2] Test MPRR record/run relationships in a separately validated sub-step.
  [Receipt](evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md): MPRR leaves are variable-size
  power-of-two squares (1..32) in a 256-root adaptive quadtree; all four fixtures partition the
  512x512 grid exactly once; small leaves correlate with steep donor normals on 14_50 (57.98x,
  shuffled control −0.0001). No companion ADT for 33_38/42_49, so that correlation stays U there.
- [ ] T023 [US2] Operator supplies/locates the relevant editor screenshots; verify any proposed
  authored-node correspondence, or leave that visual criterion explicitly unresolved.
- [ ] T024 [US2] Write per-question real-data receipts and update the reference before Gate R2.

## Phase 3 — US2: Auxiliary meanings and M2 ownership (Gate R3)

- [ ] T030 [US2] Select remaining header/plane/raw-word/auxiliary-state questions individually and
  define discriminating tests using the reference unknown register.
- [x] T030A [US2] Analyze all eight MSHD words across the complete map.
  [Receipt](evidence/phase-3-mshd-2026-10-20.md): five words always zero; Field00/08 correlate with
  Mdbh at ~0.76–0.79; exact meaning remains U.
- [x] T030B [US2] Test the shared multi-tile-rectangle hypothesis for `MSHD._0x00`/`_0x04`/`_0x08`
  (coverage-gap Q02, rank 2) with shuffled-group, random-rectangle and zero-byte controls plus the
  `b=1` no-geometry and `r=0.72` MSVT-span arms. Read-only `inspect pm4 mshd-rectangle` probe, 10/10
  focused tests, build 0 errors. [Receipt](evidence/phase-2g-mshd-rectangle-2026-12-06.md):
  **Partially answered** — all three documented positive groups reproduce bit-exactly; fit `0.9019`
  vs shuffled `0.7370` and random `0.4977`; rival (c) Mdbh-count refuted under that metric; rival (b)
  clamped geometry spans not excluded, so exact semantic origin stays U. No runtime/visual proof.
- [x] T030C [US2] Decide whether the shared MSHD rectangle is STORED or COMPUTED from geometry
  (Q02 follow-up, harness `next`): read-only `inspect pm4 mshd-rectangle-origin` probe with wrong-group
  and shuffled-label controls, companion-ADT MODF extents and cross-axis reconciliation. 8/8 focused
  tests, build 0 errors. [Receipt](evidence/phase-2i-mshd-rectangle-origin-2026-12-06.md):
  **Partially answered, leaning COMPUTED** — STORED refuted in three tested forms; COMPUTED supported
  for MSVT/MSCN/ADT-MODF (`r=0.9776/0.9776/0.8471`, wrong-group separation 3.3–13×, median margin
  `+28.53 yd`); three cross-axis correlations reconciled as shared-geometry effects. Exact origin U;
  no runtime/visual proof.
- [x] T030D [US2] Test `MSUR._0x1c` placement-Z with equal-elevation and scaled counterexamples
  (Q05, harness `next`): read-only `inspect pm4 msur-placement-z` probe with 3×3-tile MODF/MDDF
  matching, bit-0x04 liquid floors and shuffled/wrong-tile controls. 6/6 focused tests, build 0 errors.
  [Receipt](evidence/phase-2j-msur-placement-z-2026-12-06.md): **Partially answered** — placement Z
  strongly supported (`1052/1066 = 0.9869` bit-exact placement-object arm, `920/993 = 0.9265` grouped,
  shuffled control `1/993 = 0.0010`); bit-0x04 liquid-height reading supported on a small population.
  Build-drift rival untested (operator-owned); no runtime/visual proof.
- [ ] T031 [US2] Test proposed M2 ownership separators against independently authored Museum
  copies/transforms/scales, including merged/equal-value counterexamples and false controls.
- [x] T031A [US2] Test the M2/WMO surface partition against authored `_obj0.adt` placements
  (MDDF/MODF) across the complete map. [Receipt](evidence/phase-3-placement-ground-truth-2026-10-20.md):
  `Ck24Type == 0` / `GroupKey == 3` selects 14,489 M2-only surfaces vs 57 WMO-only; the zero bucket
  is the M2 class, not a per-object identity.
- [x] T031B [US2] Test whether the M2 bucket splits into per-object pieces by topology, vertex
  ranges, MSUR order, Padding, +0x18, Normal, Height or GroupObjectId.
  [Receipt](evidence/phase-3-m2-partition-2026-10-20.md): **negative** — 2,000 mixed-model
  components, 6,576 placements share vertices, 9,570 overlapping MSUR ranges, Padding always 0,
  7,315 placements multi-GroupObjectId. Per-object M2 ownership remains U.
- [x] T032A [US2] Test the "34.4% unlinked MSLK" claim (coverage-gap Q19, rank 3) with six explicit
  adjacency-component metrics, union-find components and named positive/negative controls. Read-only
  `inspect pm4 mslk-adjacency` probe, 6/6 focused tests, build 0 errors.
  [Receipt](evidence/phase-2h-mslk-adjacency-component-2026-12-06.md): **Refuted** for the 34.4% claim
  (not reproducible under any metric; upstream retracts it; plausible origin is a per-tile polygon-level
  maximum); metric definition and one-way classification **Resolved** (1,417 = 1,114 absent-target +
  301 metric-definition + 2 genuine asymmetry). No runtime/visual proof.
- [ ] T032 [US2] Record source-build/subset limits, failures and supported relationships; no field
  is called a global object ID without independent identity evidence.

## Phase 4 — US3: Evidence-gated consumer integration (Gate R4)

- [x] T040 [US3] Produce exact viewer/matching consumer proposals tied to verified claims and baseline
  receipts; operator approves each particular behavior change before implementation.
  [Receipt](evidence/phase-4-model-prior-2026-10-20.md): proposal = feed the measured object-group →
  model join into `Pm4AssetMatchScorer` as an opt-in prior; operator approved by directing the next
  bounded step.
- [x] T041 [US3] Implement one approved owned-service/adapter slice with regression coverage, preserving
  unrelated behavior and the existing WMO baseline.
  [Receipt](evidence/phase-4-model-prior-2026-10-20.md): `modelPriors` is optional and defaults to
  `null`; `priorBonus` is 0 on the default path; 5/5 scorer tests pass, including the new
  tie-break test.
- [x] T043 [US3] Rewrite the PM4 reference top to bottom as a single consolidated document of truth.
  [Receipt](evidence/phase-4-model-prior-2026-10-20.md): 717 → ~475 lines, one unknown register
  (U01–U17), refuted claims retained only as load-bearing negatives.
- [ ] T042 [US3] Operator provides real viewer/matching evidence; keep runtime/accuracy criteria open
  until satisfied. Update reference, receipts and continuity in the same pass.

## Dependencies and safe parallelism

T001 can use disjoint read-only source and stale-document reviews. T002–T005 are ordered behind
that inventory. Phase 1 cannot start before Gate R0. Later phases are gated, not an invitation to
implement all unknowns at once. Independent read-only discovery is allowed; heavy/client runs are
not delegated. PD4 generation and viewer annotation UI stay outside this child spec's immediate phase.
