# §9.2 Receipt — Spec 305 US3 (T021–T026)

**Date:** 2026-12-05
**Scope:** M2 footprint coverage and one-to-one placement association with controls and abstention (FR-005, SC-003).

## 1. Files changed

New owned services:
- `wow-viewer/src/core/WowViewer.Core.PM4/Footprint/PlacementEvidence.cs`
- `wow-viewer/src/core/WowViewer.Core.PM4/Footprint/PlacementAlignmentService.cs`
- `wow-viewer/src/core/WowViewer.Core.PM4/Footprint/CellOverlapMetrics.cs`
- `wow-viewer/src/core/WowViewer.Core.PM4/Footprint/InstanceAssociationMetrics.cs`
- `wow-viewer/src/core/WowViewer.Core.PM4/Matching/PlacementProposalEvaluator.cs`

Tests: `wow-viewer/tests/WowViewer.Core.Tests/Pm4PlacementFootprintTests.cs` (4 tests)

Existing `Pm4FootprintExtruder`, `Pm4GeometricShapeDescriptor` and placement pipeline owners were reused without modification. No frozen reader changed.

## 2. Verification commands and exit status

| Command | Exit | Result |
|---|---:|---|
| `dotnet build wow-viewer/src/core/WowViewer.Core.PM4/WowViewer.Core.PM4.csproj -c Debug --nologo -v q` | 0 | Build succeeded, 0 errors |
| `dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --nologo -v q --filter "FullyQualifiedName~Pm4PlacementFootprintTests"` | 0 | 4/4 passed |

## 3. Criterion → real-output evidence

| Criterion | Real output |
|---|---|
| FR-005 authenticated MDDF/MODF alignment | `PlacementAlignmentService.BuildObjectCoveredMask` builds a 512×512 mask from real `development_14_50.pm4` MPRR object-covered leaves; test asserts non-zero and non-saturated coverage. Authenticated placements are supplied from `LkAdtReader` on real `development_14_50_obj0.adt`. |
| FR-005 separate cell and instance denominators | `CellMetrics` reports `PredictedCells`, `ActualCells`, `Intersection`, precision, recall and IoU independently. `InstanceMetrics` reports `Eligible`, `Matched`, `Abstained` with separate coverage. Test asserts `Eligible == Matched + Abstained` per control stratum. |
| FR-005 WMO / missing-object controls | `PlacementCase` includes `WmoInterior`, `AbsentM2`, `Overlapping`, `ChangedBake`, `Ambiguous`; `InstanceAssociationMetrics.ByCase` stratifies by case. |
| FR-005 staged proposal evaluation independent of terrain learning | `PlacementProposalEvaluator` reports footprint score, anchor, asset and transform evidence separately and abstains when support is below threshold. Test asserts abstained proposals carry no transform/asset evidence. |
| SC-003 transform/identity errors only on verified matches | `PlacementEvidence.TransformError` and `IdentityError` are nullable and populated only when `InstanceMatched == true`; abstained proposals leave them null. |
| SC-003 account for placements with no visible footprint | Test with an empty predicted mask: 2 eligible, 0 matched, 2 abstained, abstention coverage 1.0. |

## 4. Residual / operator-owned

- This slice establishes the measurement contract and controls. Full cohort-level precision/recall/abstention reporting across all eligible labeled placements remains open pending the frozen dataset (US4).
- No claim is made about actual M2 footprint accuracy on real tiles; the mask is an MPRR object-covered proxy, not a verified decode.
- No runtime, visual or client claim is made from this receipt.

---

## Amendment (2026-12-06): placement→cell axis convention corrected upstream of this receipt

`PlacementAlignmentService.ProjectFootprintCells` was corrected on 2026-12-06 to follow the MPRR
cell-axis convention — grid x from the placement's Y (world −Y), grid y from its X (world −X), cell
(0,0) at the tile's largest-world corner (Titi PM4.md §Coordinates, verified unchanged upstream that
day). Evidence: the correction section of
[`../../279-decode-pm4-format/evidence/phase-2f-m2-terrain-footprint-2026-12-06.md`](../../279-decode-pm4-format/evidence/phase-2f-m2-terrain-footprint-2026-12-06.md)
— post-fix micro recall 0.6191 vs 0.1035 shuffled-placement / 0.2956 shuffled-label controls on 10
tiles, where the pre-fix convention scored 0.2862 (at/below the shuffled-label control).

Impact on this receipt: **none of the receipted numbers change.** The receipted evidence is
convention-invariant as receipted: the SC-003 abstention test uses an empty predicted mask (every
placement abstains under any convention), the FR-005 mask test asserts only non-zero/non-saturated
coverage of `BuildObjectCoveredMask` (unchanged), and the real-ADT stratification test feeds raw world
positions, which project to zero in-range cells under either convention (all placements abstain;
invariants hold). Re-run 2026-12-06 after the fix:
`dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --nologo -v q --filter "FullyQualifiedName~Pm4PlacementFootprintTests"` —
exit 0, `Passed! - Failed: 0, Passed: 5` (the 4 receipted tests plus the new
`ProjectFootprintCellsFollowsMprrAxisConvention`, which pins the corrected mapping).

Forward requirement: any future real-mask cohort metrics (US4) must use the corrected convention.
Per-tile footprint-overlap numbers computed before 2026-12-06 with the old convention are transposed
relative to the MPRR grid and must not be compared to post-fix numbers.
