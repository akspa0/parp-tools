# Data Model & Service Contracts — Spec 305

**Spec:** [`spec.md`](spec.md) | **Plan:** [`plan.md`](plan.md) | **Research:** [`research.md`](research.md)

All models and stateless services live under `wow-viewer/src/core/WowViewer.Core.IO/` and `wow-viewer/src/core/WowViewer.Core.PM4/` with zero UI dependencies. CLI wrappers are thin and live under `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/`. Dataset and model code lives under `wow-viewer/data-harvester/src/harvester/`. No new members are added to `WorldScene` or `ViewerApp`; no source file exceeds ~2,000 lines (AGENTS.md §10).

The eight key entities below are the ones named in the spec. All records are immutable value types unless a mutation transition is explicitly listed.

---

## 1. SourceAsset and TileWitness (FR-001, SC-001)

### 1.1 `SourceAsset`

Identifies an input by content, not by a convenient path.

```csharp
public enum SourceRole
{
    Pm4Classification,   // MPRR 512x512 class grid
    Pm4LiquidHeight,     // MPRR quarter-yard liquid height
    Pm4Contact,          // MPRL / MSLK / MSCN records
    NativeAdtHeight,     // companion ADT MCVT
    WdlHeight,           // WDL fallback lattice
    MprlFallbackHeight,  // last-resort MPRL mean
    PlacementGroundTruth,// authenticated MDDF / MODF
    MinimapReference     // scene/camera reference only
}

public enum SourceAvailability
{
    Present, Missing, Stale, Unavailable
}

public sealed record SourceAsset(
    string LogicalName,          // e.g. "development_33_38.pm4"
    string ResolvedPath,         // repo-relative path or archive member
    string Sha256,               // full digest; research.md records 16-char prefix
    long LengthBytes,
    SourceRole Role,
    SourceAvailability Availability,
    string BuildIdentity);       // map/build revision, never a machine-local root
```

### 1.2 `TileWitness`

One isolated pass over one tile at a fixed camera and layer state.

```csharp
public enum MeshTopology
{
    NativeAdtMcnk,       // companion ADT MCNK geometry
    FallbackLattice,     // 17x17 outer + 16x16 inner
    NoMesh               // recorded missing-input condition
}

public sealed record TileWitness(
    string TileLabel,            // file-order, e.g. "33_38"
    int ViewerTileX, int ViewerTileY,  // viewer-order, e.g. (38, 33)
    string CameraState,
    string LayerState,
    IReadOnlyList<SourceAsset> Sources,
    MeshTopology Topology,
    int TriangleCount,           // e.g. 1,024 for the recorded fallback case
    int ClassificationCoverage,  // MPRR cells drawn
    int NativeSampleCount,       // independent height samples
    int FallbackSampleCount,
    IReadOnlyList<string> MissingHeightMask,
    string HoleMaskDigest);
```

**Validation rules**
- `ViewerTileX`/`ViewerTileY` must be the swap of `TileLabel`; a mismatch is a defect, not a warning.
- `TriangleCount == 0` requires `Topology == NoMesh` and a non-empty `MissingHeightMask` entry explaining the missing input.
- `NativeSampleCount + FallbackSampleCount` must equal the number of output vertices for the selected topology.
- Every `SourceAsset` in a witness must have a non-empty `Sha256` and a repo-relative `ResolvedPath`.

---

## 2. FieldHypothesis and FieldObservation (FR-003, FR-004, SC-002)

### 2.1 `FieldHypothesis`

```csharp
public enum HypothesisDisposition
{
    Registered, Decoded, PredictiveOnly, Retired, Inconclusive
}

public sealed record FieldHypothesis(
    string Id,                   // e.g. "H-01"
    string CandidateName,
    string ByteBitRange,         // exact byte and bit ranges
    string OwningRecord,         // MPRR leaf, MPRL, MSLK, MSCN, ...
    string CandidateInterpretation,
    string PositiveSignal,
    string FalsifyingControl,
    string FrozenValidationSetId,
    HypothesisDisposition Disposition);
```

### 2.2 `FieldObservation`

```csharp
public enum ObservationKind
{
    RawByte, InferredElevation, LiquidSurface, Classification, NegativeControl
}

public sealed record FieldObservation(
    string HypothesisId,
    ObservationKind Kind,
    string TileLabel,
    string SourceDigest,
    double? WorldX, double? WorldY, double? WorldZ,
    double? Units,               // required when Kind == InferredElevation
    bool IsHeldOut,
    bool IsControl,
    string Notes);
```

**Validation rules**
- `InferredElevation` observations require `Units`, `WorldZ`, and `IsHeldOut == true` on at least one sample before promotion.
- A `Decoded` disposition requires repeatable units, position and absolute Z on held-out heights; otherwise the disposition must be `PredictiveOnly` or `Inconclusive`.
- Every hypothesis must have at least one `NegativeControl` observation and at least one held-out observation before disposition is set.
- Raw observations, inferred elevations, liquids and classification remain independently attributable by `Kind`; no field may be overwritten by another kind.

**State transitions:** `Registered → {Decoded, PredictiveOnly, Retired, Inconclusive}`. Reopening a retired or decoded claim requires a dated spec amendment (AGENTS.md §9.1).

---

## 3. DatasetTile and PlacementEvidence (FR-005, FR-006, SC-003, SC-004)

### 3.1 `DatasetTile`

```csharp
public sealed record DatasetTile(
    string SampleId,             // content-derived: digest + tile + coordinate
    string TileLabel,
    string BuildIdentity,
    IReadOnlyList<SourceAsset> Inputs,
    IReadOnlyList<SourceRole> InputRoles,
    AvailabilityMask Availability,
    float[]? TerrainLabel,       // authored target, null when missing
    string LabelDisposition,     // scored | missing | stale
    string GroupId,              // frozen spatial/lineage group
    string HaloId,               // frozen halo assignment
    string LineageId);

[Flags]
public enum AvailabilityMask : uint
{
    None = 0,
    NativeAdtHeight = 1 << 0,
    WdlHeight = 1 << 1,
    MprrClassification = 1 << 2,
    MprrLiquidHeight = 1 << 3,
    Pm4Contacts = 1 << 4,
    PlacementGroundTruth = 1 << 5,
    MinimapReference = 1 << 6
}
```

### 3.2 `PlacementEvidence`

```csharp
public enum PlacementCase
{
    Isolated, Overlapping, ChangedBake, AbsentM2, WmoInterior, Ambiguous
}

public sealed record PlacementEvidence(
    string SampleId,
    PlacementCase Case,
    string AuthenticatedRecordId,   // MDDF/MODF identity, or empty for unmatched
    double CellPrecision, double CellRecall, double CellOverlap,
    bool InstanceMatched,
    double? TransformError,         // only when InstanceMatched
    double? IdentityError,          // only when InstanceMatched
    bool Abstained,
    string FootprintDigest,
    string AnchorDigest,
    string AssetDigest,
    string TransformDigest);
```

**Validation rules**
- `SampleId` is reproducible from content; recreating a fixture run must produce the same ID, ordered split manifest and input roles.
- `TerrainLabel == null` requires `LabelDisposition` of `missing` or `stale`; such samples are never scored.
- `TransformError` and `IdentityError` must be null when `InstanceMatched == false`.
- `Abstained == true` still accounts for the eligible placement in the cohort denominator.
- Group, halo and lineage IDs are frozen before feature selection, fitting or retrieval; changing one invalidates the split manifest.

---

## 4. ExperimentRun and RegenerationArtifact (FR-007, FR-008, SC-005, SC-006)

### 4.1 `ExperimentRun`

```csharp
public enum MethodKind
{
    SourceWdl,
    WdlPlusAdmissiblePm4,
    Pm4ConditionedResidual,
    MatchedPm4FreeModel,
    ShuffledPm4Control
}

public sealed record ExperimentRun(
    string RunId,
    string FrozenDatasetId,
    string SplitManifestDigest,
    MethodKind Method,
    IReadOnlyList<SourceRole> AdmittedInputs,
    double ElevationError, double SlopeError, double ReliefError,
    double SeamError, double SupportCoverage,
    IReadOnlyList<string> UnsupportedStrata,
    string UncertaintySummary,
    bool DeterministicBaselineGatePassed,
    bool OperatorAuthorized);
```

### 4.2 `RegenerationArtifact`

```csharp
public sealed record RegenerationArtifact(
    string ArtifactId,
    string RunId,
    string StagedOutputPath,      // copied test output under project-managed root
    string OutputSha256,
    string InputDigestsManifest,
    int McnkCount,                // must be 256
    int McvtHeightsPerChunk,      // must be 145
    int McnrBytesPerChunk,        // must be 448
    bool SharedEdgeCheckPassed,
    bool NormalCheckPassed,
    bool HoleCheckPassed,
    IReadOnlyList<string> MeasuredRegions,
    IReadOnlyList<string> InferredRegions,
    string Disposition);
```

**Validation rules**
- Training requires `DeterministicBaselineGatePassed && OperatorAuthorized`; otherwise the run is design-only.
- A promoted PM4-conditioned candidate must beat both the strongest applicable deterministic method and `MatchedPm4FreeModel`, and `ShuffledPm4Control` must retain no gain.
- Export requires admissible support; unsupported regions are listed in `UnsupportedStrata` and block export of that candidate.
- Readback must parse through the existing ADT reader with 256 MCNKs × 145 MCVT heights and 448 MCNR bytes; original input digests are unchanged.
- Staged output is separate from source files; no MPQ/CASC write (AGENTS.md §9.3, Constitution VII).

---

## 5. Ownership Boundaries

| Concern | Owner | Notes |
|---|---|---|
| Source/topology receipt, hypothesis trace | `WowViewer.Core.IO/PM4Investigation/` | New owned services; thin `inspect` wrappers |
| Footprint measurement, proposal evaluation | `WowViewer.Core.PM4/Footprint/`, `Matching/` | Reuse existing services; no changes to placement pipeline owners |
| Dataset assembly, split/leakage audit, bounded models | `data-harvester/src/harvester/` | Python `uv` environment; no global install |
| PM4 Terrain rendering, format fixes | Spec 304 | Referenced, not duplicated; T073 live proof stays there |
| Format claim ledger | Spec 279 | New decode claims are proposed there, not self-authorized |
| Placement matching and restoration | Spec 270 | Preserved; M2 results are offline proposal evaluation only |
| Production dataset/model integration | Epic 254 | This spec produces bounded experiment artifacts only |

---

## 6. Serialization and Receipt Layout

All persisted artifacts live under `wow-viewer/specs/305-pm4-investigation-regeneration/evidence/` or a project-managed output root:

- `phase0-source-topology-receipt.md` — `TileWitness` table plus camera/layer state and digests.
- `phase1-field-hypotheses-receipt.md` — `FieldHypothesis` dispositions and `FieldObservation` support counts.
- `phase2-m2-footprint-receipt.md` — `PlacementEvidence` metrics by cohort and case.
- `phase3-dataset-receipt.md` — `DatasetTile` manifest, ordered split manifest, leakage audit result.
- `phase4-regeneration-receipt.md` — `ExperimentRun` scores, ablations, `RegenerationArtifact` readback.
- Machine-readable JSON sidecars mirror each Markdown receipt; both are written inside the repository.

Every §9.2 receipt contains changed files, exact verification commands with exit status, and a criterion→real-output evidence table. Build or unit-test output alone never satisfies a criterion naming runtime, visual or data behavior.
