# Data Model & Service Contracts — Spec 304

**Spec:** [`spec.md`](spec.md) | **Plan:** [`plan.md`](plan.md) | **Research:** [`research.md`](research.md)

All core format models, binary readers/writers, and stateless math/edit services live under `wow-viewer/src/core/` with zero UI dependencies. Viewer rendering bridges and `SharedUiWidgets` workbenches live in dedicated owned services under `wow-viewer/src/viewer/WoWViewer/` with zero new members added to `WorldScene` or `ViewerApp`.

---

## 1. PM4 / PD4 Models & Viewer Geometry Contracts (`WowViewer.Core.PM4` + `WoWViewer/Terrain/Pm4`)

### 1.1 `MprrBlock16` (`WowViewer.Core.PM4/Models/Pm4ResearchChunkModels.cs` & `Research/Pm4MprrAnalyzer.cs`)

Replaces variable-length `0xFFFF` run slicing with fixed 16-byte (`4 × (ushort E0, ushort E1)` / `8 × ushort`) block framing:

```csharp
public enum MprrBlockKind : byte
{
    Leaf = 0,               // Pair[1] == (0xFFFF, 0x0000); Pair[2..3] = 512x512 bounds
    InternalQuadtree = 1,   // Pair[1..3] high words == 0 and all 4 low words < BlockCount
    FlaggedVariant = 2,     // Pair[1].Low != 0xFFFF and ((Pair[0].High >> 8) & 0x08) != 0
    Unclassified = 3
}

public readonly record struct MprrBlock16(
    int BlockIndex,
    ushort Pair0Low, ushort Pair0High,
    ushort Pair1Low, ushort Pair1High,
    ushort MinX, ushort MinY,
    ushort MaxX, ushort MaxY,
    MprrBlockKind Kind)
{
    public ushort MprlFirstIndex => Pair0Low;
    public byte MprlCount => (byte)(Pair0High & 0x00FF);
    public byte HighFlags => (byte)(Pair0High >> 8);
    public bool BoundsOrdered => MinX <= MaxX && MinY <= MaxY && MaxX < 512 && MaxY < 512;
}
```

### 1.2 `MslkEdgeClassification` (`WowViewer.Core.PM4/Models/`)

Captures verified bit meanings (`Exp L1/L2` refines Bits `1` vs `2` asymmetry before final classification lock):

```csharp
[Flags]
public enum MslkTypeFlags : byte
{
    None = 0x00,
    NoWallGeometry = 0x01,   // MSPI_first == -1; ~99% symmetric _0x04 pairs
    WallOrTransition = 0x02, // Wall geometry present; 46.85% reciprocal _0x04
    DirectedTransition = 0x04, // Mutually exclusive with 0x02; 1.50% reciprocal _0x04
    HeightStepLedge = 0x08,  // Doubled dZ, 4-index MSPI wall step
    LocalWmoOnly = 0x10      // 0% cross-tile, 0% MSUR._0x00 == 3
}

public readonly record struct MslkTargetAddress(byte TileX, byte TileY, int SurfaceIndex)
{
    public static MslkTargetAddress FromRaw(uint linkId, int refIndex)
        => new((byte)(linkId & 0xFF), (byte)((linkId >> 8) & 0xFF), refIndex);
}
```

### 1.3 `Pm4OverlayWallGeometry` & `Pm4CrossTileCompoundDescriptor` Fixes

- `Pm4OverlayObject` (`WoWViewer/Terrain/Pm4/Pm4OverlayObject.cs`) separates wall geometry extracted by `Pm4OverlayGeometry.BuildMslkWallTriangles` into dedicated `WallTriangles` / `WallLines` lists so `Pm4OverlayMeshRenderer.RebuildTileMeshGpuBuffer` assigns `Pm4ColorCodingEngine.ColorWall` and toggles `Pm4ShowPathWalls` cleanly without disturbing floor/doodad vertex colors.
- `Pm4CompoundObjectService.StitchCrossTileCompoundObjects` populates `Pm4CrossTileCompoundDescriptor.MslkCrossTileTargets` and `OwnedSurfaceIndices` directly from validated `(TargetTileX, TargetTileY, TargetSurfaceIndex)` links and drops invalid `tileMscn[(int)h.DominantMscnRefIndex]` indexing.

---

## 2. WL\* Unified Document, Coordinate Mode & Weld/Unweld Contracts (`WowViewer.Core.IO/Liquids` + `WowViewer.Core/Maps` + `WoWViewer/Terrain`)

### 2.1 Canonical `WlFileDocument`, `WlBlockRecord` & `WlWeldLink`

Replaces duplicate `WowViewer.Core.Maps.WlFile` and `WowViewer.Core.IO.Liquids.WlFile` types (keeping thin obsolete type-forward/adapter shims only if needed inside tests until migrated):

```csharp
public readonly record struct WlWeldLink(int NeighborBlockIndex, uint SubIndex)
{
    public bool IsUnwelded => NeighborBlockIndex < 0;
}

public sealed class WlBlockRecord
{
    public Vector3[] Vertices { get; } = new Vector3[16]; // 4x4 grid (3x3 WL quads = 6x6 liquid cells)
    public float CoordX { get; set; }
    public float CoordY { get; set; }
    public WlWeldLink[] WeldLinks { get; } = new WlWeldLink[16]; // Data[0..63] = 16 x (int32, uint32)
    public ushort[] TailPadding { get; } = new ushort[16];        // Data[64..79] = 32 bytes (0x0000 in all 3,949 blocks)
}

public sealed class WlFileDocument
{
    public WlFormatKind Format { get; set; }           // Wlw, Wlm, Wll
    public ushort Version { get; set; }               // 0, 1, 2
    public ushort Unk06 { get; set; } = 1;
    public ushort RawLiquidType { get; set; }         // e.g. 4, 8, 6, 9, 15
    public ushort Padding0A { get; set; }
    public List<WlBlockRecord> Blocks { get; } = [];
    public List<byte[]> Block2Entries { get; } = [];  // Trailing block2 entries when Block2Count > 0
    public byte? TrailingFlagByte { get; set; }       // Present when Version >= 1 (typically 0x01 or 0x00)
}
```

### 2.2 `WlCoordinateMode` & `WlDisplayMode` (`WoWViewer/Terrain/WlLiquidLoader.cs`)

- **`WlCoordinateMode`**:
  - `WowWorldAligned` *(new default)*: swaps `X/Y` into viewer world coordinates `(MapOrigin - v.Y, MapOrigin - v.X, v.Z)` and bins tile fragments using `(tx = floor((MapOrigin - center.Y) / 533.33333), ty = floor((MapOrigin - center.X) / 533.33333))` matching `StandardTerrainAdapter`, `WlLiquidRasterizer`, and `Development` `.adt` filenames.
  - `LegacyUnswapped` *(diagnostic toggle only)*: preserves previous behavior for side-by-side comparison.
- **`WlDisplayMode`**:
  - `RawProjectPlanes`: full unclipped `WL*` `3 × 3` quad meshes.
  - `SkirtDimmed`: dims or wireframes vertices where `v.Z < terrainHeight(v.X, v.Y)`.
  - `ClippedAboveTerrain`: trims/clips triangles or vertices hidden below loaded `MCVT` terrain height without mutating the underlying `WlFileDocument`.

### 2.3 Owned `WlEditService` & `WlOverlayWorkbench` (`WowViewer.Core.Editor` + `WoWViewer/Workbench/Services/Liquid/`)

- **`WlEditService`** (pure domain edit logic, testable without GL/ImGui):
  - `WeldBlocks(WlFileDocument doc, IReadOnlyList<int> blockIndices, WlWeldOptions options)` -> snaps shared edge vertices (`<= SnapTolerance`) to common XY/Z and writes reciprocal `WlWeldLink` entries into `Data[0..63]` per `Exp W1` edge-slot rules.
  - `UnweldBlocks(WlFileDocument doc, IReadOnlyList<int> blockIndices, WlEdgeMask? edges)` -> clears matching `WlWeldLink` slots in both sides of the seam to `(-1, 0)`.
  - `SetBlockHeight(WlFileDocument doc, int blockIndex, float newZ, bool propagateWelded)` -> adjusts selected block Z (uniform or vertex subset) and recursively updates welded neighbors unless isolated.
  - Emits reversible `WlEditDelta` records for Editor Undo/Redo and writes round-trip `.wlw`/`.wlm`/`.wll` bytes via `WlFileWriter`.
- **`WlOverlayWorkbench`** (UI service using `SharedUiWidgets`; zero `ViewerApp`/`WorldScene` members).

---

## 3. LIT Profile & Owned Atmosphere Evaluation Contracts (`WowViewer.Core.IO/Lit` + `WowViewer.Core/Lit` + `WoWViewer/Terrain/Scene/Atmosphere`)

### 3.1 Fixed `LitProfileReader` & `LitLightHeaderProfile` (`WowViewer.Core.IO/Lit/`)

- **`IsDefault` (`LitLightHeaderProfile`)**: `ChunkX == -1 && ChunkY == -1 && (ChunkRadius == -1 || ChunkRadius == 0)`.
- **Pre-alpha `0x00000002` Header Parsing (`ReadVersion02PreAlphaHeader`)**: reads `60`-byte Header 0 (`0x08..0x43`, no `Dropoff`), then reads `64`-byte Header 1 (`0x44..0x83`, with `Dropoff`) as a real second light entry instead of skipping it as a 60-byte zero prefix, and parses `LegacyPartialAlternate` (`0xAA8`) tracks + `FB0..1` without dropping populated keyframes.
- **`FalloffEnd` Outer Radius**: removes additive `Radius + Dropoff` math in `LitProfileModels.cs`, `LitListEntrySummary.cs`, and `LitLoader.cs`; defines `OuterRadius = MathF.Max(Radius, Dropoff)` (while keeping `Dropoff` raw field preserved).

### 3.2 `LitTimeKeyedFloatCurve` & `LitAtmosphereSnapshot`

- **`LitTimeKeyedFloatCurve`** (`LitLoader.cs`):
  - `FogEnd` (`FB0`) and `FogStartScalar` (`FB1`) slice `[0 .. Track7.Length)` and interpolate against `Track 7` timestamps (with `[0..2880]` midnight wrap).
  - `SkyFloatBands[0..3]` (`FB2..5`) slice `[0 .. Track9.Length)` and interpolate against `Track 9` timestamps (ignoring stale non-zero floats stored beyond `lengths[7]` / `lengths[9]`).
- **`TerrainLightingMath.ComputeFogRange`**: removes lower `0.0f` clamp on `fogStartScalar`, allowing negative values (`-2.0..-0.1`) to shift fog start ahead/near camera authentically.
- **`LitAtmosphereBridge`** (`WoWViewer/Terrain/Scene/Atmosphere/`):
  - Evaluates active group blending (`Group 0 Clear` ↔ `Group 1 Storm` by weather weight, `Group 2 ClearWater` when camera `Z < waterZ`).
  - Evaluates order-independent normalized radial weights (`Sum(weight_i) = 1.0`) across `Global Light` + active local `FalloffEnd` zones.
  - Exposes all `5` sky gradient bands (`Tracks 2..6`), `Sun` (`9`), `SunHalo` (`10`), `Cloud` (`12`), `HighlightSky`, `WaterLight`/`WaterDark` (`16, 17`), `GroundShadow` (`8, 15`), and opt-in `UseNative053SolarDirection` to `SkyDomeRenderer`, `LiquidRenderer`, `WmoLiquidRenderer`, `TerrainRenderer`, and `TerrainLighting`.

---

## 4. `0.5.3.3368` REA Evidence & Discrepancy Ledger Schema (`US4` — Evidence Only)

No new C# runtime types are required for `Exp A1..A7`. Audit outputs are persisted inside `wow-viewer/specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/` (`AGENTS.md §9.3`) using the following schemas:

### 4.1 `AlphaReaderDiscrepancy` (`evidence/alpha-053-rea-ledger.md`)

- **`TrackId`**: `Exp A1`..`Exp A6`
- **`Format`**: `WDT/ADT` | `LIT` | `WL*/Liquid` | `WMO v14` | `MDX (MDLX)` | `BLP0/BLP1` | `DBC`
- **`ChunkOrStruct`**: exact FourCC / struct / offset range (e.g., `MCNK+0x14`, `LIT.Group0.FloatBands`)
- **`ClientAddress`**: lowercase `0x`-prefixed Ghidra address
- **`ClientFunction`**: resolved symbol or REA procedure label
- **`ReaEvidenceId`**: immutable Evidence ID from REA / `rea-053-evidence-bundle.json`
- **`ObservedBinaryBehavior`**: literal read/mask/math behavior seen in pseudocode/assembly (separated from inference)
- **`WowViewerReaderPath`**: exact `wow-viewer/src/core/WowViewer.Core.IO/...` file & symbol
- **`ParityStatus`**: `ConfirmedParity` | `UnparsedHiddenField` | `VerifiedBug` | `HistoricalDeadCode` | `UnknownIndirect`
- **`Impact`**: compatibility, coordinate/color, or missing-data impact
- **`ProposedAction`**: `None` | `DocSyncOnly` | `OperatorGatedReaderFix` (`AGENTS.md §4` / `§9.1`)

### 4.2 `EngineDeadCodeArtifact` (`evidence/alpha-053-rea-ledger.md` & `wow-0.5.3-client-binary-audit.md`)

- **`Category`**: `UnreferencedProcedure` | `UnusedFourCC` | `DebugOrConsoleCommand` | `DeprecatedLightOrShadow` | `DisabledModelOrLiquidFeature`
- **`Address`**: virtual address in `WoWClient.exe` (`0.5.3.3368`)
- **`SymbolOrStringAnchor`**: string literal, FourCC constant, or Ghidra label
- **`ReaEvidenceId`**: immutable Evidence ID + reachability query reference
- **`ReachabilityEvidence`**: observed caller count (`0` or dead branch) + known indirect-call caveats
- **`HistoricalSignificance`**: concise summary for engine reference documentation

### 4.3 Session & Bundle Hygiene

- REA session opens `<client-root>/WoWClient.exe` with `provider_id: "ghidra"`, pins binary SHA-256 in the ledger header, exports the complete evidence bundle to `wow-viewer/specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/rea-053-evidence-bundle.json`, and calls `rea:close_binary` on completion.

---

## 5. Weak-Signal & Hidden Map-Residue Forensics Contracts (`US5`)

Core inspection models and multi-chunk scanning live in UI-free libraries under `wow-viewer/src/core/`. Existing `TerrainWeakSignalRestoreService.cs` (~`1,897` lines) MUST NOT be bloated past `~2,000` lines; UI inspection lives in a new sibling workbench `MapResidueWorkbenchService`.

### 5.1 `WeakSignalTileMetrics` (`WowViewer.Core/Maps/WeakSignalResidueModels.cs`)

```csharp
public sealed record WeakSignalTileMetrics(
    int TileX,
    int TileY,
    int RawDeltaDistinctLevels,
    int WorldSpaceDistinctLevels,
    float HeightSpan,
    float MeanWorldZ,
    bool IsCompressedRange,
    bool InAlphaEraserBand,              // True when median |Z| or peak band sits inside +/-2.778 yds
    float? EstimatedScaleFactor,         // e.g. ~33.333f in 0.5.3 or neighbor-range ratio
    float McnrToMcvtGradientRatio,       // > 1 indicates normals retain unscaled slope orientation
    float CrossTileContinuityCorrelation,
    bool HasActiveLiquid);
```

### 5.2 `MapResidueFinding` & `MapResidueReport` (`WowViewer.Core.IO/Maps/MapResidueScanner.cs`)

```csharp
public enum MapResidueKind
{
    WeakSignalTerrain,
    McnrMcvtMismatch,
    HoledGeometry,
    OrphanMtex,
    OrphanMmdxOrMwmo,
    OrphanOrBuriedPlacement,
    TrailingMcal,
    PhantomMcshShadow,
    DisabledMclqHeight,
    NonZeroHeaderSlack,
    Pm4GhostStructure
}

public sealed record MapResidueFinding(
    MapResidueKind Kind,
    int TileX,
    int TileY,
    int? ChunkIndex,
    string FourCc,
    long OffsetOrIndex,
    string Summary,
    float ConfidenceScore,
    string ControlBaselineNote);

public sealed class MapResidueReport
{
    public required string SourceLabel { get; init; }
    public WeakSignalTileMetrics? WeakSignal { get; init; }
    public List<MapResidueFinding> Findings { get; } = [];
}
```

### 5.3 Owned `MapResidueWorkbenchService` (`WoWViewer/Workbench/Services/Archaeology/MapResidueWorkbenchService.cs`)

- Sibling Archaeology service rendered via `SharedUiWidgets` (controls registered in `wow-viewer/eng/ui/ui-controls.json`):
  - Displays per-tile raw-delta level counts (`RawDeltaDistinctLevels` vs. `WorldSpaceDistinctLevels`), `InAlphaEraserBand` (`Z = ±2.778`) indicator, `EstimatedScaleFactor`, and `WeakSignalDetector.EstimateFactorFromRanges` auto-amplification preview.
  - Lists per-chunk `MapResidueFinding` rows filterable by `MapResidueKind` (orphan tables, trailing `MCAL`, holed geometry, disabled `MCLQ` heights, phantom `MCSH`, non-zero header slack, `PM4` ghosts) and exports structured Markdown/JSON reports inside repo-managed output directories (`AGENTS.md §9.3`).
