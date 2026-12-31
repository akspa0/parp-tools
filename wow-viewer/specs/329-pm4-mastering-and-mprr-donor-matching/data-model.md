# Data Model: Spec 329 — PM4/PD4 Mastering, MPRR Donor Matching & Provenance Object Placement

## 1. Core Mastering Models (`WowViewer.Core.PM4/Mastering/Pm4MasteringModels.cs`)

- **`Pm4MasteringVersion`**: `Pm4Version = 0x30`, `Pd4Version = 0x30` (constants matching Titi's verified files).
- **`Pm4MasteringOptions`**:
  - `bool MprrOnly` — fast path skipping WMO stage-2 portal/link/LOS baking while still generating full `MPRR` + cover ray flags.
  - `bool GeneratePd4` — emit per-WMO `Pd4MasteredModel` outputs.
  - `bool IncludeM2Hulls` — include M2 doodads (`MSUR+0x00 = 0x03`, `MPRR` cover bit `0x20`).
  - `float WalkableNormalZ` — defaults to `Pm4TitiPlacementMath.WalkableNormalZ` (`0.601815f`); `WalkableNormalZRelease1x` (`0.6427876f`) optional for 1.0 release WMOs.
- **Terrain Input DTO**: `Pm4TerrainTileInput(int TileFileX, int TileFileY, float[,] CornerHeights, float[,] InnerHeights, byte[] ChunkFlags, ushort[] ChunkHoles, float[,] LiquidHeights, bool[,] LiquidWet, IReadOnlyList<Vector3>? OuterBorderSamples = null)` (17×17 outer / 16×16 inner per chunk, mapped to tile's 145-vertex layout or 257×257 outer lattice).
- **WMO / M2 Input DTOs**:
  - `Pm4WmoGroupLiquidInput(Vector3 Origin, int XVerts, int YVerts, float[] Heights, byte[] TileFlags)`
  - `Pm4WmoGroupInput(int GroupIndex, uint Flags, Vector3 BoundsMin, Vector3 BoundsMax, IReadOnlyList<Vector3> Vertices, IReadOnlyList<ushort> Indices, IReadOnlyList<byte> FaceFlags, IReadOnlyList<byte> FaceMaterials, Pm4WmoGroupLiquidInput? Liquid)`
  - `Pm4WmoPlacementInput(string ModelPath, uint UniqueId, Vector3 Position, Vector3 RotationDegrees, float Scale, Vector3 BoundsMin, Vector3 BoundsMax, IReadOnlyList<Pm4WmoGroupInput> Groups)`
  - `Pm4M2PlacementInput(string ModelPath, uint UniqueId, Vector3 Position, Vector3 RotationDegrees, int RawScale1024, Vector3 HeaderBoundsMin, Vector3 HeaderBoundsMax, IReadOnlyList<Vector3> CollisionVertices, IReadOnlyList<ushort> CollisionIndices)`
  - `Pm4DestructibleBuilding(uint ModfUniqueId, string DamagedPath, string DestroyedPath, string RebuildingPath)`
- **Provenance**:
  - `Pm4SurfaceProvenance(string AssetKind, string ModelPath, uint UniqueId, Vector3 Position, Vector3 RotationDegrees, float Scale, Vector3 WorldBoundsMin, Vector3 WorldBoundsMax, float PlacementZ, int SourceTileX, int SourceTileY, int MsurIndex, byte SurfaceClass)`
- **Mastered Outputs**:
  - `Pm4MprrNode16` — 16-byte raw union representing either inner node `(uint Child0, Child1, Child2, Child3)` or leaf `(ushort FirstMprlIndex, byte MprlCount, byte Type, short LiquidHeightQuarterYards, ushort Pad06, ushort MinX, ushort MinY, ushort MaxX, ushort MaxY)`.
  - `Pm4MasteredTile(uint Version, int TileFileX, int TileFileY, Pm4GenerationMshd Mshd, IReadOnlyList<Pm4GenerationMprl> Mprl, IReadOnlyList<Pm4MprrNode16> Mprr, IReadOnlyList<Pm4DestructibleBuilding> DestructibleBuildings, IReadOnlyList<Vector3> Mspv, IReadOnlyList<uint> Mspi, IReadOnlyList<Vector3> Mscn, IReadOnlyList<Pm4GenerationMslk> Mslk, IReadOnlyList<Vector3> Msvt, IReadOnlyList<uint> Msvi, IReadOnlyList<Pm4GenerationMsur> Msur, IReadOnlyList<Pm4GenerationMdos> Mdos, IReadOnlyList<Pm4GenerationMdsf> Mdsf, IReadOnlyList<Pm4SurfaceProvenance> Provenance)`
  - `Pd4MslkRecord24(byte TypeFlags, byte Subtype, ushort Padding, uint GroupObjectId, uint MspiFirstIndex, uint MspiIndexCount, uint LinkId, uint RefAndSystem)` (exact 24-byte layout read by `Pd4ResearchReader.ParsePd4Mslk`).
  - `Pd4MasteredModel(uint Version, uint Mcrc, IReadOnlyList<Vector3> Mspv, IReadOnlyList<uint> Mspi, IReadOnlyList<Vector3> Mscn, IReadOnlyList<Pd4MslkRecord24> Mslk, IReadOnlyList<uint> Msvi, IReadOnlyList<Vector3> LocalMsvt, IReadOnlyList<Pm4GenerationMsur> Msur)`

## 2. Binary Chunk Layouts (`Pm4BinaryWriter`)

### PM4 (`WriteMastered`)
Exact Blizzard chunk order (all signatures reversed ASCII on disk):
1. `MVER` (4 B: `uint32 version`)
2. `MPRL` (24 B × N)
3. `MPRR` (16 B × N: inner nodes `Child[0..3]` u32, or leaf `FirstMprlIndex` u16, `MprlCount` u8, `Type` u8, `LiquidQuarterYards` i16, `0x0000` u16, `MinX` u16, `MinY` u16, `MaxX` u16, `MaxY` u16)
4. `MDBH` (4 B: `uint32 count`)
5. For each building: `MDBI` (4 B: `uint32 uniqueId`), then 3 × `MDBF` (null-terminated ASCII filename)
6. `MSHD` (32 B: `s1, height, s0, ...`)
7. `MSPV` (12 B × N)
8. `MSPI` (4 B × N)
9. `MSCN` (12 B × N)
10. `MSLK` (20 B × N)
11. `MSVT` (12 B × N)
12. `MSVI` (4 B × N)
13. `MSUR` (32 B × N)
14. `MDOS` (8 B × N)
15. `MDSF` (8 B × N)

### PD4 (`WritePd4`)
`MVER` (`0x30`), `MCRC` (4 B), `MSPV`, `MSPI`, `MSCN`, `MSLK` (24 B × N), `MSVI`, `MSVT` (swapped `(v.Y, v.X, v.Z)` so `Pd4ResearchReader.ParsePd4Msvt` restores `(x, y, z)`), `MSUR` (32 B × N).

## 3. MPRR Matching Models (`Pm4MprrDonorMatcher.cs`)

- **`Pm4D4Transform`**: 8 dihedral transforms (`Rot0`, `Rot90`, `Rot180`, `Rot270`, `FlipRot0`, `FlipRot90`, `FlipRot180`, `FlipRot270`) with `IsReflection` flag.
- **`Pm4MprrTileFeatures`**: Downsampled `float[]` grids (`Size × Size`, default `64×64` fine / `16×16` macro) for 4 channels: `Steep` (`0x05`), `Liquid` (`0x09`/`0x19`/`0x29`), `ObjectCover` (`0x11`/`0x19`/`0x29`), `Walkable` (`0x03`).
- **`Pm4MprrDonorMatch`**: `TargetTileX/Y`, `DonorMap`, `DonorTileX/Y`, `Transform`, `Score`, `SteepIoU`, `LiquidIoU`, `CoverIoU`, `WalkableIoU`, `IsReflection`, `Rank`.
- **`Pm4MprrMatchReport`**: Target map, donor roots, parameters, macro region matches, fine tile matches, era-guard status.

## 4. Provenance Object Matching Models (`Pm4ProvenanceObjectMatcher.cs`)

- **`Pm4ProvenanceTemplate`**: `AssetKind` (`WMO` / `M2`), `ModelPath`, `UniqueId`, `SourceTileX/Y`, `SourcePosition`, `SourceRotationDegrees`, `Scale`, `LocalBoundsMin/Max`, `WorldBoundsMin/Max`, `PlacementZ`, `SurfacePoints` (world-space sampled points from provenance-tagged `MSUR`s), `SurfaceClasses`, `MprrCoverCells`.
- **`Pm4ProvenancePlacementMatch`**: `TargetTileX/Y`, `Template`, `MatchedPosition`, `MatchedRotationDegrees`, `Scale`, `MatchedBoundsMin/Max`, `Score`, `ChamferDistanceYards`, `PlacementZBonus`, `MprrIoU`, `UsedYawSweepFallback`, `SourceTag`.
- Converts directly to existing `Pm4MatchedPlacementEntry` / `Pm4MatchedPlacementManifest` in `MinimapLab`.
