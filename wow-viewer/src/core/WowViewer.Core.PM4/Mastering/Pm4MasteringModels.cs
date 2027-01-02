using System.Buffers.Binary;
using System.Numerics;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Mastering;

/// <summary>
/// Format version constants and mastering release selection verified against Titi's PM4 and PD4
/// reference corpus (2027-01-01 upstream delta: PM4 <c>MVER</c> is <c>0x3010</c>, PD4 <c>MVER</c>
/// is <c>0x30</c>, the high byte of the PM4 word). The nested <see cref="Release"/> enum keeps the
/// existing <c>Pm4MasteringVersion.Pm4Version</c> / <c>Pd4Version</c> constants source-compatible
/// while exposing <c>Pm4MasteringVersion.Vanilla10</c> and <c>Pm4MasteringVersion.Wrath335</c>.
/// </summary>
public static class Pm4MasteringVersion
{
    /// <summary>
    /// PM4 <c>MVER</c> version constant (<c>0x3010</c> = 12304). Verified across the 502 PM4s in
    /// Titi's corpus; <c>0x30</c> is its high byte and is the entire PD4 <see cref="Pd4Version"/>.
    /// </summary>
    public const uint Pm4Version = 0x3010;

    /// <summary>
    /// PD4 <c>MVER</c> version constant (<c>0x30</c> = 48), the high byte of PM4's
    /// <see cref="Pm4Version"/> (<c>0x3010</c>). PD4s carry no ground, contacts or buildings.
    /// </summary>
    public const uint Pd4Version = 0x30;

    /// <summary>
    /// Pathing-tool release whose WMO Stage-1 floor cutoff differs (<c>PATH_WALKABLE_Z_1_0</c>
    /// vs <c>PATH_WALKABLE_Z</c>). Terrain and M2 floors always use 53 degrees.
    /// </summary>
    public enum Release
    {
        /// <summary>1.0 release: WMO Stage-1 floors need normal.Z >= cos(50 deg) = 0.642788f.</summary>
        Vanilla10 = 0,

        /// <summary>3.3.5 release: WMO Stage-1 floors need normal.Z >= cos(53 deg) = 0.601815f.</summary>
        Wrath335 = 1,
    }

    /// <summary>Convenience constant for <see cref="Release.Vanilla10"/>.</summary>
    public const Release Vanilla10 = Release.Vanilla10;

    /// <summary>Convenience constant for <see cref="Release.Wrath335"/>.</summary>
    public const Release Wrath335 = Release.Wrath335;
}

/// <summary>
/// Options controlling Titi-faithful PM4/PD4 mastering.
/// </summary>
public sealed record Pm4MasteringOptions(
    bool MprrOnly = false,
    bool GeneratePd4 = false,
    bool IncludeM2Hulls = true,
    float WalkableNormalZ = Pm4TitiPlacementMath.WalkableNormalZ,
    Pm4MasteringVersion.Release Version = Pm4MasteringVersion.Wrath335,
    long AssetCacheBudgetBytes = Pm4MasteringOptions.DefaultAssetCacheBudgetBytes)
{
    /// <summary>
    /// Default per-map WMO/M2/Stage-1 asset-cache budget (512 MiB). The cache is an LRU: entries
    /// are evicted once the approximate retained bytes exceed this budget, so a whole-map run
    /// cannot grow without bound. Set to <c>0</c> to disable caching entirely.
    /// </summary>
    public const long DefaultAssetCacheBudgetBytes = 512L * 1024 * 1024;
    /// <summary>WMO Stage-1 floor cutoff for the 1.0 release (<c>PATH_WALKABLE_Z_1_0</c>, cos 50 deg).</summary>
    public const float Vanilla10WmoWalkableNormalZ = 0.642788f;

    /// <summary>WMO Stage-1 floor cutoff for the 3.3.5 release (<c>PATH_WALKABLE_Z</c>, cos 53 deg).</summary>
    public const float Wrath335WmoWalkableNormalZ = 0.601815f;

    /// <summary>Default full mastering options using cos(53 deg) walkable slope threshold.</summary>
    public static Pm4MasteringOptions Default { get; } = new();

    /// <summary>Fast MPRR-only options (skips stage-2 navmesh cut/merge/link solving while preserving cover rays).</summary>
    public static Pm4MasteringOptions MprrOnlyDefault { get; } = new(MprrOnly: true);

    /// <summary>
    /// WMO Stage-1 floor normal.Z cutoff for the selected mastering release. Terrain (<c>MPRR</c>)
    /// and M2 floors always use <see cref="WalkableNormalZ"/> (cos 53 deg).
    /// </summary>
    public float WmoWalkableNormalZ
        => Version == Pm4MasteringVersion.Vanilla10
            ? Vanilla10WmoWalkableNormalZ
            : Wrath335WmoWalkableNormalZ;
}

/// <summary>
/// Terrain input for one ADT tile (16x16 chunks, 128x128 ADT cells, mapped to the 512x512 MPRR grid).
/// <para>
/// Array indexing follows the MPRR/stored tile convention: <c>[y, x]</c> where <c>x</c> runs along
/// <c>MPRL.X</c> (stored <c>s1</c>, world <c>-Y</c>) and <c>y</c> runs along <c>MPRL.Z</c> (stored
/// <c>s0</c>, world <c>-X</c>). Cell <c>(0, 0)</c> is the tile corner of largest world X and Y.
/// </para>
/// </summary>
/// <param name="TileFileX">Zero-based tile X coordinate matching the filename's X index (stored <c>s1</c> / <c>MPRL.X</c> axis).</param>
/// <param name="TileFileY">Zero-based tile Y coordinate matching the filename's Y index (stored <c>s0</c> / <c>MPRL.Z</c> axis).</param>
/// <param name="CornerHeights"><c>129 x 129</c> outer corner vertex heights <c>[y, x]</c> across the 16x16 chunks.</param>
/// <param name="InnerHeights"><c>128 x 128</c> inner cell center vertex heights <c>[y, x]</c>.</param>
/// <param name="ChunkFlags">256 <c>MCNK</c> flag bytes indexed <c>chunkY * 16 + chunkX</c>; bit <c>0x02</c> marks impassable chunks.</param>
/// <param name="ChunkHoles">256 standard 4x4 low-res <c>MCNK</c> hole masks indexed <c>chunkY * 16 + chunkX</c>.</param>
/// <param name="LiquidHeights"><c>129 x 129</c> corner liquid surface heights <c>[y, x]</c>.</param>
/// <param name="LiquidWet"><c>128 x 128</c> wet-cell flags <c>[y, x]</c> (a vertex belongs to the cell it is the top-left corner of).</param>
/// <param name="OuterBorderSamples">Optional world-space border samples from neighboring tiles.</param>
/// <param name="HasGround">Optional 256-element mask indicating which chunks carry terrain ground (<c>null</c> means all 256 present).</param>
public sealed record Pm4TerrainTileInput(
    int TileFileX,
    int TileFileY,
    float[,] CornerHeights,
    float[,] InnerHeights,
    byte[] ChunkFlags,
    ushort[] ChunkHoles,
    float[,] LiquidHeights,
    bool[,] LiquidWet,
    IReadOnlyList<Vector3>? OuterBorderSamples = null,
    bool[]? HasGround = null)
{
    /// <summary>ADT chunks per tile side.</summary>
    public const int ChunksPerSide = 16;

    /// <summary>ADT cells per chunk side.</summary>
    public const int CellsPerChunkSide = 8;

    /// <summary>ADT cells per tile side (<c>16 * 8 = 128</c>).</summary>
    public const int CellsPerTileSide = ChunksPerSide * CellsPerChunkSide;

    /// <summary>Outer corner vertices per tile side (<c>128 + 1 = 129</c>).</summary>
    public const int OuterVertsPerTileSide = CellsPerTileSide + 1;

    /// <summary>Returns whether chunk <c>(chunkX, chunkY)</c> carries terrain ground.</summary>
    public bool ChunkHasGround(int chunkX, int chunkY)
    {
        if ((uint)chunkX >= ChunksPerSide || (uint)chunkY >= ChunksPerSide)
            return false;

        return HasGround is null || HasGround[(chunkY * ChunksPerSide) + chunkX];
    }

    /// <summary>Returns true if at least one chunk in this tile carries terrain ground.</summary>
    public bool HasAnyGround
    {
        get
        {
            if (HasGround is null)
                return true;

            for (int i = 0; i < HasGround.Length; i++)
            {
                if (HasGround[i])
                    return true;
            }

            return false;
        }
    }

    /// <summary>Creates an empty no-ground terrain tile (produces 256 <c>0x11</c> root MPRR leaves).</summary>
    public static Pm4TerrainTileInput CreateEmpty(int tileFileX, int tileFileY)
        => new(
            tileFileX,
            tileFileY,
            new float[OuterVertsPerTileSide, OuterVertsPerTileSide],
            new float[CellsPerTileSide, CellsPerTileSide],
            new byte[ChunksPerSide * ChunksPerSide],
            new ushort[ChunksPerSide * ChunksPerSide],
            new float[OuterVertsPerTileSide, OuterVertsPerTileSide],
            new bool[CellsPerTileSide, CellsPerTileSide],
            OuterBorderSamples: null,
            HasGround: new bool[ChunksPerSide * ChunksPerSide]);
}

/// <summary>
/// Liquid grid extracted from a WMO group's <c>MLIQ</c> chunk.
/// </summary>
public sealed record Pm4WmoGroupLiquidInput(
    Vector3 Origin,
    int XVerts,
    int YVerts,
    float[] Heights,
    byte[] TileFlags);

/// <summary>
/// Collision mesh and optional <c>MLIQ</c> liquid for one WMO group.
/// </summary>
public sealed record Pm4WmoGroupInput(
    int GroupIndex,
    uint Flags,
    Vector3 BoundsMin,
    Vector3 BoundsMax,
    IReadOnlyList<Vector3> Vertices,
    IReadOnlyList<ushort> Indices,
    IReadOnlyList<byte> FaceFlags,
    IReadOnlyList<byte> FaceMaterials,
    Pm4WmoGroupLiquidInput? Liquid);

/// <summary>
/// Placed WMO instance in ADT placement coordinates.
/// </summary>
public sealed record Pm4WmoPlacementInput(
    string ModelPath,
    uint UniqueId,
    Vector3 Position,
    Vector3 RotationDegrees,
    float Scale,
    Vector3 BoundsMin,
    Vector3 BoundsMax,
    IReadOnlyList<Pm4WmoGroupInput> Groups);

/// <summary>
/// Placed M2 doodad instance in ADT placement coordinates.
/// </summary>
public sealed record Pm4M2PlacementInput(
    string ModelPath,
    uint UniqueId,
    Vector3 Position,
    Vector3 RotationDegrees,
    int RawScale1024,
    Vector3 HeaderBoundsMin,
    Vector3 HeaderBoundsMax,
    IReadOnlyList<Vector3> CollisionVertices,
    IReadOnlyList<ushort> CollisionIndices);

/// <summary>
/// Destructible building entry emitted as <c>MDBI</c> + three <c>MDBF</c> chunks.
/// </summary>
public sealed record Pm4DestructibleBuilding(
    uint ModfUniqueId,
    string DamagedPath,
    string DestroyedPath,
    string RebuildingPath);

/// <summary>
/// Per-<c>MSUR</c> provenance record tracking the originating asset and placement metadata.
/// </summary>
public sealed record Pm4SurfaceProvenance(
    string AssetKind,
    string ModelPath,
    uint UniqueId,
    Vector3 Position,
    Vector3 RotationDegrees,
    float Scale,
    Vector3 WorldBoundsMin,
    Vector3 WorldBoundsMax,
    float PlacementZ,
    int SourceTileX,
    int SourceTileY,
    int MsurIndex,
    byte SurfaceClass);

/// <summary>
/// Raw 16-byte <c>MPRR</c> quadtree node matching <see cref="Models.MprrBlock16"/> layout.
/// </summary>
public readonly record struct Pm4MprrNode16
{
    /// <summary>Serialized byte size of one <c>MPRR</c> node.</summary>
    public const int ByteSize = 16;

    /// <summary>Sentinel written to <c>+0x04</c> on non-liquid leaves (bit <c>0x08</c> clear).</summary>
    public const short DryLiquidSentinel = unchecked((short)0xFFFF);

    public uint Child0 { get; }
    public uint Child1 { get; }
    public uint Child2 { get; }
    public uint Child3 { get; }

    public ushort FirstMprlIndex { get; }
    public byte MprlCount { get; }
    public byte Type { get; }
    public short LiquidHeightQuarterYards { get; }
    public ushort Pad06 { get; }
    public ushort MinX { get; }
    public ushort MinY { get; }
    public ushort MaxX { get; }
    public ushort MaxY { get; }

    public bool IsLeaf { get; }
    public bool IsInner => !IsLeaf;
    public bool IsLiquid => IsLeaf && (Type & 0x08) != 0;

    private Pm4MprrNode16(
        bool isLeaf,
        uint child0,
        uint child1,
        uint child2,
        uint child3,
        ushort firstMprlIndex,
        byte mprlCount,
        byte type,
        short liquidHeightQuarterYards,
        ushort pad06,
        ushort minX,
        ushort minY,
        ushort maxX,
        ushort maxY)
    {
        IsLeaf = isLeaf;
        Child0 = child0;
        Child1 = child1;
        Child2 = child2;
        Child3 = child3;
        FirstMprlIndex = firstMprlIndex;
        MprlCount = mprlCount;
        Type = type;
        LiquidHeightQuarterYards = liquidHeightQuarterYards;
        Pad06 = pad06;
        MinX = minX;
        MinY = minY;
        MaxX = maxX;
        MaxY = maxY;
    }

    /// <summary>Constructs an internal quadtree node pointing at four child block indices.</summary>
    public static Pm4MprrNode16 Inner(int c0, int c1, int c2, int c3)
        => new(
            isLeaf: false,
            (uint)c0,
            (uint)c1,
            (uint)c2,
            (uint)c3,
            firstMprlIndex: 0,
            mprlCount: 0,
            type: 0,
            liquidHeightQuarterYards: 0,
            pad06: 0,
            minX: 0,
            minY: 0,
            maxX: 0,
            maxY: 0);

    /// <summary>
    /// Constructs a leaf node. On non-liquid leaves (bit <c>0x08</c> clear),
    /// <paramref name="liquidQuarterYards"/> should be <see cref="DryLiquidSentinel"/> (<c>0xFFFF</c>);
    /// on liquid leaves, <c>-1</c> (<c>0xFFFF</c>) is a valid <c>-0.25 yd</c> height.
    /// </summary>
    public static Pm4MprrNode16 Leaf(
        ushort firstMprl,
        byte mprlCount,
        byte type,
        short liquidQuarterYards,
        ushort minX,
        ushort minY,
        ushort maxX,
        ushort maxY)
    {
        if (type == 0)
            throw new ArgumentOutOfRangeException(nameof(type), "MPRR leaf type byte must be non-zero.");

        return new Pm4MprrNode16(
            isLeaf: true,
            child0: 0,
            child1: 0,
            child2: 0,
            child3: 0,
            firstMprlIndex: firstMprl,
            mprlCount: mprlCount,
            type: type,
            liquidHeightQuarterYards: liquidQuarterYards,
            pad06: 0,
            minX: minX,
            minY: minY,
            maxX: maxX,
            maxY: maxY);
    }

    /// <summary>Returns a copy of this leaf with the given <c>MPRL</c> index range attached.</summary>
    public Pm4MprrNode16 WithMprlRange(ushort firstMprl, byte mprlCount)
    {
        if (!IsLeaf)
            throw new InvalidOperationException("Cannot attach an MPRL range to an internal MPRR node.");

        return Leaf(firstMprl, mprlCount, Type, LiquidHeightQuarterYards, MinX, MinY, MaxX, MaxY);
    }

    /// <summary>Serializes this node into exactly 16 little-endian bytes.</summary>
    public void WriteTo(Span<byte> destination)
    {
        if (destination.Length < ByteSize)
            throw new ArgumentException($"Destination span must be at least {ByteSize} bytes.", nameof(destination));

        if (IsLeaf)
        {
            BinaryPrimitives.WriteUInt16LittleEndian(destination[0..2], FirstMprlIndex);
            destination[2] = MprlCount;
            destination[3] = Type;
            BinaryPrimitives.WriteInt16LittleEndian(destination[4..6], LiquidHeightQuarterYards);
            BinaryPrimitives.WriteUInt16LittleEndian(destination[6..8], Pad06);
            BinaryPrimitives.WriteUInt16LittleEndian(destination[8..10], MinX);
            BinaryPrimitives.WriteUInt16LittleEndian(destination[10..12], MinY);
            BinaryPrimitives.WriteUInt16LittleEndian(destination[12..14], MaxX);
            BinaryPrimitives.WriteUInt16LittleEndian(destination[14..16], MaxY);
        }
        else
        {
            BinaryPrimitives.WriteUInt32LittleEndian(destination[0..4], Child0);
            BinaryPrimitives.WriteUInt32LittleEndian(destination[4..8], Child1);
            BinaryPrimitives.WriteUInt32LittleEndian(destination[8..12], Child2);
            BinaryPrimitives.WriteUInt32LittleEndian(destination[12..16], Child3);
        }
    }
}

/// <summary>
/// Complete mastered PM4 tile ready for <see cref="Pm4BinaryWriter.WriteMastered"/>.
/// </summary>
public sealed record Pm4MasteredTile(
    uint Version,
    int TileFileX,
    int TileFileY,
    Pm4GenerationMshd Mshd,
    IReadOnlyList<Pm4GenerationMprl> Mprl,
    IReadOnlyList<Pm4MprrNode16> Mprr,
    IReadOnlyList<Pm4DestructibleBuilding> DestructibleBuildings,
    IReadOnlyList<Vector3> Mspv,
    IReadOnlyList<uint> Mspi,
    IReadOnlyList<Vector3> Mscn,
    IReadOnlyList<Pm4GenerationMslk> Mslk,
    IReadOnlyList<Vector3> Msvt,
    IReadOnlyList<uint> Msvi,
    IReadOnlyList<Pm4GenerationMsur> Msur,
    IReadOnlyList<Pm4GenerationMdos> Mdos,
    IReadOnlyList<Pm4GenerationMdsf> Mdsf,
    IReadOnlyList<Pm4SurfaceProvenance> Provenance);

/// <summary>
/// Exact 24-byte PD4 <c>MSLK</c> record matching <see cref="Pd4ResearchReader"/>.
/// </summary>
public sealed record Pd4MslkRecord24(
    byte TypeFlags,
    byte Subtype,
    ushort Padding,
    uint GroupObjectId,
    uint MspiFirstIndex,
    uint MspiIndexCount,
    uint LinkId,
    uint RefAndSystem);

/// <summary>
/// Complete per-WMO mastered PD4 model ready for <see cref="Pm4BinaryWriter.WritePd4"/>.
/// </summary>
public sealed record Pd4MasteredModel(
    uint Version,
    uint Mcrc,
    IReadOnlyList<Vector3> Mspv,
    IReadOnlyList<uint> Mspi,
    IReadOnlyList<Vector3> Mscn,
    IReadOnlyList<Pd4MslkRecord24> Mslk,
    IReadOnlyList<uint> Msvi,
    IReadOnlyList<Vector3> LocalMsvt,
    IReadOnlyList<Pm4GenerationMsur> Msur);
