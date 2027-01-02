using System.Numerics;

namespace WowViewer.Core.PM4.Models;

public sealed record Pm4ChunkRecord(
    string Signature,
    int HeaderOffset,
    int DataOffset,
    uint Size,
    byte[] Payload);

public sealed record Pm4Bounds3(
    Vector3 Min,
    Vector3 Max)
{
    public Vector3 Span => Max - Min;
}

public sealed record Pm4MshdHeader(
    uint Field00,
    uint Field04,
    uint Field08,
    uint Field0C,
    uint Field10,
    uint Field14,
    uint Field18,
    uint Field1C)
{
    /// <summary>
    /// Titi's <c>b</c> (<c>0x04</c>): height span in whole yards of the placed MODF+MDDF drawn
    /// bounding box (<c>MSHD</c> = <c>(s1, height, s0)</c>, clipped horizontally to the tile's
    /// float32 border planes; <c>534, 1, 534</c> when empty). Root of the 8-level tile k-d tree.
    /// </summary>
    public uint B => Field04;

    public uint RegionId => Field04;

    public bool IsEmptyStubRegion => RegionId == 1;
}

/// <summary>
/// One 20-byte <c>MSLK</c> link record. Legacy field names are preserved; the 2027-01-01 upstream
/// delta (<c>PM4.md#refs</c>) identifies <c>0x0C..0x13</c> as an <c>SMPathRef</c> and the
/// <c>0x00</c> link flags as bits.
/// </summary>
/// <remarks>
/// <c>0x00</c> link flags are bits: <c>0x01</c>, <c>0x02</c> and <c>0x04</c> are mutually
/// exclusive, <c>0x08</c> occurs only with <c>0x02</c> or <c>0x04</c>, and <c>0x10</c> occurs with
/// any of them (on all 9,458 intra-tile links with both ends in MDSF, none of the other 1,248,104).
/// <c>0x0C..0x13</c> is an <c>SMPathRef</c>: <c>u32</c> target tile
/// (<c>0xFFFF0000 | y << 8 | x</c>, or <c>0xFFFFFFFF</c> in a PD4) followed by a
/// <c>u30</c> target MSUR index and <c>u2</c> type <c>2</c> (surface), packed as
/// <c>RefIndex | (SystemFlag << 16)</c> with <c>SystemFlag == 0x8000</c>.
/// </remarks>
public sealed record Pm4MslkEntry(
    byte TypeFlags,
    byte Subtype,
    ushort Padding,
    uint GroupObjectId,
    int MspiFirstIndex,
    byte MspiIndexCount,
    uint LinkId,
    ushort RefIndex,
    ushort SystemFlag)
{
    public uint _0x04 => GroupObjectId;

    /// <summary>
    /// Titi's <c>0x04</c> connection id: dense from 0, shared by the two directions of a link;
    /// <c>MSCN[len(MSUR) + id]</c> is its portal point.
    /// </summary>
    public uint ConnectionId => GroupObjectId;

    /// <summary>
    /// <c>SMPathRef</c> target tile at <c>0x0C</c>: <c>0xFFFF0000 | y << 8 | x</c> in a PM4,
    /// <c>0xFFFFFFFF</c> in a PD4. Alias of <see cref="LinkId"/>.
    /// </summary>
    public uint RefTileId => LinkId;

    /// <summary>
    /// <c>SMPathRef</c> <c>u30</c> target MSUR index from <c>0x10..0x13</c>
    /// (<c>RefIndex | (SystemFlag << 16)</c> masked to 30 bits; equals <see cref="RefIndex"/>
    /// when <see cref="SystemFlag"/> is <c>0x8000</c>).
    /// </summary>
    public uint RefSurfaceIndex => (((uint)RefIndex | ((uint)SystemFlag << 16)) & 0x3FFF_FFFFu);

    /// <summary>
    /// <c>SMPathRef</c> <c>u2</c> type from the top two bits of <c>0x13</c>; <c>2</c> = surface
    /// (all 1,273,335 links in Titi's corpus).
    /// </summary>
    public byte RefType => (byte)(((uint)RefIndex | ((uint)SystemFlag << 16)) >> 30);

    /// <summary>True when <see cref="RefType"/> is <c>2</c> (a surface reference).</summary>
    public bool IsSurfaceRef => RefType == 2;
}

public sealed record Pm4MsurEntry(
    byte GroupKey,
    byte IndexCount,
    byte AttributeMask,
    byte Padding,
    Vector3 Normal,
    float Height,
    uint MsviFirstIndex,
    uint _0x18, // first MSLK index; window length is AttributeMask (0x02)
    uint PackedParams)
{
    public byte _0x00 => GroupKey;

    public byte _0x02 => AttributeMask;

    public float PlaneDistance => Height;

    public uint MscnIndex => _0x18;

    public uint MscnRefIndex => _0x18;

    public uint _0x1C => PackedParams;

    /// <summary>
    /// Titi's <c>0x1C</c>: the WMO's MODF <c>position[1]</c> (height) for WMO floors, <c>0</c> for
    /// M2s, and the liquid surface height on <c>0x04</c> floors.
    /// </summary>
    public float PlacementZ => BitConverter.UInt32BitsToSingle(PackedParams);

    /// <summary>Titi's authoritative name for <see cref="GroupKey"/> (MSUR+0x00 class byte).</summary>
    public byte SurfaceClass => GroupKey;

    /// <summary>Titi's authoritative name for <see cref="AttributeMask"/> (MSUR+0x02 = MSLK window length).</summary>
    public byte MslkIndexCount => AttributeMask;

    /// <summary>Titi's authoritative name for <see cref="_0x18"/> (MSUR+0x18 = first MSLK index).</summary>
    public uint MslkFirstIndex => _0x18;

    public bool IsWmoSurface => (GroupKey & 0x10) != 0;
    public bool IsUnderLiquidSurface => (GroupKey & 0x04) != 0;
    public bool IsM2Surface => GroupKey == 0x03;

    public uint Ck24 => (PackedParams >> 8) & 0x00FF_FFFF;

    public byte Ck24Type => (byte)((PackedParams >> 24) & 0xFF);

    public ushort Ck24ObjectId => (ushort)(Ck24 & 0xFFFF);

    // Byte-decomposed view of the 24-bit Ck24. The 32-bit PackedParams
    // is interpreted as [0xAA type] [0xBB high] [0xCC low] [0x00 pad] per
    // the user's session-derived model (spec 058). The low byte of the
    // 32-bit word is observed to be zero in our data; treat it as a
    // padding trailer, not identity. Ck24ObjectId above is the
    // lossy flattening of these two bytes into a single 16-bit ID.
    public byte Ck24HighByte => (byte)((Ck24 >> 8) & 0xFF);

    public byte Ck24LowByte => (byte)(Ck24 & 0xFF);
}

/// <summary>
/// One 24-byte <c>MPRL</c> record: a terrain leaf to object polygon connection. A record is either
/// an interior point (inside the polygon) or an edge point (on the polygon's edge). Legacy field
/// names are preserved; the byte order and widths below are unchanged.
/// </summary>
/// <remarks>
/// Naming authority: <see href="https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md"/>
/// sections "Ground contacts: MPRL" and "A link's 0x0C to 0x13 and a contact's 0x00 to 0x07 are the
/// same eight bytes (<c>SMPathRef</c>, 2027-01-01)". Local verification receipt:
/// <c>wow-viewer/specs/279-decode-pm4-format/evidence/phase-2e-mprl-0x14-2026-12-06.md</c>.
/// <para>
/// <c>0x00..0x07</c> is an <c>SMPathRef</c>: <c>u32</c> tile
/// (<c>0xFFFF0000 | y << 8 | x</c>, from <c>TileId | (Unk02 << 16)</c>) plus a
/// <c>u30</c> MSUR index and <c>u2</c> type <c>2</c> (surface, from
/// <c>TouchedMsurIndex | (Unk06 << 16)</c> with <c>Unk06 == 0x8000</c>).
/// <c>0x14..0x17</c> is an <c>i30</c> edge index (<c>-1</c> inside) plus a <c>u2</c> type <c>0</c>;
/// <c>InteriorMarker == 0x3FFF</c> is the top 14 bits of <c>-1</c> in 30 bits.
/// </para>
/// </remarks>
/// <param name="TileId">
/// Low 16 bits of the <c>SMPathRef</c> tile id: <c>y << 8 | x</c>. Verified 265/265 in Titi's
/// corpus; the earlier "region/zone id" reading is refuted.
/// </param>
/// <param name="Unk02">High 16 bits of the <c>SMPathRef</c> tile id: always <c>-1</c> (<c>0xFFFF</c>).</param>
/// <param name="TouchedMsurIndex">
/// Low 16 bits of the <c>SMPathRef</c> <c>u30</c> MSUR polygon index: always less than
/// <c>len(MSUR)</c>, and the point lies on that polygon's plane. The earlier "object group id" and
/// "packed angle" readings are refuted.
/// </param>
/// <param name="Unk06">High 16 bits of the <c>SMPathRef</c> index word: always <c>0x8000</c> (top two bits = type 2).</param>
/// <param name="Position">Titi's 0x08 "position, placement frame": the ADT placement frame.</param>
/// <param name="PolygonEdgeIndex">
/// Low 16 bits of the <c>i30</c> edge index: the polygon's edge the point lies on, or <c>-1</c> for
/// a point inside the polygon. The earlier "floor level", "counter" and "node type" readings are refuted.
/// </param>
/// <param name="InteriorMarker">
/// High 16 bits of the edge word: <c>0x3FFF</c> when 0x14 is <c>-1</c> (an interior point, i.e.
/// <c>0x3FFFFFFF</c> = <c>-1</c> in 30 bits with type 0), else <c>0</c>. Verified 265/265 in
/// Titi's corpus and 2406/2406 locally.
/// </param>
public sealed record Pm4MprlEntry(
    ushort TileId,
    short Unk02,
    ushort TouchedMsurIndex,
    ushort Unk06,
    Vector3 Position,
    short PolygonEdgeIndex,
    ushort InteriorMarker)
{
    /// <summary>
    /// <c>SMPathRef</c> <c>u32</c> tile at <c>0x00..0x03</c>:
    /// <c>0xFFFF0000 | y << 8 | x</c> (<c>TileId | (Unk02 << 16)</c>).
    /// </summary>
    public uint RefTileId => (uint)(ushort)TileId | ((uint)(ushort)Unk02 << 16);

    /// <summary>
    /// <c>SMPathRef</c> <c>u30</c> MSUR polygon index at <c>0x04..0x07</c>
    /// (<c>TouchedMsurIndex | (Unk06 << 16)</c> masked to 30 bits).
    /// </summary>
    public uint RefSurfaceIndex => (((uint)TouchedMsurIndex | ((uint)Unk06 << 16)) & 0x3FFF_FFFFu);

    /// <summary>
    /// <c>SMPathRef</c> <c>u2</c> type at <c>0x07</c>; <c>2</c> = surface (all 178,588 contacts).
    /// </summary>
    public byte RefType => (byte)(((uint)TouchedMsurIndex | ((uint)Unk06 << 16)) >> 30);

    /// <summary>
    /// <c>i30</c> edge index at <c>0x14..0x17</c> (<c>-1</c> inside the polygon), sign-extended
    /// from 30 bits; <c>0x3FFFFFFF</c> decodes to <c>-1</c>.
    /// </summary>
    public int EdgeIndex30
    {
        get
        {
            uint packed = (uint)(ushort)PolygonEdgeIndex | ((uint)InteriorMarker << 16);
            return (int)packed << 2 >> 2;
        }
    }

    /// <summary><c>u2</c> type at <c>0x17</c>; <c>0</c> on all 178,588 contacts.</summary>
    public byte EdgeType => (byte)(((uint)(ushort)PolygonEdgeIndex | ((uint)InteriorMarker << 16)) >> 30);

    /// <summary>True for an interior contact (<see cref="EdgeIndex30"/> == <c>-1</c> and <see cref="EdgeType"/> == <c>0</c>).</summary>
    public bool IsInteriorContact => EdgeIndex30 == -1 && EdgeType == 0;
}

public sealed record Pm4MprrEntry(
    ushort Value1,
    ushort Value2)
{
    public bool IsSentinel => Value1 == 0xFFFF;
}

/// <summary>
/// Classification of one fixed 16-byte <c>MPRR</c> block.
/// </summary>
/// <remarks>
/// <c>MPRR</c> is a 16-byte quadtree, not a <c>0xFFFF</c>-delimited run list. The byte at
/// <c>+0x03</c> (the high byte of <see cref="MprrBlock16.Pair0High"/>) is the
/// <c>PATHCELL_FLAGS</c> bitfield (Titi's 2027-01-01 upstream delta, <c>PM4.md#cell-flags</c>):
/// <c>0x01</c> every cell (0 marks an internal quadtree node), <c>0x02</c> walkable,
/// <c>0x04</c> steep, <c>0x08</c> deep liquid (then neither 0x02 nor 0x04), <c>0x10</c> closed
/// (WMO, hole, impassable chunk, or M2 on dry ground), <c>0x20</c> with 0x08 alone = M2 obstacle
/// in water where the cell stays open. Only six leaf values occur on 616 files: 0x03, 0x05, 0x09,
/// 0x11, 0x19 (holes and impassable chunks under deep liquid, not 0x29) and 0x29. These are
/// distinct from <c>PATHSURFACE_FLAGS</c> (the MSUR class byte). Liquid leaves carry bit
/// <c>0x08</c> and a quarter-yard height at <c>+0x04</c>; non-liquid leaves store <c>0xFFFF</c>
/// there. Internal nodes hold four 16-byte block indices in the low words of each pair.
/// </remarks>
public enum MprrBlockKind : byte
{
    /// <summary>Non-liquid leaf: <c>Pair[1] == (0xFFFF, 0x0000)</c>; <c>Pair[2..3]</c> are 512x512 bounds.</summary>
    Leaf = 0,

    /// <summary>Internal quadtree node: four child block indices, all below the block count (<c>PATHCELL_FLAGS 0x01</c> clear).</summary>
    InternalQuadtree = 1,

    /// <summary>Liquid leaf variant: <c>PATHCELL_FLAGS</c> bit <c>0x08</c> set and <c>Pair[1].High == 0</c> (<c>Pair[1].Low</c> is signed quarter-yard height truncated toward zero, so <c>0xFFFF</c> = <c>-0.25 yd</c> is valid).</summary>
    FlaggedVariant = 2,

    /// <summary>Block that matches none of the verified shapes.</summary>
    Unclassified = 3
}

/// <summary>
/// One fixed 16-byte <c>MPRR</c> block (<c>4 x (ushort, ushort)</c>); <c>+0x03</c> is a
/// <c>PATHCELL_FLAGS</c> bitfield, not an opaque leaf type id.
/// </summary>
public readonly record struct MprrBlock16(
    int BlockIndex,
    ushort Pair0Low,
    ushort Pair0High,
    ushort Pair1Low,
    ushort Pair1High,
    ushort MinX,
    ushort MinY,
    ushort MaxX,
    ushort MaxY,
    MprrBlockKind Kind)
{
    /// <summary>First <c>MPRL</c> index owned by a leaf.</summary>
    public ushort MprlFirstIndex => Pair0Low;

    /// <summary>Number of <c>MPRL</c> records owned by a leaf (low byte of <c>Pair0High</c>).</summary>
    public byte MprlCount => (byte)(Pair0High & 0x00FF);

    /// <summary><c>PATHCELL_FLAGS</c> bitfield at <c>+0x03</c> (0 = inner node; non-zero = leaf).</summary>
    public byte HighFlags => (byte)(Pair0High >> 8);

    /// <summary>True when the leaf type carries the liquid bit (<c>0x08</c>).</summary>
    public bool IsLiquid => (HighFlags & 0x08) != 0;

    /// <summary>
    /// Quarter-yard liquid height stored at <c>+0x04</c> as <c>i16</c> truncated toward zero
    /// (<c>int(4 * mean)</c>) on liquid leaves (bit <c>0x08</c> set); <c>0xFFFF</c> sentinel only
    /// on non-liquid leaves. Note <c>-1</c> (<c>0xFFFF</c>) is a valid <c>-0.25 yd</c> liquid height.
    /// </summary>
    public short LiquidHeightQuarterYards => unchecked((short)Pair1Low);

    /// <summary>True when the leaf rectangle is ordered and inside the 512x512 tile grid.</summary>
    public bool BoundsOrdered => MinX <= MaxX && MinY <= MaxY && MaxX < 512 && MaxY < 512;

    /// <summary>True for both leaf shapes.</summary>
    public bool IsLeaf => Kind is MprrBlockKind.Leaf or MprrBlockKind.FlaggedVariant;

    /// <summary>True for an internal quadtree node.</summary>
    public bool IsInternalQuadtree => Kind == MprrBlockKind.InternalQuadtree;

    /// <summary>Four child block indices stored in the low words of each pair.</summary>
    public IReadOnlyList<int> ChildBlockIndices => [Pair0Low, Pair1Low, MinX, MaxX];

    /// <summary>
    /// Classifies a raw 16-byte block. <paramref name="blockCount"/> is the number of 16-byte
    /// blocks in the chunk and is required to validate internal child pointers.
    /// </summary>
    public static MprrBlockKind Classify(
        ushort pair0Low,
        ushort pair0High,
        ushort pair1Low,
        ushort pair1High,
        ushort pair2Low,
        ushort pair2High,
        ushort pair3Low,
        ushort pair3High,
        int blockCount)
    {
        bool hasLeafType = (pair0High >> 8) != 0;
        if (hasLeafType)
        {
            bool hasLiquidBit = ((pair0High >> 8) & 0x08) != 0;
            if (hasLiquidBit && pair1High == 0)
                return MprrBlockKind.FlaggedVariant;

            if (!hasLiquidBit && pair1Low == 0xFFFF && pair1High == 0)
                return MprrBlockKind.Leaf;

            return MprrBlockKind.Unclassified;
        }

        if (pair1High == 0
            && pair2High == 0
            && pair3High == 0
            && pair0Low < blockCount
            && pair1Low < blockCount
            && pair2Low < blockCount
            && pair3Low < blockCount)
        {
            return MprrBlockKind.InternalQuadtree;
        }

        return MprrBlockKind.Unclassified;
    }
}

public sealed record Pm4MdbhEntry(uint DestructibleBuildingCount);

public sealed record Pm4MdbiEntry(uint DestructibleBuildingIndex);

public sealed record Pm4MdbfEntry(string Filename, int RawLength);

public sealed record Pm4MdosEntry(uint DestructibleBuildingIndex, uint DestructionState);

public sealed record Pm4MdsfEntry(uint MsurIndex, uint MdosIndex);

public sealed record Pm4KnownChunkSet(
    Pm4MshdHeader? Mshd,
    IReadOnlyList<Pm4MslkEntry> Mslk,
    IReadOnlyList<Vector3> Mspv,
    IReadOnlyList<uint> Mspi,
    IReadOnlyList<Vector3> Msvt,
    IReadOnlyList<uint> Msvi,
    IReadOnlyList<Pm4MsurEntry> Msur,
    IReadOnlyList<Vector3> Mscn,
    IReadOnlyList<Pm4MprlEntry> Mprl,
    IReadOnlyList<Pm4MprrEntry> Mprr,
    Pm4MdbhEntry? Mdbh,
    IReadOnlyList<Pm4MdbiEntry> Mdbi,
    IReadOnlyList<Pm4MdbfEntry> Mdbf,
    IReadOnlyList<Pm4MdosEntry> Mdos,
    IReadOnlyList<Pm4MdsfEntry> Mdsf);

public sealed record Pm4ExplorationSnapshot(
    uint Version,
    int ChunkCount,
    int MslkCount,
    int MspvCount,
    int MspiCount,
    int MsvtCount,
    int MsviCount,
    int MsurCount,
    int MscnCount,
    int MprlCount,
    int MprrCount,
    Pm4Bounds3? MsvtBounds,
    Pm4Bounds3? MscnBounds,
    Pm4Bounds3? MprlBounds,
    IReadOnlyList<string> Diagnostics);

public sealed record Pm4QuadrantSummary(
    string Plane,
    float MidA,
    float MidB,
    int LowLow,
    int LowHigh,
    int HighLow,
    int HighHigh);

public sealed record Pm4VectorSetSummary(
    string Name,
    int Count,
    Pm4Bounds3? Bounds,
    Vector3? Centroid,
    IReadOnlyList<Pm4QuadrantSummary> Quadrants);

public sealed record Pm4MprlSummary(
    int TotalCount,
    int NormalCount,
    int TerminatorCount,
    short? FloorMin,
    short? FloorMax,
    float? RotationMinDegrees,
    float? RotationMaxDegrees);

public sealed record Pm4Ck24Summary(
    uint Ck24,
    byte Ck24Type,
    ushort Ck24ObjectId,
    int SurfaceCount,
    int TotalIndexCount,
    float AverageHeight,
    int DistinctMscnRefCount);

public sealed record Pm4ChunkSummary(
    string Signature,
    uint Size);

public sealed record Pm4TerminologyEntry(
    string RawField,
    string? LocalAlias,
    string Confidence,
    string Notes);

public sealed record Pm4AnalysisReport(
    string? SourcePath,
    uint Version,
    IReadOnlyList<Pm4ChunkSummary> ChunkOrder,
    IReadOnlyList<string> UnknownChunks,
    Pm4VectorSetSummary Mspv,
    Pm4VectorSetSummary Msvt,
    Pm4VectorSetSummary Mscn,
    Pm4VectorSetSummary MprlPositions,
    Pm4MprlSummary Mprl,
    IReadOnlyList<Pm4TerminologyEntry> Terminology,
    IReadOnlyList<Pm4Ck24Summary> TopCk24Groups,
    IReadOnlyList<string> ResearchNotes,
    IReadOnlyList<string> Diagnostics);

public static class Pm4TerminologyCatalog
{
    private static readonly IReadOnlyList<Pm4TerminologyEntry> InspectEntries =
    [
        new("MSHD", "Tile object box (s1, height, s0)", "high", "Placed MODF+MDDF drawn bounding box dimensions in whole yards, clipped horizontally to the tile's float32 border planes (534, 1, 534 when empty). Root of the 8-level tile k-d tree (Titi PM4.md, 2026-12-29)."),
        new("MSLK._0x00", "TypeFlags (link flag bits)", "high", "Link flags are bits (Titi PM4.md, 2027-01-01): 0x01, 0x02 and 0x04 are mutually exclusive (0x01 = fully shared edge with no portal; 0x02 = collinear portal quad; 0x04 = non-collinear gap link), 0x08 (portal height step > 2/3 yd) comes only with 0x02 or 0x04, and 0x10 (destructible building / MDSF) comes with any — on all 9,458 intra-tile links with both ends in MDSF and none of the other 1,248,104. Spec 304 Phase 0 verified 672,246/672,246 flag-1 edge ordinals. MSLK 0x0C..0x13 is an SMPathRef: u32 tile 0xFFFF0000 | y << 8 | x (0xFFFFFFFF in PD4), u30 target MSUR index + u2 type 2."),
        new("MSUR._0x00", "ClassFlags / PATHSURFACE_FLAGS (NOT elevation strata, NOT PATHCELL_FLAGS)", "high", "PATHSURFACE_FLAGS (Titi PM4.md, 2027-01-01; distinct from MPRR's PATHCELL_FLAGS: indoor floors are walkable without 0x02): 0x10 = WMO surface, 0x02 = outdoor (MOGP 0x8), 0x04 = floor under WMO liquid only (cut like others with 0.5 yd level clearance above liquid surface; walkable down to ~0.25 normal Z, observed [0.14472, 0.29955]); under terrain water no floor has 0x04 (1013 M2 floors on 29 tiles and 12,556 WMO floors >1.5 yd under it lack it), 0x01 = WMO group flag MOGP 0x8000 (most likely 'counts as outdoors', inferred). Class 3 is M2 doodads (0x1C = 0). Steepness is an MPRR cell classification (53 deg, normal Z < 0.601815 in float32)."),
        new("MPRR", "16-byte quadtree nodes (PATHCELL_FLAGS)", "high", "NOT a 4k+3 sentinel list. Inner nodes hold four u32 child node indices; leaves hold an MPRL range, PATHCELL_FLAGS bitfield at 0x03 (Titi PM4.md, 2027-01-01; distinct from MSUR's PATHSURFACE_FLAGS): 0x01 every cell (0 = inner node), 0x02 walkable, 0x04 steep, 0x08 deep liquid (then neither 0x02 nor 0x04), 0x10 closed (WMO, hole, impassable chunk MCNK 0x2, or M2 on dry ground; NOT 'a WMO'), 0x20 with 0x08 alone = M2 obstacle in water, cell stays open (open counterpart of 0x10). Only six leaf values occur on 616 files: 0x03, 0x05, 0x09, 0x11, 0x19 (holes and impassable chunks under deep liquid are 0x19, NOT 0x11 or 0x29), 0x29. Quarter-yard liquid height at 0x04 as i16 truncated toward zero int(4*mean) (0xFFFF sentinel only when bit 0x08 clear; -1 = -0.25 yd is valid on liquid leaves), and a 512x512 cell rectangle at 0x08..0x0F."),
        new("MPRL._0x04", "SMPathRef u30 MSUR polygon index + u2 type 2", "high", "NOT an object-group id and NOT a packed angle. MPRL 0x00..0x07 is an SMPathRef (Titi PM4.md, 2027-01-01), identical to MSLK 0x0C..0x13: u32 tile 0xFFFF0000 | y << 8 | x (0x00..0x03), then u30 MSUR index + u2 type 2 (0x04..0x07, 0x8000 in the last word = top of the 32-bit index, all 178,588 contacts). The u30 index is always < len(MSUR); the point lies on that polygon's plane (pre-pool corners; operator-supplied research + Spec 304 Phase 0)."),
        new("MPRL._0x14", "i30 polygon edge ordinal (-1 inside) + u2 type 0", "high", "MPRL 0x14..0x17 packs an i30 edge index (the polygon's edge the point lies on; -1 = interior point, encoded 0x3FFFFFFF) plus u2 type 0 (all 178,588 contacts). Spec 304 Phase 0: nearest polygon edge equals recorded ordinal for 91.23% of edge points vs 17.07% shuffled; 48,887/48,887 interior points carry the 0x3FFF marker in _0x16 (the top 14 bits of -1 in 30 bits)."),
        new("MSCN", "Path-graph points (frame points + portals)", "high", "MSCN[i<len(MSUR)] is polygon i's graph point from the frame (verified bit-exact); MSCN[len(MSUR)+connectionId] is the portal point. Count identity verified 309/309 files. Earlier 'boundary contour chain' reading superseded."),
        new("MSUR._0x02", "AttributeMask (MISNAMED — it is a COUNT)", "high", "FALSIFIED 2026-08-23 by `pm4 msur-window` over 309 non-empty files: this byte is the LENGTH of a running window into MSLK whose start is _0x18. 517,783/517,783 consecutive pairs satisfy _0x18[n] + _0x02[n] == _0x18[n+1]; the lengths sum to 1,273,335 = the MSLK entry count exactly, with zero out-of-range windows and 100% coverage. It is a scalar count, not a bit mask — the 'Mask' name invites bitwise reading and must go. Rename tracked by spec 185 FR-003."),
        new("MSUR._0x10", "Height", "medium", "Current corpus evidence says this float behaves like a signed plane-distance term, not a generic vertical height."),
        new("MSUR._0x18", "_0x18", "high", "wowdev.wiki calls this _0x18 and describes it as an index into MSCN. FALSIFIED 2026-08-23 by `pm4 msur-window`: it is the START of a running window into MSLK whose length is _0x02. Against MSLK the windows overrun ZERO times, sum to the MSLK count exactly and cover 100%; against MSCN the identical windows overrun 6,240 times and cover only 93.52%. The MscnRefIndex/MscnIndex accessors are therefore misnamed and are tracked for removal by spec 185 FR-003. MSLK.RefIndex inside the window names a NEIGHBOUR surface (98.76% reciprocity), so MSLK is the surface-adjacency graph."),
        new("MSUR._0x1C", "PackedParams; derived CK24/Ck24Type/Ck24ObjectId (ALL MISREADINGS — it is the placement Z, a FLOAT)", "high", "SOLVED 2026-08-23. Read as IEEE-754 this field EQUALS the producing ADT placement's MODF/MDDF Position.Z: bit-exact for 844 of 950 objects (88.84%) via `pm4 placement-z` on the 3.3.5 corpus, against a rotated-correspondence control of 2.26%; median |delta| 0.000000 vs 1.918289. 886 matched WMO placements, 64 M2, and the match yields the SOURCE MODEL FILENAME. Corroborated by r=0.995227 against each object's bbox floor Z (controls -0.125 min X, 0.011 surface count), by a high byte confined to float exponent bands 0x3D-0x43 and their SIGN-SET counterparts 0xBD-0xC3 (negative values are impossible for an id), and by instances of one model sharing an identical value-minZ offset to 3 decimals. CK24/Ck24Type/Ck24ObjectId/Ck24HighByte/Ck24LowByte are therefore all slices of a float and Ck24Type is its exponent band. Grouping by it worked only because distinct placements sit at distinct heights, and it MUST collide for two objects at equal height. Rename and consumer audit tracked by spec 185 FR-003/FR-004. CORRECTION 2026-12-05 (operator-supplied Titi research): on 0x04 WMO liquid floors this field is the LIQUID SURFACE HEIGHT (placement height + WMO liquid height), verified against MLIQ to the last digit - Stormwind canals 101.957 - 6.483 = 95.474; Moonwell 101.957 - 7.636 = 94.321; Undead Ziggurat slime +4.709."),
        new("MSLK._0x04", "ConnectionId (NOT object-group id)", "high", "Dense connection id shared by the two directions of a link; MSCN[len(MSUR)+id] is that connection's portal point. Earlier 'object-group id matching MPRL._0x04' reading refuted by operator-supplied research (2026-12-04) and Spec 304 Phase 0.")
    ];

    public static IReadOnlyList<Pm4TerminologyEntry> ForInspectReport() => InspectEntries;

    public static IReadOnlyList<Pm4TerminologyEntry> ForCk24Forensics() => InspectEntries;
}

public sealed record Pm4ChunkDecodeAudit(
    string Signature,
    int ChunkCount,
    ulong TotalBytes,
    uint MinChunkSize,
    uint MaxChunkSize,
    int DistinctSizeCount,
    int EntryCount,
    bool HasMeaningfulData,
    int StrideRemainderCount,
    IReadOnlyList<uint> ExampleSizes);

public sealed record Pm4ReferenceAudit(
    string Name,
    int TotalCount,
    int ValidCount,
    int InvalidCount,
    IReadOnlyList<string> Examples);

public sealed record Pm4DecodeAuditReport(
    string? SourcePath,
    uint Version,
    int ChunkCount,
    int RecognizedChunkCount,
    int UnknownChunkCount,
    bool HasTrailingBytesDiagnostic,
    bool HasOverrunDiagnostic,
    IReadOnlyList<Pm4ChunkDecodeAudit> ChunkAudits,
    IReadOnlyList<Pm4ReferenceAudit> ReferenceAudits,
    IReadOnlyList<string> UnknownChunkSignatures,
    IReadOnlyList<string> Diagnostics);

public sealed record Pm4CorpusChunkAudit(
    string Signature,
    int FileCount,
    int DataFileCount,
    int TotalChunkCount,
    ulong TotalBytes,
    uint MinChunkSize,
    uint MaxChunkSize,
    int DistinctSizeCount,
    int TotalEntryCount,
    int FilesWithStrideRemainders,
    bool IsCommon,
    IReadOnlyList<uint> ExampleSizes);

public sealed record Pm4CorpusReferenceAudit(
    string Name,
    int TotalCount,
    int InvalidCount,
    IReadOnlyList<string> ExampleFailures);

public sealed record Pm4CorpusAuditReport(
    string InputDirectory,
    int FileCount,
    int FilesWithDiagnostics,
    int FilesWithUnknownChunks,
    IReadOnlyList<Pm4CorpusChunkAudit> ChunkAudits,
    IReadOnlyList<Pm4CorpusReferenceAudit> ReferenceAudits,
    IReadOnlyList<string> UnknownChunkSignatures,
    IReadOnlyList<string> Diagnostics);

public sealed record Pm4ValueFrequency(
    string Value,
    int Count);

public sealed record Pm4FieldDistribution(
    string Field,
    int TotalCount,
    int DistinctCount,
    string? Range,
    IReadOnlyList<Pm4ValueFrequency> TopValues,
    string? Notes);

public sealed record Pm4RelationshipEdgeSummary(
    string Edge,
    string Status,
    int Fits,
    int Misses,
    string Evidence,
    string NextStep);

public sealed record Pm4Ck24ObjectIdReuseCase(
    string? SourcePath,
    int? TileX,
    int? TileY,
    ushort Ck24ObjectId,
    int DistinctCk24Count,
    int DistinctTypeCount,
    int SurfaceCount,
    IReadOnlyList<Pm4ValueFrequency> TopCk24Values);

public sealed record Pm4LinkageIdentitySummary(
    int DistinctCk24Count,
    int DistinctCk24ObjectIdCount,
    int ObjectIdGroupsAnalyzed,
    int ReusedObjectIdGroupCount,
    int ReusedAcrossTypeGroupCount,
    IReadOnlyList<Pm4Ck24ObjectIdReuseCase> TopReuseCases);

public sealed record Pm4LinkageMismatchFamily(
    string FamilyKey,
    int FileCount,
    int EntryCount,
    int DistinctGroupObjectIdCount,
    int DistinctLow16ObjectIdCount,
    int DistinctRefIndexCount,
    int MatchingCk24ObjectIdEntryCount,
    int MatchingFullCk24EntryCount,
    int EntriesInFilesWithMscn,
    int EntriesInFilesWithBadMdos,
    IReadOnlyList<Pm4ValueFrequency> CandidateDomains,
    IReadOnlyList<Pm4ValueFrequency> TopLow16ObjectIds,
    IReadOnlyList<Pm4LinkageMismatchExample> TopExamples);

public sealed record Pm4LinkageMismatchExample(
    string? SourcePath,
    int? TileX,
    int? TileY,
    ushort RefIndex,
    uint GroupObjectId,
    ushort GroupObjectLow16,
    uint GroupObjectLow24,
    uint LinkId,
    byte TypeFlags,
    byte Subtype,
    ushort SystemFlag,
    IReadOnlyList<string> CandidateDomains,
    bool Low16MatchesCk24ObjectId,
    bool Low24MatchesCk24,
    bool FileHasMscn,
    bool FileHasBadMdos);

public sealed record Pm4BadMscnRefCluster(
    string? SourcePath,
    int? TileX,
    int? TileY,
    uint Ck24,
    byte Ck24Type,
    ushort Ck24ObjectId,
    int SurfaceCount,
    int InvalidMscnRefCount,
    int ValidMscnRefCount,
    int DistinctInvalidMscnRefCount,
    int DistinctValidMscnRefCount,
    int MeshVertexCount);

public sealed record Pm4LinkageReport(
    string InputDirectory,
    int FileCount,
    int FilesWithRefIndexMismatches,
    int FilesWithBadMdos,
    int TotalRefIndexMismatchCount,
    IReadOnlyList<Pm4RelationshipEdgeSummary> Relationships,
    Pm4LinkageIdentitySummary IdentitySummary,
    IReadOnlyList<Pm4FieldDistribution> Distributions,
    IReadOnlyList<Pm4LinkageMismatchFamily> TopMismatchFamilies,
    IReadOnlyList<Pm4BadMscnRefCluster> TopBadMscnRefClusters,
    IReadOnlyList<string> Notes);

public sealed record Pm4MscnCoordinateSummary(
    int TotalPointCount,
    int SwappedWorldTileFitCount,
    int RawWorldTileFitCount,
    int AmbiguousWorldTileFitCount,
    int TileLocalLikeCount,
    int NeitherFitCount,
    int FilesSwappedDominant,
    int FilesRawDominant,
    int FilesTileLocalDominant,
    int FilesNoDominant);

public sealed record Pm4MscnClusterExample(
    string? SourcePath,
    int? TileX,
    int? TileY,
    uint Ck24,
    byte Ck24Type,
    ushort Ck24ObjectId,
    int SurfaceCount,
    int ValidMscnRefCount,
    int DistinctMscnRefCount,
    int InvalidMscnRefCount,
    int MeshVertexCount,
    string AlignmentMode);

public sealed record Pm4MscnRelationshipReport(
    string InputDirectory,
    int FileCount,
    int FilesWithMscn,
    int FilesWithTileCoordinates,
    int TotalMscnPointCount,
    IReadOnlyList<Pm4RelationshipEdgeSummary> Relationships,
    Pm4MscnCoordinateSummary CoordinateSpace,
    IReadOnlyList<Pm4FieldDistribution> ClusterDistributions,
    IReadOnlyList<Pm4MscnClusterExample> TopNonZeroClusters,
    IReadOnlyList<Pm4MscnClusterExample> TopZeroClusters,
    IReadOnlyList<Pm4MscnClusterExample> TopInvalidMscnRefClusters,
    IReadOnlyList<string> Notes);

public sealed record Pm4MspiInterpretationSummary(
    int ActiveLinkCount,
    int IndicesModeOnlyCount,
    int TrianglesModeOnlyCount,
    int BothModesCount,
    int NeitherModeCount);

public sealed record Pm4LinkIdPatternSummary(
    int TotalCount,
    int SentinelTileLinkCount,
    int ZeroCount,
    int OtherCount,
    IReadOnlyList<Pm4ValueFrequency> TopDecodedTiles,
    IReadOnlyList<Pm4ValueFrequency> TopOtherValues);

public sealed record Pm4UnknownFinding(
    string Name,
    string Status,
    string Evidence,
    string NextStep);

public sealed record Pm4MslkFamilySummary(
    string FamilyKey,
    int FileCount,
    int EntryCount,
    int DirectMsurFitCount,
    int DirectMprlFitCount,
    int NonZeroGroupObjectIdCount,
    int GroupObjectIdMatchesMprlKeyCount,
    int ZeroLinkIdCount,
    int SentinelTileLinkCount,
    int OtherLinkIdCount,
    int ActiveMspiWindowCount,
    int DistinctRefIndexCount,
    int DistinctGroupObjectIdCount,
    IReadOnlyList<Pm4ValueFrequency> TopMismatchDomains,
    IReadOnlyList<Pm4ValueFrequency> TopDecodedTiles);

public sealed record Pm4MsurFamilySummary(
    string FamilyKey,
    int FileCount,
    int SurfaceCount,
    int DistinctCk24Count,
    int DistinctCk24TypeCount,
    int DistinctCk24ObjectIdCount,
    int DistinctMscnRefCount,
    int IncomingMslkCount,
    int DistinctIncomingMslkFamilyCount,
    double AverageIndexCount,
    double AveragePlaneDistance,
    double AverageNormalZ,
    IReadOnlyList<Pm4ValueFrequency> TopCk24Types,
    IReadOnlyList<Pm4ValueFrequency> TopCk24Values);

public sealed record Pm4UnknownsReport(
    string InputDirectory,
    int FileCount,
    int NonEmptyFileCount,
    IReadOnlyList<Pm4CorpusChunkAudit> ChunkPopulation,
    IReadOnlyList<Pm4RelationshipEdgeSummary> Relationships,
    IReadOnlyList<Pm4FieldDistribution> FieldDistributions,
    IReadOnlyList<Pm4MslkFamilySummary> TopMslkFamilies,
    IReadOnlyList<Pm4MsurFamilySummary> TopMsurFamilies,
    Pm4LinkIdPatternSummary LinkIdPatterns,
    Pm4MspiInterpretationSummary MspiInterpretation,
    IReadOnlyList<Pm4UnknownFinding> Unknowns,
    IReadOnlyList<string> Notes);

public sealed record Pm4MshdMetricCorrelation(
    string Metric,
    int ExactMatchCount,
    int WithinOneCount,
    double PearsonCorrelation);

public sealed record Pm4MshdFieldSummary(
    string Field,
    int DistinctCount,
    int ZeroCount,
    int NonZeroCount,
    IReadOnlyList<Pm4ValueFrequency> TopValues,
    IReadOnlyList<Pm4MshdMetricCorrelation> MetricCorrelations);

public sealed record Pm4MshdRelationshipSummary(
    string Relationship,
    int MatchCount,
    int FileCount,
    string Notes);

public sealed record Pm4MshdTilePackingSummary(
    string Hypothesis,
    int MatchCount,
    int FileCount,
    string Notes);

public sealed record Pm4MshdField04TileReuseCase(
    uint Field04,
    int TileCount,
    IReadOnlyList<string> TileCoordinates);

public sealed record Pm4MshdTileReuseSummary(
    int FilesWithTileCoordinates,
    int DistinctTileCount,
    int DistinctField04Count,
    int SingleTileField04Count,
    int MultiTileField04Count,
    IReadOnlyList<Pm4MshdField04TileReuseCase> TopMultiTileField04Values);

public sealed record Pm4CrossTileCk24Record(
    uint Ck24,
    byte Ck24Type,
    ushort Ck24ObjectId,
    IReadOnlyList<string> TileCoordinates,
    int DistinctField04Count,
    IReadOnlyList<uint> Field04Values,
    int TotalSurfaces,
    int TotalMscnRefs,
    int TotalMprlRefs);

public sealed record Pm4CrossTileTileSummary(
    string TileCoordinate,
    int Ck24GroupCount,
    int SurfaceCount,
    int MslkCount,
    int MscnCount,
    int MprlCount,
    uint MshdField00,
    uint MshdField04,
    uint MshdField08,
    bool HasAdtPlacements,
    int AdtWmoCount,
    int AdtM2Count);

public sealed record Pm4CrossTileReport(
    string InputDirectory,
    int TotalFiles,
    int NonEmptyFiles,
    int AdtTilesWithPlacements,
    int TotalDistinctCk24,
    int CrossTileCk24Count,
    int CrossTileCk24MultiField04Count,
    int MergedObjectCount,
    IReadOnlyList<Pm4CrossTileCk24Record> TopCrossTileCk24,
    IReadOnlyList<Pm4CrossTileTileSummary> TileSummaries,
    IReadOnlyList<string> Notes);

public sealed record Pm4MshdReport(
    string InputDirectory,
    int FileCount,
    int FilesWithMshd,
    IReadOnlyList<Pm4MshdFieldSummary> Fields,
    IReadOnlyList<Pm4MshdRelationshipSummary> Relationships,
    IReadOnlyList<Pm4MshdTilePackingSummary> TilePackingHypotheses,
    Pm4MshdTileReuseSummary TileReuse,
    IReadOnlyList<string> Notes);

public sealed record Pm4BondStatsPerFileEntry(
    string SourcePath,
    int? TileX,
    int? TileY,
    int SurfaceCount,
    int DistinctCk24Types,
    IReadOnlyList<Pm4ValueFrequency> HighByteReuseDistribution,
    IReadOnlyList<Pm4ValueFrequency> LowByteReuseDistribution,
    IReadOnlyList<Pm4ValueFrequency> CombinedReuseDistribution,
    IReadOnlyList<Pm4BondStatsTypeBucketEntry> TypeBucketBreakdown);

public sealed record Pm4BondStatsTypeBucketEntry(
    byte Ck24Type,
    string TypeLabel,
    int SurfaceCount,
    int DistinctHighBytes,
    int DistinctLowBytes,
    int DistinctCombinedIds,
    IReadOnlyList<Pm4ValueFrequency> TopHighByteValues,
    IReadOnlyList<Pm4ValueFrequency> TopLowByteValues);

public sealed record Pm4BondStatsCrossTabulation(
    int TotalPairs,
    int DistinctHighByteValues,
    int DistinctLowByteValues,
    IReadOnlyList<Pm4BondStatsBytePair> TopPairsByCount,
    IReadOnlyList<Pm4BondStatsBytePair> TopPairsByHighByte,
    IReadOnlyList<Pm4BondStatsBytePair> TopPairsByLowByte);

public sealed record Pm4BondStatsBytePair(
    byte HighByte,
    byte LowByte,
    int SurfaceCount,
    int FileCount,
    IReadOnlyList<byte> AssociatedCk24Types);

public sealed record Pm4BondStatsReport(
    string InputDirectory,
    int FileCount,
    int TotalSurfaceCount,
    int ZeroCk24SurfaceCount,
    int DistinctCk24Values,
    int DistinctCk24Types,
    Pm4BondStatsCrossTabulation CrossTabulation,
    IReadOnlyList<Pm4BondStatsPerFileEntry> PerFileEntries,
    IReadOnlyList<string> Notes);
