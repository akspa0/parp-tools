using System.Buffers.Binary;
using System.Numerics;
using WowViewer.Core.Chunks;
using WowViewer.Core.IO.Chunked;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.Mdx;
using WowViewer.Core.Maps;
using WowViewer.Core.Mdx;
using WowViewer.Core.Wmo;

namespace WowViewer.Core.IO.PM4Terrain;

/// <summary>
/// Full WMO group <c>MLIQ</c> liquid payload.
/// Binary layout (verified against <c>WmoGroupLiquidSummaryReader</c>):
/// 30-byte header (<c>int32 xVerts, int32 yVerts, int32 xGrid, int32 yGrid, float3 origin, uint16 materialId</c>),
/// followed by <c>xVerts * yVerts</c> 8-byte <c>SMOLVert</c> entries (float height at offset +4),
/// followed by <c>xGrid * yGrid</c> 1-byte <c>SMOLTile</c> flags.
/// </summary>
public sealed record Pm4RawWmoLiquid(
    Vector3 Origin, int XVerts, int YVerts, int XGrid, int YGrid,
    ushort MaterialId, float[] Heights, byte[] TileFlags);

/// <summary>
/// Single 16-byte WMO group <c>MOBN</c> BSP tree node (verified against <c>WmoGroupBspNodeSummaryReader</c>).
/// Offsets: <c>0x00 Flags (u16)</c>, <c>0x02 NegativeChild (i16)</c>, <c>0x04 PositiveChild (i16)</c>,
/// <c>0x06 FaceCount (u16)</c>, <c>0x08 FaceStart (u32)</c>, <c>0x0C PlaneDistance (f32)</c>.
/// </summary>
public sealed record Pm4RawWmoBspNode(
    ushort Flags, short NegativeChild, short PositiveChild,
    ushort FaceCount, uint FaceStart, float PlaneDistance);

/// <summary>
/// Read-only WMO group geometry combining <c>MOGP</c> header metadata with <c>MOVT</c>, <c>MOVI</c>/<c>MOIN</c>,
/// <c>MOPY</c>, optional <c>MLIQ</c>, and optional <c>MOBN</c>/<c>MOBR</c>.
/// </summary>
public sealed record Pm4RawWmoGroupGeometry(
    int GroupIndex, uint MogpFlags, Vector3 BoundsMin, Vector3 BoundsMax,
    Vector3[] Vertices, ushort[] Indices, byte[] FaceFlags, byte[] FaceMaterials,
    Pm4RawWmoLiquid? Liquid, Pm4RawWmoBspNode[] BspNodes, ushort[] BspFaceRefs);

/// <summary>Legacy per-<c>MCNK</c> <c>MCLQ</c> liquid data extracted via frozen <see cref="AdtMclqReader"/>.</summary>
public sealed record Pm4RawMclqCellLiquid(
    int ChunkIndex, float BaseHeight, float[] CornerHeights, byte[] TileFlags);

/// <summary>
/// Read-only 0.5.3 MDX collision mesh extracted via frozen <see cref="MdxCollisionReader"/>
/// (with optional bounds fallback from <see cref="MdxSummaryReader"/>).
/// </summary>
public sealed record Pm4RawMdxCollision(
    Vector3 BoundsMin, Vector3 BoundsMax, Vector3[] Vertices, ushort[] Indices);

/// <summary>
/// Read-only multi-era <c>MD20</c>/<c>MD21</c> M2 header bounds and collision mesh extracted
/// without reading color or texture-transform animation tracks. Supports 3.0.2–3.3.5+
/// (<c>Δ = 0x00</c>), 1.12/2.x/3.0.1 alpha (<c>Δ = 0x0C</c>), 1.0.0 beta-3 (<c>Δ = 0x14</c>),
/// and <c>Δ = 0x04</c> embedded-view headers.
/// </summary>
public sealed record Pm4RawM2Collision(
    uint Version, int HeaderDelta,
    Vector3 BoundsMin, Vector3 BoundsMax,
    Vector3 CollisionBoundsMin, Vector3 CollisionBoundsMax,
    Vector3[] Vertices, ushort[] Indices);

/// <summary>
/// Spec 329 T007 read-only extraction helpers bridging gaps in frozen WMO/ADT/MDX readers
/// without modifying any frozen reader files.
/// </summary>
public static class Pm4AssetGeometryReaders
{
    private const int MinimumMogpHeaderSize = 0x38;
    private const int StandardMogpHeaderSize = 0x44;
    private const int LegacyMogpHeaderSize = 0x80;
    private const int MliqHeaderSize = 30;
    private const int MliqVertexStride = 8;
    private const int MobnNodeStride = 16;
    private const int MobrRefStride = 2;
    private const int Vector3Stride = 12;
    private const int IndexStride = 2;
    private const int RootMcnkHeaderSize = 128;
    private const int TileChunksPerAxis = 16;
    private const int MddfEntrySize = 0x24;
    private const int MddfScaleOffset = 0x20;
    private const int ModfEntrySize = 0x40;
    private const int ModfScaleOffset = 0x3E;
    private const uint Md20Magic = 0x3032444Du;
    private const uint Md21Magic = 0x3132444Du;
    private const int MinMd20HeaderSize = 0xF0;
    private const float MaxPlausibleBoundMagnitude = 100_000f;
    private static readonly int[] M2HeaderDeltas = [0x00, 0x0C, 0x14, 0x04, 0x08];

    private enum BoundsClass { Invalid, EmptySentinel, Zero, ValidNonEmpty }

    private static readonly HashSet<FourCC> KnownWmoSubchunkIds =
    [
        WmoChunkIds.Mopy, WmoChunkIds.Movi, WmoChunkIds.Moin, WmoChunkIds.Movt,
        WmoChunkIds.Monr, WmoChunkIds.Motv, WmoChunkIds.Moba, WmoChunkIds.Molr,
        WmoChunkIds.Mobn, WmoChunkIds.Mobr, WmoChunkIds.Mocv, WmoChunkIds.Mliq,
        WmoChunkIds.Modr,
    ];

    /// <summary>
    /// Parses a WMO group file payload, extracting <c>MOGP</c> header flags/bounds along with
    /// <c>MOVT</c>, <c>MOVI</c>/<c>MOIN</c>, <c>MOPY</c>, optional <c>MLIQ</c>, and optional <c>MOBN</c>/<c>MOBR</c>.
    /// Uses <see cref="ChunkHeaderReader.TryRead"/> so reversed-on-disk FourCCs (e.g. <c>"PGOM"</c>)
    /// decode cleanly to <see cref="WmoChunkIds"/> constants.
    /// Returns <c>null</c> when <c>MOGP 0x80</c> marks an unreachable group, so it is skipped as
    /// both a floor source and a sight/cover blocker (Titi's <c>MakePathing</c> rule).
    /// </summary>
    public static Pm4RawWmoGroupGeometry? ReadWmoGroupGeometry(ReadOnlySpan<byte> wmoGroupBytes, int groupIndex)
    {
        if (wmoGroupBytes.Length < ChunkHeader.SizeInBytes)
            return null;

        uint? version = null;
        ReadOnlySpan<byte> mogp = default;
        bool foundMogp = false;

        int topOffset = 0;
        while (topOffset <= wmoGroupBytes.Length - ChunkHeader.SizeInBytes)
        {
            if (!ChunkHeaderReader.TryRead(wmoGroupBytes.Slice(topOffset, ChunkHeader.SizeInBytes), out ChunkHeader header))
                break;

            int dataOffset = topOffset + ChunkHeader.SizeInBytes;
            long nextOffset = (long)dataOffset + header.Size;
            if (nextOffset > wmoGroupBytes.Length)
                break;

            int payloadLength = checked((int)header.Size);
            if (header.Id == WmoChunkIds.Mver && payloadLength >= sizeof(uint))
            {
                version = BinaryPrimitives.ReadUInt32LittleEndian(wmoGroupBytes.Slice(dataOffset, sizeof(uint)));
            }
            else if (header.Id == WmoChunkIds.Mogp)
            {
                mogp = wmoGroupBytes.Slice(dataOffset, payloadLength);
                foundMogp = true;
                break;
            }

            topOffset = checked((int)nextOffset);
        }

        if (!foundMogp || mogp.Length < MinimumMogpHeaderSize)
            return null;

        // Verified against WmoGroupSummaryReader: flags @ 0x08, boundsMin @ 0x0C, boundsMax @ 0x18.
        uint mogpFlags = BinaryPrimitives.ReadUInt32LittleEndian(mogp.Slice(0x08, sizeof(uint)));
        // MOGP 0x80 marks an unreachable WMO group: skip it as both floor and sight blocker.
        if ((mogpFlags & 0x80) != 0)
            return null;

        Vector3 boundsMin = ReadVector3(mogp.Slice(0x0C, Vector3Stride));
        Vector3 boundsMax = ReadVector3(mogp.Slice(0x18, Vector3Stride));

        int subchunkStart = FindMogpHeaderSize(mogp);
        Vector3[] vertices = [];
        ushort[] indices = [];
        bool hasMovi = false;
        ReadOnlySpan<byte> mopyPayload = default;
        bool hasMopy = false;
        Pm4RawWmoLiquid? liquid = null;
        Pm4RawWmoBspNode[] bspNodes = [];
        ushort[] bspFaceRefs = [];

        int offset = subchunkStart;
        while (offset <= mogp.Length - ChunkHeader.SizeInBytes)
        {
            if (!ChunkHeaderReader.TryRead(mogp.Slice(offset, ChunkHeader.SizeInBytes), out ChunkHeader header))
                break;

            int dataOffset = offset + ChunkHeader.SizeInBytes;
            long nextOffset = (long)dataOffset + header.Size;
            if (nextOffset > mogp.Length)
                break;

            ReadOnlySpan<byte> payload = mogp.Slice(dataOffset, checked((int)header.Size));

            if (header.Id == WmoChunkIds.Movt && vertices.Length == 0)
                vertices = ReadVertices(payload);
            else if (header.Id == WmoChunkIds.Movi && !hasMovi)
            {
                indices = ReadUInt16Array(payload);
                hasMovi = true;
            }
            else if (header.Id == WmoChunkIds.Moin && !hasMovi && indices.Length == 0)
                indices = ReadUInt16Array(payload);
            else if (header.Id == WmoChunkIds.Mopy && !hasMopy)
            {
                mopyPayload = payload;
                hasMopy = true;
            }
            else if (header.Id == WmoChunkIds.Mliq && liquid is null)
                liquid = ReadWmoLiquid(payload);
            else if (header.Id == WmoChunkIds.Mobn && bspNodes.Length == 0)
                bspNodes = ReadWmoBspNodes(payload);
            else if (header.Id == WmoChunkIds.Mobr && bspFaceRefs.Length == 0)
                bspFaceRefs = ReadWmoBspFaceRefs(payload);

            offset = checked((int)nextOffset);
        }

        (byte[] faceFlags, byte[] faceMaterials) = hasMopy
            ? ReadMopy(mopyPayload, version, indices.Length)
            : ([], []);

        return new Pm4RawWmoGroupGeometry(
            groupIndex, mogpFlags, boundsMin, boundsMax,
            vertices, indices, faceFlags, faceMaterials,
            liquid, bspNodes, bspFaceRefs);
    }

    /// <summary>
    /// Parses a raw WMO <c>MLIQ</c> subchunk payload into per-vertex heights and per-tile flags.
    /// Verified against <c>WmoGroupLiquidSummaryReader</c>.
    /// </summary>
    public static Pm4RawWmoLiquid? ReadWmoLiquid(ReadOnlySpan<byte> mliqPayload)
    {
        if (mliqPayload.Length < MliqHeaderSize)
            return null;

        int xVerts = BinaryPrimitives.ReadInt32LittleEndian(mliqPayload.Slice(0, 4));
        int yVerts = BinaryPrimitives.ReadInt32LittleEndian(mliqPayload.Slice(4, 4));
        int xGrid = BinaryPrimitives.ReadInt32LittleEndian(mliqPayload.Slice(8, 4));
        int yGrid = BinaryPrimitives.ReadInt32LittleEndian(mliqPayload.Slice(12, 4));
        if (xVerts <= 0 || yVerts <= 0 || xGrid < 0 || yGrid < 0)
            return null;

        long vertexCountLong = (long)xVerts * yVerts;
        long vertexBytesLong = vertexCountLong * MliqVertexStride;
        if (vertexCountLong > int.MaxValue || MliqHeaderSize + vertexBytesLong > mliqPayload.Length)
            return null;

        long tileCountLong = (long)xGrid * yGrid;
        if (tileCountLong > int.MaxValue)
            return null;

        Vector3 origin = ReadVector3(mliqPayload.Slice(16, Vector3Stride));
        ushort materialId = BinaryPrimitives.ReadUInt16LittleEndian(mliqPayload.Slice(28, 2));

        int vertexCount = (int)vertexCountLong;
        float[] heights = new float[vertexCount];
        int vertexOffset = MliqHeaderSize;
        for (int i = 0; i < vertexCount; i++)
        {
            // SMOLVert layout is 8 bytes; float height sits at bytes 4..8.
            heights[i] = BinaryPrimitives.ReadSingleLittleEndian(mliqPayload.Slice(vertexOffset + 4, sizeof(float)));
            vertexOffset += MliqVertexStride;
        }

        int tileCount = (int)tileCountLong;
        byte[] tileFlags = new byte[tileCount];
        int tileOffset = MliqHeaderSize + (int)vertexBytesLong;
        int availableTileBytes = Math.Min(tileCount, Math.Max(0, mliqPayload.Length - tileOffset));
        if (availableTileBytes > 0)
            mliqPayload.Slice(tileOffset, availableTileBytes).CopyTo(tileFlags);

        return new Pm4RawWmoLiquid(origin, xVerts, yVerts, xGrid, yGrid, materialId, heights, tileFlags);
    }

    /// <summary>
    /// Parses a raw WMO <c>MOBN</c> subchunk payload into 16-byte BSP node records.
    /// Verified against <c>WmoGroupBspNodeSummaryReader</c>.
    /// </summary>
    public static Pm4RawWmoBspNode[] ReadWmoBspNodes(ReadOnlySpan<byte> mobnPayload)
    {
        if (mobnPayload.Length < MobnNodeStride || mobnPayload.Length % MobnNodeStride != 0)
            return [];

        int count = mobnPayload.Length / MobnNodeStride;
        Pm4RawWmoBspNode[] nodes = new Pm4RawWmoBspNode[count];
        for (int i = 0; i < count; i++)
        {
            ReadOnlySpan<byte> node = mobnPayload.Slice(i * MobnNodeStride, MobnNodeStride);
            nodes[i] = new Pm4RawWmoBspNode(
                Flags: BinaryPrimitives.ReadUInt16LittleEndian(node.Slice(0, 2)),
                NegativeChild: BinaryPrimitives.ReadInt16LittleEndian(node.Slice(2, 2)),
                PositiveChild: BinaryPrimitives.ReadInt16LittleEndian(node.Slice(4, 2)),
                FaceCount: BinaryPrimitives.ReadUInt16LittleEndian(node.Slice(6, 2)),
                FaceStart: BinaryPrimitives.ReadUInt32LittleEndian(node.Slice(8, 4)),
                PlaneDistance: BinaryPrimitives.ReadSingleLittleEndian(node.Slice(12, 4)));
        }

        return nodes;
    }

    /// <summary>
    /// Parses a raw WMO <c>MOBR</c> subchunk payload into <c>ushort</c> face indices.
    /// Verified against <c>WmoGroupBspFaceSummaryReader</c>.
    /// </summary>
    public static ushort[] ReadWmoBspFaceRefs(ReadOnlySpan<byte> mobrPayload)
    {
        if (mobrPayload.Length < MobrRefStride || mobrPayload.Length % MobrRefStride != 0)
            return [];

        return ReadUInt16Array(mobrPayload);
    }

    /// <summary>
    /// Extracts legacy per-<c>MCNK</c> <c>MCLQ</c> liquid cells from a root ADT byte buffer
    /// by delegating to the frozen <see cref="AdtMclqReader.Read(byte[], AdtFormatProfile)"/>.
    /// Uses <see cref="AdtFormatProfiles.AdtProfile060070Baseline"/>.
    /// </summary>
    public static IReadOnlyList<Pm4RawMclqCellLiquid> ReadLegacyAdtMclq(byte[] adtBytes)
        => ReadLegacyAdtMclq(adtBytes, AdtFormatProfiles.AdtProfile060070Baseline);

    /// <summary>
    /// Extracts legacy per-<c>MCNK</c> <c>MCLQ</c> liquid cells using an explicit <see cref="AdtFormatProfile"/>.
    /// </summary>
    public static IReadOnlyList<Pm4RawMclqCellLiquid> ReadLegacyAdtMclq(byte[] adtBytes, AdtFormatProfile profile)
    {
        ArgumentNullException.ThrowIfNull(adtBytes);
        ArgumentNullException.ThrowIfNull(profile);

        if (adtBytes.Length < ChunkHeader.SizeInBytes)
            return [];

        using MemoryStream stream = new(adtBytes, writable: false);
        IReadOnlyList<ChunkSpan> chunks = ChunkedFileReader.ReadTopLevelChunks(stream, padOddChunkSizes: false);
        List<Pm4RawMclqCellLiquid> results = [];
        int ordinal = 0;

        foreach (ChunkSpan chunk in chunks)
        {
            if (chunk.Header.Id != MapChunkIds.Mcnk)
                continue;

            int currentOrdinal = ordinal++;
            if (chunk.Header.Size < RootMcnkHeaderSize)
                continue;

            int payloadLength = checked((int)chunk.Header.Size);
            int dataOffset = checked((int)chunk.DataOffset);
            if (dataOffset + payloadLength > adtBytes.Length)
                break;

            byte[] mcnkPayload = new byte[payloadLength];
            Buffer.BlockCopy(adtBytes, dataOffset, mcnkPayload, 0, payloadLength);

            int chunkX = BinaryPrimitives.ReadInt32LittleEndian(mcnkPayload.AsSpan(0x04, sizeof(int)));
            int chunkY = BinaryPrimitives.ReadInt32LittleEndian(mcnkPayload.AsSpan(0x08, sizeof(int)));
            int chunkIndex = (uint)chunkX < TileChunksPerAxis && (uint)chunkY < TileChunksPerAxis
                ? (chunkY * TileChunksPerAxis) + chunkX
                : currentOrdinal;

            AdtMclqData? mclq = AdtMclqReader.Read(mcnkPayload, profile);
            if (mclq is null)
                continue;

            float baseHeight = float.IsFinite(mclq.MinHeight)
                ? mclq.MinHeight
                : float.IsFinite(mclq.MaxHeight) ? mclq.MaxHeight : 0f;

            results.Add(new Pm4RawMclqCellLiquid(chunkIndex, baseHeight, mclq.Heights, mclq.TileFlags));
        }

        return results;
    }

    /// <summary>
    /// Reads optional 0.5.3 MDX collision geometry from a byte array by delegating to frozen
    /// <see cref="MdxCollisionReader"/> (and <see cref="MdxSummaryReader"/> when bounds are missing).
    /// </summary>
    public static Pm4RawMdxCollision? ReadMdxCollision(byte[] mdxBytes, string? virtualPath = null)
    {
        ArgumentNullException.ThrowIfNull(mdxBytes);
        if (mdxBytes.Length < 4)
            return null;

        using MemoryStream stream = new(mdxBytes, writable: false);
        return ReadMdxCollision(stream, virtualPath);
    }

    /// <summary>
    /// Reads optional 0.5.3 MDX collision geometry from a stream by delegating to frozen
    /// <see cref="MdxCollisionReader"/> (and <see cref="MdxSummaryReader"/> when bounds are missing).
    /// </summary>
    public static Pm4RawMdxCollision? ReadMdxCollision(Stream stream, string? virtualPath = null)
    {
        ArgumentNullException.ThrowIfNull(stream);

        string sourcePath = string.IsNullOrWhiteSpace(virtualPath) ? "<memory>" : virtualPath;
        Stream seekableStream = stream;
        MemoryStream? buffered = null;

        try
        {
            if (!stream.CanSeek)
            {
                buffered = new MemoryStream();
                stream.CopyTo(buffered);
                buffered.Position = 0;
                seekableStream = buffered;
            }

            if (seekableStream.Length < 4)
                return null;

            MdxCollisionFile collisionFile = MdxCollisionReader.Read(seekableStream, sourcePath);
            MdxCollisionMesh? collision = collisionFile.Collision;
            if (collision is null)
                return null;

            Vector3? boundsMin = collision.BoundsMin;
            Vector3? boundsMax = collision.BoundsMax;
            if (boundsMin is null || boundsMax is null)
            {
                MdxSummary summary = MdxSummaryReader.Read(seekableStream, sourcePath);
                boundsMin ??= summary.BoundsMin;
                boundsMax ??= summary.BoundsMax;
            }

            Vector3[] vertices = collision.Vertices as Vector3[] ?? [.. collision.Vertices];
            ushort[] indices = collision.TriangleIndices as ushort[] ?? [.. collision.TriangleIndices];
            return new Pm4RawMdxCollision(boundsMin ?? Vector3.Zero, boundsMax ?? Vector3.Zero, vertices, indices);
        }
        finally
        {
            buffered?.Dispose();
        }
    }

    /// <summary>
    /// Converts a normalized floating-point placement scale (1.0 = 1024) to raw 1024-unit integer scale.
    /// </summary>
    public static int ToRawScale1024(float normalizedScale)
        => (int)MathF.Round(normalizedScale * 1024f);

    /// <summary>
    /// Extracts the raw 1024-unit placement scale from an <see cref="AdtModelPlacement"/>.
    /// </summary>
    public static int ToRawScale1024(AdtModelPlacement placement)
    {
        ArgumentNullException.ThrowIfNull(placement);
        return ToRawScale1024(placement.Scale);
    }

    /// <summary>
    /// Reads the raw <c>ushort</c> scale field at offset <c>0x20</c> from a 36-byte <c>MDDF</c> record.
    /// </summary>
    public static ushort ReadRawMddfScale1024(ReadOnlySpan<byte> mddfEntry)
    {
        if (mddfEntry.Length < MddfEntrySize)
            throw new ArgumentException($"MDDF entry must be at least {MddfEntrySize} bytes.", nameof(mddfEntry));

        return BinaryPrimitives.ReadUInt16LittleEndian(mddfEntry.Slice(MddfScaleOffset, sizeof(ushort)));
    }

    /// <summary>
    /// Reads the raw <c>ushort</c> scale field at offset <c>0x3E</c> from a 64-byte <c>MODF</c> record.
    /// </summary>
    public static ushort ReadRawModfScale1024(ReadOnlySpan<byte> modfEntry)
    {
        if (modfEntry.Length < ModfEntrySize)
            throw new ArgumentException($"MODF entry must be at least {ModfEntrySize} bytes.", nameof(modfEntry));

        return BinaryPrimitives.ReadUInt16LittleEndian(modfEntry.Slice(ModfScaleOffset, sizeof(ushort)));
    }

    private static int FindMogpHeaderSize(ReadOnlySpan<byte> mogp)
    {
        if (HasKnownSubchunkAt(mogp, StandardMogpHeaderSize))
            return StandardMogpHeaderSize;

        if (HasKnownSubchunkAt(mogp, LegacyMogpHeaderSize))
            return LegacyMogpHeaderSize;

        for (int candidate = MinimumMogpHeaderSize; candidate <= mogp.Length - ChunkHeader.SizeInBytes; candidate += 4)
        {
            if (HasKnownSubchunkAt(mogp, candidate))
                return candidate;
        }

        return Math.Min(StandardMogpHeaderSize, mogp.Length);
    }

    private static bool HasKnownSubchunkAt(ReadOnlySpan<byte> mogp, int offset)
    {
        if (offset < 0 || offset > mogp.Length - ChunkHeader.SizeInBytes)
            return false;

        if (!ChunkHeaderReader.TryRead(mogp.Slice(offset, ChunkHeader.SizeInBytes), out ChunkHeader header))
            return false;

        return KnownWmoSubchunkIds.Contains(header.Id)
            && (long)offset + ChunkHeader.SizeInBytes + header.Size <= mogp.Length;
    }

    private static (byte[] Flags, byte[] Materials) ReadMopy(ReadOnlySpan<byte> mopyPayload, uint? version, int indexCount)
    {
        if (mopyPayload.IsEmpty)
            return ([], []);

        int stride = InferMopyEntrySize(mopyPayload.Length, version, indexCount);
        if (stride <= 0 || mopyPayload.Length % stride != 0)
            return ([], []);

        int faceCount = mopyPayload.Length / stride;
        byte[] flags = new byte[faceCount];
        byte[] materials = new byte[faceCount];
        for (int i = 0; i < faceCount; i++)
        {
            int entryOffset = i * stride;
            flags[i] = mopyPayload[entryOffset];
            materials[i] = mopyPayload[entryOffset + 1];
        }

        return (flags, materials);
    }

    private static int InferMopyEntrySize(int byteCount, uint? version, int indexCount)
    {
        if (byteCount <= 0)
            return 0;

        if (version >= 17)
            return 2;

        if (version is <= 16)
            return 4;

        if (indexCount >= 3 && indexCount % 3 == 0)
        {
            int faceCount = indexCount / 3;
            if (byteCount == faceCount * 2)
                return 2;
            if (byteCount == faceCount * 4)
                return 4;
        }

        return byteCount % 4 == 0 ? 4 : 2;
    }

    private static Vector3[] ReadVertices(ReadOnlySpan<byte> payload)
    {
        if (payload.Length < Vector3Stride || payload.Length % Vector3Stride != 0)
            return [];

        int count = payload.Length / Vector3Stride;
        Vector3[] vertices = new Vector3[count];
        for (int i = 0; i < count; i++)
            vertices[i] = ReadVector3(payload.Slice(i * Vector3Stride, Vector3Stride));

        return vertices;
    }

    private static ushort[] ReadUInt16Array(ReadOnlySpan<byte> payload)
    {
        if (payload.Length < IndexStride || payload.Length % IndexStride != 0)
            return [];

        int count = payload.Length / IndexStride;
        ushort[] values = new ushort[count];
        for (int i = 0; i < count; i++)
            values[i] = BinaryPrimitives.ReadUInt16LittleEndian(payload.Slice(i * IndexStride, IndexStride));

        return values;
    }

    /// <summary>
    /// Reads only header bounds and collision geometry from an <c>MD20</c> or chunked <c>MD21</c>
    /// model, auto-detecting the header shift <c>Δ ∈ {0x00, 0x0C, 0x14, 0x04}</c> so pre-3.0.2
    /// (<c>3.0.1.8303</c> v264 <c>Δ=0x0C</c>, <c>1.0.0</c> <c>Δ=0x14</c>) and <c>3.3.5</c> (<c>Δ=0x00</c>)
    /// models parse cleanly without touching animation tracks or frozen M2 readers.
    /// </summary>
    public static Pm4RawM2Collision? ReadM2Collision(ReadOnlySpan<byte> bytes, string? virtualPath = null)
    {
        _ = virtualPath;
        if (bytes.Length < 8)
            return null;

        ReadOnlySpan<byte> md20 = UnwrapMd21IfPresent(bytes);
        if (md20.Length < MinMd20HeaderSize)
            return null;

        uint magic = BinaryPrimitives.ReadUInt32LittleEndian(md20.Slice(0, 4));
        if (magic != Md20Magic)
            return null;

        uint version = BinaryPrimitives.ReadUInt32LittleEndian(md20.Slice(4, 4));
        int[] tieOrder = version >= 0x108u ? [0x00, 0x0C, 0x08, 0x14, 0x04] : [0x0C, 0x14, 0x08, 0x00, 0x04];

        int bestDelta = -1;
        int bestScore = int.MinValue;
        int bestTieRank = int.MaxValue;
        Vector3 bestBoundsMin = Vector3.Zero, bestBoundsMax = Vector3.Zero;
        Vector3 bestColBoundsMin = Vector3.Zero, bestColBoundsMax = Vector3.Zero;
        uint bestTriCount = 0, bestTriOffset = 0;
        uint bestVertCount = 0, bestVertOffset = 0;

        for (int i = 0; i < M2HeaderDeltas.Length; i++)
        {
            int delta = M2HeaderDeltas[i];
            if (!TryValidateM2Candidate(
                md20, delta,
                out int score,
                out Vector3 boundsMin, out Vector3 boundsMax,
                out Vector3 colBoundsMin, out Vector3 colBoundsMax,
                out uint triCount, out uint triOffset,
                out uint vertCount, out uint vertOffset))
            {
                continue;
            }

            int tieRank = Array.IndexOf(tieOrder, delta);
            if (score > bestScore || (score == bestScore && tieRank < bestTieRank))
            {
                bestScore = score;
                bestTieRank = tieRank;
                bestDelta = delta;
                bestBoundsMin = boundsMin;
                bestBoundsMax = boundsMax;
                bestColBoundsMin = colBoundsMin;
                bestColBoundsMax = colBoundsMax;
                bestTriCount = triCount;
                bestTriOffset = triOffset;
                bestVertCount = vertCount;
                bestVertOffset = vertOffset;
            }
        }

        if (bestDelta < 0 || bestScore <= 0)
            return null;

        Vector3[] vertices = bestVertCount > 0 ? new Vector3[bestVertCount] : [];
        for (int i = 0; i < vertices.Length; i++)
            vertices[i] = ReadVector3(md20.Slice((int)bestVertOffset + (i * Vector3Stride), Vector3Stride));

        ushort[] indices = bestTriCount > 0 ? new ushort[bestTriCount] : [];
        for (int i = 0; i < indices.Length; i++)
            indices[i] = BinaryPrimitives.ReadUInt16LittleEndian(md20.Slice((int)bestTriOffset + (i * IndexStride), IndexStride));

        return new Pm4RawM2Collision(
            version, bestDelta, bestBoundsMin, bestBoundsMax, bestColBoundsMin, bestColBoundsMax, vertices, indices);
    }

    private static ReadOnlySpan<byte> UnwrapMd21IfPresent(ReadOnlySpan<byte> bytes)
    {
        uint magic = BinaryPrimitives.ReadUInt32LittleEndian(bytes.Slice(0, 4));
        if (magic != Md21Magic)
            return bytes;

        int offset = 0;
        while (offset <= bytes.Length - 8)
        {
            uint chunkMagic = BinaryPrimitives.ReadUInt32LittleEndian(bytes.Slice(offset, 4));
            uint chunkSize = BinaryPrimitives.ReadUInt32LittleEndian(bytes.Slice(offset + 4, 4));
            int payloadOffset = offset + 8;
            long payloadEnd = payloadOffset + (long)chunkSize;
            if (payloadEnd > bytes.Length)
                break;

            if (chunkMagic == Md21Magic)
                return bytes.Slice(payloadOffset, (int)chunkSize);

            offset = (int)payloadEnd;
        }

        return ReadOnlySpan<byte>.Empty;
    }

    private static bool TryValidateM2Candidate(
        ReadOnlySpan<byte> md20,
        int delta,
        out int score,
        out Vector3 boundsMin,
        out Vector3 boundsMax,
        out Vector3 colBoundsMin,
        out Vector3 colBoundsMax,
        out uint triCount,
        out uint triOffset,
        out uint vertCount,
        out uint vertOffset)
    {
        score = 0;
        boundsMin = boundsMax = colBoundsMin = colBoundsMax = Vector3.Zero;
        triCount = triOffset = vertCount = vertOffset = 0;

        int boundsOff = 0xA0 + delta;
        int boundsRadiusOff = 0xB8 + delta;
        int colBoundsOff = 0xBC + delta;
        int colRadiusOff = 0xD4 + delta;
        int colTriOff = 0xD8 + delta;
        int colVertOff = 0xE0 + delta;
        int colNormOff = 0xE8 + delta;

        if (colNormOff + 8 > md20.Length)
            return false;

        boundsMin = ReadVector3(md20.Slice(boundsOff, 12));
        boundsMax = ReadVector3(md20.Slice(boundsOff + 12, 12));
        float boundsRadius = BinaryPrimitives.ReadSingleLittleEndian(md20.Slice(boundsRadiusOff, 4));
        BoundsClass boundsClass = ClassifyBounds(boundsMin, boundsMax);

        colBoundsMin = ReadVector3(md20.Slice(colBoundsOff, 12));
        colBoundsMax = ReadVector3(md20.Slice(colBoundsOff + 12, 12));
        float colRadius = BinaryPrimitives.ReadSingleLittleEndian(md20.Slice(colRadiusOff, 4));
        BoundsClass colBoundsClass = ClassifyBounds(colBoundsMin, colBoundsMax);

        triCount = BinaryPrimitives.ReadUInt32LittleEndian(md20.Slice(colTriOff, 4));
        triOffset = BinaryPrimitives.ReadUInt32LittleEndian(md20.Slice(colTriOff + 4, 4));
        vertCount = BinaryPrimitives.ReadUInt32LittleEndian(md20.Slice(colVertOff, 4));
        vertOffset = BinaryPrimitives.ReadUInt32LittleEndian(md20.Slice(colVertOff + 4, 4));
        uint normCount = BinaryPrimitives.ReadUInt32LittleEndian(md20.Slice(colNormOff, 4));
        uint normOffset = BinaryPrimitives.ReadUInt32LittleEndian(md20.Slice(colNormOff + 4, 4));

        if (boundsClass == BoundsClass.Invalid && triCount == 0)
            return false;

        score += boundsClass switch
        {
            BoundsClass.ValidNonEmpty => 6,
            BoundsClass.Zero => 2,
            BoundsClass.EmptySentinel => 1,
            _ => -8,
        };
        score += colBoundsClass switch
        {
            BoundsClass.ValidNonEmpty => 4,
            BoundsClass.Zero => 1,
            BoundsClass.EmptySentinel => 1,
            _ => -4,
        };
        if (float.IsFinite(boundsRadius) && boundsRadius >= 0f && boundsRadius < MaxPlausibleBoundMagnitude)
            score += 2;
        if (float.IsFinite(colRadius) && colRadius >= 0f && colRadius < MaxPlausibleBoundMagnitude)
            score += 1;

        // Sanitize empty-CAaBox (+FLT_MAX, -FLT_MAX) or invalid bounds so MSHD never receives garbage.
        if (colBoundsClass is BoundsClass.EmptySentinel or BoundsClass.Invalid)
        {
            colBoundsMin = Vector3.Zero;
            colBoundsMax = Vector3.Zero;
        }
        if (boundsClass is BoundsClass.EmptySentinel or BoundsClass.Invalid)
        {
            if (colBoundsClass == BoundsClass.ValidNonEmpty)
            {
                boundsMin = colBoundsMin;
                boundsMax = colBoundsMax;
            }
            else
            {
                boundsMin = Vector3.Zero;
                boundsMax = Vector3.Zero;
            }
        }

        if (triCount > 0)
        {
            if (triCount % 3 != 0 || triOffset < 0x100u || !IsSpanInRange(md20.Length, triOffset, triCount, IndexStride))
                return false;
            if (vertCount == 0 || vertOffset < 0x100u || !IsSpanInRange(md20.Length, vertOffset, vertCount, Vector3Stride))
                return false;

            for (int i = 0; i < vertCount; i++)
            {
                Vector3 v = ReadVector3(md20.Slice((int)vertOffset + (i * Vector3Stride), Vector3Stride));
                if (!IsFiniteSmall(v))
                    return false;
            }

            for (int i = 0; i < triCount; i++)
            {
                ushort idx = BinaryPrimitives.ReadUInt16LittleEndian(md20.Slice((int)triOffset + (i * IndexStride), IndexStride));
                if (idx >= vertCount)
                    return false;
            }

            score += 8;
        }
        else if (vertCount > 0)
        {
            if (vertOffset < 0x100u || !IsSpanInRange(md20.Length, vertOffset, vertCount, Vector3Stride))
                return false;
            for (int i = 0; i < vertCount; i++)
            {
                Vector3 v = ReadVector3(md20.Slice((int)vertOffset + (i * Vector3Stride), Vector3Stride));
                if (!IsFiniteSmall(v))
                    return false;
            }
            score += 2;
        }

        if (normCount > 0)
        {
            if (normOffset < 0x100u || !IsSpanInRange(md20.Length, normOffset, normCount, Vector3Stride))
                return false;
            if (triCount > 0 && normCount != triCount / 3 && normCount != vertCount)
                return false;

            int samples = (int)Math.Min(normCount, 32u);
            bool allUnit = true;
            for (int i = 0; i < samples; i++)
            {
                Vector3 n = ReadVector3(md20.Slice((int)normOffset + (i * Vector3Stride), Vector3Stride));
                if (!float.IsFinite(n.X) || !float.IsFinite(n.Y) || !float.IsFinite(n.Z))
                    return false;
                float len = n.Length();
                if (len > 1.5f)
                    return false;
                if (len < 0.5f)
                    allUnit = false;
            }

            score += (allUnit && triCount > 0 && normCount == triCount / 3) ? 6 : 2;
        }

        score += ScoreM2HeaderArrays(md20, delta);
        return true;
    }

    private static int ScoreM2HeaderArrays(ReadOnlySpan<byte> md20, int delta)
    {
        int s = 0;
        switch (delta)
        {
            case 0x00:
                s += ScoreArray(md20, 0x3C, 48, 3); // vertices
                uint profiles = BinaryPrimitives.ReadUInt32LittleEndian(md20.Slice(0x44, 4));
                if (profiles <= 16) s += 3;
                s += ScoreArray(md20, 0x48, 40, 2); // colors
                s += ScoreArray(md20, 0x50, 16, 2); // textures
                s += ScoreArray(md20, 0x58, 20, 2); // transparency
                break;

            case 0x0C:
                s += ScoreArray(md20, 0x44, 48, 3); // vertices
                s += ScoreViewArray(md20, 0x4C, 3); // views
                s += ScoreArray(md20, 0x54, 40, 2); // colors
                s += ScoreArray(md20, 0x5C, 16, 2); // textures
                s += ScoreArray(md20, 0x64, 20, 2); // transparency
                break;

            case 0x14:
                s += ScoreArray(md20, 0x44, 48, 3); // vertices
                s += ScoreViewArray(md20, 0x4C, 3); // views
                s += ScoreArray(md20, 0x54, 40, 2); // colors
                s += ScoreArray(md20, 0x5C, 16, 2); // textures
                break;

            case 0x04:
                s += ScoreArray(md20, 0x3C, 48, 3); // vertices
                s += ScoreViewArray(md20, 0x44, 3); // views
                s += ScoreArray(md20, 0x4C, 40, 2); // colors
                s += ScoreArray(md20, 0x54, 16, 2); // textures
                break;

            case 0x08:
                s += ScoreArray(md20, 0x44, 48, 3); // vertices
                uint profiles08 = BinaryPrimitives.ReadUInt32LittleEndian(md20.Slice(0x4C, 4));
                if (profiles08 <= 16) s += 3;
                s += ScoreArray(md20, 0x50, 40, 2); // colors
                s += ScoreArray(md20, 0x58, 16, 2); // textures
                s += ScoreArray(md20, 0x60, 20, 2); // transparency
                break;
        }

        return s;
    }

    private static int ScoreArray(ReadOnlySpan<byte> md20, int countOffset, int stride, int weight)
    {
        if (countOffset + 8 > md20.Length)
            return -weight;
        uint count = BinaryPrimitives.ReadUInt32LittleEndian(md20.Slice(countOffset, 4));
        uint offset = BinaryPrimitives.ReadUInt32LittleEndian(md20.Slice(countOffset + 4, 4));
        if (count == 0)
            return offset == 0 || offset <= (uint)md20.Length ? 1 : -1;
        return IsSpanInRange(md20.Length, offset, count, stride) ? weight : -weight;
    }

    private static int ScoreViewArray(ReadOnlySpan<byte> md20, int countOffset, int weight)
    {
        if (countOffset + 8 > md20.Length)
            return -weight;
        uint count = BinaryPrimitives.ReadUInt32LittleEndian(md20.Slice(countOffset, 4));
        uint offset = BinaryPrimitives.ReadUInt32LittleEndian(md20.Slice(countOffset + 4, 4));
        if (count == 0)
            return offset == 0 || offset <= (uint)md20.Length ? 1 : -1;
        return count <= 16 && offset > 0 && offset < (uint)md20.Length ? weight : -weight;
    }

    private static bool IsSpanInRange(int length, uint offset, uint count, int stride)
    {
        if (offset == 0 || offset > (uint)length)
            return false;
        long end = offset + ((long)count * stride);
        return end <= length;
    }

    private static BoundsClass ClassifyBounds(Vector3 min, Vector3 max)
    {
        if (float.IsNaN(min.X) || float.IsNaN(min.Y) || float.IsNaN(min.Z)
            || float.IsNaN(max.X) || float.IsNaN(max.Y) || float.IsNaN(max.Z))
        {
            return BoundsClass.Invalid;
        }

        if (min == Vector3.Zero && max == Vector3.Zero)
            return BoundsClass.Zero;

        bool isEmptySentinel =
            (min.X >= 1e30f && min.Y >= 1e30f && min.Z >= 1e30f && max.X <= -1e30f && max.Y <= -1e30f && max.Z <= -1e30f)
            || float.IsInfinity(min.X) || float.IsInfinity(min.Y) || float.IsInfinity(min.Z)
            || float.IsInfinity(max.X) || float.IsInfinity(max.Y) || float.IsInfinity(max.Z);
        if (isEmptySentinel)
            return BoundsClass.EmptySentinel;

        if (IsFiniteSmall(min) && IsFiniteSmall(max) && min.X <= max.X && min.Y <= max.Y && min.Z <= max.Z)
            return BoundsClass.ValidNonEmpty;

        return BoundsClass.Invalid;
    }

    private static bool IsFiniteSmall(Vector3 v)
        => float.IsFinite(v.X) && float.IsFinite(v.Y) && float.IsFinite(v.Z)
           && MathF.Abs(v.X) < MaxPlausibleBoundMagnitude
           && MathF.Abs(v.Y) < MaxPlausibleBoundMagnitude
           && MathF.Abs(v.Z) < MaxPlausibleBoundMagnitude;

    private static Vector3 ReadVector3(ReadOnlySpan<byte> bytes)
        => new(
            BinaryPrimitives.ReadSingleLittleEndian(bytes.Slice(0, 4)),
            BinaryPrimitives.ReadSingleLittleEndian(bytes.Slice(4, 4)),
            BinaryPrimitives.ReadSingleLittleEndian(bytes.Slice(8, 4)));
}
