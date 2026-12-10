using System.Buffers.Binary;
using System.Text;
using WowViewer.Core.IO.Liquids;

namespace WowViewer.Core.IO.PM4Terrain;

/// <summary>One native-format liquid candidate read from the T019 LQ19 framing.</summary>
public sealed record LiquidCandidate(
    string Era, byte[]? Mh2oPayload, IReadOnlyList<(int Index, byte[] Bytes)> MclqBlobs, int InstanceCount)
{
    public bool HasSignal => Era is "MH2O" or "MCLQ";
}

/// <summary>Resolved liquid write: native bytes when the formats agree, converted bytes only when the
/// target requires the other format.</summary>
public sealed record LiquidResolution(
    string NativeFormat, string TargetFormat, bool Converted,
    byte[]? Mh2oPayload, IReadOnlyList<(int Index, byte[] Bytes)> MclqBlobs, string Reason);

/// <summary>
/// Epic 311 T026. Preserves a donor's native liquid format (3.0.1 MCLQ vs 3.3.5 MH2O) and converts
/// only when the target ADT requires the other format, always through <see cref="LiquidConverter"/>.
/// No surface is fabricated: an empty candidate stays empty and an unsupported direction is reported
/// as a warning rather than silently rewritten.
/// </summary>
public static class EraLiquidResolver
{
    public const string EraNone = "none";
    public const string EraMh2o = "MH2O";
    public const string EraMclq = "MCLQ";

    private const int Mh2oHeaderBytes = 256 * 12;
    private const int McnkHeaderSize = 0x80;
    private const int OfsMclq = 0x60;
    private const int SizeMclq = 0x64;

    /// <summary>Reads the framed LQ19 payload produced by <see cref="LiquidHarvestLane.Serialize"/>.</summary>
    public static LiquidCandidate Parse(byte[] payload, List<string> warnings)
    {
        ArgumentNullException.ThrowIfNull(payload);
        ArgumentNullException.ThrowIfNull(warnings);
        if (payload.Length < 8 || Encoding.ASCII.GetString(payload, 0, 4) != "LQ19")
        {
            warnings.Add("liquid candidate: bad LQ19 magic or truncated header");
            return new LiquidCandidate(EraNone, null, [], 0);
        }

        var reader = new PayloadReader(payload, 4);
        try
        {
            int eraCode = reader.Int();
            switch (eraCode)
            {
                case 1:
                {
                    byte[] mh2o = reader.Blob();
                    int instances = reader.Int();
                    return new LiquidCandidate(EraMh2o, mh2o, [], instances);
                }
                case 2:
                {
                    int count = reader.Int();
                    if (count < 0 || count > 256)
                        throw new InvalidDataException($"implausible MCLQ blob count {count}");
                    var blobs = new List<(int, byte[])>(count);
                    for (int i = 0; i < count; i++)
                    {
                        int index = reader.Int();
                        byte[] bytes = reader.Blob();
                        if ((uint)index < 256u)
                            blobs.Add((index, bytes));
                    }
                    return new LiquidCandidate(EraMclq, null, blobs, 0);
                }
                default:
                    return new LiquidCandidate(EraNone, null, [], 0);
            }
        }
        catch (InvalidDataException ex)
        {
            warnings.Add($"liquid candidate: unreadable ({ex.Message})");
            return new LiquidCandidate(EraNone, null, [], 0);
        }
    }

    /// <summary>Detects the target ADT's native liquid format. An LK ADT with no liquid defaults to
    /// MH2O; a legacy ADT carrying per-MCNK MCLQ stays MCLQ.</summary>
    public static string DetectTargetFormat(byte[] adt)
    {
        ArgumentNullException.ThrowIfNull(adt);
        if (FindChunkData(adt, "MH2O") >= 0)
            return EraMh2o;

        int position = 0;
        while (position + 8 <= adt.Length)
        {
            int size = BinaryPrimitives.ReadInt32LittleEndian(adt.AsSpan(position + 4, 4));
            if (size < 0 || position + 8 + size > adt.Length)
                break;
            string tag = CanonicalTag(Encoding.ASCII.GetString(adt, position, 4));
            if (tag == "MCNK" && size >= McnkHeaderSize + 8)
            {
                int header = position + 8;
                int sizeMclq = BinaryPrimitives.ReadInt32LittleEndian(adt.AsSpan(header + SizeMclq, 4));
                int ofsMclq = BinaryPrimitives.ReadInt32LittleEndian(adt.AsSpan(header + OfsMclq, 4));
                if (sizeMclq > 0 && ofsMclq >= McnkHeaderSize && ofsMclq + sizeMclq <= size)
                    return EraMclq;
            }
            position += 8 + size;
        }
        return EraMh2o; // LK target default
    }

    /// <summary>Resolves a candidate against the target format. Native bytes are returned unchanged
    /// when the formats match; conversion runs only on a real format mismatch.</summary>
    public static LiquidResolution Resolve(LiquidCandidate candidate, string targetFormat, List<string> warnings)
    {
        ArgumentNullException.ThrowIfNull(candidate);
        ArgumentNullException.ThrowIfNull(warnings);
        if (!candidate.HasSignal)
            return new LiquidResolution(candidate.Era, targetFormat, false, null, [], "no liquid signal; nothing written");

        if (string.Equals(candidate.Era, targetFormat, StringComparison.Ordinal))
            return new LiquidResolution(candidate.Era, targetFormat, false, candidate.Mh2oPayload, candidate.MclqBlobs,
                "native liquid format preserved verbatim; no conversion required");

        if (candidate.Era == EraMclq && targetFormat == EraMh2o)
        {
            byte[] payload = ConvertMclqToMh2o(candidate.MclqBlobs, warnings);
            return new LiquidResolution(candidate.Era, targetFormat, true, payload, [],
                $"converted {candidate.MclqBlobs.Count} MCLQ blob(s) to MH2O via LiquidConverter.MclqToMh2o");
        }

        if (candidate.Era == EraMh2o && targetFormat == EraMclq)
        {
            IReadOnlyList<(int, byte[])> blobs = ConvertMh2oToMclq(candidate.Mh2oPayload, warnings);
            return new LiquidResolution(candidate.Era, targetFormat, true, null, blobs,
                $"converted MH2O to {blobs.Count} MCLQ blob(s) via LiquidConverter.Mh2oToMclq");
        }

        warnings.Add($"liquid: unsupported era transition {candidate.Era} -> {targetFormat}; native bytes preserved");
        return new LiquidResolution(candidate.Era, targetFormat, false, candidate.Mh2oPayload, candidate.MclqBlobs,
            "unsupported era transition; native bytes preserved, no surface fabricated");
    }

    /// <summary>Writes the resolved liquid into an ADT byte-level. MH2O is appended with an
    /// MHDR.ofsMH2O fix; MCLQ replaces existing equal-length per-MCNK subchunks only, so no offsets
    /// move and no other byte is touched.</summary>
    public static byte[] ApplyToAdt(byte[] adt, LiquidResolution resolution, List<string> warnings)
    {
        ArgumentNullException.ThrowIfNull(adt);
        ArgumentNullException.ThrowIfNull(resolution);
        ArgumentNullException.ThrowIfNull(warnings);

        byte[] result = adt;
        if (resolution.Mh2oPayload is { Length: > 0 })
            result = AppendMh2o(result, resolution.Mh2oPayload, warnings);
        if (resolution.MclqBlobs.Count > 0)
            result = ReplaceMclqSubchunks(result, resolution.MclqBlobs, warnings);
        return result;
    }

    // ---------------------------------------------------------------- conversion

    private static byte[] ConvertMclqToMh2o(
        IReadOnlyList<(int Index, byte[] Bytes)> blobs, List<string> warnings)
    {
        var instances = new List<Mh2oInstance>();
        foreach ((int index, byte[] raw) in blobs)
        {
            uint flags = 0;
            if (index >= 0 && index < 256)
            {
                // The MCLQ liquid type is carried in the owning MCNK's flags; the harvest lane used
                // the same source. Here we infer it from the tile flags when available, else river.
                flags = ReadMcnkFlagsFromBlobHint(raw);
            }
            MclqLiquidType type = LiquidConverter.GetLiquidTypeFromMcnkFlags(flags);
            if (type == MclqLiquidType.None)
                type = MclqLiquidType.River;
            MclqChunk? mclq = MclqChunk.Parse(raw, type);
            if (mclq is null)
            {
                warnings.Add($"MCLQ blob {index}: unparseable; skipped");
                continue;
            }
            Mh2oInstance? instance = LiquidConverter.MclqToMh2o(mclq, type, index);
            if (instance is null)
            {
                warnings.Add($"MCLQ blob {index}: no visible liquid after conversion; skipped");
                continue;
            }
            instances.Add(instance);
        }
        return BuildMh2oPayload(instances);
    }

    /// <summary>MCLQ blobs do not carry the MCNK flags; the first non-DontRender 8x8 tile flag
    /// carries the liquid type. Falls back to river when no tile is renderable.</summary>
    private static uint ReadMcnkFlagsFromBlobHint(byte[] raw)
    {
        const int tileFlagsStart = 8 + (81 * 8); // min/max + 81 vertices x 8 bytes
        if (raw.Length <= tileFlagsStart)
            return 0;
        for (int i = 0; i < 64 && tileFlagsStart + i < raw.Length; i++)
        {
            byte tile = raw[tileFlagsStart + i];
            if ((tile & 0x0F) == 0x0F || (tile & 0x08) != 0)
                continue;
            return (tile & 0x0F) switch
            {
                1 => 0x08u, // ocean
                3 => 0x20u, // slime
                6 => 0x10u, // magma
                4 => 0x04u, // river
                _ => 0u
            };
        }
        return 0;
    }

    private static IReadOnlyList<(int, byte[])> ConvertMh2oToMclq(byte[]? payload, List<string> warnings)
    {
        var blobs = new List<(int, byte[])>();
        if (payload is null || payload.Length < Mh2oHeaderBytes)
        {
            warnings.Add("MH2O payload too short for MCLQ conversion; nothing written");
            return blobs;
        }
        Mh2oChunk chunk = Mh2oChunk.Parse(payload);
        foreach (Mh2oInstance instance in chunk.Instances)
        {
            MclqLiquidType type = LiquidConverter.MapLiquidTypeIdToMclqType(instance.LiquidTypeId);
            MclqChunk mclq = LiquidConverter.Mh2oToMclq(instance);
            blobs.Add((instance.ChunkIndex, mclq.ToBytes(type)));
        }
        return blobs;
    }

    /// <summary>Serializes converted instances into a canonical MH2O payload. Only the two vertex
    /// formats produced by <see cref="LiquidConverter.MclqToMh2o"/> are emitted.</summary>
    private static byte[] BuildMh2oPayload(IReadOnlyList<Mh2oInstance> instances)
    {
        using var stream = new MemoryStream();
        stream.Write(new byte[Mh2oHeaderBytes]);
        var byChunk = new Dictionary<int, List<Mh2oInstance>>();
        foreach (Mh2oInstance instance in instances)
        {
            if (!byChunk.TryGetValue(instance.ChunkIndex, out List<Mh2oInstance>? list))
                byChunk[instance.ChunkIndex] = list = [];
            list.Add(instance);
        }

        var headers = new (uint Instances, uint Count, uint Attributes)[256];
        var offsetPatches = new List<(int Record, uint Exists, uint Vertex)>();
        foreach ((int chunkIndex, List<Mh2oInstance> list) in byChunk.OrderBy(static kv => kv.Key))
        {
            // MH2O stores a chunk's instance records contiguously; the header points at the first
            // 24-byte record, and each record's bitmap/vertex offsets are relative to the payload.
            uint instanceOffset = (uint)stream.Length;
            var records = new List<int>(list.Count);
            foreach (Mh2oInstance instance in list)
            {
                records.Add((int)stream.Length);
                WriteU16(stream, instance.LiquidTypeId);
                WriteU16(stream, (ushort)instance.VertexFormat);
                WriteFloat(stream, instance.MinHeightLevel);
                WriteFloat(stream, instance.MaxHeightLevel);
                stream.WriteByte(instance.XOffset);
                stream.WriteByte(instance.YOffset);
                stream.WriteByte(instance.Width);
                stream.WriteByte(instance.Height);
                WriteU32(stream, 0); // exists bitmap offset, patched below
                WriteU32(stream, 0); // vertex data offset, patched below
            }

            for (int i = 0; i < list.Count; i++)
            {
                Mh2oInstance instance = list[i];
                uint existsOffset = 0, vertexOffset = 0;
                if (instance.ExistsBitmap is { Length: > 0 })
                {
                    existsOffset = (uint)stream.Length;
                    stream.Write(instance.ExistsBitmap);
                }
                if (instance.HeightMap is { Length: > 0 })
                {
                    vertexOffset = (uint)stream.Length;
                    foreach (float height in instance.HeightMap)
                        WriteFloat(stream, height);
                    if (instance.VertexFormat == Mh2oVertexFormat.HeightUv && instance.UvMap is not null)
                        foreach (ushort uv in instance.UvMap)
                            WriteU16(stream, uv);
                    else if (instance.DepthMap is not null)
                        foreach (byte depth in instance.DepthMap)
                            stream.WriteByte(depth);
                }
                offsetPatches.Add((records[i], existsOffset, vertexOffset));
            }
            headers[chunkIndex] = (instanceOffset, (uint)list.Count, 0);
        }

        byte[] payload = stream.ToArray();
        foreach ((int record, uint exists, uint vertex) in offsetPatches)
        {
            WriteU32(payload.AsSpan(record + 16, 4), exists);
            WriteU32(payload.AsSpan(record + 20, 4), vertex);
        }
        for (int i = 0; i < headers.Length; i++)
        {
            WriteU32(payload.AsSpan(i * 12, 4), headers[i].Instances);
            WriteU32(payload.AsSpan((i * 12) + 4, 4), headers[i].Count);
            WriteU32(payload.AsSpan((i * 12) + 8, 4), headers[i].Attributes);
        }
        return payload;
    }

    // ---------------------------------------------------------------- byte-level writes

    private static byte[] AppendMh2o(byte[] adt, byte[] payload, List<string> warnings)
    {
        int existing = FindChunkData(adt, "MH2O");
        if (existing >= 0)
        {
            warnings.Add("MH2O already present; native bytes preserved (no overwrite)");
            return adt;
        }
        int mhdr = FindChunkData(adt, "MHDR");
        if (mhdr < 0)
        {
            warnings.Add("MHDR missing; MH2O not inserted");
            return adt;
        }

        byte[] tag = Encoding.ASCII.GetBytes("O2HM"); // FourCC.ToFileBytes() byte order
        byte[] result = new byte[adt.Length + 8 + payload.Length];
        Array.Copy(adt, result, adt.Length);
        int start = adt.Length;
        Array.Copy(tag, 0, result, start, 4);
        BinaryPrimitives.WriteInt32LittleEndian(result.AsSpan(start + 4, 4), payload.Length);
        Array.Copy(payload, 0, result, start + 8, payload.Length);
        BinaryPrimitives.WriteInt32LittleEndian(result.AsSpan(mhdr + 40, 4), start - mhdr);
        return result;
    }

    private static byte[] ReplaceMclqSubchunks(
        byte[] adt, IReadOnlyList<(int Index, byte[] Bytes)> blobs, List<string> warnings)
    {
        byte[] result = adt;
        foreach ((int index, byte[] payload) in blobs)
        {
            int mcnk = FindNthChunkData(result, "MCNK", index);
            if (mcnk < 0)
            {
                warnings.Add($"MCLQ blob {index}: MCNK missing; skipped");
                continue;
            }
            int end = mcnk + BinaryPrimitives.ReadInt32LittleEndian(result.AsSpan(mcnk - 4, 4));
            int sub = mcnk + McnkHeaderSize;
            bool replaced = false;
            while (sub + 8 <= end)
            {
                int size = BinaryPrimitives.ReadInt32LittleEndian(result.AsSpan(sub + 4, 4));
                if (size < 0 || sub + 8 + size > end)
                    break;
                string tag = CanonicalTag(Encoding.ASCII.GetString(result, sub, 4));
                if (tag == "MCLQ")
                {
                    if (size == payload.Length)
                    {
                        payload.CopyTo(result, sub + 8);
                        replaced = true;
                    }
                    else
                        warnings.Add($"MCLQ blob {index}: existing subchunk {size}B != {payload.Length}B; skipped");
                    break;
                }
                sub += 8 + size;
            }
            if (!replaced)
                warnings.Add($"MCLQ blob {index}: no equal-length existing subchunk; native bytes preserved");
        }
        return result;
    }

    // ---------------------------------------------------------------- helpers

    private static int FindChunkData(byte[] data, string tag)
    {
        int position = 0;
        while (position + 8 <= data.Length)
        {
            int size = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(position + 4, 4));
            if (size < 0 || position + 8 + size > data.Length)
                return -1;
            if (CanonicalTag(Encoding.ASCII.GetString(data, position, 4)) == tag)
                return position + 8;
            position += 8 + size;
        }
        return -1;
    }

    private static int FindNthChunkData(byte[] data, string tag, int ordinal)
    {
        int position = 0, seen = 0;
        while (position + 8 <= data.Length)
        {
            int size = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(position + 4, 4));
            if (size < 0 || position + 8 + size > data.Length)
                return -1;
            if (CanonicalTag(Encoding.ASCII.GetString(data, position, 4)) == tag && seen++ == ordinal)
                return position + 8;
            position += 8 + size;
        }
        return -1;
    }

    private static string CanonicalTag(string tag)
    {
        string reversed = new(tag.ToCharArray().Reverse().ToArray());
        foreach (string known in KnownTags)
            if (string.Equals(tag, known, StringComparison.Ordinal)
                || string.Equals(reversed, known, StringComparison.Ordinal))
                return known;
        return tag;
    }

    private static readonly string[] KnownTags =
        ["MVER", "MHDR", "MCIN", "MTEX", "MMDX", "MMID", "MWMO", "MWID", "MDDF", "MODF",
         "MFBO", "MH2O", "MCNK", "MCRF", "MCSE", "MCVT", "MCNR", "MCCV", "MCLY", "MCAL",
         "MCSH", "MCLV", "MCMS", "MCRW", "MCBB", "MCMT", "MCLQ", "MTXF"];

    private static void WriteU16(Stream stream, ushort value)
    {
        Span<byte> bytes = stackalloc byte[2];
        BinaryPrimitives.WriteUInt16LittleEndian(bytes, value);
        stream.Write(bytes);
    }

    private static void WriteU32(Stream stream, uint value)
    {
        Span<byte> bytes = stackalloc byte[4];
        BinaryPrimitives.WriteUInt32LittleEndian(bytes, value);
        stream.Write(bytes);
    }

    private static void WriteFloat(Stream stream, float value)
    {
        Span<byte> bytes = stackalloc byte[4];
        BinaryPrimitives.WriteSingleLittleEndian(bytes, value);
        stream.Write(bytes);
    }

    private static void WriteU32(Span<byte> target, uint value)
        => BinaryPrimitives.WriteUInt32LittleEndian(target, value);

    private sealed class PayloadReader
    {
        private readonly byte[] _bytes;
        private int _position;

        public PayloadReader(byte[] bytes, int start) => (_bytes, _position) = (bytes, start);

        public int Int()
        {
            if (_position + 4 > _bytes.Length)
                throw new InvalidDataException("truncated int32");
            int value = BinaryPrimitives.ReadInt32LittleEndian(_bytes.AsSpan(_position, 4));
            _position += 4;
            return value;
        }

        public byte[] Blob()
        {
            int length = Int();
            if (length < 0 || _position + length > _bytes.Length)
                throw new InvalidDataException($"truncated blob ({length}B)");
            byte[] value = _bytes.AsSpan(_position, length).ToArray();
            _position += length;
            return value;
        }
    }
}
