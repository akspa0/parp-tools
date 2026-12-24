using System.Buffers.Binary;
using System.Text;
using WowViewer.Core.Chunks;
using WowViewer.Core.IO.Chunked;
using WowViewer.Core.IO.Files;
using WowViewer.Core.Maps;

namespace WowViewer.Core.IO.Maps;

public static class AdtTextureReader
{
    private const int RootMcnkHeaderSize = 128;
    private const int McinEntrySize = 16;
    private const int ExpectedChunkCount = 256;
    private const int MhdrMcinOffset = 4;
    private const int MhdrMtexOffset = 8;

    public static AdtTextureFile Read(string path)
    {
        return Read(path, decodeProfile: null);
    }

    public static AdtTextureFile Read(string path, AdtMcalDecodeProfile? decodeProfile)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);

        using FileStream stream = File.OpenRead(path);
        MapFileSummary fileSummary = MapFileSummaryReader.Read(stream, Path.GetFullPath(path));
        return Read(stream, fileSummary, decodeProfile);
    }

    public static AdtTextureFile Read(Stream stream, MapFileSummary fileSummary, AdtMcalDecodeProfile? decodeProfile = null, bool? defaultBigAlpha = null)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ArgumentNullException.ThrowIfNull(fileSummary);

        if (fileSummary.Kind is not (MapFileKind.Adt or MapFileKind.AdtTex or MapFileKind.AdtTex1))
            throw new InvalidDataException($"ADT texture reader requires a root ADT or split texture ADT file, but found {fileSummary.Kind}.");

        AdtMcalDecodeProfile effectiveProfile = decodeProfile ?? (fileSummary.Kind.IsTextureCompanion()
            ? AdtMcalDecodeProfile.Cataclysm400
            : AdtMcalDecodeProfile.LichKingStrict);

        if (fileSummary.Kind.IsTextureCompanion()
            && TryReadSplitTextureFile(
                stream,
                out IReadOnlyList<string> splitTextureNames,
                out IReadOnlyList<SplitMcnkPayload> splitChunkPayloads))
        {
            List<AdtTextureChunk> splitChunks = new(splitChunkPayloads.Count);
            foreach (SplitMcnkPayload splitPayload in splitChunkPayloads)
            {
                splitChunks.Add(AdtTextureChunkReader.Read(
                    splitPayload.Slot,
                    splitPayload.Payload,
                    fileSummary.Kind,
                    splitTextureNames,
                    effectiveProfile,
                    defaultBigAlpha ?? true));
            }

            byte? splitMampValue = TryReadTopLevelByteChunk(stream, fileSummary, MapChunkIds.Mamp);
            return new AdtTextureFile(fileSummary.SourcePath, fileSummary.Kind, effectiveProfile, splitTextureNames, splitChunks, splitMampValue);
        }

        IReadOnlyList<string> textureNames = MapSummaryReaderCommon.ReadStringEntries(
            MapSummaryReaderCommon.ReadChunkPayload(stream, fileSummary, MapChunkIds.Mtex));

        List<AdtTextureChunk> chunks = [];
        foreach (IndexedMcnkLocation indexedMcnk in ResolveTextureChunkLocations(stream, fileSummary))
        {
            byte[] payload = MapSummaryReaderCommon.ReadChunkPayload(stream, indexedMcnk.Location);
            chunks.Add(AdtTextureChunkReader.Read(indexedMcnk.Slot, payload, fileSummary.Kind, textureNames, effectiveProfile, defaultBigAlpha ?? false));
        }

        byte? mampValue = TryReadTopLevelByteChunk(stream, fileSummary, MapChunkIds.Mamp);
        return new AdtTextureFile(fileSummary.SourcePath, fileSummary.Kind, effectiveProfile, textureNames, chunks, mampValue);
    }

    private static byte? TryReadTopLevelByteChunk(Stream stream, MapFileSummary fileSummary, FourCC chunkId)
    {
        byte[]? payload = MapSummaryReaderCommon.ReadChunkPayload(stream, fileSummary, chunkId);
        return payload is { Length: > 0 } ? payload[0] : null;
    }

    private static bool TryReadSplitTextureFile(
        Stream stream,
        out IReadOnlyList<string> textureNames,
        out IReadOnlyList<SplitMcnkPayload> chunkPayloads)
    {
        textureNames = Array.Empty<string>();
        chunkPayloads = Array.Empty<SplitMcnkPayload>();

        if (!stream.CanSeek)
            return false;

        byte[] bytes = ReadAllBytes(stream);
        int mhdrOffset = FindChunk(bytes, "MHDR");
        if (mhdrOffset < 0 || mhdrOffset + ChunkHeader.SizeInBytes > bytes.Length)
            return TryReadTopLevelSplitTextureFile(bytes, out textureNames, out chunkPayloads);

        int mhdrDataOffset = mhdrOffset + ChunkHeader.SizeInBytes;
        textureNames = ParseMtexViaMhdr(bytes, mhdrDataOffset);
        chunkPayloads = ResolveSplitMcnkPayloads(bytes, mhdrDataOffset);
        return textureNames.Count > 0 || chunkPayloads.Count > 0;
    }

    private static IReadOnlyList<IndexedMcnkLocation> ResolveTextureChunkLocations(Stream stream, MapFileSummary fileSummary)
    {
        List<MapChunkLocation> topLevelChunks = fileSummary.Chunks
            .Where(static chunk => chunk.Id == MapChunkIds.Mcnk)
            .ToList();

        if (topLevelChunks.Count >= ExpectedChunkCount || !fileSummary.HasChunk(MapChunkIds.Mcin))
        {
            return topLevelChunks
                .Select(static (chunk, ordinal) => new IndexedMcnkLocation(ordinal, chunk))
                .ToArray();
        }

        MapChunkLocation mcinChunk = fileSummary.Chunks.First(chunk => chunk.Id == MapChunkIds.Mcin);
        byte[] mcinPayload = MapSummaryReaderCommon.ReadChunkPayload(stream, mcinChunk);
        if (mcinPayload.Length < McinEntrySize)
        {
            return topLevelChunks
                .Select(static (chunk, ordinal) => new IndexedMcnkLocation(ordinal, chunk))
                .ToArray();
        }

        List<IndexedMcnkLocation> resolvedChunks = new(ExpectedChunkCount);
        for (int index = 0; index < ExpectedChunkCount && ((index + 1) * McinEntrySize) <= mcinPayload.Length; index++)
        {
            int entryOffset = index * McinEntrySize;
            uint chunkOffset = BinaryPrimitives.ReadUInt32LittleEndian(mcinPayload.AsSpan(entryOffset, 4));
            if (chunkOffset == 0)
                continue;

            long headerOffset = chunkOffset;
            if (!TryReadChunkHeader(stream, headerOffset, out ChunkHeader header))
                continue;

            int minimumPayloadSize = fileSummary.Kind == MapFileKind.Adt ? RootMcnkHeaderSize : 0;
            if (header.Id != MapChunkIds.Mcnk || header.Size < minimumPayloadSize)
                continue;

            long dataOffset = headerOffset + ChunkHeader.SizeInBytes;
            if (dataOffset > stream.Length || dataOffset + header.Size > stream.Length)
                continue;

            resolvedChunks.Add(new IndexedMcnkLocation(
                index,
                new MapChunkLocation(MapChunkIds.Mcnk, header.Size, headerOffset, dataOffset)));
        }

        if (resolvedChunks.Count > 0)
            return resolvedChunks;

        return topLevelChunks
            .Select(static (chunk, ordinal) => new IndexedMcnkLocation(ordinal, chunk))
            .ToArray();
    }

    private static bool TryReadChunkHeader(Stream stream, long headerOffset, out ChunkHeader header)
    {
        long previousPosition = stream.Position;
        try
        {
            if (headerOffset < 0 || headerOffset > stream.Length - ChunkHeader.SizeInBytes)
            {
                header = default;
                return false;
            }

            Span<byte> headerBytes = stackalloc byte[ChunkHeader.SizeInBytes];
            stream.Position = headerOffset;
            stream.ReadExactly(headerBytes);
            return ChunkHeaderReader.TryRead(headerBytes, out header);
        }
        finally
        {
            stream.Position = previousPosition;
        }
    }

    private static byte[] ReadAllBytes(Stream stream)
    {
        long previousPosition = stream.Position;
        try
        {
            stream.Position = 0;
            byte[] bytes = new byte[stream.Length];
            stream.ReadExactly(bytes);
            return bytes;
        }
        finally
        {
            stream.Position = previousPosition;
        }
    }

    private static int FindChunk(byte[] bytes, string fourCC)
    {
        string reversed = new string(fourCC.Reverse().ToArray());
        for (int position = 0; position + ChunkHeader.SizeInBytes <= bytes.Length;)
        {
            string chunkId = Encoding.ASCII.GetString(bytes, position, 4);
            int size = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(position + 4, 4));
            if (size < 0)
                break;

            if (chunkId == reversed)
                return position;

            // Native 5.0.1 walks chunks as next = payload + size with no alignment
            // padding (MapAdtFileData.cpp FUN_00bb6f10, MapChunk.cpp FUN_00ba3050:
            // remaining -= 8 + size, then assert dataSize == 0). Padding an odd-sized
            // chunk desyncs the walk and silently truncates the tile.
            int next = position + ChunkHeader.SizeInBytes + size;
            if (next <= position)
                break;

            position = next;
        }

        return -1;
    }

    private static IReadOnlyList<string> ParseMtexViaMhdr(byte[] bytes, int mhdrDataOffset)
    {
        if (mhdrDataOffset + MhdrMtexOffset + 4 > bytes.Length)
            return Array.Empty<string>();

        int mtexOffset = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(mhdrDataOffset + MhdrMtexOffset, 4));
        if (mtexOffset == 0)
            return Array.Empty<string>();

        int mtexAbsoluteOffset = mhdrDataOffset + mtexOffset;
        if (mtexAbsoluteOffset + ChunkHeader.SizeInBytes > bytes.Length)
            return Array.Empty<string>();

        string mtexSignature = Encoding.ASCII.GetString(bytes, mtexAbsoluteOffset, 4);
        if (!string.Equals(mtexSignature, "XETM", StringComparison.Ordinal))
            return Array.Empty<string>();

        int mtexSize = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(mtexAbsoluteOffset + 4, 4));
        int mtexDataOffset = mtexAbsoluteOffset + ChunkHeader.SizeInBytes;
        if (mtexSize <= 0 || mtexDataOffset + mtexSize > bytes.Length)
            return Array.Empty<string>();

        return ParseNullStrings(bytes, mtexDataOffset, mtexSize);
    }

    private static IReadOnlyList<string> ParseNullStrings(byte[] bytes, int offset, int size)
    {
        List<string> values = [];
        int start = offset;
        int end = offset + size;
        for (int index = offset; index < end; index++)
        {
            if (bytes[index] != 0)
                continue;

            if (index > start)
                values.Add(Encoding.ASCII.GetString(bytes, start, index - start));

            start = index + 1;
        }

        return values;
    }

    private static bool TryReadTopLevelSplitTextureFile(
        byte[] bytes,
        out IReadOnlyList<string> textureNames,
        out IReadOnlyList<SplitMcnkPayload> chunkPayloads)
    {
        List<string> names = [];
        List<uint> diffuseFileDataIds = [];
        List<SplitMcnkPayload> payloads = [];

        int position = 0;
        while (position + ChunkHeader.SizeInBytes <= bytes.Length)
        {
            string signature = Encoding.ASCII.GetString(bytes, position, 4);
            int size = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(position + 4, 4));
            if (size < 0 || position + ChunkHeader.SizeInBytes + size > bytes.Length)
                break;

            int dataOffset = position + ChunkHeader.SizeInBytes;
            if (string.Equals(signature, "XETM", StringComparison.Ordinal))
            {
                names.AddRange(ParseNullStrings(bytes, dataOffset, size));
            }
            else if (string.Equals(signature, "DIDM", StringComparison.Ordinal))
            {
                // FileDataID-era tex0 (8.1+, and the modern Classic lines) replaces MTEX with MDID:
                // one diffuse texture FileDataID per MCLY texture index.
                for (int entry = 0; entry + 4 <= size; entry += 4)
                    diffuseFileDataIds.Add(BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(dataOffset + entry, 4)));
            }
            else if (string.Equals(signature, "KNCM", StringComparison.Ordinal))
            {
                byte[] payload = new byte[size];
                Buffer.BlockCopy(bytes, dataOffset, payload, 0, size);
                payloads.Add(new SplitMcnkPayload(payloads.Count, payload));
            }

            int next = position + ChunkHeader.SizeInBytes + size;
            if (next <= position)
                break;

            position = next;
        }

        if (names.Count == 0 && diffuseFileDataIds.Count > 0)
        {
            // An id of 0 has no texture; keep the slot so MCLY indices stay aligned.
            names.AddRange(diffuseFileDataIds.Select(static id => id == 0 ? string.Empty : FileDataIdPaths.Resolve(id)));
        }

        textureNames = names;
        chunkPayloads = payloads;
        return names.Count > 0 || payloads.Count > 0;
    }

    private static IReadOnlyList<SplitMcnkPayload> ResolveSplitMcnkPayloads(
        byte[] bytes,
        int mhdrDataOffset)
    {
        if (mhdrDataOffset + MhdrMcinOffset + 4 > bytes.Length)
            return Array.Empty<SplitMcnkPayload>();

        int mcinOffset = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(mhdrDataOffset + MhdrMcinOffset, 4));
        if (mcinOffset == 0)
        {
            List<int> offsets = ReadMcnkOffsetsByChunkScan(bytes);
            List<SplitMcnkPayload> flatPayloads = new(offsets.Count);
            for (int ordinal = 0; ordinal < offsets.Count; ordinal++)
            {
                if (TryReadSplitMcnkPayload(bytes, offsets[ordinal], out byte[] payload))
                    flatPayloads.Add(new SplitMcnkPayload(ordinal, payload));
            }

            return flatPayloads;
        }
        else
        {
            int mcinAbsoluteOffset = mhdrDataOffset + mcinOffset;
            if (mcinAbsoluteOffset + ChunkHeader.SizeInBytes > bytes.Length)
                return Array.Empty<SplitMcnkPayload>();

            string mcinSignature = Encoding.ASCII.GetString(bytes, mcinAbsoluteOffset, 4);
            if (!string.Equals(mcinSignature, "NICM", StringComparison.Ordinal))
                return Array.Empty<SplitMcnkPayload>();

            int mcinSize = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(mcinAbsoluteOffset + 4, 4));
            int mcinDataOffset = mcinAbsoluteOffset + ChunkHeader.SizeInBytes;
            if (mcinSize <= 0 || mcinDataOffset + mcinSize > bytes.Length)
                return Array.Empty<SplitMcnkPayload>();

            List<SplitMcnkPayload> payloads = [];
            int entryCount = Math.Min(ExpectedChunkCount, mcinSize / McinEntrySize);
            for (int slot = 0; slot < entryCount; slot++)
            {
                int entryOffset = mcinDataOffset + (slot * McinEntrySize);
                int chunkOffset = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(entryOffset, 4));
                if (chunkOffset > 0
                    && TryReadSplitMcnkPayload(bytes, chunkOffset, out byte[] payload))
                {
                    payloads.Add(new SplitMcnkPayload(slot, payload));
                }
            }

            return payloads;
        }
    }

    private static bool TryReadSplitMcnkPayload(
        byte[] bytes,
        int offset,
        out byte[] payload)
    {
        payload = Array.Empty<byte>();
        if (offset < 0 || offset + ChunkHeader.SizeInBytes > bytes.Length)
            return false;

        string signature = Encoding.ASCII.GetString(bytes, offset, 4);
        if (!string.Equals(signature, "KNCM", StringComparison.Ordinal))
            return false;

        int size = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(offset + 4, 4));
        if (size <= 0 || offset + ChunkHeader.SizeInBytes + size > bytes.Length)
            return false;

        payload = new byte[size];
        Buffer.BlockCopy(bytes, offset + ChunkHeader.SizeInBytes, payload, 0, size);
        return true;
    }

    private readonly record struct IndexedMcnkLocation(int Slot, MapChunkLocation Location);

    private readonly record struct SplitMcnkPayload(int Slot, byte[] Payload);

    private static List<int> ReadMcnkOffsetsByChunkScan(byte[] bytes)
    {
        List<int> offsets = [];
        int position = 0;
        while (position + ChunkHeader.SizeInBytes <= bytes.Length)
        {
            string signature = Encoding.ASCII.GetString(bytes, position, 4);
            int size = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(position + 4, 4));
            if (size < 0)
                break;

            if (string.Equals(signature, "KNCM", StringComparison.Ordinal))
                offsets.Add(position);

            // Native 5.0.1 walks chunks as next = payload + size with no alignment
            // padding (MapAdtFileData.cpp FUN_00bb6f10, MapChunk.cpp FUN_00ba3050:
            // remaining -= 8 + size, then assert dataSize == 0). Padding an odd-sized
            // chunk desyncs the walk and silently truncates the tile.
            int next = position + ChunkHeader.SizeInBytes + size;
            if (next <= position)
                break;

            position = next;
        }

        return offsets;
    }
}
