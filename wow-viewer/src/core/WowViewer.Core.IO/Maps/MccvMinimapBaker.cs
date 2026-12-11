using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Core.IO.Maps;

/// <summary>
/// Brightness mapping applied to minimap pixels before they are stored as MCCV vertex colours.
/// </summary>
public enum MccvBrightnessMode
{
    /// <summary>
    /// Stored channel = png channel >> 1 (integer halve). The viewer renders MCCV as an
    /// <c>rgb * 2</c> multiply with neutral 127, so halving reconstructs the minimap colour
    /// (white 255 → neutral 127 → factor ≈ 1.0) instead of doubling its brightness. This is the
    /// mode used by every Epic 311 bake: operator G5 re-proof confirmed Full renders too bright.
    /// </summary>
    Halved,

    /// <summary>Stored channel = png channel unchanged. Diagnostic only: renders ~2x brighter.</summary>
    Raw,

    /// <summary>Stored channel = png channel unchanged, alpha forced to 255. Diagnostic only.</summary>
    Full,

    /// <summary>
    /// Copy all four BGRA bytes verbatim, including alpha. Used for byte-faithful Museum MCCV
    /// transfer (Epic 311 Slice H): the Museum payload is already in stored MCCV space, so no
    /// brightness mapping or alpha forcing may be applied.
    /// </summary>
    Copy
}

/// <summary>Result of baking one ADT tile.</summary>
public sealed record MccvBakeTileResult(
    string Tile,
    bool Baked,
    int OverwrittenChunks,
    int InsertedChunks,
    int TotalChunks,
    string? OutputPath,
    string? Sha256);

/// <summary>Aggregated Phase 0 probe result over a base ADT directory.</summary>
public sealed record MccvProbeResult(
    int FilesProbed,
    int FilesOk,
    int ChunksTotal,
    int ChunksWithMccvPayload,
    int ChunksWithFlag,
    int AdtsWithAnyMccvPayload,
    IReadOnlyList<string> Warnings,
    IReadOnlyList<string> PerFileSummary);

/// <summary>Result of the masked non-MCCV byte-identity check between a base and a baked ADT.</summary>
public sealed record MccvMaskedIdentityResult(
    bool Ok,
    IReadOnlyList<string> Differences,
    string BaseSha256,
    string BakedSha256);

/// <summary>
/// Epic 311 Slice E: byte-level MCCV baker. Overwrites the 580-byte MCCV payload in place when an
/// MCNK already carries an MCCV sub-chunk; otherwise inserts an MCCV sub-chunk at the end of the
/// MCNK payload, sets MCNK flag 0x40, and fixes every affected offset (MCNK size fields, MCIN
/// entry offsets, MHDR chunk offsets) so the file stays a valid strict chunk walk. No
/// <c>LkAdtReader</c>→<c>LkAdtWriter</c> round-trip is involved; every non-MCCV byte of the base
/// ADT is preserved.
/// </summary>
public static class MccvMinimapBaker
{
    public const int BytesPerChunk = AdtMccvImageSampler.BytesPerChunk;      // 580
    public const int McnkHasMccvFlag = AdtMccvImageSampler.McnkHasMccvFlag;  // 0x40
    public const int TileChunks = AdtMccvImageSampler.TileChunks;            // 16

    private const int McnkHeaderSize = 0x80;
    private const int ChunkHeaderSize = 8;
    private const int McinEntrySize = 16;
    private const int MccvSubchunkBytes = ChunkHeaderSize + BytesPerChunk;   // 588
    private const int McnrConsumedSize = 0x1C0;

    // MHDR offset fields (relative to the MHDR data start): mcin, mtex, mmdx, mmid, mwmo, mwid,
    // mddf, modf, mfbo, mh2o, mtxf.
    private static readonly int[] MhdrOffsetFields = [4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44];

    // ---------------------------------------------------------------------
    // Phase 0 probe (read-only)
    // ---------------------------------------------------------------------

    /// <summary>
    /// Counts, per root ADT, how many MCNK chunks already carry an MCCV sub-chunk and how many
    /// have MCNK flag 0x40 set. Read-only; decides insert-vs-overwrite for the bake.
    /// </summary>
    public static MccvProbeResult ProbeDirectory(
        string baseDirectory, string map = "development", IReadOnlyList<string>? tileFilter = null)
    {
        if (!Directory.Exists(baseDirectory))
            throw new DirectoryNotFoundException($"base: {baseDirectory}");

        var warnings = new List<string>();
        var perFile = new List<string>();
        int filesProbed = 0, filesOk = 0;
        int chunksTotal = 0, chunksWithMccv = 0, chunksWithFlag = 0, adtsWithMccv = 0;

        foreach (string path in EnumerateRootAdts(baseDirectory, map, tileFilter).OrderBy(static p => p, StringComparer.Ordinal))
        {
            filesProbed++;
            byte[] adt;
            try
            {
                adt = File.ReadAllBytes(path);
            }
            catch (IOException ex)
            {
                warnings.Add($"{Path.GetFileName(path)}: unreadable ({ex.Message})");
                continue;
            }

            if (!WalkTopLevel(adt, out List<(int Hdr, int Size)>? chunks, out string? walkError) || chunks is null)
            {
                warnings.Add($"{Path.GetFileName(path)}: strict walk failed ({walkError})");
                continue;
            }

            filesOk++;
            int fileChunks = 0, fileMccv = 0, fileFlag = 0;
            foreach ((int hdr, int size) in chunks)
            {
                if (!IsMcnk(adt, hdr))
                    continue;

                fileChunks++;
                if (size < McnkHeaderSize)
                    continue;

                int data = hdr + ChunkHeaderSize;
                uint flags = BinaryPrimitives.ReadUInt32LittleEndian(adt.AsSpan(data, 4));
                bool hasFlag = (flags & McnkHasMccvFlag) != 0;
                bool hasPayload = LocateMccvDataOffset(adt.AsSpan(data, size)) >= 0;
                if (hasPayload) fileMccv++;
                if (hasFlag) fileFlag++;
            }

            chunksTotal += fileChunks;
            chunksWithMccv += fileMccv;
            chunksWithFlag += fileFlag;
            if (fileMccv > 0) adtsWithMccv++;
            perFile.Add($"{Path.GetFileName(path)}: chunks={fileChunks} mccvPayload={fileMccv} flag0x40={fileFlag}");
        }

        return new MccvProbeResult(filesProbed, filesOk, chunksTotal, chunksWithMccv, chunksWithFlag, adtsWithMccv, warnings, perFile);
    }

    // ---------------------------------------------------------------------
    // Bake
    // ---------------------------------------------------------------------

    /// <summary>
    /// Bakes one tile: samples <paramref name="minimapPngPath"/> into 145-vertex MCCV chunks via
    /// <see cref="AdtMccvImageSampler.SampleMccvFromPng"/>, applies the brightness mapping and
    /// writes the patched ADT to <paramref name="outPath"/>. Returns <c>Baked=false</c> (with a
    /// warning) when the PNG is missing/unreadable or the ADT cannot be patched safely.
    /// <paramref name="filter"/> is an optional pre-sampling filter (Slice F amendment: sharpening/
    /// contrast, e.g. <see cref="MccvBakeFilters.MuseumStyle"/>); <c>null</c> keeps the Slice E
    /// byte contract exactly.
    /// </summary>
    public static MccvBakeTileResult BakeTileFile(
        string baseAdtPath, string minimapPngPath, string outPath,
        MccvBrightnessMode mode, List<string> warnings, MccvBakeFilter? filter = null)
    {
        ArgumentNullException.ThrowIfNull(warnings);
        string tile = TileIdFromFileName(baseAdtPath);

        Dictionary<int, byte[]>? sampled = AdtMccvImageSampler.SampleMccvFromPng(minimapPngPath, filter);
        if (sampled is null)
        {
            warnings.Add($"{tile}: minimap PNG missing or unreadable ({minimapPngPath}), tile not baked");
            return new MccvBakeTileResult(tile, false, 0, 0, 0, null, null);
        }

        byte[] baseBytes = TrimTrailingZeros(File.ReadAllBytes(baseAdtPath));
        byte[] baked = Bake(baseBytes, sampled, mode, out int overwritten, out int inserted, out int total, warnings);
        if (baked.Length == 0)
        {
            warnings.Add($"{tile}: bake refused (see warnings), tile not baked");
            return new MccvBakeTileResult(tile, false, 0, 0, total, null, null);
        }

        string? outDir = Path.GetDirectoryName(outPath);
        if (!string.IsNullOrWhiteSpace(outDir)) Directory.CreateDirectory(outDir);
        File.WriteAllBytes(outPath, baked);
        return new MccvBakeTileResult(
            tile, true, overwritten, inserted, total, outPath,
            Convert.ToHexString(SHA256.HashData(baked)).ToLowerInvariant());
    }

    /// <summary>
    /// Core byte-level bake. Returns the patched ADT bytes; returns an empty array when the input
    /// cannot be walked strictly (refuse-to-corrupt contract).
    /// </summary>
    public static byte[] Bake(
        byte[] inputAdt, Dictionary<int, byte[]> mccvChunks, MccvBrightnessMode mode,
        out int overwrittenChunks, out int insertedChunks, out int totalChunks, List<string> warnings)
    {
        ArgumentNullException.ThrowIfNull(mccvChunks);
        ArgumentNullException.ThrowIfNull(warnings);
        overwrittenChunks = 0;
        insertedChunks = 0;
        totalChunks = 0;

        byte[] adt = TrimTrailingZeros(inputAdt);
        if (!WalkTopLevel(adt, out List<(int Hdr, int Size)>? chunks, out string? walkError) || chunks is null)
        {
            warnings.Add($"bake: strict chunk walk failed ({walkError}); ADT left unpatched");
            return [];
        }

        bool reversed = IsReversedFourCc(adt);
        var overwrite = new List<(int Hdr, int MccvData, int ChunkIndex)>();
        var insert = new List<(int Hdr, int PayloadEnd, int ChunkIndex)>();

        foreach ((int hdr, int size) in chunks)
        {
            if (!IsMcnk(adt, hdr)) continue;
            totalChunks++;
            if (size < McnkHeaderSize)
            {
                warnings.Add($"bake: MCNK at {hdr} smaller than the 128-byte header, skipped");
                continue;
            }

            int data = hdr + ChunkHeaderSize;
            int cx = BinaryPrimitives.ReadInt32LittleEndian(adt.AsSpan(data + 0x04, 4));
            int cy = BinaryPrimitives.ReadInt32LittleEndian(adt.AsSpan(data + 0x08, 4));
            if ((uint)cx >= TileChunks || (uint)cy >= TileChunks)
            {
                warnings.Add($"bake: MCNK at {hdr} has invalid indices ({cx},{cy}), skipped");
                continue;
            }

            int chunkIndex = (cy * TileChunks) + cx;
            if (!mccvChunks.TryGetValue(chunkIndex, out byte[]? colors) || colors.Length < BytesPerChunk)
                continue; // no colours for this chunk: leave it untouched, no flag

            int mccvOffset = LocateMccvDataOffset(adt.AsSpan(data, size));
            if (mccvOffset >= 0)
                overwrite.Add((hdr, data + mccvOffset, chunkIndex));
            else
                insert.Add((hdr, data + size, chunkIndex));
        }

        // Overwrite path: patch payloads and flags in place. File length is unchanged.
        foreach ((int hdr, int mccvData, int chunkIndex) in overwrite)
        {
            MapColors(mccvChunks[chunkIndex], mode, adt.AsSpan(mccvData, BytesPerChunk));
            SetMccvFlag(adt, hdr);
            overwrittenChunks++;
        }

        if (insert.Count == 0)
            return adt;

        // Insert path: rebuild the file with MCCV sub-chunks appended at the end of each marked
        // MCNK payload, then fix MCNK sizes, MCIN entry offsets and MHDR chunk offsets.
        int[] insertPoints = insert.Select(static i => i.PayloadEnd).OrderBy(static v => v).ToArray();
        var result = new byte[adt.Length + (MccvSubchunkBytes * insert.Count)];

        int src = 0, dst = 0;
        foreach ((int hdr, int payloadEnd, int chunkIndex) in insert)
        {
            int segment = payloadEnd - src;
            Array.Copy(adt, src, result, dst, segment);
            src = payloadEnd;

            WriteChunkHeader(result, dst + segment, reversed, "MCCV", BytesPerChunk);
            MapColors(mccvChunks[chunkIndex], mode, result.AsSpan(dst + segment + ChunkHeaderSize, BytesPerChunk));
            dst = dst + segment + MccvSubchunkBytes;

            int newHdr = hdr + DeltaAt(hdr, insertPoints);
            BinaryPrimitives.WriteInt32LittleEndian(result.AsSpan(newHdr + 4), BinaryPrimitives.ReadInt32LittleEndian(result.AsSpan(newHdr + 4)) + MccvSubchunkBytes);
            SetMccvFlag(result, newHdr);
            insertedChunks++;
        }

        Array.Copy(adt, src, result, dst, adt.Length - src);

        FixMcinOffsets(adt, result, insertPoints, warnings);
        FixMhdrOffsets(adt, result, insertPoints, warnings);
        return result;
    }

    // ---------------------------------------------------------------------
    // Byte-faithful Museum MCCV copy (Epic 311 Slice H)
    // ---------------------------------------------------------------------

    /// <summary>
    /// Reads every MCCV payload from a source ADT into a chunk-index → 580-byte map. Read-only;
    /// returns an empty map (with a warning) when the strict chunk walk fails. Used to lift the
    /// Museum-authored vertex colours onto a generated tile without re-sampling a minimap.
    /// </summary>
    public static Dictionary<int, byte[]> ExtractMccvChunks(byte[] sourceAdt, List<string> warnings)
    {
        ArgumentNullException.ThrowIfNull(sourceAdt);
        ArgumentNullException.ThrowIfNull(warnings);
        var result = new Dictionary<int, byte[]>();
        byte[] adt = TrimTrailingZeros(sourceAdt);
        if (!WalkTopLevel(adt, out List<(int Hdr, int Size)>? chunks, out string? walkError) || chunks is null)
        {
            warnings.Add($"extract-mccv: strict chunk walk failed ({walkError})");
            return result;
        }

        foreach ((int hdr, int size) in chunks)
        {
            if (!IsMcnk(adt, hdr) || size < McnkHeaderSize) continue;
            int data = hdr + ChunkHeaderSize;
            int cx = BinaryPrimitives.ReadInt32LittleEndian(adt.AsSpan(data + 0x04, 4));
            int cy = BinaryPrimitives.ReadInt32LittleEndian(adt.AsSpan(data + 0x08, 4));
            if ((uint)cx >= TileChunks || (uint)cy >= TileChunks) continue;

            int mccvOffset = LocateMccvDataOffset(adt.AsSpan(data, size));
            if (mccvOffset < 0) continue;

            var payload = new byte[BytesPerChunk];
            adt.AsSpan(data + mccvOffset, BytesPerChunk).CopyTo(payload);
            result[(cy * TileChunks) + cx] = payload;
        }

        return result;
    }

    /// <summary>
    /// Copies the Museum ADT's MCCV payloads onto the generated ADT byte-for-byte (Copy mode:
    /// BGRA verbatim, including alpha), reusing <see cref="Bake"/> for overwrite/insert and all
    /// offset fixes. Returns <c>Baked=false</c> when the source has no MCCV or the target cannot
    /// be patched safely. Never fabricates colours for chunks the Museum ADT lacks.
    /// </summary>
    public static MccvBakeTileResult CopyMccvFromFile(
        string museumAdtPath, string targetAdtPath, string outPath, List<string> warnings)
    {
        ArgumentNullException.ThrowIfNull(warnings);
        string tile = TileIdFromFileName(targetAdtPath);
        if (!File.Exists(museumAdtPath))
        {
            warnings.Add($"{tile}: Museum ADT missing ({museumAdtPath}), MCCV not copied");
            return new MccvBakeTileResult(tile, false, 0, 0, 0, null, null);
        }

        Dictionary<int, byte[]> museumChunks = ExtractMccvChunks(File.ReadAllBytes(museumAdtPath), warnings);
        if (museumChunks.Count == 0)
        {
            warnings.Add($"{tile}: Museum ADT has no MCCV payloads, tile left unbaked");
            return new MccvBakeTileResult(tile, false, 0, 0, 0, null, null);
        }

        byte[] targetBytes = TrimTrailingZeros(File.ReadAllBytes(targetAdtPath));
        byte[] patched = Bake(targetBytes, museumChunks, MccvBrightnessMode.Copy,
            out int overwritten, out int inserted, out int total, warnings);
        if (patched.Length == 0)
        {
            warnings.Add($"{tile}: Museum MCCV copy refused (see warnings), tile left unbaked");
            return new MccvBakeTileResult(tile, false, 0, 0, total, null, null);
        }

        string? outDir = Path.GetDirectoryName(outPath);
        if (!string.IsNullOrWhiteSpace(outDir)) Directory.CreateDirectory(outDir);
        File.WriteAllBytes(outPath, patched);
        return new MccvBakeTileResult(
            tile, true, overwritten, inserted, total, outPath,
            Convert.ToHexString(SHA256.HashData(patched)).ToLowerInvariant());
    }

    /// <summary>Applies the brightness mapping to a 580-byte BGRA chunk payload.</summary>
    public static void MapColors(byte[] sampledBgra, MccvBrightnessMode mode, Span<byte> destination)
    {
        if (sampledBgra.Length < BytesPerChunk)
            throw new ArgumentException($"MCCV payload must be at least {BytesPerChunk} bytes.", nameof(sampledBgra));
        if (destination.Length < BytesPerChunk)
            throw new ArgumentException("Destination span too small for an MCCV payload.", nameof(destination));

        for (int v = 0; v < AdtMccvImageSampler.VerticesPerChunk; v++)
        {
            int o = v * 4;
            destination[o + 0] = MapChannel(sampledBgra[o + 0], mode); // B
            destination[o + 1] = MapChannel(sampledBgra[o + 1], mode); // G
            destination[o + 2] = MapChannel(sampledBgra[o + 2], mode); // R
            // Copy mode preserves the source alpha byte verbatim; all other modes force 255.
            destination[o + 3] = mode == MccvBrightnessMode.Copy ? sampledBgra[o + 3] : (byte)255;
        }
    }

    private static byte MapChannel(byte value, MccvBrightnessMode mode)
        => mode == MccvBrightnessMode.Halved ? (byte)(value >> 1) : value;

    // ---------------------------------------------------------------------
    // Masked non-MCCV byte-identity verification
    // ---------------------------------------------------------------------

    /// <summary>
    /// Compares a base ADT and a baked ADT chunk-by-chunk. Every byte must match except: MCCV
    /// sub-chunk payloads, the MCNK flag 0x40 bit, MCNK size growth from inserted MCCV sub-chunks,
    /// MCIN entry offsets and MHDR chunk offsets (all of which the insert path is allowed to move).
    /// </summary>
    public static MccvMaskedIdentityResult VerifyNonMccvIdentity(string baseAdtPath, string bakedAdtPath)
    {
        var diffs = new List<string>();
        byte[] baseAdt = TrimTrailingZeros(File.ReadAllBytes(baseAdtPath));
        byte[] baked = TrimTrailingZeros(File.ReadAllBytes(bakedAdtPath));

        string baseSha = Convert.ToHexString(SHA256.HashData(baseAdt)).ToLowerInvariant();
        string bakedSha = Convert.ToHexString(SHA256.HashData(baked)).ToLowerInvariant();

        if (!WalkTopLevel(baseAdt, out List<(int Hdr, int Size)>? baseChunks, out string? baseErr) || baseChunks is null)
            return new MccvMaskedIdentityResult(false, [$"base: strict walk failed ({baseErr})"], baseSha, bakedSha);
        if (!WalkTopLevel(baked, out List<(int Hdr, int Size)>? bakedChunks, out string? bakedErr) || bakedChunks is null)
            return new MccvMaskedIdentityResult(false, [$"baked: strict walk failed ({bakedErr})"], baseSha, bakedSha);

        if (baseChunks.Count != bakedChunks.Count)
        {
            diffs.Add($"top-level chunk count differs: base={baseChunks.Count} baked={bakedChunks.Count}");
            return new MccvMaskedIdentityResult(false, diffs, baseSha, bakedSha);
        }

        for (int i = 0; i < baseChunks.Count; i++)
        {
            (int bHdr, int bSize) = baseChunks[i];
            (int kHdr, int kSize) = bakedChunks[i];
            string bTag = CanonicalTag(TagOf(baseAdt, bHdr));
            string kTag = CanonicalTag(TagOf(baked, kHdr));
            if (!string.Equals(bTag, kTag, StringComparison.Ordinal))
            {
                diffs.Add($"chunk {i}: tag differs base={bTag} baked={kTag}");
                continue;
            }

            int bData = bHdr + ChunkHeaderSize;
            int kData = kHdr + ChunkHeaderSize;
            if (bTag == "MCNK")
            {
                CompareMcnk(baseAdt, bHdr, bSize, baked, kHdr, kSize, diffs, i);
            }
            else if (bTag == "MHDR")
            {
                CompareWithMaskedRanges(baseAdt, bData, bSize, baked, kData, kSize, MhdrMaskRanges(bSize), diffs, $"chunk {i} ({bTag})");
            }
            else if (bTag == "MCIN")
            {
                // Mask the first 4 bytes (absolute MCNK offset) of every 16-byte entry.
                var ranges = new List<(int Start, int End)>();
                for (int e = 0; e + McinEntrySize <= bSize; e += McinEntrySize)
                    ranges.Add((e, e + 4));
                CompareWithMaskedRanges(baseAdt, bData, bSize, baked, kData, kSize, ranges, diffs, $"chunk {i} ({bTag})");
            }
            else
            {
                if (bSize != kSize)
                {
                    diffs.Add($"chunk {i} ({bTag}): size differs base={bSize} baked={kSize}");
                    continue;
                }
                if (!baseAdt.AsSpan(bData, bSize).SequenceEqual(baked.AsSpan(kData, kSize)))
                    diffs.Add($"chunk {i} ({bTag}): payload bytes differ");
            }
        }

        return new MccvMaskedIdentityResult(diffs.Count == 0, diffs, baseSha, bakedSha);
    }

    private static void CompareMcnk(byte[] baseAdt, int bHdr, int bSize, byte[] baked, int kHdr, int kSize, List<string> diffs, int index)
    {
        int bData = bHdr + ChunkHeaderSize;
        int kData = kHdr + ChunkHeaderSize;

        // Flags: identical except the 0x40 bit, which the bake may set.
        uint bFlags = BinaryPrimitives.ReadUInt32LittleEndian(baseAdt.AsSpan(bData, 4)) & ~(uint)McnkHasMccvFlag;
        uint kFlags = BinaryPrimitives.ReadUInt32LittleEndian(baked.AsSpan(kData, 4)) & ~(uint)McnkHasMccvFlag;
        if (bFlags != kFlags)
            diffs.Add($"chunk {index} (MCNK): flags differ outside the 0x40 bit (base=0x{bFlags:X} baked=0x{kFlags:X})");

        int bMccv = LocateMccvDataOffset(baseAdt.AsSpan(bData, bSize));
        int kMccv = LocateMccvDataOffset(baked.AsSpan(kData, kSize));

        if (bMccv >= 0 && kMccv >= 0)
        {
            // Overwrite path: same length, MCCV payload region masked out.
            if (bSize != kSize)
                diffs.Add($"chunk {index} (MCNK): size differs base={bSize} baked={kSize}");
            CompareWithMaskedRanges(baseAdt, bData, bSize, baked, kData, kSize,
                [(bMccv, bMccv + BytesPerChunk)], diffs, $"chunk {index} (MCNK)");
            return;
        }

        if (bMccv >= 0 || kMccv < 0)
        {
            diffs.Add($"chunk {index} (MCNK): MCCV presence differs base={(bMccv >= 0)} baked={(kMccv >= 0)}");
            return;
        }

        // Insert path: the shared prefix must be byte-identical and the baked tail must be exactly
        // one inserted MCCV sub-chunk.
        if (kSize != bSize + MccvSubchunkBytes)
        {
            diffs.Add($"chunk {index} (MCNK): baked size {kSize} != base size {bSize} + one MCCV sub-chunk ({MccvSubchunkBytes})");
            return;
        }
        // Flags are compared separately above, so the shared-prefix compare starts after the
        // 4-byte MCNK flags field.
        if (!baseAdt.AsSpan(bData + 4, bSize - 4).SequenceEqual(baked.AsSpan(kData + 4, bSize - 4)))
            diffs.Add($"chunk {index} (MCNK): shared payload bytes differ");
        if (!IsMccvSubchunk(baked, kData + bSize))
            diffs.Add($"chunk {index} (MCNK): inserted tail is not an MCCV sub-chunk");
    }

    private static bool IsMccvSubchunk(byte[] data, int offset)
    {
        if (offset + ChunkHeaderSize + BytesPerChunk > data.Length)
            return false;
        string tag = Encoding.ASCII.GetString(data, offset, 4);
        int size = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(offset + 4, 4));
        return (tag == "MCCV" || tag == "VCCM") && size == BytesPerChunk;
    }

    private static List<(int Start, int End)> MhdrMaskRanges(int size)
    {
        var ranges = new List<(int Start, int End)>();
        foreach (int field in MhdrOffsetFields)
        {
            if (field + 4 <= size)
                ranges.Add((field, field + 4));
        }
        return ranges;
    }

    private static void CompareWithMaskedRanges(
        byte[] a, int aData, int aSize, byte[] b, int bData, int bSize,
        IReadOnlyList<(int Start, int End)> masked, List<string> diffs, string label)
    {
        int aPos = 0, bPos = 0;
        foreach ((int start, int end) in masked.OrderBy(static r => r.Start))
        {
            int len = start - aPos;
            if (len > 0 && !a.AsSpan(aData + aPos, len).SequenceEqual(b.AsSpan(bData + bPos, len)))
            {
                diffs.Add($"{label}: payload bytes differ in [{aPos},{start})");
                return;
            }
            int skip = end - start;
            aPos = start + skip;
            bPos = bPos + len + skip;
        }

        int tail = Math.Min(aSize - aPos, bSize - bPos);
        if (tail > 0 && !a.AsSpan(aData + aPos, tail).SequenceEqual(b.AsSpan(bData + bPos, tail)))
            diffs.Add($"{label}: payload bytes differ after offset {aPos}");
        if (aSize - aPos != bSize - bPos)
            diffs.Add($"{label}: payload tail length differs (base={aSize - aPos} baked={bSize - bPos})");
    }

    // ---------------------------------------------------------------------
    // Byte-level helpers
    // ---------------------------------------------------------------------

    private static void FixMcinOffsets(byte[] oldAdt, byte[] newAdt, int[] insertPoints, List<string> warnings)
    {
        int mcin = FindTopLevelChunkData(oldAdt, "MCIN");
        if (mcin < 0) return; // development root ADTs carry no MCIN

        int size = ReadI32(oldAdt, mcin - 4);
        int newMcin = mcin + DeltaAt(mcin, insertPoints);
        for (int entry = 0; (entry + 1) * McinEntrySize <= size; entry++)
        {
            int entryOff = mcin + (entry * McinEntrySize);
            int oldOfs = ReadI32(oldAdt, entryOff);
            if (oldOfs <= 0) continue;
            int newOfs = oldOfs + DeltaAt(oldOfs, insertPoints);
            BinaryPrimitives.WriteInt32LittleEndian(newAdt.AsSpan(newMcin + (entry * McinEntrySize)), newOfs);
        }
    }

    private static void FixMhdrOffsets(byte[] oldAdt, byte[] newAdt, int[] insertPoints, List<string> warnings)
    {
        int mhdr = FindTopLevelChunkData(oldAdt, "MHDR");
        if (mhdr < 0) return;

        int newMhdr = mhdr + DeltaAt(mhdr, insertPoints); // MHDR precedes the MCNKs: delta is 0
        foreach (int field in MhdrOffsetFields)
        {
            int value = ReadI32(oldAdt, mhdr + field);
            if (value <= 0) continue;
            int absolute = mhdr + value;
            int shifted = value + DeltaAt(absolute, insertPoints);
            BinaryPrimitives.WriteInt32LittleEndian(newAdt.AsSpan(newMhdr + field), shifted);
        }
    }

    /// <summary>Total byte shift at an old absolute position from the sorted insertion points.</summary>
    private static int DeltaAt(int oldPosition, int[] insertPoints)
    {
        int count = 0;
        foreach (int point in insertPoints)
        {
            if (point <= oldPosition) count++;
            else break;
        }
        return count * MccvSubchunkBytes;
    }

    private static void SetMccvFlag(byte[] adt, int mcnkHeaderOffset)
    {
        int flags = mcnkHeaderOffset + ChunkHeaderSize;
        uint value = BinaryPrimitives.ReadUInt32LittleEndian(adt.AsSpan(flags, 4));
        BinaryPrimitives.WriteUInt32LittleEndian(adt.AsSpan(flags, 4), value | McnkHasMccvFlag);
    }

    private static void WriteChunkHeader(byte[] target, int offset, bool reversed, string tag, int size)
    {
        for (int i = 0; i < 4; i++)
            target[offset + i] = (byte)(reversed ? tag[3 - i] : tag[i]);
        BinaryPrimitives.WriteInt32LittleEndian(target.AsSpan(offset + 4), size);
    }

    private static bool IsMcnk(byte[] adt, int headerOffset)
    {
        string tag = TagOf(adt, headerOffset);
        return tag is "MCNK" or "KNCM";
    }

    private static string TagOf(byte[] adt, int headerOffset)
        => Encoding.ASCII.GetString(adt, headerOffset, 4);

    /// <summary>True when the file stores FourCCs reversed ('R','E','V','M' for MVER).</summary>
    private static bool IsReversedFourCc(byte[] adt)
        => adt.Length >= 4 && !(adt[0] == (byte)'M' && adt[1] == (byte)'V' && adt[2] == (byte)'E' && adt[3] == (byte)'R');

    private static bool WalkTopLevel(byte[] data, out List<(int Hdr, int Size)>? chunks, out string? error)
    {
        chunks = null;
        error = null;
        var list = new List<(int, int)>();
        int pos = 0;
        while (pos + ChunkHeaderSize <= data.Length)
        {
            int size = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(pos + 4, 4));
            if (size < 0)
            {
                error = $"negative chunk size {size} at {pos}";
                return false;
            }
            if (pos + ChunkHeaderSize + size > data.Length)
            {
                error = $"chunk at {pos} overruns file (size {size})";
                return false;
            }
            list.Add((pos, size));
            pos += ChunkHeaderSize + size;
        }

        if (pos != data.Length)
        {
            error = $"{data.Length - pos} trailing bytes after the last chunk";
            return false;
        }

        chunks = list;
        return true;
    }

    private static int FindTopLevelChunkData(byte[] data, string tag)
    {
        int pos = 0;
        while (pos + ChunkHeaderSize <= data.Length)
        {
            string raw = TagOf(data, pos);
            int size = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(pos + 4, 4));
            if (size < 0 || pos + ChunkHeaderSize + size > data.Length) return -1;
            if (raw == tag || raw == new string(tag.Reverse().ToArray())) return pos + ChunkHeaderSize;
            pos += ChunkHeaderSize + size;
        }
        return -1;
    }

    /// <summary>
    /// Locates the MCCV sub-chunk payload inside an MCNK payload span. Returns the offset relative
    /// to the start of the span, or -1. Uses the client's consumed-size walk (MCNR occupies 0x1C0
    /// bytes regardless of its 435-byte size field) with a declared-size fallback for sparse chunks.
    /// </summary>
    private static int LocateMccvDataOffset(ReadOnlySpan<byte> payload)
    {
        if (payload.Length < McnkHeaderSize)
            return -1;

        uint headerMcalSize = payload.Length >= 0x2C ? BinaryPrimitives.ReadUInt32LittleEndian(payload.Slice(0x28, 4)) : 0;
        uint headerMcshSize = payload.Length >= 0x34 ? BinaryPrimitives.ReadUInt32LittleEndian(payload.Slice(0x30, 4)) : 0;

        foreach (bool paddedWalk in new[] { true, false })
        {
            int position = McnkHeaderSize;
            while (position <= payload.Length - ChunkHeaderSize)
            {
                string id = Encoding.ASCII.GetString(payload.Slice(position, 4));
                int declaredSize = BinaryPrimitives.ReadInt32LittleEndian(payload.Slice(position + 4, 4));
                if (declaredSize < 0)
                    break;

                int consumedSize = declaredSize;
                if (paddedWalk)
                {
                    if (IsTag(id, "MCNR"))
                        consumedSize = Math.Max(consumedSize, McnrConsumedSize);
                    else if (IsTag(id, "MCAL") && headerMcalSize >= ChunkHeaderSize)
                        consumedSize = Math.Max(consumedSize, checked((int)headerMcalSize - ChunkHeaderSize));
                    else if (IsTag(id, "MCSH") && headerMcshSize >= ChunkHeaderSize)
                        consumedSize = Math.Max(consumedSize, checked((int)headerMcshSize - ChunkHeaderSize));
                }

                long next = (long)position + ChunkHeaderSize + consumedSize;
                if (next > payload.Length)
                    break;

                if (IsTag(id, "MCCV"))
                {
                    if (declaredSize < BytesPerChunk)
                        return -1;
                    return position + ChunkHeaderSize;
                }

                position = (int)next;
            }
        }

        return -1;
    }

    /// <summary>Matches a raw FourCC against a tag in either byte orientation.</summary>
    private static bool IsTag(string raw, string tag)
        => string.Equals(raw, tag, StringComparison.Ordinal)
           || string.Equals(raw, new string(tag.Reverse().ToArray()), StringComparison.Ordinal);

    /// <summary>
    /// Maps a raw on-disk FourCC to its canonical name regardless of the file's byte orientation
    /// (development ADTs store reversed tags: 'KNCM' for MCNK, 'RDHM' for MHDR).
    /// </summary>
    private static string CanonicalTag(string raw)
    {
        foreach (string known in KnownTags)
        {
            if (string.Equals(raw, known, StringComparison.Ordinal))
                return known;
        }
        string reversed = new string(raw.Reverse().ToArray());
        foreach (string known in KnownTags)
        {
            if (string.Equals(reversed, known, StringComparison.Ordinal))
                return known;
        }
        return raw;
    }

    private static readonly string[] KnownTags =
        ["MCNK", "MHDR", "MCIN", "MVER", "MTEX", "MMDX", "MMID", "MWMO", "MWID", "MDDF", "MODF", "MFBO", "MH2O", "MTXF"];

    private static byte[] TrimTrailingZeros(byte[] adt)
    {
        int pos = 0, lastEnd = 0;
        while (pos + ChunkHeaderSize <= adt.Length)
        {
            if (adt[pos] == 0 && adt[pos + 1] == 0 && adt[pos + 2] == 0 && adt[pos + 3] == 0)
                break;
            int size = ReadI32(adt, pos + 4);
            if (size < 0 || pos + ChunkHeaderSize + size > adt.Length) break;
            lastEnd = pos + ChunkHeaderSize + size;
            pos = lastEnd;
        }
        if (lastEnd == 0 || lastEnd >= adt.Length) return adt;
        var trimmed = new byte[lastEnd];
        Array.Copy(adt, trimmed, lastEnd);
        return trimmed;
    }

    private static int ReadI32(byte[] data, int offset)
        => offset >= 0 && offset + 4 <= data.Length
            ? BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(offset))
            : 0;

    private static IEnumerable<string> EnumerateRootAdts(string directory, string map, IReadOnlyList<string>? tileFilter)
    {
        foreach (string path in Directory.EnumerateFiles(directory, $"{map}_*_*.adt", SearchOption.TopDirectoryOnly))
        {
            string stem = Path.GetFileNameWithoutExtension(path);
            // Root ADTs are <map>_<x>_<y>.adt; _obj0/_tex0 split files carry extra suffixes.
            string[] parts = stem.Split('_');
            if (parts.Length != 3) continue;
            if (!int.TryParse(parts[1], out int x) || !int.TryParse(parts[2], out int y)) continue;
            if (tileFilter is { Count: > 0 } && !tileFilter.Contains($"{x}_{y}", StringComparer.Ordinal)) continue;
            yield return path;
        }
    }

    private static string TileIdFromFileName(string path)
    {
        string stem = Path.GetFileNameWithoutExtension(path);
        int last = stem.LastIndexOf('_');
        int prev = last > 0 ? stem.LastIndexOf('_', last - 1) : -1;
        return prev >= 0 ? $"{stem[(prev + 1)..last]}_{stem[(last + 1)..]}" : stem;
    }
}
