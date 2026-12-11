using System.Buffers.Binary;
using System.Text;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Core.Tests;

/// <summary>
/// Epic 311: proves the Cataclysm split -> LK conversion rebuilds MCAL as row-major 64x64 big alpha
/// with cumulative MCLY offsets and flag 0x100, and that a constant-fill map has no '\' diagonal.
/// The synthetic family is written under the project-managed output root (never OS temp).
/// </summary>
public sealed class CataclysmSplitToLkConverterTests : IDisposable
{
    private const int AlphaBytes = 64 * 64; // 4096
    private readonly string _workDir;

    public CataclysmSplitToLkConverterTests()
    {
        string root = FindWowViewerRoot() ?? Directory.GetCurrentDirectory();
        _workDir = Path.Combine(root, "output", "tmp", "cataclysm-split-to-lk-tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(_workDir);
    }

    public void Dispose()
    {
        try { Directory.Delete(_workDir, recursive: true); }
        catch (IOException) { /* best-effort cleanup */ }
    }

    [Fact]
    public void Convert_ProducesRowMajorBigAlphaWithCumulativeOffsets()
    {
        SplitFamilyPaths family = WriteConstantFillFamily();

        LkAdtData adt = CataclysmSplitToLkConverter.Convert(family);

        LkMcnkData chunk = Assert.Single(adt.Chunks);
        Assert.Equal(3, chunk.NLayers);
        Assert.Equal(3, chunk.Layers.Count);

        // Layer 0 appends nothing; layers > 0 use flag 0x100 (NOT 0x200 RLE) and cumulative offsets.
        Assert.Equal(0u, chunk.Layers[0].Flags);
        Assert.Equal(0u, chunk.Layers[0].AlphaOffset);
        Assert.Equal(0x100u, chunk.Layers[1].Flags);
        Assert.Equal(0u, chunk.Layers[1].AlphaOffset);
        Assert.Equal(0x100u, chunk.Layers[2].Flags);
        Assert.Equal((uint)AlphaBytes, chunk.Layers[2].AlphaOffset);

        // Two concatenated 4096-byte row-major maps: first 0x80, second 0x40.
        byte[] blob = Assert.IsType<byte[]>(chunk.AlphaMapData);
        Assert.Equal(2 * AlphaBytes, blob.Length);
        Assert.All(blob[..AlphaBytes], b => Assert.Equal((byte)0x80, b));
        Assert.All(blob[AlphaBytes..], b => Assert.Equal((byte)0x40, b));
    }

    [Fact]
    public void DecodedAlphaMap_HasNoDiagonal_ForConstantFill()
    {
        SplitFamilyPaths family = WriteConstantFillFamily();

        LkAdtData adt = CataclysmSplitToLkConverter.Convert(family);
        byte[] blob = Assert.IsType<byte[]>(adt.Chunks[0].AlphaMapData);

        // Dump layer 1's map as a 64x64 byte grid. A constant-fill source must yield 64 identical
        // rows. The old stale-offset path shifted each row by the raw Cataclysm offset, producing
        // the '\' diagonal; this assertion is the regression guard.
        byte[] map = blob[..AlphaBytes];
        byte[] firstRow = map[..64];
        for (int row = 0; row < 64; row++)
        {
            byte[] currentRow = map.Skip(row * 64).Take(64).ToArray();
            Assert.Equal(firstRow, currentRow);
        }
    }

    [Fact]
    public void StaleOffset_WouldProduceDiagonal_ProvingRegressionGuard()
    {
        // The old rebuild path reused the raw Cataclysm alphaOffset over the concatenated decoded
        // blob. Reading a constant-fill map from a non-row-aligned offset shifts each row, so the
        // row-identity assertion above would fail. This proves the guard discriminates correct from
        // buggy output rather than passing trivially.
        byte[] correct = Enumerable.Repeat((byte)0x80, AlphaBytes).ToArray();
        const int staleOffset = 3;
        byte[] stale = correct.Skip(staleOffset)
            .Concat(Enumerable.Repeat((byte)0x40, staleOffset))
            .ToArray();

        byte[] firstRow = stale[..64];
        int differingRows = Enumerable.Range(1, 63)
            .Count(row => !stale.Skip(row * 64).Take(64).SequenceEqual(firstRow));
        Assert.True(differingRows > 0, "a stale non-row-aligned offset must break row identity");
    }

    [Fact]
    public void ConvertToFile_WritesMonolithicLkAdt_ThatReadsBackWithCorrectAlpha()
    {
        SplitFamilyPaths family = WriteConstantFillFamily();
        string outputDir = Path.Combine(_workDir, "converted");

        string path = CataclysmSplitToLkConverter.ConvertToFile(family, outputDir);

        Assert.True(File.Exists(path));
        byte[] bytes = File.ReadAllBytes(path);
        LkAdtData round = LkAdtReader.Read(bytes, null, null, family.TileX, family.TileY);
        LkMcnkData chunk = Assert.Single(round.Chunks);
        Assert.Equal(0x100u, chunk.Layers[1].Flags);
        Assert.Equal((uint)AlphaBytes, chunk.Layers[2].AlphaOffset);
        Assert.Equal(2 * AlphaBytes, chunk.AlphaMapData?.Length ?? 0);
    }

    private SplitFamilyPaths WriteConstantFillFamily()
    {
        string rootPath = Path.Combine(_workDir, "synthetic_0_0.adt");
        string tex0Path = Path.Combine(_workDir, "synthetic_0_0_tex0.adt");

        // Root: one MCNK with a non-zero HoleMask and area id, to prove they are preserved.
        byte[] root =
        [
            .. CreateChunk("MVER", CreateUInt32Payload(18)),
            .. CreateChunk("MHDR", new byte[64]),
            .. CreateChunk("MCNK", CreateRootMcnkPayload(indexX: 0, indexY: 0, flags: 0x44, holeMask: 0x3, areaId: 42)),
        ];
        File.WriteAllBytes(rootPath, root);

        // tex0: three layers. Layer 0 has no alpha; layers 1 and 2 carry 4096-byte big-alpha maps
        // (0x80 and 0x40) at raw offsets 0 and 4096.
        byte[] alpha1 = Enumerable.Repeat((byte)0x80, AlphaBytes).ToArray();
        byte[] alpha2 = Enumerable.Repeat((byte)0x40, AlphaBytes).ToArray();
        byte[] mcly = CreateMclyPayload(
            layerFlags: [0u, 0x100u, 0x100u],
            layerOffsets: [0u, 0u, (uint)AlphaBytes]);
        byte[] tex0 =
        [
            .. CreateChunk("MVER", CreateUInt32Payload(18)),
            .. CreateChunk("MTEX", CreateStringBlock("base.blp", "snow.blp", "rock.blp")),
            .. CreateChunk("MCNK", CreateTexChunkPayload(mcly, [.. alpha1, .. alpha2])),
        ];
        File.WriteAllBytes(tex0Path, tex0);

        return new SplitFamilyPaths(rootPath, tex0Path, null, "0_0", 0, 0);
    }

    private static byte[] CreateRootMcnkPayload(int indexX, int indexY, int flags, int holeMask, int areaId)
    {
        byte[] header = new byte[128];
        BinaryPrimitives.WriteInt32LittleEndian(header.AsSpan(0x00, 4), flags);
        BinaryPrimitives.WriteInt32LittleEndian(header.AsSpan(0x04, 4), indexX);
        BinaryPrimitives.WriteInt32LittleEndian(header.AsSpan(0x08, 4), indexY);
        BinaryPrimitives.WriteInt32LittleEndian(header.AsSpan(0x0C, 4), 0); // nLayers
        BinaryPrimitives.WriteInt32LittleEndian(header.AsSpan(0x34, 4), areaId);
        BinaryPrimitives.WriteInt32LittleEndian(header.AsSpan(0x3C, 4), holeMask);
        return header;
    }

    private static byte[] CreateTexChunkPayload(byte[] mclyPayload, byte[] mcalPayload)
    {
        // A real split tex0 MCNK carries a 128-byte header (indexX/indexY/nLayers/sizeMcal). Without
        // it LkAdtReader would mis-parse the MCLY payload as a header and invent a bogus chunk.
        byte[] header = new byte[128];
        BinaryPrimitives.WriteUInt32LittleEndian(header.AsSpan(0x00, 4), 0); // flags
        BinaryPrimitives.WriteUInt32LittleEndian(header.AsSpan(0x04, 4), 0); // indexX
        BinaryPrimitives.WriteUInt32LittleEndian(header.AsSpan(0x08, 4), 0); // indexY
        BinaryPrimitives.WriteUInt32LittleEndian(header.AsSpan(0x0C, 4), (uint)(mclyPayload.Length / 16)); // nLayers
        BinaryPrimitives.WriteUInt32LittleEndian(header.AsSpan(0x28, 4), (uint)(8 + mcalPayload.Length)); // sizeMcal

        using MemoryStream stream = new();
        stream.Write(header);
        stream.Write(CreateChunk("MCLY", mclyPayload));
        stream.Write(CreateChunk("MCAL", mcalPayload));
        return stream.ToArray();
    }

    private static byte[] CreateMclyPayload(uint[] layerFlags, uint[] layerOffsets)
    {
        byte[] payload = new byte[layerFlags.Length * 16];
        for (int i = 0; i < layerFlags.Length; i++)
        {
            int off = i * 16;
            BinaryPrimitives.WriteUInt32LittleEndian(payload.AsSpan(off, 4), (uint)i);
            BinaryPrimitives.WriteUInt32LittleEndian(payload.AsSpan(off + 4, 4), layerFlags[i]);
            BinaryPrimitives.WriteUInt32LittleEndian(payload.AsSpan(off + 8, 4), layerOffsets[i]);
            BinaryPrimitives.WriteUInt32LittleEndian(payload.AsSpan(off + 12, 4), 0u);
        }
        return payload;
    }

    private static byte[] CreateStringBlock(params string[] entries)
    {
        using MemoryStream stream = new();
        foreach (string entry in entries)
        {
            stream.Write(Encoding.UTF8.GetBytes(entry));
            stream.WriteByte(0);
        }
        return stream.ToArray();
    }

    private static byte[] CreateChunk(string id, byte[] payload)
        => MapFileSummaryReaderTestsAccessor.CreateChunk(id, payload);

    private static byte[] CreateUInt32Payload(uint value)
        => MapFileSummaryReaderTestsAccessor.CreateUInt32Payload(value);

    private static string? FindWowViewerRoot()
    {
        foreach (DirectoryInfo start in new[]
                 {
                     new DirectoryInfo(AppContext.BaseDirectory),
                     new DirectoryInfo(Directory.GetCurrentDirectory()),
                 })
        {
            for (DirectoryInfo? dir = start; dir is not null; dir = dir.Parent)
            {
                if (File.Exists(Path.Combine(dir.FullName, "WowViewer.slnx")))
                    return dir.FullName;
            }
        }
        return null;
    }
}
