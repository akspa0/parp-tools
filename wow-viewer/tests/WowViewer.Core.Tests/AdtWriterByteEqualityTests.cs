using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using WowViewer.Core.IO.Maps;
using WowViewer.Tool.Inspect;

/// <summary>
/// Epic 322 T004: byte-identical regression scaffold for the ADT writer consolidation.
/// Covers the base writer's byte-preserving mode (T003) and the MCNK position relocation hook
/// (T002, ADR 319). The synthetic cases always run; the bounded real-tile case runs only when a
/// staged ADT directory is available and skips gracefully otherwise.
/// </summary>
public sealed class AdtWriterByteEqualityTests
{
    private const float MapOrigin = 17066.6666667f;
    private const float TileSize = 533.3333333f;
    private const float ChunkSize = 33.3333333f;

    [Fact]
    public void BuildBytePreserving_NoRelocation_IsByteIdentical()
    {
        byte[] bytes = LkAdtWriter.Build(BlankAdtFactory.CreateBlank("Test", 1, 2));

        byte[] preserved = LkAdtWriter.BuildBytePreserving(bytes);

        Assert.Equal(bytes, preserved);
        Assert.NotSame(bytes, preserved); // returns a copy, never aliases the input
    }

    [Fact]
    public void BuildBytePreserving_WithRelocation_MatchesRelocateMcnkPositions()
    {
        byte[] bytes = LkAdtWriter.Build(BlankAdtFactory.CreateBlank("Test", 1, 2));

        byte[] preserved = LkAdtWriter.BuildBytePreserving(bytes, 57, 15);
        byte[] relocated = LkAdtWriter.RelocateMcnkPositions(bytes, 57, 15);

        Assert.Equal(relocated, preserved);
        Assert.NotEqual(bytes, preserved); // positions changed
    }

    [Fact]
    public void BuildBytePreserving_RejectsHalfSpecifiedTileCoordinates()
    {
        byte[] bytes = LkAdtWriter.Build(BlankAdtFactory.CreateBlank("Test", 1, 2));

        Assert.Throws<ArgumentException>(() => LkAdtWriter.BuildBytePreserving(bytes, 3, null));
        Assert.Throws<ArgumentException>(() => LkAdtWriter.BuildBytePreserving(bytes, null, 4));
    }

    [Fact]
    public void RelocateMcnkPositions_NewHook_MatchesOldWrapperAndRewritesPositions()
    {
        byte[] adt = BuildSyntheticKncmAdt();

        byte[] viaNew = LkAdtWriter.RelocateMcnkPositions(adt, 57, 15);
        byte[] viaOld = DevelopmentChunkStitchSupport.RelocateMcnkPositions(adt, 57, 15);

        // The old entry point is a thin delegating wrapper; both must produce identical bytes.
        Assert.Equal(viaOld, viaNew);

        for (int c = 0; c < 256; c++)
        {
            int h = c * (4 + 4 + 0x80) + 8;
            int ix = c % 16, iy = c / 16;
            float wantX = MapOrigin - (15 * TileSize) - (iy * ChunkSize);
            float wantY = MapOrigin - (57 * TileSize) - (ix * ChunkSize);
            Assert.Equal(wantX, BinaryPrimitives.ReadSingleLittleEndian(viaNew.AsSpan(h + 0x68)), 2);
            Assert.Equal(wantY, BinaryPrimitives.ReadSingleLittleEndian(viaNew.AsSpan(h + 0x6C)), 2);
            Assert.Equal(9.7f, BinaryPrimitives.ReadSingleLittleEndian(viaNew.AsSpan(h + 0x70)), 2);
            Assert.Equal(ix, BinaryPrimitives.ReadInt32LittleEndian(viaNew.AsSpan(h + 0x04)));
            Assert.Equal(iy, BinaryPrimitives.ReadInt32LittleEndian(viaNew.AsSpan(h + 0x08)));
        }

        // Input is never mutated.
        Assert.Equal(533.3f, BinaryPrimitives.ReadSingleLittleEndian(adt.AsSpan(8 + 0x68)), 2);
    }

    [Fact]
    public void WriteBytePreserving_MatchesOldWritePathByteForByte()
    {
        string work = NewWorkDir("byteeq");
        try
        {
            Directory.CreateDirectory(work);
            byte[] donor = BuildSyntheticKncmAdt();

            // Old path: relocate then File.WriteAllBytes.
            string oldPath = Path.Combine(work, "old", "Test_3_4.adt");
            Directory.CreateDirectory(Path.GetDirectoryName(oldPath)!);
            byte[] oldBytes = DevelopmentChunkStitchSupport.RelocateMcnkPositions(donor, 3, 4);
            File.WriteAllBytes(oldPath, oldBytes);

            // New path: base writer byte-preserving mode.
            string newPath = Path.Combine(work, "new", "Test_3_4.adt");
            LkAdtWriter.WriteBytePreserving(newPath, donor, 3, 4);

            byte[] writtenOld = File.ReadAllBytes(oldPath);
            byte[] writtenNew = File.ReadAllBytes(newPath);
            Assert.Equal(writtenOld, writtenNew);
            Assert.Equal(
                Convert.ToHexString(SHA256.HashData(writtenOld)),
                Convert.ToHexString(SHA256.HashData(writtenNew)));

            // No-relocation write is byte-identical to the donor.
            string copyPath = Path.Combine(work, "copy", "Test_3_4.adt");
            LkAdtWriter.WriteBytePreserving(copyPath, donor);
            Assert.Equal(donor, File.ReadAllBytes(copyPath));
        }
        finally
        {
            if (Directory.Exists(work))
                Directory.Delete(work, recursive: true);
        }
    }

    [Fact]
    public void RealTileSet_OldAndNewPaths_AreByteIdentical()
    {
        string? root = Environment.GetEnvironmentVariable("WOWVIEWER_ADT_BYTE_EQUALITY_DIR")
            ?? Environment.GetEnvironmentVariable("WOWVIEWER_CLIENT_ROOT");
        if (string.IsNullOrWhiteSpace(root) || !Directory.Exists(root))
            return; // bounded real tile set not staged; skip gracefully

        string[] tiles = Directory
            .EnumerateFiles(root, "*.adt", SearchOption.AllDirectories)
            .Where(p =>
            {
                string name = Path.GetFileName(p);
                return !name.EndsWith("_tex0.adt", StringComparison.OrdinalIgnoreCase)
                    && !name.EndsWith("_obj0.adt", StringComparison.OrdinalIgnoreCase);
            })
            .OrderBy(p => p, StringComparer.Ordinal)
            .Take(4)
            .ToArray();
        if (tiles.Length == 0)
            return;

        string work = NewWorkDir("byteeq-real");
        try
        {
            Directory.CreateDirectory(work);
            foreach (string tile in tiles)
            {
                byte[] donor = File.ReadAllBytes(tile);
                string name = Path.GetFileName(tile);

                // The real development ADTs are Cataclysm split-format (normal MCNK tokens), not the
                // reversed-KNCM donor format the ADR 319 relocation hook targets. The byte-copy
                // donor transfer path is the no-relocation byte-preserving mode: old = raw
                // File.WriteAllBytes, new = LkAdtWriter.WriteBytePreserving. The relocation path is
                // covered by the synthetic KNCM test above.
                string oldPath = Path.Combine(work, "old", name);
                Directory.CreateDirectory(Path.GetDirectoryName(oldPath)!);
                File.WriteAllBytes(oldPath, donor);

                string newPath = Path.Combine(work, "new", name);
                LkAdtWriter.WriteBytePreserving(newPath, donor);

                Assert.Equal(File.ReadAllBytes(oldPath), File.ReadAllBytes(newPath));
            }
        }
        finally
        {
            if (Directory.Exists(work))
                Directory.Delete(work, recursive: true);
        }
    }

    private static string NewWorkDir(string prefix)
    {
        string dir = Path.Combine(AppContext.BaseDirectory, "v322-adt-writer-tests", prefix, Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        return dir;
    }

    private static byte[] BuildSyntheticKncmAdt()
    {
        // 256 KNCM tokens, each with a 0x80 header carrying donor positions at 0x68/0x6C and
        // chunk indices at 0x04/0x08.
        byte[] adt = new byte[256 * (4 + 4 + 0x80)];
        for (int c = 0; c < 256; c++)
        {
            int at = c * (4 + 4 + 0x80);
            Encoding.ASCII.GetBytes("KNCM").CopyTo(adt, at);
            BinaryPrimitives.WriteInt32LittleEndian(adt.AsSpan(at + 4), 0x80);
            int h = at + 8;
            BinaryPrimitives.WriteInt32LittleEndian(adt.AsSpan(h + 0x04), c % 16);
            BinaryPrimitives.WriteInt32LittleEndian(adt.AsSpan(h + 0x08), c / 16);
            BinaryPrimitives.WriteSingleLittleEndian(adt.AsSpan(h + 0x68), 533.3f); // donor PosX
            BinaryPrimitives.WriteSingleLittleEndian(adt.AsSpan(h + 0x6C), -1066.7f); // donor PosY
            BinaryPrimitives.WriteSingleLittleEndian(adt.AsSpan(h + 0x70), 9.7f); // base height
        }
        return adt;
    }
}
