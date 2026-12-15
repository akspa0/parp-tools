using System.Buffers.Binary;
using System.IO.Compression;
using System.Text;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using WowViewer.Core.IO.Maps;

namespace WowViewer.Core.Tests;

/// <summary>
/// T018/T019: the Spec 317 whole-tile writer. A preserved tile is byte-identical to its base; a
/// rebuilt tile writes all 256 chunks from its <c>height_257</c> field and bakes MCCV at full
/// brightness (ADR 317 D12, FR-004, SC-002).
/// </summary>
public sealed class ContiguousRegionWriterTests
{
    [Fact]
    public void PreservedTileIsByteIdenticalToBase()
    {
        string work = NewWorkDirectory();
        try
        {
            string baseDir = Path.Combine(work, "base");
            Directory.CreateDirectory(baseDir);
            byte[] baseBytes = LkAdtWriter.Build(BlankAdtFactory.CreateBlank("development", 0, 0));
            File.WriteAllBytes(Path.Combine(baseDir, "development_0_0.adt"), baseBytes);

            RegionPlan plan = BuildPlan(ChunkSource.Preserved);
            var options = new RebuildWriteOptions(
                baseDir, Path.Combine(work, "minimaps"), Path.Combine(work, "out"), null);

            TileWriteResult result = ContiguousRegionWriter.WriteTile(plan, 0, 0, options);

            Assert.Equal("preserved", result.Action);
            Assert.Equal(0, result.ChunksWritten);
            Assert.Equal(result.BaseSha256, result.AdtSha256);
            Assert.Equal(baseBytes, File.ReadAllBytes(Path.Combine(work, "out", "development_0_0.adt")));
        }
        finally
        {
            Directory.Delete(work, recursive: true);
        }
    }

    [Fact]
    public void RebuiltTileWritesAllChunksAndBakesMccv()
    {
        string work = NewWorkDirectory();
        try
        {
            string baseDir = Path.Combine(work, "base");
            string heightDir = Path.Combine(work, "height");
            string minimapDir = Path.Combine(work, "minimaps");
            Directory.CreateDirectory(baseDir);
            Directory.CreateDirectory(heightDir);
            Directory.CreateDirectory(minimapDir);
            File.WriteAllBytes(
                Path.Combine(baseDir, "development_0_0.adt"),
                LkAdtWriter.Build(BlankAdtFactory.CreateBlank("development", 0, 0)));
            WriteHeightNpz(Path.Combine(heightDir, "0_0.npz"), BuildHeight());
            WriteMinimap(Path.Combine(minimapDir, "development_0_0.png"));

            RegionPlan plan = BuildPlan(ChunkSource.Estimate);
            var options = new RebuildWriteOptions(
                baseDir, minimapDir, Path.Combine(work, "out"), null, heightDir);

            TileWriteResult result = ContiguousRegionWriter.WriteTile(plan, 0, 0, options);

            Assert.Equal("rebuilt", result.Action);
            Assert.Equal(256, result.ChunksWritten);
            Assert.Equal(0, result.MissingChunks);
            Assert.Equal(256, result.EstimateChunks);
            Assert.True(result.Mccv);
            Assert.True(File.Exists(Path.Combine(work, "out", "development_0_0.adt")));
            Assert.NotEqual(result.BaseSha256, result.AdtSha256);
        }
        finally
        {
            Directory.Delete(work, recursive: true);
        }
    }

    [Fact]
    public void MissingHeightFieldFailsClosed()
    {
        string work = NewWorkDirectory();
        try
        {
            string baseDir = Path.Combine(work, "base");
            Directory.CreateDirectory(baseDir);
            File.WriteAllBytes(
                Path.Combine(baseDir, "development_0_0.adt"),
                LkAdtWriter.Build(BlankAdtFactory.CreateBlank("development", 0, 0)));

            RegionPlan plan = BuildPlan(ChunkSource.Estimate);
            var options = new RebuildWriteOptions(
                baseDir, Path.Combine(work, "minimaps"), Path.Combine(work, "out"), null,
                Path.Combine(work, "height"));

            Assert.Throws<FileNotFoundException>(
                () => ContiguousRegionWriter.WriteTile(plan, 0, 0, options));
        }
        finally
        {
            Directory.Delete(work, recursive: true);
        }
    }

    [Fact]
    public void MissingBaseAdtFailsClosed()
    {
        string work = NewWorkDirectory();
        try
        {
            RegionPlan plan = BuildPlan(ChunkSource.Estimate);
            var options = new RebuildWriteOptions(
                Path.Combine(work, "base"), Path.Combine(work, "minimaps"),
                Path.Combine(work, "out"), null, Path.Combine(work, "height"));

            Assert.Throws<FileNotFoundException>(
                () => ContiguousRegionWriter.WriteTile(plan, 0, 0, options));
        }
        finally
        {
            Directory.Delete(work, recursive: true);
        }
    }

    [Fact]
    public void BuildChunkLatticePastesDonorChunk()
    {
        float[,] target = ConstantField(100f);
        float[,] donor = ConstantField(150f);
        RegionPlan plan = BuildDonorPlan(0);

        float[,] lattice = ContiguousRegionWriter.BuildChunkLattice(plan, 0, 0, target, _ => donor);

        Assert.Equal(150f, lattice[8, 8]);
        Assert.Equal(150f, lattice[8, 0]);
        Assert.Equal(150f, lattice[8, 16]);
        Assert.Equal(100f, lattice[8, 24]);
    }

    [Fact]
    public void BuildChunkLatticeAppliesTransformAndZFit()
    {
        float[,] target = ConstantField(0f);
        var donor = new float[257, 257];
        for (int y = 0; y < 257; y++)
        {
            for (int x = 0; x < 257; x++)
                donor[y, x] = x;
        }
        RegionPlan plan = BuildDonorPlan(0, "flipx", 2f, 5f);

        float[,] lattice = ContiguousRegionWriter.BuildChunkLattice(plan, 0, 0, target, _ => donor);

        // flipx maps lx -> 16-lx; the donor value is the x coordinate, so lx=0 -> 16, lx=16 -> 0.
        Assert.Equal((2f * 16f) + 5f, lattice[0, 0]);
        Assert.Equal(5f, lattice[0, 16]);
    }

    [Fact]
    public void PerimeterBlendSmoothsDonorSeam()
    {
        float[,] target = ConstantField(100f);
        float[,] donor = ConstantField(150f);
        RegionPlan plan = BuildDonorPlan(0);

        float[,] lattice = ContiguousRegionWriter.BuildChunkLattice(plan, 0, 0, target, _ => donor);
        ContiguousRegionWriter.ApplyPerimeterBlend(lattice);

        Assert.Equal(150f, lattice[8, 16]); // shared edge is unchanged
        Assert.True(lattice[8, 17] > 100f);
        Assert.True(lattice[8, 17] < 150f);
        Assert.True(lattice[8, 24] < lattice[8, 17]); // centre is less blended than the edge
        Assert.Equal(100f, lattice[8, 40]); // two chunks away is untouched
    }

    [Fact]
    public void SplitBaseIsConvertedToMonolithicLkBeforeWriting()
    {
        string sourceRoot = Path.Combine(
            MapTestPaths.OriginalDevelopmentDirectoryPath, "development_1_0.adt");
        Assert.True(File.Exists(sourceRoot), $"missing real split base: {sourceRoot}");
        byte[] splitBytes = File.ReadAllBytes(sourceRoot);
        Assert.False(ContiguousRegionWriter.IsMonolithicLk(splitBytes));

        string work = NewWorkDirectory();
        try
        {
            string baseDir = Path.Combine(work, "base");
            Directory.CreateDirectory(baseDir);
            File.Copy(sourceRoot, Path.Combine(baseDir, "development_1_0.adt"));
            foreach (string suffix in new[] { "_tex0", "_obj0" })
            {
                string sibling = Path.Combine(
                    MapTestPaths.OriginalDevelopmentDirectoryPath,
                    "development_1_0" + suffix + ".adt");
                if (File.Exists(sibling))
                    File.Copy(sibling, Path.Combine(baseDir, "development_1_0" + suffix + ".adt"));
            }

            RegionPlan plan = BuildPlan(ChunkSource.Preserved, tileX: 1, tileY: 0);
            var options = new RebuildWriteOptions(
                baseDir, Path.Combine(work, "minimaps"), Path.Combine(work, "out"), null);

            TileWriteResult result = ContiguousRegionWriter.WriteTile(plan, 1, 0, options);

            string outPath = Path.Combine(work, "out", "development_1_0.adt");
            byte[] outBytes = File.ReadAllBytes(outPath);
            Assert.Equal("preserved", result.Action);
            Assert.True(ContiguousRegionWriter.IsMonolithicLk(outBytes), "output must be LK (MVER)");
            Assert.NotEqual(splitBytes.Length, outBytes.Length);
            Assert.Equal(result.AdtSha256, result.BaseSha256);
            Assert.False(File.Exists(Path.Combine(work, "out", "development_1_0_tex0.adt")));
            Assert.False(File.Exists(Path.Combine(work, "out", "development_1_0_obj0.adt")));
        }
        finally
        {
            Directory.Delete(work, recursive: true);
        }
    }

    [Fact]
    public void MonolithicLkBaseIsNotConverted()
    {
        string work = NewWorkDirectory();
        try
        {
            string path = Path.Combine(work, "development_0_0.adt");
            File.WriteAllBytes(path, LkAdtWriter.Build(BlankAdtFactory.CreateBlank("development", 0, 0)));

            bool converted = ContiguousRegionWriter.TryConvertSplitBaseToLk(
                path, Path.Combine(work, "converted.adt"), 0, 0);

            Assert.False(converted);
            Assert.False(File.Exists(Path.Combine(work, "converted.adt")));
        }
        finally
        {
            Directory.Delete(work, recursive: true);
        }
    }

    private static float[,] ConstantField(float value)
    {
        var field = new float[257, 257];
        for (int y = 0; y < 257; y++)
        {
            for (int x = 0; x < 257; x++)
                field[y, x] = value;
        }
        return field;
    }

    private static RegionPlan BuildDonorPlan(
        int donorChunk, string transform = "identity", float zScale = 1f, float zOffset = 0f)
    {
        var assignments = new List<ChunkAssignment>(256);
        for (int chunk = 0; chunk < 256; chunk++)
        {
            assignments.Add(chunk == donorChunk
                ? new ChunkAssignment(
                    0, 0, chunk, ChunkSource.Donor, $"3_0_1_8303/Azeroth/1_1/{chunk}",
                    transform, zScale, zOffset, 2, 0.9f, "patch/run/0")
                : new ChunkAssignment(
                    0, 0, chunk, ChunkSource.Estimate, null, null, null, null, 0, 0.9f, null));
        }
        var patch = new DonorPatch("patch/run/0", 0, 0, new byte[32], 4, 2, 0f);
        return new RegionPlan { Assignments = assignments, Patches = new[] { patch } };
    }

    private static RegionPlan BuildPlan(ChunkSource source, int tileX = 0, int tileY = 0)
    {
        var assignments = new List<ChunkAssignment>(256);
        for (int chunk = 0; chunk < 256; chunk++)
        {
            assignments.Add(new ChunkAssignment(
                tileX, tileY, chunk, source, null, null, null, null, 0, 0.9f, null));
        }
        return new RegionPlan { Assignments = assignments, Patches = Array.Empty<DonorPatch>() };
    }

    private static float[,] BuildHeight()
    {
        var height = new float[257, 257];
        for (int y = 0; y < 257; y++)
        {
            for (int x = 0; x < 257; x++)
                height[y, x] = 100f + (y * 0.1f) + (x * 0.05f);
        }
        return height;
    }

    private static void WriteMinimap(string path)
    {
        using var image = new Image<Rgba32>(256, 256);
        for (int y = 0; y < 256; y++)
        {
            for (int x = 0; x < 256; x++)
                image[x, y] = new Rgba32((byte)x, (byte)y, 128, 255);
        }
        image.SaveAsPng(path);
    }

    private static void WriteHeightNpz(string path, float[,] height)
    {
        const string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (257, 257), }";
        int padding = (64 - ((10 + header.Length + 1) % 64)) % 64;
        byte[] headerBytes = Encoding.ASCII.GetBytes(header + new string(' ', padding) + "\n");

        using var npy = new MemoryStream();
        npy.Write(new byte[] { 0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y', 1, 0 });
        Span<byte> length = stackalloc byte[2];
        BinaryPrimitives.WriteUInt16LittleEndian(length, (ushort)headerBytes.Length);
        npy.Write(length);
        npy.Write(headerBytes);
        Span<byte> value = stackalloc byte[4];
        for (int y = 0; y < 257; y++)
        {
            for (int x = 0; x < 257; x++)
            {
                BinaryPrimitives.WriteSingleLittleEndian(value, height[y, x]);
                npy.Write(value);
            }
        }

        using FileStream file = File.Create(path);
        using var zip = new ZipArchive(file, ZipArchiveMode.Create);
        ZipArchiveEntry entry = zip.CreateEntry("height_257.npy", CompressionLevel.Optimal);
        using Stream entryStream = entry.Open();
        npy.Position = 0;
        npy.CopyTo(entryStream);
    }

    private static string NewWorkDirectory()
    {
        string path = Path.Combine(
            Path.GetTempPath(), "wowviewer-317-writer-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(path);
        return path;
    }
}
