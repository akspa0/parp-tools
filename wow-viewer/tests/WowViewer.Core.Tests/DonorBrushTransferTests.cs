using System.Buffers.Binary;
using System.Text;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Core.Tests;

/// <summary>
/// T018: <see cref="DonorBrushTransfer"/> writes accepted matches into a base development ADT through
/// the selective MCVT/MCNR writer, preserves non-target chunks, and is byte-deterministic across runs.
/// </summary>
public sealed class DonorBrushTransferTests
{
    [Fact]
    public void ApplyWritesMatchedChunkPreservesOthersAndIsDeterministic()
    {
        string work = NewWorkDirectory();
        try
        {
            string baseDir = Path.Combine(work, "base");
            Directory.CreateDirectory(baseDir);
            // Non-flat base built from ONE consistent global lattice so shared chunk edges agree.
            // (A per-chunk fixture makes ReadDevelopmentAdtHeight257 reconstruct an inconsistent
            // lattice and re-sampling then rewrites non-target chunks — a fixture bug, not a writer
            // bug: real ADTs share edge vertices between adjacent chunks.)
            byte[] baseAdt = BuildAdt(static (gx, gy) => gx + gy + 1f);
            File.WriteAllBytes(Path.Combine(baseDir, "development_0_0.adt"), baseAdt);

            var tile = BuildTile(0, 0);
            float[] mesh = Enumerable.Range(0, 145).Select(i => (float)i).ToArray();
            var match = new BrushTransferMatch(0, 0,
                new CellCandidate("Donor", 0, 0, DonorDihedralTransform.Identity, 0f, 1f, 0f));

            string out1 = Path.Combine(work, "out1");
            string out2 = Path.Combine(work, "out2");
            var (written, skipped, conflicts) = DonorBrushTransfer.Apply(baseDir, [tile], [match], _ => mesh, out1);
            Assert.Equal(1, written);
            Assert.Equal(0, skipped);
            Assert.Equal(0, conflicts);
            DonorBrushTransfer.Apply(baseDir, [tile], [match], _ => mesh, out2);

            byte[] output = File.ReadAllBytes(Path.Combine(out1, "development_0_0.adt"));
            Assert.Equal(output, File.ReadAllBytes(Path.Combine(out2, "development_0_0.adt")));

            var decoded = LkAdtReader.Read(output, null, null, 0, 0);
            Assert.Equal(mesh, decoded.Chunks[0].Heights);

            // Chunk 0 is the match; chunks 1, 16 and 17 share an edge/corner with it and legitimately
            // receive the duplicated boundary vertices; every other chunk is byte-identical.
            var baseDecoded = LkAdtReader.Read(baseAdt, null, null, 0, 0);
            for (int i = 0; i < 256; i++)
            {
                if (i is 0 or 1 or 16 or 17) continue;
                for (int v = 0; v < 145; v++)
                    Assert.True(Math.Abs(baseDecoded.Chunks[i].Heights[v] - decoded.Chunks[i].Heights[v]) < 1e-4f,
                        $"chunk {i} vertex {v}: base={baseDecoded.Chunks[i].Heights[v]} out={decoded.Chunks[i].Heights[v]}");
            }
        }
        finally
        {
            DeleteWorkDirectory(work);
        }
    }

    [Fact]
    public void ApplyCopiesTileWithoutMatchesByteForByte()
    {
        string work = NewWorkDirectory();
        try
        {
            string baseDir = Path.Combine(work, "base");
            Directory.CreateDirectory(baseDir);
            byte[] baseAdt = BuildAdt(static (_, _) => 0f);
            File.WriteAllBytes(Path.Combine(baseDir, "development_0_0.adt"), baseAdt);

            string outDir = Path.Combine(work, "out");
            var (written, skipped, conflicts) = DonorBrushTransfer.Apply(
                baseDir, [BuildTile(0, 0)], [], _ => throw new InvalidOperationException("no resolve"), outDir);

            Assert.Equal(0, written);
            Assert.Equal(0, skipped);
            Assert.Equal(0, conflicts);
            Assert.Equal(baseAdt, File.ReadAllBytes(Path.Combine(outDir, "development_0_0.adt")));
        }
        finally
        {
            DeleteWorkDirectory(work);
        }
    }

    internal static WdlTileSummary BuildTile(int tileX, int tileY) =>
        new(tileX, tileY, new short[17 * 17], new short[16 * 16], 0, 0);

    /// <summary>
    /// Synthetic development root ADT: MVER + MHDR + 256 MCNK chunks (no MCIN, matching the real
    /// development root layout). Each chunk carries a 145-float MCVT and a 448-byte MCNR.
    /// </summary>
    internal static byte[] BuildAdt(Func<int, int, float> heightAtGlobalDense) =>
        BuildAdtCore((chunkIndex, v) =>
        {
            var (lx, ly) = DonorHeight257Sampler.McvtToLocalDense(v);
            return heightAtGlobalDense(((chunkIndex % 16) * 16) + lx, ((chunkIndex / 16) * 16) + ly);
        });

    /// <summary>Builds an ADT whose MCVT vertex <c>v</c> of chunk <c>chunkIndex</c> is <c>heightAtMcvt(chunkIndex, v)</c>.</summary>
    internal static byte[] BuildAdtFromMcvt(Func<int, int, float> heightAtMcvt) => BuildAdtCore(heightAtMcvt);

    private static byte[] BuildAdtCore(Func<int, int, float> heightAtMcvt)
    {
        var result = new List<byte>();
        result.AddRange(Chunk("REVM", new byte[4]));
        result.AddRange(Chunk("RDHM", new byte[64]));
        for (int i = 0; i < 256; i++)
            result.AddRange(BuildMcnk(i % 16, i / 16, i, heightAtMcvt));
        return result.ToArray();
    }

    private static byte[] BuildMcnk(int cx, int cy, int chunkIndex, Func<int, int, float> heightAtMcvt)
    {
        const int headerSize = 128;
        const int mcvtFloats = 145;
        const int mcnrBytes = 448;
        const int mcvtHeader = headerSize;                 // 128, payload-relative
        const int mcvtData = mcvtHeader + 8;               // 136
        const int mcnrHeader = mcvtData + (mcvtFloats * 4); // 716
        const int mcnrData = mcnrHeader + 8;               // 724

        var payload = new byte[mcnrData + mcnrBytes];
        BinaryPrimitives.WriteInt32LittleEndian(payload.AsSpan(0x04, 4), cx);
        BinaryPrimitives.WriteInt32LittleEndian(payload.AsSpan(0x08, 4), cy);
        BinaryPrimitives.WriteInt32LittleEndian(payload.AsSpan(0x14, 4), mcvtData);
        BinaryPrimitives.WriteInt32LittleEndian(payload.AsSpan(0x18, 4), mcnrData);
        BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(0x70, 4), 0f);

        Encoding.ASCII.GetBytes("TVCM").CopyTo(payload, mcvtHeader);
        BinaryPrimitives.WriteInt32LittleEndian(payload.AsSpan(mcvtHeader + 4, 4), mcvtFloats * 4);
        for (int v = 0; v < mcvtFloats; v++)
            BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(mcvtData + (v * 4), 4), heightAtMcvt(chunkIndex, v));

        Encoding.ASCII.GetBytes("RNCM").CopyTo(payload, mcnrHeader);
        BinaryPrimitives.WriteInt32LittleEndian(payload.AsSpan(mcnrHeader + 4, 4), mcnrBytes);
        // Non-zero normals so the writer's trailing-zero trim never eats the last chunk.
        for (int i = mcnrData; i < payload.Length; i++) payload[i] = 0x7F;

        return Chunk("KNCM", payload);
    }

    private static byte[] Chunk(string tag, byte[] payload)
    {
        var result = new byte[8 + payload.Length];
        Encoding.ASCII.GetBytes(tag).CopyTo(result, 0);
        BinaryPrimitives.WriteInt32LittleEndian(result.AsSpan(4, 4), payload.Length);
        Array.Copy(payload, 0, result, 8, payload.Length);
        return result;
    }

    internal static string NewWorkDirectory()
    {
        string work = Path.Combine(Path.GetTempPath(), "spec315-t018-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(work);
        return work;
    }

    internal static void DeleteWorkDirectory(string work)
    {
        if (Directory.Exists(work)) Directory.Delete(work, recursive: true);
    }
}
