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

            // Chunk 0 is the match; chunks 1, 16 and 17 share an edge/corner with it and receive the
            // duplicated boundary vertices plus the neighbour feather; every other chunk is
            // byte-identical. The full eight-neighbour manifold contract is covered by
            // ApplyFeathersEveryNeighbourAndKeepsSeamsManifold below.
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

    /// <summary>
    /// Regression for the "chunk spike" defect: a written chunk's perimeter is shared with its
    /// neighbours, so the old writer left each neighbour with the donor edge and its base interior
    /// (a cliff). The fix feathers the one-chunk ring. This test keeps the target perimeter fixed,
    /// checks all eight neighbours' shared heights and normals, proves the ring interior moved, and
    /// proves nothing two chunks away changed.
    /// </summary>
    [Fact]
    public void ApplyFeathersEveryNeighbourAndKeepsSeamsManifold()
    {
        string work = NewWorkDirectory();
        try
        {
            string baseDir = Path.Combine(work, "base");
            Directory.CreateDirectory(baseDir);
            // Gentle global slope: the base is smooth, so a large donor delta at the target
            // perimeter would be a cliff without the feather.
            byte[] baseAdt = BuildAdt(static (gx, gy) => 0.01f * (gx + gy));
            File.WriteAllBytes(Path.Combine(baseDir, "development_0_0.adt"), baseAdt);

            var tile = BuildTile(0, 0);
            // Interior chunk (5,5) so all eight neighbours are inside the tile.
            const int targetChunk = (5 * 16) + 5;
            float[] mesh = Enumerable.Range(0, 145).Select(i => 100f + i).ToArray();
            var match = new BrushTransferMatch(targetChunk % 16, targetChunk / 16,
                new CellCandidate("Donor", 0, 0, DonorDihedralTransform.Identity, 0f, 1f, 0f));

            string outDir = Path.Combine(work, "out");
            var (written, skipped, conflicts) = DonorBrushTransfer.Apply(baseDir, [tile], [match], _ => mesh, outDir);
            Assert.Equal(1, written);
            Assert.Equal(0, skipped);
            Assert.Equal(0, conflicts);

            var decoded = LkAdtReader.Read(File.ReadAllBytes(Path.Combine(outDir, "development_0_0.adt")), null, null, 0, 0);
            var baseDecoded = LkAdtReader.Read(baseAdt, null, null, 0, 0);
            int cx = targetChunk % 16, cy = targetChunk / 16;

            // 1. Target perimeter fixed: the target chunk's 145 vertices are exactly the donor mesh.
            for (int v = 0; v < 145; v++)
                Assert.Equal(mesh[v], decoded.Chunks[targetChunk].BaseHeight + decoded.Chunks[targetChunk].Heights[v], 3);

            // 2. Every surrounding chunk shares the target's perimeter (manifold heights + normals).
            for (int dy = -1; dy <= 1; dy++)
            for (int dx = -1; dx <= 1; dx++)
            {
                if (dx == 0 && dy == 0) continue;
                int neighbour = ((cy + dy) * 16) + (cx + dx);
                for (int ly = 0; ly <= 16; ly += 2)
                for (int lx = 0; lx <= 16; lx += 2)
                {
                    bool onSharedX = dx == 0 || (dx < 0 && lx == 0) || (dx > 0 && lx == 16);
                    bool onSharedY = dy == 0 || (dy < 0 && ly == 0) || (dy > 0 && ly == 16);
                    if (!onSharedX || !onSharedY) continue;
                    int targetV = DonorHeight257Sampler.LocalDenseToMcvtIndex(lx, ly);
                    int neighbourLx = dx < 0 ? 16 : dx > 0 ? 0 : lx;
                    int neighbourLy = dy < 0 ? 16 : dy > 0 ? 0 : ly;
                    int neighbourV = DonorHeight257Sampler.LocalDenseToMcvtIndex(neighbourLx, neighbourLy);
                    if (targetV < 0 || neighbourV < 0) continue;

                    float targetH = decoded.Chunks[targetChunk].BaseHeight + decoded.Chunks[targetChunk].Heights[targetV];
                    float neighbourH = decoded.Chunks[neighbour].BaseHeight + decoded.Chunks[neighbour].Heights[neighbourV];
                    Assert.Equal(targetH, neighbourH, 3);
                    for (int c = 0; c < 3; c++)
                        Assert.Equal(decoded.Chunks[targetChunk].Normals[(targetV * 3) + c],
                                     decoded.Chunks[neighbour].Normals[(neighbourV * 3) + c]);
                }
            }

            // 3. The feather actually moved the ring interior (not just the shared edge).
            int feathered = 0;
            for (int dy = -1; dy <= 1; dy++)
            for (int dx = -1; dx <= 1; dx++)
            {
                if (dx == 0 && dy == 0) continue;
                int neighbour = ((cy + dy) * 16) + (cx + dx);
                for (int v = 0; v < 145; v++)
                    if (Math.Abs(baseDecoded.Chunks[neighbour].Heights[v] - decoded.Chunks[neighbour].Heights[v]) > 1e-3f)
                        feathered++;
            }
            Assert.True(feathered > 0, "the neighbour ring was not feathered");

            // 4. No cascade: chunks two or more away are byte-identical to the base.
            for (int i = 0; i < 256; i++)
            {
                int icx = i % 16, icy = i / 16;
                if (Math.Abs(icx - cx) <= 1 && Math.Abs(icy - cy) <= 1) continue;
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

    /// <summary>
    /// The terrain writer preserves every non-mesh byte, so a written chunk keeps the base tile's
    /// (often absent) textures. This proves the texture step rebuilds the written chunk with the
    /// donor's MCLY layers, MCAL alpha and MTEX names.
    /// </summary>
    [Fact]
    public void TextureTransferRebuildsWrittenChunkWithDonorLayers()
    {
        string work = NewWorkDirectory();
        try
        {
            string outDir = Path.Combine(work, "out");
            Directory.CreateDirectory(outDir);
            File.WriteAllBytes(Path.Combine(outDir, "development_0_0.adt"), BuildAdt(static (_, _) => 0f));

            var tile = BuildTile(0, 0);
            var match = new BrushTransferMatch(0, 0,
                new CellCandidate("Donor", 0, 0, DonorDihedralTransform.Identity, 0f, 1f, 0f));
            var alpha = new byte[64 * 64];
            Array.Fill(alpha, (byte)128);
            var texture = new DonorBrushTextureTransfer.DonorChunkTexture(
                [new LkMclyEntry(0, 0, 0, 0), new LkMclyEntry(1, 0x100, 0, 0)],
                alpha,
                ["base.blp", "overlay.blp"]);

            int textured = DonorBrushTextureTransfer.Apply(outDir, [tile], [match], _ => texture);

            Assert.Equal(1, textured);
            var decoded = LkAdtReader.Read(
                File.ReadAllBytes(Path.Combine(outDir, "development_0_0.adt")), null, null, 0, 0);
            Assert.Equal(new[] { "base.blp", "overlay.blp" }, decoded.TextureNames);
            Assert.Equal(2, decoded.Chunks[0].Layers.Count);
            Assert.Equal(0u, decoded.Chunks[0].Layers[0].TextureId);
            Assert.Equal(1u, decoded.Chunks[0].Layers[1].TextureId);
            Assert.Equal(0x100u, decoded.Chunks[0].Layers[1].Flags);
            Assert.NotNull(decoded.Chunks[0].AlphaMapData);
            Assert.True(decoded.Chunks[0].AlphaMapData!.Length > 0);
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
