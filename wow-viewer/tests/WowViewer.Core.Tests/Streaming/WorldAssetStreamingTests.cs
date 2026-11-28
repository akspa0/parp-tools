using System.Text;
using WowViewer.Core.IO.Converters;
using WoWViewer.Terrain.Streaming;

namespace WowViewer.Core.Tests.Streaming;

public sealed class WorldAssetStreamingTests
{
    [Fact]
    public void WorldAssetPriorityQueue_OrdersNearestAndInFrustumAheadOfDistantAndOffFrustum()
    {
        var queue = new WorldAssetPriorityQueue();

        // Off-frustum at 100 yd -> score = 10,000
        Assert.True(queue.EnqueueOrUpdate("world\\doodad\\distant_tree.m2", isMdx: true, distanceSq: 100f * 100f, inFrustum: false, isPriority: false));
        // In-frustum at 120 yd -> score = 14,400 * 0.25 = 3,600 (beats 100 yd behind camera!)
        Assert.True(queue.EnqueueOrUpdate("world\\wmo\\barn.wmo", isMdx: false, distanceSq: 120f * 120f, inFrustum: true, isPriority: true));
        // In-frustum at 20 yd -> score = 400 * 0.25 = 100
        Assert.True(queue.EnqueueOrUpdate("world\\doodad\\near_fence.m2", isMdx: true, distanceSq: 20f * 20f, inFrustum: true, isPriority: true));

        Assert.Equal(3, queue.Count);
        Assert.Equal(1, queue.PriorityMdxCount);
        Assert.Equal(1, queue.PriorityWmoCount);

        Assert.True(queue.TryDequeue(out bool firstIsMdx, out string? firstKey));
        Assert.True(firstIsMdx);
        Assert.Equal("world\\doodad\\near_fence.m2", firstKey);
        Assert.Equal(0, queue.PriorityMdxCount);

        Assert.True(queue.TryDequeue(out bool secondIsMdx, out string? secondKey));
        Assert.False(secondIsMdx);
        Assert.Equal("world\\wmo\\barn.wmo", secondKey);
        Assert.Equal(0, queue.PriorityWmoCount);

        Assert.True(queue.TryDequeue(out bool thirdIsMdx, out string? thirdKey));
        Assert.True(thirdIsMdx);
        Assert.Equal("world\\doodad\\distant_tree.m2", thirdKey);
        Assert.Equal(0, queue.Count);
    }

    [Fact]
    public void WorldAssetPriorityQueue_PromotesExistingEntryWhenObservedCloserWithoutDuplicating()
    {
        var queue = new WorldAssetPriorityQueue();

        Assert.True(queue.EnqueueOrUpdate("model_a.m2", isMdx: true, distanceSq: 500f * 500f, inFrustum: false, isPriority: false));
        Assert.True(queue.EnqueueOrUpdate("model_b.m2", isMdx: true, distanceSq: 100f * 100f, inFrustum: true, isPriority: true));

        // Camera flies close to model_a: re-enqueue with closer distance promotes it without adding a second logical item.
        Assert.False(queue.EnqueueOrUpdate("model_a.m2", isMdx: true, distanceSq: 10f * 10f, inFrustum: true, isPriority: true));
        Assert.Equal(2, queue.Count);
        Assert.Equal(2, queue.PriorityMdxCount);

        Assert.True(queue.TryDequeue(out _, out string? first));
        Assert.Equal("model_a.m2", first);

        Assert.True(queue.TryDequeue(out _, out string? second));
        Assert.Equal("model_b.m2", second);

        Assert.False(queue.TryDequeue(out _, out _));
        Assert.Equal(0, queue.PriorityMdxCount);
    }

    [Fact]
    public void WorldAssetPriorityQueue_PrunesStaleCandidatesBeyondMaxScore()
    {
        var queue = new WorldAssetPriorityQueue();
        queue.EnqueueOrUpdate("near.m2", isMdx: true, distanceSq: 50f * 50f, inFrustum: true, isPriority: true);
        queue.EnqueueOrUpdate("far_stale.m2", isMdx: true, distanceSq: 3000f * 3000f, inFrustum: false, isPriority: true);

        int pruned = queue.PruneBeyond(800f * 800f);

        Assert.Equal(1, pruned);
        Assert.Equal(1, queue.Count);
        Assert.Equal(1, queue.PriorityMdxCount);
        Assert.True(queue.TryDequeue(out _, out string? remaining));
        Assert.Equal("near.m2", remaining);
    }

    [Fact]
    public void WmoV14InMemoryParse_MatchesFileBasedParseParity()
    {
        byte[] syntheticV14 = BuildMinimalWmoV14Bytes();
        string tempDir = Path.Combine(AppContext.BaseDirectory, "test_scratch_wmo275");
        Directory.CreateDirectory(tempDir);
        string tempFile = Path.Combine(tempDir, "parity_test_v14.wmo");

        try
        {
            File.WriteAllBytes(tempFile, syntheticV14);
            var converter = new WmoV14ToV17Converter();

            WmoV14ToV17Converter.WmoV14Data fromFile = converter.ParseWmoV14(tempFile);
            WmoV14ToV17Converter.WmoV14Data fromMemory = converter.ParseWmoV14(syntheticV14);

            Assert.Equal(fromFile.Version, fromMemory.Version);
            Assert.Equal(fromFile.GroupCount, fromMemory.GroupCount);
            Assert.Equal(fromFile.Materials.Count, fromMemory.Materials.Count);
            Assert.Equal(fromFile.GroupInfos.Count, fromMemory.GroupInfos.Count);
            Assert.Equal(fromFile.BoundsMin, fromMemory.BoundsMin);
            Assert.Equal(fromFile.BoundsMax, fromMemory.BoundsMax);
            Assert.Equal(fromFile.MotxRaw, fromMemory.MotxRaw);
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    private static byte[] BuildMinimalWmoV14Bytes()
    {
        using var ms = new MemoryStream();
        using var bw = new BinaryWriter(ms, Encoding.ASCII, leaveOpen: true);

        static void WriteChunk(BinaryWriter writer, string fourCcReadable, byte[] payload)
        {
            // On-disk WMO chunks store reversed ASCII FourCCs ("MVER" -> "REVM").
            char[] rev = fourCcReadable.ToCharArray();
            Array.Reverse(rev);
            writer.Write(Encoding.ASCII.GetBytes(rev));
            writer.Write((uint)payload.Length);
            writer.Write(payload);
        }

        // MVER (version 14)
        WriteChunk(bw, "MVER", BitConverter.GetBytes(14u));

        // Build MOMO subchunks: MOHD + MOTX + MOGN + MOGI
        using var momoStream = new MemoryStream();
        using (var momoWriter = new BinaryWriter(momoStream, Encoding.ASCII, leaveOpen: true))
        {
            // MOHD (64 bytes)
            byte[] mohd = new byte[64];
            BitConverter.GetBytes(1u).CopyTo(mohd, 0);  // nMaterials
            BitConverter.GetBytes(1u).CopyTo(mohd, 4);  // nGroups
            BitConverter.GetBytes(-10f).CopyTo(mohd, 36);
            BitConverter.GetBytes(-20f).CopyTo(mohd, 40);
            BitConverter.GetBytes(-5f).CopyTo(mohd, 44);
            BitConverter.GetBytes(10f).CopyTo(mohd, 48);
            BitConverter.GetBytes(20f).CopyTo(mohd, 52);
            BitConverter.GetBytes(15f).CopyTo(mohd, 56);
            WriteChunk(momoWriter, "MOHD", mohd);

            // MOTX
            byte[] motx = Encoding.ASCII.GetBytes("DUNGEONS\\TEXTURES\\STONE01.BLP\0");
            WriteChunk(momoWriter, "MOTX", motx);

            // MOMT (1 material x 44 bytes in v14)
            byte[] momt = new byte[44];
            WriteChunk(momoWriter, "MOMT", momt);

            // MOGN
            byte[] mogn = Encoding.ASCII.GetBytes("main_hall\0");
            WriteChunk(momoWriter, "MOGN", mogn);

            // MOGI (1 group info x 40 bytes in v14)
            byte[] mogi = new byte[40];
            WriteChunk(momoWriter, "MOGI", mogi);
        }

        WriteChunk(bw, "MOMO", momoStream.ToArray());
        bw.Flush();
        return ms.ToArray();
    }
}
