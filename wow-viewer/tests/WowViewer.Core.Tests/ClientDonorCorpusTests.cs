using System.Text.Json;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Core.Tests;

public sealed partial class MpqArchiveCatalogTests
{
    [Theory]
    [InlineData(false, false, false, 7)]
    [InlineData(true, false, false, 7)]
    [InlineData(false, true, false, 7)]
    [InlineData(false, false, true, 7)]
    [InlineData(false, false, false, 0)]
    [InlineData(false, false, false, 50)]
    public void ClientDonorCorpus_ReconcilesAllMapsBeforePublishing(bool broken, bool missing, bool brokenWithWdl, int height)
    {
        string root = Directory.CreateDirectory(Path.Combine(AppContext.BaseDirectory, "corpus-" + Guid.NewGuid())).FullName;
        try
        {
            string target = Path.Combine(root, "development.wdl");
            string output = Path.Combine(root, "result");
            string ledger = Path.Combine(output, "ledger.json");
            WdlWriter.Write(target, [BlankAdtFactory.CreateBlankWdlTile(2, 5)]);
            var extra = BlankAdtFactory.CreateBlank("Extra", 1, 0);
            foreach (var chunk in extra.Chunks) Array.Fill(chunk.Heights, (float)height);
            var bytes = LkAdtWriter.Build(extra);
            if (brokenWithWdl)
            {
                var summary = MapFileSummaryReader.Read(new MemoryStream(bytes), "Extra_1_0.adt");
                var chunk = summary.Chunks.First(c => c.Id == WowViewer.Core.Maps.MapChunkIds.Mcnk);
                bytes.AsSpan((int)chunk.DataOffset + 0x14, 4).Clear();
            }
            CreateMpqArchive(Path.Combine(root, "common.mpq"),
                new MpqEntry(@"DBFilesClient\Map.dbc", DonorTileInventoryTests.MapTable()),
                new MpqEntry("(listfile)", "World\\Maps\\Extra\\Extra.wdl\n"u8.ToArray()),
                new MpqEntry(@"World\Maps\Extra\Extra.wdl", WdlWriter.Build([BlankAdtFactory.CreateBlankWdlTile(1, 0, 50)])),
                new MpqEntry(@"World\Maps\Extra\Extra_1_0.adt", bytes),
                new MpqEntry(@"World\Maps\Hidden\Hidden_63_63.adt", broken ? [1] : LkAdtWriter.Build(BlankAdtFactory.CreateBlank("Hidden", 63, 63))));
            string cache = Path.Combine(root, "cache.json");
            File.WriteAllText(cache, JsonSerializer.Serialize(new { ArchiveRoots = new[] { root },
                AllEntries = missing ? new[] { @"World\Maps\Lost\Lost_57_12.adt" } : Array.Empty<string>() }));
            void Run() => ClientDonorCorpus.Build(root, "test", target, output, cache, legacyTileDiagnostic: true);
            bool failed = broken || missing || brokenWithWdl;
            if (failed) Assert.Throws<InvalidDataException>(Run);
            else Run();
            using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(output, "inventory.json")));
            var meta = doc.RootElement.GetProperty("metadata");
            Assert.Equal(missing ? 4 : 3, meta.GetProperty("maps").GetArrayLength());
            Assert.Equal(missing ? 3 : 2, meta.GetProperty("found").GetInt32());
            int indexed = broken || brokenWithWdl ? 1 : 2;
            Assert.Equal(indexed, meta.GetProperty("indexed").GetInt32());
            Assert.Equal(indexed, meta.GetProperty("derived").GetInt32());
            Assert.Equal(brokenWithWdl ? 0 : 1, meta.GetProperty("nativeCompared").GetInt32());
            Assert.Equal(brokenWithWdl || height == 50 ? 0 : 1, meta.GetProperty("nativeDifferent").GetInt32());
            var tiles = doc.RootElement.GetProperty("tiles");
            Assert.Equal(indexed, tiles.GetArrayLength());
            foreach (var tile in tiles.EnumerateArray())
            {
                Assert.Equal("adt", tile.GetProperty("signal").GetString());
                var delta = tile.GetProperty("nativeMaxDeltaYd");
                Assert.Equal(289, tile.GetProperty("outerHeights").GetArrayLength());
                if (tile.GetProperty("map").GetString() == "Extra") Assert.Equal(50 - height, delta.GetInt32());
                else Assert.Equal(JsonValueKind.Null, delta.ValueKind);
            }
            Assert.Equal(failed ? 1 : 0, meta.GetProperty("failures").GetArrayLength());
            if (brokenWithWdl) Assert.Contains("Extra_1_0.adt", meta.GetProperty("failures")[0].GetString());
            Assert.Equal(!failed, File.Exists(ledger));
            if (failed) return;
            var candidates = ApprovedClientAdtAdapter.ReadCandidateRows(ledger);
            Assert.Equal(2, candidates.Count);
            Assert.Equal((double)height, Assert.Single(candidates, row => row.DonorMap == "Extra").WdlDeltaYd);
            using var results = JsonDocument.Parse(File.ReadAllBytes(ledger));
            Assert.Equal(height == 0 ? 1 : 0, results.RootElement.GetProperty("ties").GetArrayLength());
            var winner = Assert.Single(ApprovedClientAdtAdapter.SelectRows(ledger));
            Assert.Equal(height == 0 ? "Extra" : "Hidden", winner.DonorMap);
            Assert.Equal((height == 0 ? 1 : 63) * 16, winner.WindowX);
            Assert.Throws<IOException>(Run);
            var inventoryRoot = Path.Combine(root, "inventory-only");
            ClientDonorCorpus.Build(root, "test", target, inventoryRoot, cache);
            Assert.True(File.Exists(Path.Combine(inventoryRoot, "inventory.json")));
            Assert.False(File.Exists(Path.Combine(inventoryRoot, "ledger.json")));
        }
        finally
        {
            Directory.Delete(root, true);
        }
    }
}
