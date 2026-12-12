using System.Text.Json;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;
using WowViewer.Tool.Inspect;

namespace WowViewer.Core.Tests;

public sealed class DonorBrushMatchSupportTests
{
    [Fact]
    public void SweepEmitsDeterministicLedgerAndHistogram()
    {
        string root = Path.Combine(AppContext.BaseDirectory, $"brush-match-{Guid.NewGuid():N}");
        try
        {
            var (targets, matcher) = Fixture(root);
            var first = DonorBrushMatchSupport.Sweep(
                targets, matcher, BrushSectionGranularity.Cell, 0.25f, null, null);
            var second = DonorBrushMatchSupport.Sweep(
                targets, matcher, BrushSectionGranularity.Cell, 0.25f, null, null);

            Assert.Equal(DonorBrushMatchSupport.SerializeLedger(first),
                DonorBrushMatchSupport.SerializeLedger(second));
            Assert.Equal(DonorBrushMatchSupport.SerializeHistogram(first),
                DonorBrushMatchSupport.SerializeHistogram(second));

            var s = first.Summary;
            Assert.Equal(4, s.Targets);
            Assert.Equal(1024, first.Rows.Count); // 4 tiles x 16x16 cells
            // The sparse donor cells have D4-symmetric neighbours, so some cells are legitimately
            // ambiguous; the counts below are the deterministic classification of this fixture.
            Assert.Equal(5, s.Unique);
            Assert.Equal(2, s.Absent);
            Assert.Equal(5, s.Ambiguous);
            Assert.Equal(1012, s.Flat);
            Assert.Equal(5, s.UniqueExactBaseline);
            Assert.Equal(0, s.Conflicts);
            Assert.Equal(1024, s.Unique + s.Absent + s.Ambiguous + s.Flat);

            Assert.Equal(3, first.Histogram["identity"]);
            Assert.Equal(2, first.Histogram["flipx"]);
            Assert.Equal(0, first.Histogram["rot90"]);
            Assert.Equal(5, first.Histogram.Values.Sum());

            var keys = first.Rows.Select(r => (r.Target, r.ChunkY, r.ChunkX)).ToArray();
            Assert.Equal(keys.OrderBy(k => k.Target, StringComparer.Ordinal)
                .ThenBy(k => k.ChunkY).ThenBy(k => k.ChunkX), keys);
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, true);
        }
    }

    [Fact]
    public void TransformFilterAndCandidateCapRestrictTheLedger()
    {
        string root = Path.Combine(AppContext.BaseDirectory, $"brush-match-filter-{Guid.NewGuid():N}");
        try
        {
            var (targets, matcher) = Fixture(root);
            var result = DonorBrushMatchSupport.Sweep(
                targets, matcher, BrushSectionGranularity.Cell, 0.25f,
                DonorDihedralTransform.FlipX, 1);

            Assert.True(result.Summary.Unique >= 1);
            Assert.Equal(result.Summary.Unique, result.Histogram["flipx"]);
            Assert.Equal(0, result.Histogram["identity"]);
            Assert.All(result.Rows.Where(r => r.Status == "unique"), r => Assert.Equal("flipx", r.Transform));
            Assert.Equal(1024, result.Rows.Count);
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, true);
        }
    }

    [Fact]
    public void TileFilterKeepsOnlyNamedTiles()
    {
        string root = Path.Combine(AppContext.BaseDirectory, $"brush-match-tiles-{Guid.NewGuid():N}");
        try
        {
            var (targets, _) = Fixture(root);
            var filtered = DonorBrushMatchSupport.FilterTargets(targets, [(1, 0), (3, 0)], out string? error);

            Assert.Null(error);
            Assert.Equal(2, filtered.Count);
            Assert.Contains(filtered, t => t.TileX == 1 && t.TileY == 0);
            Assert.Contains(filtered, t => t.TileX == 3 && t.TileY == 0);
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, true);
        }
    }

    [Fact]
    public void TileFilterRejectsUnknownTile()
    {
        string root = Path.Combine(AppContext.BaseDirectory, $"brush-match-tiles-unknown-{Guid.NewGuid():N}");
        try
        {
            var (targets, _) = Fixture(root);
            var filtered = DonorBrushMatchSupport.FilterTargets(targets, [(9, 9)], out string? error);

            Assert.NotNull(error);
            Assert.Empty(filtered);
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, true);
        }
    }

    [Fact]
    public void TryParseTilesParsesAndRejectsMalformed()
    {
        Assert.True(DonorBrushMatchSupport.TryParseTiles("1_0, 3_0", out var tiles, out _));
        Assert.Equal(2, tiles.Count);
        Assert.Equal((1, 0), tiles[0]);
        Assert.Equal((3, 0), tiles[1]);

        Assert.False(DonorBrushMatchSupport.TryParseTiles("abc", out _, out string? malformed));
        Assert.NotNull(malformed);
        Assert.False(DonorBrushMatchSupport.TryParseTiles("64_0", out _, out _));
    }

    [Fact]
    public void EmitCandidatesPopulatesRowsOnlyWhenRequested()
    {
        string root = Path.Combine(AppContext.BaseDirectory, $"brush-match-candidates-{Guid.NewGuid():N}");
        try
        {
            var (targets, matcher) = Fixture(root);

            var withCandidates = DonorBrushMatchSupport.Sweep(
                targets, matcher, BrushSectionGranularity.Cell, 0.25f, null, null, emitCandidates: 2);
            var ambiguous = withCandidates.Rows.Where(r => r.Status == "ambiguous").ToArray();
            Assert.NotEmpty(ambiguous);
            Assert.All(ambiguous, r => Assert.NotNull(r.Candidates));
            Assert.All(ambiguous, r => Assert.InRange(r.Candidates!.Count, 1, 2));

            var without = DonorBrushMatchSupport.Sweep(
                targets, matcher, BrushSectionGranularity.Cell, 0.25f, null, null);
            Assert.All(without.Rows, r => Assert.Null(r.Candidates));

            using var doc = JsonDocument.Parse(DonorBrushMatchSupport.SerializeLedger(withCandidates));
            bool anyCandidates = doc.RootElement.GetProperty("rows").EnumerateArray()
                .Any(r => r.TryGetProperty("candidates", out var c) && c.ValueKind == JsonValueKind.Array);
            Assert.True(anyCandidates);
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, true);
        }
    }

    private static (IReadOnlyList<WdlTileSummary> Targets, WdlCellMatcher Matcher) Fixture(string root)
    {
        string original = Path.Combine(root, "original_development");
        string wdlPath = Path.Combine(original, "World", "Maps", "development", "development.wdl");
        Directory.CreateDirectory(Path.GetDirectoryName(wdlPath)!);

        var donor = SingleCellTile(3, 5, 10, 20, 30, 40, 25);
        var tiles = new[]
        {
            SingleCellTile(0, 0, 10, 20, 30, 40, 25),     // identity copy
            SingleCellTile(1, 0, 20, 10, 40, 30, 25),     // flipx copy
            SingleCellTile(2, 0, 20, 20, 20, 20, 20),     // flat
            SingleCellTile(3, 0, 1, 20, 30, 40, 25),      // no shape match at cell (0,0)
        };
        WdlWriter.Write(wdlPath, tiles.Select(t =>
            new WdlHeightTile(t.TileX, t.TileY, t.OuterHeights, t.InnerHeights)).ToArray());

        // Tiny synthetic inventory pair. The sweep core consumes already-loaded summaries, so no
        // client MPQ is needed here; the inventory file still fixes the on-disk contract shape.
        var inventory = new
        {
            metadata = new
            {
                build = "1.0.0", root = "unused", fingerprint = "unused",
                failures = Array.Empty<string>(), found = 1, indexed = 1, derived = 1,
            },
            tiles = new[]
            {
                new
                {
                    map = "Donor", x = 3, y = 5,
                    virtualPath = @"World\Maps\Donor\Donor_3_5.adt",
                    sha256 = "0", signal = "adt", outerHeights = donor.OuterHeights,
                },
            },
        };
        File.WriteAllText(Path.Combine(root, "inventory.json"), JsonSerializer.Serialize(inventory));

        var targets = WdlSummaryReader.Read(wdlPath).Tiles;
        var matcher = new WdlCellMatcher();
        matcher.Add("Donor", donor);
        return (targets, matcher);
    }

    // All vertices start at a flat base of 20; only cell (0,0)'s five anchors are overridden.
    // This keeps the rest of each tile flat so the expected status counts stay unambiguous.
    private static WdlTileSummary SingleCellTile(int tx, int ty, int nw, int ne, int sw, int se, int center)
    {
        var outer = Enumerable.Repeat((short)20, 289).ToArray();
        var inner = Enumerable.Repeat((short)20, 256).ToArray();
        outer[0] = (short)nw;
        outer[1] = (short)ne;
        outer[17] = (short)sw;
        outer[18] = (short)se;
        inner[0] = (short)center;
        return new WdlTileSummary(tx, ty, outer, inner, outer.Min(), outer.Max());
    }
}
