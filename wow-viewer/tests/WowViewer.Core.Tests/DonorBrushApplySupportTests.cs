using System.Text.Json;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;
using WowViewer.Tool.Inspect;

namespace WowViewer.Core.Tests;

/// <summary>
/// T018/T019: <c>brush-apply</c> accept-file parsing, gate-failure exit path and report shape. The
/// transfer core is driven directly with a synthetic resolver so no client MPQ is required.
/// </summary>
public sealed class DonorBrushApplySupportTests
{
    [Fact]
    public void ParseAcceptFileReadsBrushesAndRows()
    {
        string work = DonorBrushTransferTests.NewWorkDirectory();
        try
        {
            string path = Path.Combine(work, "accept.json");
            File.WriteAllText(path, """{"acceptedBrushes":["a","b"],"acceptedRows":[3,7]}""");

            var selection = DonorBrushApplySupport.ParseAcceptFile(path);

            Assert.False(selection.AcceptAll);
            Assert.Equal(new[] { "a", "b" }, selection.AcceptedBrushes.OrderBy(x => x, StringComparer.Ordinal));
            Assert.Equal(new[] { 3, 7 }, selection.AcceptedRows.OrderBy(x => x));
        }
        finally
        {
            DonorBrushTransferTests.DeleteWorkDirectory(work);
        }
    }

    [Fact]
    public void AcceptAllAcceptsEveryRowWithAPayload()
    {
        var brushRow = Row("b1");
        var plainRow = Row(null);

        // --accept-all is proof-only and accepts every row that carries a donor payload, not just
        // brush members: the unique single-chunk matches are the bulk of the corpus.
        var all = new DonorBrushApplySupport.AcceptSelection(true, new HashSet<string>(), new HashSet<int>());
        Assert.True(DonorBrushApplySupport.IsAccepted(brushRow, 0, all));
        Assert.True(DonorBrushApplySupport.IsAccepted(plainRow, 1, all));

        var file = new DonorBrushApplySupport.AcceptSelection(
            false, new HashSet<string> { "b1" }, new HashSet<int> { 1 });
        Assert.True(DonorBrushApplySupport.IsAccepted(brushRow, 0, file));
        Assert.True(DonorBrushApplySupport.IsAccepted(plainRow, 1, file));
        Assert.False(DonorBrushApplySupport.IsAccepted(plainRow, 2, file));
    }

    [Fact]
    public void ExecuteWritesReportAndPassesGates()
    {
        string work = DonorBrushTransferTests.NewWorkDirectory();
        try
        {
            var (options, rows, tiles) = Setup(work);
            float[] mesh = Enumerable.Range(0, 145).Select(i => (float)i).ToArray();

            int exit = DonorBrushApplySupport.Execute(options, rows, AcceptAll(), tiles, _ => mesh);

            Assert.Equal(0, exit);
            using var report = JsonDocument.Parse(
                File.ReadAllBytes(Path.Combine(options.Out, "brush-apply-report.json")));
            var root = report.RootElement;
            Assert.True(root.GetProperty("ok").GetBoolean());
            Assert.Equal(1, root.GetProperty("tiles").GetInt32());
            Assert.Equal(1, root.GetProperty("matches").GetInt32());
            Assert.Equal(1, root.GetProperty("written").GetInt32());

            var gates = root.GetProperty("gates");
            Assert.True(gates.GetProperty("validate").GetProperty("ok").GetBoolean());
            Assert.Equal(0, gates.GetProperty("validate").GetProperty("failed").GetInt32());
            Assert.True(gates.GetProperty("mcvt").GetProperty("ok").GetBoolean());
            Assert.Equal(0, gates.GetProperty("mcvt").GetProperty("nonFinite").GetInt32());
            Assert.Equal(0, gates.GetProperty("mcvt").GetProperty("newInnerZero").GetInt32());
            Assert.True(gates.GetProperty("determinism").GetProperty("ok").GetBoolean());
            Assert.Equal(
                gates.GetProperty("determinism").GetProperty("files").GetInt32(),
                gates.GetProperty("determinism").GetProperty("identical").GetInt32());
        }
        finally
        {
            DonorBrushTransferTests.DeleteWorkDirectory(work);
        }
    }

    [Fact]
    public void ExecuteToleratesAFewWildChunksButReportsThem()
    {
        string work = DonorBrushTransferTests.NewWorkDirectory();
        try
        {
            var (options, rows, tiles) = Setup(work);
            // A 1,440 yd span inside one chunk is steep, not a spike tile. The gate fails only when
            // more than half a tile's chunks are wild (the ghost-spike signature), so a single steep
            // chunk must pass while still being counted.
            float[] bad = Enumerable.Range(0, 145).Select(i => (float)(i * 10)).ToArray();

            int exit = DonorBrushApplySupport.Execute(options, rows, AcceptAll(), tiles, _ => bad);

            using var report = JsonDocument.Parse(
                File.ReadAllBytes(Path.Combine(options.Out, "brush-apply-report.json")));
            var root = report.RootElement;
            int wildSpans = root.GetProperty("gates").GetProperty("mcvt").GetProperty("wildSpans").GetInt32();
            Assert.True(exit == 0, $"exit={exit}, wildSpans={wildSpans}");
            Assert.True(root.GetProperty("ok").GetBoolean());
            Assert.True(wildSpans > 0, $"wildSpans={wildSpans}");
        }
        finally
        {
            DonorBrushTransferTests.DeleteWorkDirectory(work);
        }
    }

    [Fact]
    public void ExecuteBlankMissingCreatesTerrainOnAbsentBase()
    {
        string work = DonorBrushTransferTests.NewWorkDirectory();
        try
        {
            string baseDir = Path.Combine(work, "base");
            Directory.CreateDirectory(baseDir);
            // No development_0_0.adt: the base is absent, so the tile has no terrain at all.
            var options = new DonorBrushApplySupport.Options(
                Path.Combine(work, "cell-matches-grouped.json"), baseDir, Path.Combine(work, "out"),
                Accept: null, AcceptAll: true, ZScale: false, Inventory: "unused",
                Tiles: null, BlankMissing: true, Provenance: null, BlankAll: false);
            var rows = new[] { Row("b1") };
            var tiles = new[] { DonorBrushTransferTests.BuildTile(0, 0) };
            float[] mesh = Enumerable.Range(0, 145).Select(i => (float)i).ToArray();

            int exit = DonorBrushApplySupport.Execute(options, rows, AcceptAll(), tiles, _ => mesh);

            Assert.Equal(0, exit);
            using var report = JsonDocument.Parse(
                File.ReadAllBytes(Path.Combine(options.Out, "brush-apply-report.json")));
            var root = report.RootElement;
            Assert.True(root.GetProperty("ok").GetBoolean());
            Assert.Equal(1, root.GetProperty("tiles").GetInt32());
            Assert.Equal(1, root.GetProperty("written").GetInt32());
            Assert.Equal(new[] { "0_0" },
                root.GetProperty("blankBaseTiles").EnumerateArray().Select(e => e.GetString()));
            var stats = root.GetProperty("tileStats")[0];
            Assert.Equal(1, stats.GetProperty("chunksWritten").GetInt32());
            Assert.True(stats.GetProperty("spanYd").GetSingle() > 0.01f);
            Assert.Equal(0f, stats.GetProperty("blankBaselineSpanYd").GetSingle());
        }
        finally
        {
            DonorBrushTransferTests.DeleteWorkDirectory(work);
        }
    }

    [Fact]
    public void ExecuteSkipsAbsentBaseWithoutBlankMissing()
    {
        string work = DonorBrushTransferTests.NewWorkDirectory();
        try
        {
            string baseDir = Path.Combine(work, "base");
            Directory.CreateDirectory(baseDir);
            File.WriteAllBytes(Path.Combine(baseDir, "development_0_0.adt"),
                DonorBrushTransferTests.BuildAdt(static (_, v) => v + 1f));
            // 1_0 has no base ADT and --blank-missing is not set: it must be skipped and reported.
            var options = new DonorBrushApplySupport.Options(
                Path.Combine(work, "cell-matches-grouped.json"), baseDir, Path.Combine(work, "out"),
                Accept: null, AcceptAll: true, ZScale: false, Inventory: "unused",
                Tiles: null, BlankMissing: false, Provenance: null, BlankAll: false);
            var rows = new[] { Row("b1"), RowAt("1_0", "b2") };
            var tiles = new[]
            {
                DonorBrushTransferTests.BuildTile(0, 0),
                DonorBrushTransferTests.BuildTile(1, 0),
            };
            float[] mesh = Enumerable.Range(0, 145).Select(i => (float)i).ToArray();

            int exit = DonorBrushApplySupport.Execute(options, rows, AcceptAll(), tiles, _ => mesh);

            Assert.Equal(0, exit);
            using var report = JsonDocument.Parse(
                File.ReadAllBytes(Path.Combine(options.Out, "brush-apply-report.json")));
            var root = report.RootElement;
            Assert.Equal(1, root.GetProperty("tiles").GetInt32());
            Assert.Equal(new[] { "1_0" },
                root.GetProperty("skippedBaseTiles").EnumerateArray().Select(e => e.GetString()));
            Assert.Equal(1, root.GetProperty("written").GetInt32());
        }
        finally
        {
            DonorBrushTransferTests.DeleteWorkDirectory(work);
        }
    }

    private static (DonorBrushApplySupport.Options Options,
        IReadOnlyList<DonorBrushApplySupport.LedgerRow> Rows,
        IReadOnlyList<WdlTileSummary> Tiles) Setup(string work)
    {
        string baseDir = Path.Combine(work, "base");
        Directory.CreateDirectory(baseDir);
        // Non-flat base so partially-edited neighbour chunks do not read as inner-zero.
        File.WriteAllBytes(Path.Combine(baseDir, "development_0_0.adt"),
            DonorBrushTransferTests.BuildAdt(static (_, v) => v + 1f));

        var options = new DonorBrushApplySupport.Options(
            Path.Combine(work, "cell-matches-grouped.json"), baseDir, Path.Combine(work, "out"),
            Accept: null, AcceptAll: true, ZScale: false, Inventory: "unused",
            Tiles: null, BlankMissing: false, Provenance: null, BlankAll: false);
        var rows = new[] { Row("b1") };
        var tiles = new[] { DonorBrushTransferTests.BuildTile(0, 0) };
        return (options, rows, tiles);
    }

    private static DonorBrushApplySupport.AcceptSelection AcceptAll() =>
        new(true, new HashSet<string>(), new HashSet<int>());

    private static DonorBrushApplySupport.LedgerRow Row(string? brushId) =>
        new("0_0", 0, 0, "Donor", "0_0", 0, 0, DonorDihedralTransform.Identity, 1f, 0f, "unique", brushId, null);

    private static DonorBrushApplySupport.LedgerRow RowAt(string target, string? brushId) =>
        new(target, 0, 0, "Donor", "0_0", 0, 0, DonorDihedralTransform.Identity, 1f, 0f, "unique", brushId, null);
}
