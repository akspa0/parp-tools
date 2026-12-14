using System.Text.Json;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;
using WowViewer.Tool.Inspect;

namespace WowViewer.Core.Tests;

/// <summary>
/// T022/T023: <c>brush-fill</c> absent-only selection, <c>corpus-fill</c> provenance labelling,
/// fail-closed absent-with-reason handling and reuse of the brush-apply gates. The transfer core is
/// driven with injected resolvers so no client MPQ or archive is required.
/// </summary>
public sealed class DonorBrushFillTests
{
    [Fact]
    public void SelectAbsentKeepsOnlyAbsentRows()
    {
        var rows = new[]
        {
            Row("unique"), Row("ambiguous"), Row("flat"), Row("absent"), Row("edge-conflict"), Row("ABSENT"),
        };

        var selected = DonorBrushFillSupport.SelectAbsent(rows);

        Assert.Equal(new[] { 3, 5 }, selected.Select(r => Array.IndexOf(rows, r)));
        Assert.All(selected, r => Assert.Equal("absent", r.Status, StringComparer.OrdinalIgnoreCase));
    }

    [Fact]
    public void ExecuteLabelsEveryFilledRowWithCorpusFill()
    {
        string work = DonorBrushTransferTests.NewWorkDirectory();
        try
        {
            var (options, rows, tiles) = Setup(work);
            float[] mesh = Enumerable.Range(0, 145).Select(i => (float)i).ToArray();

            int exit = DonorBrushFillSupport.Execute(
                options, rows, tiles, _ => Candidate(), _ => mesh);

            Assert.Equal(0, exit);
            string csv = File.ReadAllText(Path.Combine(options.Out, "fill-provenance.csv"));
            string[] lines = csv.Split('\n', StringSplitOptions.RemoveEmptyEntries);
            Assert.True(lines.Length >= 2, "provenance CSV must have a header and at least one row");
            Assert.Contains("provenance", lines[0]);
            foreach (string line in lines.Skip(1))
                Assert.Contains(",corpus-fill,", line);

            using var report = JsonDocument.Parse(
                File.ReadAllBytes(Path.Combine(options.Out, "brush-fill-report.json")));
            var root = report.RootElement;
            Assert.Equal("corpus-fill", root.GetProperty("provenanceLevel").GetString());
            Assert.Equal(1, root.GetProperty("absentRows").GetInt32());
            Assert.Equal(1, root.GetProperty("filled").GetInt32());
            Assert.Equal(1, root.GetProperty("written").GetInt32());
        }
        finally
        {
            DonorBrushTransferTests.DeleteWorkDirectory(work);
        }
    }

    [Fact]
    public void ExecuteReportsBrushApplyGates()
    {
        string work = DonorBrushTransferTests.NewWorkDirectory();
        try
        {
            var (options, rows, tiles) = Setup(work);
            float[] mesh = Enumerable.Range(0, 145).Select(i => (float)i).ToArray();

            int exit = DonorBrushFillSupport.Execute(
                options, rows, tiles, _ => Candidate(), _ => mesh);

            Assert.Equal(0, exit);
            using var report = JsonDocument.Parse(
                File.ReadAllBytes(Path.Combine(options.Out, "brush-fill-report.json")));
            var gates = report.RootElement.GetProperty("gates");
            Assert.True(gates.GetProperty("validate").GetProperty("ok").GetBoolean());
            Assert.Equal(0, gates.GetProperty("validate").GetProperty("failed").GetInt32());
            Assert.True(gates.GetProperty("mcvt").GetProperty("ok").GetBoolean());
            Assert.Equal(0, gates.GetProperty("mcvt").GetProperty("nonFinite").GetInt32());
            Assert.Equal(0, gates.GetProperty("mcvt").GetProperty("newInnerZero").GetInt32());
            Assert.True(gates.GetProperty("determinism").GetProperty("ok").GetBoolean());
            Assert.Equal(
                gates.GetProperty("determinism").GetProperty("files").GetInt32(),
                gates.GetProperty("determinism").GetProperty("identical").GetInt32());
            Assert.True(report.RootElement.GetProperty("ok").GetBoolean());
        }
        finally
        {
            DonorBrushTransferTests.DeleteWorkDirectory(work);
        }
    }

    [Fact]
    public void ExecuteLeavesNonAbsentRowsUnfilled()
    {
        string work = DonorBrushTransferTests.NewWorkDirectory();
        try
        {
            var (options, _, tiles) = Setup(work);
            var rows = new[] { Row("unique"), Row("flat"), Row("absent") };
            float[] mesh = Enumerable.Range(0, 145).Select(i => (float)i).ToArray();
            int calls = 0;

            int exit = DonorBrushFillSupport.Execute(options, rows, tiles, _ =>
            {
                calls++;
                return Candidate();
            }, _ => mesh);

            Assert.Equal(0, exit);
            Assert.Equal(1, calls);
            using var report = JsonDocument.Parse(
                File.ReadAllBytes(Path.Combine(options.Out, "brush-fill-report.json")));
            Assert.Equal(3, report.RootElement.GetProperty("rows").GetInt32());
            Assert.Equal(1, report.RootElement.GetProperty("absentRows").GetInt32());
            Assert.Equal(1, report.RootElement.GetProperty("filled").GetInt32());
        }
        finally
        {
            DonorBrushTransferTests.DeleteWorkDirectory(work);
        }
    }

    [Fact]
    public void AssertNoAbsentReasonFailsClosedOnUnpublishedRevision()
    {
        string work = DonorBrushTransferTests.NewWorkDirectory();
        try
        {
            string revision = Path.Combine(work, "archive", "revisions", "rev1");
            Directory.CreateDirectory(revision);
            File.WriteAllText(Path.Combine(revision, "COMPLETE.json"), """{"state":"staging"}""");

            var ex = Assert.Throws<InvalidDataException>(
                () => DonorBrushFillSupport.AssertNoAbsentReason(Path.Combine(work, "archive"), "rev1"));
            Assert.Contains("not complete", ex.Message);
        }
        finally
        {
            DonorBrushTransferTests.DeleteWorkDirectory(work);
        }
    }

    [Fact]
    public void AssertNoAbsentReasonAcceptsACompleteRevisionWithSparseAbsentChunks()
    {
        string work = DonorBrushTransferTests.NewWorkDirectory();
        try
        {
            string revision = Path.Combine(work, "archive", "revisions", "rev1");
            Directory.CreateDirectory(revision);
            // A few denormal chunks must not block the other usable cells; the
            // per-cell resolvers fail closed when a specific donor chunk is absent.
            File.WriteAllText(Path.Combine(revision, "COMPLETE.json"),
                """{"state":"complete","unavailable_signals":[{"kind":"mcvt","reason":"plausibility.denormal"}]}""");

            DonorBrushFillSupport.AssertNoAbsentReason(Path.Combine(work, "archive"), "rev1");
        }
        finally
        {
            DonorBrushTransferTests.DeleteWorkDirectory(work);
        }
    }

    [Fact]
    public void ResolveFromIndexFindsTheBestWdlShapeFit()
    {
        var donor = new WdlTileSummary(0, 0,
            new short[WdlTileSummary.OuterHeightCount],
            new short[WdlTileSummary.InnerHeightCount], 0, 0);
        donor.OuterHeights[0] = 10;
        donor.OuterHeights[1] = 20;
        donor.OuterHeights[17] = 30;
        donor.OuterHeights[18] = 40;
        donor.InnerHeights[0] = 25;

        var index = new WdlCellMatcher();
        index.Add("Kalimdor", donor);
        var row = new DonorBrushFillSupport.FillRow("0_0", 0, 0,
            [10, 20, 30, 40, 25], "absent");

        var candidate = DonorBrushFillSupport.ResolveFromIndex(index, row, 8f);

        Assert.NotNull(candidate);
        Assert.Equal("Kalimdor", candidate.Map);
        Assert.Equal(0, candidate.X);
        Assert.Equal(0, candidate.Y);
        Assert.Equal(DonorDihedralTransform.Identity, candidate.Transform);
    }

    private static (DonorBrushFillSupport.Options Options,
        IReadOnlyList<DonorBrushFillSupport.FillRow> Rows,
        IReadOnlyList<WdlTileSummary> Tiles) Setup(string work)
    {
        string baseDir = Path.Combine(work, "base");
        Directory.CreateDirectory(baseDir);
        File.WriteAllBytes(Path.Combine(baseDir, "development_0_0.adt"),
            DonorBrushTransferTests.BuildAdt(static (_, v) => v + 1f));

        var options = new DonorBrushFillSupport.Options(
            Path.Combine(work, "cell-matches.json"), baseDir, Path.Combine(work, "out"),
            FromDatastore: null, RevId: null, Map: "Kalimdor", FileFallback: null,
            Tiles: null, Provenance: null, MaxMaeYd: 8f);
        return (options, [Row("absent")], [DonorBrushTransferTests.BuildTile(0, 0)]);
    }

    private static DonorBrushFillSupport.FillRow Row(string status) =>
        new("0_0", 0, 0, [10, 20, 30, 40, 25], status);

    private static CellCandidate Candidate() =>
        new("Kalimdor", 0, 0, DonorDihedralTransform.Identity, 0f, 1f, 0f);
}
