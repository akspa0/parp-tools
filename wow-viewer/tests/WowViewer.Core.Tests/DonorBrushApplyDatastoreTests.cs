using System.Buffers.Binary;
using System.Text.Json;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;
using WowViewer.Tool.Inspect;

namespace WowViewer.Core.Tests;

/// <summary>
/// T028: <c>brush-apply --from-datastore</c> argument parsing, shared archive mesh resolution and
/// per-cell fail-closed skipping. Fixtures reuse <see cref="DonorArchiveReaderTests.WriteArray"/>;
/// no client MPQ or real archive is required.
/// </summary>
public sealed class DonorBrushApplyDatastoreTests
{
    private const string DefaultInventory = "wow-viewer/output/donor-corpus-301-8303-adt/inventory.json";

    private static string[] Common() =>
        ["--ledger", "l.json", "--base", "b", "--out", "o", "--accept-all"];

    [Fact]
    public void TryParseArgsAcceptsDatastoreAndKeepsMpqPathUnchanged()
    {
        Assert.True(DonorBrushApplySupport.TryParseArgs(Common(), out var mpq, out string? mpqError));
        Assert.Null(mpqError);
        Assert.Null(mpq!.FromDatastore);
        Assert.Null(mpq.RevId);
        Assert.Equal(DefaultInventory, mpq.Inventory);

        string[] args = [.. Common(), "--from-datastore", "archive", "--rev-id", "rev1"];
        Assert.True(DonorBrushApplySupport.TryParseArgs(args, out var options, out string? error));
        Assert.Null(error);
        Assert.Equal("archive", options!.FromDatastore);
        Assert.Equal("rev1", options.RevId);
        Assert.Equal(DefaultInventory, options.Inventory);
    }

    [Fact]
    public void TryParseArgsRejectsDatastoreWithInventory()
    {
        string[] args =
        [
            .. Common(), "--from-datastore", "archive", "--rev-id", "rev1", "--inventory", "inv.json",
        ];
        Assert.False(DonorBrushApplySupport.TryParseArgs(args, out _, out string? error));
        Assert.Contains("mutually exclusive", error);
    }

    [Fact]
    public void TryParseArgsRequiresRevIdWithDatastore()
    {
        Assert.False(DonorBrushApplySupport.TryParseArgs(
            [.. Common(), "--from-datastore", "archive"], out _, out string? error));
        Assert.Contains("--rev-id is required", error);

        Assert.False(DonorBrushApplySupport.TryParseArgs(
            [.. Common(), "--rev-id", "rev1"], out _, out string? orphanError));
        Assert.Contains("--rev-id requires --from-datastore", orphanError);
    }

    [Fact]
    public void TryResolveArchiveMeshReadsTheCandidatesRealDonorMap()
    {
        string work = DonorBrushTransferTests.NewWorkDirectory();
        try
        {
            WriteArchive(work, "Northrend", mcvt: true, baseHeight: true);
            var candidate = new CellCandidate("Northrend", 0, 0, DonorDihedralTransform.Identity, 0f, 1f, 0f);

            var (mesh, reason) = DonorBrushFillSupport.TryResolveArchiveMesh(work, "rev", candidate);

            Assert.Null(reason);
            Assert.NotNull(mesh);
            Assert.Equal(145, mesh!.Length);
            Assert.Equal(1000f, mesh[0], 4);
            Assert.Equal(1144f, mesh[144], 4);
        }
        finally
        {
            DonorBrushTransferTests.DeleteWorkDirectory(work);
        }
    }

    [Fact]
    public void TryResolveArchiveMeshAppliesTransformAndZMap()
    {
        string work = DonorBrushTransferTests.NewWorkDirectory();
        try
        {
            WriteArchive(work, "Azeroth", mcvt: true, baseHeight: true);
            var transform = Enum.GetValues<DonorDihedralTransform>()
                .First(v => v != DonorDihedralTransform.Identity);
            var candidate = new CellCandidate("Azeroth", 0, 0, transform, 0f, 2f, 5f);
            var absolute = Enumerable.Range(0, 145).Select(i => 1000f + i).ToArray();
            var expected = OriginalDonorReview.ApplyScale(
                OriginalDonorReview.Transform(absolute, transform), 2f, 5f);

            var (mesh, reason) = DonorBrushFillSupport.TryResolveArchiveMesh(work, "rev", candidate);

            Assert.Null(reason);
            Assert.NotNull(mesh);
            Assert.Equal(expected.Length, mesh!.Length);
            for (int i = 0; i < expected.Length; i++)
                Assert.Equal(expected[i], mesh[i], 4);
        }
        finally
        {
            DonorBrushTransferTests.DeleteWorkDirectory(work);
        }
    }

    [Fact]
    public void TryResolveArchiveMeshFailsClosedWithNamedReasons()
    {
        string work = DonorBrushTransferTests.NewWorkDirectory();
        try
        {
            WriteArchive(work, "Kalimdor", mcvt: false, baseHeight: true);
            var candidate = new CellCandidate("Kalimdor", 0, 0, DonorDihedralTransform.Identity, 0f, 1f, 0f);
            var (missingMcvt, mcvtReason) = DonorBrushFillSupport.TryResolveArchiveMesh(work, "rev", candidate);
            Assert.Null(missingMcvt);
            Assert.StartsWith("missing-mcvt:", mcvtReason);

            WriteArchive(work, "Kalimdor", mcvt: true, baseHeight: false);
            var (missingBase, baseReason) = DonorBrushFillSupport.TryResolveArchiveMesh(work, "rev", candidate);
            Assert.Null(missingBase);
            Assert.StartsWith("missing-base_height:", baseReason);
        }
        finally
        {
            DonorBrushTransferTests.DeleteWorkDirectory(work);
        }
    }

    [Fact]
    public void DatastoreMeshResolverCachesByCandidateAndNamesFailures()
    {
        string work = DonorBrushTransferTests.NewWorkDirectory();
        try
        {
            WriteArchive(work, "Northrend", mcvt: true, baseHeight: true);
            var resolver = new DonorBrushApplySupport.DatastoreMeshResolver(work, "rev");
            var good = new CellCandidate("Northrend", 0, 0, DonorDihedralTransform.Identity, 0f, 1f, 0f);
            var bad = new CellCandidate("Missing", 0, 0, DonorDihedralTransform.Identity, 0f, 1f, 0f);

            Assert.Null(resolver.Validate(good));
            Assert.Null(resolver.Validate(good));
            float[] first = resolver.Resolve(good);
            float[] second = resolver.Resolve(good);
            Assert.Same(first, second);

            string? reason = resolver.Validate(bad);
            Assert.StartsWith("missing-mcvt:", reason);
            var ex = Assert.Throws<InvalidDataException>(() => resolver.Resolve(bad));
            Assert.Contains(reason!, ex.Message);
        }
        finally
        {
            DonorBrushTransferTests.DeleteWorkDirectory(work);
        }
    }

    [Fact]
    public void ExecuteSkipsUnresolvableCellsAndRecordsNamedReasons()
    {
        string work = DonorBrushTransferTests.NewWorkDirectory();
        try
        {
            string baseDir = Path.Combine(work, "base");
            Directory.CreateDirectory(baseDir);
            File.WriteAllBytes(Path.Combine(baseDir, "development_0_0.adt"),
                DonorBrushTransferTests.BuildAdt(static (_, v) => v + 1f));
            var options = new DonorBrushApplySupport.Options(
                Path.Combine(work, "cell-matches-grouped.json"), baseDir, Path.Combine(work, "out"),
                Accept: null, AcceptAll: true, ZScale: false, Inventory: "unused",
                Tiles: null, BlankMissing: false, Provenance: null, BlankAll: false,
                FromDatastore: work, RevId: "rev");
            var rows = new[]
            {
                new DonorBrushApplySupport.LedgerRow(
                    "0_0", 0, 0, "Northrend", "0_0", 0, 0, DonorDihedralTransform.Identity,
                    1f, 0f, "unique", null, null),
                new DonorBrushApplySupport.LedgerRow(
                    "0_0", 1, 0, "Missing", "0_0", 0, 0, DonorDihedralTransform.Identity,
                    1f, 0f, "unique", null, null),
            };
            float[] mesh = Enumerable.Range(0, 145).Select(i => (float)i).ToArray();
            var selection = new DonorBrushApplySupport.AcceptSelection(
                true, new HashSet<string>(), new HashSet<int>());

            int exit = DonorBrushApplySupport.Execute(
                options, rows, selection, [DonorBrushTransferTests.BuildTile(0, 0)], _ => mesh,
                c => c.Map == "Missing" ? "missing-mcvt: Missing_0_0 chunk 0" : null);

            Assert.Equal(0, exit);
            using var report = JsonDocument.Parse(
                File.ReadAllBytes(Path.Combine(options.Out, "brush-apply-report.json")));
            var root = report.RootElement;
            Assert.Equal("datastore", root.GetProperty("source").GetString());
            Assert.Equal(work, root.GetProperty("archive").GetString());
            Assert.Equal(2, root.GetProperty("matches").GetInt32());
            Assert.Equal(1, root.GetProperty("resolutionSkipped").GetInt32());
            Assert.Equal(1, root.GetProperty("written").GetInt32());
            var skip = Assert.Single(root.GetProperty("resolutionSkips").EnumerateArray());
            Assert.Equal("missing-mcvt: Missing_0_0 chunk 0", skip.GetProperty("reason").GetString());
            Assert.Equal("Missing", skip.GetProperty("donorMap").GetString());
        }
        finally
        {
            DonorBrushTransferTests.DeleteWorkDirectory(work);
        }
    }

    [Fact]
    public void ApplyWritesWdlDerivedFromEditedTerrain()
    {
        string work = DonorBrushTransferTests.NewWorkDirectory();
        try
        {
            string baseDir = Path.Combine(work, "base");
            string outDir = Path.Combine(work, "out");
            Directory.CreateDirectory(baseDir);
            File.WriteAllBytes(Path.Combine(baseDir, "development_0_0.adt"),
                DonorBrushTransferTests.BuildAdt(static (_, v) => v + 1f));
            var match = new BrushTransferMatch(
                0, 0, new CellCandidate("Northrend", 0, 0, DonorDihedralTransform.Identity, 0f, 1f, 0f));
            float[] mesh = Enumerable.Range(0, 145).Select(i => (float)i * 4f).ToArray();

            DonorBrushTransfer.Apply(baseDir, [DonorBrushTransferTests.BuildTile(0, 0)],
                [match], _ => mesh, outDir);

            var summary = WdlSummaryReader.Read(Path.Combine(outDir, "development.wdl"));
            Assert.True(summary.TryGetTile(0, 0, out var tile) && tile is not null);
            Assert.Contains(tile!.OuterHeights, h => h != 0);
            Assert.Contains(tile.InnerHeights, h => h != 0);
        }
        finally
        {
            DonorBrushTransferTests.DeleteWorkDirectory(work);
        }
    }

    private static void WriteArchive(string work, string map, bool mcvt, bool baseHeight)
    {
        string signals = Path.Combine(work, "revisions", "rev", "signals", map);
        foreach (string kind in new[] { "mcvt", "base_height" })
        {
            string stale = Path.Combine(signals, kind);
            if (Directory.Exists(stale)) Directory.Delete(stale, recursive: true);
        }
        if (mcvt)
            WriteSignal(work, map, "mcvt", [64, 64, 256, 145], [1, 1, 256, 145],
                256 * 145, static i => i % 145);
        if (baseHeight)
            WriteSignal(work, map, "base_height", [64, 64, 256, 1], [1, 1, 256, 1],
                256, static i => 1000f + i);
    }

    private static void WriteSignal(
        string work, string map, string kind, long[] shape, int[] chunkShape,
        int count, Func<int, float> valueAt)
    {
        string signals = Path.Combine(work, "revisions", "rev", "signals", map);
        string path = DonorArchiveReaderTests.WriteArray(signals, shape, chunkShape, "float32");
        string target = Path.Combine(signals, kind);
        if (Directory.Exists(target)) Directory.Delete(target, recursive: true);
        Directory.Move(path, target);

        string chunkPath = Path.Combine(target, "c", "0", "0", "0", "0");
        Directory.CreateDirectory(Path.GetDirectoryName(chunkPath)!);
        var bytes = new byte[count * 4];
        for (int i = 0; i < count; i++)
            BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(i * 4, 4), valueAt(i));
        File.WriteAllBytes(chunkPath, bytes);
    }
}
