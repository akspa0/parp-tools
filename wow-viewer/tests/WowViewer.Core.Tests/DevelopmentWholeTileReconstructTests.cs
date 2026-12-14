using System.Buffers.Binary;
using System.Text.Json;
using WowViewer.Tool.Inspect;

/// <summary>
/// Spec 316 corrected reconstruction: pure contract tests. No real archive, client or ADT is
/// read; the synthetic archive fixture lives under the test output dir.
/// </summary>
public sealed class DevelopmentWholeTileReconstructTests
{
    private static string[] Args() =>
    [
        "--archive", "archive", "--dev-wdl", "development.wdl", "--base", "base", "--out", "out",
    ];

    [Fact]
    public void ParseArguments_Uses301Defaults()
    {
        (DevelopmentWholeTileReconstructSupport.Options? options, string? error) =
            DevelopmentWholeTileReconstructSupport.ParseArguments(
            [.. Args(), "--tiles", "1_2,3_4", "--provenance", "out/ledger.csv", "--max-mae", "2.5"]);

        Assert.Null(error);
        Assert.NotNull(options);
        Assert.Equal(["01M9QRGXMW9T126DWCSXC910ZB", "01M9RAY7X5AE9RRR8CTEP8HMWA"], options.Revs);
        Assert.Equal([(1, 2), (3, 4)], options.Tiles);
        Assert.Equal("out/ledger.csv", options.Provenance);
        Assert.Equal(2.5f, options.MaxMae);
        Assert.True(options.PreserveBase);
        Assert.True(options.ZFit);
        Assert.True(options.BakeMccv);
    }

    [Fact]
    public void ParseArguments_HonoursOptOuts()
    {
        (DevelopmentWholeTileReconstructSupport.Options? options, string? error) =
            DevelopmentWholeTileReconstructSupport.ParseArguments(
            [.. Args(), "--no-preserve-base", "--no-z-fit", "--no-bake-mccv", "--revs", "revA,revB"]);

        Assert.Null(error);
        Assert.NotNull(options);
        Assert.False(options.PreserveBase);
        Assert.False(options.ZFit);
        Assert.False(options.BakeMccv);
        Assert.Equal(["revA", "revB"], options.Revs);
        Assert.Null(options.Tiles);
        Assert.Equal(Path.Combine("out", "provenance.csv"), options.Provenance);
    }

    [Fact]
    public void ParseArguments_RejectsBadTilesAndNegativeMae()
    {
        (_, string? badTiles) = DevelopmentWholeTileReconstructSupport.ParseArguments(
            [.. Args(), "--tiles", "1_2,bad"]);
        Assert.Equal("development-whole-tile-reconstruct: --tiles entries must be x_y", badTiles);

        (_, string? badMae) = DevelopmentWholeTileReconstructSupport.ParseArguments(
            [.. Args(), "--max-mae", "-1"]);
        Assert.Equal("development-whole-tile-reconstruct: --max-mae must be a non-negative number", badMae);
    }

    [Fact]
    public void CenteredMae_IsZeroForSameShapeDifferentOffset()
    {
        float[] outer = Enumerable.Range(0, 289).Select(i => (float)(i % 17) + 100f).ToArray();
        float[] inner = Enumerable.Range(0, 256).Select(i => (float)(i % 16) + 100f).ToArray();
        float[] shiftedOuter = outer.Select(v => v - 37f).ToArray();
        float[] shiftedInner = inner.Select(v => v - 37f).ToArray();

        float[] a = DevelopmentWholeTileReconstructSupport.Center(outer, inner, out float meanA);
        float[] b = DevelopmentWholeTileReconstructSupport.Center(shiftedOuter, shiftedInner, out float meanB);

        Assert.Equal(37f, meanA - meanB, 4);
        Assert.Equal(0f, DevelopmentWholeTileReconstructSupport.CenteredMae(a, b), 5);
    }

    [Fact]
    public void CenteredMae_IsPositiveForDifferentShape()
    {
        float[] outer = Enumerable.Repeat(0f, 289).ToArray();
        float[] inner = Enumerable.Repeat(0f, 256).ToArray();
        float[] other = Enumerable.Range(0, 289).Select(i => (float)(i % 17)).ToArray();

        float[] a = DevelopmentWholeTileReconstructSupport.Center(outer, inner, out _);
        float[] b = DevelopmentWholeTileReconstructSupport.Center(other, inner, out _);

        Assert.True(DevelopmentWholeTileReconstructSupport.CenteredMae(a, b) > 0f);
    }

    [Fact]
    public void IsFlat_DetectsConstantAndNonFlatFields()
    {
        float[] flat = new float[545];
        float[] shaped = DevelopmentWholeTileReconstructSupport.Center(
            Enumerable.Range(0, 289).Select(i => (float)(i % 17)).ToArray(),
            Enumerable.Repeat(0f, 256).ToArray(), out _);

        Assert.True(DevelopmentWholeTileReconstructSupport.IsFlat(flat));
        Assert.False(DevelopmentWholeTileReconstructSupport.IsFlat(shaped));
    }

    [Fact]
    public void BuildDonorIndex_EnumeratesOnlyTilesWithWdlSignals()
    {
        string root = Path.Combine(AppContext.BaseDirectory, "wtile-fixtures", Guid.NewGuid().ToString("N"));
        try
        {
            WriteSignal(root, "revA", "Kalimdor", "wdl_outer_17", 17, 3, 5, 10f, ramp: true);
            WriteSignal(root, "revA", "Kalimdor", "wdl_inner_16", 16, 3, 5, 10f, ramp: true);
            WriteSignal(root, "revB", "Azeroth", "wdl_outer_17", 17, 1, 1, 0f, ramp: false); // flat → skipped
            WriteSignal(root, "revB", "Azeroth", "wdl_inner_16", 16, 1, 1, 0f, ramp: false);

            List<DevelopmentWholeTileReconstructSupport.DonorTile> donors =
                DevelopmentWholeTileReconstructSupport.BuildDonorIndex(root, ["revA", "revB"], out int flatSkipped);

            Assert.Single(donors);
            Assert.Equal("revA", donors[0].RevId);
            Assert.Equal("Kalimdor", donors[0].Map);
            Assert.Equal(3, donors[0].X);
            Assert.Equal(5, donors[0].Y);
            Assert.Equal(545, donors[0].Centered.Length);
            Assert.Equal(1, flatSkipped);
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void BuildSummary_ReportsPreservedAndReconstructedCounts()
    {
        var donor = new DevelopmentWholeTileReconstructSupport.DonorTile(
            "rev", "0_5_3_3368", "Azeroth", 1, 2, new float[545], 0f);
        var rows = new[]
        {
            new DevelopmentWholeTileReconstructSupport.MatchRow(1, 2, "preserved", "development-base (LK)",
                null, 0f, 0f, true, true, 100, false, false, false, 50f, null),
            new DevelopmentWholeTileReconstructSupport.MatchRow(2, 2, "reconstructed", "0_5_3_3368",
                donor, 1.5f, -12f, true, true, 200, true, true, true, 0f, null),
        };
        var options = new DevelopmentWholeTileReconstructSupport.Options(
            "archive", ["rev"], "dev.wdl", "base", "out", null, "out/provenance.csv",
            null, "minimaps", true, true, true);

        JsonElement summary = JsonSerializer.SerializeToElement(
            DevelopmentWholeTileReconstructSupport.BuildSummary(options, rows, 0, 10));

        Assert.Equal(2, summary.GetProperty("tiles_attempted").GetInt32());
        Assert.Equal(1, summary.GetProperty("preserved").GetInt32());
        Assert.Equal(1, summary.GetProperty("reconstructed").GetInt32());
        Assert.Equal(0, summary.GetProperty("failed").GetInt32());
        Assert.Equal(1, summary.GetProperty("mccv_baked").GetInt32());
        Assert.Equal(1, summary.GetProperty("mcal_converted").GetInt32());
    }

    private static void WriteSignal(
        string root, string rev, string map, string kind, int dim, int x, int y, float value, bool ramp)
    {
        string path = Path.Combine(root, "revisions", rev, "signals", map, kind);
        Directory.CreateDirectory(path);
        var metadata = new
        {
            zarr_format = 3,
            node_type = "array",
            shape = new long[] { 64, 64, dim, dim },
            chunk_grid = new { name = "regular", configuration = new { chunk_shape = new[] { 1, 1, dim, dim } } },
            data_type = "float32",
            chunk_key_encoding = new { name = "default", configuration = new { separator = "/" } },
            codecs = new object[] { new { name = "bytes", configuration = new { endian = "little" } } },
        };
        File.WriteAllText(Path.Combine(path, "zarr.json"), JsonSerializer.Serialize(metadata));
        string chunk = Path.Combine(path, "c", y.ToString(), x.ToString(), "0", "0");
        Directory.CreateDirectory(Path.GetDirectoryName(chunk)!);
        int count = dim * dim;
        var bytes = new byte[count * 4];
        for (int i = 0; i < count; i++)
            BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(i * 4, 4), ramp ? value + i : value);
        File.WriteAllBytes(chunk, bytes);
    }
}
