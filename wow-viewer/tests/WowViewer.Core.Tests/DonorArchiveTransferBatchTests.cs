using System.Text.Json;
using WowViewer.Tool.Inspect;

/// <summary>
/// Spec 316 multi-tile transfer: argument parsing and batch-summary contract.
/// These are pure tests — no archive, client or ADT is read.
/// </summary>
public sealed class DonorArchiveTransferBatchTests
{
    private static string[] SingleArgs() =>
    [
        "--archive", "archive", "--rev-id", "rev", "--map", "Kalimdor",
        "--tile", "0_0", "--out", "out/Kalimdor_0_0.adt",
    ];

    private static string[] BatchArgs(string tiles = "0_0,1_0,2_3") =>
    [
        "--archive", "archive", "--rev-id", "rev", "--map", "Kalimdor",
        "--tiles", tiles, "--out-dir", "out",
    ];

    private static DonorArchiveTransferSupport.TileTransferResult Ok(
        string tile, int bytes, bool valid = true, long ms = 10) =>
        new(tile, $"out/{tile}.adt", true, 0, null, bytes, 256, "archive",
            false, false, false, false, false, false, 0, 0, 0, 0, null, valid, [], ms);

    [Fact]
    public void SingleFormParsesWithoutBatchFlags()
    {
        (DonorArchiveTransferSupport.TransferOptions? options, string? error) =
            DonorArchiveTransferSupport.ParseArguments(SingleArgs());

        Assert.Null(error);
        Assert.NotNull(options);
        Assert.False(options.Batch);
        Assert.Equal("0_0", options.Tile);
        Assert.Equal("out/Kalimdor_0_0.adt", options.Output);
        Assert.Null(options.OutDir);
        Assert.Equal([new DonorArchiveTransferSupport.TileCoord(0, 0)], options.Tiles);
    }

    [Fact]
    public void BatchFormParsesEveryTileInOrder()
    {
        (DonorArchiveTransferSupport.TransferOptions? options, string? error) =
            DonorArchiveTransferSupport.ParseArguments(BatchArgs());

        Assert.Null(error);
        Assert.NotNull(options);
        Assert.True(options.Batch);
        Assert.Null(options.Tile);
        Assert.Null(options.Output);
        Assert.Equal("out", options.OutDir);
        Assert.Equal(
            [
                new DonorArchiveTransferSupport.TileCoord(0, 0),
                new DonorArchiveTransferSupport.TileCoord(1, 0),
                new DonorArchiveTransferSupport.TileCoord(2, 3),
            ],
            options.Tiles);
    }

    [Fact]
    public void SingleAndBatchFormsAreMutuallyExclusive()
    {
        string[] args = [.. SingleArgs(), "--tiles", "1_0", "--out-dir", "out2"];

        (DonorArchiveTransferSupport.TransferOptions? options, string? error) =
            DonorArchiveTransferSupport.ParseArguments(args);

        Assert.Null(options);
        Assert.NotNull(error);
        Assert.Contains("mutually exclusive", error);
        Assert.Contains("--tiles with --out-dir", error);
    }

    [Fact]
    public void MalformedTileTokensAreRejectedInBothForms()
    {
        string[] badSingle = [.. SingleArgs()[..7], "0", .. SingleArgs()[8..]];
        (_, string? singleError) = DonorArchiveTransferSupport.ParseArguments(badSingle);
        Assert.Equal("donor-archive-transfer: --tile must be x_y", singleError);

        (_, string? batchError) = DonorArchiveTransferSupport.ParseArguments(BatchArgs("0_0,bad"));
        Assert.Equal("donor-archive-transfer: --tiles entries must be x_y", batchError);
    }

    [Fact]
    public void BatchFormRequiresOutDir()
    {
        string[] args = [.. BatchArgs()[..8]]; // drop --out-dir and its value

        (DonorArchiveTransferSupport.TransferOptions? options, string? error) =
            DonorArchiveTransferSupport.ParseArguments(args);

        Assert.Null(options);
        Assert.NotNull(error);
        Assert.Contains("--tiles x_y,x_y,... --out-dir <dir>", error);
    }

    [Fact]
    public void BatchSummaryReportsCountsBytesAndThroughput()
    {
        var results = new[]
        {
            Ok("0_0", 100),
            Ok("1_0", 200),
            new DonorArchiveTransferSupport.TileTransferResult(
                "2_0", "out/2_0.adt", false, 2, "donor-archive-transfer: boom", 0, 0, "archive",
                false, false, false, false, false, false, 0, 0, 0, 0, null, false, [], 5),
        };

        string json = JsonSerializer.Serialize(
            DonorArchiveTransferSupport.BuildBatchSummary("rev", "Kalimdor", results, 2000));
        using JsonDocument doc = JsonDocument.Parse(json);
        JsonElement root = doc.RootElement;

        Assert.Equal("batch", root.GetProperty("mode").GetString());
        Assert.Equal(3, root.GetProperty("tiles_attempted").GetInt32());
        Assert.Equal(2, root.GetProperty("tiles_succeeded").GetInt32());
        Assert.Equal(1, root.GetProperty("tiles_failed").GetInt32());
        Assert.Equal(300, root.GetProperty("total_bytes").GetInt64());
        Assert.Equal(2000, root.GetProperty("elapsed_ms").GetInt64());
        Assert.Equal(1.5, root.GetProperty("tiles_per_second").GetDouble(), 12);
        Assert.Equal(300 / (1024.0 * 1024.0) / 2.0,
            root.GetProperty("mb_per_second").GetDouble(), 12);

        JsonElement tiles = root.GetProperty("tiles");
        Assert.Equal(3, tiles.GetArrayLength());
        Assert.Equal("0_0", tiles[0].GetProperty("tile").GetString());
        Assert.True(tiles[0].GetProperty("validation").GetProperty("valid").GetBoolean());
        Assert.Equal(256, tiles[0].GetProperty("chunks").GetInt32());
        Assert.Equal(10, tiles[0].GetProperty("elapsed_ms").GetInt64());
        Assert.False(tiles[2].GetProperty("ok").GetBoolean());
        Assert.Equal("donor-archive-transfer: boom", tiles[2].GetProperty("error").GetString());
        Assert.False(tiles[2].GetProperty("validation").GetProperty("valid").GetBoolean());
    }

    [Fact]
    public void BatchSummaryWithZeroElapsedDoesNotDivideByZero()
    {
        string json = JsonSerializer.Serialize(
            DonorArchiveTransferSupport.BuildBatchSummary("rev", "Kalimdor", [Ok("0_0", 10)], 0));
        using JsonDocument doc = JsonDocument.Parse(json);

        Assert.Equal(0.0, doc.RootElement.GetProperty("tiles_per_second").GetDouble());
        Assert.Equal(0.0, doc.RootElement.GetProperty("mb_per_second").GetDouble());
    }
}
