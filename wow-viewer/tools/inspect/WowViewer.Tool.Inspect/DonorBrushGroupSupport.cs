using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// <c>inspect brush-group</c>: reads a <c>cell-matches.json</c> ledger, groups adjacent agreeing
/// matches into brushes, disambiguates ambiguous rows by neighbour agreement, and emits
/// <c>brush-library.json</c> (state <c>proposed</c>) plus a grouped ledger with <c>brushId</c>
/// stamped on member rows.
/// </summary>
internal static class DonorBrushGroupSupport
{
    private static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web);
    private const string Usage =
        "inspect brush-group --ledger <cell-matches.json> [--out <dir>] [--min-chunks 2]";

    public static int Run(string[] args)
    {
        if (!TryParseArgs(args, out string? ledger, out string? outDir, out int minChunks, out string? error))
        {
            Console.Error.WriteLine(error);
            Console.Error.WriteLine(Usage);
            return 1;
        }

        try
        {
            var root = JsonNode.Parse(File.ReadAllText(ledger!))?.AsObject()
                ?? throw new InvalidDataException("ledger is not a JSON object");
            var rowsNode = root["rows"]?.AsArray()
                ?? throw new InvalidDataException("ledger has no rows array");

            var rows = new List<BrushRow>(rowsNode.Count);
            foreach (var node in rowsNode)
                rows.Add(ToBrushRow(node?.AsObject()
                    ?? throw new InvalidDataException("ledger row is not a JSON object")));

            var brushes = DonorBrushGrouper.Group(rows, minChunks);

            var brushIds = new string?[rows.Count];
            foreach (var brush in brushes)
                foreach (int member in brush.Members)
                    brushIds[member] = brush.BrushId;

            for (int i = 0; i < rowsNode.Count; i++)
                rowsNode[i]!.AsObject()["brushId"] = brushIds[i];

            Directory.CreateDirectory(outDir!);
            File.WriteAllBytes(Path.Combine(outDir!, "brush-library.json"), SerializeLibrary(brushes));
            File.WriteAllBytes(Path.Combine(outDir!, "cell-matches-grouped.json"),
                JsonSerializer.SerializeToUtf8Bytes(root, Json));

            int memberCount = brushes.Sum(b => b.Members.Length);
            int disambiguated = brushes.Sum(b => b.Members.Count(m =>
                string.Equals(rows[m].Status, "ambiguous", StringComparison.Ordinal)));
            Console.WriteLine(
                $"brush-group: brushes={brushes.Count} members={memberCount} disambiguated={disambiguated}");
            return 0;
        }
        catch (Exception e)
        {
            Console.Error.WriteLine($"brush-group: {e.Message}");
            return 2;
        }
    }

    private static BrushRow ToBrushRow(JsonObject row)
    {
        var evidence = row["evidence"] as JsonObject;
        short[] anchors = evidence?["targetAnchors"] is JsonArray anchorArray
            ? anchorArray.Select(n => n!.GetValue<short>()).ToArray()
            : new short[5];

        DonorDihedralTransform? transform = row["transform"] is JsonNode t &&
            t.GetValueKind() == JsonValueKind.String
            ? DonorHeight257Sampler.ParseTransform(t.GetValue<string>())
            : null;

        IReadOnlyList<CellCandidate>? candidates = row["candidates"] is JsonArray candidateArray
            ? candidateArray.Select(n => ToCandidate(n!.AsObject())).ToArray()
            : null;

        return new BrushRow(
            row["target"]!.GetValue<string>(),
            row["chunkX"]!.GetValue<int>(),
            row["chunkY"]!.GetValue<int>(),
            row["donorMap"]?.GetValue<string>(),
            row["donorTile"]?.GetValue<string>(),
            row["donorChunkX"]?.GetValue<int>(),
            row["donorChunkY"]?.GetValue<int>(),
            transform,
            row["zScale"]?.GetValue<float>(),
            row["zOffset"]?.GetValue<float>(),
            row["status"]!.GetValue<string>(),
            anchors,
            candidates);
    }

    private static CellCandidate ToCandidate(JsonObject candidate) => new(
        candidate["map"]!.GetValue<string>(),
        candidate["x"]!.GetValue<int>(),
        candidate["y"]!.GetValue<int>(),
        DonorHeight257Sampler.ParseTransform(candidate["transform"]!.GetValue<string>()),
        candidate["heightMaeYd"]!.GetValue<float>(),
        candidate["zScale"]!.GetValue<float>(),
        candidate["zOffset"]!.GetValue<float>());

    private static byte[] SerializeLibrary(IReadOnlyList<BrushInstance> brushes)
    {
        var payload = new
        {
            state = "proposed",
            brushes = brushes.Select(b => new
            {
                brushId = b.BrushId,
                sourceRegion = Region(b.SourceRegion),
                targetRegion = Region(b.TargetRegion),
                transform = b.Transform.ToString().ToLowerInvariant(),
                zScale = b.ZScale,
                zOffset = b.ZOffset,
                members = b.Members,
                edgeContinuity = b.EdgeContinuity,
                provenanceLevel = b.ProvenanceLevel,
            }).ToArray(),
        };
        return JsonSerializer.SerializeToUtf8Bytes(payload, Json);
    }

    private static object Region(BrushRegion region) => new
    {
        map = region.Map,
        tile0x = region.Tile0X,
        tile0y = region.Tile0Y,
        tile1x = region.Tile1X,
        tile1y = region.Tile1Y,
    };

    private static bool TryParseArgs(
        string[] args, out string? ledger, out string? outDir, out int minChunks, out string? error)
    {
        ledger = null;
        outDir = null;
        minChunks = 2;
        error = null;

        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--ledger":
                    if (!Next(args, ref i, out ledger)) { error = "--ledger needs a value"; return false; }
                    break;
                case "--out":
                    if (!Next(args, ref i, out outDir)) { error = "--out needs a value"; return false; }
                    break;
                case "--min-chunks":
                    if (!Next(args, ref i, out var mc) ||
                        !int.TryParse(mc, NumberStyles.Integer, CultureInfo.InvariantCulture, out minChunks) ||
                        minChunks < 1)
                    { error = "--min-chunks must be a positive integer"; return false; }
                    break;
                default:
                    error = $"Unknown option '{args[i]}'";
                    return false;
            }
        }

        if (string.IsNullOrWhiteSpace(ledger))
        {
            error = "--ledger is required";
            return false;
        }

        outDir ??= "wow-viewer/output/exports/donor-brush-matcher";
        return true;
    }

    private static bool Next(string[] args, ref int i, out string? value)
    {
        if (i + 1 >= args.Length) { value = null; return false; }
        value = args[++i];
        return true;
    }
}
