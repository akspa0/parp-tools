using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;
using WowViewer.Core.PM4.Recovery;

/// <summary>
/// <c>pm4 ghost-inference</c>: emits the read-only ghost-tile inference manifest for a loose PM4
/// directory. Writes only <c>--out</c>; reads no client MPQ and touches no ADT/PM4/map data.
/// </summary>
internal static class Pm4GhostInferenceCommand
{
    private static readonly JsonSerializerOptions ManifestJsonOptions = new()
    {
        WriteIndented = false,
    };

    public static void Run(string[] args)
    {
        string? pm4Directory = GetOption(args, "--pm4-dir");
        string? provenanceDirectory = GetOption(args, "--provenance-dir");
        string? outputPath = GetOption(args, "--out");

        if (string.IsNullOrWhiteSpace(pm4Directory) || !Directory.Exists(pm4Directory))
        {
            Console.Error.WriteLine("Error: --pm4-dir must point to a loose PM4 corpus directory (for example wow-viewer/test_data/original_development/World/Maps/development).");
            Environment.ExitCode = 1;
            return;
        }

        if (!string.IsNullOrWhiteSpace(provenanceDirectory) && !Directory.Exists(provenanceDirectory))
        {
            Console.Error.WriteLine($"Error: --provenance-dir does not exist: '{provenanceDirectory}'.");
            Environment.ExitCode = 1;
            return;
        }

        if (string.IsNullOrWhiteSpace(outputPath))
        {
            Console.Error.WriteLine("Error: --out <manifest.json> is required; this command writes nothing else.");
            Environment.ExitCode = 1;
            return;
        }

        Pm4GhostInferenceManifest manifest = Pm4GhostInferenceService.Infer(pm4Directory, provenanceDirectory);

        byte[] bytes = JsonSerializer.SerializeToUtf8Bytes(manifest, ManifestJsonOptions);
        string fullOutputPath = Path.GetFullPath(outputPath);
        string? outputDirectory = Path.GetDirectoryName(fullOutputPath);
        if (!string.IsNullOrWhiteSpace(outputDirectory))
            Directory.CreateDirectory(outputDirectory);

        File.WriteAllBytes(fullOutputPath, bytes);

        string sha256 = Convert.ToHexStringLower(SHA256.HashData(bytes));
        Pm4GhostInferenceSummary summary = manifest.Summary;

        Console.WriteLine($"Wrote {fullOutputPath} ({bytes.Length.ToString("N0", CultureInfo.InvariantCulture)} bytes)");
        Console.WriteLine($"ManifestSha256 {sha256}");
        Console.WriteLine($"Tiles {summary.TileCount} (ghost {summary.GhostTileCount}, real {summary.RealTileCount})");
        Console.WriteLine($"CrossTileLinks {summary.CrossTileLinkCount} (resolved {summary.CrossTileLinksResolved}, dangling {summary.CrossTileLinksDangling})");
        Console.WriteLine($"Constraints border_surface_z {summary.BorderSurfaceZConstraints}, cross_tile_portal {summary.CrossTilePortalConstraints}, mprl_anchor {summary.MprlAnchorConstraints}, shared_model_geometry {summary.SharedModelGeometryConstraints}, liquid_water_table {summary.LiquidWaterTableConstraints}");
        Console.WriteLine($"BorderPoints mscn {summary.MscnBorderPoints}, mspv {summary.MspvBorderVertices}");

        if (!string.IsNullOrWhiteSpace(provenanceDirectory))
            Console.WriteLine($"Provenance {Path.GetFullPath(provenanceDirectory)}");
        else
            Console.WriteLine("Provenance (none): provenance_models and shared_model_geometry are empty.");
    }

    private static string? GetOption(string[] args, string name)
    {
        for (int i = 0; i < args.Length - 1; i++)
        {
            if (string.Equals(args[i], name, StringComparison.OrdinalIgnoreCase))
                return args[i + 1];
        }

        return null;
    }
}
