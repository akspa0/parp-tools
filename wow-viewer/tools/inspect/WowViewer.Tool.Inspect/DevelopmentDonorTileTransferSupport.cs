using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using WowViewer.Core.IO.Files;
using WowViewer.Core.IO.Maps;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Spec 318 T061 — whole-tile donor terrain transfer driven by the minimap-donor match.
/// The development map's blank tiles are whole-tile copies of donor-map tiles (the minimap
/// was copied along, corr up to 0.999), so the faithful restoration is a byte-exact copy of
/// the donor ADT from the 3.0.1 client MPQs at the matched coordinates. No Z fit, no
/// rewriting: the donor ADT is the authored terrain. Tiles whose donor ADT is absent from
/// the configured 3.0.1 client are skipped with a named reason.
/// </summary>
internal static class DevelopmentDonorTileTransferSupport
{
    private const string Usage =
        "development-donor-tile-transfer --client-root <dir> --plan <transfer-plan.json> " +
        "--out <out dir> [--base <base map dir>] [--tiles x_y,...] [--provenance <csv>]";

    private static readonly string[] BaseFileNames = ["development.wdt", "development.wdl"];

    internal sealed record PlanTile(
        int TileX,
        int TileY,
        string DonorMap,
        int DonorTileX,
        int DonorTileY,
        double Corr,
        int OffsetX,
        int OffsetY);

    internal sealed record TransferRow(
        int TargetX,
        int TargetY,
        string DonorMap,
        int DonorTileX,
        int DonorTileY,
        double Corr,
        string Status,
        string? SourcePath,
        int Bytes,
        string? Sha256,
        string? Error);

    public static int Run(string[] args)
    {
        string? clientRoot = null, planPath = null, outDir = null, baseDir = null, tiles = null, provenance = null;
        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--client-root": clientRoot = Next(args, ref i); break;
                case "--plan": planPath = Next(args, ref i); break;
                case "--out": outDir = Next(args, ref i); break;
                case "--base": baseDir = Next(args, ref i); break;
                case "--tiles": tiles = Next(args, ref i); break;
                case "--provenance": provenance = Next(args, ref i); break;
                default:
                    Console.Error.WriteLine($"development-donor-tile-transfer: unknown option {args[i]}");
                    Console.Error.WriteLine(Usage);
                    return 2;
            }
        }

        if (string.IsNullOrWhiteSpace(clientRoot) || string.IsNullOrWhiteSpace(planPath) ||
            string.IsNullOrWhiteSpace(outDir))
        {
            Console.Error.WriteLine(Usage);
            return 2;
        }

        // Multiple roots are tried in order (e.g. 3.0.1.8303, 8334, 8391): later builds carry
        // donor maps the earlier ones lack.
        string[] clientRoots = clientRoot!
            .Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        if (clientRoots.Length == 0)
        {
            Console.Error.WriteLine(Usage);
            return 2;
        }

        List<PlanTile> plan;
        try
        {
            plan = ParsePlan(File.ReadAllText(planPath!));
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            Console.Error.WriteLine($"development-donor-tile-transfer: cannot read plan: {e.Message}");
            return 2;
        }

        HashSet<(int X, int Y)>? filter = null;
        if (!string.IsNullOrWhiteSpace(tiles))
        {
            filter = new HashSet<(int, int)>();
            foreach (string token in tiles!.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            {
                string[] parts = token.Split('_');
                if (parts.Length != 2 || !int.TryParse(parts[0], out int fx) || !int.TryParse(parts[1], out int fy))
                {
                    Console.Error.WriteLine("development-donor-tile-transfer: --tiles entries must be x_y");
                    return 2;
                }
                filter.Add((fx, fy));
            }
        }

        Directory.CreateDirectory(outDir!);
        if (!string.IsNullOrWhiteSpace(baseDir))
        {
            foreach (string name in BaseFileNames)
            {
                string source = Path.Combine(baseDir!, name);
                if (File.Exists(source))
                    File.Copy(source, Path.Combine(outDir, name), overwrite: true);
            }
        }

        var catalogs = new List<IArchiveCatalog>();
        try
        {
            foreach (string root in clientRoots)
            {
                var catalog = new MpqArchiveCatalog();
                catalog.LoadArchives([root]);
                catalogs.Add(catalog);
            }

            var rows = new List<TransferRow>(plan.Count);
            foreach (PlanTile tile in plan)
            {
                if (filter is not null && !filter.Contains((tile.TileX, tile.TileY)))
                    continue;
                rows.Add(TransferTile(catalogs, tile, outDir));
            }

            string prov = string.IsNullOrWhiteSpace(provenance)
                ? Path.Combine(outDir, "donor-transfer-provenance.csv")
                : provenance!;
            WriteProvenance(prov, rows);
            WriteSummary(Path.Combine(outDir, "donor-transfer-summary.json"), plan, rows, clientRoots, planPath!);

            int transferred = rows.Count(static r => r.Status == "transferred");
            Console.WriteLine(
                $"development-donor-tile-transfer: transferred {transferred}/{rows.Count} " +
                $"(missing {rows.Count(static r => r.Status == "donor-adt-missing")}, " +
                $"errors {rows.Count(static r => r.Status == "error")})");
            return rows.All(static r => r.Status == "transferred") ? 0 : 1;
        }
        finally
        {
            foreach (IArchiveCatalog catalog in catalogs)
                catalog.Dispose();
        }
    }

    internal static List<PlanTile> ParsePlan(string json)
    {
        using JsonDocument doc = JsonDocument.Parse(json);
        JsonElement root = doc.RootElement;
        JsonElement tiles = root.GetProperty("tiles");
        var plan = new List<PlanTile>();
        foreach (JsonElement element in tiles.EnumerateArray())
        {
            plan.Add(new PlanTile(
                element.GetProperty("tile_x").GetInt32(),
                element.GetProperty("tile_y").GetInt32(),
                element.GetProperty("donor_map").GetString() ?? string.Empty,
                element.GetProperty("donor_tile_x").GetInt32(),
                element.GetProperty("donor_tile_y").GetInt32(),
                element.GetProperty("corr").GetDouble(),
                element.GetProperty("offset_x").GetInt32(),
                element.GetProperty("offset_y").GetInt32()));
        }
        return plan;
    }

    private static TransferRow TransferTile(IReadOnlyList<IArchiveCatalog> catalogs, PlanTile tile, string outDir)
    {
        string tileName = $"{tile.TileX}_{tile.TileY}";
        string output = Path.Combine(outDir, $"development_{tileName}.adt");

        string map = tile.DonorMap;
        string[] candidates =
        [
            $"World\\Maps\\{map}\\{map}_{tile.DonorTileX}_{tile.DonorTileY}.adt",
            $"World\\Maps\\{map}\\{map}_{tile.DonorTileY}_{tile.DonorTileX}.adt",
        ];

        byte[]? bytes = null;
        string? sourcePath = null;
        foreach (IArchiveCatalog catalog in catalogs)
        {
            foreach (string candidate in candidates)
            {
                bytes = catalog.ReadFile(candidate);
                if (bytes is not null)
                {
                    sourcePath = candidate;
                    break;
                }
            }
            if (bytes is not null) break;
        }

        if (bytes is null)
            return new TransferRow(tile.TileX, tile.TileY, map, tile.DonorTileX, tile.DonorTileY,
                tile.Corr, "donor-adt-missing", null, 0, null,
                $"no donor ADT in the configured client ({sourcePath ?? candidates[0]})");

        try
        {
            LkAdtWriter.WriteBytePreserving(output, bytes);
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            return new TransferRow(tile.TileX, tile.TileY, map, tile.DonorTileX, tile.DonorTileY,
                tile.Corr, "error", sourcePath, 0, null, e.Message);
        }

        return new TransferRow(tile.TileX, tile.TileY, map, tile.DonorTileX, tile.DonorTileY,
            tile.Corr, "transferred", sourcePath, bytes.Length, Sha256(bytes), null);
    }

    private static string Sha256(byte[] bytes)
    {
        return Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant();
    }

    private static void WriteProvenance(string path, IReadOnlyList<TransferRow> rows)
    {
        var sb = new StringBuilder();
        sb.AppendLine("target_tile,donor_map,donor_tile,corr,status,source_path,bytes,sha256,error");
        foreach (TransferRow row in rows)
        {
            string[] fields =
            [
                $"{row.TargetX}_{row.TargetY}", row.DonorMap,
                $"{row.DonorTileX}_{row.DonorTileY}",
                row.Corr.ToString("F4", CultureInfo.InvariantCulture),
                row.Status, row.SourcePath ?? "",
                row.Bytes.ToString(CultureInfo.InvariantCulture), row.Sha256 ?? "", row.Error ?? "",
            ];
            sb.AppendLine(string.Join(',', fields.Select(Csv)));
        }
        string? dir = Path.GetDirectoryName(Path.GetFullPath(path));
        if (dir is not null) Directory.CreateDirectory(dir);
        File.WriteAllText(path, sb.ToString(), new UTF8Encoding(false));
    }

    private static void WriteSummary(string path, List<PlanTile> plan, IReadOnlyList<TransferRow> rows, string[] clientRoots, string planPath)
    {
        var byStatus = rows.GroupBy(static r => r.Status).ToDictionary(static g => g.Key, static g => g.Count());
        var byDonorMap = rows.Where(static r => r.Status == "transferred")
            .GroupBy(static r => r.DonorMap)
            .ToDictionary(static g => g.Key, static g => g.Count());
        var summary = new
        {
            verb = "development-donor-tile-transfer",
            client_roots = clientRoots,
            plan = planPath,
            plan_rows = plan.Count,
            rows_transferred = byStatus.TryGetValue("transferred", out int t) ? t : 0,
            by_status = byStatus,
            by_donor_map = byDonorMap,
        };
        File.WriteAllText(path, JsonSerializer.Serialize(summary, new JsonSerializerOptions { WriteIndented = true }));
    }

    private static string? Next(string[] args, ref int i) => ++i < args.Length ? args[i] : null;

    private static string Csv(string value) =>
        value.Contains(',') || value.Contains('"') || value.Contains('\n')
            ? "\"" + value.Replace("\"", "\"\"") + "\"" : value;
}
