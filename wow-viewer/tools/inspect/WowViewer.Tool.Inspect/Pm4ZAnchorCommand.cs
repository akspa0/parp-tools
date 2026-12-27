using System.Globalization;
using System.Numerics;
using System.Text.Json;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;

/// <summary>
/// Read-only Wayfinder T2 probe: extracts absolute-Z anchors from the authentic PM4 corpus
/// (walkable MSUR surface vertices, MPRL ground-contact points, and optional WMO BoundsMinZ
/// placements), measures coverage on the no-WDL minimap tiles, and measures anchor-to-terrain-Z
/// residuals on paired calibration tiles.
/// </summary>
internal static class Pm4ZAnchorCommand
{
    private const double QuantizeStep = 0.1;

    public static void Run(string[] args)
    {
        string? pm4Dir = GetOptionLocal(args, "--pm4-dir");
        string? guideDir = GetOptionLocal(args, "--guide-dir");
        string? placementsJson = GetOptionLocal(args, "--placements-json");
        string? output = GetOptionLocal(args, "--output");

        if (string.IsNullOrWhiteSpace(pm4Dir) || !Directory.Exists(pm4Dir))
        {
            Console.Error.WriteLine("Error: --pm4-dir must point to the authentic original_development map directory.");
            Environment.ExitCode = 1;
            return;
        }
        if (string.IsNullOrWhiteSpace(guideDir) || !Directory.Exists(guideDir))
        {
            Console.Error.WriteLine("Error: --guide-dir must point to dev-guide-packs/development.");
            Environment.ExitCode = 1;
            return;
        }

        HashSet<string> minimapTiles = [];
        HashSet<string> wdlTiles = [];
        foreach (string dir in Directory.EnumerateDirectories(guideDir))
        {
            string name = Path.GetFileName(dir);
            if (File.Exists(Path.Combine(dir, "i_real.png")))
                minimapTiles.Add(name);
            if (File.Exists(Path.Combine(dir, "h_wdl_257.npy")))
                wdlTiles.Add(name);
        }

        HashSet<string> noWdlZeroNeighborTiles = [];
        foreach (string tile in minimapTiles)
        {
            if (wdlTiles.Contains(tile))
                continue;
            (int x, int y) = ParseGuideTile(tile);
            bool hasNeighbor =
                wdlTiles.Contains($"{x - 1:D2}_{y:D2}") || wdlTiles.Contains($"{x + 1:D2}_{y:D2}") ||
                wdlTiles.Contains($"{x:D2}_{y - 1:D2}") || wdlTiles.Contains($"{x:D2}_{y + 1:D2}");
            if (!hasNeighbor)
                noWdlZeroNeighborTiles.Add(tile);
        }

        Dictionary<string, List<Pm4ZAnchor>> anchorsByTile = new(StringComparer.Ordinal);
        int pm4Files = 0, parseFailures = 0;
        foreach (string pm4Path in Directory.EnumerateFiles(pm4Dir, "*.pm4").OrderBy(static p => p, StringComparer.Ordinal))
        {
            if (!Pm4CoordinateService.TryParseTileCoordinates(pm4Path, out int first, out int second))
                continue;
            // PM4 filename is <tileY>_<tileX>; guide folders are <tileX>_<tileY>.
            string tile = $"{second:D2}_{first:D2}";
            pm4Files++;
            try
            {
                Pm4ResearchDocument doc = Pm4ResearchReader.ReadFile(pm4Path);
                List<Pm4ZAnchor> anchors = Pm4ZAnchorProbe.ExtractWalkableSurfaceAnchors(doc);
                anchors.AddRange(Pm4ZAnchorProbe.ExtractMprlAnchors(doc));
                if (!anchorsByTile.TryGetValue(tile, out List<Pm4ZAnchor>? list))
                {
                    list = [];
                    anchorsByTile[tile] = list;
                }
                list.AddRange(anchors);
            }
            catch (Exception ex) when (ex is IOException or InvalidDataException)
            {
                parseFailures++;
                Console.Error.WriteLine($"WARN: failed to parse {pm4Path}: {ex.Message}");
            }
        }

        if (!string.IsNullOrWhiteSpace(placementsJson) && File.Exists(placementsJson))
        {
            using JsonDocument json = JsonDocument.Parse(File.ReadAllBytes(placementsJson));
            if (json.RootElement.TryGetProperty("Entries", out JsonElement entries))
            {
                foreach (JsonElement entry in entries.EnumerateArray())
                {
                    if (!entry.TryGetProperty("TileX", out JsonElement tx) || !entry.TryGetProperty("TileY", out JsonElement ty)
                        || !entry.TryGetProperty("BoundsMinZ", out JsonElement bz))
                        continue;
                    float z = bz.GetSingle();
                    if (!float.IsFinite(z))
                        continue;
                    int tileX = tx.GetInt32(), tileY = ty.GetInt32();
                    string tile = $"{tileX:D2}_{tileY:D2}";
                    if (!anchorsByTile.TryGetValue(tile, out List<Pm4ZAnchor>? list))
                    {
                        list = [];
                        anchorsByTile[tile] = list;
                    }
                    string identity = entry.TryGetProperty("UniqueId", out JsonElement uid) ? uid.GetInt32().ToString(CultureInfo.InvariantCulture) : list.Count.ToString(CultureInfo.InvariantCulture);
                    list.Add(new Pm4ZAnchor(new Vector3(float.NaN, float.NaN, z), "wmo_bounds_min_z", z, tile, identity));
                }
            }
        }

        Dictionary<string, CoverageRow> coverage = new(StringComparer.Ordinal);
        foreach (string source in new[] { "walkable_wmo_surface", "walkable_m2_surface", "walkable_surface", "mprl", "wmo_bounds_min_z", "ALL" })
            coverage[source] = new CoverageRow();

        foreach ((string tile, List<Pm4ZAnchor> anchors) in anchorsByTile)
        {
            bool isNoWdlZeroNeighbor = noWdlZeroNeighborTiles.Contains(tile);
            HashSet<string> allKeys = [];
            foreach (Pm4ZAnchor anchor in anchors)
            {
                string key = AnchorKey(anchor);
                AddCoverage(coverage[anchor.Source], key, isNoWdlZeroNeighbor);
                allKeys.Add(key);
            }
            foreach (string key in allKeys)
                AddCoverage(coverage["ALL"], key, isNoWdlZeroNeighbor);
        }

        // Calibration residuals on paired tiles (h_mcvt.npy preferred, else h_wdl_257.npy).
        Dictionary<string, ResidualRow> residuals = new(StringComparer.Ordinal);
        foreach (string source in new[] { "walkable_wmo_surface", "walkable_m2_surface", "mprl", "wmo_bounds_min_z", "ALL" })
            residuals[source] = new ResidualRow();

        Dictionary<string, List<(double AnchorMedian, double TerrainMean)>> tilePairsBySource = new(StringComparer.Ordinal);
        foreach (string source in new[] { "walkable_wmo_surface", "walkable_m2_surface", "mprl", "ALL" })
            tilePairsBySource[source] = [];
        int calibrationTiles = 0;
        foreach (string tile in minimapTiles.Intersect(wdlTiles).OrderBy(static t => t, StringComparer.Ordinal))
        {
            string tileDir = Path.Combine(guideDir, tile);
            string heightPath = Path.Combine(tileDir, "h_mcvt.npy");
            if (!File.Exists(heightPath))
                heightPath = Path.Combine(tileDir, "h_wdl_257.npy");
            if (!File.Exists(heightPath))
                continue;

            float[,] height257;
            try { height257 = WdlDonorAdtPatchSupport.ReadHeight257Npy(heightPath); }
            catch (Exception ex) when (ex is IOException or InvalidDataException) { continue; }

            (int tileX, int tileY) = ParseGuideTile(tile);
            if (!anchorsByTile.TryGetValue(tile, out List<Pm4ZAnchor>? anchors))
                continue;

            calibrationTiles++;
            Dictionary<string, List<double>> tileMediansBySource = new(StringComparer.Ordinal);
            HashSet<string> seen = [];
            foreach (Pm4ZAnchor anchor in anchors)
            {
                if (!float.IsFinite(anchor.WorldPosition.X) || !float.IsFinite(anchor.WorldPosition.Y))
                    continue;
                float terrainZ = Pm4ZAnchorProbe.SampleHeight257(height257, tileX, tileY, anchor.WorldPosition);
                if (!float.IsFinite(terrainZ))
                    continue;
                double residual = anchor.Z - terrainZ;
                if (residuals.TryGetValue(anchor.Source, out ResidualRow? row))
                    row.Values.Add(residual);
                residuals["ALL"].Values.Add(residual);
                if (seen.Add(AnchorKey(anchor)))
                {
                    if (!tileMediansBySource.TryGetValue(anchor.Source, out List<double>? list))
                    {
                        list = [];
                        tileMediansBySource[anchor.Source] = list;
                    }
                    list.Add(residual);
                    if (!tileMediansBySource.TryGetValue("ALL", out List<double>? allList))
                    {
                        allList = [];
                        tileMediansBySource["ALL"] = allList;
                    }
                    allList.Add(residual);
                }
            }

            if (tileMediansBySource.Count > 0)
            {
                double terrainMean = 0;
                int count = height257.GetLength(0) * height257.GetLength(1);
                for (int y = 0; y < height257.GetLength(0); y++)
                for (int x = 0; x < height257.GetLength(1); x++)
                    terrainMean += height257[y, x];
                terrainMean /= count;
                foreach ((string source, List<double> medians) in tileMediansBySource)
                    tilePairsBySource[source].Add((Median(medians), terrainMean));
            }
        }

        object report = new
        {
            GeneratedUtc = DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture),
            Pm4Dir = pm4Dir,
            GuideDir = guideDir,
            PlacementsJson = placementsJson,
            Corpus = new
            {
                Pm4Files = pm4Files,
                ParseFailures = parseFailures,
                MinimapTiles = minimapTiles.Count,
                RealWdlTiles = wdlTiles.Count,
                NoWdlTiles = minimapTiles.Count - minimapTiles.Intersect(wdlTiles).Count(),
                NoWdlZeroNeighborTiles = noWdlZeroNeighborTiles.Count,
                TilesWithAnyAnchor = anchorsByTile.Count,
                CalibrationTiles = calibrationTiles,
            },
            Coverage = coverage.ToDictionary(
                static kv => kv.Key,
                static kv => (object)new
                {
                    kv.Value.TotalAnchors,
                    kv.Value.TilesWithAnchor,
                    kv.Value.NoWdlGe1,
                    kv.Value.NoWdlGe3,
                    kv.Value.NoWdlGe10,
                }),
            Residuals = residuals.ToDictionary(
                static kv => kv.Key,
                static kv => (object)Summarize(kv.Value.Values)),
            TileMedianAnchorVsTerrainMean = tilePairsBySource.ToDictionary(
                static kv => kv.Key,
                static kv => (object)SummarizeCorrelation(kv.Value)),
        };

        string jsonText = JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true });
        if (!string.IsNullOrWhiteSpace(output))
        {
            string full = Path.GetFullPath(output);
            string? dir = Path.GetDirectoryName(full);
            if (!string.IsNullOrWhiteSpace(dir))
                Directory.CreateDirectory(dir);
            File.WriteAllText(full, jsonText);
            Console.WriteLine($"Wrote {full}");
        }
        Console.WriteLine(jsonText);
    }

    private static string? GetOptionLocal(string[] args, string name)
    {
        for (int i = 0; i < args.Length - 1; i++)
            if (string.Equals(args[i], name, StringComparison.OrdinalIgnoreCase))
                return args[i + 1];
        return null;
    }

    private static void AddCoverage(CoverageRow row, string anchorKey, bool isNoWdlZeroNeighbor)
    {
        row.TotalAnchors++;
        string tile = anchorKey.Split('|')[3];
        row.TilesWithAnchor.Add(tile);
        if (!isNoWdlZeroNeighbor)
            return;
        if (!row.DistinctAnchorsByNoWdlTile.TryGetValue(tile, out HashSet<string>? keys))
        {
            keys = [];
            row.DistinctAnchorsByNoWdlTile[tile] = keys;
        }
        keys.Add(anchorKey);
    }

    private static string AnchorKey(Pm4ZAnchor anchor)
    {
        long qx = (long)MathF.Round(anchor.WorldPosition.X / (float)QuantizeStep);
        long qy = (long)MathF.Round(anchor.WorldPosition.Y / (float)QuantizeStep);
        long qz = (long)MathF.Round(anchor.Z / (float)QuantizeStep);
        string tile = anchor.TileKey ?? (float.IsFinite(anchor.WorldPosition.X) && float.IsFinite(anchor.WorldPosition.Y)
            ? $"{Pm4CoordinateService.PlacementCoordinateToTileIndex(anchor.WorldPosition.X):D2}_{Pm4CoordinateService.PlacementCoordinateToTileIndex(anchor.WorldPosition.Y):D2}"
            : "unknown");
        return anchor.Identity is not null
            ? $"{qx}|{qy}|{qz}|{tile}|{anchor.Identity}"
            : $"{qx}|{qy}|{qz}|{tile}";
    }

    private static (int X, int Y) ParseGuideTile(string name)
    {
        string[] parts = name.Split('_');
        return parts.Length == 2 && int.TryParse(parts[0], out int x) && int.TryParse(parts[1], out int y)
            ? (x, y) : (-1, -1);
    }

    private static double Median(List<double> values)
    {
        if (values.Count == 0) return double.NaN;
        values.Sort();
        int mid = values.Count / 2;
        return values.Count % 2 == 0 ? 0.5 * (values[mid - 1] + values[mid]) : values[mid];
    }

    private static object Summarize(List<double> values)
    {
        if (values.Count == 0)
            return new { Count = 0 };
        List<double> sorted = [.. values];
        sorted.Sort();
        double mean = values.Average();
        double mae = values.Average(static v => Math.Abs(v));
        double p10 = sorted[(int)Math.Floor(0.10 * (sorted.Count - 1))];
        double p90 = sorted[(int)Math.Floor(0.90 * (sorted.Count - 1))];
        return new
        {
            Count = values.Count,
            Mean = mean,
            Median = Median(sorted),
            Mae = mae,
            P10 = p10,
            P90 = p90,
            Min = sorted[0],
            Max = sorted[^1],
        };
    }

    private static object SummarizeCorrelation(List<(double AnchorMedian, double TerrainMean)> pairs)
    {
        if (pairs.Count < 2)
            return new { Count = pairs.Count };
        double ax = pairs.Average(static p => p.AnchorMedian);
        double ay = pairs.Average(static p => p.TerrainMean);
        double sxx = 0, syy = 0, sxy = 0;
        foreach ((double a, double t) in pairs)
        {
            sxx += (a - ax) * (a - ax);
            syy += (t - ay) * (t - ay);
            sxy += (a - ax) * (t - ay);
        }
        double r = sxx > 0 && syy > 0 ? sxy / Math.Sqrt(sxx * syy) : double.NaN;
        return new { Count = pairs.Count, PearsonR = r, AnchorMedianMae = pairs.Average(static p => Math.Abs(p.AnchorMedian - p.TerrainMean)) };
    }

    private sealed class CoverageRow
    {
        public long TotalAnchors;
        public HashSet<string> TilesWithAnchor = new(StringComparer.Ordinal);
        public Dictionary<string, HashSet<string>> DistinctAnchorsByNoWdlTile = new(StringComparer.Ordinal);
        public int NoWdlGe1 => DistinctAnchorsByNoWdlTile.Values.Count(static keys => keys.Count >= 1);
        public int NoWdlGe3 => DistinctAnchorsByNoWdlTile.Values.Count(static keys => keys.Count >= 3);
        public int NoWdlGe10 => DistinctAnchorsByNoWdlTile.Values.Count(static keys => keys.Count >= 10);
    }

    private sealed class ResidualRow
    {
        public List<double> Values = [];
    }
}
