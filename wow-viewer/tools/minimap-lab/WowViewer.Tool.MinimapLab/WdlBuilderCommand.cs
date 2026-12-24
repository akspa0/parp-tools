using System.Globalization;
using System.Text.Json;
using System.Text.RegularExpressions;
using WowViewer.Core.IO.Maps;

namespace WowViewer.Tool.MinimapLab;

public sealed record WdlBuilderOptions(
    string HeightsDir,
    string OutputPath,
    string? MapFilter = null,
    string? FilePattern = null,
    bool PreferGroundTruth = false);

public sealed record WdlBuilderResult(
    string OutputPath,
    int TilesWritten,
    int SkippedCount,
    short MinHeight,
    short MaxHeight,
    IReadOnlyList<(int TileX, int TileY)> WrittenTiles);

/// <summary>
/// Builds an authentic binary WoW .wdl file from 257x257 float32 .npy heightmaps via <see cref="WdlWriter"/>.
/// </summary>
public static partial class WdlBuilderCommand
{
    public const int ExpectedHeightGridSize = 257;
    private const int MaxTileCoord = 63;

    public static WdlBuilderResult Build(
        WdlBuilderOptions options,
        TextWriter? output = null,
        TextWriter? error = null)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentException.ThrowIfNullOrWhiteSpace(options.HeightsDir);
        ArgumentException.ThrowIfNullOrWhiteSpace(options.OutputPath);

        TextWriter logOut = output ?? Console.Out;
        TextWriter logErr = error ?? Console.Error;

        string fullHeightsDir = Path.GetFullPath(options.HeightsDir);
        if (!Directory.Exists(fullHeightsDir))
            throw new DirectoryNotFoundException($"Heights directory not found: '{fullHeightsDir}'.");

        string fullOutPath = Path.GetFullPath(options.OutputPath);
        List<TileHeightCandidate> candidates = DiscoverTileHeightmaps(fullHeightsDir, options);

        Dictionary<(int TileX, int TileY), TileHeightCandidate> deduplicated = new();
        int skipped = 0;

        foreach (TileHeightCandidate candidate in candidates)
        {
            (int TileX, int TileY) key = (candidate.TileX, candidate.TileY);
            if (!deduplicated.TryAdd(key, candidate))
            {
                skipped++;
                logErr.WriteLine(
                    $"Warning: duplicate heightmap for tile {candidate.TileX:D2}_{candidate.TileY:D2} at '{candidate.NpyPath}'; keeping '{deduplicated[key].NpyPath}'. Use --map to disambiguate.");
            }
        }

        List<TileHeightCandidate> ordered = deduplicated.Values
            .OrderBy(static c => c.TileY)
            .ThenBy(static c => c.TileX)
            .ToList();

        List<WdlHeightTile> wdlTiles = new(ordered.Count);
        short globalMin = short.MaxValue;
        short globalMax = short.MinValue;

        foreach (TileHeightCandidate candidate in ordered)
        {
            float[,] height257;
            try
            {
                height257 = NpyReader.Read2DFloat32(candidate.NpyPath);
            }
            catch (Exception ex) when (ex is InvalidDataException or IOException)
            {
                skipped++;
                logErr.WriteLine($"Warning: skipping unreadable heightmap '{candidate.NpyPath}': {ex.Message}");
                continue;
            }

            if (height257.GetLength(0) != ExpectedHeightGridSize || height257.GetLength(1) != ExpectedHeightGridSize)
            {
                skipped++;
                logErr.WriteLine(
                    $"Warning: skipping '{candidate.NpyPath}' with shape ({height257.GetLength(0)}, {height257.GetLength(1)}); expected ({ExpectedHeightGridSize}, {ExpectedHeightGridSize}).");
                continue;
            }

            WdlHeightTile wdlTile = WdlWriter.ExtractTileHeightsFromAlpha(height257, candidate.TileX, candidate.TileY);
            wdlTiles.Add(wdlTile);

            foreach (short h in wdlTile.OuterHeights)
            {
                if (h < globalMin) globalMin = h;
                if (h > globalMax) globalMax = h;
            }

            foreach (short h in wdlTile.InnerHeights)
            {
                if (h < globalMin) globalMin = h;
                if (h > globalMax) globalMax = h;
            }
        }

        if (wdlTiles.Count == 0)
        {
            string mapNote = string.IsNullOrWhiteSpace(options.MapFilter) ? string.Empty : $" matching --map '{options.MapFilter}'";
            throw new InvalidOperationException($"No valid 257x257 float32 heightmap tiles found under '{fullHeightsDir}'{mapNote}.");
        }

        WdlWriter.Write(fullOutPath, wdlTiles);

        (int TileX, int TileY)[] writtenCoords = wdlTiles
            .Select(static t => (t.TileX, t.TileY))
            .ToArray();

        string skippedSuffix = skipped > 0 ? $", skipped: {skipped}" : string.Empty;
        logOut.WriteLine(
            $"WDL built: tiles written: {wdlTiles.Count}{skippedSuffix}, height range: [{globalMin}, {globalMax}], output: {fullOutPath}");

        return new WdlBuilderResult(
            OutputPath: fullOutPath,
            TilesWritten: wdlTiles.Count,
            SkippedCount: skipped,
            MinHeight: globalMin,
            MaxHeight: globalMax,
            WrittenTiles: writtenCoords);
    }

    internal static bool TryParseTileCoordsFromName(string name, out int tileX, out int tileY, out string? mapPrefix)
    {
        tileX = 0;
        tileY = 0;
        mapPrefix = null;

        if (string.IsNullOrWhiteSpace(name))
            return false;

        Match bareMatch = BareTileNameRegex().Match(name);
        if (bareMatch.Success &&
            TryParseCoordPair(bareMatch.Groups["x"].Value, bareMatch.Groups["y"].Value, out tileX, out tileY))
        {
            return true;
        }

        Match prefixedMatch = PrefixedTileNameRegex().Match(name);
        if (prefixedMatch.Success &&
            TryParseCoordPair(prefixedMatch.Groups["x"].Value, prefixedMatch.Groups["y"].Value, out tileX, out tileY))
        {
            mapPrefix = prefixedMatch.Groups["map"].Value;
            return true;
        }

        return false;
    }

    private static List<TileHeightCandidate> DiscoverTileHeightmaps(string fullHeightsDir, WdlBuilderOptions options)
    {
        List<TileHeightCandidate> results = [];

        List<string> directories = [fullHeightsDir];
        directories.AddRange(Directory.EnumerateDirectories(fullHeightsDir, "*", SearchOption.AllDirectories));
        directories.Sort(StringComparer.OrdinalIgnoreCase);

        foreach (string dir in directories)
        {
            TileFolderIdentity? identity = TryResolveFolderIdentity(dir);
            if (identity is not null)
            {
                if (!MatchesMapFilter(fullHeightsDir, dir, identity.MapName, options.MapFilter))
                    continue;

                string? npyPath = SelectHeightmapFileInFolder(dir, options.FilePattern, options.PreferGroundTruth);
                if (npyPath is not null)
                {
                    results.Add(new TileHeightCandidate(identity.TileX, identity.TileY, npyPath));
                }

                continue;
            }

            // Fallback: flat directory containing directly named <xx>_<yy>.npy or <map>_<xx>_<yy>.npy files.
            string searchPattern = !string.IsNullOrWhiteSpace(options.FilePattern) &&
                                   (options.FilePattern.Contains('*') || options.FilePattern.Contains('?'))
                ? options.FilePattern
                : "*.npy";

            foreach (string file in Directory.EnumerateFiles(dir, searchPattern, SearchOption.TopDirectoryOnly)
                         .OrderBy(static p => p, StringComparer.OrdinalIgnoreCase))
            {
                string fileName = Path.GetFileName(file);
                if (!string.IsNullOrWhiteSpace(options.FilePattern) &&
                    !options.FilePattern.Contains('*') &&
                    !options.FilePattern.Contains('?') &&
                    !string.Equals(fileName, options.FilePattern, StringComparison.OrdinalIgnoreCase))
                {
                    continue;
                }

                string stem = Path.GetFileNameWithoutExtension(file);
                if (!TryParseTileCoordsFromName(stem, out int tileX, out int tileY, out string? mapPrefix))
                    continue;

                if (!MatchesMapFilter(fullHeightsDir, dir, mapPrefix, options.MapFilter))
                    continue;

                results.Add(new TileHeightCandidate(tileX, tileY, file));
            }
        }

        return results;
    }

    private static TileFolderIdentity? TryResolveFolderIdentity(string dir)
    {
        int? metaX = null;
        int? metaY = null;
        string? metaMap = null;

        string metaPath = Path.Combine(dir, "meta.json");
        if (File.Exists(metaPath))
        {
            try
            {
                using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(metaPath));
                JsonElement root = doc.RootElement;
                if (root.ValueKind == JsonValueKind.Object)
                {
                    if (root.TryGetProperty("tile_x", out JsonElement xElem) && xElem.TryGetInt32(out int xVal))
                        metaX = xVal;
                    if (root.TryGetProperty("tile_y", out JsonElement yElem) && yElem.TryGetInt32(out int yVal))
                        metaY = yVal;
                    if (root.TryGetProperty("map", out JsonElement mapElem) && mapElem.ValueKind == JsonValueKind.String)
                        metaMap = mapElem.GetString();
                }
            }
            catch (Exception ex) when (ex is JsonException or IOException)
            {
                // Ignore malformed meta.json and fall back to folder-name parsing.
            }
        }

        if (metaX.HasValue && metaY.HasValue &&
            IsValidTileCoord(metaX.Value) && IsValidTileCoord(metaY.Value))
        {
            return new TileFolderIdentity(metaX.Value, metaY.Value, metaMap);
        }

        string folderName = Path.GetFileName(dir.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar));
        if (TryParseTileCoordsFromName(folderName, out int folderX, out int folderY, out string? folderMap))
        {
            return new TileFolderIdentity(folderX, folderY, metaMap ?? folderMap);
        }

        return null;
    }

    private static string? SelectHeightmapFileInFolder(string dir, string? filePattern, bool preferGroundTruth)
    {
        if (!string.IsNullOrWhiteSpace(filePattern))
        {
            if (filePattern.Contains('*') || filePattern.Contains('?'))
            {
                return Directory.EnumerateFiles(dir, filePattern, SearchOption.TopDirectoryOnly)
                    .OrderBy(static p => p, StringComparer.OrdinalIgnoreCase)
                    .FirstOrDefault();
            }

            string explicitPath = Path.Combine(dir, filePattern);
            return File.Exists(explicitPath) ? explicitPath : null;
        }

        string[] candidates = preferGroundTruth
            ? ["h_mcvt.npy", "h_mcvt_pred.npy"]
            : ["h_mcvt_pred.npy", "h_mcvt.npy"];

        foreach (string name in candidates)
        {
            string candidatePath = Path.Combine(dir, name);
            if (File.Exists(candidatePath))
                return candidatePath;
        }

        return null;
    }

    private static bool MatchesMapFilter(string fullHeightsDir, string tileDir, string? explicitMapName, string? mapFilter)
    {
        if (string.IsNullOrWhiteSpace(mapFilter))
            return true;

        string target = mapFilter.Trim();
        if (!string.IsNullOrWhiteSpace(explicitMapName))
            return string.Equals(explicitMapName.Trim(), target, StringComparison.OrdinalIgnoreCase);

        string rootName = Path.GetFileName(fullHeightsDir.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar));
        if (string.Equals(rootName, target, StringComparison.OrdinalIgnoreCase))
            return true;

        string relative = Path.GetRelativePath(fullHeightsDir, tileDir);
        if (relative != ".")
        {
            string[] segments = relative.Split([Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar], StringSplitOptions.RemoveEmptyEntries);
            foreach (string segment in segments)
            {
                if (string.Equals(segment, target, StringComparison.OrdinalIgnoreCase))
                    return true;
            }
        }

        return false;
    }

    private static bool TryParseCoordPair(string rawX, string rawY, out int tileX, out int tileY)
    {
        if (int.TryParse(rawX, NumberStyles.Integer, CultureInfo.InvariantCulture, out tileX) &&
            int.TryParse(rawY, NumberStyles.Integer, CultureInfo.InvariantCulture, out tileY) &&
            IsValidTileCoord(tileX) && IsValidTileCoord(tileY))
        {
            return true;
        }

        tileX = 0;
        tileY = 0;
        return false;
    }

    private static bool IsValidTileCoord(int value) => value >= 0 && value <= MaxTileCoord;

    private sealed record TileFolderIdentity(int TileX, int TileY, string? MapName);

    private sealed record TileHeightCandidate(int TileX, int TileY, string NpyPath);

    [GeneratedRegex(@"^(?<x>\d{1,2})_(?<y>\d{1,2})$", RegexOptions.CultureInvariant)]
    private static partial Regex BareTileNameRegex();

    [GeneratedRegex(@"^(?<map>.+)_(?<x>\d{1,2})_(?<y>\d{1,2})$", RegexOptions.CultureInvariant)]
    private static partial Regex PrefixedTileNameRegex();
}
