using System.Globalization;
using System.Numerics;
using System.Text.RegularExpressions;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.MinimapLab;

/// <summary>
/// Summary of directly patching decoded PM4 WMO/M2 placements into a loose LK v18 ADT map directory.
/// </summary>
public sealed record Pm4AdtPatchReport(
    int TotalSourceAdts,
    int PatchedTiles,
    int CopiedUnmodifiedTiles,
    int SkippedTier1Tiles,
    int MissingBaseAdtTiles,
    int AddedMddfCount,
    int AddedModfCount,
    int SuppressedTier1ConflictWmos,
    int RenumberedUniqueIds);

/// <summary>
/// Directly patches a <see cref="Pm4MatchedPlacementManifest"/> into a copy of a loose LK v18
/// ADT map directory while preserving authentic Tier 1 tiles byte-for-byte (Amendment A4) and
/// suppressing conflicting WMOs against cross-tile authentic Tier 1 WMO footprints.
/// </summary>
public static partial class Pm4AdtPlacementPatcher
{
    [GeneratedRegex(@"_(\d{1,2})_(\d{1,2})\.adt$", RegexOptions.IgnoreCase)]
    private static partial Regex AdtTileCoordsRegex();

    public static Pm4AdtPatchReport PatchMapDirectory(
        Pm4MatchedPlacementManifest manifest,
        string sourceAdtDir,
        string outputAdtDir,
        string targetMapName,
        string? authenticGuideMapDir = null,
        float duplicateRadiusYards = MapObjectTransferService.DefaultDuplicateRadiusYards,
        TextWriter? logOut = null,
        TextWriter? logErr = null)
    {
        ArgumentNullException.ThrowIfNull(manifest);
        ArgumentException.ThrowIfNullOrWhiteSpace(sourceAdtDir);
        ArgumentException.ThrowIfNullOrWhiteSpace(outputAdtDir);
        ArgumentException.ThrowIfNullOrWhiteSpace(targetMapName);

        TextWriter outLog = logOut ?? TextWriter.Null;
        TextWriter errLog = logErr ?? TextWriter.Null;

        string fullSourceDir = NormalizeDirectoryPath(sourceAdtDir);
        string fullOutputDir = NormalizeDirectoryPath(outputAdtDir);
        string? fullGuideDir = !string.IsNullOrWhiteSpace(authenticGuideMapDir)
            ? NormalizeDirectoryPath(authenticGuideMapDir)
            : null;

        if (!Directory.Exists(fullSourceDir))
            throw new DirectoryNotFoundException($"Source ADT directory not found: '{fullSourceDir}'.");

        if (string.Equals(fullOutputDir, fullSourceDir, StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException("--patch-out-dir must differ from --patch-adt-dir so source ADTs are never mutated in place.", nameof(outputAdtDir));

        if (fullGuideDir is not null && string.Equals(fullOutputDir, fullGuideDir, StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException("--patch-out-dir must differ from --guide-map-dir so authentic Tier 1 ADTs are never mutated in place.", nameof(outputAdtDir));

        Directory.CreateDirectory(fullOutputDir);
        CopyMapMetadataFiles(fullSourceDir, fullOutputDir, targetMapName);

        HashSet<(int X, int Y)> authenticTier1Coords = [];
        Dictionary<(int TileX, int TileY), List<(Vector3 Min, Vector3 Max)>>? protectedWmoBounds = null;
        if (fullGuideDir is not null && Directory.Exists(fullGuideDir))
        {
            Dictionary<(int X, int Y), string> guideAdts = IndexRootAdts(fullGuideDir);
            foreach ((var coord, string path) in guideAdts)
            {
                if (IsNonEmptyFile(path))
                    authenticTier1Coords.Add(coord);
            }

            protectedWmoBounds = MapObjectTransferService.LoadAuthenticWmoBoundsByTouchedTile(fullGuideDir, targetMapName);
        }

        Dictionary<(int X, int Y), string> sourceAdtsByCoord = IndexRootAdts(fullSourceDir);
        Dictionary<(int X, int Y), LkAdtData> adtsToWrite = [];
        Dictionary<(int X, int Y), TileObjectPlacements> allPlacementsForIds = [];

        int skippedTier1Tiles = 0;
        int missingBaseAdtTiles = 0;
        int addedMddfCount = 0;
        int addedModfCount = 0;
        int suppressedTier1ConflictWmos = 0;

        foreach (IGrouping<(int TileX, int TileY), Pm4MatchedPlacementEntry> group in manifest.Entries
            .GroupBy(static e => (e.TileX, e.TileY))
            .OrderBy(static g => g.Key.TileY)
            .ThenBy(static g => g.Key.TileX))
        {
            (int X, int Y) coord = group.Key;
            if (authenticTier1Coords.Contains(coord))
            {
                skippedTier1Tiles++;
                outLog.WriteLine($"  [SKIP Tier-1] {targetMapName}_{coord.X}_{coord.Y}: authentic tile preserved verbatim (Amendment A4).");
                continue;
            }

            if (!sourceAdtsByCoord.TryGetValue(coord, out string? srcPath))
            {
                missingBaseAdtTiles++;
                errLog.WriteLine($"  [WARN] Missing base ADT for decoded tile ({coord.X}, {coord.Y}) in '{fullSourceDir}'.");
                continue;
            }

            byte[] rootBytes = File.ReadAllBytes(srcPath);
            LkAdtData adt = LkAdtReader.Read(rootBytes, tex0Bytes: null, obj0Bytes: null, coord.X, coord.Y);
            TileObjectPlacements? existing = ExtractExistingPlacements(adt, "BaseAdt");

            List<(Vector3 Min, Vector3 Max)>? tileProtected = null;
            protectedWmoBounds?.TryGetValue(coord, out tileProtected);

            List<Pm4MatchedPlacementEntry> tileEntries = group.ToList();
            TileObjectPlacements merged = MapObjectTransferService.MergePm4Placements(
                existing,
                tileEntries,
                duplicateRadiusYards,
                tileProtected,
                out int tileSuppressed);
            suppressedTier1ConflictWmos += tileSuppressed;

            int beforeMddf = existing?.ModelPlacements.Count ?? 0;
            int beforeModf = existing?.WorldModelPlacements.Count ?? 0;
            addedMddfCount += Math.Max(0, merged.ModelPlacements.Count - beforeMddf);
            addedModfCount += Math.Max(0, merged.WorldModelPlacements.Count - beforeModf);

            adtsToWrite[coord] = adt;
            allPlacementsForIds[coord] = merged;
        }

        // Reserve authentic Tier 1 UniqueIDs so newly injected PM4 placements never collide with them.
        foreach ((int X, int Y) coord in authenticTier1Coords)
        {
            if (!sourceAdtsByCoord.TryGetValue(coord, out string? srcPath))
                continue;

            try
            {
                byte[] rootBytes = File.ReadAllBytes(srcPath);
                LkAdtData tier1Adt = LkAdtReader.Read(rootBytes, tex0Bytes: null, obj0Bytes: null, coord.X, coord.Y);
                TileObjectPlacements? tier1Placements = ExtractExistingPlacements(tier1Adt, "Tier1_Authored");
                if (tier1Placements is not null)
                    allPlacementsForIds[coord] = tier1Placements;
            }
            catch (Exception ex) when (ex is IOException or InvalidDataException or NotSupportedException)
            {
                errLog.WriteLine($"  [WARN] Could not inspect Tier 1 IDs in '{Path.GetFileName(srcPath)}': {ex.Message}");
            }
        }

        int renumberedUniqueIds = adtsToWrite.Count > 0
            ? MapObjectTransferService.RenumberMapWideUniqueIds(allPlacementsForIds)
            : 0;

        int patchedTiles = 0;
        foreach ((var coord, LkAdtData adt) in adtsToWrite.OrderBy(static kv => kv.Key.Y).ThenBy(static kv => kv.Key.X))
        {
            LkAdtData patched = MapObjectTransferService.AttachPlacementsToAdt(adt, allPlacementsForIds[coord]);
            string outPath = Path.Combine(fullOutputDir, $"{targetMapName}_{coord.X}_{coord.Y}.adt");
            LkAdtWriter.Write(outPath, patched, MapConversionTargetFormat.LkAdtV18);
            patchedTiles++;
        }

        int copiedUnmodifiedTiles = 0;
        foreach ((var coord, string srcPath) in sourceAdtsByCoord.OrderBy(static kv => kv.Key.Y).ThenBy(static kv => kv.Key.X))
        {
            if (adtsToWrite.ContainsKey(coord))
                continue;

            string destPath = Path.Combine(fullOutputDir, Path.GetFileName(srcPath));
            File.Copy(srcPath, destPath, overwrite: true);
            copiedUnmodifiedTiles++;
        }

        CopySplitCompanionAdts(fullSourceDir, fullOutputDir, adtsToWrite.Keys);

        return new Pm4AdtPatchReport(
            TotalSourceAdts: sourceAdtsByCoord.Count,
            PatchedTiles: patchedTiles,
            CopiedUnmodifiedTiles: copiedUnmodifiedTiles,
            SkippedTier1Tiles: skippedTier1Tiles,
            MissingBaseAdtTiles: missingBaseAdtTiles,
            AddedMddfCount: addedMddfCount,
            AddedModfCount: addedModfCount,
            SuppressedTier1ConflictWmos: suppressedTier1ConflictWmos,
            RenumberedUniqueIds: renumberedUniqueIds);
    }

    private static void CopyMapMetadataFiles(string sourceDir, string outputDir, string mapName)
    {
        string[] wantedNames = [$"{mapName}.wdt", $"{mapName}.wdl"];
        foreach (string file in Directory.EnumerateFiles(sourceDir, "*", SearchOption.TopDirectoryOnly))
        {
            string fileName = Path.GetFileName(file);
            string ext = Path.GetExtension(fileName);
            bool isMetadata = wantedNames.Any(w => string.Equals(w, fileName, StringComparison.OrdinalIgnoreCase));
            bool isOverlay = string.Equals(ext, ".pm4", StringComparison.OrdinalIgnoreCase)
                || string.Equals(ext, ".wlw", StringComparison.OrdinalIgnoreCase)
                || string.Equals(ext, ".wlm", StringComparison.OrdinalIgnoreCase)
                || string.Equals(ext, ".wlq", StringComparison.OrdinalIgnoreCase);

            if (isMetadata || isOverlay)
                File.Copy(file, Path.Combine(outputDir, fileName), overwrite: true);
        }
    }

    private static void CopySplitCompanionAdts(
        string sourceDir,
        string outputDir,
        IEnumerable<(int X, int Y)> rewrittenCoords)
    {
        HashSet<(int X, int Y)> rewritten = rewrittenCoords.ToHashSet();
        foreach (string file in Directory.EnumerateFiles(sourceDir, "*.adt", SearchOption.TopDirectoryOnly))
        {
            string stem = Path.GetFileNameWithoutExtension(file);
            if (!IsSplitCompanionStem(stem))
                continue;

            if (TryParseSplitCompanionCoords(stem, out int x, out int y) && rewritten.Contains((x, y)))
                continue;

            File.Copy(file, Path.Combine(outputDir, Path.GetFileName(file)), overwrite: true);
        }
    }

    private static bool TryParseSplitCompanionCoords(string stem, out int x, out int y)
    {
        string[] suffixes = ["_tex0", "_tex1", "_obj0", "_obj1", "_lod"];
        foreach (string suffix in suffixes)
        {
            if (stem.EndsWith(suffix, StringComparison.OrdinalIgnoreCase))
            {
                string trimmed = stem[..^suffix.Length] + ".adt";
                Match m = AdtTileCoordsRegex().Match(trimmed);
                if (m.Success &&
                    int.TryParse(m.Groups[1].Value, NumberStyles.Integer, CultureInfo.InvariantCulture, out x) &&
                    int.TryParse(m.Groups[2].Value, NumberStyles.Integer, CultureInfo.InvariantCulture, out y) &&
                    (uint)x < 64u && (uint)y < 64u)
                {
                    return true;
                }
                break;
            }
        }

        x = 0;
        y = 0;
        return false;
    }

    private static TileObjectPlacements? ExtractExistingPlacements(LkAdtData adt, string sourceTag)
    {
        if (adt.ModelPlacements.Count == 0 && adt.WorldModelPlacements.Count == 0)
            return null;

        return new TileObjectPlacements(
            [.. adt.ModelNames],
            [.. adt.WorldModelNames],
            [.. adt.ModelPlacements],
            [.. adt.WorldModelPlacements],
            sourceTag);
    }

    private static Dictionary<(int X, int Y), string> IndexRootAdts(string directory)
    {
        Dictionary<(int X, int Y), string> result = [];
        string[] files = Directory.GetFiles(directory, "*.adt", SearchOption.TopDirectoryOnly);
        Array.Sort(files, StringComparer.OrdinalIgnoreCase);

        foreach (string file in files)
        {
            string stem = Path.GetFileNameWithoutExtension(file);
            if (IsSplitCompanionStem(stem))
                continue;

            Match match = AdtTileCoordsRegex().Match(Path.GetFileName(file));
            if (!match.Success)
                continue;

            if (!int.TryParse(match.Groups[1].Value, NumberStyles.Integer, CultureInfo.InvariantCulture, out int x) ||
                !int.TryParse(match.Groups[2].Value, NumberStyles.Integer, CultureInfo.InvariantCulture, out int y) ||
                (uint)x >= 64u || (uint)y >= 64u)
            {
                continue;
            }

            result.TryAdd((x, y), file);
        }

        return result;
    }

    private static bool IsSplitCompanionStem(string stem) =>
        stem.EndsWith("_tex0", StringComparison.OrdinalIgnoreCase) ||
        stem.EndsWith("_tex1", StringComparison.OrdinalIgnoreCase) ||
        stem.EndsWith("_obj0", StringComparison.OrdinalIgnoreCase) ||
        stem.EndsWith("_obj1", StringComparison.OrdinalIgnoreCase) ||
        stem.EndsWith("_lod", StringComparison.OrdinalIgnoreCase);

    private static bool IsNonEmptyFile(string path) =>
        File.Exists(path) && new FileInfo(path).Length > 0;

    private static string NormalizeDirectoryPath(string path) =>
        Path.GetFullPath(path).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
}
