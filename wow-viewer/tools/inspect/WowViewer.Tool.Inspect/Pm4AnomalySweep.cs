using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Read-only sweep of PM4 data that does not match other data: unparsed chunks, empty files,
/// cross-tile links to missing tiles, destructible-building field semantics, and placement-Z
/// values with no companion ADT placement.
/// </summary>
public static class Pm4AnomalySweep
{
    public static Pm4AnomalyReport AnalyzeDirectory(string pm4Directory, string? adtDirectory = null, int maxFiles = 0)
    {
        string resolvedPm4 = Pm4CoordinateService.ResolveMapDirectory(pm4Directory);
        var files = Directory
            .EnumerateFiles(resolvedPm4, "*.pm4", SearchOption.TopDirectoryOnly)
            .OrderBy(Path.GetFileName)
            .ToList();
        if (maxFiles > 0 && files.Count > maxFiles)
            files = files.Take(maxFiles).ToList();

        var chunkCounts = new Dictionary<string, int>(StringComparer.Ordinal);
        var chunkBytes = new Dictionary<string, long>(StringComparer.Ordinal);
        var emptyFiles = new List<string>();
        var stubFiles = new List<string>();
        var diagnostics = new List<string>();

        long crossTileLinks = 0, crossTileTargetMissing = 0, crossTileTargetEmpty = 0;
        long crossTileIndexOutOfRange = 0, crossTileReciprocal = 0;
        var missingTargets = new Dictionary<string, int>(StringComparer.Ordinal);

        long mdosEntries = 0, mdosIndexFits = 0, mdosUniqueIdFits = 0;
        var mdosExamples = new List<string>();

        long placementZValues = 0, placementZMatched = 0, placementZUnmatched = 0;
        long tilesWithAdt = 0, tilesWithoutAdt = 0;
        var unmatchedZExamples = new List<string>();

        long liquidLeafTiles = 0, liquidLeafTilesWithMh2o = 0, liquidLeafTilesWithoutMh2o = 0;
        long mh2oTilesWithoutLiquidLeaves = 0, totalLiquidLeaves = 0;
        var liquidMismatchExamples = new List<string>();

        var byTile = new Dictionary<string, string>(StringComparer.Ordinal);
        var parsedCache = new Dictionary<string, Pm4ResearchDocument>(StringComparer.Ordinal);
        foreach (string path in files)
            byTile[Path.GetFileNameWithoutExtension(path)] = path;

        Pm4ResearchDocument GetParsed(string filePath)
        {
            if (!parsedCache.TryGetValue(filePath, out Pm4ResearchDocument? document))
            {
                document = Pm4ResearchReader.ReadFile(filePath);
                parsedCache[filePath] = document;
            }
            return document;
        }

        // For each (target tile, source tile) pair, the set of RefIndex values the target uses
        // to point back at the source. Built once per pair instead of scanning per link.
        var reciprocalCache = new Dictionary<(string Target, string Source), HashSet<int>>();
        HashSet<int> GetBackRefs(string targetPath, string sourceTileKey)
        {
            var key = (targetPath, sourceTileKey);
            if (!reciprocalCache.TryGetValue(key, out HashSet<int>? refs))
            {
                refs = GetParsed(targetPath).KnownChunks.Mslk
                    .Where(candidate => (candidate.LinkId >> 16) == 0xFFFF
                        && $"{candidate.LinkId & 0xFF}_{(candidate.LinkId >> 8) & 0xFF}" == sourceTileKey)
                    .Select(static candidate => (int)candidate.RefIndex)
                    .ToHashSet();
                reciprocalCache[key] = refs;
            }
            return refs;
        }

        var adtZCache = new Dictionary<(int, int), List<float>>();
        List<float> GetAdtZs(int tileX, int tileY)
        {
            var key = (tileX, tileY);
            if (adtZCache.TryGetValue(key, out List<float>? cached))
                return cached;

            var result = new List<float>();
            string baseDir = Path.GetDirectoryName(files[0]) ?? string.Empty;
            foreach (string candidate in new[]
            {
                Path.Combine(baseDir, $"development_{tileX}_{tileY}_obj0.adt"),
                Path.Combine(baseDir, $"development_{tileX}_{tileY}.adt")
            })
            {
                if (!File.Exists(candidate))
                    continue;
                try
                {
                    AdtPlacementCatalog placements = AdtPlacementReader.Read(candidate);
                    result.AddRange(placements.ModelPlacements.Select(static p => p.Position.Z));
                    result.AddRange(placements.WorldModelPlacements.Select(static p => p.Position.Z));
                }
                catch (Exception)
                {
                    // Ignore malformed companion ADTs.
                }
            }
            adtZCache[key] = result;
            return result;
        }

        foreach (string path in files)
        {
            byte[] bytes = File.ReadAllBytes(path);
            if (bytes.Length == 0)
            {
                emptyFiles.Add(Path.GetFileName(path));
                continue;
            }

            Pm4ResearchDocument doc = Pm4ResearchReader.Read(bytes, path);
            foreach (Pm4ChunkRecord chunk in doc.Chunks)
            {
                AddCount(chunkCounts, chunk.Signature);
                AddBytes(chunkBytes, chunk.Signature, chunk.Size);
            }
            diagnostics.AddRange(doc.Diagnostics);

            if (doc.KnownChunks.Mshd?.IsEmptyStubRegion == true)
                stubFiles.Add(Path.GetFileName(path));

            // MPRR liquid leaves (type byte at 0x03 has bit 0x08) vs companion MH2O.
            Pm4ChunkRecord? mprrChunk = doc.Chunks.FirstOrDefault(static c => c.Signature == "MPRR");
            int liquidLeaves = 0;
            if (mprrChunk is not null)
            {
                byte[] payload = mprrChunk.Payload;
                for (int offset = 3; offset + 13 < payload.Length; offset += 16)
                {
                    if ((payload[offset] & 0x08) != 0)
                        liquidLeaves++;
                }
            }
            totalLiquidLeaves += liquidLeaves;
            if (liquidLeaves > 0)
            {
                liquidLeafTiles++;
                string rootAdtForLiquid = Path.Combine(Path.GetDirectoryName(path) ?? string.Empty,
                    Path.GetFileNameWithoutExtension(path) + ".adt");
                bool hasMh2o = false;
                if (File.Exists(rootAdtForLiquid))
                {
                    try
                    {
                        AdtLiquidFile liquid = AdtLiquidReader.Read(rootAdtForLiquid);
                        hasMh2o = liquid.Chunks.Any(static c => c.Layers.Count > 0);
                    }
                    catch (Exception)
                    {
                        // Unreadable liquid chunk counts as absent.
                    }
                }
                if (hasMh2o)
                    liquidLeafTilesWithMh2o++;
                else
                {
                    liquidLeafTilesWithoutMh2o++;
                    if (liquidMismatchExamples.Count < 12)
                        liquidMismatchExamples.Add($"{Path.GetFileName(path)}: {liquidLeaves} liquid leaves, no MH2O");
                }
            }

            (int tileFirst, int tileSecond) = ParseTileIndices(path);
            for (int linkIndex = 0; linkIndex < doc.KnownChunks.Mslk.Count; linkIndex++)
            {
                Pm4MslkEntry link = doc.KnownChunks.Mslk[linkIndex];
                if ((link.LinkId >> 16) != 0xFFFF)
                    continue;
                int targetX = (int)(link.LinkId & 0xFF);
                int targetY = (int)((link.LinkId >> 8) & 0xFF);
                if (targetX == tileFirst && targetY == tileSecond)
                    continue;
                int sourceMsurIndex = -1;
                for (int surfaceIndex = 0; surfaceIndex < doc.KnownChunks.Msur.Count; surfaceIndex++)
                {
                    Pm4MsurEntry surface = doc.KnownChunks.Msur[surfaceIndex];
                    if (linkIndex >= surface._0x18 && linkIndex < surface._0x18 + surface._0x02)
                    {
                        sourceMsurIndex = surfaceIndex;
                        break;
                    }
                }
                crossTileLinks++;
                string targetStem = $"development_{targetX:D2}_{targetY:D2}";
                if (!byTile.TryGetValue(targetStem, out string? targetPath))
                {
                    crossTileTargetMissing++;
                    AddCount(missingTargets, $"{targetX}_{targetY}");
                    continue;
                }
                Pm4ResearchDocument target = GetParsed(targetPath);
                if (target.KnownChunks.Msur.Count == 0)
                {
                    crossTileTargetEmpty++;
                    continue;
                }
                if (link.RefIndex >= target.KnownChunks.Msur.Count)
                {
                    crossTileIndexOutOfRange++;
                    continue;
                }
                if (sourceMsurIndex >= 0
                    && GetBackRefs(targetPath, $"{tileFirst}_{tileSecond}").Contains(sourceMsurIndex))
                    crossTileReciprocal++;
            }

            Pm4MdbhEntry? mdbh = doc.KnownChunks.Mdbh;
            int buildingCount = (int)(mdbh?.DestructibleBuildingCount ?? 0);
            var mdbiIds = doc.KnownChunks.Mdbi.Select(static entry => entry.DestructibleBuildingIndex).ToHashSet();
            foreach (Pm4MdosEntry mdos in doc.KnownChunks.Mdos)
            {
                if (mdos.DestructionState == 0 && mdos.DestructibleBuildingIndex == 0)
                    continue;
                mdosEntries++;
                if (buildingCount > 0 && mdos.DestructibleBuildingIndex < buildingCount)
                    mdosIndexFits++;
                if (mdbiIds.Contains(mdos.DestructibleBuildingIndex))
                    mdosUniqueIdFits++;
                if (mdosExamples.Count < 12)
                    mdosExamples.Add($"{Path.GetFileName(path)}: word0={mdos.DestructibleBuildingIndex} state={mdos.DestructionState} mdbhCount={buildingCount} mdbi=[{string.Join(",", mdbiIds.Take(6))}]");
            }

            if (adtDirectory is null)
                continue;
            var adtZ = new List<float>();
            for (int dx = -1; dx <= 1; dx++)
            {
                for (int dy = -1; dy <= 1; dy++)
                    adtZ.AddRange(GetAdtZs(tileFirst + dx, tileSecond + dy));
            }
            if (adtZ.Count == 0)
            {
                tilesWithoutAdt++;
                continue;
            }
            tilesWithAdt++;

            foreach (Pm4MsurEntry surface in doc.KnownChunks.Msur)
            {
                if (surface._0x1C == 0)
                    continue;
                placementZValues++;
                float z = BitConverter.Int32BitsToSingle(unchecked((int)surface._0x1C));
                if (adtZ.Any(candidate => Math.Abs(candidate - z) <= 0.001f))
                    placementZMatched++;
                else
                {
                    placementZUnmatched++;
                    if (unmatchedZExamples.Count < 12)
                        unmatchedZExamples.Add($"{Path.GetFileName(path)}: z={z:F3}");
                }
            }
        }

        return new Pm4AnomalyReport(
            resolvedPm4,
            files.Count,
            chunkCounts.OrderBy(static kv => kv.Key, StringComparer.Ordinal)
                .Select(kv => new Pm4AnomalyChunk(kv.Key, kv.Value,
                    chunkBytes.TryGetValue(kv.Key, out long total) ? total : 0)).ToList(),
            emptyFiles,
            stubFiles,
            diagnostics.Distinct(StringComparer.Ordinal).Take(20).ToList(),
            crossTileLinks, crossTileTargetMissing, crossTileTargetEmpty, crossTileIndexOutOfRange, crossTileReciprocal,
            missingTargets.OrderByDescending(static kv => kv.Value).Take(12)
                .Select(static kv => new Pm4ValueFrequency(kv.Key, kv.Value)).ToList(),
            mdosEntries, mdosIndexFits, mdosUniqueIdFits, mdosExamples,
            tilesWithAdt, tilesWithoutAdt, placementZValues, placementZMatched, placementZUnmatched, unmatchedZExamples,
            liquidLeafTiles, liquidLeafTilesWithMh2o, liquidLeafTilesWithoutMh2o, totalLiquidLeaves, liquidMismatchExamples);
    }

    private static (int First, int Second) ParseTileIndices(string path)
    {
        var match = System.Text.RegularExpressions.Regex.Match(Path.GetFileNameWithoutExtension(path), @"_(\d+)_(\d+)$");
        return match.Success && int.TryParse(match.Groups[1].Value, out int first) && int.TryParse(match.Groups[2].Value, out int second)
            ? (first, second)
            : (0, 0);
    }

    private static void AddCount(Dictionary<string, int> counts, string key)
    {
        counts.TryGetValue(key, out int existing);
        counts[key] = existing + 1;
    }

    private static void AddBytes(Dictionary<string, long> bytes, string key, long value)
    {
        bytes.TryGetValue(key, out long existing);
        bytes[key] = existing + value;
    }
}

public sealed record Pm4AnomalyChunk(string Signature, int Files, long Bytes);

public sealed record Pm4AnomalyReport(
    string InputDirectory,
    int FilesScanned,
    IReadOnlyList<Pm4AnomalyChunk> Chunks,
    IReadOnlyList<string> EmptyFiles,
    IReadOnlyList<string> StubFiles,
    IReadOnlyList<string> Diagnostics,
    long CrossTileLinks,
    long CrossTileTargetMissing,
    long CrossTileTargetEmpty,
    long CrossTileIndexOutOfRange,
    long CrossTileReciprocal,
    IReadOnlyList<Pm4ValueFrequency> MissingTargets,
    long MdosEntries,
    long MdosIndexFits,
    long MdosUniqueIdFits,
    IReadOnlyList<string> MdosExamples,
    long TilesWithAdt,
    long TilesWithoutAdt,
    long PlacementZValues,
    long PlacementZMatched,
    long PlacementZUnmatched,
    IReadOnlyList<string> UnmatchedZExamples,
    long LiquidLeafTiles,
    long LiquidLeafTilesWithMh2o,
    long LiquidLeafTilesWithoutMh2o,
    long TotalLiquidLeaves,
    IReadOnlyList<string> LiquidMismatchExamples);
