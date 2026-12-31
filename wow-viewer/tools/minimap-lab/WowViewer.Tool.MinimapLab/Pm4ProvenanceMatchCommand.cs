using System.Globalization;
using System.Numerics;
using System.Text.Json;
using System.Text.RegularExpressions;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.PM4.Mastering;
using WowViewer.Core.PM4.Matching;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Tool.MinimapLab;

/// <summary>
/// <c>decode-pm4-objects</c>: matches provenance-tagged donor WMO/M2 templates against target
/// PM4 surface geometry using rigid D4 alignments (or rigid yaw sweep for reflected matches),
/// emitting a <see cref="Pm4MatchedPlacementManifest"/> consumable by
/// <c>build-map --pm4-placements</c>. Refuses to overwrite authentic Tier 1 tiles when
/// <c>--apply-to-map-dir</c> is supplied (Amendment A4).
/// </summary>
public static partial class Pm4ProvenanceMatchCommand
{
    private const float DedupRadiusYards = 4.0f;

    private static readonly JsonSerializerOptions WriteJsonOptions = new()
    {
        WriteIndented = true,
    };

    private static readonly JsonSerializerOptions ReadJsonOptions = new()
    {
        PropertyNameCaseInsensitive = true,
        IncludeFields = true,
    };

    [GeneratedRegex(@"_(\d{1,2})_(\d{1,2})\.pm4$", RegexOptions.IgnoreCase)]
    private static partial Regex Pm4TileCoordsRegex();

    [GeneratedRegex(@"_(\d{1,2})_(\d{1,2})\.adt$", RegexOptions.IgnoreCase)]
    private static partial Regex AdtTileCoordsRegex();

    public static int Run(string[] args)
    {
        string? targetPm4Dir = GetOption(args, "--target-pm4-dir");
        string? donorMatchesPath = GetOption(args, "--donor-matches");
        string? donorMapDir = GetOption(args, "--donor-map-dir");
        string? donorPm4Dir = GetOption(args, "--donor-pm4-dir");
        string? clientRoot = GetOption(args, "--client-root", "-c");
        string targetMap = GetOption(args, "--target-map") ?? "development";
        string? outManifestPath = GetOption(args, "--out", "-o");
        string? applyToMapDir = GetOption(args, "--apply-to-map-dir");
        bool allowAnyEra = HasFlag(args, "--allow-any-era");
        bool includeWmos = !HasFlag(args, "--no-wmos");
        bool includeM2s = !HasFlag(args, "--no-m2s");
        bool enableRefine7Dof = !HasFlag(args, "--no-refine-7dof");
        bool allowWmoScale = HasFlag(args, "--allow-wmo-scale");
        float minScore = ParseFloat(args, "--min-score", 0.25f);
        float maxChamfer = ParseFloat(args, "--max-chamfer", 12.0f);
        int yawSteps = ParsePositiveInt(args, "--yaw-steps", 24);

        if (string.IsNullOrWhiteSpace(targetPm4Dir) || string.IsNullOrWhiteSpace(outManifestPath))
        {
            Console.Error.WriteLine(
                "Error: 'decode-pm4-objects' requires --target-pm4-dir <dir> and --out <manifest.json>.");
            return 2;
        }

        if (string.IsNullOrWhiteSpace(donorMapDir) && string.IsNullOrWhiteSpace(donorPm4Dir))
        {
            Console.Error.WriteLine(
                "Error: 'decode-pm4-objects' requires either --donor-map-dir <dir> or --donor-pm4-dir <dir>.");
            return 2;
        }

        if (!allowAnyEra)
        {
            if (RejectIfForbiddenEra(donorMapDir, "--donor-map-dir") ||
                RejectIfForbiddenEra(donorPm4Dir, "--donor-pm4-dir") ||
                RejectIfForbiddenEra(clientRoot, "--client-root"))
            {
                return 2;
            }
        }

        string fullTargetDir = Path.GetFullPath(targetPm4Dir);
        if (!Directory.Exists(fullTargetDir))
        {
            Console.Error.WriteLine($"Error: target PM4 directory not found: '{fullTargetDir}'.");
            return 2;
        }

        string fullOutPath = Path.GetFullPath(outManifestPath);
        string? outDir = Path.GetDirectoryName(fullOutPath);
        if (!string.IsNullOrEmpty(outDir))
            Directory.CreateDirectory(outDir);

        Dictionary<(int X, int Y), Pm4ResearchDocument> targetDocs = LoadTargetPm4Documents(fullTargetDir);
        Dictionary<(int X, int Y), Pm4MprrTileFeatures?> targetFeatures = new();
        foreach ((var coord, Pm4ResearchDocument doc) in targetDocs)
            targetFeatures[coord] = ExtractMprrFeatures(doc, targetMap, coord.X, coord.Y);

        Dictionary<(int X, int Y), List<DonorAlignment>> alignmentsByTarget = new();
        if (!string.IsNullOrWhiteSpace(donorMatchesPath))
        {
            string fullMatchesPath = Path.GetFullPath(donorMatchesPath);
            if (!File.Exists(fullMatchesPath))
            {
                Console.Error.WriteLine($"Error: donor matches file not found: '{fullMatchesPath}'.");
                return 2;
            }

            alignmentsByTarget = LoadDonorAlignments(fullMatchesPath);
        }

        Dictionary<(int X, int Y), LoadedDonorTile> donorTiles;
        if (!string.IsNullOrWhiteSpace(donorPm4Dir))
        {
            string fullDonorPm4Dir = Path.GetFullPath(donorPm4Dir);
            if (!Directory.Exists(fullDonorPm4Dir))
            {
                Console.Error.WriteLine($"Error: donor PM4 directory not found: '{fullDonorPm4Dir}'.");
                return 2;
            }

            donorTiles = LoadPreMasteredDonorTiles(fullDonorPm4Dir);
        }
        else
        {
            string fullDonorMapDir = Path.GetFullPath(donorMapDir!);
            if (!Directory.Exists(fullDonorMapDir))
            {
                Console.Error.WriteLine($"Error: donor map directory not found: '{fullDonorMapDir}'.");
                return 2;
            }

            string cacheDir = Path.Combine(outDir ?? fullOutPath, ".donor-master-cache");
            HashSet<(int X, int Y)>? neededCoords = alignmentsByTarget.Count > 0
                ? alignmentsByTarget.Values.SelectMany(static list => list).Select(static a => (a.DonorTileX, a.DonorTileY)).ToHashSet()
                : null;

            donorTiles = MasterDonorAdts(fullDonorMapDir, clientRoot, cacheDir, neededCoords);
        }

        Pm4ProvenanceMatchOptions matchOptions = new(
            MaxChamferDistanceYards: maxChamfer,
            MinScore: minScore,
            DedupRadiusYards: DedupRadiusYards,
            YawSweepSteps: yawSteps,
            IncludeWmos: includeWmos,
            IncludeM2s: includeM2s,
            EnableExact7DofRefinement: enableRefine7Dof,
            AllowM2ScaleRefinement: true,
            AllowWmoScaleRefinement: allowWmoScale);

        List<Pm4MatchedPlacementEntry> allEntries = [];
        List<float> refinedRmsValues = [];
        int matchedTargetTiles = 0;
        int refinedCount = 0;
        int exactVertexSum = 0;

        foreach ((var targetCoord, Pm4ResearchDocument targetDoc) in targetDocs.OrderBy(static kv => kv.Key.Y).ThenBy(static kv => kv.Key.X))
        {
            targetFeatures.TryGetValue(targetCoord, out Pm4MprrTileFeatures? targetMprr);
            List<Pm4ProvenancePlacementMatch> tileMatches = [];

            if (alignmentsByTarget.TryGetValue(targetCoord, out List<DonorAlignment>? alignments) && alignments.Count > 0)
            {
                foreach (DonorAlignment alignment in alignments)
                {
                    if (!donorTiles.TryGetValue((alignment.DonorTileX, alignment.DonorTileY), out LoadedDonorTile? donor))
                        continue;

                    string sourceTag = $"mprr-provenance:{alignment.DonorMap}:{alignment.DonorTileX}_{alignment.DonorTileY}:{alignment.Transform}";
                    IReadOnlyList<Pm4ProvenancePlacementMatch> hits = Pm4ProvenanceObjectMatcher.MatchAgainstTargetTile(
                        donor.Templates,
                        targetDoc,
                        targetCoord.X,
                        targetCoord.Y,
                        alignment.Transform,
                        targetMprr,
                        matchOptions,
                        sourceTag);
                    tileMatches.AddRange(hits);
                }
            }
            else if (alignmentsByTarget.Count == 0)
            {
                foreach (LoadedDonorTile donor in donorTiles.Values)
                {
                    string sourceTag = $"mprr-provenance:{donor.MapName}:{donor.TileX}_{donor.TileY}:Rot0";
                    IReadOnlyList<Pm4ProvenancePlacementMatch> hits = Pm4ProvenanceObjectMatcher.MatchAgainstTargetTile(
                        donor.Templates,
                        targetDoc,
                        targetCoord.X,
                        targetCoord.Y,
                        Pm4D4Transform.Rot0,
                        targetMprr,
                        matchOptions,
                        sourceTag);
                    tileMatches.AddRange(hits);
                }
            }

            List<Pm4ProvenancePlacementMatch> deduped = DeduplicateTileMatches(tileMatches, DedupRadiusYards);
            if (deduped.Count > 0)
                matchedTargetTiles++;

            foreach (Pm4ProvenancePlacementMatch m in deduped)
            {
                if (m.Refined7Dof)
                {
                    refinedCount++;
                    exactVertexSum += m.ExactVertexMatchCount;
                    if (float.IsFinite(m.RefinedRmsErrorYards))
                        refinedRmsValues.Add(m.RefinedRmsErrorYards);
                }

                allEntries.Add(new Pm4MatchedPlacementEntry(
                    TileX: m.TargetTileX,
                    TileY: m.TargetTileY,
                    ModelPath: m.ModelPath,
                    AssetKind: m.AssetKind,
                    PositionX: m.MatchedPosition.X,
                    PositionY: m.MatchedPosition.Y,
                    PositionZ: m.MatchedPosition.Z,
                    RotationX: m.MatchedRotationDegrees.X,
                    RotationY: m.MatchedRotationDegrees.Y,
                    RotationZ: m.MatchedRotationDegrees.Z,
                    Scale: m.Scale,
                    BoundsMinX: m.MatchedBoundsMin.X,
                    BoundsMinY: m.MatchedBoundsMin.Y,
                    BoundsMinZ: m.MatchedBoundsMin.Z,
                    BoundsMaxX: m.MatchedBoundsMax.X,
                    BoundsMaxY: m.MatchedBoundsMax.Y,
                    BoundsMaxZ: m.MatchedBoundsMax.Z,
                    Score: m.Score));
            }
        }

        Pm4MatchedPlacementManifest manifest = new(
            TargetMap: targetMap,
            TotalEntries: allEntries.Count,
            Entries: allEntries);

        File.WriteAllText(fullOutPath, JsonSerializer.Serialize(manifest, WriteJsonOptions));

        int writtenPerTile = 0;
        int skippedTier1 = 0;
        if (!string.IsNullOrWhiteSpace(applyToMapDir))
        {
            string fullApplyDir = Path.GetFullPath(applyToMapDir);
            Directory.CreateDirectory(fullApplyDir);

            foreach (IGrouping<(int TileX, int TileY), Pm4MatchedPlacementEntry> group in allEntries.GroupBy(static e => (e.TileX, e.TileY)))
            {
                (int tx, int ty) = group.Key;
                if (IsAuthenticTier1Tile(fullApplyDir, targetMap, tx, ty, out string existingAdt))
                {
                    skippedTier1++;
                    Console.WriteLine($"  [SKIP Tier-1] {targetMap}_{tx}_{ty}: existing non-empty ADT '{Path.GetFileName(existingAdt)}' preserved (Amendment A4).");
                    continue;
                }

                List<Pm4MatchedPlacementEntry> tileEntries = group.ToList();
                Pm4MatchedPlacementManifest tileManifest = new(targetMap, tileEntries.Count, tileEntries);
                string tileManifestPath = Path.Combine(fullApplyDir, $"{targetMap}_{tx}_{ty}.pm4-placements.json");
                File.WriteAllText(tileManifestPath, JsonSerializer.Serialize(tileManifest, WriteJsonOptions));
                writtenPerTile++;
            }
        }

        float medianRms = 0f;
        if (refinedRmsValues.Count > 0)
        {
            refinedRmsValues.Sort();
            int mid = refinedRmsValues.Count / 2;
            medianRms = (refinedRmsValues.Count & 1) == 1
                ? refinedRmsValues[mid]
                : 0.5f * (refinedRmsValues[mid - 1] + refinedRmsValues[mid]);
        }

        Console.WriteLine(
            $"PM4 provenance match complete: targetTiles={targetDocs.Count}, donorTiles={donorTiles.Count}, " +
            $"matchedTiles={matchedTargetTiles}, placements={allEntries.Count}");
        if (enableRefine7Dof)
        {
            Console.WriteLine(
                $"  7-DOF refinement: refined={refinedCount}, exactVertices={exactVertexSum}, medianRms={medianRms:F4} yd");
        }
        Console.WriteLine($"  Wrote manifest: {fullOutPath}");
        if (!string.IsNullOrWhiteSpace(applyToMapDir))
        {
            Console.WriteLine(
                $"  Apply per-tile: written={writtenPerTile}, skippedTier1={skippedTier1}");
        }

        return 0;
    }

    private static bool RejectIfForbiddenEra(string? rawPath, string flagName)
    {
        if (string.IsNullOrWhiteSpace(rawPath))
            return false;

        string fullPath = Path.GetFullPath(rawPath);
        if (MprrDonorMatchCommand.IsForbiddenDonorEra(rawPath) || MprrDonorMatchCommand.IsForbiddenDonorEra(fullPath))
        {
            Console.Error.WriteLine(
                $"Error: Amendment A4 era guard rejected {flagName} path '{rawPath}' (3.3.5 donor roots are forbidden by default; pass --allow-any-era to override).");
            return true;
        }

        return false;
    }

    private static bool IsAuthenticTier1Tile(
        string mapDir,
        string mapName,
        int tileX,
        int tileY,
        out string existingAdtPath)
    {
        string unpadded = Path.Combine(mapDir, $"{mapName}_{tileX}_{tileY}.adt");
        if (IsNonEmptyFile(unpadded))
        {
            existingAdtPath = unpadded;
            return true;
        }

        string padded = Path.Combine(mapDir, $"{mapName}_{tileX:D2}_{tileY:D2}.adt");
        if (IsNonEmptyFile(padded))
        {
            existingAdtPath = padded;
            return true;
        }

        existingAdtPath = string.Empty;
        return false;
    }

    private static bool IsNonEmptyFile(string path) =>
        File.Exists(path) && new FileInfo(path).Length > 0;

    private static Dictionary<(int X, int Y), Pm4ResearchDocument> LoadTargetPm4Documents(string dir)
    {
        Dictionary<(int X, int Y), Pm4ResearchDocument> result = new();
        string[] files = Directory.GetFiles(dir, "*.pm4", SearchOption.TopDirectoryOnly);
        Array.Sort(files, StringComparer.OrdinalIgnoreCase);

        foreach (string file in files)
        {
            if (!TryParsePm4TileCoords(file, out int x, out int y))
                continue;

            result[(x, y)] = Pm4ResearchReader.ReadFile(file);
        }

        return result;
    }

    private static Dictionary<(int X, int Y), LoadedDonorTile> LoadPreMasteredDonorTiles(string donorPm4Dir)
    {
        Dictionary<(int X, int Y), LoadedDonorTile> result = new();
        string mapName = GetDirectoryLeafName(donorPm4Dir);
        string[] files = Directory.GetFiles(donorPm4Dir, "*.pm4", SearchOption.TopDirectoryOnly);
        Array.Sort(files, StringComparer.OrdinalIgnoreCase);

        foreach (string pm4Path in files)
        {
            if (!TryParsePm4TileCoords(pm4Path, out int tileX, out int tileY))
                continue;

            string provPath = pm4Path + ".provenance.json";
            if (!File.Exists(provPath))
                continue;

            List<Pm4SurfaceProvenance>? provenance =
                JsonSerializer.Deserialize<List<Pm4SurfaceProvenance>>(File.ReadAllText(provPath), ReadJsonOptions);
            if (provenance is null || provenance.Count == 0)
                continue;

            Pm4ResearchDocument doc = Pm4ResearchReader.ReadFile(pm4Path);
            Pm4MprrTileFeatures? mprr = ExtractMprrFeatures(doc, mapName, tileX, tileY);
            Pm4MasteredTile mastered = WrapResearchDocWithProvenance(doc, tileX, tileY, provenance);
            IReadOnlyList<Pm4ProvenanceTemplate> templates = Pm4ProvenanceObjectMatcher.ExtractTemplates(mastered, mprr);
            if (templates.Count == 0)
                continue;

            result[(tileX, tileY)] = new LoadedDonorTile(mapName, tileX, tileY, templates);
        }

        return result;
    }

    private static Dictionary<(int X, int Y), LoadedDonorTile> MasterDonorAdts(
        string donorMapDir,
        string? clientRoot,
        string cacheDir,
        HashSet<(int X, int Y)>? neededCoords)
    {
        Dictionary<(int X, int Y), LoadedDonorTile> result = new();
        Directory.CreateDirectory(cacheDir);
        string mapName = GetDirectoryLeafName(donorMapDir);

        using ViewerClientSession? session = !string.IsNullOrWhiteSpace(clientRoot)
            ? new ViewerClientSession(clientRoot)
            : null;

        Pm4MasteringOptions options = new(
            MprrOnly: false,
            GeneratePd4: false,
            IncludeM2Hulls: true,
            WalkableNormalZ: Pm4TitiPlacementMath.WalkableNormalZ);

        string[] adtFiles = Directory.GetFiles(donorMapDir, "*.adt", SearchOption.TopDirectoryOnly);
        Array.Sort(adtFiles, StringComparer.OrdinalIgnoreCase);

        foreach (string adtPath in adtFiles)
        {
            string stem = Path.GetFileNameWithoutExtension(adtPath);
            if (stem.EndsWith("_tex0", StringComparison.OrdinalIgnoreCase) ||
                stem.EndsWith("_tex1", StringComparison.OrdinalIgnoreCase) ||
                stem.EndsWith("_obj0", StringComparison.OrdinalIgnoreCase) ||
                stem.EndsWith("_obj1", StringComparison.OrdinalIgnoreCase) ||
                stem.EndsWith("_lod", StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            if (!TryParseAdtTileCoords(adtPath, out int tileX, out int tileY))
                continue;

            if (neededCoords is not null && !neededCoords.Contains((tileX, tileY)))
                continue;

            string outPm4Path = Path.Combine(cacheDir, $"{mapName}_{tileX:D2}_{tileY:D2}.pm4");
            Pm4TileMasteringResult masteredResult = Pm4MapMasteringService.MasterTileFromAdt(
                adtPath,
                tileX,
                tileY,
                options,
                outPm4Path,
                session?.Catalog,
                pd4OutputDir: null,
                destructibles: null,
                writeProvenanceJson: false);

            if (masteredResult.Provenance.Count == 0 || !File.Exists(outPm4Path))
                continue;

            Pm4ResearchDocument doc = Pm4ResearchReader.ReadFile(outPm4Path);
            Pm4MprrTileFeatures? mprr = ExtractMprrFeatures(doc, mapName, tileX, tileY);
            Pm4MasteredTile mastered = WrapResearchDocWithProvenance(doc, tileX, tileY, masteredResult.Provenance);
            IReadOnlyList<Pm4ProvenanceTemplate> templates = Pm4ProvenanceObjectMatcher.ExtractTemplates(mastered, mprr);
            if (templates.Count == 0)
                continue;

            result[(tileX, tileY)] = new LoadedDonorTile(mapName, tileX, tileY, templates);
        }

        return result;
    }

    private static Pm4MasteredTile WrapResearchDocWithProvenance(
        Pm4ResearchDocument doc,
        int tileX,
        int tileY,
        IReadOnlyList<Pm4SurfaceProvenance> provenance)
    {
        List<Pm4GenerationMsur> msurList = new(doc.KnownChunks.Msur.Count);
        foreach (Pm4MsurEntry entry in doc.KnownChunks.Msur)
        {
            msurList.Add(new Pm4GenerationMsur(
                entry.GroupKey,
                entry.IndexCount,
                entry.AttributeMask,
                entry.Padding,
                entry.Normal,
                entry.Height,
                entry.MsviFirstIndex,
                entry._0x18,
                entry.PackedParams));
        }

        return new Pm4MasteredTile(
            Version: doc.Version,
            TileFileX: tileX,
            TileFileY: tileY,
            Mshd: new Pm4GenerationMshd(0, 0, 0, 0, 0, 0, 0, 0),
            Mprl: [],
            Mprr: [],
            DestructibleBuildings: [],
            Mspv: doc.KnownChunks.Mspv,
            Mspi: doc.KnownChunks.Mspi,
            Mscn: doc.KnownChunks.Mscn,
            Mslk: [],
            Msvt: doc.KnownChunks.Msvt,
            Msvi: doc.KnownChunks.Msvi,
            Msur: msurList,
            Mdos: [],
            Mdsf: [],
            Provenance: provenance);
    }

    private static Pm4MprrTileFeatures? ExtractMprrFeatures(
        Pm4ResearchDocument doc,
        string mapName,
        int tileX,
        int tileY)
    {
        Pm4ChunkRecord? mprrChunk = doc.Chunks.FirstOrDefault(static c => c.Signature == "MPRR");
        if (mprrChunk is null || mprrChunk.Payload.Length == 0)
            return null;

        IReadOnlyList<MprrBlock16> blocks = Pm4MprrAnalyzer.ParseBlocks(mprrChunk.Payload);
        return blocks.Count > 0
            ? Pm4MprrTileFeatures.FromBlocks(mapName, tileX, tileY, blocks, 64)
            : null;
    }

    private static Dictionary<(int X, int Y), List<DonorAlignment>> LoadDonorAlignments(string path)
    {
        Dictionary<(int X, int Y), List<DonorAlignment>> result = new();
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(path));
        JsonElement root = doc.RootElement;

        if (root.TryGetProperty("fine_matches", out JsonElement fineArray) &&
            fineArray.ValueKind == JsonValueKind.Array)
        {
            foreach (JsonElement item in fineArray.EnumerateArray())
            {
                if (!item.TryGetProperty("target_tile_x", out JsonElement txEl) ||
                    !item.TryGetProperty("target_tile_y", out JsonElement tyEl) ||
                    !item.TryGetProperty("donor_tile_x", out JsonElement dxEl) ||
                    !item.TryGetProperty("donor_tile_y", out JsonElement dyEl) ||
                    !item.TryGetProperty("transform", out JsonElement trEl))
                {
                    continue;
                }

                if (!Enum.TryParse(trEl.GetString(), ignoreCase: true, out Pm4D4Transform transform))
                    transform = Pm4D4Transform.Rot0;

                string donorMap = item.TryGetProperty("donor_map", out JsonElement dmEl)
                    ? dmEl.GetString() ?? "donor"
                    : "donor";
                float score = item.TryGetProperty("score", out JsonElement sEl) ? sEl.GetSingle() : 0f;

                (int tx, int ty) key = (txEl.GetInt32(), tyEl.GetInt32());
                if (!result.TryGetValue(key, out List<DonorAlignment>? list))
                    result[key] = list = [];

                list.Add(new DonorAlignment(donorMap, dxEl.GetInt32(), dyEl.GetInt32(), transform, score));
            }
        }

        foreach (List<DonorAlignment> list in result.Values)
            list.Sort(static (a, b) => b.Score.CompareTo(a.Score));

        return result;
    }

    private static List<Pm4ProvenancePlacementMatch> DeduplicateTileMatches(
        List<Pm4ProvenancePlacementMatch> matches,
        float dedupRadiusYards)
    {
        if (matches.Count <= 1)
            return matches;

        matches.Sort(static (a, b) =>
        {
            int c = b.Score.CompareTo(a.Score);
            if (c != 0) return c;
            return a.ChamferDistanceYards.CompareTo(b.ChamferDistanceYards);
        });

        float radiusSq = dedupRadiusYards * dedupRadiusYards;
        List<Pm4ProvenancePlacementMatch> kept = new(matches.Count);
        foreach (Pm4ProvenancePlacementMatch m in matches)
        {
            bool dup = false;
            for (int i = 0; i < kept.Count; i++)
            {
                Pm4ProvenancePlacementMatch k = kept[i];
                if (string.Equals(k.AssetKind, m.AssetKind, StringComparison.OrdinalIgnoreCase) &&
                    string.Equals(k.ModelPath, m.ModelPath, StringComparison.OrdinalIgnoreCase) &&
                    Vector3.DistanceSquared(k.MatchedPosition, m.MatchedPosition) <= radiusSq)
                {
                    dup = true;
                    break;
                }
            }

            if (!dup)
                kept.Add(m);
        }

        return kept;
    }

    private static string GetDirectoryLeafName(string dir)
    {
        string trimmed = dir.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        string leaf = Path.GetFileName(trimmed);
        return string.IsNullOrWhiteSpace(leaf) ? "donor" : leaf;
    }

    private static bool TryParsePm4TileCoords(string path, out int tileX, out int tileY)
    {
        Match match = Pm4TileCoordsRegex().Match(Path.GetFileName(path));
        if (match.Success &&
            int.TryParse(match.Groups[1].Value, NumberStyles.Integer, CultureInfo.InvariantCulture, out tileX) &&
            int.TryParse(match.Groups[2].Value, NumberStyles.Integer, CultureInfo.InvariantCulture, out tileY) &&
            (uint)tileX < 64u && (uint)tileY < 64u)
        {
            return true;
        }

        tileX = 0;
        tileY = 0;
        return false;
    }

    private static bool TryParseAdtTileCoords(string path, out int tileX, out int tileY)
    {
        Match match = AdtTileCoordsRegex().Match(Path.GetFileName(path));
        if (match.Success &&
            int.TryParse(match.Groups[1].Value, NumberStyles.Integer, CultureInfo.InvariantCulture, out tileX) &&
            int.TryParse(match.Groups[2].Value, NumberStyles.Integer, CultureInfo.InvariantCulture, out tileY) &&
            (uint)tileX < 64u && (uint)tileY < 64u)
        {
            return true;
        }

        tileX = 0;
        tileY = 0;
        return false;
    }

    private static bool HasFlag(string[] args, string flag) =>
        args.Any(a => string.Equals(a, flag, StringComparison.OrdinalIgnoreCase));

    private static int ParsePositiveInt(string[] args, string name, int defaultValue)
    {
        string? raw = GetOption(args, name);
        if (string.IsNullOrWhiteSpace(raw))
            return defaultValue;
        if (!int.TryParse(raw, NumberStyles.Integer, CultureInfo.InvariantCulture, out int value) || value <= 0)
            throw new ArgumentException($"Option '{name}' requires a positive integer, got '{raw}'.");
        return value;
    }

    private static float ParseFloat(string[] args, string name, float defaultValue)
    {
        string? raw = GetOption(args, name);
        if (string.IsNullOrWhiteSpace(raw))
            return defaultValue;
        if (!float.TryParse(raw, NumberStyles.Float, CultureInfo.InvariantCulture, out float value) || !float.IsFinite(value))
            throw new ArgumentException($"Option '{name}' requires a finite float, got '{raw}'.");
        return value;
    }

    private static string? GetOption(string[] args, string longName, string? shortName = null)
    {
        for (int i = 0; i < args.Length; i++)
        {
            bool match = string.Equals(args[i], longName, StringComparison.OrdinalIgnoreCase) ||
                         (shortName is not null && string.Equals(args[i], shortName, StringComparison.OrdinalIgnoreCase));
            if (match && i + 1 < args.Length)
                return args[i + 1];
        }

        return null;
    }

    private sealed record DonorAlignment(
        string DonorMap,
        int DonorTileX,
        int DonorTileY,
        Pm4D4Transform Transform,
        float Score);

    private sealed record LoadedDonorTile(
        string MapName,
        int TileX,
        int TileY,
        IReadOnlyList<Pm4ProvenanceTemplate> Templates);
}
