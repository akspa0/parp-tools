using System.Diagnostics;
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
        IReadOnlyList<string> donorRoots = GetOptions(args, "--donor-root");
        string? donorMapName = GetOption(args, "--donor-map");
        IReadOnlyList<string> clientRoots = GetOptions(args, "--client-root", "-c");
        string? clientRoot = clientRoots.Count > 0 ? clientRoots[0] : null;
        string targetMap = GetOption(args, "--target-map") ?? "development";
        string? outManifestPath = GetOption(args, "--out", "-o");
        string? applyToMapDir = GetOption(args, "--apply-to-map-dir");
        string? patchAdtDir = GetOption(args, "--patch-adt-dir");
        string? patchOutDir = GetOption(args, "--patch-out-dir");
        string? guideMapDir = GetOption(args, "--guide-map-dir");
        string? placementsJsonPath = GetOption(args, "--placements-json");
        bool allowAnyEra = HasFlag(args, "--allow-any-era");
        bool includeWmos = !HasFlag(args, "--no-wmos");
        bool includeM2s = !HasFlag(args, "--no-m2s");
        bool enableRefine7Dof = !HasFlag(args, "--no-refine-7dof");
        bool allowWmoScale = HasFlag(args, "--allow-wmo-scale");
        float minScore = ParseFloat(args, "--min-score", 0.25f);
        float maxChamfer = ParseFloat(args, "--max-chamfer", 12.0f);
        int yawSteps = ParsePositiveInt(args, "--yaw-steps", 24);
        int defaultJobs = Math.Clamp(Environment.ProcessorCount, 1, 8);
        int jobs = ParsePositiveInt(args, "--jobs", defaultJobs);
        int topK = ParseNonNegativeInt(args, "--top-k", 0);
        float minDonorScore = ParseFloat(args, "--min-donor-score", 0f);

        if (string.IsNullOrWhiteSpace(patchAdtDir) != string.IsNullOrWhiteSpace(patchOutDir))
        {
            Console.Error.WriteLine(
                "Error: --patch-adt-dir and --patch-out-dir must be supplied together.");
            return 2;
        }

        // Fast patch-only mode from a previously decoded Pm4MatchedPlacementManifest JSON.
        if (!string.IsNullOrWhiteSpace(placementsJsonPath))
        {
            if (string.IsNullOrWhiteSpace(patchAdtDir) || string.IsNullOrWhiteSpace(patchOutDir))
            {
                Console.Error.WriteLine(
                    "Error: --placements-json requires --patch-adt-dir <dir> and --patch-out-dir <dir>.");
                return 2;
            }

            Pm4MatchedPlacementManifest loadedManifest = MapObjectTransferService.LoadPm4PlacementManifest(placementsJsonPath);
            string resolvedMapName = string.IsNullOrWhiteSpace(GetOption(args, "--target-map")) && !string.IsNullOrWhiteSpace(loadedManifest.TargetMap)
                ? loadedManifest.TargetMap
                : targetMap;
            Pm4AdtPatchReport patchOnlyReport = Pm4AdtPlacementPatcher.PatchMapDirectory(
                loadedManifest,
                patchAdtDir,
                patchOutDir,
                resolvedMapName,
                guideMapDir,
                DedupRadiusYards,
                Console.Out,
                Console.Error);
            PrintPatchReport(patchOnlyReport, Path.GetFullPath(patchOutDir));
            return 0;
        }

        if (string.IsNullOrWhiteSpace(targetPm4Dir) || string.IsNullOrWhiteSpace(outManifestPath))
        {
            Console.Error.WriteLine(
                "Error: 'decode-pm4-objects' requires --target-pm4-dir <dir> and --out <manifest.json>.");
            return 2;
        }

        if (string.IsNullOrWhiteSpace(donorMapDir) && string.IsNullOrWhiteSpace(donorPm4Dir)
            && string.IsNullOrWhiteSpace(clientRoot) && donorRoots.Count == 0)
        {
            Console.Error.WriteLine(
                "Error: 'decode-pm4-objects' requires --donor-map-dir <dir>, --donor-pm4-dir <dir>, --donor-root <dir>, or --client-root <dir> (with --donor-map <name> or --donor-matches <json>).");
            return 2;
        }

        if (string.IsNullOrWhiteSpace(donorMapDir) && string.IsNullOrWhiteSpace(donorPm4Dir)
            && string.IsNullOrWhiteSpace(donorMapName) && string.IsNullOrWhiteSpace(donorMatchesPath))
        {
            Console.Error.WriteLine(
                "Error: archive/donor-root mode requires either --donor-map <name> or --donor-matches <json>.");
            return 2;
        }

        if (!allowAnyEra)
        {
            if (RejectIfForbiddenEra(donorMapDir, "--donor-map-dir") ||
                RejectIfForbiddenEra(donorPm4Dir, "--donor-pm4-dir") ||
                donorRoots.Any(r => RejectIfForbiddenEra(r, "--donor-root")) ||
                clientRoots.Any(r => RejectIfForbiddenEra(r, "--client-root")))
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

            alignmentsByTarget = LoadDonorAlignments(fullMatchesPath, topK, minDonorScore);
        }

        Dictionary<(string MapName, int X, int Y), LoadedDonorTile> donorTiles;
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
        else if (!string.IsNullOrWhiteSpace(donorMapDir))
        {
            string fullDonorMapDir = Path.GetFullPath(donorMapDir);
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
        else
        {
            donorTiles = LoadDonorTemplatesDirectFromArchive(
                clientRoots,
                donorMapName,
                donorRoots,
                fullTargetDir,
                targetMap,
                alignmentsByTarget,
                includeWmos,
                includeM2s);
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

        List<KeyValuePair<(int X, int Y), Pm4ResearchDocument>> orderedTargets = targetDocs
            .OrderBy(static kv => kv.Key.Y)
            .ThenBy(static kv => kv.Key.X)
            .ToList();

        Console.WriteLine(
            $"Matching donor templates across {orderedTargets.Count} target PM4 tile(s) " +
            $"(donors={donorTiles.Count}, jobs={jobs}, refine7dof={enableRefine7Dof})...");
        Console.Out.Flush();

        List<Pm4ProvenancePlacementMatch>[] slotMatches = new List<Pm4ProvenancePlacementMatch>[orderedTargets.Count];
        bool allowFallbackByCoord = !string.IsNullOrWhiteSpace(donorMapName) || !string.IsNullOrWhiteSpace(donorMapDir) || !string.IsNullOrWhiteSpace(donorPm4Dir);
        int doneTargets = 0;
        int matchedSoFar = 0;
        int placementsSoFar = 0;
        object progressLock = new();

        void MatchTargetAt(int index)
        {
            ((int X, int Y) targetCoord, Pm4ResearchDocument targetDoc) = orderedTargets[index];
            targetFeatures.TryGetValue(targetCoord, out Pm4MprrTileFeatures? targetMprr);
            List<Pm4ProvenancePlacementMatch> tileMatches = [];

            if (alignmentsByTarget.TryGetValue(targetCoord, out List<DonorAlignment>? alignments) && alignments.Count > 0)
            {
                foreach (DonorAlignment alignment in alignments)
                {
                    LoadedDonorTile? donor = FindDonorTile(donorTiles, alignment.DonorMap, alignment.DonorTileX, alignment.DonorTileY, allowFallbackByCoord);
                    if (donor is null)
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
            slotMatches[index] = deduped;

            int done = Interlocked.Increment(ref doneTargets);
            int curMatched = deduped.Count > 0 ? Interlocked.Increment(ref matchedSoFar) : Volatile.Read(ref matchedSoFar);
            int curPlacements = deduped.Count > 0 ? Interlocked.Add(ref placementsSoFar, deduped.Count) : Volatile.Read(ref placementsSoFar);
            if (done == orderedTargets.Count || done % 20 == 0)
            {
                lock (progressLock)
                {
                    Console.WriteLine(
                        $"  [decode-pm4-objects] {done}/{orderedTargets.Count} target tiles (matched={curMatched}, placements={curPlacements})");
                    Console.Out.Flush();
                }
            }
        }

        if (jobs > 1 && orderedTargets.Count > 1)
            Parallel.For(0, orderedTargets.Count, new ParallelOptions { MaxDegreeOfParallelism = jobs }, MatchTargetAt);
        else
        {
            for (int i = 0; i < orderedTargets.Count; i++)
                MatchTargetAt(i);
        }

        List<Pm4MatchedPlacementEntry> allEntries = [];
        List<float> refinedRmsValues = [];
        int matchedTargetTiles = 0;
        int refinedCount = 0;
        int exactVertexSum = 0;

        for (int i = 0; i < slotMatches.Length; i++)
        {
            List<Pm4ProvenancePlacementMatch> deduped = slotMatches[i];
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

        if (!string.IsNullOrWhiteSpace(patchAdtDir) && !string.IsNullOrWhiteSpace(patchOutDir))
        {
            Console.WriteLine($"Patching LK v18 ADTs from '{Path.GetFullPath(patchAdtDir)}' -> '{Path.GetFullPath(patchOutDir)}'...");
            Console.Out.Flush();
            Pm4AdtPatchReport patchReport = Pm4AdtPlacementPatcher.PatchMapDirectory(
                manifest,
                patchAdtDir,
                patchOutDir,
                targetMap,
                guideMapDir,
                DedupRadiusYards,
                Console.Out,
                Console.Error);
            PrintPatchReport(patchReport, Path.GetFullPath(patchOutDir));
        }

        return 0;
    }

    private static void PrintPatchReport(Pm4AdtPatchReport report, string fullOutDir)
    {
        Console.WriteLine(
            $"Patched LK v18 ADTs: patched={report.PatchedTiles}, copiedUnmodified={report.CopiedUnmodifiedTiles}, " +
            $"skippedTier1={report.SkippedTier1Tiles}, missingBase={report.MissingBaseAdtTiles}, " +
            $"addedModf={report.AddedModfCount}, addedMddf={report.AddedMddfCount}, " +
            $"suppressedConflicts={report.SuppressedTier1ConflictWmos}, renumberedIds={report.RenumberedUniqueIds}, " +
            $"out={fullOutDir}");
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

    private static Dictionary<(string MapName, int X, int Y), LoadedDonorTile> LoadPreMasteredDonorTiles(string donorPm4Dir)
    {
        Dictionary<(string MapName, int X, int Y), LoadedDonorTile> result = new(DonorTileKeyComparer.Instance);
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

            result[(mapName, tileX, tileY)] = new LoadedDonorTile(mapName, tileX, tileY, templates);
        }

        return result;
    }

    private static Dictionary<(string MapName, int X, int Y), LoadedDonorTile> MasterDonorAdts(
        string donorMapDir,
        string? clientRoot,
        string cacheDir,
        HashSet<(int X, int Y)>? neededCoords)
    {
        Dictionary<(string MapName, int X, int Y), LoadedDonorTile> result = new(DonorTileKeyComparer.Instance);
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

            result[(mapName, tileX, tileY)] = new LoadedDonorTile(mapName, tileX, tileY, templates);
        }

        return result;
    }

    private static Dictionary<(string MapName, int X, int Y), LoadedDonorTile> LoadDonorTemplatesDirectFromArchive(
        IReadOnlyList<string> clientRoots,
        string? explicitDonorMap,
        IReadOnlyList<string> donorRoots,
        string targetPm4Dir,
        string targetMap,
        Dictionary<(int X, int Y), List<DonorAlignment>> alignmentsByTarget,
        bool includeWmos,
        bool includeM2s)
    {
        Dictionary<(string MapName, int X, int Y), LoadedDonorTile> combined = new(DonorTileKeyComparer.Instance);
        List<string> fullDonorRoots = donorRoots
            .Where(static r => !string.IsNullOrWhiteSpace(r))
            .Select(Path.GetFullPath)
            .ToList();

        List<(string MapName, HashSet<(int X, int Y)>? Coords)> work = [];
        if (!string.IsNullOrWhiteSpace(explicitDonorMap))
        {
            HashSet<(int X, int Y)>? neededCoords = alignmentsByTarget.Count > 0
                ? alignmentsByTarget.Values.SelectMany(static list => list).Select(static a => (a.DonorTileX, a.DonorTileY)).ToHashSet()
                : null;
            work.Add((explicitDonorMap.Trim(), neededCoords));
        }
        else
        {
            foreach (IGrouping<string, DonorAlignment> mapGroup in alignmentsByTarget.Values
                .SelectMany(static list => list)
                .GroupBy(static a => a.DonorMap, StringComparer.OrdinalIgnoreCase)
                .OrderBy(static g => g.Key, StringComparer.OrdinalIgnoreCase))
            {
                work.Add((mapGroup.Key, mapGroup.Select(static a => (a.DonorTileX, a.DonorTileY)).ToHashSet()));
            }
        }

        List<ViewerClientSession> sessions = [];
        try
        {
            foreach (string root in clientRoots)
                sessions.Add(new ViewerClientSession(root));

            foreach ((string mapName, HashSet<(int X, int Y)>? neededCoords) in work)
            {
                if (neededCoords is null || neededCoords.Count == 0)
                    continue;

                Stopwatch sw = Stopwatch.StartNew();
                HashSet<(int X, int Y)> missingCoords = new(neededCoords);
                int preMasteredLoaded = 0;
                int preMasteredTemplates = 0;

                // 1. Prefer complete pre-mastered PM4 + .provenance.json from any --donor-root.
                foreach ((int tx, int ty) in neededCoords.OrderBy(static c => c.Y).ThenBy(static c => c.X))
                {
                    foreach (string root in fullDonorRoots)
                    {
                        string pm4Path = Path.Combine(root, mapName, $"{mapName}_{tx:D2}_{ty:D2}.pm4");
                        string provPath = pm4Path + ".provenance.json";
                        if (!File.Exists(pm4Path) || !File.Exists(provPath))
                            continue;

                        try
                        {
                            List<Pm4SurfaceProvenance>? provenance =
                                JsonSerializer.Deserialize<List<Pm4SurfaceProvenance>>(File.ReadAllText(provPath), ReadJsonOptions);
                            if (provenance is not { Count: > 0 })
                                continue;

                            Pm4ResearchDocument doc = Pm4ResearchReader.ReadFile(pm4Path);
                            Pm4MprrTileFeatures? mprr = ExtractMprrFeatures(doc, mapName, tx, ty);
                            Pm4MasteredTile mastered = WrapResearchDocWithProvenance(doc, tx, ty, provenance);
                            IReadOnlyList<Pm4ProvenanceTemplate> templates = Pm4ProvenanceObjectMatcher.ExtractTemplates(mastered, mprr);
                            if (templates.Count > 0)
                            {
                                combined[(mapName, tx, ty)] = new LoadedDonorTile(mapName, tx, ty, templates);
                                missingCoords.Remove((tx, ty));
                                preMasteredLoaded++;
                                preMasteredTemplates += templates.Count;
                                break;
                            }
                        }
                        catch
                        {
                            // Fall through to next donor root or archive extraction.
                        }
                    }
                }

                Func<int, int, Pm4MprrTileFeatures?>? mprrProvider = (tx, ty) =>
                {
                    if (string.Equals(mapName, targetMap, StringComparison.OrdinalIgnoreCase))
                    {
                        string selfPm4 = Path.Combine(targetPm4Dir, $"{mapName}_{tx:D2}_{ty:D2}.pm4");
                        if (File.Exists(selfPm4))
                            return ExtractMprrFeatures(Pm4ResearchReader.ReadFile(selfPm4), mapName, tx, ty);
                    }

                    foreach (string root in fullDonorRoots)
                    {
                        string pm4Path = Path.Combine(root, mapName, $"{mapName}_{tx:D2}_{ty:D2}.pm4");
                        if (File.Exists(pm4Path))
                            return ExtractMprrFeatures(Pm4ResearchReader.ReadFile(pm4Path), mapName, tx, ty);
                    }
                    return null;
                };

                // 2. For self-map authentic tiles missing provenance, extract directly from targetPm4Dir ADTs.
                int selfExtracted = 0;
                int selfTemplates = 0;
                if (missingCoords.Count > 0 && sessions.Count > 0 &&
                    string.Equals(mapName, targetMap, StringComparison.OrdinalIgnoreCase))
                {
                    foreach (ViewerClientSession session in sessions)
                    {
                        Dictionary<(int TileX, int TileY), IReadOnlyList<Pm4ProvenanceTemplate>> dirTemplates =
                            Pm4MapMasteringService.ExtractDonorTemplatesFromDirectory(
                                targetPm4Dir,
                                mapName,
                                session.Catalog,
                                missingCoords,
                                includeWmos,
                                includeM2s,
                                mprrProvider,
                                Pm4TitiPlacementMath.WalkableNormalZ);

                        foreach ((var coord, IReadOnlyList<Pm4ProvenanceTemplate> templates) in dirTemplates)
                        {
                            if (missingCoords.Remove((coord.TileX, coord.TileY)))
                            {
                                combined[(mapName, coord.TileX, coord.TileY)] = new LoadedDonorTile(mapName, coord.TileX, coord.TileY, templates);
                                selfExtracted++;
                                selfTemplates += templates.Count;
                            }
                        }
                        if (missingCoords.Count == 0)
                            break;
                    }
                }

                // 3. Extract any remaining donor coords directly from client MPQ archives (3.0.1 / 4.0.1 / 0.5.3).
                int archiveExtracted = 0;
                int archiveTemplates = 0;
                if (missingCoords.Count > 0 && sessions.Count > 0)
                {
                    foreach (ViewerClientSession session in sessions)
                    {
                        Dictionary<(int TileX, int TileY), IReadOnlyList<Pm4ProvenanceTemplate>> mapTemplates =
                            Pm4MapMasteringService.ExtractDonorTemplatesFromArchive(
                                session.Catalog,
                                mapName,
                                missingCoords,
                                includeWmos,
                                includeM2s,
                                mprrProvider,
                                Pm4TitiPlacementMath.WalkableNormalZ);

                        foreach ((var coord, IReadOnlyList<Pm4ProvenanceTemplate> templates) in mapTemplates)
                        {
                            if (missingCoords.Remove((coord.TileX, coord.TileY)))
                            {
                                combined[(mapName, coord.TileX, coord.TileY)] = new LoadedDonorTile(mapName, coord.TileX, coord.TileY, templates);
                                archiveExtracted++;
                                archiveTemplates += templates.Count;
                            }
                        }
                        if (missingCoords.Count == 0)
                            break;
                    }
                }

                sw.Stop();
                Console.WriteLine(
                    $"[donor-templates] {mapName}: requested={neededCoords.Count}, " +
                    $"pm4+prov={preMasteredLoaded} ({preMasteredTemplates} tpl), " +
                    $"selfAdt={selfExtracted} ({selfTemplates} tpl), " +
                    $"archive={archiveExtracted} ({archiveTemplates} tpl) in {sw.ElapsedMilliseconds}ms");
                Console.Out.Flush();
            }
        }
        finally
        {
            foreach (ViewerClientSession session in sessions)
                session.Dispose();
        }

        return combined;
    }

    private static LoadedDonorTile? FindDonorTile(
        Dictionary<(string MapName, int X, int Y), LoadedDonorTile> donorTiles,
        string donorMap,
        int tileX,
        int tileY,
        bool allowFallbackByCoord)
    {
        if (donorTiles.TryGetValue((donorMap, tileX, tileY), out LoadedDonorTile? exact))
            return exact;
        if (!allowFallbackByCoord)
            return null;
        foreach (LoadedDonorTile tile in donorTiles.Values)
        {
            if (tile.TileX == tileX && tile.TileY == tileY)
                return tile;
        }
        return null;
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

    private static Dictionary<(int X, int Y), List<DonorAlignment>> LoadDonorAlignments(
        string path,
        int topK,
        float minDonorScore)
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

                float score = item.TryGetProperty("score", out JsonElement sEl) ? sEl.GetSingle() : 0f;
                if (score < minDonorScore)
                    continue;

                if (!Enum.TryParse(trEl.GetString(), ignoreCase: true, out Pm4D4Transform transform))
                    transform = Pm4D4Transform.Rot0;

                string donorMap = item.TryGetProperty("donor_map", out JsonElement dmEl)
                    ? dmEl.GetString() ?? "donor"
                    : "donor";

                (int tx, int ty) key = (txEl.GetInt32(), tyEl.GetInt32());
                if (!result.TryGetValue(key, out List<DonorAlignment>? list))
                    result[key] = list = [];

                list.Add(new DonorAlignment(donorMap, dxEl.GetInt32(), dyEl.GetInt32(), transform, score));
            }
        }

        foreach (var kv in result.ToList())
        {
            kv.Value.Sort(static (a, b) => b.Score.CompareTo(a.Score));
            if (topK > 0 && kv.Value.Count > topK)
                kv.Value.RemoveRange(topK, kv.Value.Count - topK);
        }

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

    private static int ParseNonNegativeInt(string[] args, string name, int defaultValue)
    {
        string? raw = GetOption(args, name);
        if (string.IsNullOrWhiteSpace(raw))
            return defaultValue;
        if (!int.TryParse(raw, NumberStyles.Integer, CultureInfo.InvariantCulture, out int value) || value < 0)
            throw new ArgumentException($"Option '{name}' requires a non-negative integer, got '{raw}'.");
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

    private static IReadOnlyList<string> GetOptions(string[] args, string longName, string? shortName = null)
    {
        List<string> values = [];
        for (int i = 0; i < args.Length; i++)
        {
            bool match = string.Equals(args[i], longName, StringComparison.OrdinalIgnoreCase) ||
                         (shortName is not null && string.Equals(args[i], shortName, StringComparison.OrdinalIgnoreCase));
            if (match && i + 1 < args.Length)
                values.Add(args[++i]);
        }

        return values;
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

    private sealed class DonorTileKeyComparer : IEqualityComparer<(string MapName, int X, int Y)>
    {
        public static DonorTileKeyComparer Instance { get; } = new();

        public bool Equals((string MapName, int X, int Y) a, (string MapName, int X, int Y) b) =>
            a.X == b.X && a.Y == b.Y && string.Equals(a.MapName, b.MapName, StringComparison.OrdinalIgnoreCase);

        public int GetHashCode((string MapName, int X, int Y) key) =>
            HashCode.Combine(StringComparer.OrdinalIgnoreCase.GetHashCode(key.MapName), key.X, key.Y);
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
