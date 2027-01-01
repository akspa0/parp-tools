using System.Globalization;
using System.Numerics;
using System.Text.Json;
using System.Text.RegularExpressions;
using SereniaBLPLib;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using SixLabors.ImageSharp.Processing;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;
using WowViewer.Core.PM4.Matching;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Recovery;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Tool.MinimapLab;

/// <summary>
/// <c>restore-development</c>: 100% deterministic, Amendment A4 compliant restoration pipeline
/// with zero ML inference and zero synthetic noise. Composes existing proven services in strict
/// precedence order:
/// <list type="number">
///   <item>Tier 1 â€” Authentic <c>original_development</c> split ADTs via <see cref="CataclysmSplitToLkConverter"/> (never overwritten).</item>
///   <item>Tier 2 â€” Real 3.0.1 / 0.5.3 whole-tile donors (<c>Rot0</c> only, never 3.3.5) gated by an albedo-invariant Geometry Gate (Sobel + high-pass luminance NCC + MPRR/macro consensus); a separate RGB Albedo Gate governs donor MCLY/MCAL/MTEX transfer.</item>
///   <item>Tier 3 â€” PM4-only missing tiles: deterministic WDL + MPRL heights, MPRR liquid flag, minimap MCCV, and optional decoded PM4 WMO/M2 placements.</item>
///   <item>Tier 4 â€” Ghost tiles referenced by neighboring PM4 <c>MSLK -&gt; MSPI -&gt; MSPV</c> portals via <see cref="MuseumPm4MapMerger"/> helpers + WDL + minimap MCCV.</item>
///   <item>Tier 5 â€” Remaining WDL-only missing tiles: pure WDL heights + minimap MCCV (unless <c>--skip-wdl-only</c>).</item>
/// </list>
/// </summary>
public static partial class DevelopmentDeterministicRestoreCommand
{
    private const string MapName = "development";
    private const string ReportFileName = "restore-development-report.json";
    private const int ChunkCount = 256;
    private const int ChunksPerAxis = 16;
    private const int DenseSize = 257;
    private const int McvtCount = 145;
    private const int McnrByteCount = 448;
    private const int MccvByteCount = McvtCount * 4;
    private const int MccvFlag = 0x40;
    private const int LiquidFlag = 0x04;
    private const int MinimapSize = 256;
    private const float MapOrigin = 17066.6666667f;
    private const float TileSize = 533.3333333f;
    private const float ChunkSize = TileSize / 16f;
    private const float CellSpacing = TileSize / 256f;

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
    };

    private static readonly Pm4MprrMatchOptions DefaultMprrMatchOptions = new(
        FineResolution: 64,
        AllowReflections: false);

    [GeneratedRegex(@"_(\d{1,2})_(\d{1,2})\.adt$", RegexOptions.IgnoreCase)]
    private static partial Regex AdtTileRegex();

    [GeneratedRegex(@"_(\d{1,2})_(\d{1,2})\.pm4$", RegexOptions.IgnoreCase)]
    private static partial Regex Pm4TileRegex();

    private sealed record DonorCandidate(
        string DonorMap,
        int DonorTileX,
        int DonorTileY,
        bool FromMprr,
        float MprrScore,
        float SteepIoU,
        float CoverIoU,
        bool FromMacro,
        float MacroR);

    private sealed record RankedTier2Candidate(
        DonorCandidate Candidate,
        float RankedScore,
        float MmCorr,
        float MprrScore,
        bool AlbedoAccepted,
        float GeometryScore);

    private sealed record ChunkSteepnessSummary(
        int Agreed,
        int Swapped,
        int Unmatched,
        float MeanAgreement,
        float Tolerance,
        int DonorCount);

    private sealed record TileRestoreRecord(
        int TileX,
        int TileY,
        string Tier,
        string? DonorMap = null,
        int? DonorTileX = null,
        int? DonorTileY = null,
        float? MprrScore = null,
        float? MinimapCorr = null,
        bool MccvPainted = false,
        int MddfCount = 0,
        int ModfCount = 0,
        float? ZScale = null,
        float? DeltaZ = null,
        string? ZAnchorSource = null,
        bool AlbedoAccepted = false,
        float? GeometryScore = null,
        ChunkSteepnessSummary? ChunkSteepness = null);

    private sealed record PendingTier2Donor(
        int TileX,
        int TileY,
        DonorCandidate BestCand,
        float BestMprrScore,
        float BestMmCorr,
        bool Painted,
        LkAdtData RelocatedAdt,
        float[,] DonorHeight257,
        WdlTileSummary? WdlTile,
        GuidedTerrainFusionService.WlGuideData? WlGuide,
        IReadOnlyList<Vector3>? MprlWorld,
        MprrTerrainGrid? MprrGrid,
        bool AlbedoAccepted,
        float GeometryScore,
        ChunkSteepnessSummary? ChunkSteepness = null);

    public static int Run(string[] args)
    {
        string? originalDevDir = GetOption(args, "--original-dev-dir");
        string? minimapDir = GetOption(args, "--minimap-dir");
        string? wdlPath = GetOption(args, "--wdl");
        IReadOnlyList<string> clientRoots = GetOptions(args, "--client-root", "-c");
        string? mprrMatchesPath = GetOption(args, "--mprr-matches");
        IReadOnlyList<string> donorMprrRoots = GetOptions(args, "--donor-mprr-root");
        string? macroMatchesPath = GetOption(args, "--macro-matches");
        IReadOnlyList<string> pm4PlacementPaths = GetOptions(args, "--pm4-placements");
        string? outDir = GetOption(args, "--out", "-o");
        string? ghostInferencePath = GetOption(args, "--ghost-inference");
        string? tilesSpec = GetOption(args, "--tiles");
        float minMprrScore = ParseFloat(args, "--min-mprr-score", 0.45f);
        float minMinimapCorr = ParseFloat(args, "--min-minimap-corr", 0.55f);
        float minGeometryScore = ParseFloat(args, "--min-geometry-score", 0.55f);
        float minMacroR = ParseFloat(args, "--min-macro-r", 0.60f);
        float maxReliefNoWdl = ParseFloat(args, "--donor-max-relief-no-wdl", DevelopmentDonorZAligner.DefaultMaxReliefNoWdlYards);
        bool skipWdlOnly = HasFlag(args, "--skip-wdl-only");
        bool donorOnly = HasFlag(args, "--donor-only");
        bool allowAnyEra = HasFlag(args, "--allow-any-era");
        float chunkSteepnessTolerance = ParseFloat(args, "--chunk-steepness-tolerance", 0.25f);
        bool chunkSteepnessFilter = HasFlag(args, "--chunk-steepness-filter")
            || (!HasFlag(args, "--no-chunk-steepness-filter") && donorOnly);

        if (string.IsNullOrWhiteSpace(originalDevDir) || string.IsNullOrWhiteSpace(outDir))
        {
            Console.Error.WriteLine(
                "Error: 'restore-development' requires --original-dev-dir <dir> and --out <dir>.");
            return 2;
        }

        HashSet<(int X, int Y)>? tileFilter = null;
        if (!string.IsNullOrWhiteSpace(tilesSpec))
        {
            try
            {
                tileFilter = Program.ParseTileList(tilesSpec).ToHashSet();
            }
            catch (Exception ex) when (ex is ArgumentException or ArgumentOutOfRangeException)
            {
                Console.Error.WriteLine($"Error: invalid --tiles value: {ex.Message}");
                return 2;
            }
        }

        string? fullGhostInferencePath = null;
        if (!string.IsNullOrWhiteSpace(ghostInferencePath))
        {
            fullGhostInferencePath = Path.GetFullPath(ghostInferencePath);
            if (!File.Exists(fullGhostInferencePath))
            {
                Console.Error.WriteLine($"Error: --ghost-inference manifest not found: '{fullGhostInferencePath}'.");
                return 2;
            }
        }

        if (!allowAnyEra)
        {
            foreach (string root in clientRoots)
            {
                if (RejectIfForbiddenEra(root, "--client-root"))
                    return 2;
            }
            foreach (string mprrRoot in donorMprrRoots)
            {
                if (RejectIfForbiddenEra(mprrRoot, "--donor-mprr-root"))
                    return 2;
            }
        }

        string fullOrigDir = NormalizeDir(originalDevDir);
        string fullOutRoot = NormalizeDir(outDir);
        if (!Directory.Exists(fullOrigDir))
        {
            Console.Error.WriteLine($"Error: --original-dev-dir not found: '{fullOrigDir}'.");
            return 2;
        }
        if (string.Equals(fullOutRoot, fullOrigDir, StringComparison.OrdinalIgnoreCase))
        {
            Console.Error.WriteLine("Error: --out must differ from --original-dev-dir.");
            return 2;
        }

        string resolvedMinimapDir = !string.IsNullOrWhiteSpace(minimapDir)
            ? NormalizeDir(minimapDir)
            : NormalizeDir(Path.Combine(fullOrigDir, "..", "..", "Textures", "Minimap"));
        string resolvedWdlPath = !string.IsNullOrWhiteSpace(wdlPath)
            ? Path.GetFullPath(wdlPath)
            : Path.Combine(fullOrigDir, $"{MapName}.wdl");

        string outMapsDir = Path.Combine(fullOutRoot, "World", "Maps", MapName);
        Directory.CreateDirectory(outMapsDir);

        WdlSummary? wdlSummary = File.Exists(resolvedWdlPath) ? WdlSummaryReader.Read(resolvedWdlPath) : null;
        Dictionary<(int TileX, int TileY), GuidedTerrainFusionService.WlGuideData> wlGuides =
            GuidedTerrainFusionService.LoadWlGuides(fullOrigDir, Console.Error, out int wlFileCount);
        Dictionary<(int X, int Y), SplitFamilyPaths> tier1Families = IndexSplitFamilies(fullOrigDir);
        Dictionary<(int X, int Y), string> pm4Files = IndexPm4Files(fullOrigDir);
        GhostInferenceData ghostInference = fullGhostInferencePath is not null
            ? DevelopmentGhostConstraintLoader.Load(fullGhostInferencePath, tileFilter)
            : new GhostInferenceData([], []);
        GhostTileAppliedCounts ghostCounts = new();
        Dictionary<(int X, int Y), GhostTileAppliedCounts> ghostAppliedByTile = [];
        Dictionary<(int X, int Y), string> targetMinimaps = IndexTargetMinimaps(resolvedMinimapDir);
        Dictionary<(int TileX, int TileY), List<(Vector3 Min, Vector3 Max)>> protectedWmoBounds =
            MapObjectTransferService.LoadAuthenticWmoBoundsByTouchedTile(fullOrigDir, MapName);

        Console.WriteLine(
            $"restore-development: origTiles={tier1Families.Count}, pm4={pm4Files.Count}, " +
            $"minimaps={targetMinimaps.Count}, wdl={(wdlSummary is not null ? "yes" : "no")}, " +
            $"wlFiles={wlFileCount}, wlTiles={wlGuides.Count}");
        Console.Out.Flush();

        Dictionary<(int X, int Y), string> writtenAdtsByCoord = [];
        Dictionary<(int X, int Y), TileObjectPlacements> allPlacementsForIds = [];
        Dictionary<(int X, int Y), LkAdtData> stagedAdts = [];
        Dictionary<(int X, int Y), float[,]> anchoredHeights257 = [];
        Dictionary<(int X, int Y), TileRestoreRecord> records = [];
        List<string> warnings = [];
        int totalMccvPainted = 0;

        // â”€â”€ Tier 1: Authentic original_development (lossless split -> monolithic LK v18) â”€â”€
        int t1Done = 0;
        foreach (((int tx, int ty), SplitFamilyPaths family) in tier1Families
            .OrderBy(static kv => kv.Key.Y)
            .ThenBy(static kv => kv.Key.X))
        {
            if (tileFilter is not null && !tileFilter.Contains((tx, ty)))
                continue;

            LkAdtData adt = CataclysmSplitToLkConverter.Convert(family);
            string outPath = Path.Combine(outMapsDir, $"{MapName}_{tx}_{ty}.adt");
            LkAdtWriter.Write(outPath, adt, MapConversionTargetFormat.LkAdtV18);
            writtenAdtsByCoord[(tx, ty)] = outPath;
            anchoredHeights257[(tx, ty)] = GuidedTerrainFusionService.AssembleDenseAdtHeight257(adt);

            TileObjectPlacements? tier1Placements = ExtractExistingPlacements(adt, "Tier1_Authored");
            if (tier1Placements is not null)
                allPlacementsForIds[(tx, ty)] = tier1Placements;

            records[(tx, ty)] = new TileRestoreRecord(
                tx, ty, "Tier1_Authentic",
                MccvPainted: false,
                MddfCount: adt.ModelPlacements.Count,
                ModfCount: adt.WorldModelPlacements.Count);

            t1Done++;
            if (t1Done % 100 == 0 || t1Done == tier1Families.Count)
            {
                Console.WriteLine($"  [Tier 1] {t1Done}/{tier1Families.Count} authentic tile(s) converted losslessly");
                Console.Out.Flush();
            }
        }

        // Cache decoded target minimap RGB (256x256) and target MPRR features on demand.
        Dictionary<(int X, int Y), byte[]?> targetMinimapCache = [];
        Dictionary<(int X, int Y), Pm4MprrTileFeatures?> targetMprrCache = [];
        Dictionary<(string Map, int X, int Y), Pm4MprrTileFeatures?> donorMprrCache = new(MapTileKeyComparer.Instance);
        Dictionary<(string Map, int X, int Y), byte[]?> donorMinimapCache = new(MapTileKeyComparer.Instance);

        byte[]? GetTargetMinimapRgb(int tx, int ty)
        {
            if (targetMinimapCache.TryGetValue((tx, ty), out byte[]? cached))
                return cached;
            byte[]? loaded = targetMinimaps.TryGetValue((tx, ty), out string? pngPath)
                ? LoadPngRgb256(pngPath)
                : null;
            targetMinimapCache[(tx, ty)] = loaded;
            return loaded;
        }

        Pm4MprrTileFeatures? GetTargetMprr(int tx, int ty)
        {
            if (targetMprrCache.TryGetValue((tx, ty), out Pm4MprrTileFeatures? cached))
                return cached;
            Pm4MprrTileFeatures? loaded = pm4Files.TryGetValue((tx, ty), out string? path)
                ? LoadMprrFeatures(path, MapName, tx, ty)
                : null;
            targetMprrCache[(tx, ty)] = loaded;
            return loaded;
        }

        List<string> fullDonorMprrRoots = donorMprrRoots
            .Where(static r => !string.IsNullOrWhiteSpace(r))
            .Select(NormalizeDir)
            .ToList();
        Pm4MprrTileFeatures? GetDonorMprr(string donorMap, int dtx, int dty)
        {
            if (string.Equals(donorMap, MapName, StringComparison.OrdinalIgnoreCase))
                return GetTargetMprr(dtx, dty);
            if (fullDonorMprrRoots.Count == 0)
                return null;
            var key = (donorMap, dtx, dty);
            if (donorMprrCache.TryGetValue(key, out Pm4MprrTileFeatures? cached))
                return cached;
            Pm4MprrTileFeatures? loaded = null;
            foreach (string root in fullDonorMprrRoots)
            {
                string path = Path.Combine(root, donorMap, $"{donorMap}_{dtx:D2}_{dty:D2}.pm4");
                if (File.Exists(path))
                {
                    loaded = LoadMprrFeatures(path, donorMap, dtx, dty);
                    break;
                }
            }
            donorMprrCache[key] = loaded;
            return loaded;
        }

        // â”€â”€ Tier 2: Joint Minimap + MPRR Verified Whole-Tile Real Donors (Rot0 ONLY) â”€â”€
        int tier2Count = 0;
        int tier2GeometryAccepted = 0;
        int tier2AlbedoRejected = 0;
        int tier2Rejected = 0;
        int suppressedTier2Wmos = 0;
        int tier2WlAnchored = 0;
        int tier2Propagated = 0;
        int tier2Isolated = 0;
        int chunkSteepnessAgreed = 0;
        int chunkSteepnessSwapped = 0;
        int chunkSteepnessUnmatched = 0;
        int chunkSteepnessTiles = 0;
        List<PendingTier2Donor> pendingTier2 = [];
        Dictionary<(int X, int Y), List<DonorCandidate>> candidatesByTarget = LoadTier2Candidates(
            mprrMatchesPath, macroMatchesPath, tier1Families.Keys.ToHashSet());
        Dictionary<string, float> eraRankWeightByMap = LoadEraRankWeights(mprrMatchesPath);
        if (tileFilter is not null)
        {
            foreach ((int cx, int cy) in candidatesByTarget.Keys.ToArray())
                if (!tileFilter.Contains((cx, cy)))
                    candidatesByTarget.Remove((cx, cy));
        }

        if (candidatesByTarget.Count > 0 && (clientRoots.Count > 0 || tier1Families.Count > 0))
        {
            List<ViewerClientSession> sessions = [];
            try
            {
                foreach (string root in clientRoots)
                    sessions.Add(new ViewerClientSession(root));

                byte[]? GetDonorMinimapRgb(string donorMap, int dtx, int dty)
                {
                    if (string.Equals(donorMap, MapName, StringComparison.OrdinalIgnoreCase))
                        return GetTargetMinimapRgb(dtx, dty);
                    var key = (donorMap, dtx, dty);
                    if (donorMinimapCache.TryGetValue(key, out byte[]? cached))
                        return cached;
                    byte[]? loaded = null;
                    foreach (ViewerClientSession session in sessions)
                    {
                        byte[]? blp = session.TryReadMinimapBlp(donorMap, dtx, dty, out _);
                        if (blp is { Length: > 0 })
                        {
                            loaded = DecodeBlpRgb256(blp);
                            if (loaded is not null)
                                break;
                        }
                    }
                    donorMinimapCache[key] = loaded;
                    return loaded;
                }

                LkAdtData? LoadTier2DonorAdt(DonorCandidate cand, int tx, int ty)
                {
                    if (string.Equals(cand.DonorMap, MapName, StringComparison.OrdinalIgnoreCase)
                        && tier1Families.TryGetValue((cand.DonorTileX, cand.DonorTileY), out SplitFamilyPaths? selfFamily))
                    {
                        return CataclysmSplitToLkConverter.Convert(selfFamily);
                    }

                    byte[]? rootBytes = null, tex0Bytes = null, obj0Bytes = null;
                    foreach (ViewerClientSession session in sessions)
                    {
                        if (MacroRestoreCommand.TryReadClientAdtFamily(
                            session, cand.DonorMap, cand.DonorTileX, cand.DonorTileY,
                            out rootBytes, out tex0Bytes, out obj0Bytes))
                        {
                            break;
                        }
                    }

                    if (rootBytes is not { Length: > 0 })
                    {
                        warnings.Add($"Tier 2 donor ADT missing in client archives: {cand.DonorMap}_{cand.DonorTileX}_{cand.DonorTileY} -> ({tx},{ty})");
                        return null;
                    }

                    return (tex0Bytes is { Length: > 0 } || obj0Bytes is { Length: > 0 })
                        ? CataclysmSplitToLkConverter.Convert(
                            rootBytes, tex0Bytes, obj0Bytes, tx, ty,
                            $"{cand.DonorMap}_{cand.DonorTileX}_{cand.DonorTileY}")
                        : LkAdtReader.Read(rootBytes, null, null, tx, ty);
                }

                Console.WriteLine($"  [Tier 2] Evaluating decoupled geometry/albedo gates on {candidatesByTarget.Count} target tile(s)...");
                Console.Out.Flush();

                foreach (((int tx, int ty), List<DonorCandidate> candidates) in candidatesByTarget
                    .OrderBy(static kv => kv.Key.Y)
                    .ThenBy(static kv => kv.Key.X))
                {
                    if (records.ContainsKey((tx, ty)))
                        continue;

                    byte[]? targetRgb = GetTargetMinimapRgb(tx, ty);
                    Pm4MprrTileFeatures? targetMprr = GetTargetMprr(tx, ty);
                    float targetSteepFrac = targetMprr is not null ? ComputeMean(targetMprr.Steep) : 0f;
                    float targetCoverFrac = targetMprr is not null ? ComputeMean(targetMprr.ObjectCover) : 0f;
                    bool hasNonTrivialPm4 = targetMprr is not null && (targetSteepFrac > 0.01f || targetCoverFrac > 0.01f);

                    List<RankedTier2Candidate> rankedCandidates = [];

                    foreach (DonorCandidate cand in candidates)
                    {
                        bool isSelfMap = string.Equals(cand.DonorMap, MapName, StringComparison.OrdinalIgnoreCase);
                        if (isSelfMap && ((cand.DonorTileX == tx && cand.DonorTileY == ty)
                            || !tier1Families.ContainsKey((cand.DonorTileX, cand.DonorTileY))))
                        {
                            continue;
                        }

                        byte[]? donorRgb = GetDonorMinimapRgb(cand.DonorMap, cand.DonorTileX, cand.DonorTileY);
                        float? mmCorr = (targetRgb is not null && donorRgb is not null)
                            ? ComputeRgbPearson(targetRgb, donorRgb)
                            : null;
                        Pm4GeometrySimilarity? geometrySim = (targetRgb is not null && donorRgb is not null)
                            ? Pm4GeometryDescriptor.ComputeGeometrySimilarity(targetRgb, donorRgb)
                            : null;

                        float mprrScore = cand.MprrScore;
                        float steepIoU = cand.SteepIoU;
                        float coverIoU = cand.CoverIoU;
                        bool hasMprrScore = cand.FromMprr;

                        if (!hasMprrScore && targetMprr is not null)
                        {
                            Pm4MprrTileFeatures? donorMprr = GetDonorMprr(cand.DonorMap, cand.DonorTileX, cand.DonorTileY);
                            if (donorMprr is not null)
                            {
                                var scored = Pm4MprrDonorMatcher.ComputeStructuralSimilarity(
                                    targetMprr, donorMprr, Pm4D4Transform.Rot0, DefaultMprrMatchOptions);
                                mprrScore = scored.Score;
                                steepIoU = scored.SteepIoU;
                                coverIoU = scored.CoverIoU;
                                hasMprrScore = true;
                            }
                        }

                        // RGB Albedo Gate governs ONLY donor MCLY/MCAL/MTEX transfer; absence of RGB
                        // evidence preserves the legacy MPRR-only donor texture behaviour.
                        bool albedoPass = !mmCorr.HasValue || mmCorr.Value >= minMinimapCorr;
                        bool geometryImagePass = geometrySim is not null && geometrySim.Score >= minGeometryScore;
                        bool coverOk = targetCoverFrac <= 0.01f || coverIoU >= 0.08f;
                        bool mprrStructuralOk = hasMprrScore && mprrScore >= minMprrScore;
                        bool macroStructuralOk = cand.FromMacro && cand.MacroR >= minMacroR;

                        bool pass;
                        float jointScore;
                        if (hasNonTrivialPm4 && mmCorr.HasValue)
                        {
                            // Geometry Gate: albedo-invariant Sobel/high-pass structure + MPRR or macro consensus + cover.
                            pass = coverOk && geometryImagePass && (mprrStructuralOk || macroStructuralOk);
                            jointScore = (0.5f * mprrScore) + (0.5f * mmCorr.Value);
                        }
                        else if (mmCorr.HasValue)
                        {
                            pass = geometryImagePass && macroStructuralOk;
                            jointScore = mmCorr.Value;
                        }
                        else if (hasNonTrivialPm4 && hasMprrScore)
                        {
                            pass = mprrScore >= MathF.Max(0.65f, minMprrScore)
                                && (steepIoU >= 0.30f || coverIoU >= 0.25f);
                            jointScore = mprrScore;
                        }
                        else
                        {
                            pass = false;
                            jointScore = 0f;
                        }

                        if (!pass)
                        {
                            tier2Rejected++;
                            continue;
                        }

                        // Rank 3.0.1 and 4.0.x donors above 0.5.3 when scores are close:
                        // 0.5.3 candidates need ~18% higher raw score to win a tie.
                        float eraWeight = eraRankWeightByMap.TryGetValue(cand.DonorMap, out float weight)
                            ? weight
                            : 1f;
                        float rankedScore = jointScore * eraWeight;
                        rankedCandidates.Add(new RankedTier2Candidate(
                            cand, rankedScore, mmCorr ?? 0f, mprrScore, albedoPass, geometrySim?.Score ?? 0f));
                    }

                    if (rankedCandidates.Count == 0)
                        continue;

                    rankedCandidates.Sort(static (a, b) =>
                    {
                        int cmp = b.RankedScore.CompareTo(a.RankedScore);
                        if (cmp != 0) return cmp;
                        cmp = string.CompareOrdinal(a.Candidate.DonorMap, b.Candidate.DonorMap);
                        if (cmp != 0) return cmp;
                        cmp = a.Candidate.DonorTileX.CompareTo(b.Candidate.DonorTileX);
                        return cmp != 0 ? cmp : a.Candidate.DonorTileY.CompareTo(b.Candidate.DonorTileY);
                    });
                    RankedTier2Candidate best = rankedCandidates[0];

                    pm4Files.TryGetValue((tx, ty), out string? steepnessPm4Path);
                    bool useChunkSteepness = chunkSteepnessFilter
                        && steepnessPm4Path is not null
                        && File.Exists(steepnessPm4Path);
                    int maxDonors = useChunkSteepness ? Math.Min(4, rankedCandidates.Count) : 1;
                    List<(RankedTier2Candidate Ranked, LkAdtData Adt)> loadedDonors = new(maxDonors);
                    for (int d = 0; d < maxDonors; d++)
                    {
                        LkAdtData? loadedAdt = LoadTier2DonorAdt(rankedCandidates[d].Candidate, tx, ty);
                        if (loadedAdt is null)
                        {
                            if (d == 0)
                            {
                                // Primary donor unavailable: skip this tile exactly as before.
                                break;
                            }
                            continue;
                        }
                        loadedDonors.Add((rankedCandidates[d], loadedAdt));
                    }
                    if (loadedDonors.Count == 0)
                        continue;

                    DevelopmentSteepnessChunkFilter.ChunkSteepnessSelection? steepnessSelection = null;
                    ChunkSteepnessSummary? tileChunkSteepness = null;
                    if (useChunkSteepness)
                    {
                        float[,] targetSteep = DevelopmentSteepnessChunkFilter.BuildTargetChunkSteepness(steepnessPm4Path!);
                        List<float[,]> donorSteepFields = loadedDonors
                            .Select(static item => DevelopmentSteepnessChunkFilter.BuildDonorChunkSteepness(item.Adt))
                            .ToList();
                        steepnessSelection = DevelopmentSteepnessChunkFilter.SelectChunksBySteepness(
                            targetSteep, donorSteepFields, chunkSteepnessTolerance);
                        chunkSteepnessAgreed += steepnessSelection.Agreed;
                        chunkSteepnessSwapped += steepnessSelection.Swapped;
                        chunkSteepnessUnmatched += steepnessSelection.UnmatchedCount;
                        chunkSteepnessTiles++;
                        tileChunkSteepness = new ChunkSteepnessSummary(
                            steepnessSelection.Agreed,
                            steepnessSelection.Swapped,
                            steepnessSelection.UnmatchedCount,
                            MathF.Round(steepnessSelection.MeanAgreement, 4),
                            chunkSteepnessTolerance,
                            loadedDonors.Count);
                    }

                    // Index chunks by (IndexX, IndexY) for each loaded donor so per-chunk selection is O(1).
                    List<LkMcnkData?[,]> donorChunksByCoord = new(loadedDonors.Count);
                    foreach ((_, LkAdtData adt) in loadedDonors)
                    {
                        var byCoord = new LkMcnkData?[ChunksPerAxis, ChunksPerAxis];
                        foreach (LkMcnkData c in adt.Chunks)
                        {
                            if ((uint)c.IndexX < ChunksPerAxis && (uint)c.IndexY < ChunksPerAxis)
                                byCoord[c.IndexX, c.IndexY] = c;
                        }
                        donorChunksByCoord.Add(byCoord);
                    }

                    protectedWmoBounds.TryGetValue((tx, ty), out List<(Vector3 Min, Vector3 Max)>? tileProtected);
                    List<string> mergedModelNames = [];
                    Dictionary<string, int> mergedModelNameIndex = new(StringComparer.Ordinal);
                    List<string> mergedWmoNames = [];
                    Dictionary<string, int> mergedWmoNameIndex = new(StringComparer.Ordinal);
                    List<LkMddfEntry> translatedMddf = [];
                    List<LkModfEntry> translatedModf = [];

                    HashSet<int> usedDonorIndices = [];
                    if (steepnessSelection is null)
                    {
                        usedDonorIndices.Add(0);
                    }
                    else
                    {
                        for (int cy = 0; cy < ChunksPerAxis; cy++)
                            for (int cx = 0; cx < ChunksPerAxis; cx++)
                                usedDonorIndices.Add(steepnessSelection.DonorIndex[cx, cy]);
                    }

                    foreach (int d in usedDonorIndices.Order())
                    {
                        (RankedTier2Candidate ranked, LkAdtData sourceAdt) = loadedDonors[d];
                        float deltaX = (ranked.Candidate.DonorTileY - ty) * TileSize;
                        float deltaY = (ranked.Candidate.DonorTileX - tx) * TileSize;

                        int[] mddfNameMap = new int[sourceAdt.ModelNames.Count];
                        for (int i = 0; i < sourceAdt.ModelNames.Count; i++)
                        {
                            string name = sourceAdt.ModelNames[i];
                            if (!mergedModelNameIndex.TryGetValue(name, out int mergedIdx))
                            {
                                mergedIdx = mergedModelNames.Count;
                                mergedModelNameIndex[name] = mergedIdx;
                                mergedModelNames.Add(name);
                            }
                            mddfNameMap[i] = mergedIdx;
                        }

                        foreach (LkMddfEntry m in sourceAdt.ModelPlacements)
                        {
                            int nameId = (uint)m.NameId < (uint)mddfNameMap.Length ? mddfNameMap[m.NameId] : m.NameId;
                            translatedMddf.Add(m with
                            {
                                NameId = nameId,
                                Position = new Vector3(m.Position.X + deltaX, m.Position.Y + deltaY, m.Position.Z),
                            });
                        }

                        int[] modfNameMap = new int[sourceAdt.WorldModelNames.Count];
                        for (int i = 0; i < sourceAdt.WorldModelNames.Count; i++)
                        {
                            string name = sourceAdt.WorldModelNames[i];
                            if (!mergedWmoNameIndex.TryGetValue(name, out int mergedIdx))
                            {
                                mergedIdx = mergedWmoNames.Count;
                                mergedWmoNameIndex[name] = mergedIdx;
                                mergedWmoNames.Add(name);
                            }
                            modfNameMap[i] = mergedIdx;
                        }

                        foreach (LkModfEntry w in sourceAdt.WorldModelPlacements)
                        {
                            Vector3 newPos = new(w.Position.X + deltaX, w.Position.Y + deltaY, w.Position.Z);
                            bool hasBounds = w.BoundsMin != Vector3.Zero || w.BoundsMax != Vector3.Zero;
                            Vector3 newMin = hasBounds
                                ? new Vector3(w.BoundsMin.X + deltaX, w.BoundsMin.Y + deltaY, w.BoundsMin.Z)
                                : Vector3.Zero;
                            Vector3 newMax = hasBounds
                                ? new Vector3(w.BoundsMax.X + deltaX, w.BoundsMax.Y + deltaY, w.BoundsMax.Z)
                                : Vector3.Zero;

                            if (MapObjectTransferService.ConflictsWithProtectedWmo(newPos, newMin, newMax, tileProtected))
                            {
                                suppressedTier2Wmos++;
                                continue;
                            }

                            int nameId = (uint)w.NameId < (uint)modfNameMap.Length ? modfNameMap[w.NameId] : w.NameId;
                            translatedModf.Add(w with
                            {
                                NameId = nameId,
                                Position = newPos,
                                BoundsMin = newMin,
                                BoundsMax = newMax,
                            });
                        }
                    }

                    bool painted = false;
                    bool copyAlbedo = best.AlbedoAccepted;
                    List<LkMcnkData> relocatedChunks = new(ChunkCount);
                    for (int cy = 0; cy < ChunksPerAxis; cy++)
                    {
                        for (int cx = 0; cx < ChunksPerAxis; cx++)
                        {
                            int donorIdx = steepnessSelection is not null ? steepnessSelection.DonorIndex[cx, cy] : 0;
                            LkMcnkData? chunk = donorChunksByCoord[donorIdx][cx, cy];
                            if (chunk is null)
                                continue;

                            (float cpx, float cpy) = ChunkPosition(chunk.IndexX, chunk.IndexY, tx, ty);
                            byte[]? mccv = chunk.MccvColors;
                            int nLayers = chunk.NLayers;
                            IReadOnlyList<LkMclyEntry> layers = chunk.Layers;
                            byte[]? alphaMapData = chunk.AlphaMapData;
                            int alphaMapSize = chunk.AlphaMapSize;

                            if (!copyAlbedo)
                            {
                                // Geometry-only donor: withhold donor MCLY/MCAL/MTEX and bake target minimap into MCCV.
                                nLayers = 0;
                                layers = [];
                                alphaMapData = null;
                                alphaMapSize = 0;
                                mccv = targetRgb is not null
                                    ? MacroRestoreCommand.PaintMccvFromMinimap(targetRgb, chunk.IndexX, chunk.IndexY)
                                    : null;
                                if (mccv is not null)
                                    painted = true;
                            }
                            else if ((layers.Count == 0 || nLayers == 0)
                                && (mccv is null || mccv.Length < MccvByteCount)
                                && targetRgb is not null)
                            {
                                mccv = MacroRestoreCommand.PaintMccvFromMinimap(targetRgb, chunk.IndexX, chunk.IndexY);
                                painted = true;
                            }

                            // MCRF refs are recomputed from merged placement positions by AttachPlacementsToAdt.
                            bool recomputeRefs = steepnessSelection is not null && loadedDonors.Count > 1;
                            relocatedChunks.Add(new LkMcnkData
                            {
                                IndexX = chunk.IndexX,
                                IndexY = chunk.IndexY,
                                Flags = mccv is { Length: >= MccvByteCount } ? chunk.Flags | MccvFlag : chunk.Flags,
                                AreaId = chunk.AreaId,
                                NLayers = nLayers,
                                HoleMask = chunk.HoleMask,
                                BaseHeight = chunk.BaseHeight,
                                Heights = chunk.Heights,
                                Normals = chunk.Normals,
                                ShadowMap = chunk.ShadowMap,
                                AlphaMapData = alphaMapData,
                                AlphaMapSize = alphaMapSize,
                                Layers = layers,
                                DoodadRefs = recomputeRefs ? [] : chunk.DoodadRefs,
                                WorldModelRefs = recomputeRefs ? [] : chunk.WorldModelRefs,
                                LiquidData = chunk.LiquidData,
                                MccvColors = mccv,
                                MclvLighting = chunk.MclvLighting,
                                McseData = chunk.McseData,
                                PosX = cpx,
                                PosY = cpy,
                                PosZ = chunk.BaseHeight,
                            });
                        }
                    }

                    LkAdtData primaryAdt = loadedDonors[0].Adt;
                    LkAdtData relocated = new()
                    {
                        MapName = MapName,
                        TileX = tx,
                        TileY = ty,
                        TextureNames = copyAlbedo ? primaryAdt.TextureNames : [],
                        ModelNames = mergedModelNames,
                        WorldModelNames = mergedWmoNames,
                        ModelPlacements = translatedMddf,
                        WorldModelPlacements = translatedModf,
                        Chunks = relocatedChunks,
                        MhdrFlags = primaryAdt.MhdrFlags,
                        MfboFlightBounds = primaryAdt.MfboFlightBounds,
                    };

                    WdlTileSummary? tileWdl = null;
                    wdlSummary?.TryGetTile(tx, ty, out tileWdl);
                    wlGuides.TryGetValue((tx, ty), out GuidedTerrainFusionService.WlGuideData? tileWl);

                    List<Vector3>? tileMprl = null;
                    MprrTerrainGrid? tileMprrGrid = null;
                    if (pm4Files.TryGetValue((tx, ty), out string? targetPm4Path))
                    {
                        Pm4ResearchDocument pm4Doc = Pm4ResearchReader.ReadFile(targetPm4Path);
                        if (pm4Doc.KnownChunks.Mprl.Count > 0)
                        {
                            tileMprl = pm4Doc.KnownChunks.Mprl
                                .Select(static p => Pm4CoordinateService.MprlToAdtPlacement(p.Position))
                                .ToList();
                        }
                        IReadOnlyList<MprrBlock16> blocks = Pm4MprrAnalyzer.ParseFile(targetPm4Path);
                        if (blocks.Count > 0)
                            tileMprrGrid = MprrTerrainGrid.Build(blocks);
                    }

                    pendingTier2.Add(new PendingTier2Donor(
                        tx, ty, best.Candidate, best.MprrScore, best.MmCorr, painted, relocated,
                        GuidedTerrainFusionService.AssembleDenseAdtHeight257(relocated),
                        tileWdl, tileWl, tileMprl, tileMprrGrid,
                        best.AlbedoAccepted, best.GeometryScore, tileChunkSteepness));
                }
            }
            finally
            {
                foreach (ViewerClientSession session in sessions)
                    session.Dispose();
            }
        }

        // Seed WDL-only neighbor references (excluded if that neighbor is itself a pending Tier 2 donor)
        // so WDL-less donors touching WDL-backed tiles anchor cleanly in Pass 1.
        HashSet<(int X, int Y)> pendingTier2Coords = pendingTier2.Select(static p => (p.TileX, p.TileY)).ToHashSet();
        Dictionary<(int X, int Y), float[,]> zAnchorNeighbors = new(anchoredHeights257);
        if (wdlSummary is not null)
        {
            foreach (PendingTier2Donor p in pendingTier2)
            {
                foreach ((int nx, int ny) in new[] { (p.TileX - 1, p.TileY), (p.TileX + 1, p.TileY), (p.TileX, p.TileY - 1), (p.TileX, p.TileY + 1) })
                {
                    if (zAnchorNeighbors.ContainsKey((nx, ny)) || pendingTier2Coords.Contains((nx, ny)))
                        continue;
                    if (wdlSummary.TryGetTile(nx, ny, out WdlTileSummary? nWdl) && nWdl is not null)
                        zAnchorNeighbors[(nx, ny)] = DevelopmentDonorZAligner.BuildWdlDense257(nWdl);
                }
            }
        }

        void CommitTier2Aligned(PendingTier2Donor item, List<DonorZAnchorSample> samples, string rawSource)
        {
            (float zScale, float deltaZ, string finalSource) = DevelopmentDonorZAligner.SolveAffineZ(
                samples, item.DonorHeight257, item.WdlTile is not null, maxReliefNoWdl, rawSource);

            DonorZAlignmentResult aligned = DevelopmentDonorZAligner.ApplyZAlignment(
                item.RelocatedAdt, item.DonorHeight257, item.TileX, item.TileY, zScale, deltaZ, finalSource, samples.Count);

            stagedAdts[(item.TileX, item.TileY)] = aligned.AlignedAdt;
            anchoredHeights257[(item.TileX, item.TileY)] = aligned.AlignedHeight257;
            zAnchorNeighbors[(item.TileX, item.TileY)] = aligned.AlignedHeight257;

            if (aligned.AlignedAdt.ModelPlacements.Count > 0 || aligned.AlignedAdt.WorldModelPlacements.Count > 0)
            {
                allPlacementsForIds[(item.TileX, item.TileY)] = new TileObjectPlacements(
                    [.. aligned.AlignedAdt.ModelNames],
                    [.. aligned.AlignedAdt.WorldModelNames],
                    [.. aligned.AlignedAdt.ModelPlacements],
                    [.. aligned.AlignedAdt.WorldModelPlacements],
                    $"Tier2_Donor:{item.BestCand.DonorMap}_{item.BestCand.DonorTileX}_{item.BestCand.DonorTileY}");
            }

            if (item.Painted) totalMccvPainted++;
            if (finalSource.Contains("WL", StringComparison.Ordinal)) tier2WlAnchored++;
            tier2Count++;
            tier2GeometryAccepted++;
            if (!item.AlbedoAccepted) tier2AlbedoRejected++;
            records[(item.TileX, item.TileY)] = new TileRestoreRecord(
                item.TileX, item.TileY, "Tier2_VerifiedDonor",
                DonorMap: item.BestCand.DonorMap,
                DonorTileX: item.BestCand.DonorTileX,
                DonorTileY: item.BestCand.DonorTileY,
                MprrScore: item.BestMprrScore,
                MinimapCorr: item.BestMmCorr,
                MccvPainted: item.Painted,
                MddfCount: aligned.AlignedAdt.ModelPlacements.Count,
                ModfCount: aligned.AlignedAdt.WorldModelPlacements.Count,
                ZScale: MathF.Round(aligned.ZScale, 4),
                DeltaZ: MathF.Round(aligned.DeltaZ, 3),
                ZAnchorSource: aligned.AnchorSource,
                AlbedoAccepted: item.AlbedoAccepted,
                GeometryScore: MathF.Round(item.GeometryScore, 4),
                ChunkSteepness: item.ChunkSteepness);
        }

        // Pass 1: align all Tier 2 donors with a direct anchor (WDL, WL*, MPRL, MPRR liquid, or Tier 1/WDL neighbor).
        List<PendingTier2Donor> remainingTier2 = [];
        foreach (PendingTier2Donor item in pendingTier2)
        {
            List<DonorZAnchorSample> samples = DevelopmentDonorZAligner.CollectAnchorSamples(
                item.TileX, item.TileY, item.DonorHeight257, item.RelocatedAdt,
                item.WdlTile, item.WlGuide, item.MprlWorld, item.MprrGrid, zAnchorNeighbors, out string src);
            if (samples.Count > 0)
                CommitTier2Aligned(item, samples, src);
            else
                remainingTier2.Add(item);
        }

        // Propagation passes: align remaining WDL-less donors touching newly anchored Tier 2 neighbors.
        while (remainingTier2.Count > 0)
        {
            List<PendingTier2Donor> stillPending = [];
            int progressed = 0;
            foreach (PendingTier2Donor item in remainingTier2)
            {
                List<DonorZAnchorSample> samples = DevelopmentDonorZAligner.CollectAnchorSamples(
                    item.TileX, item.TileY, item.DonorHeight257, item.RelocatedAdt,
                    item.WdlTile, item.WlGuide, item.MprlWorld, item.MprrGrid, zAnchorNeighbors, out string src);
                if (samples.Count > 0)
                {
                    CommitTier2Aligned(item, samples, $"{src}:Propagated");
                    tier2Propagated++;
                    progressed++;
                }
                else
                {
                    stillPending.Add(item);
                }
            }

            if (progressed == 0)
                break;
            remainingTier2 = stillPending;
        }

        // Final pass: ground any completely isolated donors relative to their own p10 base.
        foreach (PendingTier2Donor item in remainingTier2)
        {
            CommitTier2Aligned(item, [], "IsolatedBase");
            tier2Isolated++;
        }

        Console.WriteLine(
            $"  [Tier 2] accepted={tier2Count}, geometryAccepted={tier2GeometryAccepted}, albedoRejected={tier2AlbedoRejected}, " +
            $"rejected={tier2Rejected}, suppressedWmos={suppressedTier2Wmos}, " +
            $"wlAnchored={tier2WlAnchored}, propagated={tier2Propagated}, isolated={tier2Isolated}, " +
            $"chunkSteepness(agreed={chunkSteepnessAgreed}, swapped={chunkSteepnessSwapped}, unmatched={chunkSteepnessUnmatched}, tolerance={chunkSteepnessTolerance})");
        Console.Out.Flush();

        // â”€â”€ Tier 3: PM4-Only Missing Tiles (WDL + MPRL + Minimap MCCV + Decoded PM4 Objects) â”€â”€
        Dictionary<(int X, int Y), List<Pm4MatchedPlacementEntry>> pm4PlacementsByTile = [];
        int pm4PlacementFilesLoaded = 0;
        int pm4PlacementEntriesLoaded = 0;
        foreach (string path in pm4PlacementPaths)
        {
            if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
            {
                if (!string.IsNullOrWhiteSpace(path))
                    warnings.Add($"PM4 placements manifest not found, skipping: '{path}'");
                continue;
            }

            Pm4MatchedPlacementManifest manifest = MapObjectTransferService.LoadPm4PlacementManifest(path);
            pm4PlacementFilesLoaded++;
            pm4PlacementEntriesLoaded += manifest.Entries.Count;
            foreach (Pm4MatchedPlacementEntry e in manifest.Entries)
            {
                if (!pm4PlacementsByTile.TryGetValue((e.TileX, e.TileY), out List<Pm4MatchedPlacementEntry>? list))
                    pm4PlacementsByTile[(e.TileX, e.TileY)] = list = [];
                list.Add(e);
            }
        }
        if (pm4PlacementFilesLoaded > 0)
        {
            Console.WriteLine(
                $"  [Tier 3] Loaded {pm4PlacementEntriesLoaded} PM4 placement(s) from {pm4PlacementFilesLoaded} manifest(s) across {pm4PlacementsByTile.Count} tile(s)");
            Console.Out.Flush();
        }

        int tier3Count = 0;
        int suppressedTier3Wmos = 0;
        if (!donorOnly)
        {
            foreach (((int tx, int ty), string pm4Path) in pm4Files
                .OrderBy(static kv => kv.Key.Y)
                .ThenBy(static kv => kv.Key.X))
            {
                if (tileFilter is not null && !tileFilter.Contains((tx, ty)))
                    continue;
                if (records.ContainsKey((tx, ty)))
                    continue;

                WdlTileSummary? wdlTile = null;
                wdlSummary?.TryGetTile(tx, ty, out wdlTile);

                Pm4ResearchDocument pm4Doc = Pm4ResearchReader.ReadFile(pm4Path);
                List<Vector3> mprlWorld = pm4Doc.KnownChunks.Mprl
                    .Select(static p => Pm4CoordinateService.MprlToAdtPlacement(p.Position))
                    .ToList();

                IReadOnlyList<MprrBlock16> blocks = Pm4MprrAnalyzer.ParseFile(pm4Path);
                MprrTerrainGrid grid = MprrTerrainGrid.Build(blocks);

                // Pure deterministic WDL + MPRL heights (or WL* bed/bank prior when WDL & MPRL are absent).
                byte[]? targetRgb = GetTargetMinimapRgb(tx, ty);
                LkAdtData adt;
                bool painted;
                if (wdlTile is null && mprlWorld.Count == 0 && wlGuides.TryGetValue((tx, ty), out GuidedTerrainFusionService.WlGuideData? tier3Wl))
                {
                    float[,] wlField = DevelopmentDonorZAligner.BuildWlOnlyField257(tier3Wl);
                    adt = BuildAdtFromDense257(tx, ty, wlField, targetRgb, out painted);
                }
                else
                {
                    HybridTerrainHeightResolver resolver = HybridTerrainHeightResolver.FromFallback(wdlTile, mprlWorld, tx, ty);
                    adt = BuildDeterministicTerrainAdt(tx, ty, resolver, grid, targetRgb, out painted);
                }

                int mddfCount = 0, modfCount = 0;
                if (pm4PlacementsByTile.TryGetValue((tx, ty), out List<Pm4MatchedPlacementEntry>? entries) && entries.Count > 0)
                {
                    protectedWmoBounds.TryGetValue((tx, ty), out List<(Vector3 Min, Vector3 Max)>? tileProtected);
                    TileObjectPlacements merged = MapObjectTransferService.MergePm4Placements(
                        existing: null,
                        entries,
                        MapObjectTransferService.DefaultDuplicateRadiusYards,
                        tileProtected,
                        out int tileSuppressed);
                    suppressedTier3Wmos += tileSuppressed;
                    if (merged.ModelPlacements.Count > 0 || merged.WorldModelPlacements.Count > 0)
                    {
                        allPlacementsForIds[(tx, ty)] = merged;
                        mddfCount = merged.ModelPlacements.Count;
                        modfCount = merged.WorldModelPlacements.Count;
                    }
                }

                stagedAdts[(tx, ty)] = adt;
                if (painted) totalMccvPainted++;
                tier3Count++;
                records[(tx, ty)] = new TileRestoreRecord(
                    tx, ty, "Tier3_Pm4WdlMprl",
                    MccvPainted: painted,
                    MddfCount: mddfCount,
                    ModfCount: modfCount);
            }
        }

        // Assign map-wide unique IDs (reserving authentic Tier 1 IDs untouched) and write Tier 2 & 3 ADTs.
        int renumberedIds = stagedAdts.Count > 0
            ? MapObjectTransferService.RenumberMapWideUniqueIds(allPlacementsForIds)
            : 0;

        // Make every staged real neighbour visible before ghost border anchors are resolved.
        foreach ((var coord, _) in stagedAdts)
            writtenAdtsByCoord.TryAdd(coord, Path.Combine(outMapsDir, $"{MapName}_{coord.X}_{coord.Y}.adt"));

        void WriteRestoredAdt(int tx, int ty, LkAdtData adt, string outPath)
        {
            if (!donorOnly
                && fullGhostInferencePath is not null
                && ghostInference.GhostTiles.TryGetValue((tx, ty), out GhostTileConstraints? tileConstraints)
                && !tier1Families.ContainsKey((tx, ty)))
            {
                (adt, GhostTileAppliedCounts applied) = DevelopmentGhostConstraintApplier.Apply(
                    adt, tileConstraints, ghostInference, writtenAdtsByCoord, wlGuides,
                    protectedWmoBounds, allPlacementsForIds);
                ghostCounts.AddFrom(applied);
                ghostAppliedByTile[(tx, ty)] = applied;
            }
            LkAdtWriter.Write(outPath, adt, MapConversionTargetFormat.LkAdtV18);
            writtenAdtsByCoord[(tx, ty)] = outPath;
        }

        foreach (((int tx, int ty), LkAdtData staged) in stagedAdts
            .OrderBy(static kv => kv.Key.Y)
            .ThenBy(static kv => kv.Key.X))
        {
            LkAdtData finalAdt = allPlacementsForIds.TryGetValue((tx, ty), out TileObjectPlacements? placements)
                ? MapObjectTransferService.AttachPlacementsToAdt(staged, placements)
                : staged;
            WriteRestoredAdt(tx, ty, finalAdt, Path.Combine(outMapsDir, $"{MapName}_{tx}_{ty}.adt"));
        }

        Console.WriteLine(
            $"  [Tier 3] pm4OnlyTiles={tier3Count}, suppressedWmos={suppressedTier3Wmos}, renumberedIds={renumberedIds}");
        Console.Out.Flush();

        // â”€â”€ Tier 4: Ghost Tiles (absent tiles referenced by neighboring PM4 MSLK->MSPI->MSPV portals) â”€â”€
        int tier4Count = 0;
        if (!donorOnly)
        {
            HashSet<(int X, int Y)> presentPm4 = pm4Files.Keys.ToHashSet();
            var (ghostSamples, _) = MuseumPm4MapMerger.CollectGhostSamples(fullOrigDir, presentPm4, warnings);
            foreach (((int tx, int ty), List<(float X, float Y, float Z)> samples) in ghostSamples
                .OrderBy(static kv => kv.Key.Y)
                .ThenBy(static kv => kv.Key.X))
            {
                if (tileFilter is not null && !tileFilter.Contains((tx, ty)))
                    continue;
                if (samples.Count == 0 || records.ContainsKey((tx, ty)))
                    continue;

                float[,] neighbourField = MuseumPm4MapMerger.BuildNeighbourField(writtenAdtsByCoord, tx, ty);
                float[,] idwField = MuseumPm4MapMerger.BuildIdwField(samples, tx, ty);

                float[,]? wdlField = null;
                if (wdlSummary is not null && wdlSummary.TryGetTile(tx, ty, out WdlTileSummary? wdlTile) && wdlTile is not null)
                    wdlField = SampleResolverTo257(HybridTerrainHeightResolver.FromFallback(wdlTile, [], tx, ty));

                float[,] combined257 = new float[DenseSize, DenseSize];
                for (int y = 0; y < DenseSize; y++)
                {
                    for (int x = 0; x < DenseSize; x++)
                    {
                        float n = neighbourField[y, x];
                        if (float.IsFinite(n))
                            combined257[y, x] = n;
                        else if (wdlField is not null && float.IsFinite(wdlField[y, x]))
                            combined257[y, x] = wdlField[y, x];
                        else
                            combined257[y, x] = idwField[y, x];
                    }
                }

                byte[]? targetRgb = GetTargetMinimapRgb(tx, ty);
                LkAdtData ghostAdt = BuildAdtFromDense257(tx, ty, combined257, targetRgb, out bool painted);
                WriteRestoredAdt(tx, ty, ghostAdt, Path.Combine(outMapsDir, $"{MapName}_{tx}_{ty}.adt"));
                if (painted) totalMccvPainted++;
                tier4Count++;
                records[(tx, ty)] = new TileRestoreRecord(tx, ty, "Tier4_GhostPortal", MccvPainted: painted);
            }
        }

        Console.WriteLine($"  [Tier 4] ghostPortalTiles={tier4Count}");
        Console.Out.Flush();

        // â”€â”€ Tier 5: Remaining WDL-Only Missing Tiles â”€â”€
        int tier5Count = 0;
        if (!donorOnly && !skipWdlOnly && wdlSummary is not null)
        {
            for (int ty = 0; ty < 64; ty++)
            {
                for (int tx = 0; tx < 64; tx++)
                {
                    if (tileFilter is not null && !tileFilter.Contains((tx, ty)))
                        continue;
                    if (records.ContainsKey((tx, ty)))
                        continue;
                    if (!wdlSummary.TryGetTile(tx, ty, out WdlTileSummary? wdlTile) || wdlTile is null)
                        continue;

                    HybridTerrainHeightResolver resolver = HybridTerrainHeightResolver.FromFallback(wdlTile, [], tx, ty);
                    byte[]? targetRgb = GetTargetMinimapRgb(tx, ty);
                    LkAdtData wdlAdt = BuildDeterministicTerrainAdt(tx, ty, resolver, grid: null, targetRgb, out bool painted);
                    WriteRestoredAdt(tx, ty, wdlAdt, Path.Combine(outMapsDir, $"{MapName}_{tx}_{ty}.adt"));
                    if (painted) totalMccvPainted++;
                    tier5Count++;
                    records[(tx, ty)] = new TileRestoreRecord(tx, ty, "Tier5_WdlOnly", MccvPainted: painted);
                }
            }
        }

        Console.WriteLine($"  [Tier 5] wdlOnlyTiles={tier5Count}");
        Console.Out.Flush();

        // Write WDT + copy overlays (.wdl, .pm4, .wlw/.wlm/.wlq).
        string wdtPath = Path.Combine(outMapsDir, $"{MapName}.wdt");
        LkWdtWriter.Write(
            wdtPath,
            writtenAdtsByCoord.Keys.ToHashSet(),
            new LkWdtWriteOptions
            {
                HasMccv = totalMccvPainted > 0,
                HasBigAlpha = true,
            });

        int overlaysCopied = CopyOverlayFiles(fullOrigDir, outMapsDir);
        string reportPath = Path.Combine(fullOutRoot, ReportFileName);
        var report = new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["generated_utc"] = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture),
            ["original_dev_dir"] = fullOrigDir,
            ["minimap_dir"] = resolvedMinimapDir,
            ["wdl_path"] = File.Exists(resolvedWdlPath) ? resolvedWdlPath : null,
            ["output_maps_dir"] = outMapsDir,
            ["wdt_path"] = wdtPath,
            ["total_tiles_written"] = writtenAdtsByCoord.Count,
            ["donor_only"] = donorOnly,
            ["tier1_authentic"] = tier1Families.Count,
            ["tier2_verified_donors"] = tier2Count,
            ["tier2_geometry_accepted"] = tier2GeometryAccepted,
            ["tier2_albedo_rejected"] = tier2AlbedoRejected,
            ["tier2_rejected_candidates"] = tier2Rejected,
            ["tier2_wl_anchored"] = tier2WlAnchored,
            ["tier2_propagated"] = tier2Propagated,
            ["tier2_isolated"] = tier2Isolated,
            ["chunk_steepness_agreed"] = chunkSteepnessAgreed,
            ["chunk_steepness_swapped"] = chunkSteepnessSwapped,
            ["chunk_steepness_unmatched"] = chunkSteepnessUnmatched,
            ["chunk_steepness_tolerance"] = chunkSteepnessTolerance,
            ["chunk_steepness_filter"] = chunkSteepnessFilter,
            ["chunk_steepness_tiles"] = chunkSteepnessTiles,
            ["wl_file_count"] = wlFileCount,
            ["wl_tile_count"] = wlGuides.Count,
            ["tier3_pm4_wdl_mprl"] = tier3Count,
            ["tier4_ghost_portals"] = tier4Count,
            ["tier5_wdl_only"] = tier5Count,
            ["mccv_painted_tiles"] = totalMccvPainted,
            ["suppressed_tier2_wmos"] = suppressedTier2Wmos,
            ["suppressed_tier3_wmos"] = suppressedTier3Wmos,
            ["renumbered_unique_ids"] = renumberedIds,
            ["overlays_copied"] = overlaysCopied,
            ["warning_count"] = warnings.Count,
            ["warnings"] = warnings,
            ["thresholds"] = new
            {
                min_mprr_score = minMprrScore,
                min_minimap_corr = minMinimapCorr,
                min_geometry_score = minGeometryScore,
                min_macro_r = minMacroR,
                donor_max_relief_no_wdl = maxReliefNoWdl,
                skip_wdl_only = skipWdlOnly,
                donor_only = donorOnly,
                alpha_053_era_rank_weight = Alpha053EraRankWeight,
                chunk_steepness_filter = chunkSteepnessFilter,
                chunk_steepness_tolerance = chunkSteepnessTolerance,
            },
        };
        if (fullGhostInferencePath is not null)
        {
            report["ghost_inference_manifest"] = fullGhostInferencePath;
            report["ghost_constraints_applied"] = ghostCounts.ToReport();
            report["ghost_tiles_affected"] = ghostAppliedByTile.Count;
        }
        report["tiles"] = records.Values
            .OrderBy(static r => r.TileY)
            .ThenBy(static r => r.TileX)
            .Select(r =>
            {
                var row = new Dictionary<string, object?>(StringComparer.Ordinal)
                {
                    ["TileX"] = r.TileX,
                    ["TileY"] = r.TileY,
                    ["Tier"] = r.Tier,
                    ["DonorMap"] = r.DonorMap,
                    ["DonorTileX"] = r.DonorTileX,
                    ["DonorTileY"] = r.DonorTileY,
                    ["MprrScore"] = r.MprrScore,
                    ["MinimapCorr"] = r.MinimapCorr,
                    ["MccvPainted"] = r.MccvPainted,
                    ["MddfCount"] = r.MddfCount,
                    ["ModfCount"] = r.ModfCount,
                    ["ZScale"] = r.ZScale,
                    ["DeltaZ"] = r.DeltaZ,
                    ["ZAnchorSource"] = r.ZAnchorSource,
                    ["AlbedoAccepted"] = r.AlbedoAccepted,
                    ["GeometryScore"] = r.GeometryScore,
                    ["ChunkSteepness"] = r.ChunkSteepness is null
                        ? null
                        : new
                        {
                            agreed = r.ChunkSteepness.Agreed,
                            swapped = r.ChunkSteepness.Swapped,
                            unmatched = r.ChunkSteepness.Unmatched,
                            mean_agreement = r.ChunkSteepness.MeanAgreement,
                            tolerance = r.ChunkSteepness.Tolerance,
                            donor_count = r.ChunkSteepness.DonorCount,
                        },
                };
                if (ghostAppliedByTile.TryGetValue((r.TileX, r.TileY), out GhostTileAppliedCounts? gc))
                    row["ghost_constraints"] = gc.ToReport();
                return row;
            })
            .ToArray();
        File.WriteAllText(reportPath, JsonSerializer.Serialize(report, JsonOptions));

        Console.WriteLine(
            $"restore-development complete: total={writtenAdtsByCoord.Count} " +
            $"(T1={tier1Families.Count}, T2={tier2Count}, T3={tier3Count}, T4={tier4Count}, T5={tier5Count}, " +
            $"mccv={totalMccvPainted}, overlays={overlaysCopied}) -> {outMapsDir}");
        Console.WriteLine($"  Wrote report: {reportPath}");
        return 0;
    }

    private static LkAdtData BuildDeterministicTerrainAdt(
        int tileX,
        int tileY,
        HybridTerrainHeightResolver resolver,
        MprrTerrainGrid? grid,
        byte[]? minimapRgb,
        out bool painted)
    {
        LkAdtData blank = BlankAdtFactory.CreateBlank(MapName, tileX, tileY);
        LkMcnkData[] chunks = new LkMcnkData[ChunkCount];
        painted = false;

        for (int cy = 0; cy < ChunksPerAxis; cy++)
        {
            for (int cx = 0; cx < ChunksPerAxis; cx++)
            {
                int index = (cy * ChunksPerAxis) + cx;
                LkMcnkData source = blank.Chunks[index];
                TerrainChunkHeights heights = resolver.ResolveChunk(cx, cy);
                bool liquid = grid is not null && grid.ChunkHasLiquid(cx, cy);
                (float chunkPosX, float chunkPosY) = ChunkPosition(cx, cy, tileX, tileY);

                float baseHeight = heights.Heights.Length > 0 ? heights.Heights[0] : 0f;
                float[] relHeights = heights.Heights.Length > 0
                    ? heights.Heights.Select(h => h - baseHeight).ToArray()
                    : heights.Heights;

                byte[]? mccv = minimapRgb is not null
                    ? MacroRestoreCommand.PaintMccvFromMinimap(minimapRgb, cx, cy)
                    : source.MccvColors;
                if (minimapRgb is not null)
                    painted = true;

                chunks[index] = new LkMcnkData
                {
                    IndexX = cx,
                    IndexY = cy,
                    Flags = source.Flags | (liquid ? LiquidFlag : 0) | (minimapRgb is not null ? MccvFlag : 0),
                    AreaId = source.AreaId,
                    NLayers = source.NLayers,
                    HoleMask = source.HoleMask,
                    BaseHeight = baseHeight,
                    Heights = relHeights,
                    Normals = heights.Normals,
                    ShadowMap = source.ShadowMap,
                    AlphaMapData = source.AlphaMapData,
                    AlphaMapSize = source.AlphaMapSize,
                    Layers = source.Layers,
                    DoodadRefs = [],
                    WorldModelRefs = [],
                    LiquidData = source.LiquidData,
                    MccvColors = mccv,
                    MclvLighting = source.MclvLighting,
                    PosX = chunkPosX,
                    PosY = chunkPosY,
                    PosZ = baseHeight,
                };
            }
        }

        SnapChunkEdges(chunks);
        return new LkAdtData
        {
            MapName = MapName,
            TileX = tileX,
            TileY = tileY,
            TextureNames = blank.TextureNames,
            ModelNames = [],
            WorldModelNames = [],
            ModelPlacements = [],
            WorldModelPlacements = [],
            Chunks = chunks,
            MhdrFlags = blank.MhdrFlags,
            MfboFlightBounds = blank.MfboFlightBounds,
        };
    }

    private static float[,] SampleResolverTo257(HybridTerrainHeightResolver resolver)
    {
        float[,] field = new float[DenseSize, DenseSize];
        for (int y = 0; y < DenseSize; y++)
            for (int x = 0; x < DenseSize; x++)
                field[y, x] = float.NaN;

        for (int cy = 0; cy < ChunksPerAxis; cy++)
        {
            for (int cx = 0; cx < ChunksPerAxis; cx++)
            {
                TerrainChunkHeights ch = resolver.ResolveChunk(cx, cy);
                for (int i = 0; i < ch.Heights.Length && i < McvtCount; i++)
                {
                    TerrainVertexLattice.ResolveDenseCoordinates(cx, cy, i, out int sx, out int sy);
                    field[sy, sx] = ch.Heights[i];
                }
            }
        }

        return field;
    }

    private static LkAdtData BuildAdtFromDense257(
        int tileX,
        int tileY,
        float[,] field257,
        byte[]? minimapRgb,
        out bool painted)
    {
        LkAdtData blank = BlankAdtFactory.CreateBlank(MapName, tileX, tileY);
        LkMcnkData[] chunks = new LkMcnkData[ChunkCount];
        painted = false;

        for (int cy = 0; cy < ChunksPerAxis; cy++)
        {
            for (int cx = 0; cx < ChunksPerAxis; cx++)
            {
                int index = (cy * ChunksPerAxis) + cx;
                LkMcnkData source = blank.Chunks[index];
                (float chunkPosX, float chunkPosY) = ChunkPosition(cx, cy, tileX, tileY);

                float[] absHeights = new float[McvtCount];
                byte[] normals = new byte[McnrByteCount];
                for (int i = 0; i < McvtCount; i++)
                {
                    TerrainVertexLattice.ResolveDenseCoordinates(cx, cy, i, out int sx, out int sy);
                    absHeights[i] = float.IsFinite(field257[sy, sx]) ? field257[sy, sx] : 0f;
                    EncodeNormalFromField(field257, sx, sy, normals, i * 3);
                }

                float baseHeight = absHeights[0];
                float[] relHeights = new float[McvtCount];
                for (int i = 0; i < McvtCount; i++)
                    relHeights[i] = absHeights[i] - baseHeight;

                byte[]? mccv = minimapRgb is not null
                    ? MacroRestoreCommand.PaintMccvFromMinimap(minimapRgb, cx, cy)
                    : source.MccvColors;
                if (minimapRgb is not null)
                    painted = true;

                chunks[index] = new LkMcnkData
                {
                    IndexX = cx,
                    IndexY = cy,
                    Flags = source.Flags | (minimapRgb is not null ? MccvFlag : 0),
                    AreaId = source.AreaId,
                    NLayers = source.NLayers,
                    HoleMask = source.HoleMask,
                    BaseHeight = baseHeight,
                    Heights = relHeights,
                    Normals = normals,
                    ShadowMap = source.ShadowMap,
                    AlphaMapData = source.AlphaMapData,
                    AlphaMapSize = source.AlphaMapSize,
                    Layers = source.Layers,
                    DoodadRefs = [],
                    WorldModelRefs = [],
                    LiquidData = source.LiquidData,
                    MccvColors = mccv,
                    MclvLighting = source.MclvLighting,
                    PosX = chunkPosX,
                    PosY = chunkPosY,
                    PosZ = baseHeight,
                };
            }
        }

        SnapChunkEdges(chunks);
        return new LkAdtData
        {
            MapName = MapName,
            TileX = tileX,
            TileY = tileY,
            TextureNames = blank.TextureNames,
            ModelNames = [],
            WorldModelNames = [],
            ModelPlacements = [],
            WorldModelPlacements = [],
            Chunks = chunks,
            MhdrFlags = blank.MhdrFlags,
            MfboFlightBounds = blank.MfboFlightBounds,
        };
    }

    private static void EncodeNormalFromField(float[,] field, int sx, int sy, byte[] dest, int offset)
    {
        int xL = Math.Max(0, sx - 1);
        int xR = Math.Min(DenseSize - 1, sx + 1);
        int yU = Math.Max(0, sy - 1);
        int yD = Math.Min(DenseSize - 1, sy + 1);
        float dxSpan = Math.Max(1, xR - xL) * CellSpacing;
        float dySpan = Math.Max(1, yD - yU) * CellSpacing;
        float dzDx = (field[sy, xR] - field[sy, xL]) / dxSpan;
        float dzDy = (field[yD, sx] - field[yU, sx]) / dySpan;
        Vector3 n = Vector3.Normalize(new Vector3(dzDy, dzDx, 1f));
        dest[offset + 0] = unchecked((byte)(sbyte)Math.Clamp((int)MathF.Round(n.X * 127f), -127, 127));
        dest[offset + 1] = unchecked((byte)(sbyte)Math.Clamp((int)MathF.Round(n.Y * 127f), -127, 127));
        dest[offset + 2] = unchecked((byte)(sbyte)Math.Clamp((int)MathF.Round(n.Z * 127f), -127, 127));
    }

    private static (float X, float Y) ChunkPosition(int cx, int cy, int tileX, int tileY)
        => (MapOrigin - (tileY * TileSize) - (cy * ChunkSize),
            MapOrigin - (tileX * TileSize) - (cx * ChunkSize));

    private static void SnapChunkEdges(LkMcnkData[] chunks)
    {
        const int stride = 17;
        static float Abs(LkMcnkData c, int i) => c.BaseHeight + c.Heights[i];
        static void SetAbs(LkMcnkData c, int i, float z) => c.Heights[i] = z - c.BaseHeight;

        for (int cy = 0; cy < ChunksPerAxis; cy++)
        {
            for (int cx = 0; cx < ChunksPerAxis - 1; cx++)
            {
                LkMcnkData left = chunks[(cy * ChunksPerAxis) + cx];
                LkMcnkData right = chunks[(cy * ChunksPerAxis) + cx + 1];
                for (int row = 0; row < 9; row++)
                {
                    int li = (row * stride) + 8;
                    int ri = row * stride;
                    float z = (Abs(left, li) + Abs(right, ri)) * 0.5f;
                    SetAbs(left, li, z);
                    SetAbs(right, ri, z);
                }
            }
        }

        for (int cy = 0; cy < ChunksPerAxis - 1; cy++)
        {
            for (int cx = 0; cx < ChunksPerAxis; cx++)
            {
                LkMcnkData top = chunks[(cy * ChunksPerAxis) + cx];
                LkMcnkData bot = chunks[((cy + 1) * ChunksPerAxis) + cx];
                for (int col = 0; col < 9; col++)
                {
                    int ti = (8 * stride) + col;
                    int bi = col;
                    float z = (Abs(top, ti) + Abs(bot, bi)) * 0.5f;
                    SetAbs(top, ti, z);
                    SetAbs(bot, bi, z);
                }
            }
        }
    }

    /// <summary>Rank multiplier for 0.5.3 donors so 3.0.1 and 4.0.x win close ties.</summary>
    private const float Alpha053EraRankWeight = 0.85f;

    /// <summary>
    /// Reads the <c>donors</c> array of <c>mprr-donor-matches.json</c> and assigns a rank weight
    /// per donor map: 0.85 for 0.5.3/alpha-053 roots, 1.0 for 3.0.1 and 4.0.x roots.
    /// </summary>
    private static Dictionary<string, float> LoadEraRankWeights(string? mprrMatchesPath)
    {
        Dictionary<string, float> weights = new(StringComparer.OrdinalIgnoreCase);
        if (string.IsNullOrWhiteSpace(mprrMatchesPath) || !File.Exists(mprrMatchesPath))
            return weights;

        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(mprrMatchesPath));
        if (!doc.RootElement.TryGetProperty("donors", out JsonElement donors)
            || donors.ValueKind != JsonValueKind.Array)
            return weights;

        foreach (JsonElement entry in donors.EnumerateArray())
        {
            if (!entry.TryGetProperty("map", out JsonElement mapEl)
                || mapEl.ValueKind != JsonValueKind.String)
                continue;

            string map = mapEl.GetString() ?? string.Empty;
            string dir = entry.TryGetProperty("dir", out JsonElement dirEl)
                && dirEl.ValueKind == JsonValueKind.String
                ? dirEl.GetString() ?? string.Empty
                : string.Empty;

            bool is053 = dir.Contains("0.5.3", StringComparison.OrdinalIgnoreCase)
                || Regex.IsMatch(dir, @"(?:^|[\\/])(?:0?5_3|053|3368)(?:$|[\\/])", RegexOptions.IgnoreCase);
            weights[map] = is053 ? Alpha053EraRankWeight : 1f;
        }

        return weights;
    }

    private static Dictionary<(int X, int Y), List<DonorCandidate>> LoadTier2Candidates(
        string? mprrMatchesPath,
        string? macroMatchesPath,
        HashSet<(int X, int Y)> tier1Coords)
    {
        Dictionary<(int X, int Y), Dictionary<(string Map, int X, int Y), DonorCandidate>> merged = [];

        void AddOrMerge(int tx, int ty, DonorCandidate c)
        {
            if (tier1Coords.Contains((tx, ty)))
                return;
            if (!merged.TryGetValue((tx, ty), out var byDonor))
                merged[(tx, ty)] = byDonor = new(MapTileKeyComparer.Instance);
            var key = (c.DonorMap, c.DonorTileX, c.DonorTileY);
            if (byDonor.TryGetValue(key, out DonorCandidate? existing))
            {
                byDonor[key] = new DonorCandidate(
                    c.DonorMap, c.DonorTileX, c.DonorTileY,
                    existing.FromMprr || c.FromMprr,
                    MathF.Max(existing.MprrScore, c.MprrScore),
                    MathF.Max(existing.SteepIoU, c.SteepIoU),
                    MathF.Max(existing.CoverIoU, c.CoverIoU),
                    existing.FromMacro || c.FromMacro,
                    MathF.Max(existing.MacroR, c.MacroR));
            }
            else
            {
                byDonor[key] = c;
            }
        }

        if (!string.IsNullOrWhiteSpace(mprrMatchesPath) && File.Exists(mprrMatchesPath))
        {
            using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(mprrMatchesPath));
            if (doc.RootElement.TryGetProperty("fine_matches", out JsonElement fine) && fine.ValueKind == JsonValueKind.Array)
            {
                foreach (JsonElement item in fine.EnumerateArray())
                {
                    string transform = item.TryGetProperty("transform", out JsonElement trEl) ? trEl.GetString() ?? "" : "";
                    if (!string.Equals(transform, "Rot0", StringComparison.OrdinalIgnoreCase))
                        continue;

                    int tx = item.GetProperty("target_tile_x").GetInt32();
                    int ty = item.GetProperty("target_tile_y").GetInt32();
                    string donorMap = item.GetProperty("donor_map").GetString() ?? "";
                    int dx = item.GetProperty("donor_tile_x").GetInt32();
                    int dy = item.GetProperty("donor_tile_y").GetInt32();
                    float score = item.TryGetProperty("score", out JsonElement sEl) ? sEl.GetSingle() : 0f;
                    float steep = item.TryGetProperty("steep_iou", out JsonElement stEl) ? stEl.GetSingle() : 0f;
                    float cover = item.TryGetProperty("cover_iou", out JsonElement cEl) ? cEl.GetSingle() : 0f;
                    if (!string.IsNullOrWhiteSpace(donorMap))
                        AddOrMerge(tx, ty, new DonorCandidate(donorMap, dx, dy, true, score, steep, cover, false, 0f));
                }
            }
        }

        if (!string.IsNullOrWhiteSpace(macroMatchesPath) && File.Exists(macroMatchesPath))
        {
            using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(macroMatchesPath));
            if (doc.RootElement.TryGetProperty("regions", out JsonElement regions) && regions.ValueKind == JsonValueKind.Array)
            {
                foreach (JsonElement r in regions.EnumerateArray())
                {
                    string mirror = r.TryGetProperty("mirror_mode", out JsonElement mEl) ? mEl.GetString() ?? "" : "";
                    if (!string.Equals(mirror, "none", StringComparison.OrdinalIgnoreCase))
                        continue;

                    string donorMap = r.GetProperty("donor_map").GetString() ?? "";
                    float corr = r.TryGetProperty("correlation", out JsonElement cEl) ? cEl.GetSingle() : 0f;
                    JsonElement devTiles = r.GetProperty("dev_tiles");
                    JsonElement donorTiles = r.GetProperty("donor_tiles");
                    int devMinX = devTiles[0].GetInt32(), devMaxX = devTiles[1].GetInt32();
                    int devMinY = devTiles[2].GetInt32(), devMaxY = devTiles[3].GetInt32();
                    int donMinX = donorTiles[0].GetInt32(), donMinY = donorTiles[2].GetInt32();

                    for (int ty = devMinY; ty <= devMaxY; ty++)
                    {
                        for (int tx = devMinX; tx <= devMaxX; tx++)
                        {
                            int dtx = donMinX + (tx - devMinX);
                            int dty = donMinY + (ty - devMinY);
                            if ((uint)tx >= 64u || (uint)ty >= 64u || (uint)dtx >= 64u || (uint)dty >= 64u)
                                continue;
                            AddOrMerge(tx, ty, new DonorCandidate(donorMap, dtx, dty, false, 0f, 0f, 0f, true, corr));
                        }
                    }
                }
            }
        }

        Dictionary<(int X, int Y), List<DonorCandidate>> result = [];
        foreach ((var coord, var byDonor) in merged)
            result[coord] = byDonor.Values.ToList();
        return result;
    }

    private static float ComputeRgbPearson(byte[] a, byte[] b)
    {
        if (a.Length != b.Length || a.Length == 0)
            return 0f;

        double sumA = 0, sumB = 0;
        for (int i = 0; i < a.Length; i++) { sumA += a[i]; sumB += b[i]; }
        double meanA = sumA / a.Length;
        double meanB = sumB / b.Length;

        double num = 0, denA = 0, denB = 0;
        for (int i = 0; i < a.Length; i++)
        {
            double da = a[i] - meanA;
            double db = b[i] - meanB;
            num += da * db;
            denA += da * da;
            denB += db * db;
        }

        double denom = Math.Sqrt(denA * denB);
        return denom > 1e-6 ? (float)(num / denom) : 0f;
    }

    private static float ComputeMean(float[] arr)
    {
        if (arr.Length == 0) return 0f;
        double sum = 0;
        for (int i = 0; i < arr.Length; i++) sum += arr[i];
        return (float)(sum / arr.Length);
    }

    private static byte[]? LoadPngRgb256(string path)
    {
        try
        {
            using Image<Rgba32> img = Image.Load<Rgba32>(path);
            if (img.Width != MinimapSize || img.Height != MinimapSize)
                img.Mutate(ctx => ctx.Resize(MinimapSize, MinimapSize, KnownResamplers.Bicubic));
            return ImageToRgb(img);
        }
        catch { return null; }
    }

    private static byte[]? DecodeBlpRgb256(byte[] blpBytes)
    {
        try
        {
            using MemoryStream ms = new(blpBytes, writable: false);
            using BlpFile blp = new(ms);
            using Image<Rgba32> img = blp.GetImage(0);
            if (img.Width != MinimapSize || img.Height != MinimapSize)
                img.Mutate(ctx => ctx.Resize(MinimapSize, MinimapSize, KnownResamplers.Bicubic));
            return ImageToRgb(img);
        }
        catch { return null; }
    }

    private static byte[] ImageToRgb(Image<Rgba32> img)
    {
        byte[] rgb = new byte[MinimapSize * MinimapSize * 3];
        img.ProcessPixelRows(acc =>
        {
            for (int y = 0; y < MinimapSize; y++)
            {
                Span<Rgba32> row = acc.GetRowSpan(y);
                int dst = y * MinimapSize * 3;
                for (int x = 0; x < MinimapSize; x++)
                {
                    rgb[dst + (x * 3) + 0] = row[x].R;
                    rgb[dst + (x * 3) + 1] = row[x].G;
                    rgb[dst + (x * 3) + 2] = row[x].B;
                }
            }
        });
        return rgb;
    }

    private static Pm4MprrTileFeatures? LoadMprrFeatures(string pm4Path, string mapName, int tx, int ty)
    {
        try
        {
            IReadOnlyList<MprrBlock16> blocks = Pm4MprrAnalyzer.ParseFile(pm4Path);
            return blocks.Count > 0 ? Pm4MprrTileFeatures.FromBlocks(mapName, tx, ty, blocks, 64) : null;
        }
        catch { return null; }
    }

    private static Dictionary<(int X, int Y), SplitFamilyPaths> IndexSplitFamilies(string dir)
    {
        Dictionary<(int X, int Y), SplitFamilyPaths> result = [];
        string[] files = Directory.GetFiles(dir, "*.adt", SearchOption.TopDirectoryOnly);
        Array.Sort(files, StringComparer.OrdinalIgnoreCase);

        foreach (string file in files)
        {
            string stem = Path.GetFileNameWithoutExtension(file);
            if (stem.EndsWith("_tex0", StringComparison.OrdinalIgnoreCase)
                || stem.EndsWith("_tex1", StringComparison.OrdinalIgnoreCase)
                || stem.EndsWith("_obj0", StringComparison.OrdinalIgnoreCase)
                || stem.EndsWith("_obj1", StringComparison.OrdinalIgnoreCase)
                || stem.EndsWith("_lod", StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            Match m = AdtTileRegex().Match(Path.GetFileName(file));
            if (!m.Success
                || !int.TryParse(m.Groups[1].Value, NumberStyles.Integer, CultureInfo.InvariantCulture, out int x)
                || !int.TryParse(m.Groups[2].Value, NumberStyles.Integer, CultureInfo.InvariantCulture, out int y)
                || (uint)x >= 64u || (uint)y >= 64u)
            {
                continue;
            }

            if (new FileInfo(file).Length == 0)
                continue;

            string baseStem = Path.Combine(dir, stem);
            string? tex0 = File.Exists(baseStem + "_tex0.adt") ? baseStem + "_tex0.adt" : null;
            string? obj0 = File.Exists(baseStem + "_obj0.adt") ? baseStem + "_obj0.adt" : null;
            result.TryAdd((x, y), new SplitFamilyPaths(file, tex0, obj0, $"{x}_{y}", x, y));
        }

        return result;
    }

    private static Dictionary<(int X, int Y), string> IndexPm4Files(string dir)
    {
        Dictionary<(int X, int Y), string> result = [];
        foreach (string file in Directory.GetFiles(dir, "*.pm4", SearchOption.TopDirectoryOnly))
        {
            Match m = Pm4TileRegex().Match(Path.GetFileName(file));
            if (m.Success
                && int.TryParse(m.Groups[1].Value, NumberStyles.Integer, CultureInfo.InvariantCulture, out int x)
                && int.TryParse(m.Groups[2].Value, NumberStyles.Integer, CultureInfo.InvariantCulture, out int y)
                && (uint)x < 64u && (uint)y < 64u)
            {
                result.TryAdd((x, y), file);
            }
        }
        return result;
    }

    private static Dictionary<(int X, int Y), string> IndexTargetMinimaps(string dir)
    {
        Dictionary<(int X, int Y), string> result = [];
        if (!Directory.Exists(dir))
            return result;

        Regex rx = new(@"^" + Regex.Escape(MapName) + @"_(\d{1,2})_(\d{1,2})\.png$", RegexOptions.IgnoreCase);
        foreach (string file in Directory.GetFiles(dir, "*.png", SearchOption.TopDirectoryOnly))
        {
            Match m = rx.Match(Path.GetFileName(file));
            if (m.Success
                && int.TryParse(m.Groups[1].Value, NumberStyles.Integer, CultureInfo.InvariantCulture, out int x)
                && int.TryParse(m.Groups[2].Value, NumberStyles.Integer, CultureInfo.InvariantCulture, out int y)
                && (uint)x < 64u && (uint)y < 64u)
            {
                result.TryAdd((x, y), file);
            }
        }
        return result;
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

    private static int CopyOverlayFiles(string sourceDir, string outMapsDir)
    {
        int count = 0;
        foreach (string file in Directory.EnumerateFiles(sourceDir, "*", SearchOption.TopDirectoryOnly))
        {
            string ext = Path.GetExtension(file);
            if (ext.Equals(".pm4", StringComparison.OrdinalIgnoreCase)
                || ext.Equals(".wdl", StringComparison.OrdinalIgnoreCase)
                || ext.Equals(".wlw", StringComparison.OrdinalIgnoreCase)
                || ext.Equals(".wlm", StringComparison.OrdinalIgnoreCase)
                || ext.Equals(".wlq", StringComparison.OrdinalIgnoreCase))
            {
                File.Copy(file, Path.Combine(outMapsDir, Path.GetFileName(file)), overwrite: true);
                count++;
            }
        }
        return count;
    }

    private static bool RejectIfForbiddenEra(string? rawPath, string flagName)
    {
        if (string.IsNullOrWhiteSpace(rawPath))
            return false;
        string full = Path.GetFullPath(rawPath);
        if (MprrDonorMatchCommand.IsForbiddenDonorEra(rawPath) || MprrDonorMatchCommand.IsForbiddenDonorEra(full))
        {
            Console.Error.WriteLine(
                $"Error: Amendment A4 era guard rejected {flagName} path '{rawPath}' (3.3.5 donor roots are forbidden by default; pass --allow-any-era to override).");
            return true;
        }
        return false;
    }

    private static string NormalizeDir(string path) =>
        Path.GetFullPath(path).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);

    private static bool HasFlag(string[] args, string flag) =>
        args.Any(a => string.Equals(a, flag, StringComparison.OrdinalIgnoreCase));

    private static float ParseFloat(string[] args, string name, float defaultValue)
    {
        string? raw = GetOption(args, name);
        if (string.IsNullOrWhiteSpace(raw))
            return defaultValue;
        if (!float.TryParse(raw, NumberStyles.Float, CultureInfo.InvariantCulture, out float v) || !float.IsFinite(v))
            throw new ArgumentException($"Option '{name}' requires a finite float, got '{raw}'.");
        return v;
    }

    private static IReadOnlyList<string> GetOptions(string[] args, string longName, string? shortName = null)
    {
        List<string> values = [];
        for (int i = 0; i < args.Length; i++)
        {
            bool match = string.Equals(args[i], longName, StringComparison.OrdinalIgnoreCase)
                || (shortName is not null && string.Equals(args[i], shortName, StringComparison.OrdinalIgnoreCase));
            if (match && i + 1 < args.Length)
                values.Add(args[++i]);
        }
        return values;
    }

    private static string? GetOption(string[] args, string longName, string? shortName = null)
    {
        for (int i = 0; i < args.Length; i++)
        {
            bool match = string.Equals(args[i], longName, StringComparison.OrdinalIgnoreCase)
                || (shortName is not null && string.Equals(args[i], shortName, StringComparison.OrdinalIgnoreCase));
            if (match && i + 1 < args.Length)
                return args[i + 1];
        }
        return null;
    }

    private sealed class MapTileKeyComparer : IEqualityComparer<(string Map, int X, int Y)>
    {
        public static MapTileKeyComparer Instance { get; } = new();
        public bool Equals((string Map, int X, int Y) a, (string Map, int X, int Y) b) =>
            a.X == b.X && a.Y == b.Y && string.Equals(a.Map, b.Map, StringComparison.OrdinalIgnoreCase);
        public int GetHashCode((string Map, int X, int Y) k) =>
            HashCode.Combine(StringComparer.OrdinalIgnoreCase.GetHashCode(k.Map), k.X, k.Y);
    }
}
