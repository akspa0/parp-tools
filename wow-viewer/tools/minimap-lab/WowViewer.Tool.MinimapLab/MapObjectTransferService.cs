using System.Globalization;
using System.Numerics;
using System.Text.Json;
using System.Text.RegularExpressions;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Tool.MinimapLab;

/// <summary>
/// Single PM4-matched asset placement emitted by <c>Pm4ModelMatcherCommand</c> and consumed
/// by Tier 3 object transfer in <see cref="MapObjectTransferService"/>.
/// </summary>
public sealed record Pm4MatchedPlacementEntry(
    int TileX,
    int TileY,
    string ModelPath,
    string AssetKind,
    float PositionX,
    float PositionY,
    float PositionZ,
    float RotationX,
    float RotationY,
    float RotationZ,
    float Scale,
    float BoundsMinX,
    float BoundsMinY,
    float BoundsMinZ,
    float BoundsMaxX,
    float BoundsMaxY,
    float BoundsMaxZ,
    float Score,
    ushort DoodadSet = 0,
    ushort NameSet = 0,
    uint Pm4Ck24 = 0);

/// <summary>
/// Serializable manifest of PM4-matched model/WMO placements for a target map.
/// </summary>
public sealed record Pm4MatchedPlacementManifest(
    string TargetMap,
    int TotalEntries,
    IReadOnlyList<Pm4MatchedPlacementEntry> Entries);

/// <summary>
/// Resolved LK v18 placement tables (MMDX/MWMO/MDDF/MODF) for a single target tile.
/// </summary>
public sealed record TileObjectPlacements(
    List<string> ModelNames,
    List<string> WorldModelNames,
    List<LkMddfEntry> ModelPlacements,
    List<LkModfEntry> WorldModelPlacements,
    string SourceTag);

/// <summary>
/// Summary report of three-tier object transfer across all built tiles.
/// </summary>
public sealed record MapObjectTransferReport(
    int Tier1AuthoredTiles,
    int Tier2DonorTiles,
    int Tier3Pm4Tiles,
    int TotalMddf,
    int TotalModf,
    int SkippedMirroredDonors);

/// <summary>
/// Populates real LK v18 <c>MDDF</c>/<c>MODF</c>/<c>MMDX</c>/<c>MMID</c>/<c>MWMO</c>/<c>MWID</c>
/// and per-chunk <c>MCRF</c> references from three priority tiers:
/// <list type="number">
///   <item>Tier 1: Authentic <c>_obj0.adt</c> (Cataclysm split-format) or root <c>.adt</c> placements in the guide map directory.</item>
///   <item>Tier 2: Matched verbatim donor tile or 4x4-chunk placements from <c>--donor-manifest</c> using proper rigid D4 rotations only (never mirrored), Z-rebased to the fused terrain, and PM4-gated when MPRR is present.</item>
///   <item>Tier 3: Optional <c>--pm4-placements</c> manifest merged with 4-yd duplicate suppression.</item>
/// </list>
/// </summary>
public static class MapObjectTransferService
{
    public const float MapOrigin = 17066.666f;
    public const float TileSize = 533.3333333f;
    public const float ChunkSize = TileSize / 16f;
    public const float DefaultDoodadChunkPadding = 8.0f;
    public const float DefaultWmoFallbackRadius = 32.0f;
    public const float DefaultPm4GatePadding = 8.0f;
    public const float DefaultPm4GateVisualCorrBypass = 0.80f;
    public const float DefaultDuplicateRadiusYards = 4.0f;

    private const int ChunksPerAxis = 16;
    private const int MaxTileCoord = 63;

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNameCaseInsensitive = true,
    };

    /// <summary>
    /// Returns <see langword="true"/> only for orientation-preserving proper rigid rotations
    /// (<c>Identity</c>, <c>Rot90</c>, <c>Rot180</c>, <c>Rot270</c>). Mirrored transforms
    /// (<c>FlipX</c>, <c>FlipY</c>, <c>Transpose</c>, <c>AntiTranspose</c>) return <see langword="false"/>.
    /// </summary>
    public static bool IsProperRigidRotation(DonorDihedralTransform transform) => transform is
        DonorDihedralTransform.Identity or
        DonorDihedralTransform.Rot90 or
        DonorDihedralTransform.Rot180 or
        DonorDihedralTransform.Rot270;

    /// <summary>
    /// Loads a <see cref="Pm4MatchedPlacementManifest"/> from disk.
    /// </summary>
    public static Pm4MatchedPlacementManifest LoadPm4PlacementManifest(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        string fullPath = Path.GetFullPath(path);
        if (!File.Exists(fullPath))
            throw new FileNotFoundException($"PM4 placements manifest not found: '{fullPath}'.", fullPath);

        return JsonSerializer.Deserialize<Pm4MatchedPlacementManifest>(File.ReadAllText(fullPath), JsonOptions)
            ?? throw new InvalidDataException($"Failed to parse PM4 placements manifest '{fullPath}'.");
    }

    /// <summary>
    /// Runs the full 3-tier object transfer pipeline across all fused target tiles.
    /// </summary>
    public static (Dictionary<(int TileX, int TileY), TileObjectPlacements> PlacementsByTile, MapObjectTransferReport Report)
        TransferAll(
            string mapName,
            string? guideMapDir,
            IReadOnlyDictionary<(int TileX, int TileY), GuidedTileHeight> fusedTiles,
            string? donorManifestPath = null,
            float donorObjectMinScore = 0.85f,
            string? pm4PlacementsPath = null,
            bool preserveRealAdts = true,
            TextWriter? output = null,
            TextWriter? error = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(mapName);
        ArgumentNullException.ThrowIfNull(fusedTiles);

        TextWriter logOut = output ?? TextWriter.Null;
        TextWriter logErr = error ?? TextWriter.Null;

        Dictionary<(int TileX, int TileY), TileObjectPlacements> placementsByTile = new();
        int tier1AuthoredTiles = 0;
        int tier2DonorTiles = 0;
        int tier3Pm4Tiles = 0;
        int skippedMirroredDonors = 0;

        // Tier 1: Authentic _obj0.adt + root .adt placements from guideMapDir.
        Dictionary<(int TileX, int TileY), string> obj0Paths = new();
        Dictionary<(int TileX, int TileY), string> rootAdtPaths = new();
        Dictionary<(int TileX, int TileY), string> pm4Paths = new();

        if (!string.IsNullOrWhiteSpace(guideMapDir) && Directory.Exists(guideMapDir))
        {
            IndexGuideObjectFiles(Path.GetFullPath(guideMapDir), mapName.Trim(), obj0Paths, rootAdtPaths, pm4Paths);

            foreach ((int TileX, int TileY) coord in fusedTiles.Keys.OrderBy(static k => k.TileY).ThenBy(static k => k.TileX))
            {
                obj0Paths.TryGetValue(coord, out string? obj0Path);
                rootAdtPaths.TryGetValue(coord, out string? rootPath);
                TileObjectPlacements? tier1 = LoadTier1FromPaths(obj0Path, rootPath, logErr);
                if (tier1 is not null)
                {
                    placementsByTile[coord] = tier1;
                    tier1AuthoredTiles++;
                }
            }
        }

        // Tier 2: Matched verbatim donor tile / 4x4-chunk placements from donor manifest (rigid rotations only).
        if (!string.IsNullOrWhiteSpace(donorManifestPath) && File.Exists(donorManifestPath))
        {
            DonorMatchManifest? manifest = null;
            try
            {
                manifest = JsonSerializer.Deserialize<DonorMatchManifest>(File.ReadAllText(Path.GetFullPath(donorManifestPath)), JsonOptions);
            }
            catch (Exception ex) when (ex is IOException or JsonException)
            {
                logErr.WriteLine($"Warning: failed to read donor manifest '{donorManifestPath}' for object transfer: {ex.Message}");
            }

            if (manifest is not null)
            {
                TransferTier2DonorObjects(
                    manifest,
                    fusedTiles,
                    placementsByTile,
                    pm4Paths,
                    donorObjectMinScore,
                    preserveRealAdts,
                    logOut,
                    logErr,
                    out tier2DonorTiles,
                    out skippedMirroredDonors);
            }
        }

        // Tier 3: Optional --pm4-placements manifest merged with 4-yd duplicate suppression.
        if (!string.IsNullOrWhiteSpace(pm4PlacementsPath))
        {
            Pm4MatchedPlacementManifest pm4Manifest = LoadPm4PlacementManifest(pm4PlacementsPath);
            tier3Pm4Tiles = MergeTier3Pm4Manifest(pm4Manifest, fusedTiles.Keys, placementsByTile);
        }

        int totalMddf = 0;
        int totalModf = 0;
        foreach (TileObjectPlacements p in placementsByTile.Values)
        {
            totalMddf += p.ModelPlacements.Count;
            totalModf += p.WorldModelPlacements.Count;
        }

        MapObjectTransferReport report = new(
            Tier1AuthoredTiles: tier1AuthoredTiles,
            Tier2DonorTiles: tier2DonorTiles,
            Tier3Pm4Tiles: tier3Pm4Tiles,
            TotalMddf: totalMddf,
            TotalModf: totalModf,
            SkippedMirroredDonors: skippedMirroredDonors);

        return (placementsByTile, report);
    }

    /// <summary>
    /// Merges a Tier 3 <see cref="Pm4MatchedPlacementManifest"/> directly onto a set of target tile coordinates
    /// (also usable in non-guided map builds).
    /// </summary>
    public static int MergeTier3Pm4Manifest(
        Pm4MatchedPlacementManifest manifest,
        IEnumerable<(int TileX, int TileY)> targetCoords,
        Dictionary<(int TileX, int TileY), TileObjectPlacements> placementsByTile,
        float duplicateRadiusYards = DefaultDuplicateRadiusYards)
    {
        ArgumentNullException.ThrowIfNull(manifest);
        ArgumentNullException.ThrowIfNull(targetCoords);
        ArgumentNullException.ThrowIfNull(placementsByTile);

        HashSet<(int TileX, int TileY)> allowedCoords = targetCoords.ToHashSet();
        Dictionary<(int TileX, int TileY), List<Pm4MatchedPlacementEntry>> grouped = new();
        foreach (Pm4MatchedPlacementEntry entry in manifest.Entries)
        {
            (int TileX, int TileY) coord = (entry.TileX, entry.TileY);
            if (!allowedCoords.Contains(coord))
                continue;
            if (!grouped.TryGetValue(coord, out List<Pm4MatchedPlacementEntry>? list))
                grouped[coord] = list = [];
            list.Add(entry);
        }

        int tier3Tiles = 0;
        foreach (((int TileX, int TileY) coord, List<Pm4MatchedPlacementEntry> entries) in grouped.OrderBy(static kv => kv.Key.TileY).ThenBy(static kv => kv.Key.TileX))
        {
            placementsByTile.TryGetValue(coord, out TileObjectPlacements? existing);
            int beforeCount = existing is null ? 0 : existing.ModelPlacements.Count + existing.WorldModelPlacements.Count;
            TileObjectPlacements merged = MergePm4Placements(existing, entries, duplicateRadiusYards);
            int afterCount = merged.ModelPlacements.Count + merged.WorldModelPlacements.Count;
            if (afterCount > beforeCount)
            {
                placementsByTile[coord] = merged;
                tier3Tiles++;
            }
        }

        return tier3Tiles;
    }

    /// <summary>
    /// Loads authentic Tier 1 placements for a single tile from <paramref name="guideMapDir"/>,
    /// preferring <c>_obj0.adt</c> (checking both unpadded and zero-padded names, case-insensitive)
    /// and falling back to root <c>.adt</c>.
    /// </summary>
    public static TileObjectPlacements? LoadTier1TilePlacements(
        string guideMapDir,
        string mapName,
        int tileX,
        int tileY,
        TextWriter? error = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(guideMapDir);
        ArgumentException.ThrowIfNullOrWhiteSpace(mapName);

        string fullGuideDir = Path.GetFullPath(guideMapDir);
        if (!Directory.Exists(fullGuideDir))
            return null;

        string? obj0Path = ResolveTileFile(fullGuideDir, mapName.Trim(), tileX, tileY, "_obj0.adt");
        string? rootPath = ResolveTileFile(fullGuideDir, mapName.Trim(), tileX, tileY, ".adt");
        return LoadTier1FromPaths(obj0Path, rootPath, error ?? TextWriter.Null);
    }

    /// <summary>
    /// Converts an <see cref="AdtPlacementCatalog"/> (Tier 1 authentic) into normalized LK v18 placement tables,
    /// preserving world positions, rotations, bounds, and converting raw MODF <c>ushort</c> scale (<c>0</c> → <c>1.0f</c>).
    /// </summary>
    public static TileObjectPlacements? ConvertCatalogToTilePlacements(AdtPlacementCatalog catalog, string sourceTag = "Tier1_Authored")
    {
        ArgumentNullException.ThrowIfNull(catalog);
        if (catalog.ModelPlacements.Count == 0 && catalog.WorldModelPlacements.Count == 0)
            return null;

        List<string> modelNames = [];
        Dictionary<string, int> modelNameIds = new(StringComparer.OrdinalIgnoreCase);
        List<LkMddfEntry> mddf = new(catalog.ModelPlacements.Count);

        foreach (AdtModelPlacement p in catalog.ModelPlacements)
        {
            string modelPath = ResolveCatalogModelPath(p.ModelPath, p.NameId, catalog.ModelNames);
            if (string.IsNullOrWhiteSpace(modelPath))
                continue;

            int nameId = GetOrAddNameId(modelNames, modelNameIds, modelPath);
            float scale = float.IsFinite(p.Scale) && p.Scale > 0f ? p.Scale : 1.0f;
            mddf.Add(new LkMddfEntry(nameId, p.UniqueId, p.Position, p.Rotation, scale));
        }

        List<string> wmoNames = [];
        Dictionary<string, int> wmoNameIds = new(StringComparer.OrdinalIgnoreCase);
        List<LkModfEntry> modf = new(catalog.WorldModelPlacements.Count);

        foreach (AdtWorldModelPlacement w in catalog.WorldModelPlacements)
        {
            string modelPath = ResolveCatalogModelPath(w.ModelPath, w.NameId, catalog.WorldModelNames);
            if (string.IsNullOrWhiteSpace(modelPath))
                continue;

            int nameId = GetOrAddNameId(wmoNames, wmoNameIds, modelPath);
            float scale = w.Scale == 0 ? 1.0f : w.Scale / 1024f;
            (Vector3 bMin, Vector3 bMax) = NormalizeBounds(w.BoundsMin, w.BoundsMax);
            modf.Add(new LkModfEntry(
                nameId,
                w.UniqueId,
                w.Position,
                w.Rotation,
                bMin,
                bMax,
                w.Flags,
                w.DoodadSet,
                w.NameSet,
                scale));
        }

        if (mddf.Count == 0 && modf.Count == 0)
            return null;

        return new TileObjectPlacements(modelNames, wmoNames, mddf, modf, sourceTag);
    }

    /// <summary>
    /// Transforms donor tile (or sub-tile patch) placements from donor tile (<paramref name="donorTileX"/>,
    /// <paramref name="donorTileY"/>) into target tile (<paramref name="targetTileX"/>, <paramref name="targetTileY"/>)
    /// under a proper rigid D4 rotation, rebasing world Z by <c>H_fused - H_donor</c> and optionally
    /// gating WMOs against target PM4 <c>MPRR</c>/<c>MPRL</c>.
    /// </summary>
    public static bool TryTransformDonorPlacements(
        AdtPlacementCatalog donorCatalog,
        float[,] donorHeight257,
        int donorTileX,
        int donorTileY,
        int donorChunkX,
        int donorChunkY,
        int targetTileX,
        int targetTileY,
        int targetChunkX,
        int targetChunkY,
        int sizeChunks,
        DonorDihedralTransform transform,
        float[,] targetFusedHeight257,
        TileObjectPlacements? accumulateInto,
        out TileObjectPlacements? result,
        out bool skippedMirrored,
        MprrTerrainGrid? targetMprr = null,
        IReadOnlyList<Vector2>? targetMprlWorldXy = null,
        float visualCorr = 0f)
    {
        ArgumentNullException.ThrowIfNull(donorCatalog);
        ArgumentNullException.ThrowIfNull(donorHeight257);
        ArgumentNullException.ThrowIfNull(targetFusedHeight257);

        if (!IsProperRigidRotation(transform))
        {
            skippedMirrored = true;
            result = accumulateInto;
            return false;
        }

        skippedMirrored = false;

        List<string> modelNames = accumulateInto is not null ? [.. accumulateInto.ModelNames] : [];
        Dictionary<string, int> modelNameIds = BuildNameIdLookup(modelNames);
        List<LkMddfEntry> mddf = accumulateInto is not null ? [.. accumulateInto.ModelPlacements] : [];

        List<string> wmoNames = accumulateInto is not null ? [.. accumulateInto.WorldModelNames] : [];
        Dictionary<string, int> wmoNameIds = BuildNameIdLookup(wmoNames);
        List<LkModfEntry> modf = accumulateInto is not null ? [.. accumulateInto.WorldModelPlacements] : [];

        int nextUniqueId = ComputeNextUniqueId(mddf, modf);
        float patchSpan = sizeChunks * ChunkSize;
        bool isWholeTile = sizeChunks >= ChunksPerAxis && donorChunkX == 0 && donorChunkY == 0 && targetChunkX == 0 && targetChunkY == 0;

        float donorPatchOriginX = MapOrigin - (donorTileY * TileSize) - (donorChunkY * ChunkSize);
        float donorPatchOriginY = MapOrigin - (donorTileX * TileSize) - (donorChunkX * ChunkSize);
        float targetPatchOriginX = MapOrigin - (targetTileY * TileSize) - (targetChunkY * ChunkSize);
        float targetPatchOriginY = MapOrigin - (targetTileX * TileSize) - (targetChunkX * ChunkSize);

        float donorTileOriginX = MapOrigin - (donorTileY * TileSize);
        float donorTileOriginY = MapOrigin - (donorTileX * TileSize);
        float targetTileOriginX = MapOrigin - (targetTileY * TileSize);
        float targetTileOriginY = MapOrigin - (targetTileX * TileSize);

        bool includeMaxCol = donorChunkX + sizeChunks >= ChunksPerAxis;
        bool includeMaxRow = donorChunkY + sizeChunks >= ChunksPerAxis;
        float yawDelta = GetProperRotationYawDeltaDegrees(transform);

        int addedCount = 0;

        foreach (AdtModelPlacement p in donorCatalog.ModelPlacements)
        {
            if (!IsFiniteVector(p.Position))
                continue;

            float u = donorPatchOriginY - p.Position.Y; // local col in yards
            float v = donorPatchOriginX - p.Position.X; // local row in yards

            if (!IsInsideDonorPatch(u, v, patchSpan, isWholeTile, includeMaxCol, includeMaxRow))
                continue;

            (float uNew, float vNew) = ApplyProperRotationForward(u, v, patchSpan, transform);
            float newX = targetPatchOriginX - vNew;
            float newY = targetPatchOriginY - uNew;

            float hDonor = SampleHeightAtWorldXy(donorHeight257, donorTileOriginX, donorTileOriginY, p.Position.X, p.Position.Y);
            float hFused = SampleHeightAtWorldXy(targetFusedHeight257, targetTileOriginX, targetTileOriginY, newX, newY);
            float dz = hFused - hDonor;

            Vector3 newPos = new(newX, newY, p.Position.Z + dz);
            Vector3 newRot = new(p.Rotation.X, p.Rotation.Y, NormalizeDegrees(p.Rotation.Z + yawDelta));
            float scale = float.IsFinite(p.Scale) && p.Scale > 0f ? p.Scale : 1.0f;

            string modelPath = ResolveCatalogModelPath(p.ModelPath, p.NameId, donorCatalog.ModelNames);
            if (string.IsNullOrWhiteSpace(modelPath))
                continue;

            int nameId = GetOrAddNameId(modelNames, modelNameIds, modelPath);
            mddf.Add(new LkMddfEntry(nameId, nextUniqueId++, newPos, newRot, scale));
            addedCount++;
        }

        foreach (AdtWorldModelPlacement w in donorCatalog.WorldModelPlacements)
        {
            if (!IsFiniteVector(w.Position))
                continue;

            float u = donorPatchOriginY - w.Position.Y;
            float v = donorPatchOriginX - w.Position.X;

            if (!IsInsideDonorPatch(u, v, patchSpan, isWholeTile, includeMaxCol, includeMaxRow))
                continue;

            (float uNew, float vNew) = ApplyProperRotationForward(u, v, patchSpan, transform);
            float newX = targetPatchOriginX - vNew;
            float newY = targetPatchOriginY - uNew;

            float hDonor = SampleHeightAtWorldXy(donorHeight257, donorTileOriginX, donorTileOriginY, w.Position.X, w.Position.Y);
            float hFused = SampleHeightAtWorldXy(targetFusedHeight257, targetTileOriginX, targetTileOriginY, newX, newY);
            float dz = hFused - hDonor;

            Vector3 newPos = new(newX, newY, w.Position.Z + dz);
            Vector3 newRot = new(w.Rotation.X, w.Rotation.Y, NormalizeDegrees(w.Rotation.Z + yawDelta));

            (Vector3 srcMin, Vector3 srcMax) = NormalizeBounds(w.BoundsMin, w.BoundsMax);
            Vector3 newMin = Vector3.Zero;
            Vector3 newMax = Vector3.Zero;
            if (HasNonZeroBounds(srcMin, srcMax))
            {
                (newMin, newMax) = TransformBoundsForward(
                    srcMin,
                    srcMax,
                    donorPatchOriginX,
                    donorPatchOriginY,
                    targetPatchOriginX,
                    targetPatchOriginY,
                    patchSpan,
                    transform,
                    dz);
            }

            if (targetMprr is not null &&
                !PassesPm4WmoGate(targetMprr, targetMprlWorldXy, targetTileOriginX, targetTileOriginY, newPos, newMin, newMax, visualCorr))
            {
                continue;
            }

            string modelPath = ResolveCatalogModelPath(w.ModelPath, w.NameId, donorCatalog.WorldModelNames);
            if (string.IsNullOrWhiteSpace(modelPath))
                continue;

            float scale = w.Scale == 0 ? 1.0f : w.Scale / 1024f;
            int nameId = GetOrAddNameId(wmoNames, wmoNameIds, modelPath);
            modf.Add(new LkModfEntry(
                nameId,
                nextUniqueId++,
                newPos,
                newRot,
                newMin,
                newMax,
                w.Flags,
                w.DoodadSet,
                w.NameSet,
                scale));
            addedCount++;
        }

        if (addedCount == 0 && accumulateInto is null)
        {
            result = null;
            return false;
        }

        string tag = accumulateInto is not null ? accumulateInto.SourceTag : "Tier2_Donor";
        result = new TileObjectPlacements(modelNames, wmoNames, mddf, modf, tag);
        return addedCount > 0;
    }

    /// <summary>
    /// Merges Tier 3 <see cref="Pm4MatchedPlacementEntry"/> entries into an optional existing
    /// <see cref="TileObjectPlacements"/>, suppressing any entry within <paramref name="duplicateRadiusYards"/>
    /// of an existing placement with the same normalized <c>ModelPath</c>, and generating fresh
    /// <c>UniqueId</c> values strictly above all existing IDs.
    /// </summary>
    public static TileObjectPlacements MergePm4Placements(
        TileObjectPlacements? existing,
        IReadOnlyList<Pm4MatchedPlacementEntry> entries,
        float duplicateRadiusYards = DefaultDuplicateRadiusYards)
    {
        ArgumentNullException.ThrowIfNull(entries);

        List<string> modelNames = existing is not null ? [.. existing.ModelNames] : [];
        Dictionary<string, int> modelNameIds = BuildNameIdLookup(modelNames);
        List<LkMddfEntry> mddf = existing is not null ? [.. existing.ModelPlacements] : [];

        List<string> wmoNames = existing is not null ? [.. existing.WorldModelNames] : [];
        Dictionary<string, int> wmoNameIds = BuildNameIdLookup(wmoNames);
        List<LkModfEntry> modf = existing is not null ? [.. existing.WorldModelPlacements] : [];

        int nextUniqueId = ComputeNextUniqueId(mddf, modf);
        float dupRadiusSq = MathF.Max(0f, duplicateRadiusYards) * MathF.Max(0f, duplicateRadiusYards);
        int addedCount = 0;

        foreach (Pm4MatchedPlacementEntry entry in entries)
        {
            if (string.IsNullOrWhiteSpace(entry.ModelPath))
                continue;

            Vector3 pos = new(entry.PositionX, entry.PositionY, entry.PositionZ);
            if (!IsFiniteVector(pos))
                continue;

            Vector3 rot = new(
                float.IsFinite(entry.RotationX) ? entry.RotationX : 0f,
                float.IsFinite(entry.RotationY) ? entry.RotationY : 0f,
                float.IsFinite(entry.RotationZ) ? entry.RotationZ : 0f);
            float scale = float.IsFinite(entry.Scale) && entry.Scale > 0f ? entry.Scale : 1.0f;
            string normalizedPath = NormalizeModelPath(entry.ModelPath);

            bool isWmo = string.Equals(entry.AssetKind, "wmo", StringComparison.OrdinalIgnoreCase)
                || (string.IsNullOrWhiteSpace(entry.AssetKind) && normalizedPath.EndsWith(".wmo", StringComparison.OrdinalIgnoreCase));

            if (isWmo)
            {
                if (IsDuplicateWmo(wmoNames, modf, normalizedPath, pos, dupRadiusSq))
                    continue;

                int nameId = GetOrAddNameId(wmoNames, wmoNameIds, normalizedPath);
                (Vector3 bMin, Vector3 bMax) = NormalizeBounds(
                    new Vector3(entry.BoundsMinX, entry.BoundsMinY, entry.BoundsMinZ),
                    new Vector3(entry.BoundsMaxX, entry.BoundsMaxY, entry.BoundsMaxZ));

                modf.Add(new LkModfEntry(
                    nameId,
                    nextUniqueId++,
                    pos,
                    rot,
                    bMin,
                    bMax,
                    Flags: 0,
                    entry.DoodadSet,
                    entry.NameSet,
                    scale));
                addedCount++;
            }
            else
            {
                if (IsDuplicateDoodad(modelNames, mddf, normalizedPath, pos, dupRadiusSq))
                    continue;

                int nameId = GetOrAddNameId(modelNames, modelNameIds, normalizedPath);
                mddf.Add(new LkMddfEntry(nameId, nextUniqueId++, pos, rot, scale));
                addedCount++;
            }
        }

        string tag = existing is null
            ? "Tier3_PM4"
            : (addedCount > 0 && !existing.SourceTag.Contains("Tier3_PM4", StringComparison.Ordinal)
                ? $"{existing.SourceTag}+Tier3_PM4"
                : existing.SourceTag);

        return new TileObjectPlacements(modelNames, wmoNames, mddf, modf, tag);
    }

    /// <summary>
    /// Computes per-chunk <c>MCRF</c> index lists (<c>DoodadRefs</c> and <c>WorldModelRefs</c>) for all
    /// 256 <c>MCNK</c> chunks (<c>chunkY * 16 + chunkX</c>) of tile (<paramref name="tileX"/>, <paramref name="tileY"/>).
    /// </summary>
    public static (List<int>[] DoodadRefsByChunk, List<int>[] WorldModelRefsByChunk) AssignChunkObjectRefs(
        int tileX,
        int tileY,
        IReadOnlyList<LkMddfEntry> modelPlacements,
        IReadOnlyList<LkModfEntry> worldModelPlacements,
        float doodadPaddingYards = DefaultDoodadChunkPadding,
        float wmoFallbackRadiusYards = DefaultWmoFallbackRadius)
    {
        ArgumentNullException.ThrowIfNull(modelPlacements);
        ArgumentNullException.ThrowIfNull(worldModelPlacements);

        List<int>[] doodadRefs = new List<int>[ChunksPerAxis * ChunksPerAxis];
        List<int>[] wmoRefs = new List<int>[ChunksPerAxis * ChunksPerAxis];

        for (int i = 0; i < doodadRefs.Length; i++)
        {
            doodadRefs[i] = [];
            wmoRefs[i] = [];
        }

        float tileOriginX = MapOrigin - (tileY * TileSize);
        float tileOriginY = MapOrigin - (tileX * TileSize);

        for (int chunkY = 0; chunkY < ChunksPerAxis; chunkY++)
        {
            float chunkMaxX = tileOriginX - (chunkY * ChunkSize);
            float chunkMinX = chunkMaxX - ChunkSize;

            for (int chunkX = 0; chunkX < ChunksPerAxis; chunkX++)
            {
                float chunkMaxY = tileOriginY - (chunkX * ChunkSize);
                float chunkMinY = chunkMaxY - ChunkSize;
                int chunkIdx = (chunkY * ChunksPerAxis) + chunkX;

                List<int> dList = doodadRefs[chunkIdx];
                for (int i = 0; i < modelPlacements.Count; i++)
                {
                    Vector3 p = modelPlacements[i].Position;
                    if (p.X >= chunkMinX - doodadPaddingYards && p.X <= chunkMaxX + doodadPaddingYards &&
                        p.Y >= chunkMinY - doodadPaddingYards && p.Y <= chunkMaxY + doodadPaddingYards)
                    {
                        dList.Add(i);
                    }
                }

                List<int> wList = wmoRefs[chunkIdx];
                for (int i = 0; i < worldModelPlacements.Count; i++)
                {
                    LkModfEntry w = worldModelPlacements[i];
                    if (HasNonZeroBounds(w.BoundsMin, w.BoundsMax))
                    {
                        float wMinX = MathF.Min(w.BoundsMin.X, w.BoundsMax.X);
                        float wMaxX = MathF.Max(w.BoundsMin.X, w.BoundsMax.X);
                        float wMinY = MathF.Min(w.BoundsMin.Y, w.BoundsMax.Y);
                        float wMaxY = MathF.Max(w.BoundsMin.Y, w.BoundsMax.Y);
                        if (wMaxX >= chunkMinX && wMinX <= chunkMaxX &&
                            wMaxY >= chunkMinY && wMinY <= chunkMaxY)
                        {
                            wList.Add(i);
                        }
                    }
                    else if (w.Position.X >= chunkMinX - wmoFallbackRadiusYards && w.Position.X <= chunkMaxX + wmoFallbackRadiusYards &&
                             w.Position.Y >= chunkMinY - wmoFallbackRadiusYards && w.Position.Y <= chunkMaxY + wmoFallbackRadiusYards)
                    {
                        wList.Add(i);
                    }
                }
            }
        }

        return (doodadRefs, wmoRefs);
    }

    /// <summary>
    /// Attaches <paramref name="placements"/> (names, MDDF/MODF lists, and per-chunk MCRF refs)
    /// to an <see cref="LkAdtData"/> instance, returning a new <see cref="LkAdtData"/> ready for <see cref="LkAdtWriter.Build"/>.
    /// </summary>
    public static LkAdtData AttachPlacementsToAdt(LkAdtData adt, TileObjectPlacements placements)
    {
        ArgumentNullException.ThrowIfNull(adt);
        ArgumentNullException.ThrowIfNull(placements);

        (List<int>[] doodadRefsByChunk, List<int>[] wmoRefsByChunk) = AssignChunkObjectRefs(
            adt.TileX,
            adt.TileY,
            placements.ModelPlacements,
            placements.WorldModelPlacements);

        List<LkMcnkData> updatedChunks = new(adt.Chunks.Count);
        foreach (LkMcnkData chunk in adt.Chunks)
        {
            int chunkIdx = ((uint)chunk.IndexX < ChunksPerAxis && (uint)chunk.IndexY < ChunksPerAxis)
                ? (chunk.IndexY * ChunksPerAxis) + chunk.IndexX
                : -1;

            updatedChunks.Add(new LkMcnkData
            {
                IndexX = chunk.IndexX,
                IndexY = chunk.IndexY,
                Flags = chunk.Flags,
                AreaId = chunk.AreaId,
                NLayers = chunk.NLayers,
                HoleMask = chunk.HoleMask,
                BaseHeight = chunk.BaseHeight,
                Heights = chunk.Heights,
                Normals = chunk.Normals,
                ShadowMap = chunk.ShadowMap,
                AlphaMapData = chunk.AlphaMapData,
                AlphaMapSize = chunk.AlphaMapSize,
                Layers = chunk.Layers,
                DoodadRefs = chunkIdx >= 0 ? doodadRefsByChunk[chunkIdx] : [],
                WorldModelRefs = chunkIdx >= 0 ? wmoRefsByChunk[chunkIdx] : [],
                LiquidData = chunk.LiquidData,
                MccvColors = chunk.MccvColors,
                MclvLighting = chunk.MclvLighting,
                McseData = chunk.McseData,
                PosX = chunk.PosX,
                PosY = chunk.PosY,
                PosZ = chunk.PosZ,
            });
        }

        return new LkAdtData
        {
            MapName = adt.MapName,
            TileX = adt.TileX,
            TileY = adt.TileY,
            TextureNames = adt.TextureNames,
            ModelNames = placements.ModelNames,
            WorldModelNames = placements.WorldModelNames,
            ModelPlacements = placements.ModelPlacements,
            WorldModelPlacements = placements.WorldModelPlacements,
            Chunks = updatedChunks,
            MhdrFlags = adt.MhdrFlags,
            MfboFlightBounds = adt.MfboFlightBounds,
        };
    }

    /// <summary>
    /// Forward proper rigid D4 mapping from donor local patch coordinates <c>(u, v)</c> in <c>[0, span]</c>
    /// (where <c>u</c> is column yards west-to-east and <c>v</c> is row yards north-to-south) to target
    /// local patch coordinates <c>(u', v')</c>, matching the inverse of <see cref="DonorHeight257Sampler.TransformDensePoint"/>.
    /// </summary>
    public static (float U, float V) ApplyProperRotationForward(float u, float v, float span, DonorDihedralTransform transform) =>
        transform switch
        {
            DonorDihedralTransform.Identity => (u, v),
            DonorDihedralTransform.Rot90 => (v, span - u),
            DonorDihedralTransform.Rot180 => (span - u, span - v),
            DonorDihedralTransform.Rot270 => (span - v, u),
            _ => throw new ArgumentOutOfRangeException(nameof(transform), $"Transform '{transform}' is not a proper rigid rotation."),
        };

    /// <summary>
    /// Yaw delta in degrees (applied to <c>Rotation.Z</c>) corresponding to each proper rigid rotation.
    /// </summary>
    public static float GetProperRotationYawDeltaDegrees(DonorDihedralTransform transform) =>
        transform switch
        {
            DonorDihedralTransform.Identity => 0f,
            DonorDihedralTransform.Rot90 => 90f,
            DonorDihedralTransform.Rot180 => 180f,
            DonorDihedralTransform.Rot270 => 270f,
            _ => throw new ArgumentOutOfRangeException(nameof(transform), $"Transform '{transform}' is not a proper rigid rotation."),
        };

    private static void TransferTier2DonorObjects(
        DonorMatchManifest manifest,
        IReadOnlyDictionary<(int TileX, int TileY), GuidedTileHeight> fusedTiles,
        Dictionary<(int TileX, int TileY), TileObjectPlacements> placementsByTile,
        Dictionary<(int TileX, int TileY), string> pm4Paths,
        float donorObjectMinScore,
        bool preserveRealAdts,
        TextWriter logOut,
        TextWriter logErr,
        out int tier2DonorTiles,
        out int skippedMirroredDonors)
    {
        tier2DonorTiles = 0;
        skippedMirroredDonors = 0;
        float patchMinScore = MathF.Max(donorObjectMinScore, 0.88f);

        List<Tier2TransferItem> items = [];

        foreach (TargetDonorMatchRow row in manifest.Tiles)
        {
            (int TileX, int TileY) coord = (row.TileX, row.TileY);
            if (!fusedTiles.TryGetValue(coord, out GuidedTileHeight? targetTile))
                continue;
            if (placementsByTile.ContainsKey(coord))
                continue;
            if (preserveRealAdts && targetTile.Tier == GuidedTileTier.RealAdt)
                continue;

            if (row.Best is not null && row.Best.CombinedScore >= donorObjectMinScore)
            {
                if (!DonorHeight257Sampler.TryParseTransform(row.Best.Transform, out DonorDihedralTransform transform))
                    transform = DonorDihedralTransform.Identity;

                if (!IsProperRigidRotation(transform))
                {
                    skippedMirroredDonors++;
                    continue;
                }

                items.Add(new Tier2TransferItem(
                    TargetTileX: row.TileX,
                    TargetTileY: row.TileY,
                    TargetChunkX: 0,
                    TargetChunkY: 0,
                    SizeChunks: ChunksPerAxis,
                    ClientRoot: row.Best.ClientRoot,
                    DonorMap: row.Best.DonorMap,
                    DonorFormat: row.Best.DonorFormat,
                    DonorTileX: row.Best.DonorTileX,
                    DonorTileY: row.Best.DonorTileY,
                    DonorChunkX: 0,
                    DonorChunkY: 0,
                    Transform: transform,
                    VisualCorr: MathF.Max(row.Best.MinimapCorr, row.Best.AlbedoCorr)));
                continue;
            }

            if (row.ChunkPatches is not { Count: > 0 })
                continue;

            foreach (TargetChunkPatchMatchRow patch in row.ChunkPatches)
            {
                if (patch.SizeChunks < 4 || patch.Best is null || patch.Best.CombinedScore < patchMinScore)
                    continue;

                if (!DonorHeight257Sampler.TryParseTransform(patch.Best.Transform, out DonorDihedralTransform transform))
                    transform = DonorDihedralTransform.Identity;

                if (!IsProperRigidRotation(transform))
                {
                    skippedMirroredDonors++;
                    continue;
                }

                items.Add(new Tier2TransferItem(
                    TargetTileX: row.TileX,
                    TargetTileY: row.TileY,
                    TargetChunkX: patch.TargetChunkX,
                    TargetChunkY: patch.TargetChunkY,
                    SizeChunks: patch.SizeChunks,
                    ClientRoot: patch.Best.ClientRoot,
                    DonorMap: patch.Best.DonorMap,
                    DonorFormat: patch.Best.DonorFormat,
                    DonorTileX: patch.Best.DonorTileX,
                    DonorTileY: patch.Best.DonorTileY,
                    DonorChunkX: patch.Best.DonorChunkX,
                    DonorChunkY: patch.Best.DonorChunkY,
                    Transform: transform,
                    VisualCorr: MathF.Max(patch.Best.MinimapCorr, patch.Best.AlbedoCorr)));
            }
        }

        if (items.Count == 0)
            return;

        Dictionary<(int TileX, int TileY), Pm4GateData?> pm4GateCache = new();
        HashSet<(int TileX, int TileY)> tier2ModifiedTiles = [];

        foreach (IGrouping<string, Tier2TransferItem> group in items
            .GroupBy(static i => i.ClientRoot, StringComparer.OrdinalIgnoreCase)
            .OrderBy(static g => g.Key, StringComparer.OrdinalIgnoreCase))
        {
            string clientRoot = group.Key;
            if (string.IsNullOrWhiteSpace(clientRoot) || !Directory.Exists(clientRoot))
            {
                logErr.WriteLine($"Warning: donor client root '{clientRoot}' does not exist for Tier 2 object transfer.");
                continue;
            }

            using ViewerClientSession session = new(clientRoot);
            Dictionary<(string Map, string Format, int Tx, int Ty), AdtPlacementCatalog?> catalogCache = new();
            Dictionary<string, byte[]?> alphaWdtCache = new(StringComparer.OrdinalIgnoreCase);

            foreach (Tier2TransferItem item in group)
            {
                (string Map, string Format, int Tx, int Ty) donorKey = (item.DonorMap.ToLowerInvariant(), item.DonorFormat.ToLowerInvariant(), item.DonorTileX, item.DonorTileY);
                if (!catalogCache.TryGetValue(donorKey, out AdtPlacementCatalog? donorCatalog))
                {
                    donorCatalog = LoadDonorCatalogFromSession(session, alphaWdtCache, item.DonorMap, item.DonorFormat, item.DonorTileX, item.DonorTileY);
                    catalogCache[donorKey] = donorCatalog;
                }

                if (donorCatalog is null || (donorCatalog.ModelPlacements.Count == 0 && donorCatalog.WorldModelPlacements.Count == 0))
                    continue;

                float[,]? donorHeight257 = DonorClientIndex.LoadDonorHeight257(
                    session, item.DonorMap, item.DonorFormat, item.DonorTileX, item.DonorTileY, DonorDihedralTransform.Identity);
                if (donorHeight257 is null)
                    continue;

                (int TileX, int TileY) targetKey = (item.TargetTileX, item.TargetTileY);
                float[,] targetFusedHeight257 = fusedTiles[targetKey].Height257;

                Pm4GateData? pm4Gate = null;
                if (donorCatalog.WorldModelPlacements.Count > 0 && pm4Paths.TryGetValue(targetKey, out string? pm4Path))
                {
                    if (!pm4GateCache.TryGetValue(targetKey, out pm4Gate))
                    {
                        pm4Gate = TryLoadPm4GateData(pm4Path, logErr);
                        pm4GateCache[targetKey] = pm4Gate;
                    }
                }

                placementsByTile.TryGetValue(targetKey, out TileObjectPlacements? existing);
                if (TryTransformDonorPlacements(
                        donorCatalog,
                        donorHeight257,
                        item.DonorTileX,
                        item.DonorTileY,
                        item.DonorChunkX,
                        item.DonorChunkY,
                        item.TargetTileX,
                        item.TargetTileY,
                        item.TargetChunkX,
                        item.TargetChunkY,
                        item.SizeChunks,
                        item.Transform,
                        targetFusedHeight257,
                        existing,
                        out TileObjectPlacements? updated,
                        out _,
                        pm4Gate?.Grid,
                        pm4Gate?.MprlWorldXy,
                        item.VisualCorr) && updated is not null)
                {
                    placementsByTile[targetKey] = updated;
                    tier2ModifiedTiles.Add(targetKey);
                }
            }
        }

        tier2DonorTiles = tier2ModifiedTiles.Count;
        logOut.WriteLine($"Tier 2 donor object transfer: tiles={tier2DonorTiles}, skippedMirrored={skippedMirroredDonors}.");
    }

    private static AdtPlacementCatalog? LoadDonorCatalogFromSession(
        ViewerClientSession session,
        Dictionary<string, byte[]?> alphaWdtCache,
        string mapName,
        string format,
        int tileX,
        int tileY)
    {
        bool isAlpha = string.Equals(format?.Trim(), nameof(ClientMapFormat.Alpha053), StringComparison.OrdinalIgnoreCase)
            || string.Equals(format?.Trim(), "alpha", StringComparison.OrdinalIgnoreCase);

        if (isAlpha)
        {
            string wdtPath = $"World\\Maps\\{mapName}\\{mapName}.wdt";
            if (!alphaWdtCache.TryGetValue(wdtPath, out byte[]? wdtBytes))
            {
                wdtBytes = session.ReadFile(wdtPath);
                alphaWdtCache[wdtPath] = wdtBytes;
            }

            if (wdtBytes is not { Length: > 0 })
                return null;

            try
            {
                if (!AlphaWdtReader.TryReadTile(wdtBytes, tileX, tileY, wdtPath, out AlphaTileData? alphaTile) || alphaTile is null)
                    return null;

                if (alphaTile.ModelPlacements.Count == 0 && alphaTile.WorldModelPlacements.Count == 0)
                    return null;

                List<string> modelNames = [];
                Dictionary<string, int> modelIds = new(StringComparer.OrdinalIgnoreCase);
                List<AdtModelPlacement> mddfs = new(alphaTile.ModelPlacements.Count);
                foreach (AlphaModelPlacement p in alphaTile.ModelPlacements)
                {
                    int id = GetOrAddNameId(modelNames, modelIds, p.ModelPath);
                    mddfs.Add(new AdtModelPlacement(id, p.ModelPath, p.UniqueId, p.Position, p.Rotation, p.Scale));
                }

                List<string> wmoNames = [];
                Dictionary<string, int> wmoIds = new(StringComparer.OrdinalIgnoreCase);
                List<AdtWorldModelPlacement> modfs = new(alphaTile.WorldModelPlacements.Count);
                foreach (AlphaWorldModelPlacement w in alphaTile.WorldModelPlacements)
                {
                    int id = GetOrAddNameId(wmoNames, wmoIds, w.ModelPath);
                    (Vector3 bMin, Vector3 bMax) = NormalizeBounds(w.BoundsMin, w.BoundsMax);
                    modfs.Add(new AdtWorldModelPlacement(id, w.ModelPath, w.UniqueId, w.Position, w.Rotation, bMin, bMax, w.Flags, 0, 0, 1024));
                }

                return new AdtPlacementCatalog(wdtPath, MapFileKind.Adt, modelNames, wmoNames, mddfs, modfs);
            }
            catch
            {
                return null;
            }
        }

        // StandardLK / Cataclysm split: try _obj0.adt first, then root .adt.
        string obj0Virtual = $"World\\Maps\\{mapName}\\{mapName}_{tileX}_{tileY}_obj0.adt";
        AdtPlacementCatalog? obj0Catalog = TryReadPlacementCatalogFromBytes(session.ReadFile(obj0Virtual), obj0Virtual);
        if (obj0Catalog is not null && (obj0Catalog.ModelPlacements.Count > 0 || obj0Catalog.WorldModelPlacements.Count > 0))
            return obj0Catalog;

        string rootVirtual = $"World\\Maps\\{mapName}\\{mapName}_{tileX}_{tileY}.adt";
        return TryReadPlacementCatalogFromBytes(session.ReadFile(rootVirtual), rootVirtual);
    }

    private static AdtPlacementCatalog? TryReadPlacementCatalogFromBytes(byte[]? bytes, string virtualPath)
    {
        if (bytes is not { Length: > 0 })
            return null;

        try
        {
            using MemoryStream ms = new(bytes, writable: false);
            MapFileSummary summary = MapFileSummaryReader.Read(ms, virtualPath);
            if (summary.Kind is MapFileKind.Adt or MapFileKind.AdtObj or MapFileKind.AdtObj1)
                return AdtPlacementReader.Read(ms, summary);
        }
        catch
        {
            // Ignore malformed donor placement payloads cleanly.
        }

        return null;
    }

    private static TileObjectPlacements? LoadTier1FromPaths(string? obj0Path, string? rootPath, TextWriter logErr)
    {
        if (!string.IsNullOrWhiteSpace(obj0Path) && File.Exists(obj0Path))
        {
            try
            {
                FileInfo info = new(obj0Path);
                if (info.Length > 0)
                {
                    AdtPlacementCatalog catalog = AdtPlacementReader.Read(obj0Path);
                    TileObjectPlacements? converted = ConvertCatalogToTilePlacements(catalog, "Tier1_Authored_Obj0");
                    if (converted is not null)
                        return converted;
                }
            }
            catch (Exception ex) when (ex is IOException or InvalidDataException or ArgumentException)
            {
                logErr.WriteLine($"Warning: failed to read Tier 1 placements from '{Path.GetFileName(obj0Path)}': {ex.Message}");
            }
        }

        if (!string.IsNullOrWhiteSpace(rootPath) && File.Exists(rootPath))
        {
            try
            {
                FileInfo info = new(rootPath);
                if (info.Length > 0)
                {
                    AdtPlacementCatalog catalog = AdtPlacementReader.Read(rootPath);
                    TileObjectPlacements? converted = ConvertCatalogToTilePlacements(catalog, "Tier1_Authored_Root");
                    if (converted is not null)
                        return converted;
                }
            }
            catch (Exception ex) when (ex is IOException or InvalidDataException or ArgumentException)
            {
                logErr.WriteLine($"Warning: failed to read Tier 1 placements from '{Path.GetFileName(rootPath)}': {ex.Message}");
            }
        }

        return null;
    }

    private static void IndexGuideObjectFiles(
        string guideDir,
        string mapName,
        Dictionary<(int TileX, int TileY), string> obj0Paths,
        Dictionary<(int TileX, int TileY), string> rootAdtPaths,
        Dictionary<(int TileX, int TileY), string> pm4Paths)
    {
        string escaped = Regex.Escape(mapName);
        Regex obj0Pattern = new($"^{escaped}_(?<x>\\d{{1,2}})_(?<y>\\d{{1,2}})_obj0\\.adt$", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);
        Regex rootPattern = new($"^{escaped}_(?<x>\\d{{1,2}})_(?<y>\\d{{1,2}})\\.adt$", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);
        Regex pm4Pattern = new($"^{escaped}_(?<x>\\d{{1,2}})_(?<y>\\d{{1,2}})\\.pm4$", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);

        foreach (string path in Directory.EnumerateFiles(guideDir, "*.*", SearchOption.TopDirectoryOnly)
            .OrderBy(static p => p, StringComparer.OrdinalIgnoreCase))
        {
            string fileName = Path.GetFileName(path);

            Match mObj = obj0Pattern.Match(fileName);
            if (mObj.Success && TryParseCoordPair(mObj.Groups["x"].Value, mObj.Groups["y"].Value, out int ox, out int oy))
            {
                obj0Paths.TryAdd((ox, oy), path);
                continue;
            }

            Match mRoot = rootPattern.Match(fileName);
            if (mRoot.Success && TryParseCoordPair(mRoot.Groups["x"].Value, mRoot.Groups["y"].Value, out int rx, out int ry))
            {
                rootAdtPaths.TryAdd((rx, ry), path);
                continue;
            }

            Match mPm4 = pm4Pattern.Match(fileName);
            if (mPm4.Success && TryParseCoordPair(mPm4.Groups["x"].Value, mPm4.Groups["y"].Value, out int px, out int py))
            {
                pm4Paths.TryAdd((px, py), path);
            }
        }
    }

    private static string? ResolveTileFile(string dir, string mapName, int tileX, int tileY, string suffix)
    {
        string unpadded = $"{mapName}_{tileX}_{tileY}{suffix}";
        string padded = $"{mapName}_{tileX:D2}_{tileY:D2}{suffix}";

        string exactUnpadded = Path.Combine(dir, unpadded);
        if (File.Exists(exactUnpadded)) return exactUnpadded;

        string exactPadded = Path.Combine(dir, padded);
        if (File.Exists(exactPadded)) return exactPadded;

        foreach (string path in Directory.EnumerateFiles(dir, $"*{suffix}", SearchOption.TopDirectoryOnly))
        {
            string name = Path.GetFileName(path);
            if (string.Equals(name, unpadded, StringComparison.OrdinalIgnoreCase) ||
                string.Equals(name, padded, StringComparison.OrdinalIgnoreCase))
            {
                return path;
            }
        }

        return null;
    }

    private static Pm4GateData? TryLoadPm4GateData(string pm4Path, TextWriter logErr)
    {
        try
        {
            Pm4ResearchDocument doc = Pm4ResearchReader.ReadFile(pm4Path);
            MprrTerrainGrid? grid = null;
            if (doc.Chunks.FirstOrDefault(static c => c.Signature == "MPRR") is { Payload.Length: >= 16 } mprrChunk)
            {
                MprrTerrainGrid built = MprrTerrainGrid.Build(Pm4MprrAnalyzer.ParseBlocks(mprrChunk.Payload));
                if (built.LeafCount > 0)
                    grid = built;
            }

            if (grid is null)
                return null;

            List<Vector2> contacts = [];
            foreach (Pm4MprlEntry entry in doc.KnownChunks.Mprl)
            {
                Vector3 p = Pm4CoordinateService.MprlToAdtPlacement(entry.Position);
                if (float.IsFinite(p.X) && float.IsFinite(p.Y))
                    contacts.Add(new Vector2(p.X, p.Y));
            }

            return new Pm4GateData(grid, contacts);
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or ArgumentException)
        {
            logErr.WriteLine($"Warning: failed to load PM4 gate data '{Path.GetFileName(pm4Path)}': {ex.Message}");
            return null;
        }
    }

    private static bool PassesPm4WmoGate(
        MprrTerrainGrid mprr,
        IReadOnlyList<Vector2>? mprlWorldXy,
        float tileOriginX,
        float tileOriginY,
        Vector3 wmoPos,
        Vector3 boundsMin,
        Vector3 boundsMax,
        float visualCorr)
    {
        if (visualCorr >= DefaultPm4GateVisualCorrBypass)
            return true;

        float minX, maxX, minY, maxY;
        if (HasNonZeroBounds(boundsMin, boundsMax))
        {
            minX = MathF.Min(boundsMin.X, boundsMax.X) - DefaultPm4GatePadding;
            maxX = MathF.Max(boundsMin.X, boundsMax.X) + DefaultPm4GatePadding;
            minY = MathF.Min(boundsMin.Y, boundsMax.Y) - DefaultPm4GatePadding;
            maxY = MathF.Max(boundsMin.Y, boundsMax.Y) + DefaultPm4GatePadding;
        }
        else
        {
            minX = wmoPos.X - 16f - DefaultPm4GatePadding;
            maxX = wmoPos.X + 16f + DefaultPm4GatePadding;
            minY = wmoPos.Y - 16f - DefaultPm4GatePadding;
            maxY = wmoPos.Y + 16f + DefaultPm4GatePadding;
        }

        const float cellsPerYard = MprrTerrainGrid.GridSize / TileSize;
        int r0 = Math.Clamp((int)MathF.Floor((tileOriginX - maxX) * cellsPerYard), 0, MprrTerrainGrid.GridSize - 1);
        int r1 = Math.Clamp((int)MathF.Ceiling((tileOriginX - minX) * cellsPerYard), 0, MprrTerrainGrid.GridSize - 1);
        int c0 = Math.Clamp((int)MathF.Floor((tileOriginY - maxY) * cellsPerYard), 0, MprrTerrainGrid.GridSize - 1);
        int c1 = Math.Clamp((int)MathF.Ceiling((tileOriginY - minY) * cellsPerYard), 0, MprrTerrainGrid.GridSize - 1);

        for (int r = r0; r <= r1; r++)
        {
            for (int c = c0; c <= c1; c++)
            {
                MprrTerrainCell cell = mprr[c, r];
                if (cell.IsObjectCovered || cell.TypeFlags == 0x29)
                    return true;
            }
        }

        if (mprlWorldXy is not null)
        {
            for (int i = 0; i < mprlWorldXy.Count; i++)
            {
                Vector2 pt = mprlWorldXy[i];
                if (pt.X >= minX && pt.X <= maxX && pt.Y >= minY && pt.Y <= maxY)
                    return true;
            }
        }

        return false;
    }

    private static (Vector3 Min, Vector3 Max) TransformBoundsForward(
        Vector3 srcMin,
        Vector3 srcMax,
        float donorPatchOriginX,
        float donorPatchOriginY,
        float targetPatchOriginX,
        float targetPatchOriginY,
        float patchSpan,
        DonorDihedralTransform transform,
        float dz)
    {
        Span<Vector2> corners =
        [
            new(srcMin.X, srcMin.Y),
            new(srcMax.X, srcMin.Y),
            new(srcMin.X, srcMax.Y),
            new(srcMax.X, srcMax.Y),
        ];

        float outMinX = float.PositiveInfinity;
        float outMinY = float.PositiveInfinity;
        float outMaxX = float.NegativeInfinity;
        float outMaxY = float.NegativeInfinity;

        for (int i = 0; i < corners.Length; i++)
        {
            float u = donorPatchOriginY - corners[i].Y;
            float v = donorPatchOriginX - corners[i].X;
            (float uNew, float vNew) = ApplyProperRotationForward(u, v, patchSpan, transform);
            float nx = targetPatchOriginX - vNew;
            float ny = targetPatchOriginY - uNew;
            if (nx < outMinX) outMinX = nx;
            if (nx > outMaxX) outMaxX = nx;
            if (ny < outMinY) outMinY = ny;
            if (ny > outMaxY) outMaxY = ny;
        }

        float minZ = MathF.Min(srcMin.Z, srcMax.Z) + dz;
        float maxZ = MathF.Max(srcMin.Z, srcMax.Z) + dz;
        return (new Vector3(outMinX, outMinY, minZ), new Vector3(outMaxX, outMaxY, maxZ));
    }

    private static float SampleHeightAtWorldXy(
        float[,] height257,
        float tileOriginX,
        float tileOriginY,
        float worldX,
        float worldY)
    {
        const float densePerYard = 256f / TileSize;
        float denseCol = Math.Clamp((tileOriginY - worldY) * densePerYard, 0f, 256f);
        float denseRow = Math.Clamp((tileOriginX - worldX) * densePerYard, 0f, 256f);
        return DonorHeight257Sampler.SampleSingleTilePoint(height257, denseCol, denseRow, DonorSamplingKernel.AdtTriangles);
    }

    private static bool IsInsideDonorPatch(
        float u,
        float v,
        float patchSpan,
        bool isWholeTile,
        bool includeMaxCol,
        bool includeMaxRow)
    {
        if (isWholeTile)
        {
            // Whole-tile donor ADTs occasionally place large edge WMOs slightly outside [0, TileSize].
            const float wholeTileMargin = 64.0f;
            return u >= -wholeTileMargin && u <= patchSpan + wholeTileMargin &&
                   v >= -wholeTileMargin && v <= patchSpan + wholeTileMargin;
        }

        bool colOk = u >= 0f && (includeMaxCol ? u <= patchSpan : u < patchSpan);
        bool rowOk = v >= 0f && (includeMaxRow ? v <= patchSpan : v < patchSpan);
        return colOk && rowOk;
    }

    private static bool IsDuplicateDoodad(
        List<string> modelNames,
        List<LkMddfEntry> mddf,
        string normalizedPath,
        Vector3 pos,
        float dupRadiusSq)
    {
        for (int i = 0; i < mddf.Count; i++)
        {
            LkMddfEntry existing = mddf[i];
            if ((uint)existing.NameId >= (uint)modelNames.Count)
                continue;
            if (!string.Equals(NormalizeModelPath(modelNames[existing.NameId]), normalizedPath, StringComparison.OrdinalIgnoreCase))
                continue;
            if (Vector3.DistanceSquared(existing.Position, pos) <= dupRadiusSq)
                return true;
        }

        return false;
    }

    private static bool IsDuplicateWmo(
        List<string> wmoNames,
        List<LkModfEntry> modf,
        string normalizedPath,
        Vector3 pos,
        float dupRadiusSq)
    {
        for (int i = 0; i < modf.Count; i++)
        {
            LkModfEntry existing = modf[i];
            if ((uint)existing.NameId >= (uint)wmoNames.Count)
                continue;
            if (!string.Equals(NormalizeModelPath(wmoNames[existing.NameId]), normalizedPath, StringComparison.OrdinalIgnoreCase))
                continue;
            if (Vector3.DistanceSquared(existing.Position, pos) <= dupRadiusSq)
                return true;
        }

        return false;
    }

    private static int ComputeNextUniqueId(IReadOnlyList<LkMddfEntry> mddf, IReadOnlyList<LkModfEntry> modf)
    {
        int maxId = 0;
        for (int i = 0; i < mddf.Count; i++)
            if (mddf[i].UniqueId > maxId) maxId = mddf[i].UniqueId;
        for (int i = 0; i < modf.Count; i++)
            if (modf[i].UniqueId > maxId) maxId = modf[i].UniqueId;
        return maxId + 1;
    }

    private static Dictionary<string, int> BuildNameIdLookup(IReadOnlyList<string> names)
    {
        Dictionary<string, int> map = new(names.Count, StringComparer.OrdinalIgnoreCase);
        for (int i = 0; i < names.Count; i++)
            map.TryAdd(NormalizeModelPath(names[i]), i);
        return map;
    }

    private static int GetOrAddNameId(List<string> names, Dictionary<string, int> lookup, string rawPath)
    {
        string normalized = NormalizeModelPath(rawPath);
        if (lookup.TryGetValue(normalized, out int existing))
            return existing;
        int id = names.Count;
        names.Add(normalized);
        lookup[normalized] = id;
        return id;
    }

    private static string ResolveCatalogModelPath(string? resolvedPath, int nameId, IReadOnlyList<string> table)
    {
        if (!string.IsNullOrWhiteSpace(resolvedPath) && !resolvedPath.StartsWith("unknown_", StringComparison.OrdinalIgnoreCase))
            return NormalizeModelPath(resolvedPath);
        if ((uint)nameId < (uint)table.Count && !string.IsNullOrWhiteSpace(table[nameId]))
            return NormalizeModelPath(table[nameId]);
        return string.IsNullOrWhiteSpace(resolvedPath) ? string.Empty : NormalizeModelPath(resolvedPath);
    }

    private static string NormalizeModelPath(string path) => path.Trim().Replace('/', '\\');

    private static (Vector3 Min, Vector3 Max) NormalizeBounds(Vector3 a, Vector3 b)
    {
        if (!IsFiniteVector(a) || !IsFiniteVector(b) || !HasNonZeroBounds(a, b))
            return (Vector3.Zero, Vector3.Zero);
        return (Vector3.Min(a, b), Vector3.Max(a, b));
    }

    private static bool HasNonZeroBounds(Vector3 min, Vector3 max) =>
        min != Vector3.Zero || max != Vector3.Zero;

    private static bool IsFiniteVector(Vector3 v) =>
        float.IsFinite(v.X) && float.IsFinite(v.Y) && float.IsFinite(v.Z);

    private static float NormalizeDegrees(float deg)
    {
        if (!float.IsFinite(deg)) return 0f;
        float r = deg % 360f;
        return r < 0f ? r + 360f : r;
    }

    private static bool TryParseCoordPair(string xText, string yText, out int tx, out int ty)
    {
        tx = 0;
        ty = 0;
        return int.TryParse(xText, NumberStyles.None, CultureInfo.InvariantCulture, out tx)
            && int.TryParse(yText, NumberStyles.None, CultureInfo.InvariantCulture, out ty)
            && tx >= 0 && tx <= MaxTileCoord
            && ty >= 0 && ty <= MaxTileCoord;
    }

    private sealed record Pm4GateData(MprrTerrainGrid Grid, IReadOnlyList<Vector2> MprlWorldXy);

    private sealed record Tier2TransferItem(
        int TargetTileX,
        int TargetTileY,
        int TargetChunkX,
        int TargetChunkY,
        int SizeChunks,
        string ClientRoot,
        string DonorMap,
        string DonorFormat,
        int DonorTileX,
        int DonorTileY,
        int DonorChunkX,
        int DonorChunkY,
        DonorDihedralTransform Transform,
        float VisualCorr);
}
