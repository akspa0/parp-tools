using System.Globalization;
using System.Numerics;
using System.Text.Json;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.MinimapLab;

/// <summary>Outcome of applying authoritative donor locks during <c>build-map</c>.</summary>
public sealed record DonorLockApplicationReport(
    int AppliedLocks,
    int ConflictedLocks,
    int UnfulfilledLocks,
    int SuppressedLockedAreaObjects,
    int RejectedFloatingLiquidChunks,
    int TextureMccvDropouts,
    IReadOnlyList<DonorLockDiagnostic> Diagnostics,
    DonorLockResolution Resolution)
{
    public static DonorLockApplicationReport Empty { get; } = new(
        0, 0, 0, 0, 0, 0, [], DonorLockResolver.Resolve(null));
}

/// <summary>
/// Applies resolved <see cref="DonorLockManifest"/> overrides to fused heights, canonical tile
/// surfaces, and object placements. All donor reads go through the existing C# client/loose-ADT
/// resolution path; client roots come from the runtime donor match manifest, never hardcoded.
/// </summary>
public static class DonorLockApplicationService
{
    private const int ChunksPerAxis = 16;
    private const int ChunksPerTile = ChunksPerAxis * ChunksPerAxis;
    private const int DenseGridSize = 257;
    private const int MccvByteCount = 580;
    private const int McnkFlagHasMccv = 0x40;
    private const float MapOrigin = 17066.6666667f;
    private const float TileSize = 533.3333333f;
    private const float ChunkSize = TileSize / ChunksPerAxis;
    private const uint WdtMphdBigAlphaMask = 0x4u | 0x80u;

    private static readonly PhaseDataChannel SurfaceChannels =
        PhaseDataChannel.TextureLayers | PhaseDataChannel.VertexColors | PhaseDataChannel.Shadows |
        PhaseDataChannel.Holes | PhaseDataChannel.Liquid | PhaseDataChannel.AreaId | PhaseDataChannel.Normals;

    private static readonly PhaseDataChannel ObjectChannels =
        PhaseDataChannel.Doodads | PhaseDataChannel.WorldObjects;

    private static readonly JsonSerializerOptions JsonOptions = new() { PropertyNameCaseInsensitive = true };

    /// <summary>
    /// Removes automatic object candidates from every locked chunk (locked donor placements take
    /// precedence) and counts only those suppressed in chunks whose channels exclude objects
    /// (<c>SuppressedLockedAreaObjects</c> per <c>data-model.md</c>).
    /// </summary>
    public static int SuppressLockedAreaObjects(
        DonorLockResolution resolution,
        Dictionary<(int TileX, int TileY), TileObjectPlacements>? placementsByTile)
    {
        if (resolution is null || placementsByTile is null || resolution.DecisionsByTile.Count == 0)
            return 0;

        int countedSuppressed = 0;
        foreach (((int tx, int ty), ResolvedLockDecision[] decisions) in resolution.DecisionsByTile
                     .OrderBy(static kv => kv.Key.TileY).ThenBy(static kv => kv.Key.TileX))
        {
            var tileKey = (tx, ty);
            if (!placementsByTile.TryGetValue(tileKey, out TileObjectPlacements? placements))
                continue;

            HashSet<int> lockedChunks = [];
            HashSet<int> objectExcludedChunks = [];
            for (int chunkIndex = 0; chunkIndex < ChunksPerTile; chunkIndex++)
            {
                ResolvedLockDecision? d = decisions[chunkIndex];
                if (d is null || d.ChannelWinner == PhaseDataChannel.None)
                    continue;
                lockedChunks.Add(chunkIndex);
                if ((d.ChannelWinner & ObjectChannels) == PhaseDataChannel.None)
                    objectExcludedChunks.Add(chunkIndex);
            }

            if (lockedChunks.Count == 0)
                continue;

            (List<int>[] doodadRefs, List<int>[] wmoRefs) = MapObjectTransferService.AssignChunkObjectRefs(
                tx, ty, placements.ModelPlacements, placements.WorldModelPlacements);

            HashSet<int> dropDoodads = [], dropWmos = [], countedDoodads = [], countedWmos = [];
            for (int chunkIndex = 0; chunkIndex < ChunksPerTile; chunkIndex++)
            {
                bool locked = lockedChunks.Contains(chunkIndex);
                bool excluded = objectExcludedChunks.Contains(chunkIndex);
                if (!locked) continue;

                foreach (int idx in doodadRefs[chunkIndex])
                {
                    dropDoodads.Add(idx);
                    if (excluded) countedDoodads.Add(idx);
                }
                foreach (int idx in wmoRefs[chunkIndex])
                {
                    dropWmos.Add(idx);
                    if (excluded) countedWmos.Add(idx);
                }
            }

            if (dropDoodads.Count == 0 && dropWmos.Count == 0)
                continue;

            List<LkMddfEntry> keptDoodads = [];
            for (int i = 0; i < placements.ModelPlacements.Count; i++)
                if (!dropDoodads.Contains(i)) keptDoodads.Add(placements.ModelPlacements[i]);

            List<LkModfEntry> keptWmos = [];
            for (int i = 0; i < placements.WorldModelPlacements.Count; i++)
                if (!dropWmos.Contains(i)) keptWmos.Add(placements.WorldModelPlacements[i]);

            placementsByTile[tileKey] = placements with
            {
                ModelPlacements = keptDoodads,
                WorldModelPlacements = keptWmos,
            };
            countedSuppressed += countedDoodads.Count + countedWmos.Count;
        }

        return countedSuppressed;
    }

    /// <summary>
    /// Resolves and applies all locks in <paramref name="manifest"/> to the in-memory build state.
    /// </summary>
    public static DonorLockApplicationReport Apply(
        DonorLockManifest? manifest,
        IReadOnlyDictionary<(int TileX, int TileY), GuidedTileHeight> fusedTiles,
        ref Dictionary<(int TileX, int TileY), TileSurfaceData>? surfacesByTile,
        ref Dictionary<(int TileX, int TileY), TileObjectPlacements>? placementsByTile,
        string? donorManifestPath,
        string? guideMapDir,
        TextWriter logOut,
        TextWriter logErr)
    {
        ArgumentNullException.ThrowIfNull(fusedTiles);
        logOut ??= TextWriter.Null;
        logErr ??= TextWriter.Null;

        if (manifest is null || manifest.Locks.Count == 0)
            return DonorLockApplicationReport.Empty;

        DonorSourceCatalog catalog = DonorSourceCatalog.Build(donorManifestPath, guideMapDir);
        using DonorSessionPool sessions = new();
        Dictionary<(string Map, int X, int Y), DonorTilePayload> donorCache = new();

        bool IsAvailable(DonorLockEntry entry)
        {
            var key = (entry.LayerName.Trim().ToLowerInvariant(), entry.DonorTileX, entry.DonorTileY);
            if (donorCache.TryGetValue(key, out DonorTilePayload? cached))
                return cached.HasUsableData;

            DonorTilePayload? loaded = TryLoadDonorTile(catalog, sessions, entry.LayerName, entry.DonorTileX, entry.DonorTileY, logErr);
            donorCache[key] = loaded ?? DonorTilePayload.Empty;
            return donorCache[key].HasUsableData;
        }

        DonorLockResolution resolution = DonorLockResolver.Resolve(manifest, IsAvailable);
        foreach (DonorLockDiagnostic diagnostic in resolution.Diagnostics)
            logErr.WriteLine($"Warning: donor lock [{diagnostic.Code}] {diagnostic.Message}");

        if (resolution.AppliedLocks == 0)
        {
            logOut.WriteLine(
                $"Lock transfer: applied={resolution.AppliedLocks}, conflicted={resolution.ConflictedLocks}, unfulfilled={resolution.UnfulfilledLocks}, suppressedObjects=0, liqRejected=0, dropouts=0");
            return new DonorLockApplicationReport(
                resolution.AppliedLocks, resolution.ConflictedLocks, resolution.UnfulfilledLocks,
                0, 0, 0, resolution.Diagnostics, resolution);
        }

        int suppressedObjects = SuppressLockedAreaObjects(resolution, placementsByTile);
        int rejectedFloatingLiquidChunks = 0;
        HashSet<int> failedEntries = [];

        foreach (((int tx, int ty), ResolvedLockDecision[] decisions) in resolution.DecisionsByTile
                     .OrderBy(static kv => kv.Key.TileY).ThenBy(static kv => kv.Key.TileX))
        {
            var tileKey = (tx, ty);
            if (!fusedTiles.TryGetValue(tileKey, out GuidedTileHeight? fusedTile))
                continue;

            float[,] targetHeight = fusedTile.Height257;
            Dictionary<int, (PhaseDataChannel Channels, List<int> Chunks)> byEntry = [];
            for (int chunkIndex = 0; chunkIndex < ChunksPerTile; chunkIndex++)
            {
                ResolvedLockDecision? decision = decisions[chunkIndex];
                if (decision is null || decision.ChannelWinner == PhaseDataChannel.None)
                    continue;

                for (int bit = 0; bit < 10; bit++)
                {
                    PhaseDataChannel channel = (PhaseDataChannel)(1 << bit);
                    if (!resolution.TryGetWinningEntry(tx, ty, chunkIndex, channel, out int entryIndex))
                        continue;

                    if (!byEntry.TryGetValue(entryIndex, out var group))
                    {
                        group = (PhaseDataChannel.None, []);
                        byEntry[entryIndex] = group;
                    }
                    byEntry[entryIndex] = (group.Channels | channel, [.. group.Chunks, chunkIndex]);
                }
            }

            foreach ((int entryIndex, var group) in byEntry.OrderBy(static kv => kv.Key))
            {
                DonorLockEntry entry = manifest.Locks[entryIndex];
                var donorKey = (entry.LayerName.Trim().ToLowerInvariant(), entry.DonorTileX, entry.DonorTileY);
                if (!donorCache.TryGetValue(donorKey, out DonorTilePayload? donor) || !donor.HasUsableData)
                {
                    failedEntries.Add(entryIndex);
                    continue;
                }

                DonorDihedralTransform transform = ResolveTransform(entry);
                PhaseDataChannel channels = group.Channels;

                if ((channels & SurfaceChannels) != PhaseDataChannel.None && donor.Surface is not null)
                {
                    surfacesByTile ??= new Dictionary<(int TileX, int TileY), TileSurfaceData>();
                    surfacesByTile.TryGetValue(tileKey, out TileSurfaceData? targetSurface);
                    targetSurface ??= new TileSurfaceData([], new TileChunkSurface?[ChunksPerTile], null, 0u, "DonorLock");
                    TileSurfaceData surface = targetSurface;

                    foreach (int chunkIndex in group.Chunks)
                    {
                        int cx = chunkIndex & 15, cy = chunkIndex >> 4;
                        (int srcCx, int srcCy) = MapSurfaceTransferService.TransformDiscretePoint(cx, cy, transform, 15);
                        TileChunkSurface? srcChunk = donor.Surface.Chunks[(srcCy * ChunksPerAxis) + srcCx];
                        if (srcChunk is null)
                        {
                            failedEntries.Add(entryIndex);
                            continue;
                        }

                        PhaseDataChannel chunkChannels = PhaseDataChannel.None;
                        for (int bit = 0; bit < 10; bit++)
                        {
                            PhaseDataChannel channel = (PhaseDataChannel)(1 << bit);
                            if ((channels & channel) != PhaseDataChannel.None &&
                                resolution.TryGetWinningEntry(tx, ty, chunkIndex, channel, out int owner) &&
                                owner == entryIndex)
                                chunkChannels |= channel;
                        }

                        surface.Chunks[chunkIndex] = ClearLockedChannels(
                            surface.Chunks[chunkIndex], chunkChannels);

                        bool needsSurfaceApply =
                            (chunkChannels & (PhaseDataChannel.TextureLayers | PhaseDataChannel.Liquid)) != PhaseDataChannel.None;
                        if (needsSurfaceApply)
                        {
                            bool applied = MapSurfaceTransferService.ApplyDonorTileSurface(
                                donor.Surface, donor.Height257, srcCx, srcCy, cx, cy, 1, transform,
                                targetHeight, ref targetSurface, out bool skippedZeroTexture,
                                out int rejectedLiquid, out _,
                                preferDonorVertexColors: (chunkChannels & PhaseDataChannel.VertexColors) != PhaseDataChannel.None);
                            surface = targetSurface!;
                            rejectedFloatingLiquidChunks += rejectedLiquid;
                            if (skippedZeroTexture || !applied)
                                failedEntries.Add(entryIndex);
                        }

                        ApplyDirectSurfaceChannels(
                            surface, chunkIndex, srcChunk, chunkChannels, transform);
                    }

                    surfacesByTile[tileKey] = surface;
                }
                else if ((channels & SurfaceChannels) != PhaseDataChannel.None)
                {
                    failedEntries.Add(entryIndex);
                }

                if ((channels & PhaseDataChannel.Heightmap) != PhaseDataChannel.None)
                {
                    if (donor.Height257 is not null)
                    {
                        foreach (int chunkIndex in group.Chunks)
                        {
                            int cx = chunkIndex & 15, cy = chunkIndex >> 4;
                            (int srcCx, int srcCy) = MapSurfaceTransferService.TransformDiscretePoint(cx, cy, transform, 15);
                            ApplyLockedHeightChunk(
                                targetHeight, donor.Height257, cx, cy, srcCx, srcCy, transform,
                                entry.ZOffset, entry.ZScale);
                        }
                    }
                    else
                    {
                        failedEntries.Add(entryIndex);
                    }
                }

                if ((channels & ObjectChannels) != PhaseDataChannel.None)
                {
                    if (donor.Placements is not null && donor.Height257 is not null)
                    {
                        placementsByTile ??= new Dictionary<(int TileX, int TileY), TileObjectPlacements>();
                        placementsByTile.TryGetValue(tileKey, out TileObjectPlacements? existingObjects);
                        foreach (int chunkIndex in group.Chunks)
                        {
                            int cx = chunkIndex & 15, cy = chunkIndex >> 4;
                            (int srcCx, int srcCy) = MapSurfaceTransferService.TransformDiscretePoint(cx, cy, transform, 15);
                            bool transformed = MapObjectTransferService.TryTransformDonorPlacements(
                                donor.Placements, donor.Height257, entry.DonorTileX, entry.DonorTileY,
                                srcCx, srcCy, tx, ty, cx, cy, 1, transform, targetHeight,
                                existingObjects, out TileObjectPlacements? result, out bool skippedMirrored);
                            if (transformed && result is not null)
                            {
                                existingObjects = result;
                                placementsByTile[tileKey] = result;
                            }
                            else if (skippedMirrored)
                            {
                                failedEntries.Add(entryIndex);
                            }
                        }
                    }
                    else
                    {
                        failedEntries.Add(entryIndex);
                    }
                }
            }
        }

        int dropouts = surfacesByTile is null ? 0 : CountTextureMccvDropouts(surfacesByTile);
        int appliedLocks = resolution.AppliedLocks;
        int unfulfilledLocks = resolution.UnfulfilledLocks;
        foreach (int entryIndex in failedEntries)
        {
            if (resolution.AppliedEntryIndices.Contains(entryIndex))
                appliedLocks--;
            if (!resolution.UnfulfilledEntryIndices.Contains(entryIndex))
                unfulfilledLocks++;
        }

        logOut.WriteLine(
            $"Lock transfer: applied={appliedLocks}, conflicted={resolution.ConflictedLocks}, unfulfilled={unfulfilledLocks}, suppressedObjects={suppressedObjects}, liqRejected={rejectedFloatingLiquidChunks}, dropouts={dropouts}");

        return new DonorLockApplicationReport(
            appliedLocks, resolution.ConflictedLocks, unfulfilledLocks, suppressedObjects,
            rejectedFloatingLiquidChunks, dropouts, resolution.Diagnostics, resolution);
    }

    private static TileChunkSurface ClearLockedChannels(TileChunkSurface? existing, PhaseDataChannel channels)
    {
        bool clearTexture = (channels & PhaseDataChannel.TextureLayers) != PhaseDataChannel.None;
        bool clearMccv = (channels & PhaseDataChannel.VertexColors) != PhaseDataChannel.None;
        bool clearShadow = (channels & PhaseDataChannel.Shadows) != PhaseDataChannel.None;
        bool clearHoles = (channels & PhaseDataChannel.Holes) != PhaseDataChannel.None;
        bool clearLiquid = (channels & PhaseDataChannel.Liquid) != PhaseDataChannel.None;
        bool clearAreaId = (channels & PhaseDataChannel.AreaId) != PhaseDataChannel.None;

        if (existing is null)
        {
            return new TileChunkSurface(
                [], null, null, null, 0, 0, 0, null, null, null, false);
        }

        return existing with
        {
            Layers = clearTexture ? [] : existing.Layers,
            AlphaMapData = clearTexture ? null : existing.AlphaMapData,
            HasTextureData = clearTexture ? false : existing.HasTextureData,
            AuthenticMccvColors = clearMccv ? null : existing.AuthenticMccvColors,
            ShadowMap = clearShadow ? null : existing.ShadowMap,
            HoleMask = clearHoles ? 0 : existing.HoleMask,
            LiquidData = clearLiquid ? null : existing.LiquidData,
            AreaId = clearAreaId ? 0 : existing.AreaId,
            Flags = clearMccv ? existing.Flags & ~McnkFlagHasMccv : existing.Flags,
        };
    }

    private static void ApplyDirectSurfaceChannels(
        TileSurfaceData targetSurface,
        int chunkIndex,
        TileChunkSurface srcChunk,
        PhaseDataChannel channels,
        DonorDihedralTransform transform)
    {
        TileChunkSurface? existing = targetSurface.Chunks[chunkIndex];
        if (existing is null) return;

        byte[]? mccv = existing.AuthenticMccvColors;
        byte[]? shadow = existing.ShadowMap;
        int holeMask = existing.HoleMask;
        int areaId = existing.AreaId;
        int flags = existing.Flags;

        if ((channels & PhaseDataChannel.VertexColors) != PhaseDataChannel.None &&
            srcChunk.AuthenticMccvColors is { Length: >= MccvByteCount } &&
            transform == DonorDihedralTransform.Identity)
        {
            mccv = [.. srcChunk.AuthenticMccvColors.AsSpan(0, MccvByteCount)];
            flags |= McnkFlagHasMccv;
        }
        if ((channels & PhaseDataChannel.Shadows) != PhaseDataChannel.None && srcChunk.ShadowMap is not null)
            shadow = [.. srcChunk.ShadowMap];
        if ((channels & PhaseDataChannel.Holes) != PhaseDataChannel.None)
            holeMask = 0; // Locked donor surfaces never punch holes.
        if ((channels & PhaseDataChannel.AreaId) != PhaseDataChannel.None)
            areaId = srcChunk.AreaId;

        targetSurface.Chunks[chunkIndex] = existing with
        {
            AuthenticMccvColors = mccv,
            ShadowMap = shadow,
            HoleMask = holeMask,
            AreaId = areaId,
            Flags = flags,
        };
    }

    private static void ApplyLockedHeightChunk(
        float[,] target,
        float[,] donor,
        int targetCx, int targetCy,
        int donorCx, int donorCy,
        DonorDihedralTransform transform,
        float zOffset, float zScale)
    {
        if (target.GetLength(0) != DenseGridSize || target.GetLength(1) != DenseGridSize ||
            donor.GetLength(0) != DenseGridSize || donor.GetLength(1) != DenseGridSize)
            return;

        int tCenterX = (targetCx * 16) + 8, tCenterY = (targetCy * 16) + 8;
        int dCenterX = (donorCx * 16) + 8, dCenterY = (donorCy * 16) + 8;
        float targetCenter = target[tCenterY, tCenterX];
        float donorCenter = donor[dCenterY, dCenterX];
        if (!float.IsFinite(targetCenter) || !float.IsFinite(donorCenter))
            return;

        float scale = float.IsFinite(zScale) && zScale > 0f ? zScale : 1f;
        float offset = float.IsFinite(zOffset) ? zOffset : 0f;

        for (int ly = 0; ly <= 16; ly++)
        {
            for (int lx = 0; lx <= 16; lx++)
            {
                (int sx, int sy) = MapSurfaceTransferService.TransformDiscretePoint(lx, ly, transform, 16);
                float z = donor[(donorCy * 8) + sy, (donorCx * 8) + sx];
                if (!float.IsFinite(z)) continue;
                target[(targetCy * 8) + ly, (targetCx * 8) + lx] =
                    ((z - donorCenter) * scale) + targetCenter + offset;
            }
        }
    }

    private static int CountTextureMccvDropouts(Dictionary<(int TileX, int TileY), TileSurfaceData> surfacesByTile)
    {
        int dropouts = 0;
        foreach (TileSurfaceData surface in surfacesByTile.Values)
        {
            for (int i = 0; i < surface.Chunks.Length; i++)
            {
                TileChunkSurface? c = surface.Chunks[i];
                if (c is null || !c.HasTextureData) continue;

                int layerCount = c.Layers.Count;
                bool layersValid = layerCount is > 0 and <= 4
                    && c.Layers.All(l => l.TextureId < (uint)surface.TextureNames.Count);
                bool alphaValid = layerCount == 1
                    ? c.AlphaMapData is null or { Length: >= 4096 }
                    : c.AlphaMapData is { Length: >= 4096 }
                      && c.AlphaMapData.Length >= (layerCount - 1) * 4096;
                bool mccvValid = c.AuthenticMccvColors is { Length: >= MccvByteCount }
                    && (c.Flags & McnkFlagHasMccv) != 0;

                if (!layersValid || !alphaValid || !mccvValid) dropouts++;
            }
        }
        return dropouts;
    }

    private static DonorDihedralTransform ResolveTransform(DonorLockEntry entry)
    {
        float degrees = ((entry.RotationDegrees % 360f) + 360f) % 360f;
        int quarter = (int)MathF.Round(degrees / 90f) % 4;
        if (entry.MirrorHorizontal && entry.MirrorVertical)
            quarter = (quarter + 2) % 4;
        else if (entry.MirrorHorizontal)
            return quarter switch
            {
                0 => DonorDihedralTransform.FlipX,
                1 => DonorDihedralTransform.Transpose,
                2 => DonorDihedralTransform.FlipY,
                _ => DonorDihedralTransform.AntiTranspose,
            };
        else if (entry.MirrorVertical)
            return quarter switch
            {
                0 => DonorDihedralTransform.FlipY,
                1 => DonorDihedralTransform.AntiTranspose,
                2 => DonorDihedralTransform.FlipX,
                _ => DonorDihedralTransform.Transpose,
            };

        return quarter switch
        {
            0 => DonorDihedralTransform.Identity,
            1 => DonorDihedralTransform.Rot90,
            2 => DonorDihedralTransform.Rot180,
            _ => DonorDihedralTransform.Rot270,
        };
    }

    private static DonorTilePayload? TryLoadDonorTile(
        DonorSourceCatalog catalog,
        DonorSessionPool sessions,
        string layerName,
        int tileX,
        int tileY,
        TextWriter logErr)
    {
        string trimmedMap = layerName.Trim();
        if (string.IsNullOrWhiteSpace(trimmedMap) || trimmedMap.StartsWith("dat:", StringComparison.OrdinalIgnoreCase))
            return null;

        DonorTilePayload? loose = TryLoadLooseDonorTile(catalog.LooseParentDir, trimmedMap, tileX, tileY, logErr);
        if (loose is not null && loose.HasUsableData)
            return loose;

        string mapKey = trimmedMap.ToLowerInvariant();
        List<(string ClientRoot, string Format)> preferred = catalog.Candidates
            .TryGetValue((mapKey, tileX, tileY), out List<(string, string)>? hints)
            ? hints : [];

        List<string> rootsToTry = preferred
            .Select(static h => h.ClientRoot)
            .Concat(catalog.ClientRoots)
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .Where(Directory.Exists)
            .ToList();

        foreach (string root in rootsToTry)
        {
            ViewerClientSession? session = sessions.TryGet(root, logErr);
            if (session is null) continue;

            string format = preferred.FirstOrDefault(h =>
                    string.Equals(h.ClientRoot, root, StringComparison.OrdinalIgnoreCase)).Format
                ?? (session.FileExists($"World\\Maps\\{trimmedMap}\\{trimmedMap}.wdt") ? "StandardLK" : "Alpha053");

            DonorTilePayload? payload = TryLoadClientDonorTile(session, trimmedMap, format, tileX, tileY, logErr);
            if (payload is not null && payload.HasUsableData)
                return payload;
        }

        return null;
    }

    private static DonorTilePayload? TryLoadLooseDonorTile(
        string? looseParentDir, string mapName, int tileX, int tileY, TextWriter logErr)
    {
        if (string.IsNullOrWhiteSpace(looseParentDir) || !Directory.Exists(looseParentDir))
            return null;

        string mapDir = Path.Combine(looseParentDir, mapName);
        if (!Directory.Exists(mapDir))
            return null;

        string rootPath = Path.Combine(mapDir, $"{mapName}_{tileX}_{tileY}.adt");
        string tex0Path = Path.Combine(mapDir, $"{mapName}_{tileX}_{tileY}_tex0.adt");
        string obj0Path = Path.Combine(mapDir, $"{mapName}_{tileX}_{tileY}_obj0.adt");
        byte[]? rootBytes = File.Exists(rootPath) ? TryReadAllBytes(rootPath) : null;
        byte[]? tex0Bytes = File.Exists(tex0Path) ? TryReadAllBytes(tex0Path) : null;
        byte[]? obj0Bytes = File.Exists(obj0Path) ? TryReadAllBytes(obj0Path) : null;
        if (rootBytes is null && tex0Bytes is null && obj0Bytes is null)
            return null;

        try
        {
            TileSurfaceData? surface = MapSurfaceTransferService.BuildCanonicalTileSurface(
                rootBytes, tex0Bytes, mapName, tileX, tileY, wdtBigAlpha: true, "DonorLock_Loose");
            float[,]? height257 = null;
            if (rootBytes is { Length: > 0 })
            {
                using MemoryStream ms = new(rootBytes, writable: false);
                MapFileSummary summary = MapFileSummaryReader.Read(ms, rootPath);
                if (summary.Kind is MapFileKind.Adt or MapFileKind.AdtTex)
                    height257 = DonorClientIndex.AssembleDenseLkHeight257(LkAdtReader.Read(rootBytes, null, null, tileX, tileY));
            }

            AdtPlacementCatalog? placements = TryReadPlacementCatalogFromBytes(obj0Bytes, obj0Path)
                ?? TryReadPlacementCatalogFromBytes(rootBytes, rootPath);
            return new DonorTilePayload(surface, height257, placements);
        }
        catch (Exception ex)
        {
            logErr.WriteLine($"Warning: failed to load loose donor lock tile '{mapName}_{tileX}_{tileY}': {ex.Message}");
            return null;
        }
    }

    private static DonorTilePayload? TryLoadClientDonorTile(
        ViewerClientSession session, string mapName, string format, int tileX, int tileY, TextWriter logErr)
    {
        bool isAlpha = string.Equals(format.Trim(), nameof(ClientMapFormat.Alpha053), StringComparison.OrdinalIgnoreCase)
            || string.Equals(format.Trim(), "alpha", StringComparison.OrdinalIgnoreCase);

        try
        {
            if (isAlpha)
            {
                string wdtPath = $"World\\Maps\\{mapName}\\{mapName}.wdt";
                byte[]? wdtBytes = session.ReadFile(wdtPath);
                if (wdtBytes is not { Length: > 0 }) return null;
                if (!AlphaWdtReader.TryReadTile(wdtBytes, tileX, tileY, wdtPath, out AlphaTileData? alphaTile) || alphaTile is null)
                    return null;

                LkAdtData converted = AlphaToLkConverter.ConvertTile(alphaTile, tileX, tileY);
                TileSurfaceData? alphaSurface = converted.TextureNames.Count > 0
                    ? MapSurfaceTransferService.BuildCanonicalTileSurface(
                        LkAdtWriter.Build(converted), null, mapName, tileX, tileY, wdtBigAlpha: true, "DonorLock_Alpha053")
                    : null;
                float[,]? alphaHeight257 = DonorClientIndex.LoadDonorHeight257(
                    session, mapName, format, tileX, tileY, DonorDihedralTransform.Identity);
                AdtPlacementCatalog? alphaPlacements = BuildAlphaPlacementCatalog(alphaTile, wdtPath);
                return new DonorTilePayload(alphaSurface, alphaHeight257, alphaPlacements);
            }

            byte[]? wdt = session.ReadFile($"World\\Maps\\{mapName}\\{mapName}.wdt");
            uint mphd = wdt is { Length: >= 12 } ? TileFactorExtractor.ReadWdtMphdFlags(wdt) : 0u;
            bool wdtBigAlpha = (mphd & WdtMphdBigAlphaMask) != 0;
            string rootVirtual = $"World\\Maps\\{mapName}\\{mapName}_{tileX}_{tileY}.adt";
            string tex0Virtual = $"World\\Maps\\{mapName}\\{mapName}_{tileX}_{tileY}_tex0.adt";
            string obj0Virtual = $"World\\Maps\\{mapName}\\{mapName}_{tileX}_{tileY}_obj0.adt";
            byte[]? rootBytes = session.ReadFile(rootVirtual);
            byte[]? tex0Bytes = session.ReadFile(tex0Virtual);
            byte[]? obj0Bytes = session.ReadFile(obj0Virtual);
            if (rootBytes is not { Length: > 0 } && tex0Bytes is not { Length: > 0 } && obj0Bytes is not { Length: > 0 })
                return null;

            TileSurfaceData? surface = MapSurfaceTransferService.BuildCanonicalTileSurface(
                rootBytes, tex0Bytes, mapName, tileX, tileY, wdtBigAlpha, "DonorLock_StandardLK");
            float[,]? height257 = DonorClientIndex.LoadDonorHeight257(
                session, mapName, format, tileX, tileY, DonorDihedralTransform.Identity);
            AdtPlacementCatalog? placements = TryReadPlacementCatalogFromBytes(obj0Bytes, obj0Virtual)
                ?? TryReadPlacementCatalogFromBytes(rootBytes, rootVirtual);
            return new DonorTilePayload(surface, height257, placements);
        }
        catch (Exception ex)
        {
            logErr.WriteLine($"Warning: failed to load donor lock tile '{mapName}_{tileX}_{tileY}' from '{session.ClientRoot}': {ex.Message}");
            return null;
        }
    }

    private static AdtPlacementCatalog? BuildAlphaPlacementCatalog(AlphaTileData alphaTile, string wdtPath)
    {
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
            Vector3 bMin = w.BoundsMin, bMax = w.BoundsMax;
            if (!float.IsFinite(bMin.X) || !float.IsFinite(bMin.Y) || !float.IsFinite(bMin.Z) ||
                !float.IsFinite(bMax.X) || !float.IsFinite(bMax.Y) || !float.IsFinite(bMax.Z))
            {
                bMin = w.Position - new Vector3(16f, 16f, 16f);
                bMax = w.Position + new Vector3(16f, 16f, 16f);
            }
            modfs.Add(new AdtWorldModelPlacement(id, w.ModelPath, w.UniqueId, w.Position, w.Rotation, bMin, bMax, w.Flags, 0, 0, 1024));
        }

        return new AdtPlacementCatalog(wdtPath, MapFileKind.Adt, modelNames, wmoNames, mddfs, modfs);
    }

    private static AdtPlacementCatalog? TryReadPlacementCatalogFromBytes(byte[]? bytes, string virtualPath)
    {
        if (bytes is not { Length: > 0 }) return null;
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

    private static int GetOrAddNameId(List<string> names, Dictionary<string, int> lookup, string path)
    {
        if (lookup.TryGetValue(path, out int id)) return id;
        id = names.Count;
        names.Add(path);
        lookup[path] = id;
        return id;
    }

    private static byte[]? TryReadAllBytes(string path)
    {
        try { return File.ReadAllBytes(path); }
        catch (IOException) { return null; }
        catch (UnauthorizedAccessException) { return null; }
    }

    private sealed record DonorTilePayload(
        TileSurfaceData? Surface,
        float[,]? Height257,
        AdtPlacementCatalog? Placements)
    {
        public static DonorTilePayload Empty { get; } = new(null, null, null);
        public bool HasUsableData => Surface is not null || Height257 is not null || Placements is not null;
    }

    private sealed class DonorSourceCatalog
    {
        public List<string> ClientRoots { get; } = [];
        public Dictionary<(string Map, int X, int Y), List<(string ClientRoot, string Format)>> Candidates { get; } = new();
        public string? LooseParentDir { get; set; }

        public static DonorSourceCatalog Build(string? donorManifestPath, string? guideMapDir)
        {
            DonorSourceCatalog catalog = new();
            if (!string.IsNullOrWhiteSpace(guideMapDir) && Directory.Exists(guideMapDir))
            {
                string? parent = Path.GetDirectoryName(Path.GetFullPath(guideMapDir));
                if (!string.IsNullOrEmpty(parent)) catalog.LooseParentDir = parent;
            }

            if (string.IsNullOrWhiteSpace(donorManifestPath) || !File.Exists(donorManifestPath))
                return catalog;

            try
            {
                DonorMatchManifest? manifest = JsonSerializer.Deserialize<DonorMatchManifest>(
                    File.ReadAllText(Path.GetFullPath(donorManifestPath)), JsonOptions);
                if (manifest is null) return catalog;

                foreach (TargetDonorMatchRow row in manifest.Tiles)
                {
                    AddTileCandidate(row.Best);
                    if (row.TopCandidates is not null)
                        foreach (DonorCandidateMatch c in row.TopCandidates) AddTileCandidate(c);
                    if (row.ChunkPatches is null) continue;
                    foreach (TargetChunkPatchMatchRow patch in row.ChunkPatches)
                    {
                        AddChunkCandidate(patch.Best);
                        if (patch.TopCandidates is null) continue;
                        foreach (DonorChunkCandidateMatch c in patch.TopCandidates) AddChunkCandidate(c);
                    }
                }
            }
            catch (Exception ex) when (ex is IOException or JsonException)
            {
                // Missing or malformed donor manifest leaves only loose guide ADT resolution available.
            }

            return catalog;

            void RegisterRootAndCandidate(string clientRoot, string donorFormat, string donorMap, int donorTileX, int donorTileY)
            {
                if (!catalog.ClientRoots.Contains(clientRoot, StringComparer.OrdinalIgnoreCase))
                    catalog.ClientRoots.Add(clientRoot);
                var key = (donorMap.Trim().ToLowerInvariant(), donorTileX, donorTileY);
                if (!catalog.Candidates.TryGetValue(key, out List<(string ClientRoot, string Format)>? list))
                {
                    list = [];
                    catalog.Candidates[key] = list;
                }
                if (!list.Any(x => string.Equals(x.ClientRoot, clientRoot, StringComparison.OrdinalIgnoreCase)))
                    list.Add((clientRoot, donorFormat));
            }

            void AddTileCandidate(DonorCandidateMatch? c)
            {
                if (c is null || string.IsNullOrWhiteSpace(c.ClientRoot)) return;
                RegisterRootAndCandidate(c.ClientRoot, c.DonorFormat, c.DonorMap, c.DonorTileX, c.DonorTileY);
            }

            void AddChunkCandidate(DonorChunkCandidateMatch? c)
            {
                if (c is null || string.IsNullOrWhiteSpace(c.ClientRoot)) return;
                RegisterRootAndCandidate(c.ClientRoot, c.DonorFormat, c.DonorMap, c.DonorTileX, c.DonorTileY);
            }
        }
    }

    private sealed class DonorSessionPool : IDisposable
    {
        private readonly Dictionary<string, ViewerClientSession> _sessions = new(StringComparer.OrdinalIgnoreCase);

        public ViewerClientSession? TryGet(string root, TextWriter logErr)
        {
            if (_sessions.TryGetValue(root, out ViewerClientSession? existing)) return existing;
            try
            {
                ViewerClientSession session = new(root);
                _sessions[root] = session;
                return session;
            }
            catch (Exception ex)
            {
                logErr.WriteLine($"Warning: failed to open donor client root '{root}': {ex.Message}");
                return null;
            }
        }

        public void Dispose()
        {
            foreach (ViewerClientSession session in _sessions.Values)
                session.Dispose();
            _sessions.Clear();
        }
    }
}
