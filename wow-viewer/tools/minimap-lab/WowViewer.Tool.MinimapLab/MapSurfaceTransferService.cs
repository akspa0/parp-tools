using System.Buffers.Binary;
using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.MinimapLab;

/// <summary>Normalized per-chunk terrain surface payload ready for LK v18 ADT assembly (canonical 64x64 Big-Alpha MCAL + 512-byte MCSH).</summary>
public sealed record TileChunkSurface(
    IReadOnlyList<LkMclyEntry> Layers,
    byte[]? AlphaMapData,
    byte[]? ShadowMap,
    AdtLiquidChunk? LiquidData,
    int AreaId,
    int HoleMask,
    int Flags,
    byte[]? AuthenticMccvColors,
    byte[]? MclvLighting,
    byte[]? McseData,
    bool HasTextureData);

/// <summary>Resolved terrain surface tables (<c>MTEX</c>, 256 chunk surfaces indexed <c>chunkY * 16 + chunkX</c>, <c>MFBO</c>, <c>MHDR</c>) for one tile.</summary>
public sealed record TileSurfaceData(
    List<string> TextureNames,
    TileChunkSurface?[] Chunks,
    int[,,]? MfboFlightBounds,
    uint MhdrFlags,
    string SourceTag);

/// <summary>Summary report of two-tier terrain surface transfer across all built tiles.</summary>
public sealed record MapSurfaceTransferReport(
    int Tier1TexturedTiles,
    int Tier1LiquidTiles,
    int Tier2WholeTiles,
    int Tier2PatchTiles,
    int TotalTexturedChunks,
    int TotalLiquidChunks,
    int SkippedZeroTextureDonors,
    int RejectedFloatingLiquidChunks = 0,
    int TextureMccvDropouts = 0);

/// <summary>
/// Two-tier terrain surface transfer service (<c>MTEX</c>, <c>MCLY</c>, canonical Big-Alpha 64x64 <c>MCAL</c>,
/// <c>MCSH</c>, <c>MH2O</c>, <c>HoleMask</c>, <c>AreaId</c>, <c>MFBO</c>, authentic <c>MCCV</c>):
/// Tier 1 reads original guide ADTs (<c>.adt</c> + Cataclysm split <c>_tex0.adt</c>);
/// Tier 2 donates matched Blizzard client tiles and sub-tile <c>4x4</c>/<c>2x2</c> patches (<c>0.5.3</c> Alpha WDT and
/// <c>3.0.1</c>/<c>3.3.5</c> Standard LK MPQs) with all 8 D4 dihedral transforms, Z-rebased <c>MH2O</c>, and the Spec 321 zero-texture guard.
/// </summary>
public static class MapSurfaceTransferService
{
    public const int ChunksPerAxis = 16;
    public const int ChunksPerTile = ChunksPerAxis * ChunksPerAxis;
    public const int AlphaGridSize = 64;
    public const int BigAlphaLayerBytes = AlphaGridSize * AlphaGridSize;
    public const int ShadowMapPackedBytes = 512;
    public const int MaxTextureLayersPerChunk = 4;
    public const int MccvByteCount = 580;

    /// <summary>
    /// Maximum yards a Z-rebased donor liquid surface may sit above local target fused ground before
    /// the liquid chunk is rejected as floating. Derived from the empirical buried-<c>WL*</c> ceiling in
    /// <see cref="GuidedWaterwayPriorService.WdlBuriedPlaneCeilingYards"/> (<c>8/3 = 2.6666667 yd</c>):
    /// Spec 327 measured that WDL-backed <c>WL*</c> planes more than <c>2.667 yd</c> above terrain are
    /// buried under dry hillsides; the same half-band collar bounds plausible shoreline liquid over ground.
    /// </summary>
    public const float DonorLiquidGroundToleranceYards = GuidedWaterwayPriorService.WdlBuriedPlaneCeilingYards;

    private const int MccvVertexCount = 145;
    private const byte NeutralMccvChannel = 127;
    private const byte OpaqueMccvAlpha = 255;
    private const int MaxTileCoord = 63;
    private const uint MclyUseAlphaFlag = 0x100u;
    private const uint MclyCompressedAlphaFlag = 0x200u;
    private const int McnkFlagHasMcsh = 0x01;
    private const int McnkFlagHasMccv = 0x40;
    private const int McnkFlagDoNotFixAlpha = 0x8000;
    private const uint WdtMphdBigAlphaMask = 0x4u | 0x80u;

    private static readonly JsonSerializerOptions JsonOptions = new() { PropertyNameCaseInsensitive = true };

    public static (Dictionary<(int TileX, int TileY), TileSurfaceData> SurfacesByTile, MapSurfaceTransferReport Report) TransferAll(
        string mapName,
        string? guideMapDir,
        IReadOnlyDictionary<(int TileX, int TileY), GuidedTileHeight> fusedTiles,
        string? donorManifestPath = null,
        float donorSurfaceMinScore = 0.82f,
        TextWriter? output = null,
        TextWriter? error = null,
        bool transferTextures = true,
        float alpha053MinScore = WholeTileDonorCopyPolicy.Alpha053WholeTileMinScore)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(mapName);
        ArgumentNullException.ThrowIfNull(fusedTiles);

        TextWriter logOut = output ?? TextWriter.Null;
        TextWriter logErr = error ?? TextWriter.Null;
        string trimmedMap = mapName.Trim();

        Dictionary<(int TileX, int TileY), TileSurfaceData> surfacesByTile = new();
        int tier1TexturedTiles = 0, tier1LiquidTiles = 0;

        // Tier 1: Authentic guide root .adt + Cataclysm split _tex0.adt files.
        if (!string.IsNullOrWhiteSpace(guideMapDir) && Directory.Exists(guideMapDir))
        {
            string fullGuideDir = Path.GetFullPath(guideMapDir);
            bool guideWdtBigAlpha = TryReadDirectoryWdtBigAlpha(fullGuideDir, trimmedMap);
            Dictionary<(int TileX, int TileY), string> rootPaths = new(), tex0Paths = new();
            IndexGuideSurfaceFiles(fullGuideDir, trimmedMap, rootPaths, tex0Paths);

            foreach ((int tx, int ty) in fusedTiles.Keys.OrderBy(static k => k.TileY).ThenBy(static k => k.TileX))
            {
                rootPaths.TryGetValue((tx, ty), out string? rootPath);
                tex0Paths.TryGetValue((tx, ty), out string? tex0Path);
                if (rootPath is null && tex0Path is null) continue;

                TileSurfaceData? surface = LoadTier1FromPaths(rootPath, tex0Path, trimmedMap, tx, ty, guideWdtBigAlpha, logErr, transferTextures);
                if (surface is null) continue;

                surfacesByTile[(tx, ty)] = surface;
                if (HasAnyTexturedChunk(surface)) tier1TexturedTiles++;
                if (HasAnyLiquidChunk(surface)) tier1LiquidTiles++;
            }
        }

        // Tier 2: Matched Blizzard client donors (whole-tile + 4x4/2x2 chunk patches).
        int tier2WholeTiles = 0, tier2PatchTiles = 0, skippedZeroTextureDonors = 0, rejectedFloatingLiquidChunks = 0;
        if (!string.IsNullOrWhiteSpace(donorManifestPath) && File.Exists(donorManifestPath))
        {
            DonorMatchManifest? manifest = null;
            try
            {
                manifest = JsonSerializer.Deserialize<DonorMatchManifest>(File.ReadAllText(Path.GetFullPath(donorManifestPath)), JsonOptions);
            }
            catch (Exception ex) when (ex is IOException or JsonException)
            {
                logErr.WriteLine($"Warning: failed to read donor manifest '{donorManifestPath}' for surface transfer: {ex.Message}");
            }

            if (manifest is not null)
            {
                TransferTier2DonorSurfaces(
                    manifest, fusedTiles, surfacesByTile, donorSurfaceMinScore, alpha053MinScore, logOut, logErr, transferTextures,
                    out tier2WholeTiles, out tier2PatchTiles, out skippedZeroTextureDonors,
                    out rejectedFloatingLiquidChunks);
            }
        }

        int totalTexturedChunks = 0, totalLiquidChunks = 0, textureMccvDropouts = 0;
        foreach (TileSurfaceData surface in surfacesByTile.Values)
        {
            textureMccvDropouts += CountTextureMccvDropouts(surface.TextureNames, surface.Chunks);
            for (int i = 0; i < surface.Chunks.Length; i++)
            {
                TileChunkSurface? c = surface.Chunks[i];
                if (c is null) continue;
                if (c.HasTextureData) totalTexturedChunks++;
                if (c.LiquidData is { Layers.Count: > 0 }) totalLiquidChunks++;
            }
        }

        return (surfacesByTile, new MapSurfaceTransferReport(
            tier1TexturedTiles, tier1LiquidTiles, tier2WholeTiles, tier2PatchTiles,
            totalTexturedChunks, totalLiquidChunks, skippedZeroTextureDonors,
            rejectedFloatingLiquidChunks, textureMccvDropouts));
    }

    public static TileSurfaceData? LoadTier1TileSurface(
        string guideMapDir, string mapName, int tileX, int tileY, bool? guideWdtBigAlpha = null, TextWriter? error = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(guideMapDir);
        ArgumentException.ThrowIfNullOrWhiteSpace(mapName);

        string fullGuideDir = Path.GetFullPath(guideMapDir);
        if (!Directory.Exists(fullGuideDir)) return null;

        string trimmedMap = mapName.Trim();
        bool wdtBigAlpha = guideWdtBigAlpha ?? TryReadDirectoryWdtBigAlpha(fullGuideDir, trimmedMap);
        string? rootPath = ResolveTileFile(fullGuideDir, trimmedMap, tileX, tileY, ".adt");
        string? tex0Path = ResolveTileFile(fullGuideDir, trimmedMap, tileX, tileY, "_tex0.adt");
        return LoadTier1FromPaths(rootPath, tex0Path, trimmedMap, tileX, tileY, wdtBigAlpha, error ?? TextWriter.Null);
    }

    public static TileSurfaceData? BuildCanonicalTileSurface(
        byte[]? rootBytes, byte[]? tex0Bytes, string mapName, int tileX, int tileY, bool wdtBigAlpha, string sourceTag,
        bool transferTextures = true)
    {
        bool hasRoot = rootBytes is { Length: > 0 };
        bool hasTex0 = tex0Bytes is { Length: > 0 };
        if (!hasRoot && !hasTex0) return null;

        LkAdtData? rootAdt = null;
        int[,,]? mfbo = null;
        uint mhdrFlags = 0u;
        if (hasRoot)
        {
            rootAdt = LkAdtReader.Read(rootBytes!, null, null, tileX, tileY);
            mfbo = rootAdt.MfboFlightBounds ?? TryReadMfbo(rootBytes!);
            mhdrFlags = rootAdt.MhdrFlags;
        }

        LkMcnkData?[] rootByIdx = new LkMcnkData?[ChunksPerTile];
        if (rootAdt is not null)
        {
            foreach (LkMcnkData chunk in rootAdt.Chunks)
                if ((uint)chunk.IndexX < ChunksPerAxis && (uint)chunk.IndexY < ChunksPerAxis)
                    rootByIdx[(chunk.IndexY * ChunksPerAxis) + chunk.IndexX] = chunk;
        }

        // Parse split _tex0.adt via AdtTextureReader (supports headerless Cataclysm _tex0 MCNK chunks and embedded-header _tex0).
        AdtTextureFile? splitTexFile = null;
        AdtTextureChunk?[]? splitByIdx = null;
        if (hasTex0)
        {
            using MemoryStream texStream = new(tex0Bytes!, writable: false);
            MapFileSummary texSummary = MapFileSummaryReader.Read(texStream, $"{mapName}_{tileX}_{tileY}_tex0.adt");
            splitTexFile = AdtTextureReader.Read(texStream, texSummary, AdtMcalDecodeProfile.Cataclysm400, defaultBigAlpha: true);
            splitByIdx = new AdtTextureChunk?[ChunksPerTile];
            foreach (AdtTextureChunk tc in splitTexFile.Chunks)
            {
                int idx = ((uint)tc.ChunkX < ChunksPerAxis && (uint)tc.ChunkY < ChunksPerAxis)
                    ? (tc.ChunkY * ChunksPerAxis) + tc.ChunkX : tc.ChunkIndex;
                if ((uint)idx < ChunksPerTile) splitByIdx[idx] = tc;
            }
        }

        bool useSplitTextures = splitTexFile is { TextureNames.Count: > 0 };
        List<string> textureNames = !transferTextures ? []
            : (useSplitTextures
                ? [.. splitTexFile!.TextureNames]
                : (rootAdt is { TextureNames.Count: > 0 } ? [.. rootAdt.TextureNames] : []));

        TileChunkSurface?[] chunks = new TileChunkSurface?[ChunksPerTile];
        bool anyChunkPopulated = false;

        for (int idx = 0; idx < ChunksPerTile; idx++)
        {
            LkMcnkData? rc = rootByIdx[idx];
            AdtTextureChunk? tc = splitByIdx?[idx];
            if (rc is null && tc is null) continue;

            IReadOnlyList<LkMclyEntry> layers = [];
            byte[]? alphaData = null, shadowMap = null;
            bool hasTextureData = false;

            if (transferTextures && useSplitTextures && tc is { Layers.Count: > 0 })
            {
                (layers, alphaData) = RepackDecodedTextureChunkLayers(tc.Layers, textureNames.Count);
                hasTextureData = layers.Count > 0;
                shadowMap = NormalizeShadowMapTo512(tc.ShadowMap) ?? NormalizeShadowMapTo512(rc?.ShadowMap);
            }
            else if (transferTextures && !useSplitTextures && rc is { Layers.Count: > 0 } && textureNames.Count > 0)
            {
                (layers, alphaData) = NormalizeChunkLayersToBigAlpha(
                    rc.Layers, rc.AlphaMapData, textureNames.Count,
                    InferChunkBigAlpha(rc, wdtBigAlpha), (rc.Flags & McnkFlagDoNotFixAlpha) != 0, AdtMcalDecodeProfile.LichKingStrict);
                hasTextureData = layers.Count > 0;
                shadowMap = NormalizeShadowMapTo512(rc.ShadowMap);
            }
            else if (rc is not null)
            {
                shadowMap = NormalizeShadowMapTo512(rc.ShadowMap);
            }

            AdtLiquidChunk? liquid = rc?.LiquidData is { Layers.Count: > 0 } ? rc.LiquidData : null;
            byte[]? mccv = ResolveChunkMccv(rc?.MccvColors, hasTextureData);
            byte[]? mclv = rc?.MclvLighting is { Length: >= MccvByteCount } ? CloneBytes(rc.MclvLighting, MccvByteCount) : null;
            byte[]? mcse = rc?.McseData is { Length: > 0 } ? (byte[])rc.McseData.Clone() : null;
            int areaId = rc?.AreaId ?? 0, holeMask = rc?.HoleMask ?? 0;
            int flags = SanitizeMcnkFlags(rc?.Flags ?? 0, shadowMap is not null, alphaData is not null, mccv is not null);

            if (hasTextureData || liquid is not null || shadowMap is not null || areaId != 0 || holeMask != 0 ||
                mccv is not null || mclv is not null || mcse is not null || flags != 0)
            {
                chunks[idx] = new TileChunkSurface(
                    layers, alphaData, shadowMap, liquid, areaId, holeMask, flags, mccv, mclv, mcse, hasTextureData);
                anyChunkPopulated = true;
            }
        }

        return (!anyChunkPopulated && mfbo is null && textureNames.Count == 0)
            ? null
            : new TileSurfaceData(textureNames, chunks, mfbo, mhdrFlags, sourceTag);
    }

    public static (IReadOnlyList<LkMclyEntry> Layers, byte[]? AlphaMapData) NormalizeChunkLayersToBigAlpha(
        IReadOnlyList<LkMclyEntry> rawLayers,
        byte[]? rawAlphaData,
        int textureCount,
        bool useBigAlpha,
        bool doNotFixAlphaMap,
        AdtMcalDecodeProfile profile)
    {
        ArgumentNullException.ThrowIfNull(rawLayers);
        if (rawLayers.Count == 0 || textureCount <= 0) return ([], null);

        AdtTextureLayerDescriptor[] descriptors = new AdtTextureLayerDescriptor[rawLayers.Count];
        for (int i = 0; i < rawLayers.Count; i++)
            descriptors[i] = new AdtTextureLayerDescriptor(i, rawLayers[i].TextureId, rawLayers[i].Flags, rawLayers[i].AlphaOffset, rawLayers[i].EffectId);

        List<(uint TexId, uint RawFlags, uint EffectId, byte[]? DecodedAlpha)> valid = new(MaxTextureLayersPerChunk);
        for (int i = 0; i < rawLayers.Count && valid.Count < MaxTextureLayersPerChunk; i++)
        {
            LkMclyEntry raw = rawLayers[i];
            if (raw.TextureId >= (uint)textureCount) continue;

            byte[]? decodedAlpha = null;
            if (valid.Count > 0)
            {
                if (rawAlphaData is { Length: > 0 })
                {
                    AdtTextureLayerDescriptor? next = i + 1 < descriptors.Length ? descriptors[i + 1] : null;
                    AdtMcalDecodedLayer? decoded = AdtMcalDecoder.DecodeLayer(
                        rawAlphaData, descriptors[i], next, useBigAlpha, doNotFixAlphaMap, profile);
                    if (decoded is { AlphaMap.Length: >= BigAlphaLayerBytes })
                        decodedAlpha = decoded.AlphaMap.Length == BigAlphaLayerBytes ? decoded.AlphaMap : CloneBytes(decoded.AlphaMap, BigAlphaLayerBytes);
                }

                decodedAlpha ??= new byte[BigAlphaLayerBytes];
            }

            valid.Add((raw.TextureId, raw.Flags, raw.EffectId, decodedAlpha));
        }

        return PackCanonicalBigAlphaLayers(valid);
    }

    /// <summary>Exact integer D4 pullback matching <see cref="DonorHeight257Sampler.TransformDensePoint"/> (<c>dst[y, x] == src[sy, sx]</c>).</summary>
    public static (int SourceX, int SourceY) TransformDiscretePoint(int x, int y, DonorDihedralTransform transform, int maxCoord) => transform switch
    {
        DonorDihedralTransform.Identity => (x, y),
        DonorDihedralTransform.Rot90 => (maxCoord - y, x),
        DonorDihedralTransform.Rot180 => (maxCoord - x, maxCoord - y),
        DonorDihedralTransform.Rot270 => (y, maxCoord - x),
        DonorDihedralTransform.FlipX => (maxCoord - x, y),
        DonorDihedralTransform.FlipY => (x, maxCoord - y),
        DonorDihedralTransform.Transpose => (y, x),
        DonorDihedralTransform.AntiTranspose => (maxCoord - y, maxCoord - x),
        _ => throw new ArgumentOutOfRangeException(nameof(transform), transform, null),
    };

    public static byte[] TransformAlphaLayer64(ReadOnlySpan<byte> src4096, DonorDihedralTransform transform)
    {
        if (src4096.Length < BigAlphaLayerBytes)
            throw new ArgumentException($"Expected at least {BigAlphaLayerBytes} bytes for a 64x64 alpha layer, got {src4096.Length}.", nameof(src4096));

        byte[] dst = new byte[BigAlphaLayerBytes];
        if (transform == DonorDihedralTransform.Identity) { src4096[..BigAlphaLayerBytes].CopyTo(dst); return dst; }

        for (int y = 0; y < AlphaGridSize; y++)
        {
            int dstRow = y * AlphaGridSize;
            for (int x = 0; x < AlphaGridSize; x++)
            {
                (int sx, int sy) = TransformDiscretePoint(x, y, transform, AlphaGridSize - 1);
                dst[dstRow + x] = src4096[(sy * AlphaGridSize) + sx];
            }
        }
        return dst;
    }

    public static byte[] TransformShadowMap512(ReadOnlySpan<byte> src512, DonorDihedralTransform transform)
    {
        if (src512.Length < ShadowMapPackedBytes)
            throw new ArgumentException($"Expected at least {ShadowMapPackedBytes} bytes for a packed MCSH shadow map, got {src512.Length}.", nameof(src512));

        byte[] dst = new byte[ShadowMapPackedBytes];
        if (transform == DonorDihedralTransform.Identity) { src512[..ShadowMapPackedBytes].CopyTo(dst); return dst; }

        for (int y = 0; y < AlphaGridSize; y++)
        {
            int dstRowByte = y * 8;
            for (int x = 0; x < AlphaGridSize; x++)
            {
                (int sx, int sy) = TransformDiscretePoint(x, y, transform, AlphaGridSize - 1);
                if ((src512[(sy * 8) + (sx >> 3)] & (1 << (sx & 7))) != 0)
                    dst[dstRowByte + (x >> 3)] |= (byte)(1 << (x & 7));
            }
        }
        return dst;
    }

    public static int TransformHoleMask16(int holeMask, DonorDihedralTransform transform)
    {
        ushort src = unchecked((ushort)(holeMask & 0xFFFF));
        if (src == 0 || transform == DonorDihedralTransform.Identity) return src;

        ushort dst = 0;
        for (int hy = 0; hy < 4; hy++)
            for (int hx = 0; hx < 4; hx++)
            {
                (int sx, int sy) = TransformDiscretePoint(hx, hy, transform, 3);
                if ((src & (1 << ((sy * 4) + sx))) != 0) dst |= (ushort)(1 << ((hy * 4) + hx));
            }
        return dst;
    }

    public static AdtLiquidChunk TransformLiquidChunk(
        AdtLiquidChunk srcChunk, int dstChunkIndex, DonorDihedralTransform transform, float heightDeltaZ)
    {
        ArgumentNullException.ThrowIfNull(srcChunk);
        float dz = float.IsFinite(heightDeltaZ) ? heightDeltaZ : 0f;
        ulong? fishable = srcChunk.FishableMask.HasValue ? TransformMask64(srcChunk.FishableMask.Value, transform) : null;
        ulong? deep = srcChunk.DeepMask.HasValue ? TransformMask64(srcChunk.DeepMask.Value, transform) : null;

        List<AdtLiquidLayer> transformedLayers = new(srcChunk.Layers.Count);
        foreach (AdtLiquidLayer layer in srcChunk.Layers)
            transformedLayers.Add(TransformLiquidLayer(layer, transform, dz));
        return new AdtLiquidChunk(dstChunkIndex, fishable, deep, transformedLayers);
    }

    public static bool ApplyDonorTileSurface(
        TileSurfaceData donorSurface,
        float[,]? donorHeight257,
        int donorChunkX,
        int donorChunkY,
        int targetChunkX,
        int targetChunkY,
        int sizeChunks,
        DonorDihedralTransform transform,
        float[,] targetFusedHeight257,
        ref TileSurfaceData? targetSurface,
        out bool skippedZeroTexture,
        bool transferTextures = true)
        => ApplyDonorTileSurface(
            donorSurface, donorHeight257, donorChunkX, donorChunkY, targetChunkX, targetChunkY,
            sizeChunks, transform, targetFusedHeight257, ref targetSurface, out skippedZeroTexture,
            out _, out _, preferDonorVertexColors: false, transferTextures);

    /// <summary>
    /// Applies a donor surface patch with terrain-conforming liquid gating and atomic texture/MCCV pairing.
    /// <paramref name="preferDonorVertexColors"/> is the hook for an explicit <c>VertexColors</c> lock override
    /// (Slice C): when true, donor MCCV replaces authentic target MCCV alongside donor texture layers.
    /// </summary>
    public static bool ApplyDonorTileSurface(
        TileSurfaceData donorSurface,
        float[,]? donorHeight257,
        int donorChunkX,
        int donorChunkY,
        int targetChunkX,
        int targetChunkY,
        int sizeChunks,
        DonorDihedralTransform transform,
        float[,] targetFusedHeight257,
        ref TileSurfaceData? targetSurface,
        out bool skippedZeroTexture,
        out int rejectedFloatingLiquidChunks,
        out int textureMccvDropouts,
        bool preferDonorVertexColors = false,
        bool transferTextures = true)
    {
        ArgumentNullException.ThrowIfNull(donorSurface);
        ArgumentNullException.ThrowIfNull(targetFusedHeight257);

        rejectedFloatingLiquidChunks = 0;
        textureMccvDropouts = 0;

        if (donorSurface.TextureNames.Count == 0 && transferTextures)
        {
            skippedZeroTexture = true;
            return false;
        }

        skippedZeroTexture = false;
        if (sizeChunks <= 0 || sizeChunks > ChunksPerAxis ||
            donorChunkX < 0 || donorChunkX + sizeChunks > ChunksPerAxis ||
            donorChunkY < 0 || donorChunkY + sizeChunks > ChunksPerAxis ||
            targetChunkX < 0 || targetChunkX + sizeChunks > ChunksPerAxis ||
            targetChunkY < 0 || targetChunkY + sizeChunks > ChunksPerAxis)
            return false;

        List<string> targetTextures = targetSurface is not null ? targetSurface.TextureNames : [];
        Dictionary<string, uint> texLookup = BuildTextureLookup(targetTextures);
        TileChunkSurface?[] targetChunks = targetSurface is not null ? targetSurface.Chunks : new TileChunkSurface?[ChunksPerTile];

        bool anyApplied = false;
        int maxLocalChunk = sizeChunks - 1;

        for (int localDstCy = 0; localDstCy < sizeChunks; localDstCy++)
        {
            int dstCy = targetChunkY + localDstCy;
            for (int localDstCx = 0; localDstCx < sizeChunks; localDstCx++)
            {
                int dstCx = targetChunkX + localDstCx;
                int dstIdx = (dstCy * ChunksPerAxis) + dstCx;
                (int localSrcCx, int localSrcCy) = TransformDiscretePoint(localDstCx, localDstCy, transform, maxLocalChunk);
                int srcCx = donorChunkX + localSrcCx, srcCy = donorChunkY + localSrcCy;
                TileChunkSurface? srcChunk = donorSurface.Chunks[(srcCy * ChunksPerAxis) + srcCx];
                if (srcChunk is null) continue;

                TileChunkSurface? existing = targetChunks[dstIdx];
                bool needTexture = transferTextures && existing?.HasTextureData != true && srcChunk.HasTextureData && srcChunk.Layers.Count > 0;
                bool needLiquid = existing?.LiquidData is not { Layers.Count: > 0 } && srcChunk.LiquidData is { Layers.Count: > 0 };
                bool needMetadata = !transferTextures && existing is null;
                if (!needTexture && !needLiquid && !needMetadata) continue;

                IReadOnlyList<LkMclyEntry> outLayers = existing?.Layers ?? [];
                byte[]? outAlpha = existing?.AlphaMapData, outShadow = existing?.ShadowMap;
                byte[]? outMccv = existing?.AuthenticMccvColors;
                int outAreaId = existing?.AreaId ?? 0, outHoleMask = existing?.HoleMask ?? 0, outFlags = existing?.Flags ?? 0;
                bool outHasTexture = existing?.HasTextureData ?? false;

                if (needMetadata)
                {
                    outAreaId = srcChunk.AreaId;
                    outHoleMask = 0; // Donor holes never punch holes in the target surface.
                    outMccv = srcChunk.AuthenticMccvColors is { Length: >= MccvByteCount }
                        ? TransformMccv145(srcChunk.AuthenticMccvColors, transform) : null;
                    outFlags = SanitizeMcnkFlags(srcChunk.Flags, outShadow is not null, outAlpha is not null, outMccv is not null);
                    if (outAreaId == 0 && outHoleMask == 0 && outMccv is null && !needLiquid) continue;
                    anyApplied = true;
                }

                if (needTexture)
                {
                    (IReadOnlyList<LkMclyEntry> remappedLayers, byte[]? transformedAlpha) =
                        RemapAndTransformChunkLayers(srcChunk, donorSurface.TextureNames, targetTextures, texLookup, transform);
                    if (remappedLayers.Count > 0)
                    {
                        outLayers = remappedLayers;
                        outAlpha = transformedAlpha;
                        outHasTexture = true;
                        if (outShadow is null && srcChunk.ShadowMap is { Length: >= ShadowMapPackedBytes })
                            outShadow = TransformShadowMap512(srcChunk.ShadowMap, transform);

                        // Atomic texture + MCCV: donor vertex colors travel with donor layers unless
                        // authentic target MCCV exists (or an explicit VertexColors lock override wins).
                        byte[]? authenticMccv = existing?.AuthenticMccvColors is { Length: >= MccvByteCount }
                            ? CloneBytes(existing.AuthenticMccvColors, MccvByteCount) : null;
                        byte[]? donorMccv = srcChunk.AuthenticMccvColors is { Length: >= MccvByteCount }
                            ? TransformMccv145(srcChunk.AuthenticMccvColors, transform) : null;
                        outMccv = (!preferDonorVertexColors && authenticMccv is not null)
                            ? authenticMccv
                            : (donorMccv ?? CreateNeutralMccvFallback());

                        if (existing is null)
                        {
                            outAreaId = srcChunk.AreaId;
                            outHoleMask = 0; // Donor holes never punch holes in the target surface.
                        }
                        outFlags = SanitizeMcnkFlags(
                            existing is null ? srcChunk.Flags : existing.Flags,
                            outShadow is not null, outAlpha is not null, outMccv is not null);
                        anyApplied = true;
                    }
                }

                AdtLiquidChunk? outLiquid = existing?.LiquidData;
                if (needLiquid)
                {
                    float dz = ComputeChunkCenterHeightDelta(targetFusedHeight257, dstCx, dstCy, donorHeight257, srcCx, srcCy);
                    AdtLiquidChunk rebased = TransformLiquidChunk(srcChunk.LiquidData!, dstIdx, transform, dz);
                    bool conforming = rebased.Layers.Count > 0 && rebased.Layers.All(
                        l => IsLiquidLayerTerrainConforming(l, targetFusedHeight257, dstCx, dstCy));
                    if (conforming)
                    {
                        outLiquid = rebased;
                        anyApplied = true;
                    }
                    else
                    {
                        rejectedFloatingLiquidChunks++;
                    }
                }

                targetChunks[dstIdx] = new TileChunkSurface(
                    outLayers, outAlpha, outShadow, outLiquid, outAreaId, outHoleMask, outFlags,
                    outMccv, existing?.MclvLighting, existing?.McseData, outHasTexture);
            }
        }

        // Post-transfer per-chunk invariant: no textured chunk may silently lose its MCCV payload.
        for (int i = 0; i < targetChunks.Length; i++)
        {
            TileChunkSurface? c = targetChunks[i];
            if (c is null || !c.HasTextureData || c.AuthenticMccvColors is { Length: >= MccvByteCount }) continue;
            targetChunks[i] = c with
            {
                AuthenticMccvColors = CreateNeutralMccvFallback(),
                Flags = SanitizeMcnkFlags(c.Flags, c.ShadowMap is not null, c.AlphaMapData is not null, hasAuthenticMccv: true),
            };
            anyApplied = true;
        }

        textureMccvDropouts = CountTextureMccvDropouts(targetTextures, targetChunks);

        if (anyApplied)
        {
            string tag = sizeChunks >= ChunksPerAxis ? "Tier2_DonorWhole" : "Tier2_DonorPatch";
            targetSurface = targetSurface is null
                ? new TileSurfaceData(targetTextures, targetChunks, null, 0u, tag)
                : (!targetSurface.SourceTag.Contains("Tier2", StringComparison.Ordinal)
                    ? targetSurface with { SourceTag = $"{targetSurface.SourceTag}+{tag}" }
                    : targetSurface);
        }

        return anyApplied;
    }

    /// <summary>
    /// Builds a verbatim whole-tile donor surface: donor <c>MTEX</c> table and all 256 chunks transformed
    /// by the D4 pullback, with <c>HoleMask = 0</c> on every chunk and no Tier 1 merge.
    /// Liquid is admitted only when terrain-conforming against the target fused height257.
    /// </summary>
    public static TileSurfaceData ApplyVerbatimWholeTileSurface(
        TileSurfaceData donorSurface,
        float[,]? donorHeight257,
        DonorDihedralTransform transform,
        float[,] targetFusedHeight257)
        => ApplyVerbatimWholeTileSurface(donorSurface, donorHeight257, transform, targetFusedHeight257, out _);

    /// <summary>
    /// Builds a verbatim whole-tile donor surface and reports the number of floating liquid chunks
    /// rejected by <see cref="IsLiquidLayerTerrainConforming"/>.
    /// </summary>
    public static TileSurfaceData ApplyVerbatimWholeTileSurface(
        TileSurfaceData donorSurface,
        float[,]? donorHeight257,
        DonorDihedralTransform transform,
        float[,] targetFusedHeight257,
        out int rejectedFloatingLiquidChunks)
    {
        ArgumentNullException.ThrowIfNull(donorSurface);
        ArgumentNullException.ThrowIfNull(targetFusedHeight257);
        rejectedFloatingLiquidChunks = 0;

        List<string> targetTextures = [.. donorSurface.TextureNames];
        Dictionary<string, uint> texLookup = BuildTextureLookup(targetTextures);
        TileChunkSurface?[] targetChunks = new TileChunkSurface?[ChunksPerTile];

        for (int dstCy = 0; dstCy < ChunksPerAxis; dstCy++)
        {
            for (int dstCx = 0; dstCx < ChunksPerAxis; dstCx++)
            {
                (int srcCx, int srcCy) = TransformDiscretePoint(dstCx, dstCy, transform, ChunksPerAxis - 1);
                TileChunkSurface? srcChunk = donorSurface.Chunks[(srcCy * ChunksPerAxis) + srcCx];
                if (srcChunk is null) continue;

                int dstIdx = (dstCy * ChunksPerAxis) + dstCx;
                (IReadOnlyList<LkMclyEntry> layers, byte[]? alpha) = RemapAndTransformChunkLayers(
                    srcChunk, donorSurface.TextureNames, targetTextures, texLookup, transform);
                bool hasTextureData = layers.Count > 0;
                byte[]? shadow = srcChunk.ShadowMap is { Length: >= ShadowMapPackedBytes }
                    ? TransformShadowMap512(srcChunk.ShadowMap, transform) : null;
                byte[]? mccv = srcChunk.AuthenticMccvColors is { Length: >= MccvByteCount }
                    ? TransformMccv145(srcChunk.AuthenticMccvColors, transform)
                    : (hasTextureData ? CreateNeutralMccvFallback() : null);
                byte[]? mclv = srcChunk.MclvLighting is { Length: >= MccvByteCount }
                    ? CloneBytes(srcChunk.MclvLighting, MccvByteCount) : null;
                byte[]? mcse = srcChunk.McseData is { Length: > 0 } ? (byte[])srcChunk.McseData.Clone() : null;

                AdtLiquidChunk? liquid = null;
                if (srcChunk.LiquidData is { Layers.Count: > 0 })
                {
                    float dz = ComputeChunkCenterHeightDelta(targetFusedHeight257, dstCx, dstCy, donorHeight257, srcCx, srcCy);
                    AdtLiquidChunk rebased = TransformLiquidChunk(srcChunk.LiquidData, dstIdx, transform, dz);
                    bool conforming = rebased.Layers.Count > 0 && rebased.Layers.All(
                        l => IsLiquidLayerTerrainConforming(l, targetFusedHeight257, dstCx, dstCy));
                    if (conforming)
                        liquid = rebased;
                    else
                        rejectedFloatingLiquidChunks++;
                }

                int flags = SanitizeMcnkFlags(srcChunk.Flags, shadow is not null, alpha is not null, mccv is not null);
                targetChunks[dstIdx] = new TileChunkSurface(
                    layers, alpha, shadow, liquid, srcChunk.AreaId, HoleMask: 0, flags,
                    mccv, mclv, mcse, hasTextureData);
            }
        }

        // Post-transfer per-chunk invariant: no textured chunk may silently lose its MCCV payload.
        for (int i = 0; i < targetChunks.Length; i++)
        {
            TileChunkSurface? c = targetChunks[i];
            if (c is null || !c.HasTextureData || c.AuthenticMccvColors is { Length: >= MccvByteCount }) continue;
            targetChunks[i] = c with
            {
                AuthenticMccvColors = CreateNeutralMccvFallback(),
                Flags = SanitizeMcnkFlags(c.Flags, c.ShadowMap is not null, c.AlphaMapData is not null, hasAuthenticMccv: true),
            };
        }

        return new TileSurfaceData(
            targetTextures, targetChunks, donorSurface.MfboFlightBounds, donorSurface.MhdrFlags, "Tier2_DonorWholeVerbatim");
    }

    private static void TransferTier2DonorSurfaces(
        DonorMatchManifest manifest,
        IReadOnlyDictionary<(int TileX, int TileY), GuidedTileHeight> fusedTiles,
        Dictionary<(int TileX, int TileY), TileSurfaceData> surfacesByTile,
        float donorSurfaceMinScore,
        float alpha053MinScore,
        TextWriter logOut,
        TextWriter logErr,
        bool transferTextures,
        out int tier2WholeTiles,
        out int tier2PatchTiles,
        out int skippedZeroTextureDonors,
        out int rejectedFloatingLiquidChunks)
    {
        tier2WholeTiles = tier2PatchTiles = skippedZeroTextureDonors = rejectedFloatingLiquidChunks = 0;
        List<Tier2SurfaceItem> items = [];

        foreach (TargetDonorMatchRow row in manifest.Tiles)
        {
            (int TileX, int TileY) coord = (row.TileX, row.TileY);
            if (!fusedTiles.ContainsKey(coord)) continue;

            DonorCandidateMatch? best = WholeTileDonorCopyPolicy.SelectWholeTileBest(row, donorSurfaceMinScore, alpha053MinScore);
            if (best is null) continue;
            bool isVerbatimCopy = WholeTileDonorCopyPolicy.IsVerbatimCopy(best);
            if (!isVerbatimCopy && transferTextures &&
                surfacesByTile.TryGetValue(coord, out TileSurfaceData? existingSurface) && AreAllChunksTextured(existingSurface))
                continue;

            if (!DonorHeight257Sampler.TryParseTransform(best.Transform, out DonorDihedralTransform transform))
                transform = DonorDihedralTransform.Identity;
            items.Add(new Tier2SurfaceItem(
                row.TileX, row.TileY, 0, 0, ChunksPerAxis, best.ClientRoot,
                best.DonorMap, best.DonorFormat, best.DonorTileX, best.DonorTileY,
                0, 0, transform, best.CombinedScore, IsWholeTile: true, IsVerbatimCopy: isVerbatimCopy));
        }

        if (items.Count == 0) return;

        HashSet<(int TileX, int TileY)> wholeModified = [];
        foreach (IGrouping<string, Tier2SurfaceItem> group in items
            .GroupBy(static i => i.ClientRoot, StringComparer.OrdinalIgnoreCase)
            .OrderBy(static g => g.Key, StringComparer.OrdinalIgnoreCase))
        {
            string clientRoot = group.Key;
            if (string.IsNullOrWhiteSpace(clientRoot) || !Directory.Exists(clientRoot))
            {
                logErr.WriteLine($"Warning: donor client root '{clientRoot}' does not exist for Tier 2 surface transfer.");
                continue;
            }

            using ViewerClientSession session = new(clientRoot);
            Dictionary<(string Map, string Format, int Tx, int Ty), CachedDonorTile> donorCache = new();
            Dictionary<string, byte[]?> alphaWdtCache = new(StringComparer.OrdinalIgnoreCase);
            Dictionary<string, bool> wdtBigAlphaCache = new(StringComparer.OrdinalIgnoreCase);

            foreach (Tier2SurfaceItem item in group
                .OrderByDescending(static i => i.IsWholeTile)
                .ThenByDescending(static i => i.CombinedScore))
            {
                var cacheKey = (item.DonorMap.ToLowerInvariant(), item.DonorFormat.ToLowerInvariant(), item.DonorTileX, item.DonorTileY);
                if (!donorCache.TryGetValue(cacheKey, out CachedDonorTile? cached))
                {
                    cached = LoadDonorTileFromSession(session, alphaWdtCache, wdtBigAlphaCache, item.DonorMap, item.DonorFormat, item.DonorTileX, item.DonorTileY, logErr, transferTextures);
                    donorCache[cacheKey] = cached;
                }

                if (cached.IsZeroTexture && transferTextures) { skippedZeroTextureDonors++; continue; }
                if (cached.Surface is null) continue;

                (int TileX, int TileY) targetKey = (item.TargetTileX, item.TargetTileY);
                surfacesByTile.TryGetValue(targetKey, out TileSurfaceData? targetSurface);

                if (item.IsVerbatimCopy)
                {
                    targetSurface = ApplyVerbatimWholeTileSurface(
                        cached.Surface, cached.Height257, item.Transform, fusedTiles[targetKey].Height257,
                        out int verbatimRejectedLiquid);
                    rejectedFloatingLiquidChunks += verbatimRejectedLiquid;
                    surfacesByTile[targetKey] = targetSurface;
                    wholeModified.Add(targetKey);
                    continue;
                }

                bool applied = ApplyDonorTileSurface(
                    cached.Surface, cached.Height257, item.DonorChunkX, item.DonorChunkY,
                    item.TargetChunkX, item.TargetChunkY, item.SizeChunks, item.Transform,
                    fusedTiles[targetKey].Height257, ref targetSurface, out bool skippedZero,
                    out int chunkRejectedLiquid, out _, transferTextures: transferTextures);
                rejectedFloatingLiquidChunks += chunkRejectedLiquid;

                if (skippedZero) { skippedZeroTextureDonors++; continue; }
                if (applied && targetSurface is not null)
                {
                    surfacesByTile[targetKey] = targetSurface;
                    if (item.IsWholeTile) wholeModified.Add(targetKey);
                }
            }
        }

        tier2WholeTiles = wholeModified.Count;
        logOut.WriteLine($"Tier 2 donor surface transfer: wholeTiles={tier2WholeTiles}, patchTiles=0, skippedZeroTexture={skippedZeroTextureDonors}, rejectedFloatingLiquidChunks={rejectedFloatingLiquidChunks}.");
    }

    private static CachedDonorTile LoadDonorTileFromSession(
        ViewerClientSession session,
        Dictionary<string, byte[]?> alphaWdtCache,
        Dictionary<string, bool> wdtBigAlphaCache,
        string mapName, string format, int tileX, int tileY, TextWriter logErr, bool transferTextures)
    {
        bool isAlpha = string.Equals(format?.Trim(), nameof(ClientMapFormat.Alpha053), StringComparison.OrdinalIgnoreCase)
            || string.Equals(format?.Trim(), "alpha", StringComparison.OrdinalIgnoreCase);

        if (isAlpha)
        {
            string wdtPath = $"World\\Maps\\{mapName}\\{mapName}.wdt";
            if (!alphaWdtCache.TryGetValue(wdtPath, out byte[]? wdtBytes))
                alphaWdtCache[wdtPath] = wdtBytes = session.ReadFile(wdtPath);
            if (wdtBytes is not { Length: > 0 }) return CachedDonorTile.Empty;

            try
            {
                if (!AlphaWdtReader.TryReadTile(wdtBytes, tileX, tileY, wdtPath, out AlphaTileData? alphaTile) || alphaTile is null)
                    return CachedDonorTile.Empty;

                LkAdtData converted = AlphaToLkConverter.ConvertTile(alphaTile, tileX, tileY);
                if (transferTextures && converted.TextureNames.Count == 0) return CachedDonorTile.ZeroTexture;

                TileSurfaceData surface = NormalizeLkAdtToCanonicalSurface(converted, wdtBigAlpha: true, "Tier2_Alpha053", transferTextures);
                float[,]? height257 = DonorClientIndex.LoadDonorHeight257(session, mapName, format ?? "Alpha053", tileX, tileY, DonorDihedralTransform.Identity);
                return new CachedDonorTile(surface, height257, IsZeroTexture: false);
            }
            catch (Exception ex)
            {
                logErr.WriteLine($"Warning: failed to load Alpha donor surface {mapName}_{tileX}_{tileY}: {ex.Message}");
                return CachedDonorTile.Empty;
            }
        }

        if (!wdtBigAlphaCache.TryGetValue(mapName, out bool wdtBigAlpha))
        {
            byte[]? wdtBytes = session.ReadFile($"World\\Maps\\{mapName}\\{mapName}.wdt");
            uint mphd = wdtBytes is { Length: >= 12 } ? TileFactorExtractor.ReadWdtMphdFlags(wdtBytes) : 0u;
            wdtBigAlphaCache[mapName] = wdtBigAlpha = (mphd & WdtMphdBigAlphaMask) != 0;
        }

        byte[]? rootBytes = session.ReadFile($"World\\Maps\\{mapName}\\{mapName}_{tileX}_{tileY}.adt");
        byte[]? tex0Bytes = session.ReadFile($"World\\Maps\\{mapName}\\{mapName}_{tileX}_{tileY}_tex0.adt");
        if (rootBytes is not { Length: > 0 } && tex0Bytes is not { Length: > 0 })
            return CachedDonorTile.Empty;

        try
        {
            TileSurfaceData? surface = BuildCanonicalTileSurface(rootBytes, tex0Bytes, mapName, tileX, tileY, wdtBigAlpha, "Tier2_StandardLK", transferTextures);
            if (surface is null || (transferTextures && surface.TextureNames.Count == 0)) return CachedDonorTile.ZeroTexture;

            float[,]? height257 = DonorClientIndex.LoadDonorHeight257(session, mapName, format ?? "StandardLK", tileX, tileY, DonorDihedralTransform.Identity);
            return new CachedDonorTile(surface, height257, IsZeroTexture: false);
        }
        catch (Exception ex)
        {
            logErr.WriteLine($"Warning: failed to load StandardLK donor surface {mapName}_{tileX}_{tileY}: {ex.Message}");
            return CachedDonorTile.Empty;
        }
    }

    private static TileSurfaceData NormalizeLkAdtToCanonicalSurface(LkAdtData adt, bool wdtBigAlpha, string sourceTag, bool transferTextures = true)
    {
        List<string> textureNames = transferTextures ? [.. adt.TextureNames] : [];
        TileChunkSurface?[] chunks = new TileChunkSurface?[ChunksPerTile];

        foreach (LkMcnkData chunk in adt.Chunks)
        {
            if ((uint)chunk.IndexX >= ChunksPerAxis || (uint)chunk.IndexY >= ChunksPerAxis) continue;

            int idx = (chunk.IndexY * ChunksPerAxis) + chunk.IndexX;
            (IReadOnlyList<LkMclyEntry> layers, byte[]? alphaData) = transferTextures
                ? NormalizeChunkLayersToBigAlpha(
                    chunk.Layers, chunk.AlphaMapData, textureNames.Count,
                    InferChunkBigAlpha(chunk, wdtBigAlpha), wdtBigAlpha || (chunk.Flags & McnkFlagDoNotFixAlpha) != 0, AdtMcalDecodeProfile.LichKingStrict)
                : ([], null);

            byte[]? shadowMap = NormalizeShadowMapTo512(chunk.ShadowMap);
            AdtLiquidChunk? liquid = chunk.LiquidData is { Layers.Count: > 0 } ? chunk.LiquidData : null;
            byte[]? mccv = ResolveChunkMccv(chunk.MccvColors, layers.Count > 0);
            byte[]? mclv = chunk.MclvLighting is { Length: >= MccvByteCount } ? CloneBytes(chunk.MclvLighting, MccvByteCount) : null;
            byte[]? mcse = chunk.McseData is { Length: > 0 } ? (byte[])chunk.McseData.Clone() : null;
            int flags = SanitizeMcnkFlags(chunk.Flags, shadowMap is not null, alphaData is not null, mccv is not null);

            chunks[idx] = new TileChunkSurface(
                layers, alphaData, shadowMap, liquid, chunk.AreaId, chunk.HoleMask, flags, mccv, mclv, mcse, layers.Count > 0);
        }

        return new TileSurfaceData(textureNames, chunks, adt.MfboFlightBounds, adt.MhdrFlags, sourceTag);
    }

    private static TileSurfaceData? LoadTier1FromPaths(
        string? rootPath, string? tex0Path, string mapName, int tileX, int tileY, bool guideWdtBigAlpha, TextWriter logErr,
        bool transferTextures = true)
    {
        byte[]? rootBytes = TryReadNonEmptyFile(rootPath, "Tier 1 root ADT", logErr);
        byte[]? tex0Bytes = TryReadNonEmptyFile(tex0Path, "Tier 1 _tex0 ADT", logErr);
        if (rootBytes is null && tex0Bytes is null) return null;

        string sourceTag = tex0Bytes is not null
            ? (rootBytes is not null ? "Tier1_GuideSplit" : "Tier1_GuideTex0Only")
            : "Tier1_GuideRoot";
        try
        {
            return BuildCanonicalTileSurface(rootBytes, tex0Bytes, mapName, tileX, tileY, guideWdtBigAlpha, sourceTag, transferTextures);
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or ArgumentException)
        {
            logErr.WriteLine($"Warning: failed to parse Tier 1 surface for {mapName}_{tileX}_{tileY}: {ex.Message}");
            return null;
        }
    }

    private static byte[]? TryReadNonEmptyFile(string? path, string label, TextWriter logErr)
    {
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path)) return null;
        try
        {
            return new FileInfo(path).Length > 0 ? File.ReadAllBytes(path) : null;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            logErr.WriteLine($"Warning: failed to read {label} '{Path.GetFileName(path)}': {ex.Message}");
            return null;
        }
    }

    private static (IReadOnlyList<LkMclyEntry> Layers, byte[]? AlphaMapData) RepackDecodedTextureChunkLayers(
        IReadOnlyList<AdtTextureChunkLayer> rawLayers, int textureCount)
    {
        if (rawLayers.Count == 0 || textureCount <= 0) return ([], null);

        List<(uint TexId, uint RawFlags, uint EffectId, byte[]? DecodedAlpha)> valid = new(MaxTextureLayersPerChunk);
        for (int i = 0; i < rawLayers.Count && valid.Count < MaxTextureLayersPerChunk; i++)
        {
            AdtTextureChunkLayer raw = rawLayers[i];
            if (raw.TextureId >= (uint)textureCount) continue;

            byte[]? decodedAlpha = null;
            if (valid.Count > 0)
            {
                decodedAlpha = raw.DecodedAlpha is { AlphaMap.Length: >= BigAlphaLayerBytes }
                    ? (raw.DecodedAlpha.AlphaMap.Length == BigAlphaLayerBytes ? raw.DecodedAlpha.AlphaMap : CloneBytes(raw.DecodedAlpha.AlphaMap, BigAlphaLayerBytes))
                    : new byte[BigAlphaLayerBytes];
            }

            valid.Add((raw.TextureId, raw.Flags, raw.EffectId, decodedAlpha));
        }

        return PackCanonicalBigAlphaLayers(valid);
    }

    private static (IReadOnlyList<LkMclyEntry> Layers, byte[]? AlphaMapData) PackCanonicalBigAlphaLayers(
        List<(uint TexId, uint RawFlags, uint EffectId, byte[]? DecodedAlpha)> valid)
    {
        if (valid.Count == 0) return ([], null);

        LkMclyEntry[] outLayers = new LkMclyEntry[valid.Count];
        byte[]? alphaBuffer = valid.Count > 1 ? new byte[(valid.Count - 1) * BigAlphaLayerBytes] : null;

        for (int l = 0; l < valid.Count; l++)
        {
            var entry = valid[l];
            if (l == 0)
            {
                outLayers[0] = new LkMclyEntry(entry.TexId, entry.RawFlags & ~(MclyUseAlphaFlag | MclyCompressedAlphaFlag), 0u, entry.EffectId);
            }
            else
            {
                int alphaOff = (l - 1) * BigAlphaLayerBytes;
                outLayers[l] = new LkMclyEntry(entry.TexId, (entry.RawFlags & ~MclyCompressedAlphaFlag) | MclyUseAlphaFlag, (uint)alphaOff, entry.EffectId);
                if (entry.DecodedAlpha is { Length: >= BigAlphaLayerBytes })
                    Buffer.BlockCopy(entry.DecodedAlpha, 0, alphaBuffer!, alphaOff, BigAlphaLayerBytes);
            }
        }

        return (outLayers, alphaBuffer);
    }

    private static (IReadOnlyList<LkMclyEntry> Layers, byte[]? AlphaMapData) RemapAndTransformChunkLayers(
        TileChunkSurface srcChunk,
        IReadOnlyList<string> donorTextures,
        List<string> targetTextures,
        Dictionary<string, uint> targetTexLookup,
        DonorDihedralTransform transform)
    {
        int layerCount = Math.Min(srcChunk.Layers.Count, MaxTextureLayersPerChunk);
        if (layerCount == 0) return ([], null);

        List<(uint TexId, uint RawFlags, uint EffectId, byte[]? DecodedAlpha)> valid = new(layerCount);
        for (int l = 0; l < layerCount; l++)
        {
            LkMclyEntry srcLayer = srcChunk.Layers[l];
            if (srcLayer.TextureId >= (uint)donorTextures.Count) continue;
            string texPath = donorTextures[(int)srcLayer.TextureId];
            if (string.IsNullOrWhiteSpace(texPath)) continue;

            uint targetTexId = GetOrAddTextureId(targetTextures, targetTexLookup, texPath);
            byte[]? transformedAlpha = null;
            if (valid.Count > 0)
            {
                int srcOff = unchecked((int)srcLayer.AlphaOffset);
                transformedAlpha = (srcChunk.AlphaMapData is not null && srcOff >= 0 && srcOff + BigAlphaLayerBytes <= srcChunk.AlphaMapData.Length)
                    ? TransformAlphaLayer64(srcChunk.AlphaMapData.AsSpan(srcOff, BigAlphaLayerBytes), transform)
                    : new byte[BigAlphaLayerBytes];
            }

            valid.Add((targetTexId, srcLayer.Flags, srcLayer.EffectId, transformedAlpha));
        }

        return PackCanonicalBigAlphaLayers(valid);
    }

    private static AdtLiquidLayer TransformLiquidLayer(AdtLiquidLayer layer, DonorDihedralTransform transform, float dz)
    {
        float defaultZ = float.IsFinite(layer.MinHeight) && float.IsFinite(layer.MaxHeight)
            ? 0.5f * (layer.MinHeight + layer.MaxHeight) : 0f;

        bool[,] srcExists = new bool[8, 8];
        int xOff = Math.Clamp(layer.XOffset, 0, 8), yOff = Math.Clamp(layer.YOffset, 0, 8);
        int width = Math.Clamp(layer.Width, 0, 8 - xOff), height = Math.Clamp(layer.Height, 0, 8 - yOff);

        for (int ly = 0; ly < height; ly++)
            for (int lx = 0; lx < width; lx++)
                if (layer.TileExists(lx, ly)) srcExists[yOff + ly, xOff + lx] = true;

        float[,] srcHeights = new float[9, 9];
        byte[,] srcDepths = new byte[9, 9];
        ushort[,,] srcUvs = new ushort[9, 9, 2];
        for (int y = 0; y < 9; y++)
            for (int x = 0; x < 9; x++)
                srcHeights[y, x] = defaultZ;

        int vertW = layer.Width + 1;
        for (int vy = 0; vy <= height; vy++)
            for (int vx = 0; vx <= width; vx++)
            {
                int srcIdx = (vy * vertW) + vx, gy = yOff + vy, gx = xOff + vx;
                if (layer.Heights is not null && srcIdx < layer.Heights.Length && float.IsFinite(layer.Heights[srcIdx]))
                    srcHeights[gy, gx] = layer.Heights[srcIdx];
                if (layer.Depths is not null && srcIdx < layer.Depths.Length)
                    srcDepths[gy, gx] = layer.Depths[srcIdx];
                if (layer.Uvs is not null && (srcIdx * 2) + 1 < layer.Uvs.Length)
                {
                    srcUvs[gy, gx, 0] = layer.Uvs[srcIdx * 2];
                    srcUvs[gy, gx, 1] = layer.Uvs[(srcIdx * 2) + 1];
                }
            }

        byte[] dstExistsBitmap = new byte[8];
        bool[,] dstExists = new bool[8, 8];
        for (int dy = 0; dy < 8; dy++)
            for (int dx = 0; dx < 8; dx++)
            {
                (int sx, int sy) = TransformDiscretePoint(dx, dy, transform, 7);
                if (!srcExists[sy, sx]) continue;
                dstExists[dy, dx] = true;
                int bit = (dy * 8) + dx;
                dstExistsBitmap[bit >> 3] |= (byte)(1 << (bit & 7));
            }

        bool hasHeights = layer.VertexFormat != AdtLiquidVertexFormat.DepthOnly;
        bool hasDepths = layer.VertexFormat is AdtLiquidVertexFormat.HeightDepth or AdtLiquidVertexFormat.DepthOnly or AdtLiquidVertexFormat.HeightUvDepth;
        bool hasUvs = layer.VertexFormat is AdtLiquidVertexFormat.HeightUv or AdtLiquidVertexFormat.HeightUvDepth;

        float[]? dstHeights = hasHeights ? new float[81] : null;
        byte[]? dstDepths = hasDepths ? new byte[81] : null;
        ushort[]? dstUvs = hasUvs ? new ushort[162] : null;

        for (int dy = 0; dy < 9; dy++)
            for (int dx = 0; dx < 9; dx++)
            {
                (int sx, int sy) = TransformDiscretePoint(dx, dy, transform, 8);
                int dstIdx = (dy * 9) + dx;
                if (dstHeights is not null) dstHeights[dstIdx] = srcHeights[sy, sx] + dz;
                if (dstDepths is not null) dstDepths[dstIdx] = srcDepths[sy, sx];
                if (dstUvs is not null) { dstUvs[dstIdx * 2] = srcUvs[sy, sx, 0]; dstUvs[(dstIdx * 2) + 1] = srcUvs[sy, sx, 1]; }
            }

        float minH = float.PositiveInfinity, maxH = float.NegativeInfinity;
        if (dstHeights is not null)
        {
            for (int cy = 0; cy < 8; cy++)
                for (int cx = 0; cx < 8; cx++)
                {
                    if (!dstExists[cy, cx]) continue;
                    for (int oy = 0; oy <= 1; oy++)
                        for (int ox = 0; ox <= 1; ox++)
                        {
                            float h = dstHeights[((cy + oy) * 9) + (cx + ox)];
                            if (h < minH) minH = h;
                            if (h > maxH) maxH = h;
                        }
                }
        }

        if (!float.IsFinite(minH) || !float.IsFinite(maxH))
        {
            minH = (float.IsFinite(layer.MinHeight) ? layer.MinHeight : 0f) + dz;
            maxH = (float.IsFinite(layer.MaxHeight) ? layer.MaxHeight : 0f) + dz;
        }

        return new AdtLiquidLayer(
            layer.LiquidTypeId, layer.BasicType, layer.VertexFormat, minH, maxH,
            xOffset: 0, yOffset: 0, width: 8, height: 8,
            existsBitmap: dstExistsBitmap, heights: dstHeights, depths: dstDepths, uvs: dstUvs);
    }

    private static ulong TransformMask64(ulong srcMask, DonorDihedralTransform transform)
    {
        if (srcMask == 0UL || transform == DonorDihedralTransform.Identity) return srcMask;
        ulong dstMask = 0UL;
        for (int y = 0; y < 8; y++)
            for (int x = 0; x < 8; x++)
            {
                (int sx, int sy) = TransformDiscretePoint(x, y, transform, 7);
                if (((srcMask >> ((sy * 8) + sx)) & 1UL) != 0UL) dstMask |= 1UL << ((y * 8) + x);
            }
        return dstMask;
    }

    private static float ComputeChunkCenterHeightDelta(
        float[,] targetFusedHeight257, int dstCx, int dstCy, float[,]? donorHeight257, int srcCx, int srcCy)
    {
        if (donorHeight257 is null) return 0f;
        int dx = (dstCx * 16) + 8, dy = (dstCy * 16) + 8, sx = (srcCx * 16) + 8, sy = (srcCy * 16) + 8;
        if ((uint)dy >= (uint)targetFusedHeight257.GetLength(0) || (uint)dx >= (uint)targetFusedHeight257.GetLength(1) ||
            (uint)sy >= (uint)donorHeight257.GetLength(0) || (uint)sx >= (uint)donorHeight257.GetLength(1))
            return 0f;

        float hFused = targetFusedHeight257[dy, dx], hDonor = donorHeight257[sy, sx];
        return float.IsFinite(hFused) && float.IsFinite(hDonor) ? hFused - hDonor : 0f;
    }

    /// <summary>
    /// Terrain-conformance gate for one Z-rebased donor liquid layer. Every corner of every existing
    /// liquid cell is checked against the local target fused <c>height257</c> (liquid vertex spacing is
    /// 2 dense grid steps); a layer is admitted only when all sampled surfaces are finite, ordered,
    /// and at most <see cref="DonorLiquidGroundToleranceYards"/> above local ground.
    /// </summary>
    private static bool IsLiquidLayerTerrainConforming(
        AdtLiquidLayer layer, float[,] targetFusedHeight257, int dstCx, int dstCy)
    {
        if (!float.IsFinite(layer.MinHeight) || !float.IsFinite(layer.MaxHeight) || layer.MinHeight > layer.MaxHeight)
            return false;

        int existingCells = 0;
        for (int cy = 0; cy < 8; cy++)
        {
            for (int cx = 0; cx < 8; cx++)
            {
                if (!layer.TileExists(cx, cy)) continue;
                existingCells++;
                for (int oy = 0; oy <= 1; oy++)
                {
                    for (int ox = 0; ox <= 1; ox++)
                    {
                        int gx = (dstCx * 16) + ((cx + ox) * 2);
                        int gy = (dstCy * 16) + ((cy + oy) * 2);
                        if ((uint)gy >= (uint)targetFusedHeight257.GetLength(0) ||
                            (uint)gx >= (uint)targetFusedHeight257.GetLength(1))
                            return false;

                        float ground = targetFusedHeight257[gy, gx];
                        float water = layer.Heights is { Length: >= 81 }
                            ? layer.Heights[((cy + oy) * 9) + (cx + ox)]
                            : layer.MaxHeight;
                        if (!float.IsFinite(ground) || !float.IsFinite(water)) return false;
                        if (water > ground + DonorLiquidGroundToleranceYards) return false;
                    }
                }
            }
        }
        return existingCells > 0;
    }

    /// <summary>Exact D4 pullback of a 145-vertex MCCV payload on the native half-step lattice.</summary>
    private static byte[] TransformMccv145(ReadOnlySpan<byte> src580, DonorDihedralTransform transform)
    {
        byte[] dst = new byte[MccvByteCount];
        if (transform == DonorDihedralTransform.Identity)
        {
            src580[..MccvByteCount].CopyTo(dst);
            return dst;
        }

        for (int i = 0; i < MccvVertexCount; i++)
        {
            TerrainVertexLattice.ResolveLocalHalfStepCoordinates(i, out int lx, out int ly);
            (int tx, int ty) = TransformDiscretePoint(lx, ly, transform, 16);
            int dstIdx = TerrainVertexLattice.ResolveSampleIndex(tx, ty);
            int srcOff = i * 4, dstOff = dstIdx * 4;
            dst[dstOff + 0] = src580[srcOff + 0];
            dst[dstOff + 1] = src580[srcOff + 1];
            dst[dstOff + 2] = src580[srcOff + 2];
            dst[dstOff + 3] = src580[srcOff + 3];
        }
        return dst;
    }

    /// <summary>
    /// Deterministic neutral MCCV fallback (BGRA <c>127,127,127,255</c>) for textured chunks with
    /// neither authentic nor donor vertex color. Neutral <c>127.5</c> avoids double-multiplying
    /// predicted minimap albedo over real texture layers while satisfying the textured-chunk invariant.
    /// </summary>
    private static byte[] CreateNeutralMccvFallback()
    {
        byte[] mccv = new byte[MccvByteCount];
        for (int i = 0; i < MccvVertexCount; i++)
        {
            int off = i * 4;
            mccv[off + 0] = NeutralMccvChannel;
            mccv[off + 1] = NeutralMccvChannel;
            mccv[off + 2] = NeutralMccvChannel;
            mccv[off + 3] = OpaqueMccvAlpha;
        }
        return mccv;
    }

    private static byte[]? ResolveChunkMccv(byte[]? authenticMccv, bool hasTextureData)
    {
        if (authenticMccv is { Length: >= MccvByteCount })
            return CloneBytes(authenticMccv, MccvByteCount);
        return hasTextureData ? CreateNeutralMccvFallback() : null;
    }

    /// <summary>
    /// Post-transfer per-chunk invariant: <c>HasTextureData</c> implies valid layer references,
    /// canonical Big-Alpha data for every overlay layer, and a 580-byte MCCV payload with its MCNK flag set.
    /// </summary>
    private static int CountTextureMccvDropouts(IReadOnlyList<string> textureNames, TileChunkSurface?[] chunks)
    {
        int dropouts = 0;
        for (int i = 0; i < chunks.Length; i++)
        {
            TileChunkSurface? c = chunks[i];
            if (c is null || !c.HasTextureData) continue;

            int layerCount = c.Layers.Count;
            bool layersValid = layerCount is > 0 and <= MaxTextureLayersPerChunk
                && c.Layers.All(l => l.TextureId < (uint)textureNames.Count);
            bool alphaValid = layerCount == 1
                ? c.AlphaMapData is null or { Length: >= BigAlphaLayerBytes }
                : c.AlphaMapData is { Length: >= BigAlphaLayerBytes }
                  && c.AlphaMapData.Length >= (layerCount - 1) * BigAlphaLayerBytes;
            bool mccvValid = c.AuthenticMccvColors is { Length: >= MccvByteCount }
                && (c.Flags & McnkFlagHasMccv) != 0;

            if (!layersValid || !alphaValid || !mccvValid) dropouts++;
        }
        return dropouts;
    }

    private static bool InferChunkBigAlpha(LkMcnkData chunk, bool wdtBigAlpha)
    {
        if (wdtBigAlpha) return true;
        if (chunk.AlphaMapData is not { Length: > 0 } || chunk.Layers.Count <= 1) return false;

        int alphaLen = chunk.AlphaMapData.Length, uncompressedOverlays = 0;
        for (int i = 1; i < chunk.Layers.Count; i++)
        {
            LkMclyEntry layer = chunk.Layers[i];
            if ((layer.Flags & MclyCompressedAlphaFlag) != 0) continue;
            uncompressedOverlays++;
            int offset = unchecked((int)layer.AlphaOffset);
            int nextOffset = i + 1 < chunk.Layers.Count ? unchecked((int)chunk.Layers[i + 1].AlphaOffset) : alphaLen;
            int span = nextOffset > offset ? nextOffset - offset : alphaLen - offset;
            if (span >= BigAlphaLayerBytes) return true;
        }
        return uncompressedOverlays > 0 && alphaLen >= uncompressedOverlays * BigAlphaLayerBytes;
    }

    private static byte[]? NormalizeShadowMapTo512(byte[]? rawShadow)
    {
        if (rawShadow is not { Length: > 0 }) return null;
        if (rawShadow.Length == ShadowMapPackedBytes) return (byte[])rawShadow.Clone();
        if (rawShadow.Length >= BigAlphaLayerBytes)
        {
            byte[] packed = new byte[ShadowMapPackedBytes];
            for (int y = 0; y < AlphaGridSize; y++)
            {
                int srcRow = y * AlphaGridSize, dstRow = y * 8;
                for (int x = 0; x < AlphaGridSize; x++)
                    if (rawShadow[srcRow + x] >= 128) packed[dstRow + (x >> 3)] |= (byte)(1 << (x & 7));
            }
            return packed;
        }
        byte[] padded = new byte[ShadowMapPackedBytes];
        Buffer.BlockCopy(rawShadow, 0, padded, 0, Math.Min(rawShadow.Length, ShadowMapPackedBytes));
        return padded;
    }

    private static int SanitizeMcnkFlags(int rawFlags, bool hasShadow, bool hasBigAlpha, bool hasAuthenticMccv)
    {
        int flags = hasShadow ? (rawFlags | McnkFlagHasMcsh) : (rawFlags & ~McnkFlagHasMcsh);
        if (hasBigAlpha) flags |= McnkFlagDoNotFixAlpha;
        if (hasAuthenticMccv) flags |= McnkFlagHasMccv;
        else flags &= ~McnkFlagHasMccv;
        return flags;
    }

    private static int[,,]? TryReadMfbo(byte[] adtBytes)
    {
        for (int pos = 0; pos + 8 <= adtBytes.Length;)
        {
            string tag = Encoding.ASCII.GetString(adtBytes, pos, 4);
            uint size = BinaryPrimitives.ReadUInt32LittleEndian(adtBytes.AsSpan(pos + 4, 4));
            int dataOffset = pos + 8;
            if (size > int.MaxValue || (long)dataOffset + size > adtBytes.Length) break;

            if ((tag == "OBFM" || tag == "MFBO") && size >= 36)
            {
                int[,,] mfbo = new int[2, 3, 3];
                for (int p = 0; p < 2; p++)
                    for (int r = 0; r < 3; r++)
                        for (int c = 0; c < 3; c++)
                            mfbo[p, r, c] = BinaryPrimitives.ReadInt16LittleEndian(adtBytes.AsSpan(dataOffset + ((((p * 3) + r) * 3 + c) * 2), 2));
                return mfbo;
            }

            long next = (long)dataOffset + size;
            if (next <= pos || next > adtBytes.Length) break;
            pos = (int)next;
        }
        return null;
    }

    private static bool TryReadDirectoryWdtBigAlpha(string guideDir, string mapName)
    {
        string expected = $"{mapName}.wdt";
        string exact = Path.Combine(guideDir, expected);
        string? resolved = File.Exists(exact)
            ? exact
            : Directory.EnumerateFiles(guideDir, "*.wdt", SearchOption.TopDirectoryOnly)
                .FirstOrDefault(p => string.Equals(Path.GetFileName(p), expected, StringComparison.OrdinalIgnoreCase));
        if (resolved is null) return false;
        try
        {
            byte[] bytes = File.ReadAllBytes(resolved);
            return bytes.Length >= 12 && (TileFactorExtractor.ReadWdtMphdFlags(bytes) & WdtMphdBigAlphaMask) != 0;
        }
        catch { return false; }
    }

    private static void IndexGuideSurfaceFiles(
        string guideDir, string mapName,
        Dictionary<(int TileX, int TileY), string> rootPaths,
        Dictionary<(int TileX, int TileY), string> tex0Paths)
    {
        string escaped = Regex.Escape(mapName);
        Regex rootPattern = new($"^{escaped}_(?<x>\\d{{1,2}})_(?<y>\\d{{1,2}})\\.adt$", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);
        Regex tex0Pattern = new($"^{escaped}_(?<x>\\d{{1,2}})_(?<y>\\d{{1,2}})_tex0\\.adt$", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);

        foreach (string path in Directory.EnumerateFiles(guideDir, "*.adt", SearchOption.TopDirectoryOnly).OrderBy(static p => p, StringComparer.OrdinalIgnoreCase))
        {
            string fileName = Path.GetFileName(path);
            Match mTex = tex0Pattern.Match(fileName);
            if (mTex.Success && TryParseCoordPair(mTex.Groups["x"].Value, mTex.Groups["y"].Value, out int tx, out int ty))
            {
                tex0Paths.TryAdd((tx, ty), path);
                continue;
            }
            Match mRoot = rootPattern.Match(fileName);
            if (mRoot.Success && TryParseCoordPair(mRoot.Groups["x"].Value, mRoot.Groups["y"].Value, out int rx, out int ry))
                rootPaths.TryAdd((rx, ry), path);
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
            if (string.Equals(name, unpadded, StringComparison.OrdinalIgnoreCase) || string.Equals(name, padded, StringComparison.OrdinalIgnoreCase))
                return path;
        }
        return null;
    }

    private static bool TryParseCoordPair(string xText, string yText, out int tx, out int ty)
    {
        tx = ty = 0;
        return int.TryParse(xText, NumberStyles.None, CultureInfo.InvariantCulture, out tx)
            && int.TryParse(yText, NumberStyles.None, CultureInfo.InvariantCulture, out ty)
            && tx is >= 0 and <= MaxTileCoord && ty is >= 0 and <= MaxTileCoord;
    }

    private static Dictionary<string, uint> BuildTextureLookup(IReadOnlyList<string> textures)
    {
        Dictionary<string, uint> map = new(textures.Count, StringComparer.OrdinalIgnoreCase);
        for (int i = 0; i < textures.Count; i++) map.TryAdd(NormalizeTexturePath(textures[i]), (uint)i);
        return map;
    }

    private static uint GetOrAddTextureId(List<string> textures, Dictionary<string, uint> lookup, string rawPath)
    {
        string normalized = NormalizeTexturePath(rawPath);
        if (lookup.TryGetValue(normalized, out uint existing)) return existing;
        uint id = (uint)textures.Count;
        textures.Add(normalized);
        lookup[normalized] = id;
        return id;
    }

    private static string NormalizeTexturePath(string path) => path.Trim().Replace('/', '\\');

    private static byte[] CloneBytes(byte[] src, int length)
    {
        byte[] copy = new byte[length];
        Buffer.BlockCopy(src, 0, copy, 0, Math.Min(src.Length, length));
        return copy;
    }

    private static bool HasAnyTexturedChunk(TileSurfaceData s) => s.Chunks.Any(static c => c?.HasTextureData == true);
    private static bool HasAnyLiquidChunk(TileSurfaceData s) => s.Chunks.Any(static c => c?.LiquidData is { Layers.Count: > 0 });
    private static bool AreAllChunksTextured(TileSurfaceData s) => s.Chunks.All(static c => c?.HasTextureData == true);

    private sealed record CachedDonorTile(TileSurfaceData? Surface, float[,]? Height257, bool IsZeroTexture)
    {
        public static CachedDonorTile Empty { get; } = new(null, null, IsZeroTexture: false);
        public static CachedDonorTile ZeroTexture { get; } = new(null, null, IsZeroTexture: true);
    }

    private sealed record Tier2SurfaceItem(
        int TargetTileX, int TargetTileY, int TargetChunkX, int TargetChunkY, int SizeChunks,
        string ClientRoot, string DonorMap, string DonorFormat, int DonorTileX, int DonorTileY,
        int DonorChunkX, int DonorChunkY, DonorDihedralTransform Transform, float CombinedScore,
        bool IsWholeTile, bool IsVerbatimCopy = false);
}
