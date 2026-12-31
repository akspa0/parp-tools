using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

namespace WowViewer.Core.IO.PM4Terrain;

/// <summary>
/// The three files of a Cataclysm-era split ADT family for one tile. Any member may be null when
/// that companion is absent; the root is the only required member for a conversion.
/// </summary>
public sealed record SplitFamilyPaths(
    string? RootPath,
    string? Tex0Path,
    string? Obj0Path,
    string Tile,
    int TileX,
    int TileY);

/// <summary>
/// Epic 311: converts a Cataclysm split ADT family (root + <c>_tex0</c> + <c>_obj0</c>) into a
/// complete monolithic LK v18 <see cref="LkAdtData"/>. The conversion runs BEFORE harvest so the
/// field lanes read a single LK ADT that decodes under <see cref="AdtMcalDecodeProfile.LichKingStrict"/>
/// instead of reading raw split files whose MCLY alpha offsets are stale for the concatenated MCAL.
///
/// <para>All readers are reused; no writer is forked. Terrain/height/normals/MCCV/MCLV/positions and
/// MFBO come from the proven <see cref="LkAdtReader.Read"/> split merge. Alpha is rebuilt from the
/// correctly decoded <see cref="AdtTextureReader"/> output using the LK convention proven in
/// <c>AlphaToLkConverter.BuildChunkData</c>: MCLY flag 0x100 for layers above 0, cumulative offsets
/// over the concatenated 4096-byte row-major big-alpha maps, layer 0 appends nothing. Objects come
/// from <see cref="AdtPlacementReader"/> and are assigned to chunks by position through
/// <see cref="BlankAdtFactory.WithPlacements"/>. MCNK flags, area ids, skyboxes and HoleMask are
/// never cleared.</para>
/// </summary>
public static class CataclysmSplitToLkConverter
{
    private const int ChunksPerTile = 16;
    private const int BigAlphaBytes = 64 * 64; // 4096
    private const uint UseAlphaMapFlag = 0x100u; // uncompressed big alpha; NOT 0x200 (RLE)

    /// <summary>Builds a complete LK ADT from a split family. The caller owns serialization.</summary>
    public static LkAdtData Convert(SplitFamilyPaths family)
    {
        ArgumentNullException.ThrowIfNull(family);
        if (string.IsNullOrWhiteSpace(family.RootPath) || !File.Exists(family.RootPath))
            throw new FileNotFoundException($"Split ADT root not found: '{family.RootPath}'.", family.RootPath);

        byte[] rootBytes = File.ReadAllBytes(family.RootPath);
        byte[]? tex0Bytes = ReadOptional(family.Tex0Path);
        byte[]? obj0Bytes = ReadOptional(family.Obj0Path);
        return Convert(rootBytes, tex0Bytes, obj0Bytes, family.TileX, family.TileY, family.RootPath);
    }

    /// <summary>
    /// Builds a complete LK ADT from in-memory split-ADT buffers (supporting archive/MPQ-backed
    /// Cataclysm 4.0.x donor tiles without touching disk).
    /// </summary>
    public static LkAdtData Convert(
        byte[] rootBytes,
        byte[]? tex0Bytes,
        byte[]? obj0Bytes,
        int tileX,
        int tileY,
        string? virtualStem = null)
    {
        ArgumentNullException.ThrowIfNull(rootBytes);
        if (rootBytes.Length == 0)
            throw new InvalidDataException("Split ADT root buffer cannot be empty.");

        string stem = string.IsNullOrWhiteSpace(virtualStem) ? $"tile_{tileX}_{tileY}" : virtualStem;

        // Terrain base via the proven split->LK merge. tex0Bytes is passed so MCCV carried only by
        // the texture companion is preserved; obj0Bytes is deliberately NOT passed here because
        // objects are rebuilt below through AdtPlacementReader (which resolves MMID/MWID XIDs).
        // A headerless _tex0 MCNK (Cata+/MoP split layout: sub-chunks start at offset 0, no 128-byte
        // header) cannot go through LkAdtReader's header-based MCNK read - garbage header fields
        // overflow offsets on real tiles (development_1_0). Its layers/alpha/shadow are rebuilt
        // from AdtTextureReader below anyway, so the merge is skipped for that layout.
        byte[]? tex0ForMerge = tex0Bytes is null || HasHeaderlessMcnk(tex0Bytes) ? null : tex0Bytes;
        LkAdtData baseAdt = LkAdtReader.Read(rootBytes, tex0ForMerge, null, tileX, tileY);

        // Objects from _obj0: name tables, placements and per-chunk MCRF refs by position.
        if (obj0Bytes is { Length: > 0 })
        {
            using MemoryStream objMs = new(obj0Bytes, writable: false);
            MapFileSummary objSummary = MapFileSummaryReader.Read(objMs, $"{stem}_obj0.adt");
            objMs.Position = 0;
            AdtPlacementCatalog catalog = AdtPlacementReader.Read(objMs, objSummary);
            baseAdt = BlankAdtFactory.WithPlacements(baseAdt, catalog);
        }

        // Alpha from the correctly decoded _tex0. This overrides the stale-offset MCLY/MCAL that
        // LkAdtReader merged from the raw tex0 bytes.
        if (tex0Bytes is { Length: > 0 })
        {
            using MemoryStream texMs = new(tex0Bytes, writable: false);
            MapFileSummary texSummary = MapFileSummaryReader.Read(texMs, $"{stem}_tex0.adt");
            texMs.Position = 0;
            AdtTextureFile textureFile = AdtTextureReader.Read(
                texMs, texSummary, AdtMcalDecodeProfile.Cataclysm400);
            baseAdt = ApplyAlphaOverlay(baseAdt, textureFile);
        }

        return baseAdt;
    }

    /// <summary>Converts a split family and writes the monolithic LK ADT via <see cref="LkAdtWriter.Build"/>.</summary>
    public static string ConvertToFile(SplitFamilyPaths family, string outputDir, string namePrefix = "")
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(outputDir);

        LkAdtData adt = Convert(family);
        byte[] bytes = LkAdtWriter.Build(adt);

        Directory.CreateDirectory(outputDir);
        string path = Path.Combine(outputDir, $"{namePrefix}{family.Tile}.adt");
        File.WriteAllBytes(path, bytes);
        return path;
    }

    /// <summary>
    /// Path-resolution shim used by the harvest source resolver. Given a root ADT path, finds its
    /// sibling <c>_tex0</c>/<c>_obj0</c> companions with <see cref="AdtTileFamilyResolver.Resolve"/>.
    /// When the family is split, converts it to a monolithic LK ADT under
    /// <c>output/tmp/split-to-lk-converted/</c> and returns that path; otherwise returns the input
    /// path unchanged. This keeps <c>FieldHarvestResolution</c>'s shape and the lane signatures intact.
    /// </summary>
    public static string? ResolveLkPath(string? rootPath, string? outputDir = null, string namePrefix = "")
    {
        if (string.IsNullOrWhiteSpace(rootPath) || !File.Exists(rootPath))
            return rootPath;

        AdtTileFamily family = AdtTileFamilyResolver.Resolve(rootPath);
        if (!family.HasTex0 && !family.HasObj0)
            return rootPath; // already monolithic (or no companions to merge)

        (int tileX, int tileY) = ParseTileCoordinates(family.RootPath);
        var paths = new SplitFamilyPaths(
            family.RootPath,
            family.HasTex0 ? family.Tex0Path : null,
            family.HasObj0 ? family.Obj0Path : null,
            $"{tileX}_{tileY}",
            tileX,
            tileY);

        return ConvertToFile(paths, outputDir ?? DefaultOutputDirectory(), namePrefix);
    }

    private static byte[]? ReadOptional(string? path)
        => !string.IsNullOrWhiteSpace(path) && File.Exists(path) ? File.ReadAllBytes(path) : null;

    /// <summary>
    /// True when any top-level MCNK payload in the buffer is a headerless sub-chunk stream (its
    /// first bytes are a sub-chunk FourCC such as MCLY/MCAL/MCSH instead of an MCNK header).
    /// </summary>
    private static bool HasHeaderlessMcnk(byte[] bytes)
    {
        int pos = 0;
        while (pos + 8 <= bytes.Length)
        {
            string tag = System.Text.Encoding.ASCII.GetString(bytes, pos, 4);
            int size = BitConverter.ToInt32(bytes, pos + 4);
            if (size < 0 || pos + 8 + size > bytes.Length)
                return false;
            if (tag is "MCNK" or "KNCM")
            {
                // Detection needs the first eight bytes only (FourCC + declared size).
                byte[] head = new byte[Math.Min(size, 8)];
                Buffer.BlockCopy(bytes, pos + 8, head, 0, head.Length);
                if (WowViewer.Core.IO.Lk.Mcnk.IsHeaderlessSubchunkStream(head))
                    return true;
            }
            pos += 8 + size;
        }
        return false;
    }

    /// <summary>
    /// Rebuilds each chunk's MCLY/MCAL/MCSH from the decoded Cataclysm texture file. Every chunk in
    /// the base ADT is rewritten: chunks with a decoded texture chunk get the corrected alpha, and
    /// chunks without one get their stale merged alpha cleared. Flags/AreaId/HoleMask/heights/
    /// normals/MCCV/MCLV/positions/object refs are copied through untouched.
    /// </summary>
    private static LkAdtData ApplyAlphaOverlay(LkAdtData adt, AdtTextureFile textureFile)
    {
        var overlayByChunk = new Dictionary<int, AlphaOverlay>(textureFile.Chunks.Count);
        foreach (AdtTextureChunk chunk in textureFile.Chunks)
        {
            int index = chunk.ChunkY * ChunksPerTile + chunk.ChunkX;
            if ((uint)index >= 256u)
                index = chunk.ChunkIndex; // fall back to the reader's ordinal for sparse files
            overlayByChunk[index] = BuildAlphaOverlay(chunk);
        }

        var patched = new LkMcnkData[adt.Chunks.Count];
        for (int i = 0; i < adt.Chunks.Count; i++)
        {
            LkMcnkData c = adt.Chunks[i];
            // A base chunk with no decoded texture companion keeps its existing alpha untouched.
            // This happens for sparse tex0 files or when the root already carries monolithic alpha.
            if (!overlayByChunk.TryGetValue(i, out AlphaOverlay? overlay))
            {
                patched[i] = c;
                continue;
            }

            patched[i] = new LkMcnkData
            {
                IndexX = c.IndexX,
                IndexY = c.IndexY,
                Flags = c.Flags,
                AreaId = c.AreaId,
                NLayers = overlay.Layers.Count,
                HoleMask = c.HoleMask, // NEVER clear HoleMask
                BaseHeight = c.BaseHeight,
                Heights = c.Heights,
                Normals = c.Normals,
                ShadowMap = overlay.ShadowMap ?? c.ShadowMap,
                AlphaMapData = overlay.AlphaMapData,
                AlphaMapSize = overlay.AlphaMapData?.Length ?? 0,
                Layers = overlay.Layers,
                DoodadRefs = c.DoodadRefs,
                WorldModelRefs = c.WorldModelRefs,
                LiquidData = c.LiquidData,
                MccvColors = c.MccvColors,
                MclvLighting = c.MclvLighting,
                McseData = c.McseData,
                PosX = c.PosX,
                PosY = c.PosY,
                PosZ = c.PosZ,
            };
        }

        return new LkAdtData
        {
            MapName = adt.MapName,
            TileX = adt.TileX,
            TileY = adt.TileY,
            TextureNames = textureFile.TextureNames,
            ModelNames = adt.ModelNames,
            WorldModelNames = adt.WorldModelNames,
            ModelPlacements = adt.ModelPlacements,
            WorldModelPlacements = adt.WorldModelPlacements,
            Chunks = patched,
            MhdrFlags = adt.MhdrFlags,
            MfboFlightBounds = adt.MfboFlightBounds,
        };
    }

    /// <summary>
    /// Mirrors AlphaToLkConverter.BuildChunkData: layer 0 has no alpha and flag 0; each layer above 0
    /// that carries a decoded map gets flag 0x100 and appends its 4096-byte row-major alpha map to
    /// the blob. The MCLY alphaOffset is the cumulative byte position BEFORE that layer's map is
    /// appended, so offsets are 0, 4096, 8192, ... for layers 1, 2, 3, ...
    /// </summary>
    private static AlphaOverlay BuildAlphaOverlay(AdtTextureChunk chunk)
    {
        var layers = new List<LkMclyEntry>(chunk.Layers.Count);
        byte[]? alphaBlob = null;
        int alphaOffset = 0;

        for (int l = 0; l < chunk.Layers.Count; l++)
        {
            AdtTextureChunkLayer layer = chunk.Layers[l];
            AdtMcalDecodedLayer? decoded = layer.DecodedAlpha;
            uint flags = l > 0 && decoded is not null ? UseAlphaMapFlag : 0u;

            layers.Add(new LkMclyEntry(layer.TextureId, flags, (uint)alphaOffset, layer.EffectId));

            if (l > 0 && decoded is not null)
            {
                byte[] map = decoded.AlphaMap;
                alphaBlob = alphaBlob is null
                    ? map
                    : [.. alphaBlob, .. map];
                alphaOffset += map.Length;
            }
        }

        // AdtTextureReader expands MCSH to 4096 texels; LkAdtWriter writes ShadowMap verbatim as the
        // on-disk MCSH subchunk, which must be the canonical 512-byte LK bitmask. Pack before writing.
        return new AlphaOverlay(layers, alphaBlob, McshShadowCodec.PackToLkBitmask(chunk.ShadowMap));
    }

    private static (int X, int Y) ParseTileCoordinates(string rootPath)
    {
        string stem = Path.GetFileNameWithoutExtension(rootPath);
        string[] parts = stem.Split('_');
        if (parts.Length >= 2
            && int.TryParse(parts[^2], out int x)
            && int.TryParse(parts[^1], out int y))
            return (x, y);
        return (0, 0);
    }

    private static string DefaultOutputDirectory()
    {
        string root = FindWowViewerRoot() ?? Directory.GetCurrentDirectory();
        return Path.Combine(root, "output", "tmp", "split-to-lk-converted");
    }

    private static string? FindWowViewerRoot()
    {
        foreach (DirectoryInfo start in new[]
                 {
                     new DirectoryInfo(AppContext.BaseDirectory),
                     new DirectoryInfo(Directory.GetCurrentDirectory()),
                 })
        {
            for (DirectoryInfo? dir = start; dir is not null; dir = dir.Parent)
            {
                if (File.Exists(Path.Combine(dir.FullName, "WowViewer.slnx")))
                    return dir.FullName;
            }
        }
        return null;
    }

    private sealed record AlphaOverlay(
        IReadOnlyList<LkMclyEntry> Layers,
        byte[]? AlphaMapData,
        byte[]? ShadowMap);
}
