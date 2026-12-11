using System.Buffers.Binary;
using System.Numerics;
using System.Text;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

namespace WowViewer.Core.IO.PM4Terrain;

/// <summary>
/// Inputs for a single LK ADT rebuild. The base is the staged ADT bytes AFTER all five byte-level
/// stages (i.e. post-MCCV), so reading it via <see cref="LkAdtReader"/> yields the preserved
/// structural fields, liquid, MCCV/MCLV, heights and normals. The texture/objects payloads are the
/// harvested TX16/OB18 frames. <see cref="AcceptedFields"/> is the set of <see cref="UnifiedFields"/>
/// names the tile accepted (decision=="accept").
/// </summary>
public sealed record LkRebuildTileInputs(
    string Tile,
    byte[] BaseAdtBytes,
    byte[]? TexturePayload,
    byte[]? ObjectsPayload,
    ISet<string> AcceptedFields);

/// <summary>
/// Epic 311 rebuild path. Constructs a complete <see cref="LkAdtData"/> whose every MCNK carries the
/// full standard sub-chunk set by reading the staged bytes, overlaying the deferred per-MCNK texture
/// (MCLY/MCAL/MCSH) and objects (MCRF) pieces, and serializing via the proven <see cref="LkAdtWriter"/>
/// (not a fork). Structural fields (flags, AreaId, HoleMask, NLayers, MCLV, MCSE, MFBO) are preserved
/// verbatim and HoleMask is never cleared. Returns the complete LK ADT bytes; never writes to disk.
/// </summary>
public static class LkAdtRebuildService
{
    private const float ChunkSize = 533.33333f / 16f;
    private const int MddfEntrySize = 36;
    private const int ModfEntrySize = 64;
    private const float MapOrigin = 17066.666f;

    private static readonly string[] TextureFields =
        [UnifiedFields.Mtex, UnifiedFields.Mcly, UnifiedFields.Mcal, UnifiedFields.Mcsh];

    private static readonly string[] ObjectsFields =
        [UnifiedFields.Mddf, UnifiedFields.Modf, UnifiedFields.Mmdx,
         UnifiedFields.Mmid, UnifiedFields.Mwmo, UnifiedFields.Mwid, UnifiedFields.ObjectAnchor];

    public static byte[] Rebuild(LkRebuildTileInputs inputs, List<string> warnings)
    {
        ArgumentNullException.ThrowIfNull(inputs);
        ArgumentNullException.ThrowIfNull(inputs.BaseAdtBytes);
        ArgumentNullException.ThrowIfNull(warnings);
        if (inputs.AcceptedFields is null)
            throw new ArgumentException("AcceptedFields must be provided.", nameof(inputs));

        (int tileX, int tileY) = ParseTile(inputs.Tile, warnings);

        // Read the staged ADT into a complete LkAdtData. tex0/obj0 are null: the staged bytes already
        // carry everything the byte-level stages produced (liquid, MCCV, MTEX, MDDF/MODF tables).
        LkAdtData baseAdt = LkAdtReader.Read(inputs.BaseAdtBytes, null, null, tileX, tileY);

        // LkAdtReader reads MFBO only via the direct "MFBO" tag, but ADT files store the FourCC
        // reversed ("OBFM"), so a staged file never yields MfboFlightBounds and the rebuild would
        // silently drop MFBO. Preserve it from the staged bytes directly so the writer re-emits it.
        // (Applied to the rebuilt LkAdtData below; LkAdtData is a class with init-only properties.)
        int[,,]? mfbo = ReadMfboFlightBounds(inputs.BaseAdtBytes);

        bool wantsTexture = inputs.AcceptedFields.Any(TextureFields.Contains);
        bool wantsObjects = inputs.AcceptedFields.Any(ObjectsFields.Contains);

        var chunkOverlays = new Dictionary<int, ChunkOverlay>();
        string[]? textureNames = null;
        string[]? modelNames = null;
        string[]? worldModelNames = null;
        IReadOnlyList<LkMddfEntry>? modelPlacements = null;
        IReadOnlyList<LkModfEntry>? worldModelPlacements = null;

        if (wantsTexture && inputs.TexturePayload is { Length: > 0 })
            ApplyTexturePayload(inputs.TexturePayload, chunkOverlays, ref textureNames, warnings);

        if (wantsObjects && inputs.ObjectsPayload is { Length: > 0 })
            ApplyObjectsPayload(
                inputs.ObjectsPayload, baseAdt, chunkOverlays, tileX, tileY,
                ref modelNames, ref worldModelNames, ref modelPlacements, ref worldModelPlacements, warnings);

        // Rebuild chunks: preserve structural fields, overlay only the accepted texture/objects pieces.
        var chunks = new List<LkMcnkData>(baseAdt.Chunks.Count);
        for (int i = 0; i < baseAdt.Chunks.Count; i++)
        {
            LkMcnkData c = baseAdt.Chunks[i];
            if (chunkOverlays.TryGetValue(i, out ChunkOverlay? overlay))
            {
                chunks.Add(new LkMcnkData
                {
                    IndexX = c.IndexX,
                    IndexY = c.IndexY,
                    Flags = c.Flags,
                    AreaId = c.AreaId,
                    NLayers = overlay.NLayers ?? c.NLayers,
                    HoleMask = c.HoleMask,
                    BaseHeight = c.BaseHeight,
                    Heights = c.Heights,
                    Normals = c.Normals,
                    ShadowMap = overlay.ShadowMap ?? c.ShadowMap,
                    AlphaMapData = overlay.AlphaMapData ?? c.AlphaMapData,
                    AlphaMapSize = overlay.AlphaMapData is { Length: > 0 } ? overlay.AlphaMapData.Length : c.AlphaMapSize,
                    Layers = overlay.Layers ?? c.Layers,
                    DoodadRefs = overlay.DoodadRefs ?? c.DoodadRefs,
                    WorldModelRefs = overlay.WorldModelRefs ?? c.WorldModelRefs,
                    LiquidData = c.LiquidData,
                    MccvColors = c.MccvColors,
                    MclvLighting = c.MclvLighting,
                    McseData = c.McseData,
                    PosX = c.PosX,
                    PosY = c.PosY,
                    PosZ = c.PosZ
                });
            }
            else
            {
                chunks.Add(c);
            }
        }

        LkAdtData rebuilt = new()
        {
            MapName = baseAdt.MapName,
            TileX = baseAdt.TileX,
            TileY = baseAdt.TileY,
            TextureNames = textureNames ?? baseAdt.TextureNames,
            ModelNames = modelNames ?? baseAdt.ModelNames,
            WorldModelNames = worldModelNames ?? baseAdt.WorldModelNames,
            ModelPlacements = modelPlacements ?? baseAdt.ModelPlacements,
            WorldModelPlacements = worldModelPlacements ?? baseAdt.WorldModelPlacements,
            Chunks = chunks,
            MhdrFlags = baseAdt.MhdrFlags,
            MfboFlightBounds = mfbo ?? baseAdt.MfboFlightBounds
        };

        return LkAdtWriter.Build(rebuilt);
    }

    private static void ApplyTexturePayload(
        byte[] payload, Dictionary<int, ChunkOverlay> overlays, ref string[]? textureNames, List<string> warnings)
    {
        try
        {
            using var ms = new MemoryStream(payload, writable: false);
            using var br = new BinaryReader(ms, Encoding.ASCII, leaveOpen: true);
            if (payload.Length < 4 || Encoding.ASCII.GetString(br.ReadBytes(4)) != "TX16")
            {
                warnings.Add("texture payload: unexpected magic (expected TX16); MCLY/MCAL/MCSH overlay skipped");
                return;
            }

            int nameCount = br.ReadInt32();
            if (nameCount < 0 || nameCount > 4096)
                throw new InvalidDataException($"implausible texture name count {nameCount}");
            var names = new List<string>(nameCount);
            for (int i = 0; i < nameCount; i++)
                names.Add(ReadBlobString(br));

            int chunkCount = br.ReadInt32();
            if (chunkCount < 0 || chunkCount > 4096)
                throw new InvalidDataException($"implausible chunk count {chunkCount}");

            for (int c = 0; c < chunkCount; c++)
            {
                int chunkIndex = br.ReadInt32();
                int layerCount = br.ReadInt32();
                if (layerCount < 0 || layerCount > 64)
                    throw new InvalidDataException($"implausible layer count {layerCount}");

                var layers = new List<LkMclyEntry>(layerCount);
                var alphaMaps = new List<byte>();
                for (int l = 0; l < layerCount; l++)
                {
                    uint textureId = br.ReadUInt32();
                    uint flags = br.ReadUInt32();
                    uint alphaOffset = br.ReadUInt32();
                    uint effectId = br.ReadUInt32();
                    byte[] alpha = ReadBlob(br);
                    if (alpha.Length > 0)
                        alphaMaps.AddRange(alpha);
                    layers.Add(new LkMclyEntry(textureId, flags, alphaOffset, effectId));
                }

                int _alphaPayloadBytes = br.ReadInt32();
                byte[] shadow = ReadBlob(br);

                if ((uint)chunkIndex >= 256u)
                    continue;

                // TX16 carries the reader's expanded 64x64 shadow texels (4096 bytes). LkAdtWriter
                // writes ShadowMap verbatim as the on-disk MCSH subchunk, which must be the canonical
                // 512-byte LK bitmask (64 rows x 8 bytes). Pack before handing it to the writer.
                byte[] lkShadow = McshShadowCodec.PackToLkBitmask(shadow);

                overlays[chunkIndex] = new ChunkOverlay(
                    NLayers: layerCount,
                    Layers: layers,
                    AlphaMapData: alphaMaps.Count > 0 ? alphaMaps.ToArray() : null,
                    ShadowMap: lkShadow.Length > 0 ? lkShadow : null,
                    DoodadRefs: null,
                    WorldModelRefs: null);
            }

            textureNames = names.ToArray();
        }
        catch (Exception ex) when (ex is EndOfStreamException or InvalidDataException or IOException)
        {
            warnings.Add($"texture payload: unreadable ({ex.GetType().Name}: {ex.Message}); MCLY/MCAL/MCSH overlay skipped");
        }
    }

    private static void ApplyObjectsPayload(
        byte[] payload, LkAdtData baseAdt, Dictionary<int, ChunkOverlay> overlays,
        int tileX, int tileY,
        ref string[]? modelNames, ref string[]? worldModelNames,
        ref IReadOnlyList<LkMddfEntry>? modelPlacements,
        ref IReadOnlyList<LkModfEntry>? worldModelPlacements,
        List<string> warnings)
    {
        try
        {
            using var ms = new MemoryStream(payload, writable: false);
            using var br = new BinaryReader(ms, Encoding.ASCII, leaveOpen: true);
            if (payload.Length < 4 || Encoding.ASCII.GetString(br.ReadBytes(4)) != "OB18")
            {
                warnings.Add("objects payload: unexpected magic (expected OB18); MCRF overlay skipped");
                return;
            }

            string[]? mmdx = null, mwmo = null;
            byte[]? mddf = null, modf = null;
            for (int i = 0; i < 6; i++)
            {
                string tag = Encoding.ASCII.GetString(br.ReadBytes(4));
                int length = br.ReadInt32();
                if (length < 0 || br.BaseStream.Position + length > br.BaseStream.Length)
                    throw new InvalidDataException($"invalid length for object chunk '{tag}'");
                byte[] chunkBytes = br.ReadBytes(length);
                switch (tag)
                {
                    case "MMDX" or "XDMM": mmdx = ReadStringBlock(chunkBytes); break;
                    case "MWMO" or "OMWM": mwmo = ReadStringBlock(chunkBytes); break;
                    case "MDDF" or "FDDM": mddf = chunkBytes; break;
                    case "MODF" or "FDOM": modf = chunkBytes; break;
                }
            }

            List<LkMddfEntry> mddfPlacements = ParseMddf(mddf);
            List<LkModfEntry> modfPlacements = ParseModf(modf);

            // WMO/MDDF uniqueIDs must be globally unique across the map: the viewer keys placements
            // by uniqueID, so a donor ID copied into several tiles makes all but one instance vanish.
            // Re-key deterministically from the tile coordinates + local index (high bits keep it out
            // of the original ID range). This preserves every placement's name/position/rotation.
            int idBase = ((tileX * 64) + tileY) * 4096;
            mddfPlacements = mddfPlacements.Select((p, i) => p with { UniqueId = idBase + i }).ToList();
            modfPlacements = modfPlacements.Select((p, i) => p with { UniqueId = idBase + 2048 + i }).ToList();

            modelNames = mmdx;
            worldModelNames = mwmo;
            modelPlacements = mddfPlacements;
            worldModelPlacements = modfPlacements;

            // Derive per-chunk MCRF refs from placement positions (BlankAdtFactory mddfByChunk/modfByChunk
            // logic). Ref indices are indices into the MDDF/MODF placement tables, matching the
            // LkAdtWriter MCRF payload layout (nDoodadRefs + nWorldModelRefs counts then both arrays).
            var mddfByChunk = AssignToChunks(baseAdt, mddfPlacements, static p => p.Position);
            var modfByChunk = AssignToChunks(baseAdt, modfPlacements, static p => p.Position);

            foreach (var kvp in mddfByChunk)
            {
                if (overlays.TryGetValue(kvp.Key, out ChunkOverlay? existing))
                    overlays[kvp.Key] = existing with { DoodadRefs = kvp.Value };
                else
                    overlays[kvp.Key] = new ChunkOverlay(null, null, null, null, kvp.Value, null);
            }
            foreach (var kvp in modfByChunk)
            {
                if (overlays.TryGetValue(kvp.Key, out ChunkOverlay? existing))
                    overlays[kvp.Key] = existing with { WorldModelRefs = kvp.Value };
                else
                    overlays[kvp.Key] = new ChunkOverlay(null, null, null, null, null, kvp.Value);
            }
        }
        catch (Exception ex) when (ex is EndOfStreamException or InvalidDataException or IOException)
        {
            warnings.Add($"objects payload: unreadable ({ex.GetType().Name}: {ex.Message}); MCRF overlay skipped");
        }
    }

    // ---------------------------------------------------------------- placement helpers

    private static Dictionary<int, List<int>> AssignToChunks<T>(
        LkAdtData adt, IReadOnlyList<T> placements, Func<T, Vector3> positionSelector)
    {
        var result = new Dictionary<int, List<int>>();
        for (int p = 0; p < placements.Count; p++)
        {
            int chunkIdx = FindChunkForPosition(adt, positionSelector(placements[p]));
            if (chunkIdx >= 0)
            {
                if (!result.TryGetValue(chunkIdx, out List<int>? list))
                    result[chunkIdx] = list = [];
                list.Add(p);
            }
        }
        return result;
    }

    private static int FindChunkForPosition(LkAdtData adt, Vector3 position)
    {
        // Use the base chunk's own world-space position. Real ADTs (including the mccvproof
        // reconstruction now used as base) carry valid PosX/PosY; the placement world coordinates
        // are in the same space. A tile-origin formula is wrong here because MDDF positions are
        // stored as MapOrigin - rawY / MapOrigin - rawX, not as tile-local offsets.
        for (int i = 0; i < adt.Chunks.Count; i++)
        {
            LkMcnkData c = adt.Chunks[i];
            float minX = c.PosX;
            float minY = c.PosY - ChunkSize;
            float maxX = c.PosX + ChunkSize;
            float maxY = c.PosY;
            if (position.X >= minX && position.X < maxX && position.Y >= minY && position.Y < maxY)
                return i;
        }
        return -1;
    }

    private static List<LkMddfEntry> ParseMddf(byte[]? payload)
    {
        var result = new List<LkMddfEntry>();
        if (payload is not { Length: >= MddfEntrySize })
            return result;
        int count = payload.Length / MddfEntrySize;
        for (int i = 0; i < count; i++)
        {
            int off = i * MddfEntrySize;
            int nameId = BinaryPrimitives.ReadInt32LittleEndian(payload.AsSpan(off, 4));
            int uniqueId = BinaryPrimitives.ReadInt32LittleEndian(payload.AsSpan(off + 4, 4));
            float rawX = ReadSingle(payload, off + 8);
            float rawZ = ReadSingle(payload, off + 12);
            float rawY = ReadSingle(payload, off + 16);
            float rotX = ReadSingle(payload, off + 20);
            float rotZ = ReadSingle(payload, off + 24);
            float rotY = ReadSingle(payload, off + 28);
            ushort scale = BinaryPrimitives.ReadUInt16LittleEndian(payload.AsSpan(off + 32, 2));
            result.Add(new LkMddfEntry(
                nameId, uniqueId,
                new Vector3(MapOrigin - rawY, MapOrigin - rawX, rawZ),
                new Vector3(rotX, rotY, rotZ),
                scale / 1024f));
        }
        return result;
    }

    private static List<LkModfEntry> ParseModf(byte[]? payload)
    {
        var result = new List<LkModfEntry>();
        if (payload is not { Length: >= ModfEntrySize })
            return result;
        int count = payload.Length / ModfEntrySize;
        for (int i = 0; i < count; i++)
        {
            int off = i * ModfEntrySize;
            int nameId = BinaryPrimitives.ReadInt32LittleEndian(payload.AsSpan(off, 4));
            int uniqueId = BinaryPrimitives.ReadInt32LittleEndian(payload.AsSpan(off + 4, 4));
            float rawX = ReadSingle(payload, off + 8);
            float rawZ = ReadSingle(payload, off + 12);
            float rawY = ReadSingle(payload, off + 16);
            float rotX = ReadSingle(payload, off + 20);
            float rotZ = ReadSingle(payload, off + 24);
            float rotY = ReadSingle(payload, off + 28);
            float bbMinX = ReadSingle(payload, off + 32);
            float bbMinZ = ReadSingle(payload, off + 36);
            float bbMinY = ReadSingle(payload, off + 40);
            float bbMaxX = ReadSingle(payload, off + 44);
            float bbMaxZ = ReadSingle(payload, off + 48);
            float bbMaxY = ReadSingle(payload, off + 52);
            ushort flags = BinaryPrimitives.ReadUInt16LittleEndian(payload.AsSpan(off + 56, 2));
            ushort doodadSet = BinaryPrimitives.ReadUInt16LittleEndian(payload.AsSpan(off + 58, 2));
            ushort nameSet = BinaryPrimitives.ReadUInt16LittleEndian(payload.AsSpan(off + 60, 2));
            ushort scale = BinaryPrimitives.ReadUInt16LittleEndian(payload.AsSpan(off + 62, 2));
            result.Add(new LkModfEntry(
                nameId, uniqueId,
                new Vector3(MapOrigin - rawY, MapOrigin - rawX, rawZ),
                new Vector3(rotX, rotY, rotZ),
                new Vector3(MapOrigin - bbMaxY, MapOrigin - bbMaxX, bbMinZ),
                new Vector3(MapOrigin - bbMinY, MapOrigin - bbMinX, bbMaxZ),
                flags, doodadSet, nameSet, scale / 1024f));
        }
        return result;
    }

    // ---------------------------------------------------------------- low-level readers

    /// <summary>
    /// Reads the MFBO flight-bounds payload from a top-level chunk walk, matching either the direct
    /// "MFBO" FourCC or the reversed file-stored "OBFM" form. Returns null when absent or malformed.
    /// </summary>
    private static int[,,]? ReadMfboFlightBounds(byte[] adt)
    {
        int position = 0;
        while (position + 8 <= adt.Length)
        {
            string tag = Encoding.ASCII.GetString(adt, position, 4);
            int size = BinaryPrimitives.ReadInt32LittleEndian(adt.AsSpan(position + 4, 4));
            if (size < 0 || position + 8 + size > adt.Length)
                break;
            bool isMfbo = tag is "MFBO" or "OBFM";
            if (isMfbo)
            {
                if (size < 36)
                    return null;
                var result = new int[2, 3, 3];
                int off = position + 8;
                for (int plane = 0; plane < 2; plane++)
                    for (int row = 0; row < 3; row++)
                        for (int col = 0; col < 3; col++)
                            result[plane, row, col] = BinaryPrimitives.ReadInt16LittleEndian(adt.AsSpan(off + (((plane * 3) + row) * 3 + col) * 2, 2));
                return result;
            }
            position += 8 + size;
        }
        return null;
    }

    private static (int X, int Y) ParseTile(string tile, List<string> warnings)
    {
        string[] parts = tile.Split('_');
        if (parts.Length == 2
            && int.TryParse(parts[0], out int tx)
            && int.TryParse(parts[1], out int ty)
            && (uint)tx < 64u && (uint)ty < 64u)
            return (tx, ty);
        warnings.Add($"tile '{tile}': could not parse coordinates; using 0,0");
        return (0, 0);
    }

    private static byte[] ReadBlob(BinaryReader br)
    {
        int length = br.ReadInt32();
        if (length < 0 || br.BaseStream.Position + length > br.BaseStream.Length)
            throw new InvalidDataException("invalid blob length");
        return br.ReadBytes(length);
    }

    private static string ReadBlobString(BinaryReader br)
        => Encoding.UTF8.GetString(ReadBlob(br));

    private static string[] ReadStringBlock(byte[] data)
    {
        var names = new List<string>();
        int start = 0;
        for (int i = 0; i < data.Length; i++)
        {
            if (data[i] == 0)
            {
                if (i > start)
                    names.Add(Encoding.UTF8.GetString(data, start, i - start));
                start = i + 1;
            }
        }
        if (start < data.Length)
            names.Add(Encoding.UTF8.GetString(data, start, data.Length - start));
        return names.ToArray();
    }

    private static float ReadSingle(byte[] data, int offset)
        => BinaryPrimitives.ReadSingleLittleEndian(data.AsSpan(offset, 4));

    private sealed record ChunkOverlay(
        int? NLayers,
        IReadOnlyList<LkMclyEntry>? Layers,
        byte[]? AlphaMapData,
        byte[]? ShadowMap,
        IReadOnlyList<int>? DoodadRefs,
        IReadOnlyList<int>? WorldModelRefs);
}