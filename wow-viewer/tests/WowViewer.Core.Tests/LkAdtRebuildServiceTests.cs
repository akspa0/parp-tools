using System.Buffers.Binary;
using System.Text;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Core.Tests;

public sealed class LkAdtRebuildServiceTests
{
    [Fact]
    public void Rebuild_AssemblesFullPerMcnkSubchunkSet_AndRoundTrips()
    {
        // Base bytes: a BlankAdtFactory ADT is a valid LK ADT that the staged path can read.
        LkAdtData blank = BlankAdtFactory.CreateBlank("Synthetic", 0, 0, includeNeutralMccv: false);
        byte[] baseBytes = LkAdtWriter.Build(blank);

        // Tiny TX16 texture payload: one texture name, one chunk (chunk 0) with two layers and a
        // shadow map. The shadow is the reader's EXPANDED 64x64 texel form (4096 bytes) — the
        // rebuild packs it to the canonical 512-byte LK bitmask before writing (T046 contract).
        var expandedShadow = new byte[64 * 64];
        expandedShadow[0] = 255; // one shadowed texel so the packed bitmask is non-trivial
        byte[] texturePayload = BuildTx16(
            ["tileset\\terrain\\ground\\dirt.blp", "tileset\\terrain\\ground\\grass.blp"],
            (ChunkIndex: 0, Layers:
            [
                new TestLayer(TextureId: 0, Flags: 0, AlphaOffset: 0, EffectId: 0, Alpha: null),
                new TestLayer(TextureId: 1, Flags: 0x100, AlphaOffset: 0, EffectId: 0, Alpha: new byte[64 * 64])
            ],
             Shadow: expandedShadow));

        // Tiny OB18 objects payload: one doodad placed inside chunk 0, plus the name tables.
        byte[] objectsPayload = BuildOb18(
            modelNames: ["world\\doodad\\rock.mdx"],
            worldModelNames: [],
            mddf: BuildMddf(nameId: 0, uniqueId: 1,
                rawX: MapOrigin - 17010f,   // Y = MapOrigin - rawX lands inside chunk 0
                rawY: MapOrigin - 1f,       // X = MapOrigin - rawY
                rawZ: 0f));

        var warnings = new List<string>();
        var inputs = new LkRebuildTileInputs(
            "0_0",
            baseBytes,
            texturePayload,
            objectsPayload,
            new HashSet<string>([UnifiedFields.Mtex, UnifiedFields.Mcly, UnifiedFields.Mcal,
                UnifiedFields.Mcsh, UnifiedFields.Mddf, UnifiedFields.Modf, UnifiedFields.Mmdx,
                UnifiedFields.Mmid, UnifiedFields.Mwmo, UnifiedFields.Mwid], StringComparer.Ordinal));

        byte[] rebuilt = LkAdtRebuildService.Rebuild(inputs, warnings);

        Assert.True(rebuilt.Length > baseBytes.Length, "rebuilt ADT should be larger than the stripped base");
        Assert.Empty(warnings);

        // Round-trip: the produced bytes must parse back through LkAdtReader.
        LkAdtData parsed = LkAdtReader.Read(rebuilt, null, null, 0, 0);

        Assert.Equal(256, parsed.Chunks.Count);
        LkMcnkData chunk0 = parsed.Chunks[0];
        Assert.True(chunk0.Layers.Count >= 2, "chunk 0 should carry at least two MCLY layers");
        Assert.Equal(1u, chunk0.Layers[1].TextureId);
        Assert.NotNull(chunk0.AlphaMapData);
        Assert.True(chunk0.AlphaMapData!.Length > 0, "chunk 0 should carry MCAL alpha payload");
        Assert.NotNull(chunk0.ShadowMap);
        Assert.Equal(512, chunk0.ShadowMap!.Length); // canonical LK bitmask, never the 4096 expanded form
        Assert.NotEqual(0, chunk0.ShadowMap[0]); // the shadowed texel survived the pack
        Assert.True(chunk0.DoodadRefs.Count > 0, "chunk 0 should carry MCRF doodad refs");
        Assert.Equal(0, chunk0.DoodadRefs[0]);
        Assert.Single(parsed.ModelPlacements);
        Assert.Equal("world\\doodad\\rock.mdx", parsed.ModelNames[0]);

        // Structural fields preserved: HoleMask is never cleared; MCCV flag expectations hold.
        Assert.Equal(blank.Chunks[0].HoleMask, chunk0.HoleMask);
        // BlankAdtFactory chunk0 has no MCCV (no colors), so flag 0x40 stays off.
        Assert.Equal(0, chunk0.Flags & 0x40);
    }

    [Fact]
    public void Rebuild_WithoutAcceptedPayload_ReturnsBaseRoundTrippableAdt()
    {
        LkAdtData blank = BlankAdtFactory.CreateBlank("Synthetic", 0, 0);
        byte[] baseBytes = LkAdtWriter.Build(blank);
        var warnings = new List<string>();

        var inputs = new LkRebuildTileInputs(
            "0_0", baseBytes, null, null,
            new HashSet<string>([UnifiedFields.Mcvt, UnifiedFields.Mcnr], StringComparer.Ordinal));

        byte[] rebuilt = LkAdtRebuildService.Rebuild(inputs, warnings);

        LkAdtData parsed = LkAdtReader.Read(rebuilt, null, null, 0, 0);
        Assert.Equal(256, parsed.Chunks.Count);
        Assert.Equal(1, parsed.Chunks[0].Layers.Count);
    }

    [Fact]
    public void Rebuild_PreservesMccvPayloadByteIdentically()
    {
        // Epic 311 T047: MCCV must survive the LkAdtReader -> LkAdtWriter rebuild round-trip
        // byte-identically. The corpus carries exactly 580-byte MCCV payloads, which is what the
        // reader captures and the writer re-emits verbatim.
        LkAdtData blank = BlankAdtFactory.CreateBlank("Synthetic", 0, 0);
        var colors = new byte[580];
        for (int i = 0; i < colors.Length; i++)
            colors[i] = (byte)((i * 7) + 1);
        LkAdtData withMccv = WithChunks(blank, [.. blank.Chunks.Select((c, i) => i == 0 ? WithChunk(c, mccv: colors) : c)]);
        byte[] baseBytes = LkAdtWriter.Build(withMccv);

        var warnings = new List<string>();
        var inputs = new LkRebuildTileInputs(
            "0_0", baseBytes, null, null,
            new HashSet<string>([UnifiedFields.Mtex], StringComparer.Ordinal));
        byte[] rebuilt = LkAdtRebuildService.Rebuild(inputs, warnings);

        LkAdtData parsedBase = LkAdtReader.Read(baseBytes, null, null, 0, 0);
        LkAdtData parsedRebuilt = LkAdtReader.Read(rebuilt, null, null, 0, 0);
        Assert.NotNull(parsedBase.Chunks[0].MccvColors);
        Assert.NotNull(parsedRebuilt.Chunks[0].MccvColors);
        Assert.Equal(parsedBase.Chunks[0].MccvColors, parsedRebuilt.Chunks[0].MccvColors);
        // The 0x40 flag announces MCCV; losing it hides the subchunk from the client.
        Assert.Equal(0x40, parsedRebuilt.Chunks[0].Flags & 0x40);
    }

    [Fact]
    public void Rebuild_PreservesMh2oLiquidThroughRoundTrip()
    {
        // Epic 311 T047: MH2O must survive the rebuild round-trip. The reader attaches liquid via
        // AdtLiquidReader (FourCC-normalised, so the on-disk reversed byte order is found) and the
        // writer re-emits it from the parsed model.
        LkAdtData blank = BlankAdtFactory.CreateBlank("Synthetic", 0, 0);
        var layer = new AdtLiquidLayer(
            liquidTypeId: 2,
            basicType: AdtLiquidBasicType.Water,
            vertexFormat: AdtLiquidVertexFormat.HeightDepth,
            minHeight: 0f,
            maxHeight: 1f,
            xOffset: 0,
            yOffset: 0,
            width: 8,
            height: 8,
            existsBitmap: new byte[8],
            heights: new float[81],
            depths: new byte[81],
            uvs: null);
        LkAdtData withLiquid = WithChunks(blank, [.. blank.Chunks.Select((c, i) => i == 0 ? WithChunk(c, liquid: new AdtLiquidChunk(0, null, null, [layer])) : c)]);
        byte[] baseBytes = LkAdtWriter.Build(withLiquid);
        Assert.True(UnifiedMergeService.FindChunk(baseBytes, "MH2O") >= 0, "base should carry MH2O");

        var warnings = new List<string>();
        var inputs = new LkRebuildTileInputs(
            "0_0", baseBytes, null, null,
            new HashSet<string>([UnifiedFields.Mtex], StringComparer.Ordinal));
        byte[] rebuilt = LkAdtRebuildService.Rebuild(inputs, warnings);

        Assert.True(UnifiedMergeService.FindChunk(rebuilt, "MH2O") >= 0, "rebuild must not drop MH2O");
        LkAdtData parsed = LkAdtReader.Read(rebuilt, null, null, 0, 0);
        Assert.NotNull(parsed.Chunks[0].LiquidData);
        Assert.Single(parsed.Chunks[0].LiquidData!.Layers);
        Assert.Equal(2, parsed.Chunks[0].LiquidData!.Layers[0].LiquidTypeId);
    }

    private const float MapOrigin = 17066.666f;

    /// <summary>Copy of the ADT with replaced chunks (init-only properties).</summary>
    private static LkAdtData WithChunks(LkAdtData adt, IReadOnlyList<LkMcnkData> chunks)
        => new()
        {
            MapName = adt.MapName,
            TileX = adt.TileX,
            TileY = adt.TileY,
            TextureNames = adt.TextureNames,
            ModelNames = adt.ModelNames,
            WorldModelNames = adt.WorldModelNames,
            ModelPlacements = adt.ModelPlacements,
            WorldModelPlacements = adt.WorldModelPlacements,
            Chunks = chunks,
            MhdrFlags = adt.MhdrFlags,
            MfboFlightBounds = adt.MfboFlightBounds
        };

    /// <summary>Copy of one MCNK with optional MCCV/liquid overrides (init-only properties).</summary>
    private static LkMcnkData WithChunk(LkMcnkData c, byte[]? mccv = null, AdtLiquidChunk? liquid = null)
        => new()
        {
            IndexX = c.IndexX,
            IndexY = c.IndexY,
            Flags = c.Flags,
            AreaId = c.AreaId,
            NLayers = c.NLayers,
            HoleMask = c.HoleMask,
            BaseHeight = c.BaseHeight,
            Heights = c.Heights,
            Normals = c.Normals,
            ShadowMap = c.ShadowMap,
            AlphaMapData = c.AlphaMapData,
            AlphaMapSize = c.AlphaMapSize,
            Layers = c.Layers,
            DoodadRefs = c.DoodadRefs,
            WorldModelRefs = c.WorldModelRefs,
            LiquidData = liquid ?? c.LiquidData,
            MccvColors = mccv ?? c.MccvColors,
            MclvLighting = c.MclvLighting,
            McseData = c.McseData,
            PosX = c.PosX,
            PosY = c.PosY,
            PosZ = c.PosZ
        };

    private sealed record TestLayer(uint TextureId, uint Flags, uint AlphaOffset, uint EffectId, byte[]? Alpha);

    private static byte[] BuildTx16(IReadOnlyList<string> names, (int ChunkIndex, IReadOnlyList<TestLayer> Layers, byte[] Shadow) chunk)
    {
        using var ms = new MemoryStream();
        using var bw = new BinaryWriter(ms, Encoding.ASCII, leaveOpen: true);
        bw.Write(Encoding.ASCII.GetBytes("TX16"));
        bw.Write(names.Count);
        foreach (string name in names)
            WriteBlob(bw, Encoding.ASCII.GetBytes(name));
        bw.Write(1); // chunkCount
        bw.Write(chunk.ChunkIndex);
        bw.Write(chunk.Layers.Count);
        foreach (TestLayer layer in chunk.Layers)
        {
            bw.Write(layer.TextureId);
            bw.Write(layer.Flags);
            bw.Write(layer.AlphaOffset);
            bw.Write(layer.EffectId);
            WriteBlob(bw, layer.Alpha);
        }
        bw.Write(0); // AlphaPayloadBytes (raw byte count, informational)
        WriteBlob(bw, chunk.Shadow);
        return ms.ToArray();
    }

    private static byte[] BuildOb18(
        IReadOnlyList<string> modelNames, IReadOnlyList<string> worldModelNames, byte[] mddf)
    {
        using var ms = new MemoryStream();
        using var bw = new BinaryWriter(ms, Encoding.ASCII, leaveOpen: true);
        bw.Write(Encoding.ASCII.GetBytes("OB18"));
        WriteChunk(bw, "MMDX", BuildStringBlock(modelNames));
        WriteChunk(bw, "MMID", new byte[] { 0, 0, 0, 0 }); // single entry: offset 0
        WriteChunk(bw, "MWMO", BuildStringBlock(worldModelNames));
        WriteChunk(bw, "MWID", Array.Empty<byte>());
        WriteChunk(bw, "MDDF", mddf);
        WriteChunk(bw, "MODF", Array.Empty<byte>());
        return ms.ToArray();
    }

    private static byte[] BuildMddf(int nameId, int uniqueId, float rawX, float rawY, float rawZ)
    {
        byte[] data = new byte[36];
        BinaryPrimitives.WriteInt32LittleEndian(data.AsSpan(0, 4), nameId);
        BinaryPrimitives.WriteInt32LittleEndian(data.AsSpan(4, 4), uniqueId);
        BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(8, 4), rawX);
        BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(12, 4), rawZ);
        BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(16, 4), rawY);
        // remaining floats (rotation) and scale are zero
        return data;
    }

    private static byte[] BuildStringBlock(IReadOnlyList<string> names)
    {
        using var ms = new MemoryStream();
        foreach (string name in names)
        {
            byte[] bytes = Encoding.ASCII.GetBytes(name);
            ms.Write(bytes, 0, bytes.Length);
            ms.WriteByte(0);
        }
        return ms.ToArray();
    }

    private static void WriteChunk(BinaryWriter bw, string tag, byte[] payload)
    {
        bw.Write(Encoding.ASCII.GetBytes(tag));
        bw.Write(payload.Length);
        bw.Write(payload);
    }

    private static void WriteBlob(BinaryWriter bw, byte[]? bytes)
    {
        if (bytes is null)
        {
            bw.Write(0);
            return;
        }
        bw.Write(bytes.Length);
        bw.Write(bytes);
    }
}