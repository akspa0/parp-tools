using System.Numerics;
using WowViewer.Core.IO.Liquids;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Core.Tests;

/// <summary>
/// Epic 311 T016–T019: focused, client-root-free checks on the deterministic candidate framing,
/// completeness scoring and era-aware liquid conversion reused by the four harvest lanes.
/// </summary>
public sealed class FieldHarvestLaneTests
{
    [Fact]
    public void FieldHarvestPayload_Build_IsDeterministicAndMagicPrefixed()
    {
        byte[] first = FieldHarvestPayload.Build("TX16", w => w.Write(42));
        byte[] second = FieldHarvestPayload.Build("TX16", w => w.Write(42));

        Assert.Equal(first, second);
        Assert.Equal("TX16", System.Text.Encoding.ASCII.GetString(first, 0, 4));
        Assert.Equal(FieldHarvestPayload.Sha256(first), FieldHarvestPayload.Sha256(second));
        Assert.Equal(64, FieldHarvestPayload.Sha256(first).Length);
    }

    [Fact]
    public void MccvHarvestLane_SerializeChunks_FramesOnlyPresentChunks()
    {
        var chunks = new Dictionary<int, byte[]>
        {
            [0] = new byte[MccvHarvestLane.BytesPerChunk],
            [255] = new byte[MccvHarvestLane.BytesPerChunk],
        };

        byte[] payload = MccvHarvestLane.SerializeChunks(chunks);

        // 4 magic + 32 presence bitmap + 2 * (4 index + 4 length + 580 payload)
        Assert.Equal(4 + 32 + (2 * (8 + MccvHarvestLane.BytesPerChunk)), payload.Length);
        Assert.Equal("MC17", System.Text.Encoding.ASCII.GetString(payload, 0, 4));
        Assert.Equal(FieldHarvestPayload.Sha256(payload), FieldHarvestPayload.Sha256(MccvHarvestLane.SerializeChunks(chunks)));
    }

    [Fact]
    public void TextureHarvestLane_Score_CountsNamesAndLayers()
    {
        var layer = new AdtTextureChunkLayer(0, 1, "a.blp", 0, 0, 0, null);
        var chunk = new AdtTextureChunk(0, 0, 0, false, 0, null, null, [layer]);
        var file = new AdtTextureFile("x.adt", MapFileKind.Adt, AdtMcalDecodeProfile.LichKingStrict,
            ["a.blp"], [chunk], null);

        Assert.Equal(0, TextureHarvestLane.Score(null));
        Assert.Equal(2, TextureHarvestLane.Score(file)); // one name + one layer
    }

    [Fact]
    public void ObjectHarvestLane_Score_CountsNamesAndPlacements()
    {
        var placement = new AdtModelPlacement(0, "a.m2", 1, Vector3.Zero, Vector3.Zero, 1f);
        var catalog = new AdtPlacementCatalog("x.adt", MapFileKind.Adt, ["a.m2"], [], [placement], []);

        Assert.Equal(0, ObjectHarvestLane.Score(null));
        Assert.Equal(2, ObjectHarvestLane.Score(catalog)); // one name + one placement
    }

    [Fact]
    public void LiquidHarvestLane_Serialize_EmptySignalIsDeterministic()
    {
        byte[] first = LiquidHarvestLane.Serialize(LiquidHarvestLane.LiquidSignal.Empty);
        byte[] second = LiquidHarvestLane.Serialize(LiquidHarvestLane.LiquidSignal.Empty);

        Assert.Equal(first, second);
        Assert.Equal("LQ19", System.Text.Encoding.ASCII.GetString(first, 0, 4));
        Assert.Equal(0, BitConverter.ToInt32(first, 4)); // era code: none
    }

    [Fact]
    public void LiquidConverter_MclqToMh2o_ConvertsRealTilesOnly()
    {
        var mclq = new MclqChunk();
        for (int i = 0; i < MclqChunk.TileCount; i++)
            mclq.Tiles[i] = MclqTile.Create(MclqLiquidType.DontRender, dontRender: true);
        mclq.Tiles[0] = MclqTile.Create(MclqLiquidType.River);

        Mh2oInstance? instance = LiquidConverter.MclqToMh2o(mclq, MclqLiquidType.River, 7);

        Assert.NotNull(instance);
        Assert.Equal(7, instance.ChunkIndex);
        Assert.Equal(1, instance.Width);
        Assert.Equal(1, instance.Height);
        Assert.True(instance.TileExists(0, 0));
    }
}
