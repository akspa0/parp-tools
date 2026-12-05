using System.Numerics;
using WowViewer.Core.Editor.Liquids;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

namespace WowViewer.Core.Editor.Tests.Liquids;

public sealed class WlEditServiceTests
{
    private const float Cell = 8.333333f;

    [Fact]
    public void WeldBlocks_SnapsSharedEdgeAndWritesReciprocalExpW1Slots()
    {
        WlFileDocument doc = CreateAdjacentPair();
        var service = new WlEditService();
        service.Load(doc);

        int welds = service.WeldBlocks(doc, [0, 1]);

        Assert.Equal(1, welds);
        Assert.Equal(new WlWeldLink(1, 0), doc.Blocks[0].WeldLinks[13]); // slot 13 = East
        Assert.Equal(new WlWeldLink(0, 0), doc.Blocks[1].WeldLinks[15]); // slot 15 = West
        Assert.Equal(2, service.GetWeldSeams(doc).Count); // one seam record per side of the weld
        Assert.True(service.CanUndo);
    }

    [Fact]
    public void SetBlockHeight_PropagatesAcrossWeldedSeamAndUndoRedoRestores()
    {
        WlFileDocument doc = CreateAdjacentPair();
        var service = new WlEditService();
        service.Load(doc);
        service.WeldBlocks(doc, [0, 1]);

        Assert.Equal(2, service.SetBlockHeight(doc, 0, 20f, propagateWelded: true));
        Assert.Equal(20f, doc.Blocks[0].Vertices.Average(static v => v.Z), 4);
        Assert.Equal(20f, doc.Blocks[1].Vertices.Average(static v => v.Z), 4);

        Assert.True(service.Undo());
        Assert.Equal(10f, doc.Blocks[0].Vertices.Average(static v => v.Z), 4);
        Assert.Equal(10f, doc.Blocks[1].Vertices.Average(static v => v.Z), 4);

        Assert.True(service.Redo());
        Assert.Equal(20f, doc.Blocks[1].Vertices.Average(static v => v.Z), 4);
    }

    [Fact]
    public void SetBlockHeight_WithoutPropagation_LeavesWeldedNeighbourUntouched()
    {
        WlFileDocument doc = CreateAdjacentPair();
        var service = new WlEditService();
        service.Load(doc);
        service.WeldBlocks(doc, [0, 1]);

        Assert.Equal(1, service.SetBlockHeight(doc, 0, 30f, propagateWelded: false));
        Assert.Equal(30f, doc.Blocks[0].Vertices.Average(static v => v.Z), 4);
        Assert.Equal(10f, doc.Blocks[1].Vertices.Average(static v => v.Z), 4);
    }

    [Fact]
    public void UnweldBlocks_ClearsReciprocalLinksAndBinaryRoundTrips()
    {
        WlFileDocument doc = CreateAdjacentPair();
        var service = new WlEditService();
        service.Load(doc);
        service.WeldBlocks(doc, [0, 1]);
        service.SetBlockHeight(doc, 0, 25f, propagateWelded: true);

        Assert.Equal(2, service.UnweldBlocks(doc, [0, 1], WlEdgeMask.East | WlEdgeMask.West));
        Assert.True(doc.Blocks[0].WeldLinks[13].IsUnwelded);
        Assert.True(doc.Blocks[1].WeldLinks[15].IsUnwelded);
        Assert.Empty(service.GetWeldSeams(doc));

        string path = Path.Combine(AppContext.BaseDirectory, "wl-edit-roundtrip.wlw");
        try
        {
            service.Save(path);
            WlFileDocument reloaded = WlFileReader.Read(path);
            Assert.Equal(2, reloaded.Blocks.Count);
            Assert.Equal(25f, reloaded.Blocks[1].Vertices.Average(static v => v.Z), 4);
            Assert.True(reloaded.Blocks[0].WeldLinks[13].IsUnwelded);
        }
        finally
        {
            if (File.Exists(path))
                File.Delete(path);
        }
    }

    private static WlFileDocument CreateAdjacentPair()
    {
        var doc = new WlFileDocument
        {
            Format = WlFileType.WLW,
            Magic = "*QIL"u8.ToArray(),
            Version = 1,
            RawLiquidType = 0,
            Unk06 = 1
        };

        doc.Blocks.Add(CreateBlock(offsetX: 0f));
        doc.Blocks.Add(CreateBlock(offsetX: 3 * Cell)); // B's west edge coincides with A's east edge
        return doc;
    }

    private static WlBlockRecord CreateBlock(float offsetX)
    {
        var block = new WlBlockRecord();
        for (int row = 0; row < 4; row++)
        {
            for (int column = 0; column < 4; column++)
            {
                // Raw WL* vertex order is lower-right to upper-left; the weld-slot probe indexes
                // the raw array as row-major with row 0 = south, so build it in that order.
                int index = (row * 4) + column;
                block.Vertices[index] = new Vector3(offsetX + (column * Cell), row * Cell, 10f);
            }
        }

        return block;
    }
}
