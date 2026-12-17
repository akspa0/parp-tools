using System.Numerics;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Tool.Inspect;
using Xunit;

namespace WowViewer.Core.PM4.Tests;

/// <summary>
/// Synthetic coverage for the Spec 324 US3 MPRR-Z audit. These tests exercise the residual and
/// leaf-signal arithmetic only; they are not evidence of real-file semantics.
/// </summary>
public sealed class Pm4MprrZTests
{
    private const float MapOrigin = 17066.666f;

    private static Pm4MprlEntry ContactAt(float placementX, float placementY, float placementZ, ushort touchedMsur = 0)
    {
        // MprlToAdtPlacement: (MapOrigin - Z, MapOrigin - X, Y) -> placement.
        var position = new Vector3(MapOrigin - placementY, placementZ, MapOrigin - placementX);
        return new Pm4MprlEntry(0, -1, touchedMsur, 0x8000, position, -1, 0x3FFF);
    }

    private static Pm4MsurEntry Surface(float placementZ)
        => new(0x03, 3, 1, 0, new Vector3(0, 0, 1), 0f, 0, 0, BitConverter.SingleToUInt32Bits(placementZ));

    private static Pm4CompanionAdtTerrain FlatGround(float z)
        => Pm4CompanionAdtTerrain.FromSamplers((float _, float _, out float ground) =>
        {
            ground = z;
            return true;
        }, water: null);

    [Fact]
    public void MprlZResidualIsZeroWhenContactSitsOnGround()
    {
        var tile = new Pm4MprrZSupport.TileInput(
            "00_00", 0, 0, "development_00_00.pm4", "development_0_0.adt",
            [Pm4AuditTestFixtures.Leaf(0, 0x03, 0, 0, 31, 31)],
            [ContactAt(17000f, 17000f, 100f)],
            [Surface(100f)],
            FlatGround(100f));

        MprrZSummary summary = Pm4MprrZSupport.AnalyzeTiles([tile]);

        Assert.NotNull(summary.CorpusMprlZResidual);
        Assert.Equal(1, summary.CorpusMprlZResidual!.Count);
        Assert.Equal(0.0, summary.CorpusMprlZResidual.MedianAbs!.Value, 6);
        Assert.Equal(1, summary.CorpusMprlZResidual.WithinTolerance);

        Assert.NotNull(summary.CorpusPlacementZResidual);
        Assert.Equal(0.0, summary.CorpusPlacementZResidual!.MedianAbs!.Value, 6);

        Assert.NotNull(summary.CorpusMprlVsPlacementResidual);
        Assert.Equal(0.0, summary.CorpusMprlVsPlacementResidual!.MedianAbs!.Value, 6);
    }

    [Fact]
    public void MprlZResidualIsNonZeroWhenContactIsAboveGround()
    {
        var tile = new Pm4MprrZSupport.TileInput(
            "00_00", 0, 0, "development_00_00.pm4", "development_0_0.adt",
            [Pm4AuditTestFixtures.Leaf(0, 0x03, 0, 0, 31, 31)],
            [ContactAt(17000f, 17000f, 105f)],
            [Surface(105f)],
            FlatGround(100f));

        MprrZSummary summary = Pm4MprrZSupport.AnalyzeTiles([tile]);

        Assert.Equal(5.0, summary.CorpusMprlZResidual!.MedianAbs!.Value, 6);
        Assert.Equal(0, summary.CorpusMprlZResidual.WithinTolerance);
    }

    [Fact]
    public void LeafTypesAreCountedAndTestedForHeightSignal()
    {
        var blocks = new List<MprrBlock16>
        {
            Pm4AuditTestFixtures.Leaf(0, 0x19, 0, 0, 1, 1, liquidQuarterYards: 400),
            Pm4AuditTestFixtures.Leaf(1, 0x19, 2, 0, 3, 1, liquidQuarterYards: 400),
            Pm4AuditTestFixtures.Leaf(2, 0x03, 4, 0, 5, 1),
            Pm4AuditTestFixtures.Leaf(3, 0x03, 6, 0, 7, 1),
        };
        var tile = new Pm4MprrZSupport.TileInput(
            "00_00", 0, 0, "development_00_00.pm4", "development_0_0.adt",
            blocks, [], [], FlatGround(100f));

        MprrZSummary summary = Pm4MprrZSupport.AnalyzeTiles([tile]);

        MprrZReport report = Assert.Single(summary.Tiles);
        Assert.Equal(2, report.MprrLeafTypes["0x19"]);
        Assert.Equal(2, report.MprrLeafTypes["0x03"]);
        Assert.Contains(100f, report.LiquidHeights);
        Assert.Equal(2, report.LeafHeightSignal["0x19"].Count);
        Assert.Equal(100.0, report.LeafHeightSignal["0x19"].MeanTerrainZ!.Value, 6);
        Assert.Equal(0, report.LeafHeightSignal["0x20"].Count);
    }

    [Fact]
    public void MissingCompanionAdtIsReportedNoCompanionAdt()
    {
        var tile = new Pm4MprrZSupport.TileInput(
            "00_00", 0, 0, "development_00_00.pm4", null,
            [Pm4AuditTestFixtures.Leaf(0, 0x03, 0, 0, 31, 31)],
            [ContactAt(17000f, 17000f, 100f)],
            [Surface(100f)],
            null);

        MprrZSummary summary = Pm4MprrZSupport.AnalyzeTiles([tile]);

        MprrZReport report = Assert.Single(summary.Tiles);
        Assert.Equal("no-companion-adt", report.Disposition);
        Assert.Null(report.MprlZResidual);
        Assert.Equal(1, summary.TilesNoCompanionAdt);
    }

    [Fact]
    public void ModfPlacementsDrivePlacementZResidual()
    {
        static AdtObjectPlacement Placement(float x, float y, float z, bool worldModel)
            => new(x, y, z, worldModel);

        var tileA = new Pm4MprrZSupport.TileInput(
            "00_00", 0, 0, "development_00_00.pm4", "development_0_0.adt",
            [Pm4AuditTestFixtures.Leaf(0, 0x03, 0, 0, 31, 31)],
            [],
            [],
            FlatGround(100f),
            "development_0_0_obj0.adt",
            [
                Placement(17000f, 17000f, 103f, worldModel: true),
                Placement(17000f, 17000f, 500f, worldModel: false),
            ]);
        var tileB = new Pm4MprrZSupport.TileInput(
            "00_01", 0, 1, "development_00_01.pm4", "development_0_1.adt",
            [Pm4AuditTestFixtures.Leaf(0, 0x03, 0, 0, 31, 31)],
            [],
            [],
            FlatGround(200f),
            "development_0_1_obj0.adt",
            [Placement(17000f, 17000f, 200f, worldModel: true)]);

        MprrZSummary summary = Pm4MprrZSupport.AnalyzeTiles([tileA, tileB]);

        MprrZReport report = summary.Tiles[0];
        Assert.Equal("development_0_0_obj0.adt", report.Obj0File);
        Assert.Equal(1, report.ModfCount);
        Assert.NotNull(report.ModfPlacementZResidual);
        Assert.Equal(1, report.ModfPlacementZResidual!.Count);
        Assert.Equal(3.0, report.ModfPlacementZResidual.MedianAbs!.Value, 6);

        Assert.Equal(2, summary.TilesWithObj0Companion);
        Assert.Equal(2, summary.ModfPlacements);
        Assert.NotNull(summary.CorpusModfPlacementZResidual);
        Assert.Equal(2, summary.CorpusModfPlacementZResidual!.Count);
        Assert.Equal(1.5, summary.CorpusModfPlacementZResidual.MedianAbs!.Value, 6);
        Assert.NotNull(summary.ShuffledModfPlacementZResidual);
        Assert.NotNull(summary.WrongTileModfPlacementZResidual);
        Assert.Equal(2, summary.WrongTileModfPlacementZResidual!.Count);
    }
}
