using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.PM4.Models;
using WowViewer.Tool.Inspect;
using Xunit;

namespace WowViewer.Core.PM4.Tests;

/// <summary>
/// Synthetic coverage for the Spec 324 US7 MPRR terrain-signal audit. These tests exercise the
/// correlation, control and steep-disagreement arithmetic only; they are not evidence of real-file
/// semantics.
/// </summary>
public sealed class Pm4MprrTerrainSignalTests
{
    private const int GridSize = 512;

    private static MprrTerrainGrid QuadrantGrid(bool steepTopLeft)
    {
        var blocks = new List<MprrBlock16>
        {
            Pm4AuditTestFixtures.Leaf(0, steepTopLeft ? (byte)0x05 : (byte)0x03, 0, 0, 255, 255),
            Pm4AuditTestFixtures.Leaf(1, steepTopLeft ? (byte)0x03 : (byte)0x05, 256, 0, 511, 255),
            Pm4AuditTestFixtures.Leaf(2, 0x03, 0, 256, 255, 511),
            Pm4AuditTestFixtures.Leaf(3, 0x03, 256, 256, 511, 511),
        };
        return MprrTerrainGrid.Build(blocks);
    }

    private static Pm4AuditProbeCommon.AdtGrids AdtGrid(bool steepLeft, bool steepTop)
    {
        var grids = new Pm4AuditProbeCommon.AdtGrids();
        for (int gy = 0; gy < GridSize; gy++)
        {
            for (int gx = 0; gx < GridSize; gx++)
            {
                bool steep = (gx < 256) == steepLeft && (gy < 256) == steepTop;
                grids.NormalZ[(gy * GridSize) + gx] = steep ? 0.3f : 0.9f;
                grids.Height[(gy * GridSize) + gx] = 100f;
            }
        }
        return grids;
    }

    private static bool[] WdlSteep(bool topLeft, bool topRight)
    {
        var mask = new bool[GridSize * GridSize];
        for (int cy = 0; cy < GridSize; cy++)
        {
            for (int cx = 0; cx < GridSize; cx++)
            {
                bool steep = (topLeft && cx < 256 && cy < 256) || (topRight && cx >= 256 && cy < 256);
                mask[(cy * GridSize) + cx] = steep;
            }
        }
        return mask;
    }

    [Fact]
    public void AlignedSteepMasksCorrelateAboveControls()
    {
        // Tile A: MPRR steep top-left; ADT normal steep right-bottom (the 180-degree grid mapping).
        var tileA = new Pm4MprrTerrainSignalSupport.TileInput(
            "00_00", 0, 0, "development_00_00.pm4", "development_0_0.adt",
            QuadrantGrid(steepTopLeft: true), AdtGrid(steepLeft: false, steepTop: false),
            null, null, 0, 0, null);
        // Tile B: MPRR steep top-right; ADT normal steep left-bottom. Used as the wrong-tile control.
        var tileB = new Pm4MprrTerrainSignalSupport.TileInput(
            "00_01", 0, 1, "development_00_01.pm4", "development_0_1.adt",
            QuadrantGrid(steepTopLeft: false), AdtGrid(steepLeft: true, steepTop: false),
            null, null, 0, 0, null);

        MprrTerrainSignalSummary summary = Pm4MprrTerrainSignalSupport.AnalyzeTiles([tileA, tileB]);

        Assert.NotNull(summary.CorpusMcnrCorr.Corr);
        Assert.Equal(1.0, summary.CorpusMcnrCorr.Corr!.Value, 6);
        Assert.True(Math.Abs(summary.CorpusMcnrCorr.Shuffled!.Value) < 0.05);
        Assert.True(summary.CorpusMcnrCorr.WrongTile!.Value < 0.0);
        Assert.Equal("correlated", summary.Tiles[0].Disposition);
    }

    [Fact]
    public void SteepDisagreementCountsMprrHigherAndWdlHigher()
    {
        // MPRR steep top-left; WDL steep top-left + top-right. The top-right quadrant is WDL-only.
        var tile = new Pm4MprrTerrainSignalSupport.TileInput(
            "00_00", 0, 0, "development_00_00.pm4", "development_0_0.adt",
            QuadrantGrid(steepTopLeft: true), AdtGrid(steepLeft: false, steepTop: false),
            null, null, 0, 0, WdlSteep(topLeft: true, topRight: true));

        MprrTerrainSignalSummary summary = Pm4MprrTerrainSignalSupport.AnalyzeTiles([tile]);

        SteepDisagreement? d = summary.CorpusSteepDisagreement;
        Assert.NotNull(d);
        Assert.Equal(256 * 256, d!.Count);
        Assert.Equal(0, d.MprrHigher);
        Assert.Equal(256 * 256, d.WdlHigher);
        Assert.Equal(256 * 256, d.MprrSteepCells);
        Assert.Equal(2 * 256 * 256, d.WdlSteepCells);
        Assert.Equal(512 * 512, d.CoveredCells);
    }

    [Fact]
    public void MissingCompanionAdtIsReportedNoCompanionAdt()
    {
        var tile = new Pm4MprrTerrainSignalSupport.TileInput(
            "00_00", 0, 0, "development_00_00.pm4", null,
            QuadrantGrid(steepTopLeft: true), null,
            null, null, 0, 0, null);

        MprrTerrainSignalSummary summary = Pm4MprrTerrainSignalSupport.AnalyzeTiles([tile]);

        MprrTerrainSignalReport report = Assert.Single(summary.Tiles);
        Assert.Equal("no-companion-adt", report.Disposition);
        Assert.Equal(1, summary.TilesNoCompanionAdt);
        Assert.Null(summary.CorpusMcnrCorr.Corr);
    }
}
