using System.Collections.Generic;
using System.Numerics;
using WoWViewer.Terrain.Pm4;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.PM4.Models;
using Xunit;

namespace WowViewer.Core.Tests;

public sealed class Pm4TerrainWeakSignalAmplifierTests
{
    [Fact]
    public void ResolveWindow_HandlesAllAnchorModesAndBandPlacements()
    {
        var stats = new Pm4TerrainHeightStats(
            MinZ: -12.5f,
            MaxZ: 48.0f,
            MedianZ: 10.0f,
            LiquidMinZ: -2.0f,
            LiquidMaxZ: 4.0f,
            LiquidMedianZ: 0.25f,
            MprlCount: 2,
            MprlMinZ: -11.0f,
            MprlMaxZ: 3.0f,
            IsDonorBacked: true);

        var settings = new Pm4TerrainWeakSignalSettings
        {
            AnchorMode = Pm4TerrainBandAnchorMode.TileMinZ,
            BandPlacement = Pm4TerrainBandPlacement.CenteredAroundAnchor,
            BandHalfWidth = Pm4TerrainWeakSignalSettings.PresetHalfWidth2778,
        };
        Pm4TerrainBandWindow wTileMin = Pm4TerrainWeakSignalAmplifier.ResolveWindow(settings, in stats);
        Assert.Equal(-12.5f, wTileMin.AnchorZ, 4);
        Assert.Equal(-12.5f - 2.778f, wTileMin.BandMinZ, 4);
        Assert.Equal(-12.5f + 2.778f, wTileMin.BandMaxZ, 4);

        settings.AnchorMode = Pm4TerrainBandAnchorMode.SeaLevelZero;
        settings.BandPlacement = Pm4TerrainBandPlacement.AboveAnchorFloor;
        settings.BandHalfWidth = Pm4TerrainWeakSignalSettings.PresetHalfWidth5400;
        Pm4TerrainBandWindow wSea = Pm4TerrainWeakSignalAmplifier.ResolveWindow(settings, in stats);
        Assert.Equal(0f, wSea.AnchorZ, 4);
        Assert.Equal(0f, wSea.BandMinZ, 4);
        Assert.Equal(5.4f, wSea.BandMaxZ, 4);

        settings.AnchorMode = Pm4TerrainBandAnchorMode.LiquidMedianZ;
        settings.BandPlacement = Pm4TerrainBandPlacement.CenteredAroundAnchor;
        settings.BandHalfWidth = Pm4TerrainWeakSignalSettings.PresetHalfWidth5333;
        Pm4TerrainBandWindow wLiq = Pm4TerrainWeakSignalAmplifier.ResolveWindow(settings, in stats);
        Assert.Equal(0.25f, wLiq.AnchorZ, 4);
        Assert.Equal(5.333333f, wLiq.BandMaxZ - wLiq.BandMinZ, 4);

        // Without liquid leaves, LiquidMedianZ falls back cleanly to stats.MinZ
        var noLiquidStats = stats with { LiquidMinZ = null, LiquidMaxZ = null, LiquidMedianZ = null };
        Pm4TerrainBandWindow wFallback = Pm4TerrainWeakSignalAmplifier.ResolveWindow(settings, in noLiquidStats);
        Assert.Equal(-12.5f, wFallback.AnchorZ, 4);

        settings.AnchorMode = Pm4TerrainBandAnchorMode.ManualZ;
        settings.ManualAnchorZ = -3.75f;
        Pm4TerrainBandWindow wManual = Pm4TerrainWeakSignalAmplifier.ResolveWindow(settings, in stats);
        Assert.Equal(-3.75f, wManual.AnchorZ, 4);
    }

    [Fact]
    public void TransformZ_DisabledAndBoundaryModesBehaveDeterministicallyAndPreserveContinuity()
    {
        var window = new Pm4TerrainBandWindow(AnchorZ: 0f, BandMinZ: -2.778f, BandMaxZ: 2.778f);
        var settings = new Pm4TerrainWeakSignalSettings
        {
            Enabled = false,
            Gain = 33.334f,
            BoundaryMode = Pm4TerrainBandBoundaryMode.ContinuousPiecewise,
        };

        Assert.Equal(1.25f, Pm4TerrainWeakSignalAmplifier.TransformZ(1.25f, settings, in window), 4);

        settings.Enabled = true;
        // ContinuousPiecewise: exact C0 continuity across both boundaries
        float atLowIn = Pm4TerrainWeakSignalAmplifier.TransformZ(-2.778f, settings, in window);
        float justBelow = Pm4TerrainWeakSignalAmplifier.TransformZ(-2.779f, settings, in window);
        float atHighIn = Pm4TerrainWeakSignalAmplifier.TransformZ(2.778f, settings, in window);
        float justAbove = Pm4TerrainWeakSignalAmplifier.TransformZ(2.779f, settings, in window);
        Assert.Equal(-2.778f * 33.334f, atLowIn, 3);
        Assert.Equal(atLowIn - 0.001f, justBelow, 3);
        Assert.Equal(2.778f * 33.334f, atHighIn, 3);
        Assert.Equal(atHighIn + 0.001f, justAbove, 3);
        Assert.Equal(1.0f * 33.334f, Pm4TerrainWeakSignalAmplifier.TransformZ(1.0f, settings, in window), 3);

        // IsolateBandOnly: scales inside, untouched outside
        settings.BoundaryMode = Pm4TerrainBandBoundaryMode.IsolateBandOnly;
        Assert.Equal(1.0f * 33.334f, Pm4TerrainWeakSignalAmplifier.TransformZ(1.0f, settings, in window), 3);
        Assert.Equal(15.0f, Pm4TerrainWeakSignalAmplifier.TransformZ(15.0f, settings, in window), 4);

        // WholeTile: scales everywhere around anchor
        settings.BoundaryMode = Pm4TerrainBandBoundaryMode.WholeTile;
        Assert.Equal(15.0f * 33.334f, Pm4TerrainWeakSignalAmplifier.TransformZ(15.0f, settings, in window), 2);
    }

    [Fact]
    public void ComputeHeightStatsAndMeasureBandCoverage_SummarizeTerrainLiquidAndMprl()
    {
        var vertices = new[]
        {
            new Vector3(0, 0, -2.5f),
            new Vector3(1, 0, 0.0f),
            new Vector3(2, 0, 2.5f),
            new Vector3(3, 0, 20.0f),
            new Vector3(4, 0, 40.0f),
        };
        var mprl = new[]
        {
            new Vector3(0, 0, -1.0f),
            new Vector3(1, 0, 1.5f),
            new Vector3(2, 0, 12.0f),
        };
        var blocks = new List<MprrBlock16>
        {
            new(0, 0, (ushort)((0x09 << 8) | 1), 0xFFFF, 0, 0, 0, 7, 7, MprrBlockKind.FlaggedVariant), // -0.25 yd (valid on bit 0x08)
            new(1, 1, (ushort)((0x19 << 8) | 1), 12, 0, 8, 0, 15, 7, MprrBlockKind.FlaggedVariant),   // 3.0 yd
            new(2, 2, (ushort)((0x03 << 8) | 1), 0xFFFF, 0, 16, 0, 23, 7, MprrBlockKind.Leaf),        // non-liquid
        };
        MprrTerrainGrid grid = MprrTerrainGrid.Build(blocks);

        Pm4TerrainHeightStats stats = Pm4TerrainWeakSignalAmplifier.ComputeHeightStats(vertices, grid, mprl, isDonorBacked: true);
        Assert.Equal(-2.5f, stats.MinZ, 4);
        Assert.Equal(40.0f, stats.MaxZ, 4);
        Assert.Equal(2.5f, stats.MedianZ, 4);
        Assert.Equal(-0.25f, stats.LiquidMinZ!.Value, 4);
        Assert.Equal(3.0f, stats.LiquidMaxZ!.Value, 4);
        Assert.Equal(3, stats.MprlCount);
        Assert.Equal(-1.0f, stats.MprlMinZ!.Value, 4);
        Assert.Equal(12.0f, stats.MprlMaxZ!.Value, 4);
        Assert.True(stats.IsDonorBacked);

        var settings = new Pm4TerrainWeakSignalSettings
        {
            AnchorMode = Pm4TerrainBandAnchorMode.SeaLevelZero,
            BandPlacement = Pm4TerrainBandPlacement.CenteredAroundAnchor,
            BandHalfWidth = Pm4TerrainWeakSignalSettings.PresetHalfWidth2778,
        };
        Pm4TerrainBandWindow window = Pm4TerrainWeakSignalAmplifier.ResolveWindow(settings, in stats);
        Pm4TerrainBandMetrics metrics = Pm4TerrainWeakSignalAmplifier.MeasureBandCoverage(vertices, mprl, in window);

        Assert.Equal(5, metrics.TotalVertices);
        Assert.Equal(3, metrics.InBandVertices);
        Assert.Equal(-2.5f, metrics.InBandMinZ, 4);
        Assert.Equal(2.5f, metrics.InBandMaxZ, 4);
        Assert.Equal(3, metrics.TotalMprl);
        Assert.Equal(2, metrics.InBandMprl);
    }
}
