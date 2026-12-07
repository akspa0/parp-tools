using System.Numerics;
using System.Text.Json;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using Xunit;

namespace WowViewer.Core.PM4.Tests;

/// <summary>
/// Synthetic coverage for the Spec 279 Q20 MSUR-floor-vertices-as-terrain-height-source probe.
/// These tests exercise the two-source arithmetic, the MPRR structural arm and the control wiring
/// only; they are not evidence of real-file semantics (see the phase-2w receipt).
/// </summary>
public sealed class Pm4MsurTerrainHeightSourceProbeTests
{
    private const float MapOrigin = 17066.666f;

    [Fact]
    public void MsurFloorVerticesExplainWhenGroundTracksVertexZ()
    {
        // Ground rises 1 yd per yard of X; the three floor vertices sit on that ramp.
        bool Ground(float x, float y, out float z)
        {
            z = 100f + (x - 17050f);
            return true;
        }

        Pm4CompanionAdtTerrain terrain = Pm4CompanionAdtTerrain.FromSamplers(Ground, water: null);
        Pm4TerrainHeightSourceReport report = AnalyzeSingle(terrain, [100f, 101f, 102f]);

        Pm4TerrainHeightSourceStats msur = Source(report, "msur-floor-vertices");
        Assert.Equal(3, msur.TotalSamples);
        Assert.Equal(3, msur.Denominator);
        Assert.Equal(3, msur.WithinTolerance);
        Assert.Equal(1.0, msur.Coverage!.Value, 6);
        Assert.Equal(0.0, msur.MedianAbsResidual!.Value, 6);
        Assert.Equal("supports-msur-floor-vertices-as-terrain-height", msur.Verdict);

        Pm4TerrainHeightSourceStats mprl = Source(report, "mprl-contacts");
        Assert.Equal(0, mprl.Denominator);
        Assert.Contains("inconclusive", mprl.Verdict, StringComparison.Ordinal);
        Assert.Equal("inconclusive", report.BetterSource);
    }

    [Fact]
    public void MprlContactsExplainWhenGroundTracksContactZ()
    {
        bool Ground(float x, float y, out float z)
        {
            z = 100f + (x - 17050f);
            return true;
        }

        Pm4CompanionAdtTerrain terrain = Pm4CompanionAdtTerrain.FromSamplers(Ground, water: null);
        Pm4TerrainHeightSourceReport report = AnalyzeSingle(
            terrain, msurZs: [200f, 200f, 200f], mprlZs: [100f, 101f, 102f]);

        Pm4TerrainHeightSourceStats mprl = Source(report, "mprl-contacts");
        Assert.Equal(3, mprl.Denominator);
        Assert.Equal(3, mprl.WithinTolerance);
        Assert.Equal(0.0, mprl.MedianAbsResidual!.Value, 6);
        Assert.Equal("supports-mprl-contacts-as-terrain-height", mprl.Verdict);
        Assert.Equal("MPRL contacts", report.BetterSource);
    }

    [Fact]
    public void MsurIsBetterThanMprlWhenMsurTracksGround()
    {
        bool Ground(float x, float y, out float z)
        {
            z = 100f + (x - 17050f);
            return true;
        }

        Pm4CompanionAdtTerrain terrain = Pm4CompanionAdtTerrain.FromSamplers(Ground, water: null);
        Pm4TerrainHeightSourceReport report = AnalyzeSingle(
            terrain, msurZs: [100f, 101f, 102f], mprlZs: [200f, 200f, 200f]);

        Assert.Equal("MSUR floor vertices", report.BetterSource);
        Assert.Contains("MSUR median", report.BetterSourceDetail, StringComparison.Ordinal);
        Assert.Contains("den 3/3 vs 3/3", report.BetterSourceDetail, StringComparison.Ordinal);
    }

    [Fact]
    public void ShuffledVertexControlSeparatesFromTruePairing()
    {
        // Eight vertices on a 1-yd-per-yard ramp; the shuffle breaks the XY->Z pairing.
        var zs = new float[8];
        for (int i = 0; i < zs.Length; i++)
            zs[i] = 100f + i;

        bool Ground(float x, float y, out float z)
        {
            z = 100f + (x - 17050f);
            return true;
        }

        Pm4CompanionAdtTerrain terrain = Pm4CompanionAdtTerrain.FromSamplers(Ground, water: null);
        Pm4TerrainHeightSourceReport report = AnalyzeSingle(terrain, zs);

        Pm4TerrainHeightSourceStats msur = Source(report, "msur-floor-vertices");
        Assert.Equal(8, msur.Denominator);
        Assert.Equal(0.0, msur.MedianAbsResidual!.Value, 6);

        Pm4TerrainHeightSourceControl shuffled = Control(report, "control-shuffled-vertex-msur");
        Assert.Equal("shuffled MSUR vertex Z (seed 20261206)", shuffled.Role);
        Assert.True(shuffled.MedianAbsResidual > msur.MedianAbsResidual, shuffled.Criterion);
        Assert.True(shuffled.Passed);
    }

    [Fact]
    public void WrongTileControlSeparatesFromOwnTile()
    {
        bool OwnGround(float x, float y, out float z)
        {
            z = 100f + (x - 17050f);
            return true;
        }

        bool WrongGround(float x, float y, out float z)
        {
            z = 200f + (x - 17050f);
            return true;
        }

        var terrains = new Dictionary<(int TileX, int TileY), Pm4CompanionAdtTerrain>
        {
            [(0, 0)] = Pm4CompanionAdtTerrain.FromSamplers(OwnGround, water: null),
            [(1, 0)] = Pm4CompanionAdtTerrain.FromSamplers(WrongGround, water: null),
        };

        Pm4TerrainHeightSourceReport report = AnalyzeSingle(terrains, [100f, 101f, 102f]);

        Pm4TerrainHeightSourceStats msur = Source(report, "msur-floor-vertices");
        Assert.Equal(0.0, msur.MedianAbsResidual!.Value, 6);

        Pm4TerrainHeightSourceControl wrongTile = Control(report, "control-wrong-tile-msur");
        Assert.Equal("wrong-tile companion ADT (MSUR)", wrongTile.Role);
        Assert.True(wrongTile.MedianAbsResidual > msur.MedianAbsResidual, wrongTile.Criterion);
        Assert.True(wrongTile.Passed);
    }

    [Fact]
    public void MissingCompanionIsInconclusiveAndDoesNotCrash()
    {
        Pm4TerrainHeightSourceReport report = AnalyzeSingle(
            new Dictionary<(int TileX, int TileY), Pm4CompanionAdtTerrain>(), [100f, 101f, 102f]);

        Assert.Equal(0, Source(report, "msur-floor-vertices").Denominator);
        Assert.Equal(0, Source(report, "mprl-contacts").Denominator);
        Assert.Equal(0.0, Source(report, "msur-floor-vertices").Coverage!.Value, 6);
        Assert.Equal("inconclusive", report.BetterSource);
        Assert.Equal(3, report.FloorVertices);

        Pm4TerrainHeightSourceControl missing = Control(report, "control-missing-companion");
        Assert.Equal(0, missing.Denominator);
        Assert.True(missing.Passed);
    }

    [Fact]
    public void MprrIsReportedAsStructurallyNotApplicable()
    {
        bool Ground(float x, float y, out float z)
        {
            z = 100f;
            return true;
        }

        Pm4CompanionAdtTerrain terrain = Pm4CompanionAdtTerrain.FromSamplers(Ground, water: null);
        Pm4TerrainHeightSourceReport report = AnalyzeSingle(terrain, [100f, 100f, 100f]);

        Pm4TerrainHeightSourceStats mprr = Source(report, "mprr-quadtree");
        Assert.Equal(0, mprr.Denominator);
        Assert.Null(mprr.MedianAbsResidual);
        Assert.Equal("not-applicable (no terrain Z)", mprr.Verdict);
    }

    [Fact]
    public void NonFloorClassIsExcludedFromTheFloorPopulation()
    {
        bool Ground(float x, float y, out float z)
        {
            z = 100f;
            return true;
        }

        Pm4CompanionAdtTerrain terrain = Pm4CompanionAdtTerrain.FromSamplers(Ground, water: null);
        Pm4TerrainHeightSourceReport report = AnalyzeSingle(terrain, [100f, 100f, 100f], groupKey: 0x10);

        Assert.Equal(0, report.FloorSurfaces);
        Assert.Equal(0, report.FloorVertices);
        Assert.Equal(0, Source(report, "msur-floor-vertices").Denominator);
    }

    [Fact]
    public void ReportIsDeterministicAndCarriesNoTimestamp()
    {
        bool Ground(float x, float y, out float z)
        {
            z = 100f + (x - 17050f);
            return true;
        }

        Pm4CompanionAdtTerrain terrain = Pm4CompanionAdtTerrain.FromSamplers(Ground, water: null);
        Pm4TerrainHeightSourceReport first = AnalyzeSingle(terrain, [100f, 101f, 102f]);
        Pm4TerrainHeightSourceReport second = AnalyzeSingle(terrain, [100f, 101f, 102f]);

        Assert.Equal(JsonSerializer.Serialize(first), JsonSerializer.Serialize(second));
        Assert.DoesNotContain("generatedAt", first.Notes, StringComparer.OrdinalIgnoreCase);
        Assert.Contains(Pm4MsurTerrainHeightSourceProbe.ShuffleSeed.ToString(), first.Notes[1], StringComparison.Ordinal);
    }

    // ---------- helpers ----------

    private static Pm4TerrainHeightSourceReport AnalyzeSingle(
        Pm4CompanionAdtTerrain terrain, float[] msurZs, float[]? mprlZs = null, byte groupKey = 3)
        => AnalyzeSingle(
            new Dictionary<(int TileX, int TileY), Pm4CompanionAdtTerrain> { [(0, 0)] = terrain },
            msurZs, mprlZs, groupKey);

    private static Pm4TerrainHeightSourceReport AnalyzeSingle(
        IReadOnlyDictionary<(int TileX, int TileY), Pm4CompanionAdtTerrain> terrains,
        float[] msurZs, float[]? mprlZs = null, byte groupKey = 3)
    {
        var msvt = new List<Vector3>(msurZs.Length);
        var msvi = new List<uint>(msurZs.Length);
        for (int i = 0; i < msurZs.Length; i++)
        {
            // placement.X = MapOrigin - MSVT.X, so MSVT.X = MapOrigin - (17050 + i).
            msvt.Add(new Vector3(MapOrigin - (17050f + i), MapOrigin - 17050f, msurZs[i]));
            msvi.Add((uint)i);
        }

        var surface = new Pm4MsurEntry(
            GroupKey: groupKey, IndexCount: (byte)msurZs.Length, AttributeMask: 0, Padding: 0,
            Normal: Vector3.UnitZ, Height: 0f,
            MsviFirstIndex: 0, _0x18: 0, PackedParams: 0);

        var mprl = new List<Pm4MprlEntry>();
        if (mprlZs is not null)
        {
            for (int i = 0; i < mprlZs.Length; i++)
            {
                // placement = (MapOrigin - pos.Z, MapOrigin - pos.X, pos.Y).
                mprl.Add(new Pm4MprlEntry(
                    TileId: 0, Unk02: -1, TouchedMsurIndex: 0, Unk06: 0x8000,
                    Position: new Vector3(MapOrigin - 17050f, mprlZs[i], MapOrigin - (17050f + i)),
                    PolygonEdgeIndex: -1, InteriorMarker: 0x3FFF));
            }
        }

        var input = new Pm4TerrainHeightSourceInput(
            "development_0_0.pm4", 0, 0, [surface], msvt, msvi, mprl);
        return Pm4MsurTerrainHeightSourceProbe.Analyze([input], terrains);
    }

    private static Pm4TerrainHeightSourceStats Source(Pm4TerrainHeightSourceReport report, string name)
        => Assert.Single(report.Sources, s => s.Name == name);

    private static Pm4TerrainHeightSourceControl Control(Pm4TerrainHeightSourceReport report, string name)
        => Assert.Single(report.Controls, c => c.Name == name);
}
