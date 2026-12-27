using System.Numerics;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;
using Xunit;

namespace WowViewer.Core.PM4.Tests;

public sealed class Pm4ZAnchorProbeTests
{
    [Fact]
    public void WalkableSurfaceAnchors_ApplyTitiThresholdAndExcludeUnderLiquid()
    {
        Pm4MsurEntry walkableWmo = new(0x12, 3, 0, 0, new Vector3(0, 0, Pm4TitiPlacementMath.WalkableNormalZ), 0f, 0, 0, 0);
        Pm4MsurEntry steep = new(0x12, 3, 0, 0, new Vector3(0, 0, 0.5f), 0f, 3, 0, 0);
        Pm4MsurEntry underLiquid = new(0x16, 3, 0, 0, Vector3.UnitZ, 0f, 6, 0, 0);
        Pm4MsurEntry walkableM2 = new(0x03, 3, 0, 0, Vector3.UnitZ, 0f, 9, 0, 0);

        Pm4ResearchDocument doc = BuildDoc(
            msvt:
            [
                new Vector3(100f, 200f, 12.5f), new Vector3(101f, 200f, 12.5f), new Vector3(101f, 201f, 12.5f),
                new Vector3(102f, 200f, 99f), new Vector3(103f, 200f, 99f), new Vector3(103f, 201f, 99f),
                new Vector3(104f, 200f, -50f), new Vector3(105f, 200f, -50f), new Vector3(105f, 201f, -50f),
                new Vector3(106f, 200f, 7.25f), new Vector3(107f, 200f, 7.25f), new Vector3(107f, 201f, 7.25f),
            ],
            msvi: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            msur: [walkableWmo, steep, underLiquid, walkableM2]);

        List<Pm4ZAnchor> anchors = Pm4ZAnchorProbe.ExtractWalkableSurfaceAnchors(doc);
        Assert.Equal(6, anchors.Count);
        Assert.Equal(3, anchors.Count(static a => a.Source == "walkable_wmo_surface"));
        Assert.Equal(3, anchors.Count(static a => a.Source == "walkable_m2_surface"));
        Assert.All(anchors, static a => Assert.Equal(a.WorldPosition.Z, a.Z));
        Assert.Contains(anchors, static a => a.Z == 12.5f);
        Assert.Contains(anchors, static a => a.Z == 7.25f);
        Assert.DoesNotContain(anchors, static a => a.Z is 99f or -50f);
    }

    [Fact]
    public void MprlAnchors_UseGroundContactFrame()
    {
        // MPRL (Z, X, Y) -> world (MapOrigin - Z, MapOrigin - X, Y)
        Vector3 mprl = new(1000f, 42.5f, 2000f);
        Pm4ResearchDocument doc = BuildDoc([], [], [], [new Pm4MprlEntry(0, 0, 0, 0, mprl, 0, 0)]);

        List<Pm4ZAnchor> anchors = Pm4ZAnchorProbe.ExtractMprlAnchors(doc);
        Pm4ZAnchor anchor = Assert.Single(anchors);
        Assert.Equal("mprl", anchor.Source);
        Assert.Equal(Pm4CoordinateService.MapOrigin - 2000f, anchor.WorldPosition.X, 3);
        Assert.Equal(Pm4CoordinateService.MapOrigin - 1000f, anchor.WorldPosition.Y, 3);
        Assert.Equal(42.5f, anchor.Z, 3);
    }

    [Fact]
    public void SampleHeight257_InvertsAdtTensorPackBuilderWorldMapping()
    {
        const int tileX = 12, tileY = 34;
        const float tileSize = Pm4CoordinateService.TileSize;
        float[,] grid = new float[257, 257];
        for (int y = 0; y < 257; y++)
        for (int x = 0; x < 257; x++)
            grid[y, x] = 100f + y * 0.25f + x * 0.5f;

        // sampleY runs along decreasing world X within tileY; sampleX along decreasing world Y within tileX.
        Vector3 worldAtSample = new(
            Pm4CoordinateService.MapOrigin - tileY * tileSize - 40 * (tileSize / 256f),
            Pm4CoordinateService.MapOrigin - tileX * tileSize - 17 * (tileSize / 256f),
            0f);
        Assert.Equal(grid[40, 17], Pm4ZAnchorProbe.SampleHeight257(grid, tileX, tileY, worldAtSample), 4);

        Vector3 outside = new(worldAtSample.X - tileSize, worldAtSample.Y, 0f);
        Assert.True(float.IsNaN(Pm4ZAnchorProbe.SampleHeight257(grid, tileX, tileY, outside)));
    }

    private static Pm4ResearchDocument BuildDoc(
        IReadOnlyList<Vector3> msvt,
        IReadOnlyList<uint> msvi,
        IReadOnlyList<Pm4MsurEntry> msur,
        IReadOnlyList<Pm4MprlEntry>? mprl = null)
        => new(
            SourcePath: "synthetic.pm4",
            Version: 12304,
            Chunks: [],
            KnownChunks: new Pm4KnownChunkSet(
                Mshd: null, Mslk: [], Mspv: [], Mspi: [],
                Msvt: msvt, Msvi: msvi, Msur: msur, Mscn: [],
                Mprl: mprl ?? [], Mprr: [], Mdbh: null, Mdbi: [], Mdbf: [], Mdos: [], Mdsf: []),
            Diagnostics: []);
}
