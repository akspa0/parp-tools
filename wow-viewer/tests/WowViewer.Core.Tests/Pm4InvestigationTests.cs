using WowViewer.Core.IO.PM4Investigation;

namespace WowViewer.Core.Tests;

/// <summary>Spec 305 US1 source/topology receipt tests on real development fixtures.</summary>
public sealed class Pm4InvestigationTests
{
    [Theory]
    [InlineData("33_38", 38, 33)]
    [InlineData("14_50", 50, 14)]
    [InlineData("42_49", 49, 42)]
    [InlineData("13_28", 28, 13)]
    public void TileLabelMapsToFileAndViewerOrder(string label, int viewerX, int viewerY)
    {
        Assert.True(TileCoordinateMap.TryParse(label, out int fileX, out int fileY, out int vx, out int vy));
        Assert.Equal(viewerY, fileX);
        Assert.Equal(viewerX, fileY);
        Assert.Equal(viewerX, vx);
        Assert.Equal(viewerY, vy);
        Assert.True(TileCoordinateMap.IsConsistent(label, vx, vy));
        Assert.False(TileCoordinateMap.IsConsistent(label, vy, vx));
    }

    [Fact]
    public void TopologyCountsMatchSpec304Receipt()
    {
        Assert.Equal(65_536, TopologyIdentifier.TriangleCount(MeshTopology.NativeAdtMcnk));
        Assert.Equal(1_024, TopologyIdentifier.TriangleCount(MeshTopology.FallbackLattice));
        Assert.Equal(0, TopologyIdentifier.TriangleCount(MeshTopology.NoMesh));
        Assert.Equal(MeshTopology.NativeAdtMcnk, TopologyIdentifier.Identify(true, true));
        Assert.Equal(MeshTopology.FallbackLattice, TopologyIdentifier.Identify(true, false));
        Assert.Equal(MeshTopology.NoMesh, TopologyIdentifier.Identify(false, true));
    }

    [Fact]
    public void SampleDensityUses145McvtAnd545WdlSamples()
    {
        Assert.Equal((37_120, 0), SampleDensityReporter.Counts(MeshTopology.NativeAdtMcnk, 256));
        Assert.Equal((0, 545), SampleDensityReporter.Counts(MeshTopology.FallbackLattice, 0));
        Assert.Equal((0, 0), SampleDensityReporter.Counts(MeshTopology.NoMesh, 0));
    }

    [Theory]
    [InlineData("33_38", MeshTopology.FallbackLattice, 1_024, 545)]
    [InlineData("14_50", MeshTopology.NativeAdtMcnk, 65_536, 37_120)]
    [InlineData("42_49", MeshTopology.FallbackLattice, 1_024, 545)]
    [InlineData("13_28", MeshTopology.NativeAdtMcnk, 65_536, 37_120)]
    public void CaptureProducesRealFixtureWitness(string tile, MeshTopology topology, int triangles, int samples)
    {
        string? root = FindDevelopmentTestDataRoot();
        if (root is null)
            return;

        var resolver = new SourceResolver(root);
        var capture = new PassCaptureService(resolver);
        TileWitness witness = capture.Capture(tile, "fixed", "base+pm4");

        Assert.Equal(topology, witness.Topology);
        Assert.Equal(triangles, witness.TriangleCount);
        Assert.Equal(TopologyIdentifier.ClassificationSampleCount, witness.ClassificationCoverage);
        Assert.Equal(samples, topology == MeshTopology.NativeAdtMcnk ? witness.NativeSampleCount : witness.FallbackSampleCount);
        Assert.True(TileCoordinateMap.IsConsistent(witness.TileLabel, witness.ViewerTileX, witness.ViewerTileY));
        Assert.Contains(witness.Sources, s => s.Role == SourceRole.Pm4Classification && s.Availability == SourceAvailability.Present);
        Assert.Equal(64, witness.Sources.First(s => s.Role == SourceRole.Pm4Classification).Sha256.Length);
    }

    [Fact]
    public void MissingCompanionIsRecordedNotSubstituted()
    {
        string? root = FindDevelopmentTestDataRoot();
        if (root is null)
            return;

        var resolver = new SourceResolver(root);
        IReadOnlyList<SourceAsset> sources = resolver.ResolveTile("33_38");
        SourceAsset adt = sources.First(s => s.Role == SourceRole.NativeAdtHeight);
        Assert.Equal(SourceAvailability.Missing, adt.Availability);
        Assert.Equal(string.Empty, adt.Sha256);
        Assert.Contains(SampleDensityReporter.MissingHeights(sources), s => s.StartsWith("NativeAdtHeight", StringComparison.Ordinal));
    }

    private static string? FindDevelopmentTestDataRoot()
    {
        DirectoryInfo? current = new(AppContext.BaseDirectory);
        while (current is not null)
        {
            if (File.Exists(Path.Combine(current.FullName, "WowViewer.slnx")))
            {
                string path = Path.Combine(current.FullName, "test_data", "development");
                return Directory.Exists(path) ? path : null;
            }
            current = current.Parent;
        }

        return null;
    }
}
