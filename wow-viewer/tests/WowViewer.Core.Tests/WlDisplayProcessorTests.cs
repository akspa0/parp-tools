using System.Numerics;
using WowViewer.Core.IO.Maps;
using Xunit;

namespace WowViewer.Core.Tests;

public sealed class WlDisplayProcessorTests
{
    [Fact]
    public void ComputeVertexNormals_FlatQuadPointsUpward()
    {
        Vector3[] vertices =
        [
            new(0f, 0f, 10f),
            new(4f, 0f, 10f),
            new(0f, 4f, 10f),
            new(4f, 4f, 10f)
        ];
        int[] indices = [0, 1, 2, 1, 3, 2];

        Vector3[] normals = WlDisplayProcessor.ComputeVertexNormals(vertices, indices);

        Assert.Equal(4, normals.Length);
        foreach (Vector3 n in normals)
        {
            Assert.Equal(0f, n.X, 4);
            Assert.Equal(0f, n.Y, 4);
            Assert.Equal(1f, n.Z, 4);
        }
    }

    [Fact]
    public void ComputeVertexNormals_SlopedQuadTiltsWithPositiveZAndHandlesReversedWinding()
    {
        // Plane z = 0.5 * x => normal proportional to (-0.5, 0, 1)
        Vector3[] vertices =
        [
            new(0f, 0f, 0f),
            new(4f, 0f, 2f),
            new(0f, 4f, 0f),
            new(4f, 4f, 2f)
        ];
        int[] ccw = [0, 1, 2, 1, 3, 2];
        int[] cw = [0, 2, 1, 1, 2, 3];

        Vector3[] normalsCcw = WlDisplayProcessor.ComputeVertexNormals(vertices, ccw);
        Vector3[] normalsCw = WlDisplayProcessor.ComputeVertexNormals(vertices, cw);

        Vector3 expected = Vector3.Normalize(new Vector3(-0.5f, 0f, 1f));
        for (int i = 0; i < 4; i++)
        {
            Assert.True(normalsCcw[i].Z > 0f);
            Assert.Equal(expected.X, normalsCcw[i].X, 4);
            Assert.Equal(expected.Y, normalsCcw[i].Y, 4);
            Assert.Equal(expected.Z, normalsCcw[i].Z, 4);

            Assert.Equal(expected.X, normalsCw[i].X, 4);
            Assert.Equal(expected.Y, normalsCw[i].Y, 4);
            Assert.Equal(expected.Z, normalsCw[i].Z, 4);
        }
    }

    [Fact]
    public void ComputeVertexNormals_DegenerateTriangleFallsBackToUnitZ()
    {
        Vector3[] vertices =
        [
            new(1f, 2f, 3f),
            new(1f, 2f, 3f),
            new(1f, 2f, 3f)
        ];
        int[] indices = [0, 1, 2];

        Vector3[] normals = WlDisplayProcessor.ComputeVertexNormals(vertices, indices);

        Assert.All(normals, n => Assert.Equal(Vector3.UnitZ, n));
    }

    [Fact]
    public void ShouldSkipWlFragmentForBakedCoverage_EnforcesBakedPriorityOnXyOverlap()
    {
        var baked = new List<(Vector3 Min, Vector3 Max)>
        {
            (new Vector3(100f, 200f, 5f), new Vector3(133.333f, 233.333f, 5f))
        };

        // Overlapping WL* fragment -> skip (MH2O/MCLQ > WL*)
        Assert.True(WlDisplayProcessor.ShouldSkipWlFragmentForBakedCoverage(
            new Vector3(110f, 210f, 4f), new Vector3(150f, 250f, 4f), baked));

        // Disjoint WL* fragment on same tile -> keep
        Assert.False(WlDisplayProcessor.ShouldSkipWlFragmentForBakedCoverage(
            new Vector3(140f, 200f, 4f), new Vector3(180f, 240f, 4f), baked));

        // Empty or null baked coverage -> keep
        Assert.False(WlDisplayProcessor.ShouldSkipWlFragmentForBakedCoverage(
            new Vector3(110f, 210f, 4f), new Vector3(150f, 250f, 4f), null));
        Assert.False(WlDisplayProcessor.ShouldSkipWlFragmentForBakedCoverage(
            new Vector3(110f, 210f, 4f), new Vector3(150f, 250f, 4f), []));
    }
}
