using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Core.Tests;

public sealed class WdlCellMatcherTests
{
    [Fact]
    public void MeshPreviewCopiesTwoSourceAdtsIntoAdjacentChunksInsideTarget()
    {
        var first = Cell(32, 31, 15, 0, 1, 2, 3, 4, 10);
        var second = Cell(33, 31, 0, 0, 2, 5, 4, 6, 11);
        var target = Cell(36, 20, 8, 0, 1, 2, 3, 4, 10);
        target.OuterHeights[10] = 5;
        target.OuterHeights[27] = 6;
        target.InnerHeights[9] = 11;
        var matcher = new WdlCellMatcher();
        matcher.Add("Map", first);
        matcher.Add("Map", second);
        var root = Path.Combine(AppContext.BaseDirectory, $"wdl-patch-{Guid.NewGuid():N}");
        try
        {
            OriginalWdlTerrain.Write(root, [target]);
            float[] Resolve(CellHit hit) => Enumerable.Range(0, 145).Select(v =>
            {
                var (x, y) = DonorHeight257Sampler.McvtToLocalDense(v);
                return (float)(hit.X * 16 + x + 2 * (hit.Y * 16 + y));
            }).ToArray();
            WdlCellTransfer.Preview(root, [target], matcher, Resolve);
            string path = Path.Combine(root, "donor-preview", "World", "Maps", "development", "development_36_20.adt");
            var result = LkAdtReader.Read(File.ReadAllBytes(path), null, null, 36, 20);
            foreach (int x in new[] { 8, 9 })
            {
                var hit = matcher.Find(target, x, 0, 1, out _)!;
                Assert.Equal(x == 8 ? 32 : 33, hit.X / 16);
                Assert.Equal(Resolve(hit), result.Chunks[x].Heights);
            }
            Assert.All(result.Chunks[255].Heights, z => Assert.Equal(0f, z));
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, true);
        }
    }

    [Fact]
    public void QuarterTurnMovesBothInnerAndOuterVerticesInTargetToSourceDirection()
    {
        var mesh = Enumerable.Range(0, 145).Select(i => (float)i).ToArray();
        var rotated = OriginalDonorReview.Transform(mesh, DonorDihedralTransform.Rot90);
        Assert.Equal(8f, rotated[0]);
        Assert.Equal(16f, rotated[9]);
        Assert.Equal(72f, rotated[72]);
        Assert.Equal(mesh, OriginalDonorReview.Transform(rotated, DonorDihedralTransform.Rot270));
    }

    [Fact]
    public void AdjacentTargetCellsAcrossAdtSeamResolveToIndependentDonorOffsets()
    {
        var matcher = new WdlCellMatcher();
        matcher.Add("FarWest", Cell(0, 62, 3, 9, -7, 2, 5, 10, 12));
        matcher.Add("FarEast", Cell(63, 1, 15, 0, 2, 17, 10, 23, -8));

        // Both target cells share the edge (2,10) in yards.
        var left = Cell(21, 7, 15, 4, -56, 16, 40, 80, 96);
        var right = Cell(22, 7, 0, 4, 16, 136, 80, 184, -64);
        var a = matcher.Find(left, 15, 4, 8, out int leftCount);
        var b = matcher.Find(right, 0, 4, 8, out int rightCount);

        Assert.Equal(1, leftCount);
        Assert.Equal(1, rightCount);
        Assert.True(a is { Map: "FarWest", X: 3, Y: 1001, Transform: DonorDihedralTransform.Identity });
        Assert.True(b is { Map: "FarEast", X: 1023, Y: 16, Transform: DonorDihedralTransform.Identity });
    }

    [Theory]
    [InlineData(DonorDihedralTransform.Identity, 1, 2, 3, 4)]
    [InlineData(DonorDihedralTransform.Rot90, 3, 1, 4, 2)]
    [InlineData(DonorDihedralTransform.Rot180, 4, 3, 2, 1)]
    [InlineData(DonorDihedralTransform.Rot270, 2, 4, 1, 3)]
    [InlineData(DonorDihedralTransform.FlipX, 2, 1, 4, 3)]
    [InlineData(DonorDihedralTransform.FlipY, 3, 4, 1, 2)]
    [InlineData(DonorDihedralTransform.Transpose, 1, 3, 2, 4)]
    [InlineData(DonorDihedralTransform.AntiTranspose, 4, 2, 3, 1)]
    public void TransformMapsTargetCornersIntoDonorSpace(
        DonorDihedralTransform expected, int nw, int ne, int sw, int se)
    {
        var matcher = new WdlCellMatcher();
        matcher.Add("Rotation", Cell(3, 5, 1, 11, nw, ne, sw, se, 9));
        var target = Cell(7, 13, 8, 8, 1, 2, 3, 4, 9);
        var hit = matcher.Find(target, 8, 8, 1, out int count);
        Assert.Equal(1, count);
        Assert.True(hit is { X: 49, Y: 91, Transform: var actual } && actual == expected);
    }

    [Theory]
    [InlineData(8, 80)] // different center
    [InlineData(8, 73)] // fractional center must not round to 9
    [InlineData(9, 72)] // fractional corner must not round to 1
    public void AnyNonExactSampleMakesTheCellAbsent(int nw, int center)
    {
        var matcher = new WdlCellMatcher();
        matcher.Add("Only", Cell(3, 5, 1, 11, 1, 2, 3, 4, 9));
        var target = Cell(7, 13, 8, 8, nw, 16, 24, 32, center);
        Assert.Null(matcher.Find(target, 8, 8, 8, out int count));
        Assert.Equal(0, count);
    }

    [Fact]
    public void RepeatedSignatureAcrossMapsIsAmbiguousAndFlatCellsAreDistinctFromMisses()
    {
        var matcher = new WdlCellMatcher();
        matcher.Add("One", Cell(1, 2, 0, 15, 1, 2, 3, 4, 9));
        matcher.Add("Two", Cell(1, 2, 0, 15, 3, 1, 4, 2, 9));
        var target = Cell(30, 20, 9, 2, 8, 16, 24, 32, 72);
        Assert.Null(matcher.Find(target, 9, 2, 8, out int count));
        Assert.Equal(2, count);
        Assert.Null(matcher.Find(target, 0, 0, 8, out int flat));
        Assert.Equal(-1, flat);
    }

    [Fact]
    public void NonFlatCellWithSymmetricCornersHasEightPossibleOrientations()
    {
        var matcher = new WdlCellMatcher();
        matcher.Add("Symmetric", Cell(3, 4, 2, 1, 5, 5, 5, 5, 7));
        var target = Cell(12, 6, 9, 4, 40, 40, 40, 40, 56);
        Assert.Null(matcher.Find(target, 9, 4, 8, out int count));
        Assert.Equal(8, count);
    }

    [Fact]
    public void FindScaledCandidatesFindsScaledMirroredDonor()
    {
        var matcher = new WdlCellMatcher();
        // Donor anchors: NW=10, NE=20, SW=30, SE=40, center=25.
        matcher.Add("Donor", Cell(3, 5, 1, 11, 10, 20, 30, 40, 25));

        // Target = FlipX(donor) * 2 + 5. FlipX swaps NW<->NE and SW<->SE, giving (20,10,40,30,25);
        // scale 2 + offset 5 gives (45,25,85,65,55).
        var target = Cell(36, 20, 8, 0, 45, 25, 85, 65, 55);

        var candidates = matcher.FindScaledCandidates(target, 8, 0, 0.5f, out int candidateCount);

        Assert.Equal(1, candidateCount);
        var candidate = Assert.Single(candidates);
        Assert.Equal("Donor", candidate.Map);
        Assert.Equal(DonorDihedralTransform.FlipX, candidate.Transform);
        Assert.Equal(2f, candidate.ZScale, 4);
        Assert.Equal(5f, candidate.ZOffset, 4);
        Assert.Equal(0f, candidate.HeightMaeYd, 4);
    }

    [Fact]
    public void FindScaledCandidatesReturnsEmptyForNonFlatTargetWithNoShapeMatch()
    {
        var matcher = new WdlCellMatcher();
        matcher.Add("Donor", Cell(3, 5, 1, 11, 10, 20, 30, 40, 25));

        // Non-flat, but its shape (2,4,6,8) matches no donor cell (the donor spike only yields
        // shapes with at most two non-zero deviations, or its own (-8,-3,3,8)).
        var target = Cell(36, 20, 8, 0, 1, 2, 3, 4, 0);

        var candidates = matcher.FindScaledCandidates(target, 8, 0, 0.5f, out int candidateCount);

        Assert.Empty(candidates);
        Assert.Equal(0, candidateCount);
    }

    private static WdlTileSummary Cell(int tx, int ty, int x, int y, int nw, int ne, int sw, int se, int center)
    {
        var outer = new short[289];
        var inner = new short[256];
        int i = 17 * y + x;
        outer[i] = (short)nw;
        outer[i + 1] = (short)ne;
        outer[i + 17] = (short)sw;
        outer[i + 18] = (short)se;
        inner[16 * y + x] = (short)center;
        return new WdlTileSummary(tx, ty, outer, inner,
            Math.Min(outer.Min(), inner.Min()), Math.Max(outer.Max(), inner.Max()));
    }
}
