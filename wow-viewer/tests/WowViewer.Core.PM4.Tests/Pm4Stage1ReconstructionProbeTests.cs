using System.Numerics;
using System.Text.Json;
using WowViewer.Core.IO.Files;
using WowViewer.Core.PM4.Research;
using Xunit;

namespace WowViewer.Core.PM4.Tests;

/// <summary>
/// Synthetic coverage for the Spec 279 stage-1 reconstruction probe. These tests exercise merge
/// tolerance, convexity, cut, step-group removal and controls only; they are not evidence of
/// real-file semantics (see the phase receipt).
/// </summary>
public sealed class Pm4Stage1ReconstructionProbeTests
{
    [Fact]
    public void FaceFlagRuleFollowsTitiSourceFaceDefinition()
    {
        Assert.True(Pm4Stage1ReconstructionProbe.IsWalkableFace(0x08)); // F_COLLISION
        Assert.True(Pm4Stage1ReconstructionProbe.IsWalkableFace(0x20)); // F_RENDER
        Assert.True(Pm4Stage1ReconstructionProbe.IsWalkableFace(0x28)); // both
        Assert.False(Pm4Stage1ReconstructionProbe.IsWalkableFace(0x24)); // render + no-collide
        Assert.True(Pm4Stage1ReconstructionProbe.IsWalkableFace(0x0C)); // collision bit wins, as in Pm4Generator.IsWmoCollidableFace
        Assert.False(Pm4Stage1ReconstructionProbe.IsWalkableFace(0x00));
    }

    [Fact]
    public void CoplanarAdjacentTrianglesMergeIntoQuad()
    {
        IReadOnlyList<Vector3> a = Tri((0, 0, 0), (2, 0, 0), (0, 2, 0));
        IReadOnlyList<Vector3> b = Tri((2, 0, 0), (2, 2, 0), (0, 2, 0));

        IReadOnlyList<IReadOnlyList<Vector3>> merged = Pm4Stage1ReconstructionProbe.Merge([a, b]);

        Assert.Single(merged);
        Assert.Equal(4, merged[0].Count);
        Assert.Equal(4.0, Math.Abs(Pm4GeneratorStageProbe.SignedArea(merged[0])), 6);
    }

    [Fact]
    public void MergeRejectsFarCornerBeyondPlaneTolerance()
    {
        IReadOnlyList<Vector3> a = Tri((0, 0, 0), (2, 0, 0), (0, 2, 0));
        IReadOnlyList<Vector3> b = Tri((2, 0, 0), (2, 2, 0.5), (0, 2, 0)); // 0.5 yd > 1/6 yd

        IReadOnlyList<IReadOnlyList<Vector3>> merged = Pm4Stage1ReconstructionProbe.Merge([a, b]);

        Assert.Equal(2, merged.Count);
        Assert.All(merged, static ring => Assert.Equal(3, ring.Count));
    }

    [Fact]
    public void MergeAcceptsFarCornerWithinPlaneTolerance()
    {
        IReadOnlyList<Vector3> a = Tri((0, 0, 0), (2, 0, 0), (0, 2, 0));
        IReadOnlyList<Vector3> b = Tri((2, 0, 0), (2, 2, 0.1), (0, 2, 0)); // 0.1 yd < 1/6 yd

        IReadOnlyList<IReadOnlyList<Vector3>> merged = Pm4Stage1ReconstructionProbe.Merge([a, b]);

        Assert.Single(merged);
        Assert.Equal(4, merged[0].Count);
    }

    [Fact]
    public void ConvexityRefusesCornerBentInwardBeyondTolerance()
    {
        IReadOnlyList<Vector3> receiver = Tri((0, 0, 0), (4, 0, 0), (0, 4, 0));
        IReadOnlyList<Vector3> donor = Tri((4, 0, 0), (1, 1, 0), (0, 4, 0)); // (1,1) lies inside receiver

        Assert.False(Pm4Stage1ReconstructionProbe.IsConvexTopView(
            new[] { new Vector3(0, 0, 0), new Vector3(4, 0, 0), new Vector3(1, 1, 0), new Vector3(0, 4, 0) },
            Pm4Stage1ReconstructionProbe.InwardBendYards, out double worst));
        Assert.True(worst > Pm4Stage1ReconstructionProbe.InwardBendYards);

        IReadOnlyList<IReadOnlyList<Vector3>> merged = Pm4Stage1ReconstructionProbe.Merge([receiver, donor]);
        Assert.Equal(2, merged.Count);
    }

    [Fact]
    public void StraightCornersAreDroppedFromMergedRing()
    {
        IReadOnlyList<Vector3> a = Tri((0, 0, 0), (2, 0, 0), (0, 2, 0));
        IReadOnlyList<Vector3> b = Tri((2, 0, 0), (1, 1, 0), (0, 2, 0)); // far corner on shared-edge line

        IReadOnlyList<IReadOnlyList<Vector3>> merged = Pm4Stage1ReconstructionProbe.Merge([a, b]);

        Assert.Single(merged);
        Assert.Equal(3, merged[0].Count);
    }

    [Fact]
    public void CutRemovesOverlapWithinDepthWindow()
    {
        IReadOnlyList<Vector3> floor = Quad(0, 0, 4, 0);
        IReadOnlyList<Vector3> cutter = Quad(1, 1, 2, 0.5f);

        IReadOnlyList<IReadOnlyList<Vector3>> cut = Pm4Stage1ReconstructionProbe.Cut([floor], [cutter]);

        Assert.Single(cut);
        Assert.True(Math.Abs(Pm4GeneratorStageProbe.SignedArea(cut[0]))
                    < Math.Abs(Pm4GeneratorStageProbe.SignedArea(floor)) - 1.0);
        Assert.True(cut[0].Count >= 3);
    }

    [Fact]
    public void CutSkipsCutterOutsideDepthWindowAndTinyOverlap()
    {
        IReadOnlyList<Vector3> floor = Quad(0, 0, 4, 0);
        IReadOnlyList<Vector3> tooHigh = Quad(1, 1, 2, 3.0f); // > 2 yd
        IReadOnlyList<Vector3> tooLow = Quad(1, 1, 2, 0.05f); // < 0.1 yd
        IReadOnlyList<Vector3> tiny = Quad(1, 1, 0.05f, 0.5f); // 0.0025 yd^2 < 0.005

        Assert.Equal(16.0, Math.Abs(Pm4GeneratorStageProbe.SignedArea(
            Assert.Single(Pm4Stage1ReconstructionProbe.Cut([floor], [tooHigh])))), 6);
        Assert.Equal(16.0, Math.Abs(Pm4GeneratorStageProbe.SignedArea(
            Assert.Single(Pm4Stage1ReconstructionProbe.Cut([floor], [tooLow])))), 6);
        Assert.Equal(16.0, Math.Abs(Pm4GeneratorStageProbe.SignedArea(
            Assert.Single(Pm4Stage1ReconstructionProbe.Cut([floor], [tiny])))), 6);
    }

    [Fact]
    public void StepGroupRemovalDropsGroupsThatMergeToSinglePolygon()
    {
        var groups = new[]
        {
            new Pm4Stage1GroupTriangles(0, [TriRecord(0, 0)]),                   // one polygon -> removed
            new Pm4Stage1GroupTriangles(1, [TriRecord(20, 0), TriRecord(40, 0)]), // two polygons -> kept
        };

        Pm4Stage1ReconstructionResult result = Pm4Stage1ReconstructionProbe.Reconstruct(groups);

        Assert.Equal(3, result.TrianglesIn);
        Assert.Equal(2, result.GroupsIn);
        Assert.Equal(1, result.GroupsRemoved);
        Assert.Equal(2, result.PolygonsAfterMerge);
        Assert.Equal(2, result.Rings.Count);
    }

    [Fact]
    public void ControlsSeparateTrueCorrespondenceFromShuffleAndUnmergedBaseline()
    {
        IReadOnlyList<Vector3> squareA = Quad(0, 0, 4, 0);
        IReadOnlyList<Vector3> squareB = Quad(40, 40, 4, 0);
        var reconstructed = new Dictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>>
        {
            ["a"] = [squareA],
            ["b"] = [squareB],
        };
        var pm4 = new Dictionary<string, IReadOnlyList<Pm4GeneratorStageRing>>
        {
            ["a"] = [Ring(squareA)],
            ["b"] = [Ring(squareB)],
        };

        Pm4Stage1Report report = Pm4Stage1ReconstructionProbe.Analyze(reconstructed, pm4);

        Pm4Stage1Criterion primary = Assert.Single(report.Criteria, c => c.Name == "reconstructed-near-0.05");
        Assert.Equal(2, primary.Denominator);
        Assert.Equal(2, primary.Matches);
        Assert.Equal(1.0, primary.Rate!.Value, 6);
        Assert.Equal("supports-shared-stage1", primary.Verdict);

        Pm4Stage1Criterion shuffled = Assert.Single(report.Criteria, c => c.Name == "control-shuffled-model");
        Assert.Equal(2, shuffled.Denominator);
        Assert.Equal(0, shuffled.Matches);
        Assert.Equal("control-separates", shuffled.Verdict);

        Pm4Stage1Criterion baseline = Assert.Single(report.Criteria, c => c.Name == "control-unmerged-triangle-baseline");
        Assert.Equal(0, baseline.Matches); // reconstructed rings are quads, not triangles

        Pm4Stage1Criterion self = Assert.Single(report.Criteria, c => c.Name == "control-positive-self");
        Assert.Equal(2, self.Matches);
        Assert.Equal("control-separates", self.Verdict);
    }

    [Fact]
    public void UnmergedTriangleBaselineCountsThreeCornerRings()
    {
        IReadOnlyList<Vector3> triangle = Tri((0, 0, 0), (4, 0, 0), (0, 4, 0));
        var reconstructed = new Dictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>>
        {
            ["a"] = [triangle],
            ["b"] = [Quad(40, 40, 4, 0)],
        };
        var pm4 = new Dictionary<string, IReadOnlyList<Pm4GeneratorStageRing>>
        {
            ["a"] = [Ring(triangle)],
            ["b"] = [Ring(Quad(40, 40, 4, 0))],
        };

        Pm4Stage1Report report = Pm4Stage1ReconstructionProbe.Analyze(reconstructed, pm4);

        Pm4Stage1Criterion baseline = Assert.Single(report.Criteria, c => c.Name == "control-unmerged-triangle-baseline");
        Assert.Equal(1, baseline.Matches);
    }

    [Fact]
    public void EmptyAndMissingCasesRetainDenominatorsWithoutCrashing()
    {
        Pm4Stage1Report empty = Pm4Stage1ReconstructionProbe.Analyze(
            new Dictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>>(),
            new Dictionary<string, IReadOnlyList<Pm4GeneratorStageRing>>());
        Assert.Equal(0, empty.ReconstructedRings);
        Assert.Null(Assert.Single(empty.Criteria, c => c.Name == "reconstructed-near-0.05").Rate);
        Assert.Equal("inconclusive", Assert.Single(empty.Criteria, c => c.Name == "reconstructed-near-0.05").Verdict);

        Pm4Stage1ReconstructionResult noGroups = Pm4Stage1ReconstructionProbe.Reconstruct([]);
        Assert.Equal(0, noGroups.TrianglesIn);
        Assert.Empty(noGroups.Rings);
    }

    [Fact]
    public void ReportIsDeterministicAndCarriesNoTimestamp()
    {
        IReadOnlyList<Vector3> square = Quad(0, 0, 4, 0);
        var reconstructed = new Dictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>>
        {
            ["a"] = [square],
            ["b"] = [Quad(40, 40, 4, 0)],
        };
        var pm4 = new Dictionary<string, IReadOnlyList<Pm4GeneratorStageRing>>
        {
            ["a"] = [Ring(square)],
            ["b"] = [Ring(Quad(40, 40, 4, 0))],
        };

        Pm4Stage1Report first = Pm4Stage1ReconstructionProbe.Analyze(reconstructed, pm4);
        Pm4Stage1Report second = Pm4Stage1ReconstructionProbe.Analyze(reconstructed, pm4);

        Assert.Equal(JsonSerializer.Serialize(first), JsonSerializer.Serialize(second));
        Assert.DoesNotContain("generatedAt", first.Notes, StringComparer.OrdinalIgnoreCase);
    }

    [Fact]
    public void MpqVirtualPathResolutionTriesExactThenVersionThenBasename()
    {
        string[] known =
        [
            "World/wmo/Azeroth/Buildings/GuardTower/GuardTower_intact.wmo",
            "World/wmo/Other/SomeTower/SomeTower.v14.wmo",
            "World/wmo/Third/Unique/UniqueName.wmo",
        ];

        Assert.Equal(known[0], Pm4Stage1ReconstructionProbe.ResolveMpqVirtualPath(
            @"World\wmo\Azeroth\Buildings\GuardTower\GuardTower_intact.wmo", known));
        Assert.Equal(known[1], Pm4Stage1ReconstructionProbe.ResolveMpqVirtualPath(
            "world/wmo/other/sometower/sometower.wmo", known));
        Assert.Equal(known[2], Pm4Stage1ReconstructionProbe.ResolveMpqVirtualPath(
            "world/wmo/completely/different/path/uniquename.wmo", known));
        Assert.Null(Pm4Stage1ReconstructionProbe.ResolveMpqVirtualPath(
            "world/wmo/nope/missing.wmo", known));
    }

    [Fact]
    public void StripVersionFromPathOnlyRemovesVersionBeforeWmoExtension()
    {
        Assert.Equal("world/wmo/a/b.wmo",
            Pm4Stage1ReconstructionProbe.StripVersionFromPath("world/wmo/a/b.v17.wmo"));
        Assert.Equal("world/wmo/a/b.wmo",
            Pm4Stage1ReconstructionProbe.StripVersionFromPath("world/wmo/a/b.wmo"));
        Assert.Equal("world/v1/a/b.wmo",
            Pm4Stage1ReconstructionProbe.StripVersionFromPath("world/v1/a/b.v14.wmo"));
    }

    [Fact]
    public void ResolverUsesMpqVirtualPathAndReadsGroupTrianglesFromFakeCatalog()
    {
        byte[] groupBytes = BuildGroupBytes();
        var fake = new FakeArchiveCatalog(
            ("World\\wmo\\Test\\Model\\Model.wmo", Array.Empty<byte>()),
            ("World\\wmo\\Test\\Model\\Model_001.wmo", groupBytes));
        var source = new Pm4WmoArchiveSource(fake.FileExists, fake.ReadFile, fake.GetAllKnownFiles);
        var resolver = new Pm4Stage1ReconstructionProbe.WmoSourceResolver(string.Empty, source);

        Pm4Stage1SourceResolution resolution = resolver.Resolve(@"World\wmo\Test\Model\Model.wmo");

        Assert.Equal(Pm4Stage1SourceMethod.Mpq, resolution.Method);
        Assert.Equal("world/wmo/test/model/model.wmo", resolution.SourcePath);
        Assert.True(resolver.TryReadGroups(resolution, out List<Pm4Stage1GroupTriangles>? groups));
        Assert.NotNull(groups);
        Pm4Stage1GroupTriangles group = Assert.Single(groups!);
        Assert.Equal(2, group.Triangles.Count);
        Assert.All(group.Triangles, static t => Assert.Equal((byte)0x08, t.Flags));
    }

    [Fact]
    public void ResolverReadsGroupTrianglesWithReversedChunkTags()
    {
        byte[] groupBytes = BuildGroupBytes(reversed: true);
        var fake = new FakeArchiveCatalog(
            ("World\\wmo\\Test\\Model\\Model.wmo", Array.Empty<byte>()),
            ("World\\wmo\\Test\\Model\\Model_001.wmo", groupBytes));
        var source = new Pm4WmoArchiveSource(fake.FileExists, fake.ReadFile, fake.GetAllKnownFiles);
        var resolver = new Pm4Stage1ReconstructionProbe.WmoSourceResolver(string.Empty, source);

        Pm4Stage1SourceResolution resolution = resolver.Resolve("world/wmo/test/model/model.wmo");

        Assert.True(resolver.TryReadGroups(resolution, out List<Pm4Stage1GroupTriangles>? groups));
        Assert.Equal(2, Assert.Single(groups!).Triangles.Count);
    }

    [Fact]
    public void ResolverReportsMissingWhenNeitherLooseNorMpqResolves()
    {
        var fake = new FakeArchiveCatalog(("World\\wmo\\Other\\Other.wmo", Array.Empty<byte>()));
        var source = new Pm4WmoArchiveSource(fake.FileExists, fake.ReadFile, fake.GetAllKnownFiles);
        var resolver = new Pm4Stage1ReconstructionProbe.WmoSourceResolver(string.Empty, source);

        Pm4Stage1SourceResolution resolution = resolver.Resolve("world/wmo/test/model/model.wmo");

        Assert.Equal(Pm4Stage1SourceMethod.Missing, resolution.Method);
        Assert.Equal(string.Empty, resolution.SourcePath);
        Assert.False(resolver.TryReadGroups(resolution, out _));
    }

    [Fact]
    public void ResolverPrefersLooseFileOverMatchingMpqVirtualPath()
    {
        string looseRoot = Path.Combine(AppContext.BaseDirectory, "pm4-stage1-loose-test");
        Directory.CreateDirectory(looseRoot);
        try
        {
            File.WriteAllBytes(Path.Combine(looseRoot, "Model.wmo"), Array.Empty<byte>());
            var fake = new FakeArchiveCatalog(("World\\wmo\\Test\\Model\\Model.wmo", Array.Empty<byte>()));
            var source = new Pm4WmoArchiveSource(fake.FileExists, fake.ReadFile, fake.GetAllKnownFiles);
            var resolver = new Pm4Stage1ReconstructionProbe.WmoSourceResolver(looseRoot, source);

            Pm4Stage1SourceResolution resolution = resolver.Resolve("world/wmo/test/model/model.wmo");

            Assert.Equal(Pm4Stage1SourceMethod.Loose, resolution.Method);
            Assert.EndsWith("Model.wmo", resolution.SourcePath, StringComparison.OrdinalIgnoreCase);
        }
        finally
        {
            Directory.Delete(looseRoot, recursive: true);
        }
    }

    [Fact]
    public void AnalyzeReportsSourceMethodCountsAndPerModelMethod()
    {
        IReadOnlyList<Vector3> square = Quad(0, 0, 4, 0);
        var reconstructed = new Dictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>>
        {
            ["a"] = [square],
            ["b"] = [Quad(40, 40, 4, 0)],
        };
        var pm4 = new Dictionary<string, IReadOnlyList<Pm4GeneratorStageRing>>
        {
            ["a"] = [Ring(square)],
            ["b"] = [Ring(Quad(40, 40, 4, 0))],
        };
        var resolutions = new Dictionary<string, Pm4Stage1SourceResolution>
        {
            ["a"] = new(Pm4Stage1SourceMethod.Mpq, "world/wmo/a/a.wmo"),
            ["b"] = new(Pm4Stage1SourceMethod.Loose, "wmo/b/b.wmo"),
            ["c"] = new(Pm4Stage1SourceMethod.Missing, ""),
        };

        Pm4Stage1Report report = Pm4Stage1ReconstructionProbe.Analyze(
            reconstructed, pm4, sourceResolutionByModel: resolutions);

        Assert.Equal(1, report.SourcesLoose);
        Assert.Equal(1, report.SourcesMpq);
        Assert.Equal(1, report.SourcesMissing);
        Assert.Equal("Mpq", Assert.Single(report.Models, m => m.ModelPath == "a").SourceMethod);
        Assert.Equal("Loose", Assert.Single(report.Models, m => m.ModelPath == "b").SourceMethod);
    }

    [Fact]
    public void AdjacencyMergeMatchesLegacyMergeOnFixture()
    {
        // 2x2 grid of quads, each split into two triangles, with shared vertices.
        var triangles = new List<IReadOnlyList<Vector3>>();
        for (int x = 0; x < 2; x++)
        {
            for (int y = 0; y < 2; y++)
            {
                double x0 = x * 2.0, y0 = y * 2.0;
                triangles.Add(Tri((x0, y0, 0), (x0 + 2, y0, 0), (x0, y0 + 2, 0)));
                triangles.Add(Tri((x0 + 2, y0, 0), (x0 + 2, y0 + 2, 0), (x0, y0 + 2, 0)));
            }
        }

        IReadOnlyList<IReadOnlyList<Vector3>> fast = Pm4Stage1ReconstructionProbe.Merge(triangles);
        IReadOnlyList<IReadOnlyList<Vector3>> legacy = Pm4Stage1ReconstructionProbe.MergeLegacy(triangles);

        Assert.Equal(legacy.Count, fast.Count);
        for (int i = 0; i < legacy.Count; i++)
        {
            Assert.Equal(
                Pm4Stage1ReconstructionProbe.CanonicalRingKey(legacy[i], 1e-4),
                Pm4Stage1ReconstructionProbe.CanonicalRingKey(fast[i], 1e-4));
        }
    }

    [Fact]
    public void CanonicalRingKeyIsShiftInvariant()
    {
        IReadOnlyList<Vector3> quad = Quad(0, 0, 4, 0);
        var shifted = new[] { quad[2], quad[3], quad[0], quad[1] };
        var reversed = new[] { quad[3], quad[2], quad[1], quad[0] };

        string key = Pm4Stage1ReconstructionProbe.CanonicalRingKey(quad, 0.05);
        Assert.Equal(key, Pm4Stage1ReconstructionProbe.CanonicalRingKey(shifted, 0.05));
        Assert.NotEqual(key, Pm4Stage1ReconstructionProbe.CanonicalRingKey(reversed, 0.05));
        Assert.NotEqual(key, Pm4Stage1ReconstructionProbe.CanonicalRingKey(Quad(10, 0, 4, 0), 0.05));
    }

    [Fact]
    public void CanonicalMatcherAcceptsCyclicShiftAndRejectsDifferentRing()
    {
        IReadOnlyList<Vector3> quad = Quad(0, 0, 4, 0);
        var shifted = new[] { quad[1], quad[2], quad[3], quad[0] };

        Assert.True(Pm4Stage1ReconstructionProbe.RingsMatchCanonical(quad, shifted, 0.05, out _));
        Assert.False(Pm4Stage1ReconstructionProbe.RingsMatchCanonical(
            quad, Quad(10, 0, 4, 0), 0.05, out _));
    }

    [Fact]
    public void SelfMatchIsAlwaysTrue()
    {
        IReadOnlyList<Vector3> quad = Quad(0, 0, 4, 0);
        IReadOnlyList<Vector3> degenerate = [new(0, 0, 0), new(1, 0, 0), new(2, 0, 0)];

        Assert.True(Pm4Stage1ReconstructionProbe.RingsMatch(quad, quad, 0.0, out double quadDelta));
        Assert.Equal(0.0, quadDelta);
        Assert.True(Pm4Stage1ReconstructionProbe.RingsMatch(degenerate, degenerate, 0.0, out _));
        Assert.True(Pm4Stage1ReconstructionProbe.RingsMatchCanonical(degenerate, degenerate, 0.0, out _));
        Assert.True(Pm4Stage1ReconstructionProbe.IsDegenerateRing(degenerate));
        Assert.False(Pm4Stage1ReconstructionProbe.IsDegenerateRing(quad));
    }

    [Fact]
    public void DegenerateRingsAreExcludedAndCounted()
    {
        IReadOnlyList<Vector3> square = Quad(0, 0, 4, 0);
        IReadOnlyList<Vector3> degenerate = [new(0, 0, 0), new(1, 0, 0), new(2, 0, 0)];
        var reconstructed = new Dictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>>
        {
            ["a"] = [square, degenerate],
            ["b"] = [Quad(40, 40, 4, 0)],
        };
        var pm4 = new Dictionary<string, IReadOnlyList<Pm4GeneratorStageRing>>
        {
            ["a"] = [Ring(square)],
            ["b"] = [Ring(Quad(40, 40, 4, 0))],
        };

        Pm4Stage1Report report = Pm4Stage1ReconstructionProbe.Analyze(reconstructed, pm4);

        Assert.Equal(1, report.DegenerateRings);
        Pm4Stage1Criterion primary = Assert.Single(report.Criteria, c => c.Name == "reconstructed-near-0.05");
        Assert.Equal(2, primary.Denominator); // square + b quad; the degenerate ring is excluded
        Assert.Equal(2, primary.Matches);
        Pm4Stage1Criterion self = Assert.Single(report.Criteria, c => c.Name == "control-positive-self");
        Assert.Equal(2, self.Denominator);
        Assert.Equal(2, self.Matches);
        Assert.Equal("control-separates", self.Verdict);
    }

    [Fact]
    public void SpatialCutMatchesLegacyCutOnFixture()
    {
        IReadOnlyList<Vector3> floor = Quad(0, 0, 8, 0);
        IReadOnlyList<Vector3> near = Quad(2, 2, 2, 0.5f);
        IReadOnlyList<Vector3> far = Quad(100, 100, 2, 0.5f);
        IReadOnlyList<Vector3> tooHigh = Quad(4, 4, 2, 3.0f);
        IReadOnlyList<IReadOnlyList<Vector3>> cutters = [floor, near, far, tooHigh];

        IReadOnlyList<IReadOnlyList<Vector3>> fast =
            Pm4Stage1ReconstructionProbe.Cut([floor], cutters, out int tests);
        IReadOnlyList<IReadOnlyList<Vector3>> legacy =
            Pm4Stage1ReconstructionProbe.CutLegacy([floor], cutters);

        Assert.Equal(legacy.Count, fast.Count);
        for (int i = 0; i < legacy.Count; i++)
        {
            Assert.Equal(legacy[i].Count, fast[i].Count);
            for (int k = 0; k < legacy[i].Count; k++)
            {
                Assert.Equal(legacy[i][k].X, fast[i][k].X, 5);
                Assert.Equal(legacy[i][k].Y, fast[i][k].Y, 5);
                Assert.Equal(legacy[i][k].Z, fast[i][k].Z, 5);
            }
        }
        Assert.True(tests < cutters.Count); // the far cutter was excluded by the index
    }

    [Fact]
    public void ReconstructWithoutCutSkipsCutStep()
    {
        var groups = new[]
        {
            new Pm4Stage1GroupTriangles(0,
                [.. QuadTriangles(0, 0, 0, 4, 0), .. QuadTriangles(0, 10, 0, 4, 0)]),
            new Pm4Stage1GroupTriangles(1,
                [.. QuadTriangles(1, 1, 1, 2, 0.5f), .. QuadTriangles(1, 11, 1, 2, 0.5f)]),
        };

        Pm4Stage1ReconstructionResult withCut =
            Pm4Stage1ReconstructionProbe.Reconstruct(groups, applyCut: true);
        Pm4Stage1ReconstructionResult withoutCut =
            Pm4Stage1ReconstructionProbe.Reconstruct(groups, applyCut: false);

        Assert.True(withCut.CutterTests > 0);
        Assert.Equal(0, withoutCut.CutterTests);
        Assert.Equal(withoutCut.PolygonsAfterMerge, withoutCut.PolygonsAfterCut);
        Assert.True(TotalArea(withCut.Rings) < TotalArea(withoutCut.Rings));
    }

    [Fact]
    public void SinglePlacementFilterSelectsModelsWithExactlyOnePlacement()
    {
        var placements = new[]
        {
            Placement("world/wmo/a/a.wmo", 0),
            Placement("world/wmo/b/b.wmo", 1),
            Placement("world/wmo/b/b.wmo", 2),
            Placement("world/wmo/c/c.wmo", 3),
        };

        IReadOnlyList<string> selected =
            Pm4Stage1ReconstructionProbe.SelectSinglePlacementModels(placements);

        Assert.Equal(new[] { "world/wmo/a/a.wmo", "world/wmo/c/c.wmo" }, selected);
    }

    [Fact]
    public void FixtureDiagnosticsReportsCornerAndAreaHistograms()
    {
        IReadOnlyList<Vector3> quad = Quad(0, 0, 4, 0);
        IReadOnlyList<Vector3> triangle = Tri((10, 0, 0), (12, 0, 0), (10, 2, 0));
        var reconstructed = new Dictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>>
        {
            ["a"] = [quad, triangle],
        };
        var pm4 = new Dictionary<string, IReadOnlyList<Pm4GeneratorStageRing>>
        {
            ["a"] = [Ring(quad), Ring(triangle)],
        };

        Pm4Stage1FixtureDiagnostics diagnostics =
            Pm4Stage1ReconstructionProbe.BuildFixtureDiagnostics(
                reconstructed, pm4, singlePlacementModels: 1);

        Assert.Equal(1, diagnostics.SinglePlacementModels);
        Assert.Equal(1, diagnostics.ModelsCompared);
        Assert.Equal(2, diagnostics.ReconstructedRings);
        Assert.Equal(2, diagnostics.Pm4Rings);
        Assert.Equal(1, diagnostics.ReconstructedCornerHistogram[0]); // 3 corners
        Assert.Equal(1, diagnostics.ReconstructedCornerHistogram[1]); // 4 corners
        Assert.Equal(1, diagnostics.Pm4CornerHistogram[0]);
        Assert.Equal(1, diagnostics.Pm4CornerHistogram[1]);
        Assert.Equal(1, diagnostics.ReconstructedAreaHistogram[3]); // 2 yd^2 -> <10
        Assert.Equal(1, diagnostics.ReconstructedAreaHistogram[4]); // 16 yd^2 -> <100
        Assert.Equal(0.0, diagnostics.CentroidOffsetLength, 6);
    }

    [Fact]
    public void FixtureDiagnosticsDetectsConstantCentroidOffset()
    {
        var reconstructed = new Dictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>>
        {
            ["a"] = [Quad(5, 0, 4, 0)],
        };
        var pm4 = new Dictionary<string, IReadOnlyList<Pm4GeneratorStageRing>>
        {
            ["a"] = [Ring(Quad(0, 0, 4, 0))],
        };

        Pm4Stage1FixtureDiagnostics diagnostics =
            Pm4Stage1ReconstructionProbe.BuildFixtureDiagnostics(reconstructed, pm4);

        Assert.Equal(5.0, diagnostics.CentroidOffsetX, 5);
        Assert.Equal(0.0, diagnostics.CentroidOffsetY, 5);
        Assert.Equal(5.0, diagnostics.CentroidOffsetLength, 5);
    }

    [Fact]
    public void ToPlacementCoordinatesRoundTripsModelCoordinates()
    {
        var position = new Vector3(100, 200, 30);
        var rotation = new Vector3(0.1f, 0.2f, 0.3f);
        var placement = new Vector3(105, 203, 31);

        Vector3 model = Pm4GeneratorStageProbe.ToModelCoordinates(
            placement, position, rotation, Pm4GeneratorStageTransform.Generator);
        Vector3 back = Pm4Stage1ReconstructionProbe.ToPlacementCoordinates(
            model, position, rotation, Pm4GeneratorStageTransform.Generator);

        Assert.Equal(placement.X, back.X, 3);
        Assert.Equal(placement.Y, back.Y, 3);
        Assert.Equal(placement.Z, back.Z, 3);
    }

    [Fact]
    public void AuthorityFaceRuleRequiresUpwardCollisionFace()
    {
        Assert.True(Pm4Stage1ReconstructionProbe.IsWalkableFace(
            0x08, new Vector3(0, 0, 0), new Vector3(2, 0, 0), new Vector3(0, 2, 0),
            Pm4Stage1FaceRule.Authority));
        Assert.False(Pm4Stage1ReconstructionProbe.IsWalkableFace(
            0x08, new Vector3(0, 0, 0), new Vector3(2, 0, 0), new Vector3(0, 0, 2),
            Pm4Stage1FaceRule.Authority));
        Assert.False(Pm4Stage1ReconstructionProbe.IsWalkableFace(
            0x20, new Vector3(0, 0, 0), new Vector3(2, 0, 0), new Vector3(0, 2, 0),
            Pm4Stage1FaceRule.Authority));
        Assert.False(Pm4Stage1ReconstructionProbe.IsWalkableFace(
            0x0C, new Vector3(0, 0, 0), new Vector3(2, 0, 0), new Vector3(0, 2, 0),
            Pm4Stage1FaceRule.Authority));
    }

    [Fact]
    public void ExactFaceRuleRequiresCollidableAndWalkable()
    {
        Vector3 a = new(0, 0, 0), b = new(2, 0, 0), c = new(0, 2, 0); // normal +Z
        Vector3 wall = new(0, 0, 2); // normal -Y, vertical

        // F_COLLISION (0x08), upward -> selected.
        Assert.True(Pm4Stage1ReconstructionProbe.IsWalkableFace(
            0x08, a, b, c, Pm4Stage1FaceRule.Exact));
        // F_RENDER (0x20) without 0x04, upward -> selected. The phase-2O authority arm dropped this.
        Assert.True(Pm4Stage1ReconstructionProbe.IsWalkableFace(
            0x20, a, b, c, Pm4Stage1FaceRule.Exact));
        // F_RENDER with no-collide (0x04) -> excluded by the collidable predicate.
        Assert.False(Pm4Stage1ReconstructionProbe.IsWalkableFace(
            0x24, a, b, c, Pm4Stage1FaceRule.Exact));
        // Collision bit wins over 0x04, as in Pm4Generator.IsWmoCollidableFace.
        Assert.True(Pm4Stage1ReconstructionProbe.IsWalkableFace(
            0x0C, a, b, c, Pm4Stage1FaceRule.Exact));
        // Collidable but vertical -> excluded by the separate walkable filter.
        Assert.False(Pm4Stage1ReconstructionProbe.IsWalkableFace(
            0x08, a, b, wall, Pm4Stage1FaceRule.Exact));
        Assert.False(Pm4Stage1ReconstructionProbe.IsWalkableFace(
            0x20, a, b, wall, Pm4Stage1FaceRule.Exact));
        // Not collidable at all.
        Assert.False(Pm4Stage1ReconstructionProbe.IsWalkableFace(
            0x00, a, b, c, Pm4Stage1FaceRule.Exact));
    }

    [Fact]
    public void CollidableOnlyRuleMatchesCurrentRule()
    {
        Vector3 a = new(0, 0, 0), b = new(2, 0, 0), c = new(0, 2, 0);
        foreach (byte flags in new byte[] { 0x00, 0x04, 0x08, 0x0C, 0x20, 0x24, 0x28, 0x2C })
        {
            bool expected = Pm4Stage1ReconstructionProbe.IsWalkableFace(flags);
            Assert.Equal(expected, Pm4Stage1ReconstructionProbe.IsWalkableFace(
                flags, a, b, c, Pm4Stage1FaceRule.CollidableOnly));
            Assert.Equal(expected, Pm4Stage1ReconstructionProbe.IsWalkableFace(
                flags, a, b, c, Pm4Stage1FaceRule.Current));
        }
    }

    [Fact]
    public void WalkableFilterUsesUnitNormalZThreshold()
    {
        Assert.Equal(0.6, Pm4Stage1ReconstructionProbe.WalkableNormalZ, 6);
        Vector3 a = Vector3.Zero, b = new(1, 0, 0);
        // normal (0,-4,3): z/len = 3/5 = 0.6 exactly -> walkable boundary.
        Assert.True(Pm4Stage1ReconstructionProbe.IsWalkableNormal(a, b, new Vector3(0, 3, 4)));
        // normal (0,-3,4): z/len = 4/5 = 0.8 -> walkable.
        Assert.True(Pm4Stage1ReconstructionProbe.IsWalkableNormal(a, b, new Vector3(0, 4, 3)));
        // normal (0,-5,1): z/len = 1/sqrt(26) = 0.196 -> steep, not walkable.
        Assert.False(Pm4Stage1ReconstructionProbe.IsWalkableNormal(a, b, new Vector3(0, 1, 5)));
        // Degenerate face -> not walkable.
        Assert.False(Pm4Stage1ReconstructionProbe.IsWalkableNormal(a, b, new Vector3(2, 0, 0)));
    }

    [Fact]
    public void PerModelTranslationFitCollapsesCentroidOffset()
    {
        var reconstructed = new Dictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>>
        {
            ["a"] = [Quad(5, 0, 4, 0)],
        };
        var pm4 = new Dictionary<string, IReadOnlyList<Pm4GeneratorStageRing>>
        {
            ["a"] = [Ring(Quad(0, 0, 4, 0))],
        };

        Pm4Stage1TransformFitSummary fit =
            Pm4Stage1ReconstructionProbe.BuildTransformFit(reconstructed, pm4);

        Assert.Equal(1, fit.ModelsFitted);
        Assert.Equal(1, fit.Denominator);
        Assert.Equal(-5.0, fit.MeanOffsetX, 4);
        Assert.Equal(5.0, fit.MeanOffsetLength, 4);
        Assert.Equal(0.0, fit.OffsetSpreadLength, 4);
        Assert.Equal(0, fit.NearMatchesBefore);
        Assert.Equal(1, fit.NearMatchesAfterTranslation);
    }

    [Fact]
    public void PerModelYawFitRecoversRotation()
    {
        IReadOnlyList<Vector3> t1 = Tri((0, 0, 0), (4, 0, 0), (0, 2, 0));
        IReadOnlyList<Vector3> t2 = Tri((10, 0, 0), (14, 0, 0), (10, 2, 0));
        IReadOnlyList<Vector3> t3 = Tri((0, 10, 0), (4, 10, 0), (0, 12, 0));
        var reconstructed = new Dictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>>
        {
            ["a"] = [t1, t2, t3],
        };
        var pm4 = new Dictionary<string, IReadOnlyList<Pm4GeneratorStageRing>>
        {
            ["a"] = [Ring(RotateZ(t1, 90)), Ring(RotateZ(t2, 90)), Ring(RotateZ(t3, 90))],
        };

        Pm4Stage1TransformFitSummary fit =
            Pm4Stage1ReconstructionProbe.BuildTransformFit(reconstructed, pm4);

        Assert.Equal(1, fit.ModelsFitted);
        Assert.Equal(3, fit.Denominator);
        Assert.True(fit.ResidualAfterTranslationAndYaw < fit.ResidualAfterTranslation,
            $"yaw residual {fit.ResidualAfterTranslationAndYaw} should beat translation-only {fit.ResidualAfterTranslation}");
        Assert.Equal(3, fit.NearMatchesAfterTranslationAndYaw);
    }

    [Fact]
    public void AnalyzeIncludesFixtureDiagnostics()
    {
        IReadOnlyList<Vector3> square = Quad(0, 0, 4, 0);
        var reconstructed = new Dictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>>
        {
            ["a"] = [square],
        };
        var pm4 = new Dictionary<string, IReadOnlyList<Pm4GeneratorStageRing>>
        {
            ["a"] = [Ring(square)],
        };

        Pm4Stage1Report report = Pm4Stage1ReconstructionProbe.Analyze(reconstructed, pm4);

        Assert.NotNull(report.Diagnostics);
        Assert.Equal(1, report.Diagnostics!.ModelsCompared);
        Assert.Equal(1, report.Diagnostics.ReconstructedRings);
    }

    [Fact]
    public void ShapeAuditClassifiesOverMergeByContainment()
    {
        IReadOnlyList<Vector3> reconstructed = Quad(0, 0, 8, 0); // area 64
        IReadOnlyList<Vector3> pm4 = Quad(0, 0, 4, 0); // area 16, inside the reconstructed ring

        Pm4Stage1ShapeClass shape = Pm4Stage1ReconstructionProbe.ClassifyRingShape(
            reconstructed, pm4, [pm4], reconstructedRingsSharingPm4Ring: 1);

        Assert.Equal(Pm4Stage1ShapeClass.OverMerge, shape);
    }

    [Fact]
    public void ShapeAuditClassifiesOverMergeByCoverage()
    {
        IReadOnlyList<Vector3> reconstructed = Quad(0, 0, 4, 0); // area 16
        IReadOnlyList<Vector3> first = Quad(0, 0, 3.4f, 0); // area 11.56, ratio 1.38 < 1.5
        IReadOnlyList<Vector3> second = Quad(0.5f, 0.5f, 3.4f, 0); // centroid inside the reconstructed ring

        Pm4Stage1ShapeClass shape = Pm4Stage1ReconstructionProbe.ClassifyRingShape(
            reconstructed, first, [first, second], reconstructedRingsSharingPm4Ring: 1);

        Assert.Equal(Pm4Stage1ShapeClass.OverMerge, shape);
    }

    [Fact]
    public void ShapeAuditClassifiesUnderMerge()
    {
        IReadOnlyList<Vector3> reconstructed = Quad(0, 0, 2, 0); // area 4
        IReadOnlyList<Vector3> pm4 = Quad(0, 0, 4, 0); // area 16

        Pm4Stage1ShapeClass shape = Pm4Stage1ReconstructionProbe.ClassifyRingShape(
            reconstructed, pm4, [pm4], reconstructedRingsSharingPm4Ring: 2);

        Assert.Equal(Pm4Stage1ShapeClass.UnderMerge, shape);
    }

    [Fact]
    public void ShapeAuditClassifiesCutRemainder()
    {
        IReadOnlyList<Vector3> reconstructed = Quad(0, 0, 2, 0); // area 4, three corners on the PM4 boundary
        IReadOnlyList<Vector3> pm4 = Quad(0, 0, 4, 0); // area 16

        Pm4Stage1ShapeClass shape = Pm4Stage1ReconstructionProbe.ClassifyRingShape(
            reconstructed, pm4, [pm4], reconstructedRingsSharingPm4Ring: 1);

        Assert.Equal(Pm4Stage1ShapeClass.CutRemainder, shape);
    }

    [Fact]
    public void ShapeAuditClassifiesStage2Alteration()
    {
        IReadOnlyList<Vector3> reconstructed = Quad(0.5f, 0, 4, 0); // same corner count, shifted 0.5 yd
        IReadOnlyList<Vector3> pm4 = Quad(0, 0, 4, 0);

        Pm4Stage1ShapeClass shape = Pm4Stage1ReconstructionProbe.ClassifyRingShape(
            reconstructed, pm4, [pm4], reconstructedRingsSharingPm4Ring: 1);

        Assert.Equal(Pm4Stage1ShapeClass.Stage2Alteration, shape);
    }

    [Fact]
    public void ShapeAuditClassifiesUnclassified()
    {
        IReadOnlyList<Vector3> reconstructed = Tri((1, 1, 0), (2, 1, 0), (1, 2, 0)); // interior, 3 corners
        IReadOnlyList<Vector3> pm4 = Quad(0, 0, 4, 0); // 4 corners, area 16

        Pm4Stage1ShapeClass shape = Pm4Stage1ReconstructionProbe.ClassifyRingShape(
            reconstructed, pm4, [pm4], reconstructedRingsSharingPm4Ring: 1);

        Assert.Equal(Pm4Stage1ShapeClass.Unclassified, shape);
    }

    [Fact]
    public void ShapeAuditMatchingControlIsNotBucketed()
    {
        IReadOnlyList<Vector3> square = Quad(0, 0, 4, 0);
        var reconstructed = new Dictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>>
        {
            ["a"] = [square],
        };
        var pm4 = new Dictionary<string, IReadOnlyList<Pm4GeneratorStageRing>>
        {
            ["a"] = [Ring(square)],
        };

        Pm4Stage1ShapeAudit audit = Pm4Stage1ReconstructionProbe.BuildShapeAudit(reconstructed, pm4);

        Assert.Equal(1, audit.ModelsAudited);
        Assert.Equal(0, audit.NonMatchingRings);
        Assert.Equal(1, audit.MatchingRings);
        Assert.Equal(1, audit.MatchingControlMatches);
        Assert.Equal(0, audit.MatchingControl.Total);
    }

    [Fact]
    public void ShapeAuditShuffledControlDoesNotMatch()
    {
        var reconstructed = new Dictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>>
        {
            ["a"] = [Quad(0, 0, 4, 0)],
            ["b"] = [Quad(100, 0, 4, 0)],
        };
        var pm4 = new Dictionary<string, IReadOnlyList<Pm4GeneratorStageRing>>
        {
            ["a"] = [Ring(Quad(0, 0, 4, 0))],
            ["b"] = [Ring(Quad(100, 0, 4, 0))],
        };

        Pm4Stage1ShapeAudit audit = Pm4Stage1ReconstructionProbe.BuildShapeAudit(reconstructed, pm4);

        Assert.Equal(2, audit.ShuffledRings);
        Assert.Equal(0, audit.ShuffledMatches);
    }

    [Fact]
    public void ShapeAuditCountsOverMergeInModel()
    {
        var reconstructed = new Dictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>>
        {
            ["a"] = [Quad(0, 0, 8, 0)],
        };
        var pm4 = new Dictionary<string, IReadOnlyList<Pm4GeneratorStageRing>>
        {
            ["a"] = [Ring(Quad(0, 0, 4, 0))],
        };

        Pm4Stage1ShapeAudit audit = Pm4Stage1ReconstructionProbe.BuildShapeAudit(reconstructed, pm4);

        Assert.Equal(1, audit.NonMatchingRings);
        Assert.Equal(1, audit.NonMatching.OverMerge);
        Assert.Single(audit.Examples);
        Assert.Equal(Pm4Stage1ShapeClass.OverMerge, audit.Examples[0].Class);
    }

    [Fact]
    public void RingSetAlignmentClassifiesOverMergeUnionOfTwoPm4Rings()
    {
        // One reconstructed ring is exactly the union of two PM4 rings.
        var reconstructed = new Dictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>>
        {
            ["a"] = [Rect(0, 0, 8, 4, 0)],
        };
        var pm4 = new Dictionary<string, IReadOnlyList<Pm4GeneratorStageRing>>
        {
            ["a"] = [Ring(Rect(0, 0, 4, 4, 0)), Ring(Rect(4, 0, 4, 4, 0))],
        };

        Pm4Stage1RingSetAlignment audit =
            Pm4Stage1ReconstructionProbe.BuildRingSetAlignment(reconstructed, pm4);

        Assert.Equal(1, audit.NonMatchingRings);
        Assert.Equal(1, audit.NonMatching.OverMerge);
        Assert.Equal(0, audit.NonMatching.UnderMerge);
        Assert.Equal(0, audit.NonMatching.CutRemainder);
        Assert.Equal(0, audit.NonMatching.Stage2Alteration);
        Assert.Equal(0, audit.NonMatching.Unclassified);
    }

    [Fact]
    public void RingSetAlignmentClassifiesUnderMergeUnionOfTwoReconstructedRings()
    {
        // One PM4 ring is exactly the union of two reconstructed rings.
        var reconstructed = new Dictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>>
        {
            ["a"] = [Rect(0, 0, 4, 4, 0), Rect(4, 0, 4, 4, 0)],
        };
        var pm4 = new Dictionary<string, IReadOnlyList<Pm4GeneratorStageRing>>
        {
            ["a"] = [Ring(Rect(0, 0, 8, 4, 0))],
        };

        Pm4Stage1RingSetAlignment audit =
            Pm4Stage1ReconstructionProbe.BuildRingSetAlignment(reconstructed, pm4);

        Assert.Equal(2, audit.NonMatchingRings);
        Assert.Equal(2, audit.NonMatching.UnderMerge);
        Assert.Equal(0, audit.NonMatching.OverMerge);
        Assert.Equal(0, audit.NonMatching.CutRemainder);
        Assert.Equal(0, audit.NonMatching.Stage2Alteration);
        Assert.Equal(0, audit.NonMatching.Unclassified);
    }

    [Fact]
    public void RingSetAlignmentClassifiesCutRemainderSubset()
    {
        // The reconstructed ring is a strict subset of the PM4 ring.
        var reconstructed = new Dictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>>
        {
            ["a"] = [Rect(0, 0, 4, 4, 0)],
        };
        var pm4 = new Dictionary<string, IReadOnlyList<Pm4GeneratorStageRing>>
        {
            ["a"] = [Ring(Rect(0, 0, 8, 4, 0))],
        };

        Pm4Stage1RingSetAlignment audit =
            Pm4Stage1ReconstructionProbe.BuildRingSetAlignment(reconstructed, pm4);

        Assert.Equal(1, audit.NonMatchingRings);
        Assert.Equal(1, audit.NonMatching.CutRemainder);
        Assert.Equal(0, audit.NonMatching.OverMerge);
        Assert.Equal(0, audit.NonMatching.UnderMerge);
        Assert.Equal(0, audit.NonMatching.Stage2Alteration);
        Assert.Equal(0, audit.NonMatching.Unclassified);
    }

    [Fact]
    public void RingSetAlignmentClassifiesStage2Shifted()
    {
        // Same corner count, high two-way overlap, shifted beyond the near tolerance.
        var reconstructed = new Dictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>>
        {
            ["a"] = [Quad(0.5f, 0, 4, 0)],
        };
        var pm4 = new Dictionary<string, IReadOnlyList<Pm4GeneratorStageRing>>
        {
            ["a"] = [Ring(Quad(0, 0, 4, 0))],
        };

        Pm4Stage1RingSetAlignment audit =
            Pm4Stage1ReconstructionProbe.BuildRingSetAlignment(reconstructed, pm4);

        Assert.Equal(1, audit.NonMatchingRings);
        Assert.Equal(1, audit.NonMatching.Stage2Alteration);
        Assert.Equal(0, audit.NonMatching.OverMerge);
        Assert.Equal(0, audit.NonMatching.UnderMerge);
        Assert.Equal(0, audit.NonMatching.CutRemainder);
        Assert.Equal(0, audit.NonMatching.Unclassified);
    }

    [Fact]
    public void RingSetAlignmentClassifiesUnclassifiedPartialOverlap()
    {
        // Partial overlap: neither ring covers the other, so no class applies.
        var reconstructed = new Dictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>>
        {
            ["a"] = [Quad(0, 0, 4, 0)],
        };
        var pm4 = new Dictionary<string, IReadOnlyList<Pm4GeneratorStageRing>>
        {
            ["a"] = [Ring(Quad(2, 2, 4, 0))],
        };

        Pm4Stage1RingSetAlignment audit =
            Pm4Stage1ReconstructionProbe.BuildRingSetAlignment(reconstructed, pm4);

        Assert.Equal(1, audit.NonMatchingRings);
        Assert.Equal(1, audit.NonMatching.Unclassified);
        Assert.Equal(0, audit.NonMatching.OverMerge);
        Assert.Equal(0, audit.NonMatching.UnderMerge);
        Assert.Equal(0, audit.NonMatching.CutRemainder);
        Assert.Equal(0, audit.NonMatching.Stage2Alteration);
    }

    [Fact]
    public void RingSetAlignmentMatchingControlIsNotBucketed()
    {
        IReadOnlyList<Vector3> square = Quad(0, 0, 4, 0);
        var reconstructed = new Dictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>>
        {
            ["a"] = [square],
        };
        var pm4 = new Dictionary<string, IReadOnlyList<Pm4GeneratorStageRing>>
        {
            ["a"] = [Ring(square)],
        };

        Pm4Stage1RingSetAlignment audit =
            Pm4Stage1ReconstructionProbe.BuildRingSetAlignment(reconstructed, pm4);

        Assert.Equal(1, audit.ModelsAudited);
        Assert.Equal(0, audit.NonMatchingRings);
        Assert.Equal(1, audit.MatchingRings);
        Assert.Equal(1, audit.MatchingControlMatches);
        Assert.Equal(0, audit.MatchingControl.Total);
    }

    [Fact]
    public void RingSetAlignmentShuffledControlDoesNotMatch()
    {
        var reconstructed = new Dictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>>
        {
            ["a"] = [Quad(0, 0, 4, 0)],
            ["b"] = [Quad(100, 0, 4, 0)],
        };
        var pm4 = new Dictionary<string, IReadOnlyList<Pm4GeneratorStageRing>>
        {
            ["a"] = [Ring(Quad(0, 0, 4, 0))],
            ["b"] = [Ring(Quad(100, 0, 4, 0))],
        };

        Pm4Stage1RingSetAlignment audit =
            Pm4Stage1ReconstructionProbe.BuildRingSetAlignment(reconstructed, pm4);

        Assert.Equal(2, audit.ShuffledRings);
        Assert.Equal(0, audit.ShuffledMatches);
    }

    [Fact]
    public void RingSetRefinedClassifiesTinyRingInHugeRingAsContainmentArtifact()
    {
        // 0.16 yd^2 ring wholly inside a 2,304 yd^2 PM4 ring: ratio 0.00007, no boundary contact.
        var reconstructed = new Dictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>>
        {
            ["a"] = [Quad(20, 20, 0.4f, 0)],
        };
        var pm4 = new Dictionary<string, IReadOnlyList<Pm4GeneratorStageRing>>
        {
            ["a"] = [Ring(Quad(0, 0, 48, 0))],
        };

        Pm4Stage1RingSetRefinement audit =
            Pm4Stage1ReconstructionProbe.BuildRingSetRefinedAlignment(reconstructed, pm4);

        Assert.Equal(1, audit.NonMatchingRings);
        Assert.Equal(1, audit.NonMatching.ContainmentArtifact);
        Assert.Equal(0, audit.NonMatching.CutRemainder);
        Assert.Equal(0, audit.NonMatching.OverMerge);
        Assert.Equal(0, audit.NonMatching.UnderMerge);
        Assert.Equal(0, audit.NonMatching.Stage2Alteration);
        Assert.Equal(0, audit.NonMatching.Unclassified);
        Assert.Equal(1, audit.CutCandidates);
        Assert.Equal(0, audit.TwoWayOverlapPass);
        Assert.Equal(1, audit.TwoWayOverlapFail);
        Assert.Equal(0, audit.BoundaryContactPass);
        Assert.Equal(1, audit.BoundaryContactFail);
    }

    [Fact]
    public void RingSetRefinedClassifiesGenuineBoundaryCutAsCutRemainder()
    {
        // Half-area fragment sharing three PM4 boundary corners: a genuine cut remainder.
        var reconstructed = new Dictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>>
        {
            ["a"] = [Rect(0, 0, 4, 4, 0)],
        };
        var pm4 = new Dictionary<string, IReadOnlyList<Pm4GeneratorStageRing>>
        {
            ["a"] = [Ring(Rect(0, 0, 8, 4, 0))],
        };

        Pm4Stage1RingSetRefinement audit =
            Pm4Stage1ReconstructionProbe.BuildRingSetRefinedAlignment(reconstructed, pm4);

        Assert.Equal(1, audit.NonMatchingRings);
        Assert.Equal(1, audit.NonMatching.CutRemainder);
        Assert.Equal(0, audit.NonMatching.ContainmentArtifact);
        Assert.Equal(1, audit.CutCandidates);
        Assert.Equal(1, audit.TwoWayOverlapPass);
        Assert.Equal(0, audit.TwoWayOverlapFail);
        Assert.Equal(1, audit.BoundaryContactPass);
        Assert.Equal(0, audit.BoundaryContactFail);
    }

    [Fact]
    public void RingSetRefinedTwoWayOverlapGuardPassesForHalfAreaFragment()
    {
        // min/max area ratio = 0.5, well above the 0.1 containment threshold.
        var reconstructed = new Dictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>>
        {
            ["a"] = [Rect(0, 0, 4, 4, 0)],
        };
        var pm4 = new Dictionary<string, IReadOnlyList<Pm4GeneratorStageRing>>
        {
            ["a"] = [Ring(Rect(0, 0, 8, 4, 0))],
        };

        Pm4Stage1RingSetRefinement audit =
            Pm4Stage1ReconstructionProbe.BuildRingSetRefinedAlignment(reconstructed, pm4);

        Assert.Equal(1, audit.TwoWayOverlapPass);
        Assert.Equal(0, audit.TwoWayOverlapFail);
    }

    [Fact]
    public void RingSetRefinedBoundaryContactGuardFailsForInteriorRing()
    {
        // Area ratio 16/64 = 0.25 passes the two-way guard, but the ring is interior to the PM4
        // ring: no corner is on the boundary, so it is a containment artifact, not a cut.
        var reconstructed = new Dictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>>
        {
            ["a"] = [Rect(2, 2, 4, 4, 0)],
        };
        var pm4 = new Dictionary<string, IReadOnlyList<Pm4GeneratorStageRing>>
        {
            ["a"] = [Ring(Rect(0, 0, 8, 8, 0))],
        };

        Pm4Stage1RingSetRefinement audit =
            Pm4Stage1ReconstructionProbe.BuildRingSetRefinedAlignment(reconstructed, pm4);

        Assert.Equal(1, audit.NonMatchingRings);
        Assert.Equal(1, audit.NonMatching.ContainmentArtifact);
        Assert.Equal(0, audit.NonMatching.CutRemainder);
        Assert.Equal(1, audit.TwoWayOverlapPass);
        Assert.Equal(0, audit.TwoWayOverlapFail);
        Assert.Equal(0, audit.BoundaryContactPass);
        Assert.Equal(1, audit.BoundaryContactFail);
    }

    [Fact]
    public void RingSetRefinedKeepsOverMergeAndUnderMergeUnchanged()
    {
        var overMergeReconstructed = new Dictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>>
        {
            ["a"] = [Rect(0, 0, 8, 4, 0)],
        };
        var overMergePm4 = new Dictionary<string, IReadOnlyList<Pm4GeneratorStageRing>>
        {
            ["a"] = [Ring(Rect(0, 0, 4, 4, 0)), Ring(Rect(4, 0, 4, 4, 0))],
        };
        Pm4Stage1RingSetRefinement overMerge =
            Pm4Stage1ReconstructionProbe.BuildRingSetRefinedAlignment(overMergeReconstructed, overMergePm4);
        Assert.Equal(1, overMerge.NonMatching.OverMerge);
        Assert.Equal(0, overMerge.NonMatching.ContainmentArtifact);

        var underMergeReconstructed = new Dictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>>
        {
            ["a"] = [Rect(0, 0, 4, 4, 0), Rect(4, 0, 4, 4, 0)],
        };
        var underMergePm4 = new Dictionary<string, IReadOnlyList<Pm4GeneratorStageRing>>
        {
            ["a"] = [Ring(Rect(0, 0, 8, 4, 0))],
        };
        Pm4Stage1RingSetRefinement underMerge =
            Pm4Stage1ReconstructionProbe.BuildRingSetRefinedAlignment(underMergeReconstructed, underMergePm4);
        Assert.Equal(2, underMerge.NonMatching.UnderMerge);
        Assert.Equal(0, underMerge.NonMatching.ContainmentArtifact);
    }

    [Fact]
    public void RingSetRefinedMatchingControlIsNotBucketed()
    {
        IReadOnlyList<Vector3> square = Quad(0, 0, 4, 0);
        var reconstructed = new Dictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>>
        {
            ["a"] = [square],
        };
        var pm4 = new Dictionary<string, IReadOnlyList<Pm4GeneratorStageRing>>
        {
            ["a"] = [Ring(square)],
        };

        Pm4Stage1RingSetRefinement audit =
            Pm4Stage1ReconstructionProbe.BuildRingSetRefinedAlignment(reconstructed, pm4);

        Assert.Equal(1, audit.ModelsAudited);
        Assert.Equal(0, audit.NonMatchingRings);
        Assert.Equal(1, audit.MatchingRings);
        Assert.Equal(1, audit.MatchingControlMatches);
        Assert.Equal(0, audit.NonMatching.Total);
        Assert.Equal(0, audit.MatchingControl.Total);
    }

    [Fact]
    public void RingSetRefinedShuffledControlDoesNotMatch()
    {
        var reconstructed = new Dictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>>
        {
            ["a"] = [Quad(0, 0, 4, 0)],
            ["b"] = [Quad(100, 0, 4, 0)],
        };
        var pm4 = new Dictionary<string, IReadOnlyList<Pm4GeneratorStageRing>>
        {
            ["a"] = [Ring(Quad(0, 0, 4, 0))],
            ["b"] = [Ring(Quad(100, 0, 4, 0))],
        };

        Pm4Stage1RingSetRefinement audit =
            Pm4Stage1ReconstructionProbe.BuildRingSetRefinedAlignment(reconstructed, pm4);

        Assert.Equal(2, audit.ShuffledRings);
        Assert.Equal(0, audit.ShuffledMatches);
    }

    private static Pm4GeneratorStagePlacement Placement(string model, int index)
        => new(index, "0_0", 0, 0, index, model, index,
            Vector3.Zero, Vector3.Zero, Vector3.Zero, Vector3.Zero);

    private static Pm4Stage1Triangle[] QuadTriangles(int group, float x, float y, float size, float z)
        =>
        [
            new(group, new(x, y, z), new(x + size, y, z), new(x, y + size, z), 0x08),
            new(group, new(x + size, y, z), new(x + size, y + size, z), new(x, y + size, z), 0x08),
        ];

    private static double TotalArea(IReadOnlyList<IReadOnlyList<Vector3>> rings)
        => rings.Sum(static r => Math.Abs(Pm4GeneratorStageProbe.SignedArea(r)));

    private sealed class FakeArchiveCatalog : IArchiveCatalog
    {
        private readonly Dictionary<string, byte[]> _files = new(StringComparer.OrdinalIgnoreCase);

        public FakeArchiveCatalog(params (string Path, byte[] Bytes)[] files)
        {
            foreach ((string path, byte[] bytes) in files)
                _files[Normalize(path)] = bytes;
        }

        public bool FileExists(string virtualPath) => _files.ContainsKey(Normalize(virtualPath));

        public byte[]? ReadFile(string virtualPath)
            => _files.TryGetValue(Normalize(virtualPath), out byte[]? bytes) ? bytes : null;

        public void LoadArchives(IEnumerable<string> searchPaths) { }

        public void LoadListfile(string path) { }

        public void LoadListfileEntries(IEnumerable<string> entries) { }

        public IReadOnlyList<string> ExtractInternalListfiles() => _files.Keys.ToArray();

        public IReadOnlyList<string> GetAllKnownFiles() => _files.Keys.ToArray();

        public void Dispose() { }

        private static string Normalize(string path) => path.Replace('\\', '/').ToLowerInvariant();
    }

    private static byte[] BuildGroupBytes(bool reversed = false)
    {
        var mopy = new byte[8];
        mopy[0] = 0x08;
        mopy[4] = 0x08;
        var movi = new byte[12];
        WriteUInt16(movi, 0, 0); WriteUInt16(movi, 2, 1); WriteUInt16(movi, 4, 2);
        WriteUInt16(movi, 6, 0); WriteUInt16(movi, 8, 2); WriteUInt16(movi, 10, 3);
        var movt = new byte[48];
        WriteSingle(movt, 0, 0); WriteSingle(movt, 4, 0); WriteSingle(movt, 8, 0);
        WriteSingle(movt, 12, 2); WriteSingle(movt, 16, 0); WriteSingle(movt, 20, 0);
        WriteSingle(movt, 24, 2); WriteSingle(movt, 28, 2); WriteSingle(movt, 32, 0);
        WriteSingle(movt, 36, 0); WriteSingle(movt, 40, 2); WriteSingle(movt, 44, 0);

        using var mogpStream = new MemoryStream();
        using var mogpWriter = new BinaryWriter(mogpStream);
        mogpWriter.Write(new byte[0x38]); // group header pad; subchunks start at 0x38
        WriteChunk(mogpWriter, "MOPY", mopy, reversed);
        WriteChunk(mogpWriter, "MOVI", movi, reversed);
        WriteChunk(mogpWriter, "MOVT", movt, reversed);
        mogpWriter.Flush();
        byte[] mogp = mogpStream.ToArray();

        using var stream = new MemoryStream();
        using var writer = new BinaryWriter(stream);
        WriteChunk(writer, "MVER", BitConverter.GetBytes(14), reversed);
        WriteChunk(writer, "MOGP", mogp, reversed);
        writer.Flush();
        return stream.ToArray();
    }

    private static void WriteChunk(BinaryWriter writer, string tag, byte[] data, bool reversed)
    {
        string actual = reversed ? new string(tag.Reverse().ToArray()) : tag;
        writer.Write(System.Text.Encoding.ASCII.GetBytes(actual));
        writer.Write(data.Length);
        writer.Write(data);
    }

    private static void WriteUInt16(byte[] target, int offset, ushort value)
        => System.Buffers.Binary.BinaryPrimitives.WriteUInt16LittleEndian(target.AsSpan(offset, 2), value);

    private static void WriteSingle(byte[] target, int offset, float value)
        => System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(
            target.AsSpan(offset, 4), BitConverter.SingleToInt32Bits(value));

    private static Pm4GeneratorStageRing Ring(IReadOnlyList<Vector3> corners)
        => new("a.pm4", 0, 0, 0, 0, 0, "world/a.wmo", 0, Vector3.Zero, corners,
            Pm4GeneratorStageProbe.SignedArea(corners), false);

    private static IReadOnlyList<Vector3> Tri((double X, double Y, double Z) a,
        (double X, double Y, double Z) b, (double X, double Y, double Z) c)
        => [new((float)a.X, (float)a.Y, (float)a.Z), new((float)b.X, (float)b.Y, (float)b.Z),
            new((float)c.X, (float)c.Y, (float)c.Z)];

    private static Pm4Stage1Triangle TriRecord(float x, float y)
        => new(0, new Vector3(x, y, 0), new Vector3(x + 2, y, 0), new Vector3(x, y + 2, 0), 0x08);

    private static IReadOnlyList<Vector3> Quad(float x, float y, float size, float z)
        =>
        [
            new(x, y, z), new(x + size, y, z),
            new(x + size, y + size, z), new(x, y + size, z),
        ];

    private static IReadOnlyList<Vector3> Rect(float x, float y, float width, float height, float z)
        =>
        [
            new(x, y, z), new(x + width, y, z),
            new(x + width, y + height, z), new(x, y + height, z),
        ];

    private static IReadOnlyList<Vector3> RotateZ(IReadOnlyList<Vector3> ring, double degrees)
    {
        double radians = degrees * Math.PI / 180.0;
        float cos = (float)Math.Cos(radians);
        float sin = (float)Math.Sin(radians);
        var result = new Vector3[ring.Count];
        for (int i = 0; i < ring.Count; i++)
        {
            Vector3 p = ring[i];
            result[i] = new Vector3(p.X * cos - p.Y * sin, p.X * sin + p.Y * cos, p.Z);
        }
        return result;
    }
}
