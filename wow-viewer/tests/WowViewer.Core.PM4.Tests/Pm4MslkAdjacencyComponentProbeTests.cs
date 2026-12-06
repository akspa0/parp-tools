using System.Numerics;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using Xunit;

namespace WowViewer.Core.PM4.Tests;

/// <summary>
/// Synthetic coverage for the Spec 279 Q19 component metrics, union-find logic and controls.
/// These tests exercise arithmetic and classification only; they are not evidence of real-file
/// semantics (see the phase receipt and the measured JSON report).
/// </summary>
public sealed class Pm4MslkAdjacencyComponentProbeTests
{
    [Fact]
    public void CAllIsTautologicalAndFlag1Separates()
    {
        var report = Pm4MslkAdjacencyComponentProbe.Analyze([ThreeSurfaceChain()]);

        Pm4MslkComponentMetric all = Assert.Single(report.ComponentMetrics, m => m.Name == "C_all");
        Assert.Equal(3, all.LinksConsidered);
        Assert.Equal(3, all.SameComponent);
        Assert.Equal(0, all.DifferentComponent);
        Assert.Equal(1.0, all.SameComponentRate, 6);
        Assert.Equal(0.0, all.UnlinkedRate, 6);

        Pm4MslkComponentMetric flag1 = Assert.Single(report.ComponentMetrics, m => m.Name == "C_flag1");
        Assert.Equal(3, flag1.LinksConsidered);
        Assert.Equal(1, flag1.SameComponent);
        Assert.Equal(2, flag1.DifferentComponent);
        Assert.Equal(2.0 / 3.0, flag1.UnlinkedRate, 6);

        Pm4MslkControl definitional = Assert.Single(report.Controls, c => c.Name == "definitional_C_allSameComponent");
        Assert.True(definitional.Passed);
        Assert.Equal(1.0, definitional.Rate, 6);
    }

    [Fact]
    public void UnionFindIsTransitiveAcrossSurfaces()
    {
        // s0 -s1- s2 -s3 is a flag-1 chain; the flag-2 link s0 -> s3 must land in the same
        // component through transitivity, even though that link itself is not a flag-1 edge.
        var msur = new[]
        {
            Surface(0, 2), Surface(2, 1), Surface(3, 1), Surface(0, 0),
        };
        var mslk = new[]
        {
            Local(0x01, 1), Local(0x02, 3), Local(0x01, 2), Local(0x01, 3),
        };
        var input = new Pm4MslkAdjacencyInput("development_00_00.pm4", 0, 0, msur, mslk);

        var report = Pm4MslkAdjacencyComponentProbe.Analyze([input]);
        Pm4MslkComponentMetric flag1 = Assert.Single(report.ComponentMetrics, m => m.Name == "C_flag1");

        Assert.Equal(4, flag1.LinksConsidered);
        Assert.Equal(4, flag1.SameComponent);
        Assert.Equal(0, flag1.DifferentComponent);
        Assert.Equal(0.0, flag1.UnlinkedRate, 6);
    }

    [Fact]
    public void CrossTileOneWayClassificationSeparatesThreeCauses()
    {
        var report = Pm4MslkAdjacencyComponentProbe.Analyze(CrossTileFixture());
        Pm4MslkOneWayClass one = report.OneWay;

        // The target files' own back-links are cross-tile links too (same census as the anomaly sweep).
        Assert.Equal(6, one.CrossTileLinks);
        Assert.Equal(1, one.AbsentTargetFile);
        Assert.Equal(0, one.EmptyTargetFile);
        Assert.Equal(0, one.OutOfRangeRefIndex);
        Assert.Equal(3, one.ReciprocalSweepStyle);
        Assert.Equal(3, one.ReciprocalStrictCrossTile);
        Assert.Equal(2, one.SameEdgeReciprocalAmongStrict);
        Assert.Equal(2, one.PresentTargetNonReciprocal);
        Assert.Equal(1, one.MetricDefinitionTileLevel);
        Assert.Equal(1, one.GenuineAsymmetry);

        Pm4MslkControl crossPositive = Assert.Single(report.Controls, c => c.Name == "positive_crossTileReciprocal");
        Assert.Equal(5, crossPositive.Denominator);
        Assert.Equal(3, crossPositive.Hits);

        Pm4MslkControl localPositive = Assert.Single(report.Controls, c => c.Name == "positive_sameTileReciprocal");
        Assert.Equal(2, localPositive.Denominator);
        Assert.Equal(2, localPositive.Hits);
        Assert.True(localPositive.Passed);

        Pm4MslkControl absentNegative = Assert.Single(report.Controls, c => c.Name == "negative_absentTargetResolved");
        Assert.Equal(1, absentNegative.Denominator);
        Assert.Equal(0, absentNegative.Hits);
        Assert.True(absentNegative.Passed);

        Pm4MslkComponentMetric reciprocal = Assert.Single(report.ComponentMetrics, m => m.Name == "C_reciprocal");
        Assert.Equal(7, reciprocal.LinksConsidered);
        Assert.Equal(1, reciprocal.UnresolvedLinks);
        Assert.True(reciprocal.SameComponent >= 3, $"same={reciprocal.SameComponent}");
        Assert.True(reciprocal.DifferentComponent >= 1, $"different={reciprocal.DifferentComponent}");
    }

    [Fact]
    public void PolygonUnlinkedMatches34Point4AtTileLevel()
    {
        const int surfaces = 125;
        const int unlinked = 43; // 43/125 = 0.344 exactly

        var msur = new Pm4MsurEntry[surfaces];
        var mslk = new List<Pm4MslkEntry>();
        for (int i = 0; i < surfaces; i++)
        {
            if (i < unlinked)
            {
                msur[i] = Surface(0, 0);
            }
            else
            {
                msur[i] = Surface((uint)mslk.Count, 1);
                mslk.Add(Local(0x01, 0));
            }
        }

        var report = Pm4MslkAdjacencyComponentProbe.Analyze([
            new Pm4MslkAdjacencyInput("development_00_00.pm4", 0, 0, msur, mslk.ToArray()),
        ]);

        Assert.Equal(surfaces, report.PolygonUnlinked.Surfaces);
        Assert.Equal(unlinked, report.PolygonUnlinked.SurfacesWithNoOutgoingLink);
        Assert.Equal(0.344, report.PolygonUnlinked.CorpusRate, 6);
        Assert.Equal(0.344, report.PolygonUnlinked.MaxTileRate, 6);
        Assert.Equal(1, report.PolygonUnlinked.TilesAtOrAbove34Point4);

        Pm4MslkClaimTest tileClaim = Assert.Single(report.ClaimTests, t => t.Metric == "polygon-unlinked (max tile)");
        Assert.Equal(unlinked, tileClaim.Numerator);
        Assert.Equal(surfaces, tileClaim.Denominator);
        Assert.Equal(0.344, tileClaim.Rate, 6);
        Assert.True(tileClaim.Matches34Point4);

        Pm4MslkClaimTest allClaim = Assert.Single(report.ClaimTests, t => t.Metric == "C_all same-component failure");
        Assert.Equal(0.0, allClaim.Rate, 6);
        Assert.False(allClaim.Matches34Point4);
    }

    [Fact]
    public void ShuffledTilePairingControlDestroysReciprocity()
    {
        const int targets = 20;
        var sourceMsur = new Pm4MsurEntry[targets];
        var sourceMslk = new Pm4MslkEntry[targets];
        var targetInputs = new List<Pm4MslkAdjacencyInput>();

        for (int i = 0; i < targets; i++)
        {
            sourceMsur[i] = Surface((uint)i, 1);
            sourceMslk[i] = Cross(0x01, i + 1, 0, 0, 7, 3);
            // Each target points back to the DISTINCT source surface index, so permuting target
            // files breaks the RefIndex alignment instead of leaving every set equal to {0}.
            targetInputs.Add(new Pm4MslkAdjacencyInput(
                $"development_{i + 1:00}_00.pm4", i + 1, 0,
                [Surface(0, 1)], [Cross(0x01, 0, 0, i, 7, 3)]));
        }

        var inputs = new List<Pm4MslkAdjacencyInput>
        {
            new("development_00_00.pm4", 0, 0, sourceMsur, sourceMslk),
        };
        inputs.AddRange(targetInputs);

        var report = Pm4MslkAdjacencyComponentProbe.Analyze(inputs);
        Pm4MslkControl positive = Assert.Single(report.Controls, c => c.Name == "positive_crossTileReciprocal");
        Pm4MslkControl shuffled = Assert.Single(report.Controls, c => c.Name == "negative_shuffledTilePairing");

        Assert.Equal(targets * 2, positive.Denominator); // forward links plus their back-links
        Assert.Equal(targets * 2, positive.Hits);
        Assert.Equal(1.0, positive.Rate, 6);
        Assert.Equal(targets * 2, shuffled.Denominator);
        Assert.True(shuffled.Rate < positive.Rate, $"shuffled {shuffled.Rate}, positive {positive.Rate}");
    }

    [Fact]
    public void OrphanLinksAreCountedButExcludedFromComponentMetrics()
    {
        var msur = new[] { Surface(0, 1) };
        var mslk = new[]
        {
            Local(0x01, 0), // owned by s0
            Local(0x01, 0), // orphan: no MSUR window covers index 1
        };
        var input = new Pm4MslkAdjacencyInput("development_00_00.pm4", 0, 0, msur, mslk);

        var report = Pm4MslkAdjacencyComponentProbe.Analyze([input]);

        Assert.Equal(2, report.MslkRecords);
        Assert.Equal(1, report.OrphanLinks);
        Pm4MslkComponentMetric all = Assert.Single(report.ComponentMetrics, m => m.Name == "C_all");
        Assert.Equal(1, all.LinksConsidered);
        Assert.Equal(1, all.UnresolvedLinks);
    }

    private static Pm4MslkAdjacencyInput[] CrossTileFixture()
    {
        var sourceMsur = new[] { Surface(0, 2), Surface(2, 4) };
        var sourceMslk = new[]
        {
            Cross(0x01, 1, 0, 0, 7, 3), // s0 -> tile (1,0) ref 0, exact + same-edge back-link
            Local(0x01, 1),             // s0 -> s1
            Local(0x01, 0),             // s1 -> s0 (local reciprocal)
            Cross(0x01, 2, 0, 0, 8, 5), // s1 -> tile (2,0) ref 0; target points back to tile but ref 0 != s1
            Cross(0x01, 4, 0, 0, 1, 0), // s1 -> tile (4,0) ref 0; target has no links at all
            Cross(0x01, 9, 9, 0, 1, 0), // s1 -> absent tile (9,9)
        };

        return
        [
            new Pm4MslkAdjacencyInput("development_00_00.pm4", 0, 0, sourceMsur, sourceMslk),
            new Pm4MslkAdjacencyInput("development_01_00.pm4", 1, 0,
                [Surface(0, 1)], [Cross(0x01, 0, 0, 0, 7, 3)]),
            new Pm4MslkAdjacencyInput("development_02_00.pm4", 2, 0,
                [Surface(0, 1)], [Cross(0x01, 0, 0, 0, 9, 4)]),
            new Pm4MslkAdjacencyInput("development_04_00.pm4", 4, 0,
                [Surface(0, 0)], []),
        ];
    }

    private static Pm4MslkAdjacencyInput ThreeSurfaceChain()
        => new("development_00_00.pm4", 0, 0,
            [Surface(0, 1), Surface(1, 1), Surface(2, 1)],
            [Local(0x01, 1), Local(0x02, 2), Local(0x02, 0)]);

    private static Pm4MsurEntry Surface(uint firstLink, byte count)
        => new(3, 3, count, 0, Vector3.UnitZ, 0, 0, firstLink, 0);

    private static Pm4MslkEntry Local(byte flags, int refIndex, uint connectionId = 1, int mspi = 0)
        => new(flags, 0, 0, connectionId, mspi, 1, 0, (ushort)refIndex, 0);

    private static Pm4MslkEntry Cross(byte flags, int tileX, int tileY, int refIndex, uint connectionId, int mspi)
    {
        uint linkId = 0xFFFF0000u | (uint)(tileX & 0xFF) | ((uint)(tileY & 0xFF) << 8);
        return new Pm4MslkEntry(flags, 0, 0, connectionId, mspi, 1, linkId, (ushort)refIndex, 0);
    }
}
