using System.Numerics;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using Xunit;

namespace WowViewer.Core.PM4.Tests;

/// <summary>
/// Synthetic coverage for the Spec 279 Q07 MSLK flag-bit probe: the four geometric metrics, the
/// per-flag grouping, the positive/negative controls and the ADT fixture census. These tests exercise
/// arithmetic and wiring only; they are not evidence of real-file semantics (see the phase-2t receipt
/// and the measured JSON report).
/// </summary>
public sealed class Pm4MslkFlagBitProbeTests
{
    [Fact]
    public void Flag1FullShareIsOnTargetAndCollinear()
    {
        Vector3[] source = [new(0, 0, 0), new(1, 0, 0), new(1, 1, 0), new(0, 1, 0)];
        Vector3[] target = [new(0, 0, 0), new(1, 0, 0), new(1, -1, 0), new(0, -1, 0)];
        var tile = BuildTile("development_00_00.pm4", 0, 0, [source, target],
            [new LinkSpec(0x01, 0, 0, 0, 0, 1)]);

        var report = Pm4MslkFlagBitProbe.Analyze([tile]);
        Pm4MslkFlagBitGroup group = Assert.Single(report.ExactFlagGroups, g => g.FlagValue == 0x01);

        Assert.Equal(1, group.Links);
        Assert.Equal(1, group.ResolvedTargets);
        Assert.Equal(1, group.ValidGeometry);
        Assert.Equal(1.0, group.BothEndpointsOnTargetRate, 6);
        Assert.Equal(1.0, group.CollinearRate, 6);
        Assert.Equal(0.0, group.MeanMidpointSeparation, 6);
        Assert.Equal(0.0, group.MeanHeightDelta, 6);
        Assert.True(group.Inconclusive); // denominator 1 < MinGroupDenominator
    }

    [Fact]
    public void Flag2PartlySharedIsCollinearButNotFullyOnTarget()
    {
        Vector3[] source = [new(0, 0, 0), new(1, 0, 0), new(1, 1, 0), new(0, 1, 0)];
        // Target edge lies on the same line but starts at x=0.5, so only one source endpoint is on it.
        Vector3[] target = [new(0.5f, 0, 0), new(2, 0, 0), new(2, -1, 0), new(0.5f, -1, 0)];
        var tile = BuildTile("development_00_00.pm4", 0, 0, [source, target],
            [new LinkSpec(0x02, 0, 0, 0, 0, 1)]);

        var report = Pm4MslkFlagBitProbe.Analyze([tile]);
        Pm4MslkFlagBitGroup group = Assert.Single(report.ExactFlagGroups, g => g.FlagValue == 0x02);

        Assert.Equal(0.0, group.BothEndpointsOnTargetRate, 6);
        Assert.Equal(1.0, group.CollinearRate, 6);
        Assert.Equal(0.75, group.MeanMidpointSeparation, 5);
    }

    [Fact]
    public void Flag4NonCollinearIsNotCollinear()
    {
        Vector3[] source = [new(0, 0, 0), new(1, 0, 0), new(1, 1, 0), new(0, 1, 0)];
        // Target edge is perpendicular to the source edge.
        Vector3[] target = [new(0, 0, 0), new(0, 1, 0), new(-1, 1, 0), new(-1, 0, 0)];
        var tile = BuildTile("development_00_00.pm4", 0, 0, [source, target],
            [new LinkSpec(0x04, 0, 0, 0, 0, 1)]);

        var report = Pm4MslkFlagBitProbe.Analyze([tile]);
        Pm4MslkFlagBitGroup group = Assert.Single(report.ExactFlagGroups, g => g.FlagValue == 0x04);

        Assert.Equal(0.0, group.CollinearRate, 6);
        Assert.Equal(0.0, group.BothEndpointsOnTargetRate, 6);
    }

    [Fact]
    public void Flag8HigherTargetReportsPositiveHeightDelta()
    {
        Vector3[] source = [new(0, 0, 0), new(1, 0, 0), new(1, 1, 0), new(0, 1, 0)];
        Vector3[] target = [new(0, 0, 1), new(1, 0, 1), new(1, -1, 1), new(0, -1, 1)];
        var tile = BuildTile("development_00_00.pm4", 0, 0, [source, target],
            [new LinkSpec(0x08, 0, 0, 0, 0, 1)]);

        var report = Pm4MslkFlagBitProbe.Analyze([tile]);
        Pm4MslkFlagBitGroup group = Assert.Single(report.ExactFlagGroups, g => g.FlagValue == 0x08);

        Assert.Equal(1.0, group.TargetHigherRate, 6);
        Assert.Equal(1.0, group.MeanHeightDelta, 5);
        Assert.Equal(0.0, group.CollinearRate, 6); // a 1 yd Z offset is not collinear within 0.1 yd
    }

    [Fact]
    public void ShuffledFlagLabelsCollapseTheFlag1Rate()
    {
        Vector3[] source = [new(0, 0, 0), new(1, 0, 0), new(1, 1, 0), new(0, 1, 0)];
        Vector3[] share = [new(0, 0, 0), new(1, 0, 0), new(1, -1, 0), new(0, -1, 0)];
        Vector3[] far = [new(100, 0, 0), new(101, 0, 0), new(101, 1, 0), new(100, 1, 0)];

        var links = new List<LinkSpec>();
        for (int i = 0; i < 100; i++)
            links.Add(new LinkSpec(0x01, 0, 0, 0, 0, 1)); // on target
        for (int i = 0; i < 100; i++)
            links.Add(new LinkSpec(0x04, 0, 0, 0, 0, 2)); // off target

        var tile = BuildTile("development_00_00.pm4", 0, 0, [source, share, far], links);
        var report = Pm4MslkFlagBitProbe.Analyze([tile]);

        Pm4MslkFlagBitGroup flag1 = Assert.Single(report.ExactFlagGroups, g => g.FlagValue == 0x01);
        Assert.Equal(100, flag1.ValidGeometry);
        Assert.Equal(1.0, flag1.BothEndpointsOnTargetRate, 6);

        Pm4MslkFlagBitControl shuffled = Assert.Single(report.Controls, c => c.Name == "negative_shuffledFlagLabels");
        Assert.Equal(100, shuffled.Denominator);
        Assert.True(shuffled.Rate < 0.9, $"shuffled flag-1 rate {shuffled.Rate}");

        Pm4MslkFlagBitControl relative = Assert.Single(report.Controls, c => c.Name == "negative_shuffledFlagLabels_relative");
        Assert.True(relative.Delta > 0.2, $"separation {relative.Delta}");
        Assert.True(relative.Passed);
    }

    [Fact]
    public void WrongTargetControlCollapsesTheOnTargetRate()
    {
        Vector3[] source = [new(0, 0, 0), new(1, 0, 0), new(1, 1, 0), new(0, 1, 0)];
        Vector3[] share = [new(0, 0, 0), new(1, 0, 0), new(1, -1, 0), new(0, -1, 0)];

        var polygons = new List<Vector3[]> { source, share };
        for (int i = 0; i < 8; i++)
            polygons.Add([new(100 + i * 10, 0, 0), new(101 + i * 10, 0, 0), new(101 + i * 10, 1, 0), new(100 + i * 10, 1, 0)]);

        var links = Enumerable.Range(0, 50).Select(_ => new LinkSpec(0x01, 0, 0, 0, 0, 1)).ToList();
        var tile = BuildTile("development_00_00.pm4", 0, 0, polygons, links);
        var report = Pm4MslkFlagBitProbe.Analyze([tile]);

        Pm4MslkFlagBitControl wrong = Assert.Single(report.Controls, c => c.Name == "negative_wrongTarget");
        Assert.Equal(50, wrong.Denominator);
        Assert.True(wrong.Rate < 0.5, $"wrong-target rate {wrong.Rate}");
        Assert.True(wrong.Passed);
    }

    [Fact]
    public void CrossTileTargetResolvesThroughTheLinkIdMarker()
    {
        Vector3[] source = [new(0, 0, 0), new(1, 0, 0), new(1, 1, 0), new(0, 1, 0)];
        Vector3[] target = [new(0, 0, 0), new(1, 0, 0), new(1, -1, 0), new(0, -1, 0)];

        var sourceTile = BuildTile("development_00_00.pm4", 0, 0, [source],
            [new LinkSpec(0x01, 0, 0, 1, 0, 0)]);
        var targetTile = BuildTile("development_01_00.pm4", 1, 0, [target], []);

        var report = Pm4MslkFlagBitProbe.Analyze([sourceTile, targetTile]);

        Assert.Equal(1, report.ResolvedTargets);
        Assert.Equal(0, report.UnresolvedTargets);
        Pm4MslkFlagBitGroup group = Assert.Single(report.ExactFlagGroups, g => g.FlagValue == 0x01);
        Assert.Equal(1.0, group.BothEndpointsOnTargetRate, 6);
    }

    [Fact]
    public void MissingCompanionAdtDoesNotCrashAndIsReportedAsAbsent()
    {
        Vector3[] source = [new(0, 0, 0), new(1, 0, 0), new(1, 1, 0), new(0, 1, 0)];
        var tile = BuildTile("development_00_00.pm4", 0, 0, [source], []);

        var report = Pm4MslkFlagBitProbe.Analyze([tile], adtCensus: null);

        Assert.False(report.AdtDirectoryPresent);
        Assert.Equal(0, report.AdtFilesTotal);
        Assert.Equal(0, report.AdtFilesZeroByte);
        Pm4MslkFlagBitControl fixture = Assert.Single(report.Controls, c => c.Name == "fixture_companionAdt");
        Assert.True(fixture.Passed);
    }

    [Fact]
    public void SmallDenominatorIsMarkedInconclusive()
    {
        Vector3[] source = [new(0, 0, 0), new(1, 0, 0), new(1, 1, 0), new(0, 1, 0)];
        Vector3[] target = [new(0, 0, 0), new(1, 0, 0), new(1, -1, 0), new(0, -1, 0)];
        var tile = BuildTile("development_00_00.pm4", 0, 0, [source, target],
            [new LinkSpec(0x01, 0, 0, 0, 0, 1)]);

        var report = Pm4MslkFlagBitProbe.Analyze([tile]);
        Pm4MslkFlagBitGroup group = Assert.Single(report.ExactFlagGroups, g => g.FlagValue == 0x01);

        Assert.True(group.Inconclusive);
        Assert.Contains("inconclusive", group.Note, StringComparison.OrdinalIgnoreCase);
    }

    // ---------- fixture builders ----------

    private readonly record struct LinkSpec(
        byte Flags, int Source, byte Ordinal, int TargetX, int TargetY, int TargetRef);

    private static Pm4MslkFlagBitInput BuildTile(
        string fileId, int tileX, int tileY,
        IReadOnlyList<Vector3[]> polygons,
        IReadOnlyList<LinkSpec> links)
    {
        var msvt = new List<Vector3>();
        var msvi = new List<uint>();
        var msur = new List<Pm4MsurEntry>();
        foreach (Vector3[] polygon in polygons)
        {
            uint firstVertex = (uint)msvi.Count;
            foreach (Vector3 vertex in polygon)
            {
                msvi.Add((uint)msvt.Count);
                msvt.Add(vertex);
            }

            msur.Add(new Pm4MsurEntry(3, (byte)polygon.Length, 0, 0, Vector3.UnitZ, 0, firstVertex, 0, 0));
        }

        var bySource = links.GroupBy(static link => link.Source)
            .ToDictionary(static group => group.Key, static group => group.ToList());
        var mslk = new List<Pm4MslkEntry>();
        for (int s = 0; s < polygons.Count; s++)
        {
            List<LinkSpec> owned = bySource.TryGetValue(s, out List<LinkSpec>? list) ? list : [];
            uint firstLink = (uint)mslk.Count;
            foreach (LinkSpec link in owned)
            {
                uint linkId = 0xFFFF0000u
                    | (uint)(link.TargetX & 0xFF)
                    | ((uint)(link.TargetY & 0xFF) << 8);
                mslk.Add(new Pm4MslkEntry(link.Flags, link.Ordinal, 0, 1, 0, 1, linkId, (ushort)link.TargetRef, 0));
            }

            msur[s] = msur[s] with { _0x18 = firstLink, AttributeMask = (byte)owned.Count };
        }

        return new Pm4MslkFlagBitInput(fileId, tileX, tileY, msur, mslk, msvt, msvi);
    }
}
