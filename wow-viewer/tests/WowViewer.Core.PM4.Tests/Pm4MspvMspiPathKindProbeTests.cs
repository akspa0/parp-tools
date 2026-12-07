using System.Numerics;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using Xunit;

namespace WowViewer.Core.PM4.Tests;

/// <summary>
/// Synthetic coverage for the Spec 279 Q09 MSPV/MSPI path-kind probe: the four metrics, the per-kind
/// grouping, the positive/negative controls and the zero-byte/missing-chunk fixture. These tests
/// exercise arithmetic and wiring only; they are not evidence of real-file semantics (see the
/// phase-2u receipt and the measured JSON report).
/// </summary>
public sealed class Pm4MspvMspiPathKindProbeTests
{
    [Fact]
    public void VerticalWallQuadIsVerticalPlanarAndContactsBothEdges()
    {
        Vector3[] source = [new(0, 0, 0), new(1, 0, 0), new(1, 1, 0), new(0, 1, 0)];
        Vector3[] target = [new(0, 0, 1), new(1, 0, 1), new(1, -1, 1), new(0, -1, 1)];
        Vector3[] portal = [new(0, 0, 0), new(1, 0, 0), new(1, 0, 1), new(0, 0, 1)];

        var tile = BuildTile("development_00_00.pm4", 0, 0, [source, target],
            [new LinkSpec(0x01, 0, 0, 0, 0, 1, 0, 4, 0)],
            portal, [0, 1, 2, 3], [Vector3.Zero, Vector3.Zero, new(0.5f, 0, 0.5f)]);

        var report = Pm4MspvMspiPathKindProbe.Analyze([tile]);
        Pm4MspvMspiKindGroup group = Assert.Single(report.KindGroups, g => g.IndexCount == 4);

        Assert.Equal(1, group.Links);
        Assert.Equal(1, group.ValidGeometry);
        Assert.Equal(1, group.Vertical);
        Assert.Equal(1.0, group.VerticalRate, 6);
        Assert.Equal(0.0, group.MeanAbsNormalZ, 6);
        Assert.Equal(1, group.ContactDenominator);
        Assert.Equal(1, group.Contact);
        Assert.Equal(1.0, group.ContactRate, 6);
        Assert.Equal(1, group.Planar);
        Assert.Equal(1.0, group.PlanarRate, 6);
        Assert.Equal(1, group.PortalCentreDenominator);
        Assert.Equal(1, group.PortalCentreHits);
        Assert.Equal(1.0, group.PortalCentreRate, 6);
        Assert.True(group.Inconclusive); // denominator 1 < MinGroupDenominator
    }

    [Fact]
    public void HorizontalQuadIsPlanarButNotVertical()
    {
        Vector3[] source = [new(0, 0, 0), new(1, 0, 0), new(1, 1, 0), new(0, 1, 0)];
        Vector3[] target = [new(0, 0, 1), new(1, 0, 1), new(1, -1, 1), new(0, -1, 1)];
        Vector3[] portal = [new(0, 0, 0), new(1, 0, 0), new(1, 1, 0), new(0, 1, 0)];

        var tile = BuildTile("development_00_00.pm4", 0, 0, [source, target],
            [new LinkSpec(0x01, 0, 0, 0, 0, 1, 0, 4, 0)],
            portal, [0, 1, 2, 3], [Vector3.Zero, Vector3.Zero, new(0.5f, 0.5f, 0)]);

        var report = Pm4MspvMspiPathKindProbe.Analyze([tile]);
        Pm4MspvMspiKindGroup group = Assert.Single(report.KindGroups, g => g.IndexCount == 4);

        Assert.Equal(0, group.Vertical);
        Assert.Equal(1.0, group.MeanAbsNormalZ, 6);
        Assert.Equal(1, group.Planar);
    }

    [Fact]
    public void NonPlanarQuadFailsThePlaneTest()
    {
        Vector3[] source = [new(0, 0, 0), new(1, 0, 0), new(1, 1, 0), new(0, 1, 0)];
        Vector3[] target = [new(0, 0, 1), new(1, 0, 1), new(1, -1, 1), new(0, -1, 1)];
        // One vertex is lifted out of the Y=0 plane, so the quad is not planar.
        Vector3[] portal = [new(0, 0, 0), new(1, 0, 0), new(1, 0.5f, 1), new(0, 0, 1)];

        var tile = BuildTile("development_00_00.pm4", 0, 0, [source, target],
            [new LinkSpec(0x01, 0, 0, 0, 0, 1, 0, 4, 0)],
            portal, [0, 1, 2, 3], [Vector3.Zero, Vector3.Zero, new(0.5f, 0, 0.5f)]);

        var report = Pm4MspvMspiPathKindProbe.Analyze([tile]);
        Pm4MspvMspiKindGroup group = Assert.Single(report.KindGroups, g => g.IndexCount == 4);

        Assert.Equal(0, group.Planar);
    }

    [Fact]
    public void ContactFailsWhenTheTopEdgeIsOffTarget()
    {
        Vector3[] source = [new(0, 0, 0), new(1, 0, 0), new(1, 1, 0), new(0, 1, 0)];
        Vector3[] farTarget = [new(100, 0, 1), new(101, 0, 1), new(101, -1, 1), new(100, -1, 1)];
        Vector3[] portal = [new(0, 0, 0), new(1, 0, 0), new(1, 0, 1), new(0, 0, 1)];

        var tile = BuildTile("development_00_00.pm4", 0, 0, [source, farTarget],
            [new LinkSpec(0x01, 0, 0, 0, 0, 1, 0, 4, 0)],
            portal, [0, 1, 2, 3], [Vector3.Zero, Vector3.Zero, new(0.5f, 0, 0.5f)]);

        var report = Pm4MspvMspiPathKindProbe.Analyze([tile]);
        Pm4MspvMspiKindGroup group = Assert.Single(report.KindGroups, g => g.IndexCount == 4);

        Assert.Equal(1, group.ContactDenominator);
        Assert.Equal(0, group.Contact);
    }

    [Fact]
    public void PortalCentreComplementIsReported()
    {
        Vector3[] source = [new(0, 0, 0), new(1, 0, 0), new(1, 1, 0), new(0, 1, 0)];
        Vector3[] target = [new(0, 0, 1), new(1, 0, 1), new(1, -1, 1), new(0, -1, 1)];
        Vector3[] portal = [new(0, 0, 0), new(1, 0, 0), new(1, 0, 1), new(0, 0, 1)];

        var tile = BuildTile("development_00_00.pm4", 0, 0, [source, target],
            [new LinkSpec(0x01, 0, 0, 0, 0, 1, 0, 4, 0)],
            portal, [0, 1, 2, 3], [Vector3.Zero, Vector3.Zero, new(10, 10, 10)]);

        var report = Pm4MspvMspiPathKindProbe.Analyze([tile]);
        Pm4MspvMspiKindGroup group = Assert.Single(report.KindGroups, g => g.IndexCount == 4);

        Assert.Equal(1, group.PortalCentreDenominator);
        Assert.Equal(0, group.PortalCentreHits);
        Assert.Equal(0.0, group.PortalCentreRate, 6);
    }

    [Fact]
    public void ShuffledPortalLabelsCollapseTheMatchRate()
    {
        Vector3[] source = [new(0, 0, 0), new(1, 0, 0), new(1, 1, 0), new(0, 1, 0)];
        Vector3[] target = [new(0, 0, 1), new(1, 0, 1), new(1, -1, 1), new(0, -1, 1)];

        var mspv = new List<Vector3>();
        var mspi = new List<uint>();
        var mscn = new List<Vector3> { Vector3.Zero, Vector3.Zero };
        var links = new List<LinkSpec>();
        for (int i = 0; i < 100; i++)
        {
            float x = i * 10f;
            mspv.Add(new Vector3(x, 0, 0));
            mspv.Add(new Vector3(x + 1, 0, 0));
            mspv.Add(new Vector3(x + 1, 0, 1));
            mspv.Add(new Vector3(x, 0, 1));
            mspi.Add((uint)(i * 4));
            mspi.Add((uint)(i * 4 + 1));
            mspi.Add((uint)(i * 4 + 2));
            mspi.Add((uint)(i * 4 + 3));
            mscn.Add(new Vector3(x + 0.5f, 0, 0.5f));
            links.Add(new LinkSpec(0x01, 0, 0, 0, 0, 1, i * 4, 4, (uint)i));
        }

        var tile = BuildTile("development_00_00.pm4", 0, 0, [source, target], links, mspv, mspi, mscn);
        var report = Pm4MspvMspiPathKindProbe.Analyze([tile]);

        Pm4MspvMspiKindGroup group = Assert.Single(report.KindGroups, g => g.IndexCount == 4);
        Assert.Equal(100, group.PortalCentreDenominator);
        Assert.Equal(100, group.PortalCentreHits);
        Assert.Equal(1.0, group.PortalCentreRate, 6);

        Pm4MspvMspiControl shuffled = Assert.Single(report.Controls, c => c.Name == "negative_shuffledPortalLabels");
        Assert.Equal(100, shuffled.Denominator);
        Assert.True(shuffled.Rate < 0.5, $"shuffled portal-centre rate {shuffled.Rate}");
        Assert.True(shuffled.Delta > 0.2, $"separation {shuffled.Delta}");
        Assert.True(shuffled.Passed);
    }

    [Fact]
    public void WrongTargetControlCollapsesTheContactRate()
    {
        Vector3[] source = [new(0, 0, 0), new(1, 0, 0), new(1, 1, 0), new(0, 1, 0)];
        Vector3[] target = [new(0, 0, 1), new(1, 0, 1), new(1, -1, 1), new(0, -1, 1)];
        Vector3[] portal = [new(0, 0, 0), new(1, 0, 0), new(1, 0, 1), new(0, 0, 1)];

        var polygons = new List<Vector3[]> { source, target };
        for (int i = 0; i < 8; i++)
        {
            polygons.Add(
            [
                new(100 + i * 10, 0, 1), new(101 + i * 10, 0, 1),
                new(101 + i * 10, -1, 1), new(100 + i * 10, -1, 1),
            ]);
        }

        var links = Enumerable.Range(0, 50)
            .Select(_ => new LinkSpec(0x01, 0, 0, 0, 0, 1, 0, 4, 0))
            .ToList();
        var tile = BuildTile("development_00_00.pm4", 0, 0, polygons, links,
            portal, [0, 1, 2, 3], [Vector3.Zero, Vector3.Zero, new(0.5f, 0, 0.5f)]);

        var report = Pm4MspvMspiPathKindProbe.Analyze([tile]);
        Pm4MspvMspiKindGroup group = Assert.Single(report.KindGroups, g => g.IndexCount == 4);
        Assert.Equal(1.0, group.ContactRate, 6);

        Pm4MspvMspiControl wrong = Assert.Single(report.Controls, c => c.Name == "negative_wrongTarget");
        Assert.Equal(50, wrong.Denominator);
        Assert.True(wrong.Rate < 0.5, $"wrong-target rate {wrong.Rate}");
        Assert.True(wrong.Passed);
    }

    [Fact]
    public void ZeroByteAndMissingChunksDoNotCrash()
    {
        Vector3[] source = [new(0, 0, 0), new(1, 0, 0), new(1, 1, 0), new(0, 1, 0)];
        var tile = BuildTile("development_00_00.pm4", 0, 0, [source],
            [new LinkSpec(0x01, 0, 0, 0, 0, 0, 0, 4, 0)],
            [], [], []);

        var report = Pm4MspvMspiPathKindProbe.Analyze([tile], filesZeroByte: 1);

        Assert.Equal(1, report.MslkRecords);
        Assert.Equal(1, report.PathBearingRecords);
        Assert.Equal(0, report.ValidPortalWindows);
        Assert.Equal(1, report.InvalidPortalWindows);
        Assert.Empty(report.KindGroups);

        Pm4MspvMspiControl fixture = Assert.Single(report.Controls, c => c.Name == "fixture_zeroByteOrMissingChunks");
        Assert.True(fixture.Passed);
    }

    [Fact]
    public void SmallDenominatorIsMarkedInconclusive()
    {
        Vector3[] source = [new(0, 0, 0), new(1, 0, 0), new(1, 1, 0), new(0, 1, 0)];
        Vector3[] target = [new(0, 0, 1), new(1, 0, 1), new(1, -1, 1), new(0, -1, 1)];
        Vector3[] portal = [new(0, 0, 0), new(1, 0, 0), new(1, 0, 1), new(0, 0, 1)];

        var tile = BuildTile("development_00_00.pm4", 0, 0, [source, target],
            [new LinkSpec(0x01, 0, 0, 0, 0, 1, 0, 4, 0)],
            portal, [0, 1, 2, 3], [Vector3.Zero, Vector3.Zero, new(0.5f, 0, 0.5f)]);

        var report = Pm4MspvMspiPathKindProbe.Analyze([tile]);
        Pm4MspvMspiKindGroup group = Assert.Single(report.KindGroups, g => g.IndexCount == 4);

        Assert.True(group.Inconclusive);
        Assert.Contains("inconclusive", group.Note, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void CrossTileTargetResolvesThroughTheLinkIdMarker()
    {
        Vector3[] source = [new(0, 0, 0), new(1, 0, 0), new(1, 1, 0), new(0, 1, 0)];
        Vector3[] target = [new(0, 0, 1), new(1, 0, 1), new(1, -1, 1), new(0, -1, 1)];
        Vector3[] portal = [new(0, 0, 0), new(1, 0, 0), new(1, 0, 1), new(0, 0, 1)];

        var sourceTile = BuildTile("development_00_00.pm4", 0, 0, [source],
            [new LinkSpec(0x01, 0, 0, 1, 0, 0, 0, 4, 0)],
            portal, [0, 1, 2, 3], [Vector3.Zero, new(0.5f, 0, 0.5f)]);
        var targetTile = BuildTile("development_01_00.pm4", 1, 0, [target], [], [], [], []);

        var report = Pm4MspvMspiPathKindProbe.Analyze([sourceTile, targetTile]);

        Assert.Equal(1, report.ResolvedTargets);
        Assert.Equal(0, report.UnresolvedTargets);
        Pm4MspvMspiKindGroup group = Assert.Single(report.KindGroups, g => g.IndexCount == 4);
        Assert.Equal(1, group.Contact);
    }

    [Fact]
    public void FourAndSixIndexWindowsAreGroupedSeparately()
    {
        Vector3[] source = [new(0, 0, 0), new(1, 0, 0), new(1, 1, 0), new(0, 1, 0)];
        Vector3[] target = [new(0, 0, 1), new(1, 0, 1), new(1, -1, 1), new(0, -1, 1)];

        Vector3[] mspv =
        [
            new(0, 0, 0), new(1, 0, 0), new(1, 0, 1), new(0, 0, 1),
            new(0, 0, 0), new(1, 0, 0), new(1, 0, 0.5f), new(1, 0, 1), new(0, 0, 1), new(0, 0, 0.5f),
        ];
        uint[] mspi = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];

        var tile = BuildTile("development_00_00.pm4", 0, 0, [source, target],
            [
                new LinkSpec(0x01, 0, 0, 0, 0, 1, 0, 4, 0),
                new LinkSpec(0x01, 0, 0, 0, 0, 1, 4, 6, 1),
            ],
            mspv, mspi,
            [Vector3.Zero, Vector3.Zero, new(0.5f, 0, 0.5f), new(0.5f, 0, 0.5f)]);

        var report = Pm4MspvMspiPathKindProbe.Analyze([tile]);

        Assert.Equal(2, report.KindGroups.Count);
        Pm4MspvMspiKindGroup four = Assert.Single(report.KindGroups, g => g.IndexCount == 4);
        Pm4MspvMspiKindGroup six = Assert.Single(report.KindGroups, g => g.IndexCount == 6);
        Assert.Equal(1, four.Contact);
        Assert.Equal(1, six.Contact);
        Assert.Equal(1, six.Vertical);
        Assert.Equal(1, six.Planar);
    }

    // ---------- fixture builders ----------

    private readonly record struct LinkSpec(
        byte Flags, int Source, byte Ordinal, int TargetX, int TargetY, int TargetRef,
        int MspiFirst, byte MspiCount, uint GroupObjectId);

    private static Pm4MspvMspiInput BuildTile(
        string fileId, int tileX, int tileY,
        IReadOnlyList<Vector3[]> polygons,
        IReadOnlyList<LinkSpec> links,
        IReadOnlyList<Vector3> mspv,
        IReadOnlyList<uint> mspi,
        IReadOnlyList<Vector3> mscn)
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
                mslk.Add(new Pm4MslkEntry(
                    link.Flags, link.Ordinal, 0, link.GroupObjectId,
                    link.MspiFirst, link.MspiCount, linkId, (ushort)link.TargetRef, 0));
            }

            msur[s] = msur[s] with { _0x18 = firstLink, AttributeMask = (byte)owned.Count };
        }

        return new Pm4MspvMspiInput(fileId, tileX, tileY, msur, mslk, mspv, mspi, msvt, msvi, mscn);
    }
}
