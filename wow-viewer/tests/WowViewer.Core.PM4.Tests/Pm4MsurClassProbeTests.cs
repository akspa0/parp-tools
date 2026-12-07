using System.Numerics;
using System.Text.Json;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;
using Xunit;

namespace WowViewer.Core.PM4.Tests;

/// <summary>
/// Synthetic coverage for the Spec 279 Q03 <c>MSUR._0x00</c> class probe. These tests exercise the
/// placement-vs-topology measurement, target-class joins, explicit class-20/21 reporting, the
/// shuffled/wrong-target controls and the missing-companion fixture. They are not evidence of real-file
/// semantics; the phase-2x receipt carries the corpus numbers.
/// </summary>
public sealed class Pm4MsurClassProbeTests
{
    [Fact]
    public void PlacementCategorySeparatesModfFromMddf()
    {
        // 40 class-16 surfaces over one WMO MODF placement and 40 class-3 surfaces over one M2 MDDF.
        var msvt = new List<Vector3>
        {
            Local(0, 0), Local(10, 0), Local(10, 10),
            Local(195, 195), Local(205, 195), Local(205, 205),
        };
        var msvi = new List<uint> { 0, 1, 2, 3, 4, 5 };

        var msur = new List<Pm4MsurEntry>();
        for (int i = 0; i < 40; i++)
            msur.Add(Surface(16, msviFirst: 0, indexCount: 3, mslkFirst: 0, mslkCount: 0));
        for (int i = 0; i < 40; i++)
            msur.Add(Surface(3, msviFirst: 3, indexCount: 3, mslkFirst: 0, mslkCount: 0));

        var input = new Pm4MsurClassInput("development_0_0.pm4", 0, 0, msur, [], msvt, msvi);
        Pm4MsurClassPlacement[] placements =
        [
            new(0, 0, "WMO", 1, 0x8000, 5, 5),
            new(0, 0, "M2", 2, 0, 200, 200),
        ];

        Pm4MsurClassReport report = Pm4MsurClassProbe.Analyze([input], placements);

        Pm4MsurClassGroup wmo = Group(report, 16);
        Assert.Equal(40, wmo.Surfaces);
        Assert.Equal(40, wmo.SurfacesWithFootprint);
        Assert.Equal(40, wmo.ModfKeyed);
        Assert.Equal(0, wmo.MddfKeyed);
        Assert.Equal(1.0, wmo.ModfKeyedRate!.Value, 6);
        Assert.Equal(40, wmo.ModfOpenFlagSurfaces);
        Assert.Equal(40, Assert.Single(wmo.ModfFlagBits, b => b.Bit == 0x8000).Surfaces);
        Assert.Equal("supports-modf-placement", wmo.PlacementVerdict);
        Assert.True(wmo.DeltaModfRate >= Pm4MsurClassProbe.SeparationThreshold, wmo.DeltaModfRate.ToString());

        Pm4MsurClassGroup m2 = Group(report, 3);
        Assert.Equal(0, m2.ModfKeyed);
        Assert.Equal(40, m2.MddfKeyed);
        Assert.Equal(1.0, m2.MddfKeyedRate!.Value, 6);
        Assert.Equal("supports-mddf-placement", m2.PlacementVerdict);

        Pm4MsurClassControl shuffledByClass = Assert.Single(
            report.Controls, c => c.Name == "negative-shuffled-placement-origins-by-class");
        Assert.True(shuffledByClass.Passed, shuffledByClass.Criterion);
    }

    [Fact]
    public void TopologyCategoryCollapsesUnderShuffledClassLabels()
    {
        const int perClass = 40;
        var msvt = new List<Vector3> { Local(0, 0), Local(10, 0), Local(10, 10) };
        var msvi = new List<uint> { 0, 1, 2 };

        var msur = new List<Pm4MsurEntry>();
        var mslk = new List<Pm4MslkEntry>();
        for (int i = 0; i < perClass * 2; i++)
        {
            byte groupKey = i < perClass ? (byte)16 : (byte)3;
            msur.Add(Surface(groupKey, msviFirst: 0, indexCount: 3, mslkFirst: (uint)i, mslkCount: 1));
        }

        // Same-class links: class 16 targets class 16, class 3 targets class 3.
        for (int i = 0; i < perClass; i++)
            mslk.Add(Link((ushort)((i + 1) % perClass)));
        for (int i = 0; i < perClass; i++)
            mslk.Add(Link((ushort)(perClass + (i + 1) % perClass)));

        var input = new Pm4MsurClassInput("development_0_0.pm4", 0, 0, msur, mslk, msvt, msvi);
        Pm4MsurClassReport report = Pm4MsurClassProbe.Analyze([input], []);

        Pm4MsurClassGroup wmo = Group(report, 16);
        Assert.Equal(40, wmo.Links);
        Assert.Equal(40, wmo.ResolvedLinks);
        Assert.Equal(40, wmo.SameClassLinks);
        Assert.Equal(1.0, wmo.SameClassRate!.Value, 6);
        Assert.Equal("supports-topology", wmo.TopologyVerdict);
        Assert.True(wmo.DeltaSameClassRate >= Pm4MsurClassProbe.SeparationThreshold, wmo.DeltaSameClassRate.ToString());
        Assert.True(wmo.DeltaWrongTarget >= Pm4MsurClassProbe.SeparationThreshold, wmo.DeltaWrongTarget.ToString());
        Assert.Equal(40, Assert.Single(wmo.TargetClasses, t => t.ClassValue == 16).Links);
        Assert.Equal("no-placement-coverage", wmo.PlacementVerdict);

        Pm4MsurClassGroup m2 = Group(report, 3);
        Assert.Equal(40, m2.SameClassLinks);
        Assert.Equal("supports-topology", m2.TopologyVerdict);

        Pm4MsurClassControl shuffled = Assert.Single(
            report.Controls, c => c.Name == "negative-shuffled-class-labels");
        Assert.True(shuffled.Passed, shuffled.Criterion);

        Pm4MsurClassControl wrong = Assert.Single(
            report.Controls, c => c.Name == "negative-wrong-target-links");
        Assert.True(wrong.Passed, wrong.Criterion);
    }

    [Fact]
    public void LiquidFloorClassesAreReportedExplicitly()
    {
        var msvt = new List<Vector3> { Local(0, 0), Local(10, 0), Local(10, 10) };
        var msvi = new List<uint> { 0, 1, 2 };
        Pm4MsurEntry[] msur =
        [
            Surface(20, msviFirst: 0, indexCount: 3, mslkFirst: 0, mslkCount: 0),
            Surface(21, msviFirst: 0, indexCount: 3, mslkFirst: 0, mslkCount: 0),
        ];

        var input = new Pm4MsurClassInput("development_0_0.pm4", 0, 0, msur, [], msvt, msvi);
        Pm4MsurClassReport report = Pm4MsurClassProbe.Analyze([input], []);

        Assert.Equal(2, report.LiquidFloorClasses.Count);
        Assert.Equal(20, report.LiquidFloorClasses[0].ClassValue);
        Assert.Equal(1, report.LiquidFloorClasses[0].Surfaces);
        Assert.Equal(21, report.LiquidFloorClasses[1].ClassValue);
        Assert.Equal(1, report.LiquidFloorClasses[1].Surfaces);
        Assert.Contains(report.Classes, c => c.ClassValue == 20);
        Assert.Contains(report.Classes, c => c.ClassValue == 21);
    }

    [Fact]
    public void MissingOrZeroByteCompanionDoesNotCrash()
    {
        Pm4MsurClassReport report = Pm4MsurClassProbe.Analyze([], []);

        Assert.Empty(report.Classes);
        Assert.Equal(0, report.TotalSurfaces);
        Assert.Equal(0, report.PlacementRows);
        Assert.Equal(2, report.LiquidFloorClasses.Count);

        Pm4MsurClassControl fixture = Assert.Single(
            report.Controls, c => c.Name == "fixture-companion-adt");
        Assert.True(fixture.Passed);
        Assert.Equal(0, fixture.Denominator);
        Assert.Null(fixture.Rate);
    }

    [Fact]
    public void WrongTargetControlSkipsSingleSurfaceTiles()
    {
        var msvt = new List<Vector3> { Local(0, 0), Local(10, 0), Local(10, 10) };
        var msvi = new List<uint> { 0, 1, 2 };
        Pm4MsurEntry[] msur =
        [
            Surface(16, msviFirst: 0, indexCount: 3, mslkFirst: 0, mslkCount: 1),
        ];
        Pm4MslkEntry[] mslk =
        [
            Link(0),
        ];

        var input = new Pm4MsurClassInput("development_0_0.pm4", 0, 0, msur, mslk, msvt, msvi);
        Pm4MsurClassReport report = Pm4MsurClassProbe.Analyze([input], []);

        Pm4MsurClassGroup group = Group(report, 16);
        Assert.Equal(1, group.ResolvedLinks);
        Assert.Equal(1, group.SameClassLinks);
        Assert.Null(group.WrongTargetSameClassRate);
        Assert.Equal("inconclusive (link den 1)", group.TopologyVerdict);
    }

    [Fact]
    public void ReportIsDeterministicAndCarriesNoTimestamp()
    {
        var msvt = new List<Vector3>
        {
            Local(0, 0), Local(10, 0), Local(10, 10),
            Local(195, 195), Local(205, 195), Local(205, 205),
        };
        var msvi = new List<uint> { 0, 1, 2, 3, 4, 5 };
        Pm4MsurEntry[] msur =
        [
            Surface(16, msviFirst: 0, indexCount: 3, mslkFirst: 0, mslkCount: 1),
            Surface(16, msviFirst: 0, indexCount: 3, mslkFirst: 1, mslkCount: 1),
            Surface(3, msviFirst: 3, indexCount: 3, mslkFirst: 2, mslkCount: 1),
        ];
        Pm4MslkEntry[] mslk =
        [
            Link(1),
            Link(0),
            Link(2),
        ];
        Pm4MsurClassPlacement[] placements =
        [
            new(0, 0, "WMO", 1, 0x8000, 5, 5),
            new(0, 0, "M2", 2, 0, 200, 200),
        ];

        var input = new Pm4MsurClassInput("development_0_0.pm4", 0, 0, msur, mslk, msvt, msvi);
        Pm4MsurClassReport first = Pm4MsurClassProbe.Analyze([input], placements);
        Pm4MsurClassReport second = Pm4MsurClassProbe.Analyze([input], placements);

        Assert.Equal(JsonSerializer.Serialize(first), JsonSerializer.Serialize(second));
        Assert.DoesNotContain("generatedAt", first.Notes, StringComparer.OrdinalIgnoreCase);
        Assert.Contains(Pm4MsurClassProbe.ShuffleSeed.ToString(), first.Notes[7], StringComparison.Ordinal);
    }

    private static Pm4MsurClassGroup Group(Pm4MsurClassReport report, int classValue)
        => Assert.Single(report.Classes, c => c.ClassValue == classValue);

    private static Vector3 Local(double placementX, double placementY)
        => new(
            (float)(Pm4CoordinateService.MapOrigin - placementX),
            (float)(Pm4CoordinateService.MapOrigin - placementY),
            0f);

    private static Pm4MsurEntry Surface(
        byte groupKey, uint msviFirst, byte indexCount, uint mslkFirst, byte mslkCount)
        => new(groupKey, indexCount, mslkCount, 0, Vector3.UnitZ, 0f, msviFirst, mslkFirst, 0u);

    private static Pm4MslkEntry Link(ushort targetIndex, int targetX = 0, int targetY = 0)
        => new(0, 0, 0, 0, -1, 0, (uint)((targetY << 8) | targetX), targetIndex, 0);
}
