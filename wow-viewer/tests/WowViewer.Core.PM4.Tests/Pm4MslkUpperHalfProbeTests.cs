using System.Numerics;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using Xunit;

namespace WowViewer.Core.PM4.Tests;

/// <summary>
/// Synthetic coverage for the Spec 279 Q08 MSLK upper-half probe: the three target-presence
/// groups, the contingency test, the distribution and the four controls. These tests exercise
/// arithmetic and classification only; they are not evidence of real-file semantics (see the
/// phase receipt and the measured JSON report).
/// </summary>
public sealed class Pm4MslkUpperHalfProbeTests
{
    [Fact]
    public void PresentTargetGroupCountsUpperHalf()
    {
        var input = Tile("development_00_00.pm4", 0, 0, 2, Link(0xFFFF, 0, 0, 1));

        var report = Pm4MslkUpperHalfProbe.Analyze([input]);

        Pm4MslkUpperHalfGroup present = Assert.Single(report.Groups, g => g.Label == "present-target");
        Assert.Equal(1, present.Links);
        Assert.Equal(1, present.FffffCount);
        Assert.Equal(0, present.NonFffffCount);
        Assert.Equal(1.0, present.FffffRate, 6);
        Assert.True(present.Inconclusive); // below the minimum denominator
    }

    [Fact]
    public void AbsentTargetGroupCountsUpperHalf()
    {
        var input = Tile("development_00_00.pm4", 0, 0, 1, Link(0xFFFF, 9, 9, 0));

        var report = Pm4MslkUpperHalfProbe.Analyze([input]);

        Pm4MslkUpperHalfGroup absent = Assert.Single(report.Groups, g => g.Label == "absent-target");
        Assert.Equal(1, absent.Links);
        Assert.Equal(1, absent.FffffCount);
        Assert.Equal(1.0, absent.FffffRate, 6);
    }

    [Fact]
    public void OutOfRangeGroupCountsUpperHalf()
    {
        var source = Tile("development_00_00.pm4", 0, 0, 1, Link(0xFFFF, 1, 0, 5));
        var target = Tile("development_01_00.pm4", 1, 0, 2);

        var report = Pm4MslkUpperHalfProbe.Analyze([source, target]);

        Pm4MslkUpperHalfGroup range = Assert.Single(report.Groups, g => g.Label == "out-of-range");
        Assert.Equal(1, range.Links);
        Assert.Equal(1, range.FffffCount);
        Assert.Equal(1.0, range.FffffRate, 6);
    }

    [Fact]
    public void ConstantUpperHalfIsNotVariation()
    {
        var source = Tile("development_00_00.pm4", 0, 0, 1,
            Link(0xFFFF, 0, 0, 0), Link(0xFFFF, 9, 9, 0));

        var report = Pm4MslkUpperHalfProbe.Analyze([source]);

        Assert.Equal(2, report.Contingency.FffffTotal);
        Assert.Equal(0, report.Contingency.NonFffffTotal);
        Assert.Equal(0, report.Contingency.RateSpread, 6);
        Assert.Equal(0, report.Contingency.ChiSquare, 6);
        Assert.Equal(0, report.Contingency.CramersV, 6);
        Assert.False(report.Contingency.VariesWithPresence);
    }

    [Fact]
    public void VariedUpperHalfDetectedByContingencyAndControls()
    {
        var links = new List<Pm4MslkEntry>();
        for (int i = 0; i < 100; i++)
            links.Add(Link(0xFFFF, 1, 0, 0)); // present-target, upper 0xFFFF
        for (int i = 0; i < 100; i++)
            links.Add(Link(0x0000, 9, 9, 0)); // absent-target, upper 0x0000

        var source = Tile("development_00_00.pm4", 0, 0, 1, links.ToArray());
        var target = Tile("development_01_00.pm4", 1, 0, 1);

        var report = Pm4MslkUpperHalfProbe.Analyze([source, target]);

        Pm4MslkUpperHalfGroup present = Assert.Single(report.Groups, g => g.Label == "present-target");
        Pm4MslkUpperHalfGroup absent = Assert.Single(report.Groups, g => g.Label == "absent-target");
        Assert.Equal(100, present.Links);
        Assert.Equal(1.0, present.FffffRate, 6);
        Assert.Equal(100, absent.Links);
        Assert.Equal(0.0, absent.FffffRate, 6);

        Assert.Equal(1.0, report.Contingency.RateSpread, 6);
        Assert.True(report.Contingency.VariesWithPresence);
        Assert.True(report.Contingency.ChiSquare > 100);

        Pm4MslkUpperHalfControl shuffled = Assert.Single(report.Controls, c => c.Name == "negative_shuffledAddresses");
        Assert.True(shuffled.Delta > 0.1);
        Assert.False(shuffled.Passed);
        Pm4MslkUpperHalfControl wrong = Assert.Single(report.Controls, c => c.Name == "negative_wrongTarget");
        Assert.True(wrong.Delta > 0.1);
        Assert.False(wrong.Passed);
    }

    [Fact]
    public void ControlsPassOnConstantMarker()
    {
        var links = new List<Pm4MslkEntry>();
        for (int i = 0; i < 100; i++)
            links.Add(Link(0xFFFF, 1, 0, 0));
        for (int i = 0; i < 100; i++)
            links.Add(Link(0xFFFF, 9, 9, 0));

        var source = Tile("development_00_00.pm4", 0, 0, 1, links.ToArray());
        var target = Tile("development_01_00.pm4", 1, 0, 1);

        var report = Pm4MslkUpperHalfProbe.Analyze([source, target]);

        Pm4MslkUpperHalfControl positive = Assert.Single(report.Controls, c => c.Name == "positive_presentTargetFFFF");
        Assert.True(positive.Passed);
        Assert.Equal(1.0, positive.Rate, 6);
        Pm4MslkUpperHalfControl shuffled = Assert.Single(report.Controls, c => c.Name == "negative_shuffledAddresses");
        Assert.Equal(0, shuffled.Delta, 6);
        Assert.True(shuffled.Passed);
        Pm4MslkUpperHalfControl wrong = Assert.Single(report.Controls, c => c.Name == "negative_wrongTarget");
        Assert.Equal(0, wrong.Delta, 6);
        Assert.True(wrong.Passed);
    }

    [Fact]
    public void EmptyRealGroupDoesNotManufactureControlDelta()
    {
        // Real: one present-target link. Wrong target (2,0) exists but has zero MSUR surfaces,
        // so the control reclassifies the link into the otherwise-empty out-of-range group.
        var source = Tile("development_00_00.pm4", 0, 0, 1, Link(0xFFFF, 1, 0, 0));
        var target = Tile("development_01_00.pm4", 1, 0, 1);
        var emptyTarget = Tile("development_02_00.pm4", 2, 0, 0);

        var report = Pm4MslkUpperHalfProbe.Analyze([source, target, emptyTarget]);

        Assert.Equal(0, Assert.Single(report.Groups, g => g.Label == "out-of-range").Links);
        Pm4MslkUpperHalfControl wrong = Assert.Single(report.Controls, c => c.Name == "negative_wrongTarget");
        Assert.Equal(0, wrong.Delta, 6);
        Assert.True(wrong.Passed);
    }

    [Fact]
    public void DistributionReportsOtherConstantsAndVariedBits()
    {
        var source = Tile("development_00_00.pm4", 0, 0, 1,
            Link(0xFFFF, 0, 0, 0), Link(0xFFFF, 0, 0, 0),
            Link(0x1234, 0, 0, 0), Link(0x1234, 0, 0, 0),
            Link(0xABCD, 0, 0, 0));

        var report = Pm4MslkUpperHalfProbe.Analyze([source]);

        Pm4MslkUpperHalfGroup present = Assert.Single(report.Groups, g => g.Label == "present-target");
        Assert.Equal(5, present.Links);
        Assert.Equal(2, present.FffffCount);
        Assert.Equal(3, present.NonFffffCount);
        Assert.Equal(3, present.DistinctUpperHalves);
        // Tie-break is count descending, then upper-half value ascending.
        Assert.Equal(0x1234, present.Distribution[0].UpperHalf);
        Assert.Equal(2, present.Distribution[0].Count);
        Assert.Equal(0xFFFF, present.Distribution[1].UpperHalf);
        Assert.Equal(2, present.Distribution[1].Count);
        Assert.Equal(0xABCD, present.Distribution[2].UpperHalf);
        Assert.Equal(1, present.Distribution[2].Count);
    }

    [Fact]
    public void ZeroByteAndMissingCompanionDoNotCrash()
    {
        var input = Tile("development_00_00.pm4", 0, 0, 1, Link(0xFFFF, 0, 0, 0));

        var missing = Pm4MslkUpperHalfProbe.Analyze(
            [input], filesZeroByte: 3,
            companion: new Pm4MslkUpperHalfCompanionCensus(false, 0, 0));
        Assert.True(Assert.Single(missing.Controls, c => c.Name == "fixture_zeroByteMissingCompanion").Passed);
        Assert.False(missing.Companion.Present);
        Assert.Equal(3, missing.FilesZeroByte);

        var withCompanion = Pm4MslkUpperHalfProbe.Analyze(
            [input], filesZeroByte: 1,
            companion: new Pm4MslkUpperHalfCompanionCensus(true, 4, 2));
        Assert.True(Assert.Single(withCompanion.Controls, c => c.Name == "fixture_zeroByteMissingCompanion").Passed);
        Assert.Equal(2, withCompanion.Companion.FilesZeroByte);
    }

    private static Pm4MslkUpperHalfInput Tile(
        string fileId, int x, int y, int surfaceCount, params Pm4MslkEntry[] mslk)
    {
        var surfaces = new Pm4MsurEntry[surfaceCount];
        for (int i = 0; i < surfaceCount; i++)
            surfaces[i] = new Pm4MsurEntry(3, 3, 1, 0, Vector3.UnitZ, 0, 0, 0, 0);
        return new Pm4MslkUpperHalfInput(fileId, x, y, surfaces, mslk);
    }

    private static Pm4MslkEntry Link(uint upper, int targetX, int targetY, int refIndex)
    {
        uint linkId = (upper << 16)
                      | (uint)(targetX & 0xFF)
                      | ((uint)(targetY & 0xFF) << 8);
        return new Pm4MslkEntry(1, 0, 0, 1, 0, 1, linkId, (ushort)refIndex, 0);
    }
}
