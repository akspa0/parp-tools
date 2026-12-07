using System.Numerics;
using System.Text.Json;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using Xunit;

namespace WowViewer.Core.PM4.Tests;

/// <summary>
/// Synthetic coverage for the Spec 279 Q14 MDOS/MDSF association probe: both rivals, both
/// directions, the legacy invalid-index reading and every control. These tests exercise arithmetic
/// and wiring only; they are not evidence of real-file semantics (see the phase receipt and the
/// measured JSON report).
/// </summary>
public sealed class Pm4MdosMdsfAssociationProbeTests
{
    [Fact]
    public void MdsfWord0AddressesDestructibleMsurAndWord1AddressesPlacementId()
    {
        Pm4MdosMdsfReport report = Pm4MdosMdsfAssociationProbe.Analyze([DominantTile()]);

        Pm4MdosMdsfGroup msur = Assert.Single(report.Groups,
            g => g.Label == "MDSF.word0 -> destructible MSUR class 0x10-0x15");
        Pm4MdosMdsfGroup mdos = Assert.Single(report.Groups,
            g => g.Label == "MDSF.word1 -> MDOS.word0 is a placement uniqueId");
        Assert.Equal(6, msur.Denominator);
        Assert.Equal(6, msur.Hits);
        Assert.Equal(1.0, msur.Rate, 6);
        Assert.Equal(6, mdos.Denominator);
        Assert.Equal(6, mdos.Hits);
        Assert.Equal(1.0, mdos.Rate, 6);
        Assert.Equal(6, report.MdsfRecords);
        Assert.Equal(10, report.MdosRecords);
        Assert.Equal(1, report.DestructibleMsurRecords);
    }

    [Fact]
    public void BothDirectionsCountIncomingReferences()
    {
        Pm4MdosMdsfReport report = Pm4MdosMdsfAssociationProbe.Analyze([DominantTile()]);

        Assert.Equal(10, report.MdosDirection.Population);
        Assert.Equal(1, report.MdosDirection.Referenced);
        Assert.Equal(9, report.MdosDirection.Unreferenced);
        Assert.Equal(6, report.MdosDirection.TotalReferences);
        Assert.Equal(6, report.MdosDirection.MaxReferencesPerTarget);
        Assert.Equal(0.1, report.MdosDirection.ReferencedRate, 6);

        Assert.Equal(1, report.MsurDirection.Population);
        Assert.Equal(1, report.MsurDirection.Referenced);
        Assert.Equal(0, report.MsurDirection.Unreferenced);
        Assert.Equal(6, report.MsurDirection.TotalReferences);
        Assert.Equal(1.0, report.MsurDirection.ReferencedRate, 6);
    }

    [Fact]
    public void StateIndexRivalIsRefutedByWord1Range()
    {
        Pm4MdosMdsfReport report = Pm4MdosMdsfAssociationProbe.Analyze([DominantTile()]);

        Pm4MdosMdsfGroup stateEnum = Assert.Single(report.Groups,
            g => g.Label == "MDSF.word1 in state enum 0..3");
        Assert.Equal(6, stateEnum.Hits); // word1 == 0 is numerically in 0..3, but it is an MDOS index
        Assert.Equal(1.0, stateEnum.Rate, 6);
        // The rival is decided by the placement-id group and the random-state control, not by this
        // marginal diagnostic: word1 == 0 is ambiguous on a single-record fixture.
        Pm4MdosMdsfControl randomState = Assert.Single(report.Controls,
            c => c.Name == "wrongDomain_randomMdosState");
        Assert.Equal(0, randomState.Hits);
        Assert.True(randomState.Passed);
    }

    [Fact]
    public void LegacyInvalidIndexReadingIsLow()
    {
        Pm4MdosMdsfReport report = Pm4MdosMdsfAssociationProbe.Analyze([DominantTile()]);

        Pm4MdosMdsfGroup legacy = Assert.Single(report.Groups,
            g => g.Label == "legacy MDOS.word0 < MDBH.count");
        Assert.Equal(10, legacy.Denominator);
        Assert.Equal(0, legacy.Hits);
        Assert.Equal(0.0, legacy.Rate, 6);
        Pm4MdosMdsfControl control = Assert.Single(report.Controls,
            c => c.Name == "legacy_invalidIndexReading");
        Assert.True(control.Passed);
    }

    [Fact]
    public void WrongDomainRandomIndicesSeparateFromPositive()
    {
        Pm4MdosMdsfReport report = Pm4MdosMdsfAssociationProbe.Analyze([DominantTile()]);

        Pm4MdosMdsfControl randomMsur = Assert.Single(report.Controls,
            c => c.Name == "wrongDomain_randomMsurIndex");
        Pm4MdosMdsfControl randomMdos = Assert.Single(report.Controls,
            c => c.Name == "wrongDomain_randomMdosIndex");
        Assert.Equal(6, randomMsur.Denominator);
        Assert.Equal(0, randomMsur.Hits);
        Assert.Equal(1.0, randomMsur.Delta, 6);
        Assert.True(randomMsur.Passed);
        Assert.Equal(6, randomMdos.Denominator);
        Assert.Equal(0, randomMdos.Hits);
        Assert.Equal(1.0, randomMdos.Delta, 6);
        Assert.True(randomMdos.Passed);
    }

    [Fact]
    public void ShuffledPairLabelsCollapseThePairwiseAssociation()
    {
        Pm4MdosMdsfTileInput tile = PairedTile();
        Pm4MdosMdsfReport report = Pm4MdosMdsfAssociationProbe.Analyze([tile]);

        Pm4MdosMdsfGroup pair = Assert.Single(report.Groups,
            g => g.Label == "MDSF (word0,word1) modal-pair consistency");
        Assert.Equal(16, pair.Hits);
        Assert.Equal(1.0, pair.Rate, 6);
        Pm4MdosMdsfControl shuffled = Assert.Single(report.Controls,
            c => c.Name == "negative_shuffledPairLabels");
        Assert.True(shuffled.Delta >= Pm4MdosMdsfAssociationProbe.ControlSeparationThreshold,
            $"expected pair separation, got {shuffled.Delta:F4} (rate {shuffled.Rate:F4})");
        Assert.True(shuffled.Passed);
    }

    [Fact]
    public void WrongTilePlacementPoolSeparatesFromPositive()
    {
        Pm4MdosMdsfTileInput own = DominantTile();
        Pm4MdosMdsfTileInput wrong = new("development_05_05.pm4", 5, 5, 1,
            [0xCCCC_CCCC], [Surface(0x02)], [new Pm4MdosEntry(0xCCCC_CCCC, 0)], []);
        Pm4MdosMdsfReport report = Pm4MdosMdsfAssociationProbe.Analyze([own, wrong]);

        Pm4MdosMdsfControl control = Assert.Single(report.Controls,
            c => c.Name == "wrongTarget_wrongTilePlacementPool");
        Assert.Equal(0, control.Hits);
        Assert.Equal(1.0, control.Delta, 6);
        Assert.True(control.Passed);
    }

    [Fact]
    public void OutOfRangeIndicesAreCountedNotThrown()
    {
        Pm4MdosMdsfTileInput tile = new("development_00_00.pm4", 0, 0, 1, [0xAAAA],
            [Surface(0x10)], [new Pm4MdosEntry(0xAAAA, 0)],
            [new Pm4MdsfEntry(99, 99), new Pm4MdsfEntry(0, 0)]);

        Pm4MdosMdsfReport report = Pm4MdosMdsfAssociationProbe.Analyze([tile]);

        Pm4MdosMdsfGroup msurRange = Assert.Single(report.Groups, g => g.Label == "MDSF.word0 in MSUR range");
        Pm4MdosMdsfGroup mdosRange = Assert.Single(report.Groups, g => g.Label == "MDSF.word1 in MDOS range");
        Assert.Equal(1, msurRange.Hits);
        Assert.Equal(1, mdosRange.Hits);
        Assert.Equal(0.5, msurRange.Rate, 6);
        Assert.Equal(0.5, mdosRange.Rate, 6);
    }

    [Fact]
    public void ZeroByteAndMissingCompanionDoNotCrash()
    {
        Pm4MdosMdsfReport report = Pm4MdosMdsfAssociationProbe.Analyze(
            [DominantTile()], filesZeroByte: 2,
            companion: new Pm4MdosMdsfCompanionCensus(true, 3, 1));

        Pm4MdosMdsfControl fixture = Assert.Single(report.Controls,
            c => c.Name == "fixture_zeroByteMissingCompanion");
        Assert.True(fixture.Passed);
        Assert.Contains("zero-byte=1", fixture.Criterion, StringComparison.Ordinal);
        Assert.Contains("skipped=2", fixture.Criterion, StringComparison.Ordinal);
        Assert.Equal(6, report.MdsfRecords); // measurement unchanged by the fixture
    }

    [Fact]
    public void ReportIsJsonSerializableAndSeeded()
    {
        Pm4MdosMdsfReport report = Pm4MdosMdsfAssociationProbe.Analyze([DominantTile()]);

        Assert.Equal(20261206, report.ShuffleSeed);
        string json = JsonSerializer.Serialize(report);
        Assert.Contains("wrongDomain_randomMsurIndex", json, StringComparison.Ordinal);
        Assert.Contains("mdosDirection", json, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("generatedAt", json, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("20261206", report.Controls[2].Criterion, StringComparison.Ordinal);
    }

    // ── Fixtures ────────────────────────────────────────────────────────────────────────────

    /// <summary>
    /// Ten surfaces (only index 0 destructible), ten MDOS records (only index 0 has a placement id
    /// in MDBI), and six MDSF records all pointing at (0,0). Every wrong-domain draw therefore
    /// misses, while both positive groups are 1.0.
    /// </summary>
    private static Pm4MdosMdsfTileInput DominantTile()
    {
        var surfaces = new List<Pm4MsurEntry> { Surface(0x10) };
        for (int i = 1; i < 10; i++)
            surfaces.Add(Surface(0x02));

        var mdos = new List<Pm4MdosEntry> { new(0xAAAA_AAAA, 0) };
        for (int i = 1; i < 10; i++)
            mdos.Add(new Pm4MdosEntry((uint)(0xBBBB_0000 + i), (uint)(i % 4)));

        var mdsf = Enumerable.Range(0, 6)
            .Select(_ => new Pm4MdsfEntry(0, 0)).ToArray();

        return new Pm4MdosMdsfTileInput("development_00_00.pm4", 0, 0, 1,
            [0xAAAA_AAAA], surfaces, mdos, mdsf);
    }

    /// <summary>
    /// Eight destructible surfaces, eight MDOS records with valid placement ids, and two records per
    /// (surface, MDOS) pair. The modal-pair association is exact; a fixed-seed shuffle of word1
    /// rarely gives a surface two identical labels, so the negative control separates strongly.
    /// </summary>
    private static Pm4MdosMdsfTileInput PairedTile()
    {
        byte[] classes = [0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x10, 0x11];
        Pm4MsurEntry[] surfaces = classes.Select(Surface).ToArray();
        Pm4MdosEntry[] mdos = Enumerable.Range(0, 8)
            .Select(i => new Pm4MdosEntry((uint)(0xAAAA_0000 + i), (uint)i)).ToArray();
        var mdsf = new List<Pm4MdsfEntry>();
        for (uint i = 0; i < 8; i++)
            for (int repeat = 0; repeat < 2; repeat++)
                mdsf.Add(new Pm4MdsfEntry(i, i));

        return new Pm4MdosMdsfTileInput("development_00_00.pm4", 0, 0, 8,
            mdos.Select(static e => e.DestructibleBuildingIndex).ToArray(), surfaces, mdos, mdsf);
    }

    private static Pm4MsurEntry Surface(byte groupKey)
        => new(groupKey, 0, 0, 0, Vector3.Zero, 0, 0, 0, 0);
}
