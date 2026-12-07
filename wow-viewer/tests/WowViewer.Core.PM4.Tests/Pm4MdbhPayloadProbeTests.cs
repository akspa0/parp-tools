using System.Text.Json;
using WowViewer.Core.PM4.Research;
using Xunit;

namespace WowViewer.Core.PM4.Tests;

/// <summary>
/// Synthetic coverage for the Spec 279 Q13 MDBH/MDBI/MDBF payload probe: raw decode, the two rivals
/// (MODF uniqueId payload vs other raw encoding), the MDOS cross-check and every control. These
/// tests exercise arithmetic and wiring only; they are not evidence of real-file semantics (see the
/// phase receipt and the measured JSON report).
/// </summary>
public sealed class Pm4MdbhPayloadProbeTests
{
    [Fact]
    public void MdbiWordsMatchSameTileModfUniqueIds()
    {
        Pm4MdbhTileInput tile = Tile(0, 0, 10, [Word(0x11223344), Word(0x55667788)], [], []);
        Pm4MdbhCompanionTile companion = Companion(0, 0, [0x11223344, 0x55667788, 0x99999999], []);

        Pm4MdbhPayloadReport report = Pm4MdbhPayloadProbe.Analyze([tile], [companion]);

        Assert.Equal(2, report.MdbiSameTile.Denominator);
        Assert.Equal(2, report.MdbiSameTile.Hits);
        Assert.Equal(1.0, report.MdbiSameTile.Rate, 6);
        Assert.Equal(2, report.MdbiNineTile.Hits);
        Assert.Equal(2, report.MdbiRecords);
    }

    [Fact]
    public void NeighbourOnlyMatchSeparatesSameTileFromNineTile()
    {
        Pm4MdbhTileInput tile = Tile(0, 0, 10, [Word(0xAABBCCDD)], [], []);
        Pm4MdbhCompanionTile own = Companion(0, 0, [0x11111111], []);
        Pm4MdbhCompanionTile neighbour = Companion(1, 0, [0xAABBCCDD], []);

        Pm4MdbhPayloadReport report = Pm4MdbhPayloadProbe.Analyze([tile], [own, neighbour]);

        Assert.Equal(0, report.MdbiSameTile.Hits);
        Assert.Equal(1, report.MdbiNineTile.Hits);
        Assert.Equal(1.0, report.MdbiNineTile.Rate, 6);
    }

    [Fact]
    public void MdbfPathsResolveCaseInsensitivelyAcrossSeparators()
    {
        Pm4MdbhTileInput tile = Tile(0, 0, 10, [],
            [Mdbf("World\\wmo\\Keep\\Keep_damaged.wmo"), Mdbf("World/wmo/Keep/Keep_intact.wmo")], []);
        Pm4MdbhCompanionTile companion = Companion(0, 0, [],
            ["WORLD\\WMO\\KEEP\\KEEP_DAMAGED.WMO", "WORLD\\WMO\\KEEP\\KEEP_INTACT.WMO"]);

        Pm4MdbhPayloadReport report = Pm4MdbhPayloadProbe.Analyze([tile], [companion]);

        Assert.Equal(2, report.MdbfRecords);
        Assert.Equal(2, report.MdbfNonEmpty);
        Assert.Equal(2, report.MdbfSameTile.Denominator);
        Assert.Equal(2, report.MdbfSameTile.Hits);
        Assert.Equal(1.0, report.MdbfNineTile.Rate, 6);
    }

    [Fact]
    public void ZeroLengthMdbfPayloadsAreReportedButExcludedFromRate()
    {
        Pm4MdbhTileInput tile = Tile(0, 0, 10, [],
            [Mdbf("World\\wmo\\Keep\\Keep.wmo"), Mdbf("")], []);
        Pm4MdbhCompanionTile companion = Companion(0, 0, [], ["WORLD\\WMO\\KEEP\\KEEP.WMO"]);

        Pm4MdbhPayloadReport report = Pm4MdbhPayloadProbe.Analyze([tile], [companion]);

        Assert.Equal(2, report.MdbfRecords);
        Assert.Equal(1, report.MdbfNonEmpty);
        Assert.Equal(1, report.MdbfSameTile.Denominator);
        Assert.Equal(1, report.MdbfSameTile.Hits);
        Assert.Equal(1.0, report.MdbfSameTile.Rate, 6);
    }

    [Fact]
    public void MdosWord0CrossCheckMatchesMdbi()
    {
        Pm4MdbhTileInput tile = Tile(0, 0, 10, [Word(0x11223344), Word(0x55667788)], [],
            [0x11223344, 0x55667788, 0xDEADBEEF]);
        Pm4MdbhCompanionTile companion = Companion(0, 0, [0x11223344, 0x55667788], []);

        Pm4MdbhPayloadReport report = Pm4MdbhPayloadProbe.Analyze([tile], [companion]);

        Assert.Equal(3, report.MdosCrossCheck.MdosWords);
        Assert.Equal(2, report.MdosCrossCheck.MatchedMdbi);
        Assert.Equal(2.0 / 3.0, report.MdosCrossCheck.Rate, 6);
    }

    [Fact]
    public void MdosZeroWordIsExcludedFromCrossCheckDenominator()
    {
        Pm4MdbhTileInput tile = Tile(0, 0, 10, [Word(0x11223344)], [], [0, 0x11223344]);
        Pm4MdbhCompanionTile companion = Companion(0, 0, [0x11223344], []);

        Pm4MdbhPayloadReport report = Pm4MdbhPayloadProbe.Analyze([tile], [companion]);

        Assert.Equal(2, report.MdosCrossCheck.MdosWords);
        Assert.Equal(1, report.MdosCrossCheck.MdosNonEmpty);
        Assert.Equal(1, report.MdosCrossCheck.MatchedMdbi);
        Assert.Equal(1.0, report.MdosCrossCheck.Rate, 6);
        Assert.Contains("zero-word record(s) excluded", report.MdosCrossCheck.Note, StringComparison.Ordinal);
    }

    [Fact]
    public void ShuffledControlSeparatesFromPositive()
    {
        // 1 true hit out of 1 MDBI word; the shuffled pool is large enough that the truncated
        // control set almost certainly excludes the true word with the fixed seed.
        Pm4MdbhTileInput tile = Tile(0, 0, 10, [Word(0x00000001)], [], []);
        var companions = new List<Pm4MdbhCompanionTile> { Companion(0, 0, [0x00000001], []) };
        for (uint i = 2; i <= 40; i++)
            companions.Add(Companion((int)(i % 16), (int)(i / 16), [i], []));

        Pm4MdbhPayloadReport report = Pm4MdbhPayloadProbe.Analyze([tile], companions);

        Pm4MdbhControl positive = Assert.Single(report.Controls, c => c.Name == "positive_mdbiNineTile");
        Pm4MdbhControl shuffled = Assert.Single(report.Controls, c => c.Name == "negative_shuffledUniqueIds");
        Assert.True(positive.Passed);
        Assert.Equal(1.0, positive.Rate, 6);
        Assert.True(shuffled.Delta > 0.5, $"expected separation, got {shuffled.Delta:F4}");
        Assert.True(shuffled.Passed);
    }

    [Fact]
    public void WrongTileControlSeparatesFromPositive()
    {
        Pm4MdbhTileInput tile = Tile(0, 0, 10, [Word(0x00000001)], [], []);
        Pm4MdbhCompanionTile own = Companion(0, 0, [0x00000001], []);
        Pm4MdbhCompanionTile wrong = Companion(5, 5, [0x0000FFFF], []);

        Pm4MdbhPayloadReport report = Pm4MdbhPayloadProbe.Analyze([tile], [own, wrong]);

        Pm4MdbhControl positive = Assert.Single(report.Controls, c => c.Name == "positive_mdbiNineTile");
        Pm4MdbhControl wrongControl = Assert.Single(report.Controls, c => c.Name == "wrongTarget_wrongTileMdbi");
        Assert.True(positive.Passed);
        Assert.Equal(0.0, wrongControl.Rate, 6);
        Assert.Equal(1.0, wrongControl.Delta, 6);
        Assert.True(wrongControl.Passed);
    }

    [Fact]
    public void MissingAndZeroByteCompanionDoNotCrash()
    {
        Pm4MdbhTileInput tile = Tile(0, 0, 10, [Word(0x11223344)], [Mdbf("World\\wmo\\Keep\\Keep.wmo")], []);
        Pm4MdbhCompanionTile missing = new("0_0", 0, 0, false, false, [], []);
        Pm4MdbhCompanionTile zeroByte = new("1_0", 1, 0, true, true, [], []);

        Pm4MdbhPayloadReport report = Pm4MdbhPayloadProbe.Analyze(
            [tile], [missing, zeroByte], filesZeroByte: 2,
            companionCensus: new Pm4MdbhCompanionCensus(1, 1, 1, 0));

        Assert.Equal(0, report.MdbiNineTile.Hits);
        Assert.Equal(0, report.MdbfNineTile.Hits);
        Pm4MdbhControl fixture = Assert.Single(report.Controls, c => c.Name == "fixture_zeroByteMissingCompanion");
        Assert.True(fixture.Passed);
        Assert.Contains("zero-byte=1", fixture.Criterion, StringComparison.Ordinal);
        Assert.Contains("missing=1", fixture.Criterion, StringComparison.Ordinal);
    }

    [Fact]
    public void RawHexIsBoundedAndReportIsJsonSerializable()
    {
        byte[] longPayload = Enumerable.Range(0, Pm4MdbhPayloadProbe.MaxHexBytes + 20)
            .Select(i => (byte)i).ToArray();
        Pm4MdbfRawRecord record = new(0, longPayload.Length,
            Convert.ToHexString(longPayload[..Pm4MdbhPayloadProbe.MaxHexBytes]) + "...", "path", "");
        Pm4MdbhTileInput tile = Tile(0, 0, 10, [], [record], []);

        Pm4MdbhPayloadReport report = Pm4MdbhPayloadProbe.Analyze([tile], []);

        Assert.EndsWith("...", report.Tiles[0].MdbfRecords[0].Hex, StringComparison.Ordinal);
        string json = JsonSerializer.Serialize(report);
        Assert.Contains("mdbiNineTile", json, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("generatedAt", json, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("20261206", report.Controls[1].Criterion, StringComparison.Ordinal);
    }

    private static Pm4MdbhTileInput Tile(
        int x, int y, uint mdbh,
        IReadOnlyList<Pm4MdbiRawWord> mdbi,
        IReadOnlyList<Pm4MdbfRawRecord> mdbf,
        IReadOnlyList<uint> mdos)
        => new($"development_{x:00}_{y:00}.pm4", x, y, mdbh, mdbi, mdbf, mdos);

    private static Pm4MdbhCompanionTile Companion(
        int x, int y, IReadOnlyList<uint> uniqueIds, IReadOnlyList<string> paths)
        => new($"{x}_{y}", x, y, true, false, uniqueIds, paths);

    private static Pm4MdbiRawWord Word(uint word)
        => new(0, $"{word:X8}", word);

    private static Pm4MdbfRawRecord Mdbf(string path)
        => new(0, path.Length + 1, Convert.ToHexString(System.Text.Encoding.ASCII.GetBytes(path)), path, "");
}
