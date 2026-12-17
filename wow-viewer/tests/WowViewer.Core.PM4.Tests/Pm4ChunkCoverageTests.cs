using System.Buffers.Binary;
using WowViewer.Tool.Inspect;
using Xunit;

namespace WowViewer.Core.PM4.Tests;

/// <summary>
/// Synthetic coverage for the Spec 324 US2 chunk-coverage audit. These tests exercise the gap and
/// chunk-size-mismatch arithmetic only; they are not evidence of real-file semantics.
/// </summary>
public sealed class Pm4ChunkCoverageTests : IDisposable
{
    private readonly string _dir;

    public Pm4ChunkCoverageTests()
    {
        _dir = Path.Combine(AppContext.BaseDirectory, "pm4-coverage-tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(_dir);
    }

    public void Dispose()
    {
        if (Directory.Exists(_dir))
            Directory.Delete(_dir, recursive: true);
    }

    private static byte[] CleanFile()
        => Pm4AuditTestFixtures.Concat(
            Pm4AuditTestFixtures.Mver(),
            Pm4AuditTestFixtures.Mshd(),
            Pm4AuditTestFixtures.Mslk());

    [Fact]
    public void CleanFileIsCoveredWithNoGapsOrMismatches()
    {
        Pm4AuditTestFixtures.WriteFile(_dir, "development_00_00.pm4", CleanFile());

        ChunkCoverageSummary summary = Pm4ChunkCoverageSupport.AnalyzeDirectory(_dir);

        ChunkCoverageReport report = Assert.Single(summary.Files);
        Assert.Equal("covered", report.Disposition);
        Assert.Empty(report.UncoveredRanges);
        Assert.Empty(report.ChunkSizeMismatches);
        Assert.Equal(report.FileSize, report.ChunkCoveredBytes);
        Assert.Equal(0, summary.TotalUncoveredBytes);
    }

    [Fact]
    public void TrailingBytesAreReportedAsAnUncoveredRange()
    {
        byte[] clean = CleanFile();
        byte[] trailing = [0xDE, 0xAD, 0xBE, 0xEF, 0x01];
        Pm4AuditTestFixtures.WriteFile(_dir, "development_00_00.pm4", Pm4AuditTestFixtures.Concat(clean, trailing));

        ChunkCoverageSummary summary = Pm4ChunkCoverageSupport.AnalyzeDirectory(_dir);

        ChunkCoverageReport report = Assert.Single(summary.Files);
        Assert.Equal("gap", report.Disposition);
        UncoveredRange range = Assert.Single(report.UncoveredRanges);
        Assert.Equal(clean.Length, range.Offset);
        Assert.Equal(trailing.Length, range.Length);
        Assert.Equal("DEADBEEF01", range.Hex);
        Assert.Equal(trailing.Length, summary.TotalUncoveredBytes);
    }

    [Fact]
    public void ChunkSizeNotAMultipleOfRecordStrideIsReportedAsMismatch()
    {
        // MSLK stride is 20; a 21-byte payload leaves a 1-byte remainder.
        byte[] badMslk = Pm4AuditTestFixtures.Chunk("MSLK", new byte[21]);
        byte[] file = Pm4AuditTestFixtures.Concat(Pm4AuditTestFixtures.Mver(), badMslk);
        Pm4AuditTestFixtures.WriteFile(_dir, "development_00_00.pm4", file);

        ChunkCoverageSummary summary = Pm4ChunkCoverageSupport.AnalyzeDirectory(_dir);

        ChunkCoverageReport report = Assert.Single(summary.Files);
        Assert.Equal("gap", report.Disposition);
        ChunkSizeMismatch mismatch = Assert.Single(report.ChunkSizeMismatches);
        Assert.Equal("MSLK", mismatch.Chunk);
        Assert.Equal(21, mismatch.Declared);
        Assert.Equal(20, mismatch.RecordSum);
        Assert.Equal(1, mismatch.Remainder);
    }

    [Fact]
    public void ZeroByteFileIsStub()
    {
        Pm4AuditTestFixtures.WriteFile(_dir, "development_00_00.pm4", []);

        ChunkCoverageSummary summary = Pm4ChunkCoverageSupport.AnalyzeDirectory(_dir);

        ChunkCoverageReport report = Assert.Single(summary.Files);
        Assert.Equal("stub", report.Disposition);
        Assert.Equal(1, summary.FilesStub);
    }
}
