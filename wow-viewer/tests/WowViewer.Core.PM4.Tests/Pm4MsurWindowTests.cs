using WowViewer.Tool.Inspect;
using Xunit;

namespace WowViewer.Core.PM4.Tests;

/// <summary>
/// Synthetic coverage for the Spec 324 US4 MSUR window-layout audit. These tests exercise the
/// contiguity, coverage and first-use-order arithmetic only; they are not evidence of real-file
/// semantics.
/// </summary>
public sealed class Pm4MsurWindowTests : IDisposable
{
    private readonly string _dir;

    public Pm4MsurWindowTests()
    {
        _dir = Path.Combine(AppContext.BaseDirectory, "pm4-window-tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(_dir);
    }

    public void Dispose()
    {
        if (Directory.Exists(_dir))
            Directory.Delete(_dir, recursive: true);
    }

    private static byte[] ContiguousFile()
        => Pm4AuditTestFixtures.Concat(
            Pm4AuditTestFixtures.Mver(),
            Pm4AuditTestFixtures.Msur(msviFirstIndex: 0, indexCount: 3, mslkFirstIndex: 0, mslkCount: 1),
            Pm4AuditTestFixtures.Msur(msviFirstIndex: 3, indexCount: 3, mslkFirstIndex: 1, mslkCount: 1),
            Pm4AuditTestFixtures.Msvi(0, 1, 2, 3, 4, 5),
            Pm4AuditTestFixtures.Msvt(6),
            Pm4AuditTestFixtures.Mslk(),
            Pm4AuditTestFixtures.Mslk());

    [Fact]
    public void ContiguousWindowsAreReportedContiguous()
    {
        Pm4AuditTestFixtures.WriteFile(_dir, "development_00_00.pm4", ContiguousFile());

        WindowLayoutSummary summary = Pm4MsurWindowSupport.AnalyzeDirectory(_dir);

        WindowLayoutReport report = Assert.Single(summary.Files);
        Assert.Equal("contiguous", report.Disposition);
        Assert.Equal(2, report.MsurCount);
        Assert.True(report.MsviContiguous);
        Assert.True(report.MslkContiguous);
        Assert.True(report.MsvtFirstUseOrder);
        Assert.Empty(report.Gaps);
        Assert.Equal(1, summary.MsviPairs);
        Assert.Equal(1, summary.MsviFits);
        Assert.Equal(1, summary.MslkPairs);
        Assert.Equal(1, summary.MslkFits);
        Assert.Equal(1, summary.MsvtFirstUseFiles);
    }

    [Fact]
    public void MsviGapIsReportedWithIndexAndRange()
    {
        byte[] file = Pm4AuditTestFixtures.Concat(
            Pm4AuditTestFixtures.Mver(),
            Pm4AuditTestFixtures.Msur(msviFirstIndex: 0, indexCount: 3, mslkFirstIndex: 0, mslkCount: 1),
            Pm4AuditTestFixtures.Msur(msviFirstIndex: 4, indexCount: 3, mslkFirstIndex: 1, mslkCount: 1),
            Pm4AuditTestFixtures.Msvi(0, 1, 2, 3, 4, 5, 6),
            Pm4AuditTestFixtures.Msvt(7),
            Pm4AuditTestFixtures.Mslk(),
            Pm4AuditTestFixtures.Mslk());
        Pm4AuditTestFixtures.WriteFile(_dir, "development_00_00.pm4", file);

        WindowLayoutSummary summary = Pm4MsurWindowSupport.AnalyzeDirectory(_dir);

        WindowLayoutReport report = Assert.Single(summary.Files);
        Assert.Equal("gap", report.Disposition);
        Assert.False(report.MsviContiguous);
        WindowGap gap = Assert.Single(report.Gaps, g => g.Kind == "msvi-gap");
        Assert.Equal(0, gap.MsurIndex);
        Assert.Equal(3, gap.Start);
        Assert.Equal(4, gap.End);
        Assert.Equal(1, summary.FilesWithGap);
    }

    [Fact]
    public void NonFirstUseVertexOrderIsReported()
    {
        byte[] file = Pm4AuditTestFixtures.Concat(
            Pm4AuditTestFixtures.Mver(),
            Pm4AuditTestFixtures.Msur(msviFirstIndex: 0, indexCount: 3, mslkFirstIndex: 0, mslkCount: 1),
            Pm4AuditTestFixtures.Msur(msviFirstIndex: 3, indexCount: 3, mslkFirstIndex: 1, mslkCount: 1),
            Pm4AuditTestFixtures.Msvi(0, 2, 1, 3, 4, 5),
            Pm4AuditTestFixtures.Msvt(6),
            Pm4AuditTestFixtures.Mslk(),
            Pm4AuditTestFixtures.Mslk());
        Pm4AuditTestFixtures.WriteFile(_dir, "development_00_00.pm4", file);

        WindowLayoutSummary summary = Pm4MsurWindowSupport.AnalyzeDirectory(_dir);

        WindowLayoutReport report = Assert.Single(summary.Files);
        Assert.False(report.MsvtFirstUseOrder);
        Assert.Equal("gap", report.Disposition);
    }

    [Fact]
    public void FileWithoutSurfacesIsNoObjects()
    {
        Pm4AuditTestFixtures.WriteFile(_dir, "development_00_00.pm4",
            Pm4AuditTestFixtures.Concat(Pm4AuditTestFixtures.Mver(), Pm4AuditTestFixtures.Mshd()));

        WindowLayoutSummary summary = Pm4MsurWindowSupport.AnalyzeDirectory(_dir);

        WindowLayoutReport report = Assert.Single(summary.Files);
        Assert.Equal("no-objects", report.Disposition);
        Assert.Equal(0, summary.FilesWithObjects);
    }
}
