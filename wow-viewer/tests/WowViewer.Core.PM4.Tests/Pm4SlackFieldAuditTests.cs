using WowViewer.Tool.Inspect;
using Xunit;

namespace WowViewer.Core.PM4.Tests;

/// <summary>
/// Synthetic coverage for the Spec 324 US1 slack-field audit. These tests exercise the variance
/// arithmetic and outlier reporting only; they are not evidence of real-file semantics.
/// </summary>
public sealed class Pm4SlackFieldAuditTests : IDisposable
{
    private readonly string _dir;

    public Pm4SlackFieldAuditTests()
    {
        _dir = Path.Combine(AppContext.BaseDirectory, "pm4-slack-tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(_dir);
    }

    public void Dispose()
    {
        if (Directory.Exists(_dir))
            Directory.Delete(_dir, recursive: true);
    }

    private static byte[] CleanFile(ushort mslkPadding = 0)
        => Pm4AuditTestFixtures.Concat(
            Pm4AuditTestFixtures.Mver(),
            Pm4AuditTestFixtures.Mshd(a: 1, b: 2, c: 3),
            Pm4AuditTestFixtures.Mslk(padding: mslkPadding),
            Pm4AuditTestFixtures.Mprl(),
            Pm4AuditTestFixtures.Msur(),
            Pm4AuditTestFixtures.Mprr(Pm4AuditTestFixtures.Leaf(0, 0x03, 0, 0, 31, 31)));

    [Fact]
    public void ConstantFieldsAreReportedConstant()
    {
        Pm4AuditTestFixtures.WriteFile(_dir, "development_00_00.pm4", CleanFile());
        Pm4AuditTestFixtures.WriteFile(_dir, "development_00_01.pm4", CleanFile());

        SlackFieldAuditReport report = Pm4SlackFieldAuditSupport.AnalyzeDirectory(_dir);

        Assert.Equal(2, report.FilesTotal);
        Assert.Equal(2, report.FilesNonZero);
        Assert.Equal(0, report.FilesStub);

        SlackFieldAudit mshdZero = report.Fields.Single(f => f.Field == "MSHD.zero0");
        Assert.Equal("constant", mshdZero.Disposition);
        Assert.Equal(1, mshdZero.DistinctValues);
        Assert.Equal(2, mshdZero.Counts["0x0"]);

        SlackFieldAudit mslk = report.Fields.Single(f => f.Field == "MSLK.0x02");
        Assert.Equal("constant", mslk.Disposition);

        SlackFieldAudit mprl02 = report.Fields.Single(f => f.Field == "MPRL.0x02");
        Assert.Equal("constant", mprl02.Disposition);
        Assert.Equal(2, mprl02.Counts["-1"]);

        SlackFieldAudit mprl06 = report.Fields.Single(f => f.Field == "MPRL.0x06");
        Assert.Equal("constant", mprl06.Disposition);
        Assert.Equal(2, mprl06.Counts["0x8000"]);

        SlackFieldAudit msur03 = report.Fields.Single(f => f.Field == "MSUR.0x03");
        Assert.Equal("constant", msur03.Disposition);

        SlackFieldAudit mprr06 = report.Fields.Single(f => f.Field == "MPRR.leaf.0x06");
        Assert.Equal("constant", mprr06.Disposition);
    }

    [Fact]
    public void MshdRectangleFieldsAreReportedSignalWithRival()
    {
        byte[] fileA = Pm4AuditTestFixtures.Concat(
            Pm4AuditTestFixtures.Mver(),
            Pm4AuditTestFixtures.Mshd(a: 1, b: 2, c: 3),
            Pm4AuditTestFixtures.Mslk(),
            Pm4AuditTestFixtures.Mprl(),
            Pm4AuditTestFixtures.Msur(),
            Pm4AuditTestFixtures.Mprr(Pm4AuditTestFixtures.Leaf(0, 0x03, 0, 0, 31, 31)));
        byte[] fileB = Pm4AuditTestFixtures.Concat(
            Pm4AuditTestFixtures.Mver(),
            Pm4AuditTestFixtures.Mshd(a: 10, b: 20, c: 30),
            Pm4AuditTestFixtures.Mslk(),
            Pm4AuditTestFixtures.Mprl(),
            Pm4AuditTestFixtures.Msur(),
            Pm4AuditTestFixtures.Mprr(Pm4AuditTestFixtures.Leaf(0, 0x03, 0, 0, 31, 31)));
        Pm4AuditTestFixtures.WriteFile(_dir, "development_00_00.pm4", fileA);
        Pm4AuditTestFixtures.WriteFile(_dir, "development_00_01.pm4", fileB);

        SlackFieldAuditReport report = Pm4SlackFieldAuditSupport.AnalyzeDirectory(_dir);

        foreach (string field in new[] { "MSHD.a", "MSHD.b", "MSHD.c" })
        {
            SlackFieldAudit audit = report.Fields.Single(f => f.Field == field);
            Assert.Equal("signal", audit.Disposition);
            Assert.NotNull(audit.Rival);
        }
    }

    [Fact]
    public void OneOutlierIsReportedAndNotAveragedAway()
    {
        Pm4AuditTestFixtures.WriteFile(_dir, "development_00_00.pm4", CleanFile(mslkPadding: 0));
        Pm4AuditTestFixtures.WriteFile(_dir, "development_00_01.pm4", CleanFile(mslkPadding: 0));
        Pm4AuditTestFixtures.WriteFile(_dir, "development_00_02.pm4", CleanFile(mslkPadding: 7));

        SlackFieldAuditReport report = Pm4SlackFieldAuditSupport.AnalyzeDirectory(_dir);

        SlackFieldAudit mslk = report.Fields.Single(f => f.Field == "MSLK.0x02");
        Assert.Equal("signal", mslk.Disposition);
        Assert.Equal(2, mslk.DistinctValues);
        Assert.Equal(2, mslk.Counts["0x0"]);
        Assert.Equal(1, mslk.Counts["0x7"]);
        SlackFieldOutlier outlier = Assert.Single(mslk.Outliers);
        Assert.Equal("development_00_02.pm4", outlier.File);
        Assert.Equal("0x7", outlier.Value);
        Assert.NotNull(mslk.Rival);
    }

    [Fact]
    public void EmptyCorpusIsInsufficientData()
    {
        SlackFieldAuditReport report = Pm4SlackFieldAuditSupport.AnalyzeDirectory(_dir);

        Assert.Equal(0, report.FilesTotal);
        Assert.All(report.Fields, f => Assert.Equal("insufficient-data", f.Disposition));
    }
}
