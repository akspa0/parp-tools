using WowViewer.Tool.Inspect;
using Xunit;

namespace WowViewer.Core.PM4.Tests;

/// <summary>
/// Focused synthetic coverage for the PM4 research drive/spec orchestration layer. No real corpus,
/// client root or probe execution is used: manifests, receipts and specs are written under the test
/// assembly's repo-contained directory and removed after each test. Probe execution is replaced by a
/// fake executor so the loop, stop conditions and write containment are tested without measurement.
/// </summary>
public sealed class Pm4ResearchDriveTests : IDisposable
{
    private readonly string _dir;

    public Pm4ResearchDriveTests()
    {
        _dir = Path.Combine(AppContext.BaseDirectory, "pm4-research-drive-tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(_dir);
    }

    public void Dispose()
    {
        if (Directory.Exists(_dir))
            Directory.Delete(_dir, recursive: true);
    }

    private string Write(string name, string content)
    {
        string path = Path.Combine(_dir, name);
        File.WriteAllText(path, content);
        return path;
    }

    private string WriteManifest(string rowsJson, string probesJson = "[]")
        => Write("manifest.json", $$"""
            {
              "schemaVersion": 1,
              "seed": 20261206,
              "corpus": "synthetic/corpus",
              "defaultOutputRoot": "wow-viewer/output/pm4-research/",
              "sourceRegister": "synthetic-register.md",
              "notes": "synthetic",
              "registeredProbes": {{probesJson}},
              "rows": {{rowsJson}}
            }
            """);

    private Pm4ResearchHarnessSupport.ProbeRunResult Pass(Pm4ResearchHarnessSupport.RegisteredProbe probe) => new()
    {
        Probe = probe.Command,
        RowId = probe.RowId ?? "-",
        Outcome = "pass",
        ExitCode = 0,
        Summary = "synthetic pass",
        ReportPath = Path.Combine(_dir, "out", $"{probe.RowId}-{probe.Command}.json"),
    };

    private Pm4ResearchHarnessSupport.ProbeRunResult Fail(Pm4ResearchHarnessSupport.RegisteredProbe probe) => new()
    {
        Probe = probe.Command,
        RowId = probe.RowId ?? "-",
        Outcome = "fail",
        ExitCode = 1,
        Summary = "synthetic failure",
        Reason = "synthetic non-zero exit",
        ReportPath = Path.Combine(_dir, "out", $"{probe.RowId}-{probe.Command}.json"),
    };

    private Pm4ResearchDriveSupport.DriveOptions Options(string manifestPath) => new()
    {
        ManifestPath = manifestPath,
        Corpus = _dir,
        OutputRoot = Path.Combine(_dir, "out"),
        ReceiptDir = _dir,
        SpecPath = Path.Combine(_dir, "out", "probe-spec.json"),
        NoCommit = true,
        GeneratedAtUtc = "2026-12-07T00:00:00Z",
        DateStamp = "2026-12-07",
    };

    // ---------- spec ----------

    [Fact]
    public void BuildProbeSpec_EmitsStructuredSpecForUnregisteredQuestion()
    {
        string manifestPath = WriteManifest("""
            [
              { "id": "Q07", "kind": "format-question", "probed": false, "question": "Remaining MSLK._0x00 bits", "status": "Partially answered", "priority": "Med", "rivals": ["flag 1 fully shared edge", "flag 2 partly shared collinear"], "nextTest": "Re-derive flag semantics from geometry.", "operatorBlocked": false, "probeCommand": null, "fixtures": ["corpus", "companion-adt"] }
            ]
            """);
        Pm4ResearchHarnessSupport.ResearchManifest manifest =
            Pm4ResearchHarnessSupport.LoadManifest(manifestPath);

        Pm4ResearchHarnessSupport.NextRecommendation? recommendation =
            Pm4ResearchDriveSupport.RecommendNextUnregistered(manifest);
        Assert.NotNull(recommendation);

        Pm4ResearchDriveSupport.ProbeSpec spec =
            Pm4ResearchDriveSupport.BuildProbeSpec(recommendation!, manifest);

        Assert.Equal("Q07", spec.Id);
        Assert.Equal(20261206, spec.Seed);
        Assert.Equal(["flag 1 fully shared edge", "flag 2 partly shared collinear"], spec.Rivals);
        Assert.Equal(["corpus", "companion-adt"], spec.Fixtures);
        Assert.Equal(4, spec.Controls.Count);
        Assert.Equal("q07-remaining-mslk-0x00-bits", spec.SuggestedProbeName);
        Assert.Contains("pm4 q07-remaining-mslk-0x00-bits", spec.SuggestedCommand);
        Assert.Equal("Q07", spec.Registration.ManifestRow);
        Assert.Equal("q07-remaining-mslk-0x00-bits", spec.Registration.RegisteredProbesEntry.Command);
        Assert.Equal("Q07", spec.Registration.RegisteredProbesEntry.RowId);
        Assert.Contains("no registered read-only probe", spec.Note, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void RecommendNextUnregistered_SkipsRowsWithRegisteredProbes()
    {
        string manifestPath = WriteManifest(
            """
            [
              { "id": "Q02", "kind": "format-question", "probed": false, "question": "has probe", "status": "Partially answered", "priority": "High", "rivals": [], "nextTest": "t", "operatorBlocked": false, "probeCommand": "probe-a", "fixtures": ["corpus"] },
              { "id": "Q07", "kind": "format-question", "probed": false, "question": "no probe", "status": "Partially answered", "priority": "Med", "rivals": [], "nextTest": "t", "operatorBlocked": false, "probeCommand": null, "fixtures": ["corpus"] }
            ]
            """,
            """
            [ { "command": "probe-a", "rowId": "Q02", "invocation": "support-class", "fixtures": ["corpus"], "description": "a" } ]
            """);
        Pm4ResearchHarnessSupport.ResearchManifest manifest =
            Pm4ResearchHarnessSupport.LoadManifest(manifestPath);

        Pm4ResearchHarnessSupport.NextRecommendation? recommendation =
            Pm4ResearchDriveSupport.RecommendNextUnregistered(manifest);

        Assert.NotNull(recommendation);
        Assert.Equal("Q07", recommendation!.Id);
        Assert.Null(recommendation.ProbeCommand);
    }

    // ---------- receipt stub ----------

    [Fact]
    public void BuildReceiptStub_HasRequiredSectionsAndPlaceholderDisposition()
    {
        string manifestPath = WriteManifest("""
            [
              { "id": "Q07", "kind": "format-question", "question": "q7", "status": "Partially answered", "priority": "Med", "rivals": ["a", "b"], "nextTest": "t7", "operatorBlocked": false, "probeCommand": "probe-x", "fixtures": ["corpus"] }
            ]
            """);
        Pm4ResearchHarnessSupport.ResearchManifest manifest =
            Pm4ResearchHarnessSupport.LoadManifest(manifestPath);
        var recommendation = new Pm4ResearchHarnessSupport.NextRecommendation
        {
            Id = "Q07",
            Question = "q7",
            Status = "Partially answered",
            Priority = "Med",
            Rivals = ["a", "b"],
            NextTest = "t7",
            ProbeCommand = "probe-x",
        };
        var result = new Pm4ResearchHarnessSupport.ProbeRunResult
        {
            Probe = "probe-x",
            RowId = "Q07",
            Outcome = "pass",
            ExitCode = 0,
            Summary = "synthetic pass",
            ReportPath = Path.Combine(_dir, "out", "Q07-probe-x.json"),
        };

        string stub = Pm4ResearchDriveSupport.BuildReceiptStub(
            recommendation, result, manifest, _dir, manifestPath,
            Path.Combine(_dir, "receipt.md"), "2026-12-07T00:00:00Z", "tencent/hy4-flash");

        Assert.Empty(Pm4ResearchHarnessSupport.MissingRequiredSections(stub));
        string? disposition = Pm4ResearchHarnessSupport.ExtractDisposition(stub, out bool hasSection);
        Assert.True(hasSection);
        Assert.Equal("Partially answered", disposition);
        Assert.Contains("placeholder", stub, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("probe-x", stub);
        Assert.Contains("| 1 |", stub);
    }

    // ---------- drive loop ----------

    [Fact]
    public void Drive_DryRun_WritesNothingAndAdvancesInMemory()
    {
        string manifestPath = WriteManifest(
            """
            [
              { "id": "Q1", "kind": "format-question", "probed": false, "question": "q1", "status": "Partially answered", "priority": "Med", "rivals": [], "nextTest": "t1", "operatorBlocked": false, "probeCommand": "probe-a", "fixtures": ["corpus"] },
              { "id": "Q2", "kind": "format-question", "probed": false, "question": "q2", "status": "Partially answered", "priority": "Med", "rivals": [], "nextTest": "t2", "operatorBlocked": false, "probeCommand": null, "fixtures": ["corpus"] }
            ]
            """,
            """
            [ { "command": "probe-a", "rowId": "Q1", "invocation": "support-class", "fixtures": ["corpus"], "description": "a" } ]
            """);
        Pm4ResearchHarnessSupport.ResearchManifest manifest =
            Pm4ResearchHarnessSupport.LoadManifest(manifestPath);
        string manifestBefore = File.ReadAllText(manifestPath);
        Pm4ResearchDriveSupport.DriveOptions options = Options(manifestPath);
        options.DryRun = true;
        options.MaxIterations = 2;

        int executed = 0;
        Pm4ResearchDriveSupport.DriveReport report = Pm4ResearchDriveSupport.Drive(
            manifest, _dir, options, probe => { executed++; return Pass(probe); });

        Assert.True(report.DryRun);
        Assert.Equal(0, executed);
        Assert.Equal(2, report.Iterations.Count);
        Assert.Equal("run-probe", report.Iterations[0].Action);
        Assert.Equal("emit-spec", report.Iterations[1].Action);
        Assert.False(Directory.Exists(options.OutputRoot!));
        Assert.False(File.Exists(options.SpecPath!));
        Assert.Equal(manifestBefore, File.ReadAllText(manifestPath));
    }

    [Fact]
    public void Drive_MaxIterations_StopsAtLimit()
    {
        string manifestPath = WriteManifest(
            """
            [
              { "id": "Q1", "kind": "format-question", "probed": false, "question": "q1", "status": "Partially answered", "priority": "Med", "rivals": [], "nextTest": "t1", "operatorBlocked": false, "probeCommand": "probe-a", "fixtures": ["corpus"] },
              { "id": "Q2", "kind": "format-question", "probed": false, "question": "q2", "status": "Partially answered", "priority": "Med", "rivals": [], "nextTest": "t2", "operatorBlocked": false, "probeCommand": "probe-b", "fixtures": ["corpus"] },
              { "id": "Q3", "kind": "format-question", "probed": false, "question": "q3", "status": "Partially answered", "priority": "Med", "rivals": [], "nextTest": "t3", "operatorBlocked": false, "probeCommand": "probe-c", "fixtures": ["corpus"] }
            ]
            """,
            """
            [
              { "command": "probe-a", "rowId": "Q1", "invocation": "support-class", "fixtures": ["corpus"], "description": "a" },
              { "command": "probe-b", "rowId": "Q2", "invocation": "support-class", "fixtures": ["corpus"], "description": "b" },
              { "command": "probe-c", "rowId": "Q3", "invocation": "support-class", "fixtures": ["corpus"], "description": "c" }
            ]
            """);
        Pm4ResearchHarnessSupport.ResearchManifest manifest =
            Pm4ResearchHarnessSupport.LoadManifest(manifestPath);
        Pm4ResearchDriveSupport.DriveOptions options = Options(manifestPath);
        options.MaxIterations = 1;

        int executed = 0;
        Pm4ResearchDriveSupport.DriveReport report = Pm4ResearchDriveSupport.Drive(
            manifest, _dir, options, probe => { executed++; return Pass(probe); });

        Assert.Equal(1, executed);
        Assert.Single(report.Iterations);
        Assert.Equal("Q1", report.Iterations[0].Id);
        Assert.Contains("max-iterations 1", report.StopReason);
    }

    [Fact]
    public void Drive_StopOnFailure_StopsAfterFailedProbe()
    {
        string manifestPath = WriteManifest(
            """
            [
              { "id": "Q1", "kind": "format-question", "probed": false, "question": "q1", "status": "Partially answered", "priority": "Med", "rivals": [], "nextTest": "t1", "operatorBlocked": false, "probeCommand": "probe-a", "fixtures": ["corpus"] },
              { "id": "Q2", "kind": "format-question", "probed": false, "question": "q2", "status": "Partially answered", "priority": "Med", "rivals": [], "nextTest": "t2", "operatorBlocked": false, "probeCommand": "probe-b", "fixtures": ["corpus"] }
            ]
            """,
            """
            [
              { "command": "probe-a", "rowId": "Q1", "invocation": "support-class", "fixtures": ["corpus"], "description": "a" },
              { "command": "probe-b", "rowId": "Q2", "invocation": "support-class", "fixtures": ["corpus"], "description": "b" }
            ]
            """);
        Pm4ResearchHarnessSupport.ResearchManifest manifest =
            Pm4ResearchHarnessSupport.LoadManifest(manifestPath);
        Pm4ResearchDriveSupport.DriveOptions options = Options(manifestPath);
        options.MaxIterations = 3;
        options.StopOnFailure = true;

        int executed = 0;
        Pm4ResearchDriveSupport.DriveReport report = Pm4ResearchDriveSupport.Drive(
            manifest, _dir, options, probe => { executed++; return Fail(probe); });

        Assert.Equal(1, executed);
        Assert.Single(report.Iterations);
        Assert.Equal(1, report.ExitCode);
        Assert.Contains("--stop-on-failure", report.StopReason);
    }

    [Fact]
    public void Drive_NoProbe_EmitsSpecAndStops()
    {
        string manifestPath = WriteManifest("""
            [
              { "id": "Q07", "kind": "format-question", "probed": false, "question": "Remaining MSLK._0x00 bits", "status": "Partially answered", "priority": "Med", "rivals": ["a"], "nextTest": "t7", "operatorBlocked": false, "probeCommand": null, "fixtures": ["corpus"] }
            ]
            """);
        Pm4ResearchHarnessSupport.ResearchManifest manifest =
            Pm4ResearchHarnessSupport.LoadManifest(manifestPath);
        Pm4ResearchDriveSupport.DriveOptions options = Options(manifestPath);
        options.MaxIterations = 3;

        Pm4ResearchDriveSupport.DriveReport report = Pm4ResearchDriveSupport.Drive(
            manifest, _dir, options, _ => throw new InvalidOperationException("no probe should run"));

        Assert.Single(report.Iterations);
        Assert.Equal("emit-spec", report.Iterations[0].Action);
        Assert.True(File.Exists(options.SpecPath));
        Assert.Contains("probe spec", report.StopReason, StringComparison.OrdinalIgnoreCase);
        Assert.Empty(Directory.GetFiles(_dir, "research-drive-*.md"));

        using var document = System.Text.Json.JsonDocument.Parse(File.ReadAllText(options.SpecPath!));
        Assert.Equal("Q07", document.RootElement.GetProperty("id").GetString());
        Assert.Equal("q07-remaining-mslk-0x00-bits",
            document.RootElement.GetProperty("suggestedProbeName").GetString());
    }

    [Fact]
    public void Drive_NoCommit_WritesReceiptAndManifestWithoutCommitting()
    {
        string manifestPath = WriteManifest(
            """
            [
              { "id": "Q1", "kind": "format-question", "probed": false, "question": "q1", "status": "Partially answered", "priority": "Med", "rivals": [], "nextTest": "t1", "operatorBlocked": false, "probeCommand": "probe-a", "fixtures": ["corpus"] }
            ]
            """,
            """
            [ { "command": "probe-a", "rowId": "Q1", "invocation": "support-class", "fixtures": ["corpus"], "description": "a" } ]
            """);
        Pm4ResearchHarnessSupport.ResearchManifest manifest =
            Pm4ResearchHarnessSupport.LoadManifest(manifestPath);
        Pm4ResearchDriveSupport.DriveOptions options = Options(manifestPath);
        options.MaxIterations = 1;

        Pm4ResearchDriveSupport.DriveReport report = Pm4ResearchDriveSupport.Drive(
            manifest, _dir, options, Pass);

        Assert.Single(report.Iterations);
        Assert.Equal("pass", report.Iterations[0].Outcome);
        Assert.Contains("skipped (--no-commit)", report.Iterations[0].Commit);
        Assert.True(File.Exists(report.Iterations[0].ReceiptPath));
        Assert.Contains("\"probed\": true", File.ReadAllText(manifestPath));
        Assert.Contains("## Disposition", File.ReadAllText(report.Iterations[0].ReceiptPath));
    }

    // ---------- containment ----------

    [Fact]
    public void EnsureRepoContained_RejectsPathOutsideRepository()
    {
        string outside = Path.Combine(Path.GetTempPath(), "pm4-research-drive-outside");

        Assert.Throws<InvalidOperationException>(
            () => Pm4ResearchHarnessSupport.EnsureRepoContained(outside, _dir));

        string inside = Pm4ResearchHarnessSupport.EnsureRepoContained(Path.Combine(_dir, "out"), _dir);
        Assert.StartsWith(Path.GetFullPath(_dir), inside, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void Drive_RejectsOutputRootOutsideRepository()
    {
        string manifestPath = WriteManifest("""
            [
              { "id": "Q1", "kind": "format-question", "probed": false, "question": "q1", "status": "Partially answered", "priority": "Med", "rivals": [], "nextTest": "t1", "operatorBlocked": false, "probeCommand": "probe-a", "fixtures": ["corpus"] }
            ]
            """);
        Pm4ResearchHarnessSupport.ResearchManifest manifest =
            Pm4ResearchHarnessSupport.LoadManifest(manifestPath);
        Pm4ResearchDriveSupport.DriveOptions options = Options(manifestPath);
        options.OutputRoot = Path.Combine(Path.GetTempPath(), "pm4-research-drive-outside");

        Assert.Throws<InvalidOperationException>(
            () => Pm4ResearchDriveSupport.Drive(manifest, _dir, options, Pass));
    }

    [Fact]
    public void RecommendNextUnregistered_SelectsResearchQuestionWhileSkippingTasks()
    {
        string manifestPath = WriteManifest("""
            [
              { "id": "T024", "kind": "task", "probed": false, "question": "bookkeeping", "status": "Open", "priority": "High", "rivals": [], "nextTest": "t", "operatorBlocked": false, "probeCommand": null, "fixtures": ["corpus"] },
              { "id": "2D residuals", "kind": "research-question", "probed": false, "question": "steepness generality", "status": "Open", "priority": "Med", "rivals": [], "nextTest": "t", "operatorBlocked": false, "probeCommand": null, "fixtures": ["corpus", "companion-adt"] }
            ]
            """);
        Pm4ResearchHarnessSupport.ResearchManifest manifest =
            Pm4ResearchHarnessSupport.LoadManifest(manifestPath);

        Pm4ResearchHarnessSupport.NextRecommendation? recommendation =
            Pm4ResearchDriveSupport.RecommendNextUnregistered(manifest);

        Assert.NotNull(recommendation);
        Assert.Equal("2D residuals", recommendation.Id);
        Assert.Equal("research-question", recommendation.Kind);
    }
}
