using WowViewer.Tool.Inspect;
using Xunit;

namespace WowViewer.Core.PM4.Tests;

/// <summary>
/// Focused synthetic coverage for the manifest-driven PM4 research harness. No real corpus, client
/// root or probe execution is used: manifests and receipts are written under the test assembly's
/// repo-contained directory and removed after each test.
/// </summary>
public sealed class Pm4ResearchHarnessTests : IDisposable
{
    private readonly string _dir;

    public Pm4ResearchHarnessTests()
    {
        _dir = Path.Combine(AppContext.BaseDirectory, "pm4-research-tests", Guid.NewGuid().ToString("N"));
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

    private string WriteMainManifest()
    {
        Write("r1.md", FullReceipt("Partially answered"));
        Write("r2.md", FullReceipt("Resolved"));
        return Write("manifest.json", """
            {
              "schemaVersion": 1,
              "seed": 20261206,
              "corpus": "synthetic/corpus",
              "defaultOutputRoot": "wow-viewer/output/pm4-research/",
              "sourceRegister": "synthetic-register.md",
              "notes": "synthetic",
              "registeredProbes": [
                { "command": "probe-a", "rowId": "Q1", "invocation": "support-class", "fixtures": ["corpus"], "description": "a" },
                { "command": "probe-b", "rowId": "Q2", "invocation": "support-class", "fixtures": ["corpus"], "description": "b" },
                { "command": "probe-c", "rowId": "Q4", "invocation": "support-class", "fixtures": ["screenshots"], "description": "c" }
              ],
              "rows": [
                { "id": "Q1", "question": "q1", "status": "Partially answered", "priority": "Med", "rivals": ["a", "b"], "nextTest": "t1", "operatorBlocked": false, "receiptPath": "r1.md", "probeCommand": "probe-a", "fixtures": ["corpus"] },
                { "id": "Q2", "question": "q2", "status": "Open", "priority": "High", "rivals": [], "nextTest": "t2", "operatorBlocked": false, "receiptPath": "r2.md", "probeCommand": "probe-b", "fixtures": ["corpus"] },
                { "id": "Q3", "question": "q3", "status": "Resolved", "priority": "Low", "rivals": [], "nextTest": "t3", "operatorBlocked": false, "receiptPath": null, "probeCommand": null, "fixtures": [] },
                { "id": "Q4", "question": "q4", "status": "Operator-blocked", "priority": "High", "rivals": [], "nextTest": "t4", "operatorBlocked": true, "receiptPath": null, "probeCommand": null, "fixtures": ["screenshots"] }
              ]
            }
            """);
    }

    private static string FullReceipt(string disposition) => $"""
        # Synthetic receipt

        ## Question and rivals
        Q: synthetic? Rivals: (a) one, (b) two.

        ## Exact commands and exit status
        | # | Command | Exit |
        | 1 | `dotnet test` | 0 |

        ## Criterion -> evidence table
        | Criterion | Evidence | Verdict |
        | x | y | PASS |

        ## Controls
        Positive and negative controls described.

        ## Limitations
        Synthetic only.

        ## Disposition
        **{disposition}.** No status changed.
        """;

    [Fact]
    public void LoadManifest_ParsesRowsProbesAndNullableFields()
    {
        string path = WriteMainManifest();

        Pm4ResearchHarnessSupport.ResearchManifest manifest =
            Pm4ResearchHarnessSupport.LoadManifest(path);

        Assert.Equal(1, manifest.SchemaVersion);
        Assert.Equal(20261206, manifest.Seed);
        Assert.Equal("synthetic/corpus", manifest.Corpus);
        Assert.Equal(3, manifest.RegisteredProbes.Count);
        Assert.Equal(4, manifest.Rows.Count);
        Assert.Equal(["a", "b"], manifest.Rows[0].Rivals);
        Assert.Equal(["corpus"], manifest.Rows[0].Fixtures);
        Assert.Null(manifest.Rows[2].ReceiptPath);
        Assert.Null(manifest.Rows[2].ProbeCommand);
        Assert.True(manifest.Rows[3].OperatorBlocked);
    }

    [Fact]
    public void BuildStatusReport_AggregatesRanksAndFlagsDrift()
    {
        string path = WriteMainManifest();
        Pm4ResearchHarnessSupport.ResearchManifest manifest =
            Pm4ResearchHarnessSupport.LoadManifest(path);

        Pm4ResearchHarnessSupport.StatusReport report =
            Pm4ResearchHarnessSupport.BuildStatusReport(manifest, _dir);

        Assert.Equal(4, report.RowCount);
        Assert.Equal(1, report.StatusCounts["Partially answered"]);
        Assert.Equal(1, report.StatusCounts["Open"]);
        Assert.Equal(1, report.StatusCounts["Resolved"]);
        Assert.Equal(1, report.StatusCounts["Operator-blocked"]);
        Assert.Equal(["Q2", "Q1"], report.RankedOpenPartial.Select(r => r.Id));
        Assert.Equal(["Q4: q4"], report.OperatorBlocked);
        Pm4ResearchHarnessSupport.DriftFinding drift = Assert.Single(report.Drift);
        Assert.Equal("Q2", drift.Id);
        Assert.Equal("Open", drift.ManifestStatus);
        Assert.Equal("Resolved", drift.ReceiptStatus);
        Assert.Empty(report.Warnings);
    }

    [Fact]
    public void ExtractDisposition_UsesFirstKnownStatusKeyword()
    {
        string text = """
            ## Disposition
            **Refuted** for the named claim. The metric part is **Resolved**.
            ## Write containment
            Nothing changed.
            """;

        string? disposition = Pm4ResearchHarnessSupport.ExtractDisposition(text, out bool hasSection);

        Assert.True(hasSection);
        Assert.Equal("Refuted", disposition);
    }

    [Fact]
    public void ExtractDisposition_MissingSectionIsReported()
    {
        string? disposition = Pm4ResearchHarnessSupport.ExtractDisposition(
            "## Results\nNo disposition here.", out bool hasSection);

        Assert.False(hasSection);
        Assert.Null(disposition);
    }

    [Fact]
    public void ValidateReceipts_DetectsPresentMissingAndHardErrors()
    {
        Write("full.md", FullReceipt("Partially answered"));
        Write("sparse.md", "# Sparse\n\n## Disposition\n**Open.**\n");
        string manifestPath = Write("validation-manifest.json", """
            {
              "schemaVersion": 1,
              "seed": 20261206,
              "rows": [
                { "id": "A", "status": "Open", "receiptPath": "full.md" },
                { "id": "B", "status": "Open", "receiptPath": "sparse.md" },
                { "id": "C", "status": "Open", "receiptPath": "does-not-exist.md" }
              ]
            }
            """);
        Pm4ResearchHarnessSupport.ResearchManifest manifest =
            Pm4ResearchHarnessSupport.LoadManifest(manifestPath);

        Pm4ResearchHarnessSupport.ValidationReport report =
            Pm4ResearchHarnessSupport.ValidateReceipts(manifest, _dir);

        Assert.Equal(1, report.HardErrorCount);
        Assert.True(report.SoftWarningCount >= 5);
        Pm4ResearchHarnessSupport.ReceiptValidation full = Assert.Single(report.Results, r => r.Id == "A");
        Assert.True(full.Exists);
        Assert.Empty(full.MissingSections);
        Pm4ResearchHarnessSupport.ReceiptValidation sparse = Assert.Single(report.Results, r => r.Id == "B");
        Assert.Contains("question/rivals", sparse.MissingSections);
        Assert.Contains("exact commands + exit status", sparse.MissingSections);
        Assert.Contains("criterion->evidence table", sparse.MissingSections);
        Assert.Contains("controls", sparse.MissingSections);
        Assert.Contains("limitations", sparse.MissingSections);
        Pm4ResearchHarnessSupport.ReceiptValidation missing = Assert.Single(report.Results, r => r.Id == "C");
        Assert.False(missing.Exists);
    }

    [Fact]
    public void RecommendNext_PrefersHighPriorityWithImplementedProbe()
    {
        string path = WriteMainManifest();
        Pm4ResearchHarnessSupport.ResearchManifest manifest =
            Pm4ResearchHarnessSupport.LoadManifest(path);

        Pm4ResearchHarnessSupport.NextRecommendation? next =
            Pm4ResearchHarnessSupport.RecommendNext(manifest);

        Assert.NotNull(next);
        Assert.Equal("Q2", next.Id);
        Assert.Equal("probe-b", next.ProbeCommand);
        Assert.Equal("High", next.Priority);
        Assert.Contains("implemented read-only probe", next.Reason);
    }

    [Fact]
    public void RecommendNext_PrefersUnprobedOverProbedAtSamePriority()
    {
        string manifestPath = Write("probed-manifest.json", """
            {
              "schemaVersion": 1,
              "seed": 20261206,
              "rows": [
                { "id": "Q02", "kind": "format-question", "probed": true, "question": "already probed", "status": "Partially answered", "priority": "Med", "rivals": [], "nextTest": "t", "operatorBlocked": false, "probeCommand": "probe-a", "fixtures": [] },
                { "id": "Q07", "kind": "format-question", "probed": false, "question": "not probed", "status": "Partially answered", "priority": "Med", "rivals": [], "nextTest": "t", "operatorBlocked": false, "probeCommand": null, "fixtures": [] }
              ]
            }
            """);
        Pm4ResearchHarnessSupport.ResearchManifest manifest =
            Pm4ResearchHarnessSupport.LoadManifest(manifestPath);

        Pm4ResearchHarnessSupport.NextRecommendation? next =
            Pm4ResearchHarnessSupport.RecommendNext(manifest);

        Assert.NotNull(next);
        Assert.Equal("Q07", next.Id);
    }

    [Fact]
    public void RecommendNext_ExcludesTaskAndResidualRows()
    {
        string manifestPath = Write("kind-manifest.json", """
            {
              "schemaVersion": 1,
              "seed": 20261206,
              "rows": [
                { "id": "T024", "kind": "task", "question": "bookkeeping", "status": "Open", "priority": "High", "rivals": [], "nextTest": "t", "operatorBlocked": false, "probeCommand": null, "fixtures": [] },
                { "id": "Q07", "kind": "format-question", "question": "format question", "status": "Partially answered", "priority": "Med", "rivals": ["a", "b"], "nextTest": "t", "operatorBlocked": false, "probeCommand": null, "fixtures": ["corpus"] }
              ]
            }
            """);
        Pm4ResearchHarnessSupport.ResearchManifest manifest =
            Pm4ResearchHarnessSupport.LoadManifest(manifestPath);

        Pm4ResearchHarnessSupport.NextRecommendation? next =
            Pm4ResearchHarnessSupport.RecommendNext(manifest);

        Assert.NotNull(next);
        Assert.Equal("Q07", next.Id);
        Assert.Equal("format-question", next.Kind);
    }

    [Fact]
    public void RecommendNext_ExcludesClosedAndOperatorBlockedRows()
    {
        string manifestPath = Write("closed-manifest.json", """
            {
              "schemaVersion": 1,
              "seed": 20261206,
              "rows": [
                { "id": "A", "question": "partial", "status": "Partially answered", "priority": "Low", "rivals": [], "nextTest": "t", "operatorBlocked": false, "probeCommand": null, "fixtures": ["corpus"] },
                { "id": "B", "question": "refuted", "status": "Refuted", "priority": "High", "rivals": [], "nextTest": "t", "operatorBlocked": false, "probeCommand": "probe-x", "fixtures": [] },
                { "id": "C", "question": "compound", "status": "Refuted (claim); Resolved (metric)", "priority": "High", "rivals": [], "nextTest": "t", "operatorBlocked": false, "probeCommand": "probe-y", "fixtures": [] },
                { "id": "D", "question": "blocked", "status": "Operator-blocked", "priority": "High", "rivals": [], "nextTest": "t", "operatorBlocked": true, "probeCommand": null, "fixtures": ["screenshots"] }
              ]
            }
            """);
        Pm4ResearchHarnessSupport.ResearchManifest manifest =
            Pm4ResearchHarnessSupport.LoadManifest(manifestPath);

        Pm4ResearchHarnessSupport.NextRecommendation? next =
            Pm4ResearchHarnessSupport.RecommendNext(manifest);

        Assert.NotNull(next);
        Assert.Equal("A", next.Id);
        Assert.Null(next.ProbeCommand);
        Assert.Contains("no implemented probe", next.Reason);
    }

    [Fact]
    public void PlanRun_SkipsOperatorBlockedAndUnimplementedRowsWithReasons()
    {
        string path = WriteMainManifest();
        Pm4ResearchHarnessSupport.ResearchManifest manifest =
            Pm4ResearchHarnessSupport.LoadManifest(path);

        List<Pm4ResearchHarnessSupport.RunPlanEntry> plan =
            Pm4ResearchHarnessSupport.PlanRun(manifest);

        Assert.Equal(2, plan.Count(e => e.Action == "execute"));
        Assert.Equal(3, plan.Count(e => e.Action == "skip"));
        Assert.Contains(plan, e => e.Probe == "probe-c" && e.Action == "skip"
            && e.Reason.Contains("operator-blocked", StringComparison.OrdinalIgnoreCase));
        Assert.Contains(plan, e => e.RowId == "Q3" && e.Action == "skip"
            && e.Reason.Contains("no implemented read-only probe", StringComparison.OrdinalIgnoreCase));
        Assert.Contains(plan, e => e.RowId == "Q4" && e.Action == "skip"
            && e.Reason.Contains("operator-blocked", StringComparison.OrdinalIgnoreCase));
    }

    [Fact]
    public void RecommendNext_SelectsUnprobedResearchQuestionAfterFormatQuestionsWhileExcludingTasks()
    {
        string manifestPath = Write("research-question-manifest.json", """
            {
              "schemaVersion": 1,
              "seed": 20261206,
              "rows": [
                { "id": "Q1", "kind": "format-question", "probed": true, "question": "q1", "status": "Partially answered", "priority": "High", "rivals": [], "nextTest": "t", "operatorBlocked": false, "probeCommand": "p1", "fixtures": ["corpus"] },
                { "id": "BOOK", "kind": "task", "probed": false, "question": "bookkeeping", "status": "Open", "priority": "High", "rivals": [], "nextTest": "t", "operatorBlocked": false, "probeCommand": null, "fixtures": ["corpus"] },
                { "id": "T021", "kind": "research-question", "probed": false, "question": "point ref", "status": "Partially answered", "priority": "Med", "rivals": [], "nextTest": "t", "operatorBlocked": false, "probeCommand": "t021-point-reference", "fixtures": ["corpus"] }
              ]
            }
            """);
        Pm4ResearchHarnessSupport.ResearchManifest manifest =
            Pm4ResearchHarnessSupport.LoadManifest(manifestPath);

        Pm4ResearchHarnessSupport.NextRecommendation? next =
            Pm4ResearchHarnessSupport.RecommendNext(manifest);

        Assert.NotNull(next);
        Assert.Equal("T021", next.Id);
        Assert.Equal("research-question", next.Kind);
        Assert.Equal("t021-point-reference", next.ProbeCommand);
    }
}
