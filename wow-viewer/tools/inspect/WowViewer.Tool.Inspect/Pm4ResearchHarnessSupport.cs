using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using WowViewer.Core.PM4.Research;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Manifest-driven PM4 research harness: status, receipt validation, read-only probe execution and
/// next-test recommendation. Report and recommend only; never edits statuses, tasks or the register.
/// </summary>
/// <remarks>
/// The harness is an orchestration/regression loop, NOT a hypothesis generator. It runs already
/// implemented read-only probes, checks §9.2 receipt shape, detects manifest/receipt status drift and
/// ranks the next analyzable question. All permutations use the manifest seed (20261206 in the real
/// manifest). Generated files stay under the managed repo-relative output root.
/// </remarks>
internal static class Pm4ResearchHarnessSupport
{
    internal const int DefaultSeed = 20261206;
    internal const string DefaultManifestRelativePath =
        "wow-viewer/specs/279-decode-pm4-format/evidence/research-manifest.json";
    internal const string DefaultOutputRootRelativePath = "wow-viewer/output/pm4-research/";

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        PropertyNameCaseInsensitive = true,
    };

    private static readonly string[] KnownStatuses =
    [
        "Partially answered", "Operator-blocked", "Resolved", "Refuted", "Open"
    ];

    private static readonly Dictionary<string, int> PriorityRank = new(StringComparer.OrdinalIgnoreCase)
    {
        ["High"] = 3,
        ["Med"] = 2,
        ["Medium"] = 2,
        ["Low"] = 1,
    };

    public static void Run(string[] args)
    {
        if (args.Length == 0 || args.Contains("--help", StringComparer.OrdinalIgnoreCase))
        {
            PrintUsage();
            return;
        }

        string command = args[0].ToLowerInvariant();
        string manifestPath = Option(args, "--manifest") ?? DefaultManifestRelativePath;
        string? outputPath = Option(args, "--output");

        ResearchManifest manifest;
        string manifestDir;
        try
        {
            manifest = LoadManifest(manifestPath);
            manifestDir = Path.GetDirectoryName(Path.GetFullPath(manifestPath))!;
        }
        catch (Exception ex) when (ex is IOException or JsonException or UnauthorizedAccessException)
        {
            Console.Error.WriteLine($"Error: cannot load manifest '{manifestPath}': {ex.Message}");
            Environment.ExitCode = 1;
            return;
        }

        switch (command)
        {
            case "status":
            {
                StatusReport report = BuildStatusReport(manifest, manifestDir);
                PrintStatus(report);
                WriteOptionalJson(outputPath, report);
                break;
            }
            case "validate":
            {
                ValidationReport report = ValidateReceipts(manifest, manifestDir);
                PrintValidation(report);
                WriteOptionalJson(outputPath, report);
                if (report.HardErrorCount > 0)
                    Environment.ExitCode = 1;
                break;
            }
            case "run":
            {
                string corpus = Option(args, "--corpus") ?? manifest.Corpus;
                string outputRoot = Option(args, "--output-root") ?? manifest.DefaultOutputRoot;
                try
                {
                    RunReport report = RunProbes(manifest, manifestDir, corpus, outputRoot);
                    PrintRun(report);
                    WriteOptionalJson(outputPath ?? Path.Combine(outputRoot, "run-summary.json"), report);
                    if (report.FailedCount > 0)
                        Environment.ExitCode = 1;
                }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or InvalidOperationException)
                {
                    Console.Error.WriteLine($"Error: run aborted: {ex.Message}");
                    Environment.ExitCode = 1;
                }
                break;
            }
            case "next":
            {
                NextRecommendation? recommendation = RecommendNext(manifest);
                PrintNext(recommendation);
                WriteOptionalJson(outputPath, recommendation);
                break;
            }
            case "drive":
            {
                // Orchestration layer above this report-only harness. It re-loads the manifest and
                // owns its own options; the harness itself still never edits statuses or the register.
                Pm4ResearchDriveSupport.RunDrive(args);
                break;
            }
            case "spec":
            {
                Pm4ResearchDriveSupport.RunSpec(args);
                break;
            }
            case "docs":
            {
                // Regenerates the marker-delimited compact "Measured facts" section in the managed
                // PM4 research reference from the §9.2 receipts. No probe is run and no source data
                // is read. The wiki drafts are hand-curated and are never written.
                string docsManifest = Option(args, "--manifest") ?? DefaultManifestRelativePath;
                string docsManifestDir = Path.GetDirectoryName(Path.GetFullPath(docsManifest))!;
                var docOptions = new Pm4DocFactsUpdater.Options
                {
                    RepoRoot = FindRepoRoot(docsManifestDir),
                    DryRun = args.Contains("--dry-run", StringComparer.OrdinalIgnoreCase),
                    Check = args.Contains("--check", StringComparer.OrdinalIgnoreCase),
                };
                Pm4DocFactsUpdater.UpdateResult docResult = Pm4DocFactsUpdater.Update(docOptions);
                Pm4DocFactsUpdater.PrintResult(docResult, docOptions);
                if (docOptions.Check && docResult.Stale)
                    Environment.ExitCode = 1;
                break;
            }
            default:
                Console.Error.WriteLine($"Error: unknown research command '{command}'. Use status|validate|run|next|drive|spec|docs.");
                Environment.ExitCode = 1;
                break;
        }
    }

    // ---------- Manifest and models ----------

    internal static ResearchManifest LoadManifest(string path)
    {
        string full = Path.GetFullPath(path);
        string json = File.ReadAllText(full);
        ResearchManifest? manifest = JsonSerializer.Deserialize<ResearchManifest>(json, JsonOptions);
        if (manifest is null)
            throw new JsonException("manifest deserialized to null");
        if (manifest.Rows.Count == 0)
            throw new JsonException("manifest has no rows");
        return manifest;
    }

    internal sealed class ResearchManifest
    {
        public int SchemaVersion { get; set; }
        public int Seed { get; set; } = DefaultSeed;
        public string Corpus { get; set; } = "";
        public string DefaultOutputRoot { get; set; } = DefaultOutputRootRelativePath;
        public string SourceRegister { get; set; } = "";
        public string Notes { get; set; } = "";
        public List<RegisteredProbe> RegisteredProbes { get; set; } = [];
        public List<ResearchRow> Rows { get; set; } = [];
    }

    internal sealed class RegisteredProbe
    {
        public string Command { get; set; } = "";
        public string? RowId { get; set; }
        public string Invocation { get; set; } = "support-class";
        public List<string> Fixtures { get; set; } = [];
        public string Description { get; set; } = "";
    }

    internal sealed class ResearchRow
    {
        public string Id { get; set; } = "";
        public string Question { get; set; } = "";
        public string Status { get; set; } = "";
        public string Priority { get; set; } = "";
        public List<string> Rivals { get; set; } = [];
        public string NextTest { get; set; } = "";
        public bool OperatorBlocked { get; set; }
        public string? ReceiptPath { get; set; }
        public string? ProbeCommand { get; set; }
        public List<string> Fixtures { get; set; } = [];

        // "format-question" (default) is a §7 Q-row with a discriminating test; "research-question"
        // is a concrete §2/residual row with a read-only probe target; "task" and "residual" are §2
        // bookkeeping/audit/operator rows. Only format-question and research-question rows are
        // eligible for `next`, so bookkeeping tasks cannot outrank concrete tests.
        public string Kind { get; set; } = "format-question";

        // True once a discriminating probe has been run for this row. `next` prefers unprobed
        // rows so a question that has already been investigated cannot monopolise the ranking.
        public bool Probed { get; set; }
    }

    internal sealed class StatusReport
    {
        public int Seed { get; set; }
        public int RowCount { get; set; }
        public Dictionary<string, int> StatusCounts { get; set; } = new(StringComparer.Ordinal);
        public List<RankedRow> RankedOpenPartial { get; set; } = [];
        public List<DriftFinding> Drift { get; set; } = [];
        public List<string> OperatorBlocked { get; set; } = [];
        public List<string> Warnings { get; set; } = [];
    }

    internal sealed class RankedRow
    {
        public string Id { get; set; } = "";
        public string Status { get; set; } = "";
        public string Priority { get; set; } = "";
        public string? ProbeCommand { get; set; }
        public string Question { get; set; } = "";
    }

    internal sealed class DriftFinding
    {
        public string Id { get; set; } = "";
        public string ManifestStatus { get; set; } = "";
        public string ReceiptStatus { get; set; } = "";
        public string ReceiptPath { get; set; } = "";
    }

    internal sealed class ValidationReport
    {
        public int Seed { get; set; }
        public List<ReceiptValidation> Results { get; set; } = [];
        public int HardErrorCount { get; set; }
        public int SoftWarningCount { get; set; }
    }

    internal sealed class ReceiptValidation
    {
        public string Id { get; set; } = "";
        public string ReceiptPath { get; set; } = "";
        public bool Exists { get; set; }
        public List<string> MissingSections { get; set; } = [];
        public List<string> Warnings { get; set; } = [];
    }

    internal sealed class NextRecommendation
    {
        public string Id { get; set; } = "";
        public string Question { get; set; } = "";
        public string Status { get; set; } = "";
        public string Priority { get; set; } = "";
        public string Kind { get; set; } = "format-question";
        public List<string> Rivals { get; set; } = [];
        public string NextTest { get; set; } = "";
        public List<string> Fixtures { get; set; } = [];
        public string? ProbeCommand { get; set; }
        public string Reason { get; set; } = "";
    }

    internal sealed class RunPlanEntry
    {
        public RunPlanEntry(string probe, string rowId, string action, string reason)
        {
            Probe = probe;
            RowId = rowId;
            Action = action;
            Reason = reason;
        }

        public string Probe { get; }
        public string RowId { get; }
        public string Action { get; }
        public string Reason { get; }
    }

    internal sealed class RunReport
    {
        public int Seed { get; set; }
        public string Corpus { get; set; } = "";
        public string OutputRoot { get; set; } = "";
        public List<ProbeRunResult> Results { get; set; } = [];
        public List<RowSkip> RowSkips { get; set; } = [];
        public int PassedCount { get; set; }
        public int FailedCount { get; set; }
        public int SkippedCount { get; set; }
    }

    internal sealed class ProbeRunResult
    {
        public string Probe { get; set; } = "";
        public string RowId { get; set; } = "";
        public string Outcome { get; set; } = "";
        public int ExitCode { get; set; }
        public string Summary { get; set; } = "";
        public string ReportPath { get; set; } = "";
        public string Reason { get; set; } = "";
    }

    internal sealed class RowSkip
    {
        public string Id { get; set; } = "";
        public string Reason { get; set; } = "";
    }

    // ---------- status ----------

    internal static StatusReport BuildStatusReport(ResearchManifest manifest, string manifestDir)
    {
        var report = new StatusReport
        {
            Seed = manifest.Seed,
            RowCount = manifest.Rows.Count,
        };

        foreach (ResearchRow row in manifest.Rows)
        {
            string key = string.IsNullOrWhiteSpace(row.Status) ? "(unspecified)" : row.Status;
            report.StatusCounts[key] = report.StatusCounts.TryGetValue(key, out int n) ? n + 1 : 1;
        }

        foreach (ResearchRow row in manifest.Rows
                     .Where(IsOpenOrPartial)
                     .OrderByDescending(r => PriorityRank.TryGetValue(r.Priority, out int p) ? p : 0)
                     .ThenBy(r => r.Id, StringComparer.OrdinalIgnoreCase))
        {
            report.RankedOpenPartial.Add(new RankedRow
            {
                Id = row.Id,
                Status = row.Status,
                Priority = row.Priority,
                ProbeCommand = row.ProbeCommand,
                Question = row.Question,
            });
        }

        foreach (ResearchRow row in manifest.Rows.Where(r => r.OperatorBlocked)
                     .OrderBy(r => r.Id, StringComparer.OrdinalIgnoreCase))
        {
            report.OperatorBlocked.Add($"{row.Id}: {row.Question}");
        }

        foreach (ResearchRow row in manifest.Rows
                     .Where(r => !string.IsNullOrWhiteSpace(r.ReceiptPath))
                     .OrderBy(r => r.Id, StringComparer.OrdinalIgnoreCase))
        {
            string full = ResolveReceiptPath(manifestDir, row.ReceiptPath!);
            if (!File.Exists(full))
            {
                report.Warnings.Add($"{row.Id}: receipt file not found: {row.ReceiptPath}");
                continue;
            }

            string text = File.ReadAllText(full);
            string? disposition = ExtractDisposition(text, out bool hasSection);
            if (!hasSection)
            {
                report.Warnings.Add($"{row.Id}: receipt has no Disposition section ({row.ReceiptPath})");
                continue;
            }
            if (disposition is null)
            {
                report.Warnings.Add($"{row.Id}: Disposition has no known status keyword ({row.ReceiptPath})");
                continue;
            }
            if (row.Status.Contains(disposition, StringComparison.OrdinalIgnoreCase))
                continue;

            report.Drift.Add(new DriftFinding
            {
                Id = row.Id,
                ManifestStatus = row.Status,
                ReceiptStatus = disposition,
                ReceiptPath = row.ReceiptPath!,
            });
        }

        return report;
    }

    internal static bool IsOpenOrPartial(ResearchRow row)
    {
        if (row.OperatorBlocked)
            return false;
        string s = row.Status;
        return s.Contains("Open", StringComparison.OrdinalIgnoreCase)
               || s.Contains("Partially answered", StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>
    /// Documented drift heuristic: read the first <c>## Disposition</c> section, find the earliest
    /// occurrence of a known status keyword, and compare it with the manifest status by substring.
    /// Compound statuses such as Q19's "Refuted (claim); Resolved (metric ...)" match either keyword.
    /// </summary>
    internal static string? ExtractDisposition(string receiptText, out bool hasSection)
    {
        hasSection = false;
        string[] lines = receiptText.Replace("\r\n", "\n").Split('\n');
        int start = -1;
        for (int i = 0; i < lines.Length; i++)
        {
            if (System.Text.RegularExpressions.Regex.IsMatch(
                    lines[i], @"^#{1,6}\s+.*\bDisposition\b", System.Text.RegularExpressions.RegexOptions.IgnoreCase))
            {
                start = i + 1;
                hasSection = true;
                break;
            }
        }
        if (start < 0)
            return null;

        var section = new System.Text.StringBuilder();
        for (int i = start; i < lines.Length; i++)
        {
            if (System.Text.RegularExpressions.Regex.IsMatch(lines[i], @"^#{1,6}\s"))
                break;
            section.Append(lines[i]).Append('\n');
        }
        string body = section.ToString();

        string? best = null;
        int bestIndex = int.MaxValue;
        foreach (string status in KnownStatuses)
        {
            int index = body.IndexOf(status, StringComparison.OrdinalIgnoreCase);
            if (index >= 0 && index < bestIndex)
            {
                bestIndex = index;
                best = status;
            }
        }
        return best;
    }

    // ---------- validate ----------

    internal static ValidationReport ValidateReceipts(ResearchManifest manifest, string manifestDir)
    {
        var report = new ValidationReport { Seed = manifest.Seed };

        foreach (ResearchRow row in manifest.Rows
                     .Where(r => !string.IsNullOrWhiteSpace(r.ReceiptPath))
                     .OrderBy(r => r.Id, StringComparer.OrdinalIgnoreCase))
        {
            var result = new ReceiptValidation { Id = row.Id, ReceiptPath = row.ReceiptPath! };
            string full = ResolveReceiptPath(manifestDir, row.ReceiptPath!);
            if (!File.Exists(full))
            {
                result.Warnings.Add("receipt file is missing (hard error)");
                report.HardErrorCount++;
                report.Results.Add(result);
                continue;
            }

            result.Exists = true;
            string text = File.ReadAllText(full);
            result.MissingSections.AddRange(MissingRequiredSections(text));
            report.SoftWarningCount += result.MissingSections.Count;
            report.Results.Add(result);
        }

        return report;
    }

    /// <summary>
    /// §9.2 section check. Headings are matched case-insensitively; the criterion/evidence table is
    /// detected by the words "criterion" and "evidence" anywhere in the receipt.
    /// </summary>
    internal static List<string> MissingRequiredSections(string receiptText)
    {
        var missing = new List<string>();
        if (!HasHeading(receiptText, "question") || !receiptText.Contains("rival", StringComparison.OrdinalIgnoreCase))
            missing.Add("question/rivals");
        if (!HasHeading(receiptText, "command") || !receiptText.Contains("exit", StringComparison.OrdinalIgnoreCase))
            missing.Add("exact commands + exit status");
        if (!receiptText.Contains("criterion", StringComparison.OrdinalIgnoreCase)
            || !receiptText.Contains("evidence", StringComparison.OrdinalIgnoreCase))
            missing.Add("criterion->evidence table");
        if (!HasHeading(receiptText, "control"))
            missing.Add("controls");
        if (!HasHeading(receiptText, "limitation"))
            missing.Add("limitations");
        if (!HasHeading(receiptText, "disposition"))
            missing.Add("disposition");
        return missing;
    }

    private static bool HasHeading(string text, string token)
    {
        foreach (string line in text.Replace("\r\n", "\n").Split('\n'))
        {
            string trimmed = line.TrimStart();
            if (trimmed.StartsWith('#') && trimmed.Contains(token, StringComparison.OrdinalIgnoreCase))
                return true;
        }
        return false;
    }

    // ---------- next ----------

    internal static NextRecommendation? RecommendNext(ResearchManifest manifest)
    {
        // Unprobed questions outrank probed ones regardless of priority, so the automated driver
        // always advances to a question that still needs a probe before re-running a probed one.
        ResearchRow? best = manifest.Rows
            .Where(r => !r.OperatorBlocked && !IsClosed(r.Status) && IsOpenOrPartial(r))
            .Where(r => IsAnalyzableKind(r.Kind))
            .OrderBy(r => r.Probed)
            .ThenByDescending(r => PriorityRank.TryGetValue(r.Priority, out int p) ? p : 0)
            .ThenByDescending(r => !string.IsNullOrWhiteSpace(r.ProbeCommand))
            .ThenBy(r => r.Id, StringComparer.OrdinalIgnoreCase)
            .FirstOrDefault();

        if (best is null)
            return null;

        bool implemented = !string.IsNullOrWhiteSpace(best.ProbeCommand);
        return new NextRecommendation
        {
            Id = best.Id,
            Question = best.Question,
            Status = best.Status,
            Priority = best.Priority,
            Kind = best.Kind,
            Rivals = [.. best.Rivals],
            NextTest = best.NextTest,
            Fixtures = [.. best.Fixtures],
            ProbeCommand = best.ProbeCommand,
            Reason = implemented
                ? $"highest priority ({best.Priority}) analyzable row with an implemented read-only probe"
                : $"highest priority ({best.Priority}) analyzable row; no implemented probe (fixture/operator work needed)",
        };
    }

    internal static bool IsAnalyzableKind(string? kind)
        => string.Equals(kind, "format-question", StringComparison.OrdinalIgnoreCase)
           || string.Equals(kind, "research-question", StringComparison.OrdinalIgnoreCase);

    internal static bool IsClosed(string status)
        => status.Contains("Resolved", StringComparison.OrdinalIgnoreCase)
           || status.Contains("Refuted", StringComparison.OrdinalIgnoreCase);

    // ---------- run ----------

    /// <summary>
    /// Pure planning step: decides which registered probes execute and why every other row is skipped.
    /// Exposed for focused tests without touching the real corpus.
    /// </summary>
    internal static List<RunPlanEntry> PlanRun(ResearchManifest manifest)
    {
        var plan = new List<RunPlanEntry>();
        var blocked = manifest.Rows.Where(r => r.OperatorBlocked)
            .Select(r => r.Id).ToHashSet(StringComparer.OrdinalIgnoreCase);
        var registeredCommands = manifest.RegisteredProbes
            .Select(p => p.Command).ToHashSet(StringComparer.OrdinalIgnoreCase);
        var rowsWithProbe = manifest.RegisteredProbes
            .Where(p => !string.IsNullOrWhiteSpace(p.RowId))
            .Select(p => p.RowId!).ToHashSet(StringComparer.OrdinalIgnoreCase);

        foreach (RegisteredProbe probe in manifest.RegisteredProbes
                     .OrderBy(p => p.Command, StringComparer.OrdinalIgnoreCase))
        {
            if (probe.RowId is not null && blocked.Contains(probe.RowId))
                plan.Add(new RunPlanEntry(probe.Command, probe.RowId, "skip",
                    $"operator-blocked row {probe.RowId}"));
            else
                plan.Add(new RunPlanEntry(probe.Command, probe.RowId ?? "none", "execute", ""));
        }

        foreach (ResearchRow row in manifest.Rows.OrderBy(r => r.Id, StringComparer.OrdinalIgnoreCase))
        {
            if (row.OperatorBlocked)
            {
                plan.Add(new RunPlanEntry(row.ProbeCommand ?? "none", row.Id, "skip",
                    $"operator-blocked: {row.NextTest}"));
            }
            else if (string.IsNullOrWhiteSpace(row.ProbeCommand) && !rowsWithProbe.Contains(row.Id))
            {
                plan.Add(new RunPlanEntry("none", row.Id, "skip",
                    "no implemented read-only probe registered for this row"));
            }
            else if (!string.IsNullOrWhiteSpace(row.ProbeCommand)
                     && !registeredCommands.Contains(row.ProbeCommand))
            {
                plan.Add(new RunPlanEntry(row.ProbeCommand, row.Id, "skip",
                    $"probe command '{row.ProbeCommand}' is not registered"));
            }
        }

        return plan;
    }

    internal static RunReport RunProbes(
        ResearchManifest manifest, string manifestDir, string corpus, string outputRoot)
    {
        string rootFull = EnsureRepoContained(outputRoot, manifestDir);

        Directory.CreateDirectory(rootFull);
        if (!Directory.Exists(corpus))
            throw new IOException($"corpus directory not found: {corpus}");

        var report = new RunReport
        {
            Seed = manifest.Seed,
            Corpus = corpus,
            OutputRoot = rootFull,
        };

        foreach (RunPlanEntry entry in PlanRun(manifest))
        {
            if (entry.Action == "skip")
            {
                report.RowSkips.Add(new RowSkip { Id = entry.RowId, Reason = entry.Reason });
                report.SkippedCount++;
                continue;
            }

            RegisteredProbe probe = manifest.RegisteredProbes
                .First(p => string.Equals(p.Command, entry.Probe, StringComparison.OrdinalIgnoreCase));
            string reportPath = Path.Combine(rootFull,
                $"{Sanitize(entry.RowId)}-{Sanitize(probe.Command)}.json");
            ProbeRunResult result = ExecuteProbe(probe, corpus, reportPath, manifest.Seed);
            report.Results.Add(result);
            if (result.Outcome == "pass") report.PassedCount++;
            else report.FailedCount++;
        }

        return report;
    }

    /// <summary>
    /// Executes exactly one registered probe through the same in-process path as
    /// <see cref="RunProbes"/>. Used by the research drive orchestration layer; measurement is
    /// unchanged (same <see cref="ExecuteProbe"/> call, same report naming).
    /// </summary>
    internal static ProbeRunResult RunSingleProbe(
        ResearchManifest manifest, string manifestDir, string corpus, string outputRoot, string probeCommand)
    {
        string rootFull = EnsureRepoContained(outputRoot, manifestDir);
        Directory.CreateDirectory(rootFull);
        if (!Directory.Exists(corpus))
            throw new IOException($"corpus directory not found: {corpus}");

        RegisteredProbe probe = manifest.RegisteredProbes
            .FirstOrDefault(p => string.Equals(p.Command, probeCommand, StringComparison.OrdinalIgnoreCase))
            ?? throw new InvalidOperationException($"probe '{probeCommand}' is not registered");

        string reportPath = Path.Combine(rootFull,
            $"{Sanitize(probe.RowId ?? "none")}-{Sanitize(probe.Command)}.json");
        return ExecuteProbe(probe, corpus, reportPath, manifest.Seed);
    }

    private static ProbeRunResult ExecuteProbe(RegisteredProbe probe, string corpus, string reportPath, int seed)
    {
        var result = new ProbeRunResult
        {
            Probe = probe.Command,
            RowId = probe.RowId ?? "-",
            ReportPath = reportPath,
        };

        TextWriter originalOut = Console.Out;
        TextWriter originalError = Console.Error;
        int savedExit = Environment.ExitCode;
        var capture = new StringWriter(CultureInfo.InvariantCulture);
        try
        {
            Console.SetOut(capture);
            Console.SetError(capture);
            Environment.ExitCode = 0;

            if (string.Equals(probe.Invocation, "support-class", StringComparison.OrdinalIgnoreCase))
                InvokeSupportClass(probe.Command, corpus, reportPath);
            else
                InvokeAnalyzer(probe.Command, corpus, reportPath);

            if (string.Equals(probe.Command, "mprr-leaf-shape", StringComparison.OrdinalIgnoreCase)
                || string.Equals(probe.Command, "mprl-0x14", StringComparison.OrdinalIgnoreCase))
            {
                // These probes have no harness-safe JSON output; persist their console report as JSON.
                WriteJson(reportPath, new
                {
                    seed = seed,
                    probe = probe.Command,
                    consoleOutput = capture.ToString(),
                });
            }

            result.ExitCode = Environment.ExitCode;
            result.Summary = Summarize(capture.ToString());
            result.Outcome = result.ExitCode == 0 ? "pass" : "fail";
            if (result.ExitCode != 0)
                result.Reason = "probe set a non-zero exit code";
        }
        catch (Exception ex)
        {
            result.ExitCode = 1;
            result.Outcome = "fail";
            result.Reason = $"{ex.GetType().Name}: {ex.Message}";
            result.Summary = Summarize(capture.ToString());
        }
        finally
        {
            Console.SetOut(originalOut);
            Console.SetError(originalError);
            Environment.ExitCode = savedExit;
        }

        return result;
    }

    private static void InvokeSupportClass(string command, string corpus, string reportPath)
    {
        switch (command)
        {
            case "mshd-rectangle":
                Pm4MshdRectangleSupport.Run(["--input", corpus, "--output", reportPath]);
                break;
            case "mshd-rectangle-origin":
                Pm4MshdRectangleOriginSupport.Run(["--input", corpus, "--adt-dir", corpus, "--output", reportPath]);
                break;
            case "msur-placement-z":
                Pm4MsurPlacementZSupport.Run(["--input", corpus, "--adt-dir", corpus, "--output", reportPath]);
                break;
            case "q03-msur-0x00-finer-classes-beyond-0x03-0x10-0x1":
                Pm4MsurClassSupport.Run(["--input", corpus, "--adt-dir", corpus, "--output", reportPath]);
                break;
            case "mslk-adjacency":
                Pm4MslkAdjacencySupport.Run(["--input", corpus, "--output", reportPath]);
                break;
            case "q07-remaining-mslk-0x00-bits":
                Pm4MslkFlagBitSupport.Run(["--input", corpus, "--adt-dir", corpus, "--output", reportPath]);
                break;
            case "q08-mslk-0x0c-upper-half":
                Pm4MslkUpperHalfSupport.Run(["--input", corpus, "--output", reportPath]);
                break;
            case "q09-mspv-mspi-path-kinds":
                Pm4MspvMspiPathKindSupport.Run(["--input", corpus, "--adt-dir", corpus, "--output", reportPath]);
                break;
            case "q13-mdbh-mdbi-mdbf-payloads":
                Pm4MdbhPayloadSupport.Run(["--input", corpus, "--adt-dir", corpus, "--output", reportPath]);
                break;
            case "q14-mdos-mdsf-association-rules":
                Pm4MdosMdsfAssociationSupport.Run(["--input", corpus, "--output", reportPath]);
                break;
            case "q18-what-sets-the-vertical-extent-of-stretched-0":
                Pm4StretchedSurfaceVerticalExtentSupport.Run(["--input", corpus, "--adt-dir", corpus, "--output", reportPath]);
                break;
            case "q20-whether-msur-floor-surfaces-are-a-further-te":
                Pm4MsurTerrainHeightSourceSupport.Run(["--input", corpus, "--adt-dir", corpus, "--output", reportPath]);
                break;
            case "t021-point-reference":
                Pm4PointReferenceSupport.Run(["--input", corpus, "--output", reportPath]);
                break;
            case "2d-residuals-whole-map-steepness-generality-mcnr":
                Pm4SteepnessGeneralitySupport.Run(["--input", corpus, "--adt-dir", corpus, "--output", reportPath]);
                break;
            case "mprl-0x14":
                // The probe's own JSON writer uses default options and throws on NaN rates produced
                // by zero-denominator files. Capture its deterministic console report instead.
                Pm4Mprl0x14Support.Run(["--input", corpus]);
                break;
            case "m2-terrain-footprint":
                Pm4M2TerrainFootprintSupport.Run(["--input", corpus, "--output", reportPath]);
                StripVolatileFields(reportPath);
                break;
            case "mprr-leaf-shape":
                // This probe prints a text report only; wrap the captured console output in JSON.
                Pm4MprrLeafShapeSupport.Run(["--input", corpus]);
                break;
            default:
                throw new InvalidOperationException($"no in-process support class for probe '{command}'");
        }
    }

    private static void InvokeAnalyzer(string command, string corpus, string reportPath)
    {
        object report = command switch
        {
            "mshd" => Pm4ResearchMshdAnalyzer.AnalyzeDirectory(corpus),
            "unknowns" => Pm4ResearchUnknownsAnalyzer.AnalyzeDirectory(corpus),
            "mscn" => Pm4ResearchMscnAnalyzer.AnalyzeDirectory(corpus),
            "linkage" => Pm4ResearchLinkageAnalyzer.AnalyzeDirectory(corpus),
            "audit-directory" => Pm4ResearchAuditAnalyzer.AnalyzeDirectory(corpus),
            _ => throw new InvalidOperationException($"no registered analyzer for probe '{command}'"),
        };
        WriteJson(reportPath, report);
    }

    private static void StripVolatileFields(string path)
    {
        if (!File.Exists(path))
            return;
        JsonNode? node = JsonNode.Parse(File.ReadAllText(path));
        if (node is JsonObject obj && obj.Remove("generatedAt"))
            File.WriteAllText(path, node.ToJsonString(JsonOptions));
    }

    private static void WriteJson(string path, object value)
    {
        string? dir = Path.GetDirectoryName(path);
        if (!string.IsNullOrWhiteSpace(dir))
            Directory.CreateDirectory(dir);
        File.WriteAllText(path, JsonSerializer.Serialize(value, value.GetType(), JsonOptions));
    }

    private static string Summarize(string captured)
    {
        string[] lines = captured.Replace("\r\n", "\n").Split('\n')
            .Select(static l => l.Trim())
            .Where(static l => l.Length > 0)
            .Take(3)
            .ToArray();
        string summary = string.Join(" | ", lines);
        return summary.Length <= 400 ? summary : summary[..400] + "...";
    }

    private static string Sanitize(string value)
    {
        char[] chars = value.Select(ch => char.IsLetterOrDigit(ch) || ch is '-' or '_' ? ch : '_').ToArray();
        return new string(chars);
    }

    /// <summary>
    /// Rejects any path outside the repository that contains the manifest. Called before every
    /// write by the harness and by the research drive orchestration layer.
    /// </summary>
    internal static string EnsureRepoContained(string path, string manifestDir)
    {
        string full = Path.GetFullPath(path);
        string repoRoot = FindRepoRoot(manifestDir);
        string prefix = repoRoot.EndsWith(Path.DirectorySeparatorChar)
            ? repoRoot
            : repoRoot + Path.DirectorySeparatorChar;
        if (!full.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
            throw new InvalidOperationException(
                $"path '{full}' is outside the repository '{repoRoot}'");
        return full;
    }

    internal static string FindRepoRoot(string manifestDir)
    {
        var dir = new DirectoryInfo(manifestDir);
        while (dir is not null)
        {
            if (string.Equals(dir.Name, "wow-viewer", StringComparison.OrdinalIgnoreCase) && dir.Parent is not null)
                return dir.Parent.FullName;
            dir = dir.Parent;
        }
        return Path.GetFullPath(Directory.GetCurrentDirectory());
    }

    // ---------- shared helpers ----------

    internal static string ResolveReceiptPath(string manifestDir, string receiptPath)
        => Path.GetFullPath(Path.IsPathRooted(receiptPath)
            ? receiptPath
            : Path.Combine(manifestDir, receiptPath));

    private static string? Option(string[] args, string name)
    {
        for (int i = 0; i < args.Length - 1; i++)
            if (string.Equals(args[i], name, StringComparison.OrdinalIgnoreCase))
                return args[i + 1];
        return null;
    }

    private static void WriteOptionalJson(string? path, object? value)
    {
        if (string.IsNullOrWhiteSpace(path) || value is null)
            return;
        WriteJson(path, value);
        Console.WriteLine($"JSON written: {path}");
    }

    // ---------- console rendering ----------

    private static void PrintStatus(StatusReport report)
    {
        Console.WriteLine("PM4 research harness — status (report only; no statuses changed)");
        Console.WriteLine($"seed: {report.Seed}; rows: {report.RowCount}");
        Console.WriteLine();
        Console.WriteLine("=== COUNTS BY STATUS");
        foreach ((string status, int count) in report.StatusCounts.OrderBy(kv => kv.Key, StringComparer.Ordinal))
            Console.WriteLine($"  {status,-62} {count,3}");
        Console.WriteLine();
        Console.WriteLine("=== OPEN / PARTIALLY ANSWERED (priority order)");
        foreach (RankedRow row in report.RankedOpenPartial)
            Console.WriteLine($"  {row.Id,-12} {row.Priority,-4} {row.Status,-22} probe={row.ProbeCommand ?? "-",-20} {row.Question}");
        Console.WriteLine();
        Console.WriteLine("=== OPERATOR-BLOCKED (excluded from ranking)");
        foreach (string row in report.OperatorBlocked)
            Console.WriteLine($"  {row}");
        Console.WriteLine();
        Console.WriteLine("=== DRIFT (manifest status vs receipt Disposition)");
        if (report.Drift.Count == 0)
            Console.WriteLine("  none");
        foreach (DriftFinding drift in report.Drift)
            Console.WriteLine($"  {drift.Id}: manifest='{drift.ManifestStatus}' receipt='{drift.ReceiptStatus}' ({drift.ReceiptPath})");
        if (report.Warnings.Count > 0)
        {
            Console.WriteLine("=== WARNINGS");
            foreach (string warning in report.Warnings)
                Console.WriteLine($"  {warning}");
        }
    }

    private static void PrintValidation(ValidationReport report)
    {
        Console.WriteLine("PM4 research harness — receipt validation (soft warnings do not fail)");
        Console.WriteLine($"seed: {report.Seed}; receipts checked: {report.Results.Count}; hard errors: {report.HardErrorCount}; soft warnings: {report.SoftWarningCount}");
        foreach (ReceiptValidation result in report.Results)
        {
            if (!result.Exists)
            {
                Console.WriteLine($"  {result.Id,-12} MISSING FILE  {result.ReceiptPath}");
                continue;
            }
            if (result.MissingSections.Count == 0)
            {
                Console.WriteLine($"  {result.Id,-12} OK            {result.ReceiptPath}");
            }
            else
            {
                Console.WriteLine($"  {result.Id,-12} WARN           {result.ReceiptPath}");
                Console.WriteLine($"      missing: {string.Join(", ", result.MissingSections)}");
            }
        }
    }

    private static void PrintRun(RunReport report)
    {
        Console.WriteLine("PM4 research harness — run (read-only probes; fixed seed)");
        Console.WriteLine($"seed: {report.Seed}; corpus: {report.Corpus}");
        Console.WriteLine($"output root: {report.OutputRoot}");
        Console.WriteLine($"passed: {report.PassedCount}; failed: {report.FailedCount}; skipped: {report.SkippedCount}");
        Console.WriteLine();
        Console.WriteLine("=== PROBE RESULTS");
        foreach (ProbeRunResult result in report.Results)
        {
            Console.WriteLine($"  [{result.Outcome,-4}] {result.Probe,-22} row={result.RowId,-10} exit={result.ExitCode}");
            Console.WriteLine($"      summary: {result.Summary}");
            Console.WriteLine($"      report:  {result.ReportPath}");
            if (!string.IsNullOrWhiteSpace(result.Reason))
                Console.WriteLine($"      reason:  {result.Reason}");
        }
        Console.WriteLine();
        Console.WriteLine("=== SKIPPED ROWS (explicit reasons)");
        foreach (RowSkip skip in report.RowSkips)
            Console.WriteLine($"  {skip.Id,-12} {skip.Reason}");
    }

    private static void PrintNext(NextRecommendation? recommendation)
    {
        Console.WriteLine("PM4 research harness — next test recommendation (advisory only)");
        if (recommendation is null)
        {
            Console.WriteLine("  no analyzable row remains (all rows Resolved/Refuted/Operator-blocked)");
            return;
        }
        Console.WriteLine($"  id:        {recommendation.Id}");
        Console.WriteLine($"  question:  {recommendation.Question}");
        Console.WriteLine($"  status:    {recommendation.Status} ({recommendation.Priority})");
        Console.WriteLine($"  rivals:    {(recommendation.Rivals.Count == 0 ? "(none named in register)" : string.Join("; ", recommendation.Rivals))}");
        Console.WriteLine($"  next test: {recommendation.NextTest}");
        Console.WriteLine($"  fixtures:  {(recommendation.Fixtures.Count == 0 ? "(none)" : string.Join(", ", recommendation.Fixtures))}");
        Console.WriteLine($"  probe:     {recommendation.ProbeCommand ?? "(not implemented)"}");
        Console.WriteLine($"  reason:    {recommendation.Reason}");
    }

    private static void PrintUsage()
    {
        Console.WriteLine("Usage: wowviewer-inspect pm4 research <status|validate|run|next|drive|spec|docs> [--manifest <path>] [--output <json>]");
        Console.WriteLine("  status   -- aggregate counts, rank open/partial rows, flag receipt drift, list operator-blocked rows");
        Console.WriteLine("  validate -- check each receiptPath for required §9.2 sections (missing file = hard error only)");
        Console.WriteLine("  run      -- execute registered read-only probes with the manifest seed; outputs stay under --output-root");
        Console.WriteLine("             [--corpus <dir>] [--output-root <repo-relative-dir>]");
        Console.WriteLine("  next     -- recommend one analyzable question by priority, then probe availability");
        Console.WriteLine("  drive    -- orchestration loop: next -> run probe -> receipt stub -> manifest probed flag, or emit a probe spec");
        Console.WriteLine("             [--max-iterations N] [--stop-on-failure] [--dry-run] [--no-commit] [--receipt-dir <dir>] [--spec <json>]");
        Console.WriteLine("  spec     -- emit the structured probe spec for the next question with no registered probe");
        Console.WriteLine("  docs     -- regenerate the managed measured-findings section in the three PM4 docs from §9.2 receipts");
        Console.WriteLine("             [--dry-run] [--check] (no probe is run; source data is never read)");
        Console.WriteLine("  Report/recommend only: no statuses, tasks, register, reference or memory-bank files are edited.");
        Console.WriteLine("  drive/spec/docs are a separate orchestration layer; they never promote a status or edit the register.");
    }
}
