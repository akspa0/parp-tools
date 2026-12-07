using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Orchestration layer above the report-only PM4 research harness. Loops
/// <c>next</c> -> run the registered probe -> write a §9.2 receipt stub -> regenerate the managed
/// PM4 doc-facts section -> set the manifest <c>probed</c> flag, or emits a structured probe spec
/// when no probe exists.
/// </summary>
/// <remarks>
/// This layer never edits statuses, tasks or the coverage-gap register, and never promotes a
/// disposition: the receipt's Disposition section is an explicit placeholder. It writes
/// repo-contained receipts, the marker-delimited compact "Measured facts" section in the managed PM4
/// research reference, the probe spec and the manifest <c>probed</c> flag, and commits those files
/// only when not in <c>--dry-run</c> and not <c>--no-commit</c>. Doc regeneration can be suppressed
/// with <c>--no-docs</c>. Probe measurement is unchanged: it calls the harness's own
/// <c>RunSingleProbe</c> path.
/// </remarks>
internal static class Pm4ResearchDriveSupport
{
    internal const string DefaultModelPin =
        "tencent/hy4-flash (fallback; openrouter/deepseek/deepseek-v4.1-flash-1017 unavailable)";
    internal const string ProbeSpecFileName = "probe-spec.json";

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        PropertyNameCaseInsensitive = true,
        // Keep '<', '+', '`' readable in the emitted spec and preserve the manifest's existing
        // literal text when the probed flag is written back.
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    // ---------- models ----------

    internal sealed class DriveOptions
    {
        public string ManifestPath { get; set; } = Pm4ResearchHarnessSupport.DefaultManifestRelativePath;
        public string? Corpus { get; set; }
        public string? OutputRoot { get; set; }
        public string? ReceiptDir { get; set; }
        public string? SpecPath { get; set; }
        public int MaxIterations { get; set; } = 1;
        public bool StopOnFailure { get; set; }
        public bool DryRun { get; set; }
        public bool NoCommit { get; set; }
        public bool NoDocs { get; set; }
        public string ModelPin { get; set; } = DefaultModelPin;
        public string? GeneratedAtUtc { get; set; }
        public string? DateStamp { get; set; }
    }

    internal sealed class DriveIteration
    {
        public int Iteration { get; set; }
        public string Id { get; set; } = "";
        public string Action { get; set; } = "";
        public string Probe { get; set; } = "";
        public string Outcome { get; set; } = "";
        public int ExitCode { get; set; }
        public string ReceiptPath { get; set; } = "";
        public string SpecPath { get; set; } = "";
        public string SpecJson { get; set; } = "";
        public string ManifestUpdated { get; set; } = "";
        public string Docs { get; set; } = "";
        public string Commit { get; set; } = "";
        public string Note { get; set; } = "";
    }

    internal sealed class DriveReport
    {
        public bool DryRun { get; set; }
        public int MaxIterations { get; set; }
        public List<DriveIteration> Iterations { get; set; } = [];
        public string StopReason { get; set; } = "";
        public string DocsSummary { get; set; } = "";
        public int ExitCode { get; set; }
    }

    internal sealed class ProbeSpec
    {
        public int SchemaVersion { get; set; } = 1;
        public string GeneratedBy { get; set; } = "pm4 research spec";
        public int Seed { get; set; }
        public string Id { get; set; } = "";
        public string Question { get; set; } = "";
        public string Status { get; set; } = "";
        public string Priority { get; set; } = "";
        public string Kind { get; set; } = "format-question";
        public List<string> Rivals { get; set; } = [];
        public string NextTest { get; set; } = "";
        public List<string> Fixtures { get; set; } = [];
        public List<string> Controls { get; set; } = [];
        public string ExpectedOutput { get; set; } = "";
        public string SuggestedProbeName { get; set; } = "";
        public string SuggestedCommand { get; set; } = "";
        public string SuggestedReceiptPath { get; set; } = "";
        public ProbeRegistration Registration { get; set; } = new();
        public string Note { get; set; } = "";
    }

    internal sealed class ProbeRegistration
    {
        public string ManifestRow { get; set; } = "";
        public Pm4ResearchHarnessSupport.RegisteredProbe RegisteredProbesEntry { get; set; } = new();
    }

    // ---------- entry points ----------

    internal static void RunDrive(string[] args)
    {
        DriveOptions options = ParseDriveOptions(args);

        Pm4ResearchHarnessSupport.ResearchManifest manifest;
        string manifestDir;
        try
        {
            manifest = Pm4ResearchHarnessSupport.LoadManifest(options.ManifestPath);
            manifestDir = Path.GetDirectoryName(Path.GetFullPath(options.ManifestPath))!;
        }
        catch (Exception ex) when (ex is IOException or JsonException or UnauthorizedAccessException)
        {
            Console.Error.WriteLine($"Error: cannot load manifest '{options.ManifestPath}': {ex.Message}");
            Environment.ExitCode = 1;
            return;
        }

        try
        {
            DriveReport report = Drive(manifest, manifestDir, options);
            PrintDrive(report);
            if (report.ExitCode != 0)
                Environment.ExitCode = report.ExitCode;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or InvalidOperationException)
        {
            Console.Error.WriteLine($"Error: drive aborted: {ex.Message}");
            Environment.ExitCode = 1;
        }
    }

    internal static void RunSpec(string[] args)
    {
        string manifestPath = Option(args, "--manifest") ?? Pm4ResearchHarnessSupport.DefaultManifestRelativePath;
        string? outputPath = Option(args, "--output");

        Pm4ResearchHarnessSupport.ResearchManifest manifest;
        string manifestDir;
        try
        {
            manifest = Pm4ResearchHarnessSupport.LoadManifest(manifestPath);
            manifestDir = Path.GetDirectoryName(Path.GetFullPath(manifestPath))!;
        }
        catch (Exception ex) when (ex is IOException or JsonException or UnauthorizedAccessException)
        {
            Console.Error.WriteLine($"Error: cannot load manifest '{manifestPath}': {ex.Message}");
            Environment.ExitCode = 1;
            return;
        }

        Pm4ResearchHarnessSupport.NextRecommendation? recommendation =
            RecommendNextUnregistered(manifest);
        if (recommendation is null)
        {
            Console.WriteLine("PM4 research spec — no unregistered analyzable question remains");
            return;
        }

        ProbeSpec spec = BuildProbeSpec(recommendation, manifest);
        Console.WriteLine(JsonSerializer.Serialize(spec, JsonOptions));

        if (!string.IsNullOrWhiteSpace(outputPath))
        {
            try
            {
                string full = Pm4ResearchHarnessSupport.EnsureRepoContained(outputPath, manifestDir);
                WriteJson(full, spec);
                Console.Error.WriteLine($"JSON written: {full}");
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or InvalidOperationException)
            {
                Console.Error.WriteLine($"Error: cannot write spec: {ex.Message}");
                Environment.ExitCode = 1;
            }
        }
    }

    // ---------- drive loop ----------

    /// <summary>
    /// Pure-ish drive loop. <paramref name="executor"/> lets focused tests substitute a fake probe
    /// runner; production passes <c>null</c> and uses the harness's own single-probe path.
    /// </summary>
    internal static DriveReport Drive(
        Pm4ResearchHarnessSupport.ResearchManifest manifest,
        string manifestDir,
        DriveOptions options,
        Func<Pm4ResearchHarnessSupport.RegisteredProbe, Pm4ResearchHarnessSupport.ProbeRunResult>? executor = null)
    {
        string corpus = options.Corpus ?? manifest.Corpus;
        string outputRoot = options.OutputRoot ?? manifest.DefaultOutputRoot;
        string receiptDir = options.ReceiptDir ?? manifestDir;
        string specPath = options.SpecPath ?? Path.Combine(outputRoot, ProbeSpecFileName);

        // Containment is enforced before any write, including in --dry-run.
        string outputFull = Pm4ResearchHarnessSupport.EnsureRepoContained(outputRoot, manifestDir);
        string receiptFull = Pm4ResearchHarnessSupport.EnsureRepoContained(receiptDir, manifestDir);
        string specFull = Pm4ResearchHarnessSupport.EnsureRepoContained(specPath, manifestDir);

        string generatedAt = options.GeneratedAtUtc
            ?? DateTime.UtcNow.ToString("yyyy-MM-ddTHH:mm:ssZ", CultureInfo.InvariantCulture);
        string dateStamp = options.DateStamp
            ?? DateTime.UtcNow.ToString("yyyy-MM-dd", CultureInfo.InvariantCulture);

        Func<Pm4ResearchHarnessSupport.RegisteredProbe, Pm4ResearchHarnessSupport.ProbeRunResult> run =
            executor ?? (probe => Pm4ResearchHarnessSupport.RunSingleProbe(
                manifest, manifestDir, corpus, outputFull, probe.Command));

        var report = new DriveReport
        {
            DryRun = options.DryRun,
            MaxIterations = options.MaxIterations,
            DocsSummary = options.NoDocs ? "skipped (--no-docs)" : options.DryRun ? "skipped (--dry-run)" : "unchanged (no probe run)",
        };
        int iterations = Math.Max(1, options.MaxIterations);

        for (int i = 1; i <= iterations; i++)
        {
            Pm4ResearchHarnessSupport.NextRecommendation? recommendation =
                Pm4ResearchHarnessSupport.RecommendNext(manifest);
            if (recommendation is null)
            {
                report.StopReason = "no analyzable question remains (all rows Resolved/Refuted/Operator-blocked)";
                break;
            }

            Pm4ResearchHarnessSupport.ResearchRow? row = manifest.Rows
                .FirstOrDefault(r => string.Equals(r.Id, recommendation.Id, StringComparison.OrdinalIgnoreCase));
            if (row is not null && row.Probed)
            {
                report.StopReason =
                    $"no unprobed question remains; next recommendation {recommendation.Id} is already probed";
                break;
            }

            if (string.IsNullOrWhiteSpace(recommendation.ProbeCommand))
            {
                ProbeSpec spec = BuildProbeSpec(recommendation, manifest);
                var iteration = new DriveIteration
                {
                    Iteration = i,
                    Id = recommendation.Id,
                    Action = "emit-spec",
                    SpecPath = specFull,
                    SpecJson = JsonSerializer.Serialize(spec, JsonOptions),
                };
                if (options.DryRun)
                {
                    iteration.Note = "dry-run: would write the probe spec (no file written)";
                }
                else
                {
                    WriteJson(specFull, spec);
                    iteration.Note = "probe spec written";
                }
                report.Iterations.Add(iteration);
                report.StopReason =
                    $"no implemented probe for {recommendation.Id}; probe spec emitted for mechanical implementation";
                break;
            }

            Pm4ResearchHarnessSupport.RegisteredProbe probe = manifest.RegisteredProbes
                .First(p => string.Equals(p.Command, recommendation.ProbeCommand, StringComparison.OrdinalIgnoreCase));
            var runIteration = new DriveIteration
            {
                Iteration = i,
                Id = recommendation.Id,
                Action = "run-probe",
                Probe = probe.Command,
            };

            if (options.DryRun)
            {
                runIteration.Outcome = "dry-run";
                runIteration.ReceiptPath = NextReceiptPath(receiptFull, recommendation.Id, dateStamp);
                runIteration.ManifestUpdated = "would set probed=true";
                runIteration.Docs = options.NoDocs ? "skipped (--no-docs)" : "skipped (--dry-run)";
                runIteration.Commit = options.NoCommit ? "would skip (--no-commit)" : "would git add/commit";
                runIteration.Note = "dry-run: would run the probe, write a receipt stub, regenerate docs and update the manifest";
                report.Iterations.Add(runIteration);
                if (row is not null)
                    row.Probed = true; // in-memory only; lets the next iteration advance
                continue;
            }

            Pm4ResearchHarnessSupport.ProbeRunResult result = run(probe);
            runIteration.Outcome = result.Outcome;
            runIteration.ExitCode = result.ExitCode;

            string receiptPath = NextReceiptPath(receiptFull, recommendation.Id, dateStamp);
            string stub = BuildReceiptStub(
                recommendation, result, manifest, manifestDir, options.ManifestPath, receiptPath,
                generatedAt, options.ModelPin);
            File.WriteAllText(receiptPath, stub);
            runIteration.ReceiptPath = receiptPath;

            bool updated = UpdateManifestProbedFlag(options.ManifestPath, recommendation.Id);
            runIteration.ManifestUpdated = updated ? "probed=true" : "already true (no change)";
            if (row is not null)
                row.Probed = true;

            var changedDocs = new List<string>();
            if (options.NoDocs)
            {
                runIteration.Docs = "skipped (--no-docs)";
            }
            else
            {
                Pm4DocFactsUpdater.UpdateResult docResult = Pm4DocFactsUpdater.Update(
                    new Pm4DocFactsUpdater.Options
                    {
                        RepoRoot = Pm4ResearchHarnessSupport.FindRepoRoot(manifestDir),
                        ExtraReceipt = receiptPath,
                    });
                runIteration.Docs = docResult.Stale ? "updated" : "unchanged";
                report.DocsSummary = runIteration.Docs;
                changedDocs.AddRange(docResult.Docs.Where(d => d.Changed).Select(d => d.DocPath));
            }

            if (options.NoCommit)
            {
                runIteration.Commit = "skipped (--no-commit)";
            }
            else
            {
                (bool ok, string message) = CommitArtifacts(
                    manifestDir, options.ManifestPath, receiptPath, recommendation.Id, probe.Command, changedDocs);
                runIteration.Commit = ok ? "committed" : $"commit failed: {message}";
                if (!ok)
                    report.ExitCode = 1;
            }

            report.Iterations.Add(runIteration);

            if (!string.Equals(result.Outcome, "pass", StringComparison.OrdinalIgnoreCase))
            {
                report.ExitCode = 1;
                if (options.StopOnFailure)
                {
                    report.StopReason =
                        $"probe {probe.Command} failed for {recommendation.Id} (--stop-on-failure)";
                    break;
                }
            }
        }

        if (string.IsNullOrEmpty(report.StopReason))
            report.StopReason = $"reached --max-iterations {iterations}";

        return report;
    }

    // ---------- spec ----------

    /// <summary>
    /// Ranks the next analyzable format question that has no registered read-only probe. Same
    /// eligibility rules as the harness <c>next</c>, but restricted to unregistered rows.
    /// </summary>
    internal static Pm4ResearchHarnessSupport.NextRecommendation? RecommendNextUnregistered(
        Pm4ResearchHarnessSupport.ResearchManifest manifest)
    {
        var registeredRows = manifest.RegisteredProbes
            .Where(p => !string.IsNullOrWhiteSpace(p.RowId))
            .Select(p => p.RowId!)
            .ToHashSet(StringComparer.OrdinalIgnoreCase);

        Pm4ResearchHarnessSupport.ResearchRow? best = manifest.Rows
            .Where(r => !r.OperatorBlocked
                        && !Pm4ResearchHarnessSupport.IsClosed(r.Status)
                        && Pm4ResearchHarnessSupport.IsOpenOrPartial(r))
            .Where(r => Pm4ResearchHarnessSupport.IsAnalyzableKind(r.Kind))
            .Where(r => string.IsNullOrWhiteSpace(r.ProbeCommand) && !registeredRows.Contains(r.Id))
            .OrderByDescending(r => PriorityRank(r.Priority))
            .ThenBy(r => r.Probed)
            .ThenBy(r => r.Id, StringComparer.OrdinalIgnoreCase)
            .FirstOrDefault();

        if (best is null)
            return null;

        return new Pm4ResearchHarnessSupport.NextRecommendation
        {
            Id = best.Id,
            Question = best.Question,
            Status = best.Status,
            Priority = best.Priority,
            Kind = best.Kind,
            Rivals = [.. best.Rivals],
            NextTest = best.NextTest,
            Fixtures = [.. best.Fixtures],
            ProbeCommand = null,
            Reason = $"highest priority ({best.Priority}) analyzable row with no registered read-only probe",
        };
    }

    internal static ProbeSpec BuildProbeSpec(
        Pm4ResearchHarnessSupport.NextRecommendation recommendation,
        Pm4ResearchHarnessSupport.ResearchManifest manifest)
    {
        string slug = Slugify($"{recommendation.Id}-{recommendation.Question}");
        return new ProbeSpec
        {
            SchemaVersion = 1,
            GeneratedBy = "pm4 research spec",
            Seed = manifest.Seed,
            Id = recommendation.Id,
            Question = recommendation.Question,
            Status = recommendation.Status,
            Priority = recommendation.Priority,
            Kind = recommendation.Kind,
            Rivals = [.. recommendation.Rivals],
            NextTest = recommendation.NextTest,
            Fixtures = [.. recommendation.Fixtures],
            Controls = DefaultControls(manifest.Seed),
            ExpectedOutput =
                $"JSON report at <output-root>/{slug}.json with per-group counts, rates and control deltas; no status change.",
            SuggestedProbeName = slug,
            SuggestedCommand = $"pm4 {slug} --input <corpus> --output <json>",
            SuggestedReceiptPath = $"research-drive-{Sanitize(recommendation.Id)}-<yyyy-MM-dd>.md",
            Registration = new ProbeRegistration
            {
                ManifestRow = recommendation.Id,
                RegisteredProbesEntry = new Pm4ResearchHarnessSupport.RegisteredProbe
                {
                    Command = slug,
                    RowId = recommendation.Id,
                    Invocation = "support-class",
                    Fixtures = [.. recommendation.Fixtures],
                    Description = $"Read-only probe for {recommendation.Id}: {recommendation.Question}",
                },
            },
            Note =
                "No registered read-only probe exists for this row. Implement the probe, register it in research-manifest.json, then re-run `pm4 research drive`.",
        };
    }

    internal static List<string> DefaultControls(int seed) =>
    [
        "positive: the discriminating population named in the register next test",
        $"negative: shuffled labels/addresses using the manifest seed ({seed})",
        "wrong-target: repeat the measurement against a deliberately wrong target/group",
        "fixture: a zero-byte or missing companion file must not crash the probe",
    ];

    // ---------- receipt stub ----------

    internal static string BuildReceiptStub(
        Pm4ResearchHarnessSupport.NextRecommendation recommendation,
        Pm4ResearchHarnessSupport.ProbeRunResult result,
        Pm4ResearchHarnessSupport.ResearchManifest manifest,
        string manifestDir,
        string manifestPath,
        string receiptPath,
        string generatedAtUtc,
        string modelPin)
    {
        string repoRoot = Pm4ResearchHarnessSupport.FindRepoRoot(manifestDir);
        string manifestRel = Relative(repoRoot, manifestPath);
        string receiptRel = Relative(repoRoot, receiptPath);
        string reportRel = string.IsNullOrWhiteSpace(result.ReportPath)
            ? "(probe report not written)"
            : Relative(repoRoot, result.ReportPath);

        var sb = new StringBuilder();
        sb.AppendLine($"# PM4 research drive — receipt stub for {recommendation.Id}");
        sb.AppendLine();
        sb.AppendLine("**Generated by:** `pm4 research drive` (orchestration layer; the harness stays report-only).");
        sb.AppendLine($"**Model pin:** {modelPin}");
        sb.AppendLine($"**Generated at (UTC):** {generatedAtUtc}");
        sb.AppendLine($"**Manifest:** `{manifestRel}`");
        sb.AppendLine($"**Probe report:** `{reportRel}`");
        sb.AppendLine($"**Receipt:** `{receiptRel}`");
        sb.AppendLine();
        sb.AppendLine("## Question and rivals");
        sb.AppendLine();
        sb.AppendLine($"**Question ({recommendation.Id}, {recommendation.Priority}, {recommendation.Status}):** {recommendation.Question}");
        sb.AppendLine();
        sb.AppendLine("**Rivals named by the register:**");
        if (recommendation.Rivals.Count == 0)
            sb.AppendLine("- (none named in the register)");
        else
            foreach (string rival in recommendation.Rivals)
                sb.AppendLine($"- {rival}");
        sb.AppendLine();
        sb.AppendLine($"**Register next test:** {recommendation.NextTest}");
        sb.AppendLine();
        sb.AppendLine("## Exact commands and exit status");
        sb.AppendLine();
        sb.AppendLine("| # | Command | Exit |");
        sb.AppendLine("|---|---|---|");
        sb.AppendLine($"| 1 | `{result.Probe}` (in-process read-only probe, seed {manifest.Seed}) | {result.ExitCode} |");
        sb.AppendLine();
        sb.AppendLine($"Probe outcome: **{result.Outcome}**.");
        if (!string.IsNullOrWhiteSpace(result.Reason))
            sb.AppendLine($"Reason: {result.Reason}");
        sb.AppendLine();
        sb.AppendLine("## Criterion -> evidence table");
        sb.AppendLine();
        sb.AppendLine("| Criterion | Evidence | Verdict |");
        sb.AppendLine("|---|---|---|");
        sb.AppendLine($"| {EscapeCell(recommendation.NextTest)} | `{reportRel}` — {EscapeCell(result.Summary)} | see report (the driver does not interpret the numbers) |");
        sb.AppendLine();
        sb.AppendLine("## Controls");
        sb.AppendLine();
        foreach (string control in DefaultControls(manifest.Seed))
            sb.AppendLine($"- {control}");
        sb.AppendLine();
        sb.AppendLine("## Limitations");
        sb.AppendLine();
        sb.AppendLine("- This is a **driver-generated stub**, not a research conclusion. The driver does not read or interpret the probe numbers.");
        sb.AppendLine("- Read-only probe output only: no runtime, visual, FPS, audio or real-client proof (SC-005).");
        sb.AppendLine("- The disposition below is a placeholder; the operator/agent must fill it in after reading the report.");
        if (!string.Equals(result.Outcome, "pass", StringComparison.OrdinalIgnoreCase))
            sb.AppendLine("- The probe exited non-zero; the failure is recorded here, not diagnosed.");
        sb.AppendLine();
        sb.AppendLine("## Disposition");
        sb.AppendLine();
        sb.AppendLine($"**{recommendation.Status} (unchanged — placeholder).** The driver did not promote a status. Fill this in after reading `{reportRel}`.");
        return sb.ToString();
    }

    // ---------- manifest flag ----------

    /// <summary>
    /// Sets <c>probed: true</c> on one manifest row, preserving the file's BOM and 2-space
    /// indentation. Returns false when the row is missing or already probed.
    /// </summary>
    internal static bool UpdateManifestProbedFlag(string manifestPath, string rowId)
    {
        string full = Path.GetFullPath(manifestPath);
        byte[] bytes = File.ReadAllBytes(full);
        bool hasBom = bytes.Length >= 3 && bytes[0] == 0xEF && bytes[1] == 0xBB && bytes[2] == 0xBF;
        string json = new UTF8Encoding(false).GetString(
            bytes, hasBom ? 3 : 0, bytes.Length - (hasBom ? 3 : 0));

        JsonNode? root = JsonNode.Parse(json);
        if (root is not JsonObject obj || obj["rows"] is not JsonArray rows)
            return false;

        foreach (JsonNode? node in rows)
        {
            if (node is not JsonObject row
                || !string.Equals((string?)row["id"], rowId, StringComparison.OrdinalIgnoreCase))
                continue;

            if (row["probed"] is JsonValue value && value.TryGetValue(out bool already) && already)
                return false;

            row["probed"] = true;
            string output = obj.ToJsonString(JsonOptions) + Environment.NewLine;
            File.WriteAllText(full, output, new UTF8Encoding(hasBom));
            return true;
        }

        return false;
    }

    // ---------- git ----------

    private static (bool Ok, string Message) CommitArtifacts(
        string manifestDir, string manifestPath, string receiptPath, string rowId, string probe,
        IReadOnlyList<string> changedDocs)
    {
        string repoRoot = Pm4ResearchHarnessSupport.FindRepoRoot(manifestDir);
        string manifestRel = Relative(repoRoot, manifestPath);
        string receiptRel = Relative(repoRoot, receiptPath);

        var paths = new List<string> { manifestRel, receiptRel };
        paths.AddRange(changedDocs.Where(d => File.Exists(Path.Combine(repoRoot, d))));

        string[] addArgs = new[] { "add", "--" }.Concat(paths).ToArray();
        (int addExit, string addOut) = RunGit(repoRoot, addArgs);
        if (addExit != 0)
            return (false, $"git add exit {addExit}: {addOut}");

        (int commitExit, string commitOut) = RunGit(
            repoRoot, "commit", "-m", $"pm4 research drive: probe {rowId} ({probe})");
        return commitExit == 0
            ? (true, commitOut)
            : (false, $"git commit exit {commitExit}: {commitOut}");
    }

    private static (int ExitCode, string Output) RunGit(string workingDirectory, params string[] arguments)
    {
        var startInfo = new ProcessStartInfo("git")
        {
            WorkingDirectory = workingDirectory,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
        };
        foreach (string argument in arguments)
            startInfo.ArgumentList.Add(argument);

        using Process process = Process.Start(startInfo)!;
        string stdout = process.StandardOutput.ReadToEnd();
        string stderr = process.StandardError.ReadToEnd();
        process.WaitForExit();
        return (process.ExitCode, (stdout + stderr).Trim());
    }

    // ---------- helpers ----------

    private static string NextReceiptPath(string receiptDir, string id, string dateStamp)
    {
        string baseName = $"research-drive-{Sanitize(id)}-{dateStamp}";
        string path = Path.Combine(receiptDir, baseName + ".md");
        int n = 2;
        while (File.Exists(path))
            path = Path.Combine(receiptDir, $"{baseName}-{n++}.md");
        return path;
    }

    private static string Relative(string root, string path)
        => Path.GetRelativePath(root, Path.GetFullPath(path)).Replace('\\', '/');

    private static string EscapeCell(string value)
        => value.Replace("|", "\\|").Replace("\r", " ").Replace("\n", " ");

    private static int PriorityRank(string priority) => priority.ToLowerInvariant() switch
    {
        "high" => 3,
        "med" or "medium" => 2,
        "low" => 1,
        _ => 0,
    };

    private static string Slugify(string value, int maxLength = 48)
    {
        var sb = new StringBuilder();
        bool pendingDash = false;
        foreach (char ch in value.ToLowerInvariant())
        {
            if (char.IsLetterOrDigit(ch))
            {
                sb.Append(ch);
                pendingDash = false;
            }
            else if (!pendingDash && sb.Length > 0)
            {
                sb.Append('-');
                pendingDash = true;
            }
        }
        string slug = sb.ToString().Trim('-');
        return slug.Length <= maxLength ? slug : slug[..maxLength].Trim('-');
    }

    private static string Sanitize(string value)
    {
        char[] chars = value.Select(ch => char.IsLetterOrDigit(ch) || ch is '-' or '_' ? ch : '_').ToArray();
        return new string(chars);
    }

    private static void WriteJson(string path, object value)
    {
        string? dir = Path.GetDirectoryName(path);
        if (!string.IsNullOrWhiteSpace(dir))
            Directory.CreateDirectory(dir);
        File.WriteAllText(path, JsonSerializer.Serialize(value, value.GetType(), JsonOptions));
    }

    private static string? Option(string[] args, string name)
    {
        for (int i = 0; i < args.Length - 1; i++)
            if (string.Equals(args[i], name, StringComparison.OrdinalIgnoreCase))
                return args[i + 1];
        return null;
    }

    private static bool HasFlag(string[] args, string name)
        => args.Any(a => string.Equals(a, name, StringComparison.OrdinalIgnoreCase));

    private static DriveOptions ParseDriveOptions(string[] args)
    {
        var options = new DriveOptions
        {
            ManifestPath = Option(args, "--manifest") ?? Pm4ResearchHarnessSupport.DefaultManifestRelativePath,
            Corpus = Option(args, "--corpus"),
            OutputRoot = Option(args, "--output-root"),
            ReceiptDir = Option(args, "--receipt-dir"),
            SpecPath = Option(args, "--spec"),
            StopOnFailure = HasFlag(args, "--stop-on-failure"),
            DryRun = HasFlag(args, "--dry-run"),
            NoCommit = HasFlag(args, "--no-commit"),
            NoDocs = HasFlag(args, "--no-docs"),
            ModelPin = Option(args, "--model-pin") ?? DefaultModelPin,
            GeneratedAtUtc = Option(args, "--generated-at"),
            DateStamp = Option(args, "--date-stamp"),
        };

        string? max = Option(args, "--max-iterations");
        if (max is not null
            && int.TryParse(max, NumberStyles.Integer, CultureInfo.InvariantCulture, out int parsed)
            && parsed > 0)
        {
            options.MaxIterations = parsed;
        }

        return options;
    }

    // ---------- console rendering ----------

    private static void PrintDrive(DriveReport report)
    {
        Console.WriteLine("PM4 research drive — orchestration layer (harness stays report-only)");
        Console.WriteLine(report.DryRun
            ? "mode: DRY RUN (no writes, no commits, no doc regeneration)"
            : "mode: live (writes receipt + managed docs + manifest probed flag; commits unless --no-commit)");
        Console.WriteLine($"max iterations: {report.MaxIterations}");
        Console.WriteLine();

        foreach (DriveIteration iteration in report.Iterations)
        {
            Console.WriteLine($"  [{iteration.Iteration}] {iteration.Id} {iteration.Action}");
            if (!string.IsNullOrEmpty(iteration.Probe))
                Console.WriteLine($"      probe:    {iteration.Probe} (exit {iteration.ExitCode}, {iteration.Outcome})");
            if (!string.IsNullOrEmpty(iteration.ReceiptPath))
                Console.WriteLine($"      receipt:  {iteration.ReceiptPath}");
            if (!string.IsNullOrEmpty(iteration.SpecPath))
                Console.WriteLine($"      spec:     {iteration.SpecPath}");
            if (!string.IsNullOrEmpty(iteration.ManifestUpdated))
                Console.WriteLine($"      manifest: {iteration.ManifestUpdated}");
            if (!string.IsNullOrEmpty(iteration.Docs))
                Console.WriteLine($"      docs:     {iteration.Docs}");
            if (!string.IsNullOrEmpty(iteration.Commit))
                Console.WriteLine($"      commit:   {iteration.Commit}");
            if (!string.IsNullOrEmpty(iteration.Note))
                Console.WriteLine($"      note:     {iteration.Note}");
            if (!string.IsNullOrEmpty(iteration.SpecJson))
            {
                Console.WriteLine("      spec json:");
                foreach (string line in iteration.SpecJson.Replace("\r\n", "\n").Split('\n'))
                    Console.WriteLine($"        {line}");
            }
        }

        Console.WriteLine();
        Console.WriteLine($"stop: {report.StopReason}");
        Console.WriteLine($"docs: {report.DocsSummary}");
    }
}
