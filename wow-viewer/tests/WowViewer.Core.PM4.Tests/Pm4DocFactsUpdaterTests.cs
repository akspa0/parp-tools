using WowViewer.Tool.Inspect;
using Xunit;

namespace WowViewer.Core.PM4.Tests;

/// <summary>
/// Focused synthetic coverage for the automatic PM4 doc-facts updater. No real corpus, client root
/// or probe execution is used: a synthetic §9.2 receipt and managed doc live under the test
/// assembly's repo-contained directory and are removed after each test.
/// </summary>
public sealed class Pm4DocFactsUpdaterTests : IDisposable
{
    private const string EvidenceRel = "wow-viewer/specs/279-decode-pm4-format/evidence";
    private const string DocRel = "wow-viewer/docs/research/pm4-format-reference.md";

    private readonly string _dir;

    public Pm4DocFactsUpdaterTests()
    {
        _dir = Path.Combine(AppContext.BaseDirectory, "pm4-doc-facts-tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(Path.Combine(_dir, EvidenceRel));
        Directory.CreateDirectory(Path.Combine(_dir, Path.GetDirectoryName(DocRel)!));
        File.WriteAllText(Path.Combine(_dir, EvidenceRel, "phase-test-mslk-2026-12-07.md"), """
            # Phase test — MSLK upper half

            **Question:** Q08 — MSLK._0x0c upper half.

            ## Criterion → evidence (real output)

            | Criterion | Measured output | Verdict |
            |---|---|---|
            | What is the upper half value? | `1,272,221/1,272,221 = 1.0000` | constant |
            | Register next test: shuffled addresses | `1,273,335/1,273,335 = 1.0000`, delta `0.0000` | PASS |
            | We believe this is not inflated | `0/1,114 = 0.0000` | PASS |
            """);
    }

    public void Dispose()
    {
        if (Directory.Exists(_dir))
            Directory.Delete(_dir, recursive: true);
    }

    private string DocPath => Path.Combine(_dir, DocRel);

    private Pm4DocFactsUpdater.Options Options(bool dryRun = false, bool check = false) => new()
    {
        RepoRoot = _dir,
        EvidenceRelativePath = EvidenceRel,
        DocPaths = [DocRel],
        DryRun = dryRun,
        Check = check,
    };

    private static int Count(string text, string token)
    {
        int count = 0, index = 0;
        while ((index = text.IndexOf(token, index, StringComparison.Ordinal)) >= 0)
        {
            count++;
            index += token.Length;
        }
        return count;
    }

    // ---------- tests ----------

    [Fact]
    public void ReplaceSection_IsIdempotent()
    {
        Pm4DocFactsUpdater.UpdateResult first = Pm4DocFactsUpdater.Update(Options());
        Assert.True(first.Docs[0].Changed);
        Assert.False(first.Docs[0].HasMarkers);
        string afterFirst = File.ReadAllText(DocPath);

        Pm4DocFactsUpdater.UpdateResult second = Pm4DocFactsUpdater.Update(Options());
        Assert.False(second.Docs[0].Changed);
        Assert.True(second.Docs[0].HasMarkers);
        Assert.Equal(afterFirst, File.ReadAllText(DocPath));
        Assert.Equal(1, Count(afterFirst, Pm4DocFactsUpdater.BeginMarker));
        Assert.Equal(1, Count(afterFirst, Pm4DocFactsUpdater.EndMarker));
    }

    [Fact]
    public void GeneratedSection_ContainsFactsOnly()
    {
        Pm4DocFactsUpdater.UpdateResult result = Pm4DocFactsUpdater.Update(Options(dryRun: true));
        string section = result.PrimarySection;

        foreach (string banned in new[]
                 {
                     "what ", "why ", "how ", "whether ", "which ", "who ", "when ",
                     "next test", "we believe", "not inflated", "open question", "?",
                 })
        {
            Assert.DoesNotContain(banned, section, StringComparison.OrdinalIgnoreCase);
        }

        Assert.Contains("1,272,221/1,272,221 = 1.0000", section, StringComparison.Ordinal);
        Assert.Contains("constant", section, StringComparison.Ordinal);
        Assert.Contains("phase-test-mslk-2026-12-07.md", section, StringComparison.Ordinal);
    }

    [Fact]
    public void GeneratedSection_CoversEveryChunk()
    {
        Pm4DocFactsUpdater.UpdateResult result = Pm4DocFactsUpdater.Update(Options(dryRun: true));
        string section = result.PrimarySection;

        foreach (string chunk in Pm4DocFactsUpdater.AllChunks)
            Assert.Contains($"| {chunk} |", section, StringComparison.Ordinal);

        Assert.Equal(Pm4DocFactsUpdater.AllChunks.Length, result.ChunkCount);
        Assert.Contains("| MVER | no probe finding recorded | n/a |", section, StringComparison.Ordinal);
    }

    [Fact]
    public void GeneratedSection_IsCompactPerChunk()
    {
        Pm4DocFactsUpdater.UpdateResult result = Pm4DocFactsUpdater.Update(Options(dryRun: true));
        string section = result.PrimarySection;

        int dataRows = section.Split('\n')
            .Count(l => l.StartsWith("| ") && !l.StartsWith("| Chunk") && !l.StartsWith("|---"));
        Assert.Equal(Pm4DocFactsUpdater.AllChunks.Length, dataRows);
        Assert.InRange(dataRows, 1, 20);
    }

    [Fact]
    public void ManagedDocs_CoversReferenceAndWikiDrafts()
    {
        Assert.Equal(3, Pm4DocFactsUpdater.ManagedDocs.Length);
        Assert.Contains("wow-viewer/docs/research/pm4-format-reference.md", Pm4DocFactsUpdater.ManagedDocs);
        Assert.Contains("wow-viewer/docs/wowdev-wiki/pm4-pd4-draft.md", Pm4DocFactsUpdater.ManagedDocs);
        Assert.Contains("wow-viewer/docs/wowdev-wiki/pm4-data-relationships.md", Pm4DocFactsUpdater.ManagedDocs);
    }

    [Fact]
    public void MultiDocUpdate_WritesIdempotentSectionsWithPerDocRelativeLinks()
    {
        string[] docs =
        [
            DocRel,
            "wow-viewer/docs/wowdev-wiki/pm4-pd4-draft.md",
            "wow-viewer/docs/wowdev-wiki/pm4-data-relationships.md",
        ];
        foreach (string rel in docs)
        {
            string full = Path.Combine(_dir, rel);
            Directory.CreateDirectory(Path.GetDirectoryName(full)!);
            File.WriteAllText(full, "# Curated heading\n\nExisting prose.\n");
        }

        var opts = new Pm4DocFactsUpdater.Options
        {
            RepoRoot = _dir,
            EvidenceRelativePath = EvidenceRel,
            DocPaths = docs,
        };

        Pm4DocFactsUpdater.UpdateResult first = Pm4DocFactsUpdater.Update(opts);
        Assert.All(first.Docs, d => Assert.True(d.Changed));
        foreach (string rel in docs)
        {
            string text = File.ReadAllText(Path.Combine(_dir, rel));
            Assert.Contains("Existing prose.", text, StringComparison.Ordinal);
            Assert.Equal(1, Count(text, Pm4DocFactsUpdater.BeginMarker));
            Assert.Equal(1, Count(text, Pm4DocFactsUpdater.EndMarker));
            Assert.Contains("phase-test-mslk-2026-12-07.md", text, StringComparison.Ordinal);
        }

        Pm4DocFactsUpdater.UpdateResult second = Pm4DocFactsUpdater.Update(opts);
        Assert.False(second.Stale);
        Assert.All(second.Docs, d => Assert.False(d.Changed));
    }

    [Fact]
    public void DryRun_DoesNotWriteDoc()
    {
        const string sentinel = "# sentinel\n";
        File.WriteAllText(DocPath, sentinel);

        Pm4DocFactsUpdater.UpdateResult result = Pm4DocFactsUpdater.Update(Options(dryRun: true));

        Assert.True(result.Stale);
        Assert.Equal(sentinel, File.ReadAllText(DocPath));
    }

    [Fact]
    public void Check_DetectsStaleThenCurrent()
    {
        const string sentinel = "# sentinel\n";
        File.WriteAllText(DocPath, sentinel);

        Pm4DocFactsUpdater.UpdateResult stale = Pm4DocFactsUpdater.Update(Options(check: true));
        Assert.True(stale.Stale);
        Assert.Equal(sentinel, File.ReadAllText(DocPath));

        Pm4DocFactsUpdater.Update(Options());

        Pm4DocFactsUpdater.UpdateResult current = Pm4DocFactsUpdater.Update(Options(check: true));
        Assert.False(current.Stale);
    }

    [Fact]
    public void MissingCuratedReceipt_IsReportedAndChunkFallsBack()
    {
        Pm4DocFactsUpdater.UpdateResult result = Pm4DocFactsUpdater.Update(Options(dryRun: true));

        Assert.Contains("phase-2z-mdbh-payloads-2026-12-07.md", result.MissingReceipts);
        Assert.Contains("| MDBH | no probe finding recorded | n/a |", result.PrimarySection, StringComparison.Ordinal);
    }
}
