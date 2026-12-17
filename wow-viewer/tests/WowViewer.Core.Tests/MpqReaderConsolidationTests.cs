using System.Text.RegularExpressions;

/// <summary>
/// Epic 320 guard: the MPQ hash-table / crypt-table / header parsing lives in exactly one
/// production file (<c>MpqArchiveCatalog.cs</c>). <c>NativeMpqService</c> and
/// <c>AlphaArchiveReader</c> are thin wrappers over it; no tool or core file may re-implement
/// MPQ parsing. Contract: <c>specs/320-epic-archive-layer-consolidation/contracts/archive-catalog.md</c>.
/// </summary>
public sealed class MpqReaderConsolidationTests
{
    private static readonly string[] ForbiddenPatterns =
    [
        "0x1A51504D",
        "BuildCryptTable",
        "HashString(",
    ];

    private const string AllowedProductionFile =
        "src/core/WowViewer.Core.IO/Files/MpqArchiveCatalog.cs";

    [Fact]
    public void MpqParsingLivesInExactlyOneProductionFile()
    {
        string root = GetWowViewerRoot();
        var offenders = new List<string>();
        foreach (string directory in new[] { "src", "tools" })
        {
            string path = Path.Combine(root, directory);
            if (!Directory.Exists(path))
                continue;

            foreach (string file in Directory.EnumerateFiles(path, "*.cs", SearchOption.AllDirectories))
            {
                string relative = Path.GetRelativePath(root, file).Replace('\\', '/');
                if (string.Equals(relative, AllowedProductionFile, StringComparison.OrdinalIgnoreCase))
                    continue;

                string source = File.ReadAllText(file);
                foreach (string pattern in ForbiddenPatterns)
                {
                    if (source.Contains(pattern, StringComparison.Ordinal))
                        offenders.Add($"{relative}: contains MPQ parsing pattern '{pattern}'");
                }
            }
        }

        Assert.True(
            offenders.Count == 0,
            "MPQ parsing must live only in " + AllowedProductionFile + ":" + Environment.NewLine +
            string.Join(Environment.NewLine, offenders));
    }

    [Fact]
    public void ThinWrappersContainNoMpqParsing()
    {
        string root = GetWowViewerRoot();
        foreach (string relative in new[]
        {
            "src/core/WowViewer.Core.IO/Files/NativeMpqService.cs",
            "src/core/WowViewer.Core.IO/Files/AlphaArchiveReader.cs",
        })
        {
            string path = Path.Combine(root, relative.Replace('/', Path.DirectorySeparatorChar));
            Assert.True(File.Exists(path), $"wrapper source not found: {relative}");
            string source = File.ReadAllText(path);
            foreach (string pattern in ForbiddenPatterns)
            {
                Assert.False(
                    source.Contains(pattern, StringComparison.Ordinal),
                    $"{relative} must not contain MPQ parsing pattern '{pattern}'");
            }
        }
    }

    [Fact]
    public void ToolCallSitesDoNotReferenceNativeMpqService()
    {
        string root = GetWowViewerRoot();
        string tools = Path.Combine(root, "tools");
        var offenders = new List<string>();
        foreach (string file in Directory.EnumerateFiles(tools, "*.cs", SearchOption.AllDirectories))
        {
            string source = File.ReadAllText(file);
            if (Regex.IsMatch(source, @"\bNativeMpqService\b"))
                offenders.Add(Path.GetRelativePath(root, file).Replace('\\', '/'));
        }

        Assert.True(
            offenders.Count == 0,
            "Tool call sites must route through IArchiveCatalog / MpqArchiveCatalog:" +
            Environment.NewLine + string.Join(Environment.NewLine, offenders));
    }

    private static string GetWowViewerRoot()
    {
        DirectoryInfo? current = new(AppContext.BaseDirectory);
        while (current is not null)
        {
            if (File.Exists(Path.Combine(current.FullName, "WowViewer.slnx")))
                return current.FullName;

            current = current.Parent;
        }

        throw new DirectoryNotFoundException(
            "Could not locate the wow-viewer repository root from the test output directory.");
    }
}
