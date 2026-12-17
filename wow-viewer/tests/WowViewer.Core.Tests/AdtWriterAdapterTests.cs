using System.Text.RegularExpressions;

/// <summary>
/// Epic 322 T015: adapter contract test. Each spec-specific ADT writer is a thin adapter over the
/// base writer (<c>LkAdtWriter</c> / <c>ContiguousRegionWriter</c> / <c>MuseumPm4MapMerger</c> /
/// <c>MccvMinimapBaker</c>) and contains no raw MCNK/MCVT/MCNR/MCAL/MCLY/MCCV/MH2O byte-writing
/// logic. Contract: <c>specs/322-epic-adt-writer-consolidation/contracts/adt-writer.md</c>.
/// </summary>
public sealed class AdtWriterAdapterTests
{
    private static readonly string[] ForbiddenPatterns =
    [
        "FourCC.FromString(\"MCNK\")",
        "\"MCNK\"",
        "\"MCVT\"",
        "\"MCNR\"",
        "\"MCAL\"",
        "\"MCLY\"",
        "\"MCCV\"",
        "\"MH2O\"",
        "\"KNCM\"",
        "BinaryPrimitives.Write",
    ];

    private static readonly (string RelativePath, string[] RequiredReferences)[] Adapters =
    [
        ("tools/inspect/WowViewer.Tool.Inspect/DevelopmentChunkStitchSupport.cs", ["LkAdtWriter"]),
        ("tools/inspect/WowViewer.Tool.Inspect/DevelopmentRebuildSupport.cs", ["ContiguousRegionWriter"]),
        ("tools/inspect/WowViewer.Tool.Inspect/DevelopmentRefinerApplySupport.cs",
            ["MuseumPm4MapMerger", "MccvMinimapBaker", "DonorBrushTextureTransfer"]),
        ("tools/inspect/WowViewer.Tool.Inspect/DevelopmentMergeSupport.cs", ["MinimapMergeService"]),
        ("tools/inspect/WowViewer.Tool.Inspect/DevelopmentDonorTileTransferSupport.cs", ["LkAdtWriter"]),
        ("tools/inspect/WowViewer.Tool.Inspect/DevelopmentWholeTileReconstructSupport.cs",
            ["DonorArchiveTransferSupport", "MccvMinimapBaker"]),
        ("tools/inspect/WowViewer.Tool.Inspect/DevelopmentSwathReconstructSupport.cs",
            ["LkAdtWriter", "MccvMinimapBaker"]),
        ("src/core/WowViewer.Core.IO/Maps/DonorBrushTransfer.cs", ["MuseumPm4MapMerger"]),
        ("src/core/WowViewer.Core.IO/Maps/DonorBrushTextureTransfer.cs", ["LkAdtWriter"]),
    ];

    [Fact]
    public void Adapters_ContainNoRawChunkByteWritingLogic()
    {
        string root = GetWowViewerRoot();
        var violations = new List<string>();
        foreach ((string relativePath, _) in Adapters)
        {
            string path = Path.Combine(root, relativePath.Replace('/', Path.DirectorySeparatorChar));
            Assert.True(File.Exists(path), $"adapter source not found: {relativePath}");
            string source = File.ReadAllText(path);
            foreach (string pattern in ForbiddenPatterns)
            {
                if (source.Contains(pattern, StringComparison.Ordinal))
                    violations.Add($"{relativePath}: contains forbidden raw chunk pattern '{pattern}'");
            }
        }

        Assert.True(violations.Count == 0, string.Join(Environment.NewLine, violations));
    }

    [Fact]
    public void Adapters_ReferenceTheBaseWriter()
    {
        string root = GetWowViewerRoot();
        var violations = new List<string>();
        foreach ((string relativePath, string[] required) in Adapters)
        {
            string path = Path.Combine(root, relativePath.Replace('/', Path.DirectorySeparatorChar));
            Assert.True(File.Exists(path), $"adapter source not found: {relativePath}");
            string source = File.ReadAllText(path);
            foreach (string reference in required)
            {
                if (!Regex.IsMatch(source, $@"\b{Regex.Escape(reference)}\b"))
                    violations.Add($"{relativePath}: does not reference base writer '{reference}'");
            }
        }

        Assert.True(violations.Count == 0, string.Join(Environment.NewLine, violations));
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
