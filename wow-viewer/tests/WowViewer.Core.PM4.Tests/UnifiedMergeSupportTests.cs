using WowViewer.Tool.Inspect;

namespace WowViewer.Core.PM4.Tests;

/// <summary>
/// Epic 311 T024 CLI contract: focused coverage for the <c>merge-unified</c> argument parser.
/// The parser is pure (no console output and no <see cref="Environment.ExitCode"/> mutation), so
/// these tests need no client root, manifest or output directory.
/// </summary>
public sealed class UnifiedMergeSupportTests
{
    private static readonly string[] Required =
    [
        "--terrain-manifest", "terrain.json",
        "--field-manifest", "fields.json",
        "--candidates", "candidates",
        "--base", "base",
        "--out", "out",
        "--map", "development"
    ];

    [Fact]
    public void TryParseAcceptsProposeWithRepeatableTileFilter()
    {
        string[] args = ["--propose", .. Required, "--tile", "0_0", "--tile", "13_28"];

        Assert.True(UnifiedMergeSupport.TryParse(args, out var parsed, out string? error), error);
        Assert.True(parsed.Propose);
        Assert.False(parsed.Apply);
        Assert.Equal("terrain.json", parsed.TerrainManifest);
        Assert.Equal("fields.json", parsed.FieldManifest);
        Assert.Equal("candidates", parsed.Candidates);
        Assert.Equal("base", parsed.BaseDirectory);
        Assert.Equal("out", parsed.OutputDirectory);
        Assert.Equal("development", parsed.Map);
        Assert.Equal(["0_0", "13_28"], parsed.Tiles);
        Assert.Null(parsed.Pm4Directory);
        Assert.Null(parsed.MinimapDirectory);
        Assert.Null(parsed.ProposalsDirectory);
    }

    [Fact]
    public void TryParseAcceptsApplyWithOptionalSources()
    {
        string[] args =
        [
            "--apply", .. Required,
            "--proposals", "reviews", "--pm4", "pm4", "--minimap", "mini"
        ];

        Assert.True(UnifiedMergeSupport.TryParse(args, out var parsed, out string? error), error);
        Assert.True(parsed.Apply);
        Assert.False(parsed.Propose);
        Assert.Equal("reviews", parsed.ProposalsDirectory);
        Assert.Equal("pm4", parsed.Pm4Directory);
        Assert.Equal("mini", parsed.MinimapDirectory);
        Assert.Empty(parsed.Tiles);
    }

    [Fact]
    public void TryParseRejectsBothModes()
    {
        string[] args = ["--propose", "--apply", .. Required];

        Assert.False(UnifiedMergeSupport.TryParse(args, out _, out string? error));
        Assert.Contains("exactly one", error, StringComparison.Ordinal);
    }

    [Fact]
    public void TryParseRejectsNeitherMode()
    {
        Assert.False(UnifiedMergeSupport.TryParse(Required, out _, out string? error));
        Assert.Contains("exactly one", error, StringComparison.Ordinal);
    }

    [Fact]
    public void TryParseRejectsMissingRequiredArgument()
    {
        string[] args = ["--propose", "--terrain-manifest", "terrain.json", "--field-manifest", "fields.json"];

        Assert.False(UnifiedMergeSupport.TryParse(args, out _, out string? error));
        Assert.Contains("are required", error, StringComparison.Ordinal);
    }

    [Fact]
    public void TryParseRejectsUnknownOption()
    {
        string[] args = ["--propose", .. Required, "--not-an-option"];

        Assert.False(UnifiedMergeSupport.TryParse(args, out _, out string? error));
        Assert.Contains("unknown option", error, StringComparison.Ordinal);
    }

    [Fact]
    public void TryParseIgnoresLeadingCommandToken()
    {
        string[] args = ["merge-unified", "--propose", .. Required];

        Assert.True(UnifiedMergeSupport.TryParse(args, out var parsed, out string? error), error);
        Assert.True(parsed.Propose);
        Assert.Equal("development", parsed.Map);
    }
}
