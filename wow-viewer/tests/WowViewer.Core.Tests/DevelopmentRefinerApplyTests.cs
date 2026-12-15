using WowViewer.Tool.Inspect;

namespace WowViewer.Core.Tests;

/// <summary>Spec 318 US3: argument parsing and dry-run behavior of development-refiner-apply.</summary>
public sealed class DevelopmentRefinerApplyTests
{
    [Fact]
    public void TryParseArgsAcceptsRequiredArguments()
    {
        bool ok = DevelopmentRefinerApplySupport.TryParseArgs(new[]
        {
            "--plan-json", "plan.json", "--base-dir", "base", "--height-dir", "height",
            "--minimap-dir", "minimaps", "--out", "out", "--tiles", "0_0,1_2", "--apply",
        }, out DevelopmentRefinerApplySupport.Options? options, out string? error);

        Assert.True(ok, error);
        Assert.NotNull(options);
        Assert.Equal("plan.json", options!.PlanJson);
        Assert.Equal("height", options.HeightDir);
        Assert.True(options.Apply);
        Assert.Equal(2, options.Tiles!.Count);
    }

    [Fact]
    public void TryParseArgsRejectsMissingRequiredArgument()
    {
        bool ok = DevelopmentRefinerApplySupport.TryParseArgs(new[]
        {
            "--plan-json", "plan.json", "--base-dir", "base",
        }, out _, out string? error);

        Assert.False(ok);
        Assert.Contains("missing required argument", error);
    }

    [Fact]
    public void TryParseArgsRejectsUnknownArgument()
    {
        bool ok = DevelopmentRefinerApplySupport.TryParseArgs(new[] { "--bogus", "x" }, out _, out string? error);
        Assert.False(ok);
        Assert.Contains("unknown argument", error);
    }
}
