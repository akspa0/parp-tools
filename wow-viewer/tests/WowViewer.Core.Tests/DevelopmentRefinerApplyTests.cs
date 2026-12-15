using System.Text.Json;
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

    [Fact]
    public void ReadDonorTexturesParsesManifestAndRecordsMissingPaths()
    {
        string path = Path.Combine(Path.GetTempPath(), $"v318-donor-{Guid.NewGuid():N}.json");
        File.WriteAllText(path, JsonSerializer.Serialize(new
        {
            layers = new[]
            {
                new { tile_x = 0, tile_y = 2, chunk = 5, texture_paths = new[] { "grass.blp" }, flags = 0u, alpha_base64 = (string?)null, source_digest = "abc" },
                new { tile_x = 0, tile_y = 2, chunk = 6, texture_paths = Array.Empty<string>(), flags = 0u, alpha_base64 = (string?)null, source_digest = "def" },
            },
        }));
        try
        {
            var result = DevelopmentRefinerApplySupport.ReadDonorTextures(path);
            Assert.True(result.TryGetValue((0, 2), out var byChunk));
            Assert.Equal(2, byChunk!.Count);
            Assert.Single(byChunk[5].TexturePaths);
            Assert.Empty(byChunk[6].TexturePaths); // recorded, not fabricated
        }
        finally
        {
            File.Delete(path);
        }
    }
}
