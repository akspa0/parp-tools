using System.Text;
using System.Text.RegularExpressions;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Core.Tests;

/// <summary>
/// Epic 311 T023 contract tests for <see cref="ThreeWayMergeEngine.ProposeUnified"/>: one review
/// file per tile covering all resolved fields, zero ADTs and deterministic bytes. All temporary
/// files live under wow-viewer/output/tmp/tests/.
/// </summary>
public sealed class ThreeWayMergeEngineUnifiedTests : IDisposable
{
    private static readonly string[] ExpectedTiles =
        ["0_0", "0_1", "13_28", "13_29", "13_30", "13_31", "13_32", "14_51", "15_38", "16_32", "16_38", "21_16"];

    private readonly string _root;
    private readonly string _terrainManifest;
    private readonly string _fieldManifest;
    private readonly string _baseDirectory;

    public ThreeWayMergeEngineUnifiedTests()
    {
        string repo = FindRepoRoot();
        _root = Path.Combine(repo, "output", "tmp", "tests", $"unified-propose-{Guid.NewGuid():N}");
        _terrainManifest = Path.Combine(repo, "output", "exports", "terrain-harvest-311-t015", "terrain-harvest-manifest.json");
        _fieldManifest = Path.Combine(repo, "output", "exports", "field-harvest-311-t016-t019-final", "field-harvest-manifest.json");
        _baseDirectory = Path.Combine(_root, "base");
        Directory.CreateDirectory(_root);
        Directory.CreateDirectory(_baseDirectory);
    }

    public void Dispose()
    {
        try { Directory.Delete(_root, recursive: true); }
        catch (IOException) { /* best-effort cleanup inside the managed output root */ }
    }

    [Fact]
    public void ProposeUnifiedOnRealManifestsWritesOneValidReviewFilePerTile()
    {
        Assert.True(File.Exists(_terrainManifest), $"missing {_terrainManifest}");
        Assert.True(File.Exists(_fieldManifest), $"missing {_fieldManifest}");

        string output = Path.Combine(_root, "out");
        ThreeWayProposeResult result = ThreeWayMergeEngine.ProposeUnified(Options(output));

        Assert.Equal(ExpectedTiles.Length, result.ReviewFilesWritten);
        Assert.Equal(0, result.AdtFilesWritten);
        Assert.Equal(ExpectedTiles, result.Tiles);
        Assert.Empty(result.Warnings);

        string[] jsonFiles = Directory.GetFiles(output, "*.json", SearchOption.TopDirectoryOnly);
        Assert.Equal(ExpectedTiles.Length, jsonFiles.Length);
        Assert.Empty(Directory.EnumerateFiles(output, "*.adt", SearchOption.AllDirectories));

        foreach (string tile in ExpectedTiles)
        {
            string path = Path.Combine(output, $"{tile}.json");
            Assert.True(File.Exists(path), $"missing review file {path}");

            ThreeWayProposalFile? file = ThreeWayProposalFile.FromJson(File.ReadAllText(path));
            Assert.NotNull(file);
            Assert.Empty(ThreeWayProposalFile.Validate(file));
            Assert.Equal("development", file.Map);
            Assert.Equal(tile, file.Tile);
            Assert.Equal(ThreeWayProposalFile.CurrentSchemaVersion, file.SchemaVersion);
            Assert.Equal(UnifiedFields.All.Length, file.Proposals.Count);
            Assert.Equal(UnifiedFields.All, file.Proposals.Select(static p => p.Field));
            Assert.All(file.Proposals, static p =>
            {
                Assert.Equal(ThreeWayProposalFile.DecisionPending, p.Decision);
                Assert.Matches("^[A-Za-z0-9_.-]+$", p.Id);
                Assert.Contains(p.Source, ThreeWayProposalFile.AllowedSources);
                Assert.Contains(p.Action, ThreeWayProposalFile.AllowedActions);
                Assert.NotNull(p.Evidence);
            });
        }
    }

    [Fact]
    public void ProposeUnifiedMapsWinnerDecisionsToAllowedActions()
    {
        string output = Path.Combine(_root, "out-actions");
        ThreeWayMergeEngine.ProposeUnified(Options(output));

        IReadOnlyList<UnifiedFieldWinner> winners = UnifiedMergeService.ResolveFromManifests(
            _terrainManifest, _fieldManifest);
        Assert.Equal(ExpectedTiles.Length * UnifiedFields.All.Length, winners.Count);

        foreach (UnifiedFieldWinner winner in winners)
        {
            ThreeWayProposalFile file = ThreeWayProposalFile.FromJson(
                File.ReadAllText(Path.Combine(output, $"{winner.Tile}.json")))!;
            ThreeWayProposalItem item = Assert.Single(file.Proposals, p => p.Field == winner.Field);
            Assert.Equal(winner.Source, item.Source);
            Assert.Equal(ExpectedAction(winner.Decision), item.Action);
        }
    }

    [Fact]
    public void ProposeUnifiedHonoursTileFilter()
    {
        string output = Path.Combine(_root, "out-filtered");
        ThreeWayProposeResult result = ThreeWayMergeEngine.ProposeUnified(
            Options(output, ["0_0"]));

        Assert.Equal(1, result.ReviewFilesWritten);
        Assert.Equal(0, result.AdtFilesWritten);
        Assert.Equal(["0_0"], result.Tiles);
        Assert.Single(Directory.GetFiles(output, "*.json", SearchOption.TopDirectoryOnly));
        Assert.Empty(Directory.EnumerateFiles(output, "*.adt", SearchOption.AllDirectories));

        ThreeWayProposalFile file = ThreeWayProposalFile.FromJson(
            File.ReadAllText(Path.Combine(output, "0_0.json")))!;
        Assert.Equal(UnifiedFields.All.Length, file.Proposals.Count);
    }

    [Fact]
    public void ProposeUnifiedIsByteDeterministicAndWritesUtf8WithoutBom()
    {
        string first = Path.Combine(_root, "run-1");
        string second = Path.Combine(_root, "run-2");

        ThreeWayProposeResult a = ThreeWayMergeEngine.ProposeUnified(Options(first));
        ThreeWayProposeResult b = ThreeWayMergeEngine.ProposeUnified(Options(second));

        Assert.Equal(a.ReviewFilesWritten, b.ReviewFilesWritten);
        Assert.Equal(a.Tiles, b.Tiles);
        Assert.Equal(a.Warnings, b.Warnings);
        Assert.Equal(0, a.AdtFilesWritten);
        Assert.Equal(0, b.AdtFilesWritten);

        foreach (string tile in ExpectedTiles)
        {
            byte[] firstBytes = File.ReadAllBytes(Path.Combine(first, $"{tile}.json"));
            byte[] secondBytes = File.ReadAllBytes(Path.Combine(second, $"{tile}.json"));
            Assert.Equal(firstBytes, secondBytes);
            Assert.False(firstBytes.Length >= 3 && firstBytes[0] == 0xEF && firstBytes[1] == 0xBB && firstBytes[2] == 0xBF);
            Assert.Contains("\"decision\": \"pending\"", Encoding.UTF8.GetString(firstBytes), StringComparison.Ordinal);
        }
    }

    private static string ExpectedAction(string decision)
        => decision switch
        {
            "replaced" => "replace",
            "filled-missing" => "fill",
            "kept-base" => "keep",
            "deferred" => "preserve",
            _ => "keep"
        };

    private UnifiedProposeOptions Options(string output, IReadOnlyList<string>? tileFilter = null)
        => new(_terrainManifest, _fieldManifest, _baseDirectory, output, "development", tileFilter);

    private static string FindRepoRoot()
    {
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            if (File.Exists(Path.Combine(dir.FullName, "WowViewer.slnx")))
                return dir.FullName;
        }
        throw new InvalidOperationException("Could not locate WowViewer.slnx above the test binary.");
    }
}
