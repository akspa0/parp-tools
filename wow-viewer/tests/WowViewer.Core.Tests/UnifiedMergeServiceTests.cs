using System.Buffers.Binary;
using System.Text;
using System.Text.Json;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Core.Tests;

/// <summary>
/// Epic 311 T021/T024 contract tests: precedence coverage, byte-level chunk preservation and
/// review-gated apply. All temporary files live under wow-viewer/output/tmp/tests/.
/// </summary>
public sealed class UnifiedMergeServiceTests : IDisposable
{
    private readonly string _root;

    public UnifiedMergeServiceTests()
    {
        string repo = FindRepoRoot();
        _root = Path.Combine(repo, "output", "tmp", "tests", $"unified-merge-{Guid.NewGuid():N}");
        Directory.CreateDirectory(_root);
    }

    public void Dispose()
    {
        try { Directory.Delete(_root, recursive: true); }
        catch (IOException) { /* best-effort cleanup inside the managed output root */ }
    }

    // ---------------------------------------------------------------- precedence table

    [Fact]
    public void PrecedenceTableCoversEverySignalInventoryField()
    {
        Assert.Equal(UnifiedFields.All.Length, UnifiedPrecedence.Table.Count);
        var seen = new HashSet<string>(StringComparer.Ordinal);
        string[] stages = ["terrain", "liquid", "texture", "objects", "mccv", "structural"];

        foreach (FieldPrecedenceRule rule in UnifiedPrecedence.Table)
        {
            Assert.Contains(rule.Field, UnifiedFields.All);
            Assert.True(seen.Add(rule.Field), $"duplicate precedence row for {rule.Field}");
            Assert.NotEmpty(rule.SourceChain);
            Assert.Contains(rule.WriteStage, stages);
            Assert.False(string.IsNullOrWhiteSpace(rule.Notes));
        }

        Assert.Equal(UnifiedFields.All.Length, seen.Count);
    }

    [Fact]
    public void ResolveOriginalWinsWhenBaseHasSignal()
    {
        (string source, string decision) = UnifiedPrecedence.Resolve("MCVT", true, false, false);
        Assert.Equal("original", source);
        Assert.Equal("kept-base", decision);
    }

    [Fact]
    public void ResolveDonorFillsWhenBaseMissing()
    {
        (string source, string decision) = UnifiedPrecedence.Resolve("MCVT", false, true, false);
        Assert.Equal("donor", source);
        Assert.Equal("filled-missing", decision);
    }

    [Fact]
    public void ResolveDonorWinsWhenStrictlyMoreComplete()
    {
        (string source, string decision) = UnifiedPrecedence.Resolve("MCVT", true, true, true);
        Assert.Equal("donor", source);
        Assert.Equal("replaced", decision);
    }

    [Fact]
    public void ResolveKeepsBaseWhenDonorIsNotMoreComplete()
    {
        (string source, string decision) = UnifiedPrecedence.Resolve("MCVT", true, true, false);
        Assert.Equal("original", source);
        Assert.Equal("kept-base", decision);
    }

    [Fact]
    public void ResolveStructuralFieldsAlwaysKeepBase()
    {
        foreach (string field in new[]
                 {
                     UnifiedFields.Mclv, UnifiedFields.Mcse, UnifiedFields.Mcms, UnifiedFields.Mcrw,
                     UnifiedFields.Mcbb, UnifiedFields.Mcmt, UnifiedFields.Mfbo, UnifiedFields.McnkFlags,
                     UnifiedFields.AreaId, UnifiedFields.HoleMask, UnifiedFields.Nlayers
                 })
        {
            (string source, string decision) = UnifiedPrecedence.Resolve(field, true, true, true);
            Assert.Equal("base", source);
            Assert.Equal("kept-base", decision);
        }
    }

    [Fact]
    public void ResolveMccvDonorIsMinimapAndMuseumIsNeverPromoted()
    {
        (string source, string decision) = UnifiedPrecedence.Resolve(UnifiedFields.Mccv, false, true, false);
        Assert.Equal("minimap", source);
        Assert.Equal("filled-missing", decision);

        FieldPrecedenceRule mccv = UnifiedPrecedence.Table.Single(static r => r.Field == UnifiedFields.Mccv);
        Assert.DoesNotContain("museum-guide", mccv.SourceChain);
        Assert.Contains("guide only", mccv.Notes, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void ResolveDefersWhenNeitherSideHasSignal()
    {
        (string source, string decision) = UnifiedPrecedence.Resolve(UnifiedFields.Mh2o, false, false, false);
        Assert.Equal("base", source);
        Assert.Equal("deferred", decision);
    }

    // ---------------------------------------------------------------- byte-level chunk helpers

    [Fact]
    public void FindChunkReturnsDataOffsetAndMinusOneWhenAbsent()
    {
        byte[] adt = BuildAdt(
            Chunk("MVER", [17, 0, 0, 0]),
            Chunk("MTEX", Encoding.ASCII.GetBytes("first.blp\0")));

        int offset = UnifiedMergeService.FindChunk(adt, "MTEX");
        Assert.True(offset > 0);
        Assert.Equal((byte)'f', adt[offset]);
        Assert.Equal(-1, UnifiedMergeService.FindChunk(adt, "MFBO"));
        Assert.Equal(-1, UnifiedMergeService.FindChunk(adt, "MTEX\0"));
    }

    [Fact]
    public void ReplaceTopLevelChunkPreservesNonTargetBytes()
    {
        byte[] mverPayload = [17, 0, 0, 0];
        byte[] mfboPayload = Enumerable.Range(0, 36).Select(static i => (byte)(i * 3)).ToArray();
        byte[] adt = BuildAdt(
            Chunk("MVER", mverPayload),
            Chunk("MTEX", Encoding.ASCII.GetBytes("old.blp\0")),
            Chunk("MFBO", mfboPayload));

        int dataOffset = UnifiedMergeService.FindChunk(adt, "MTEX");
        Assert.True(dataOffset > 0);
        int sizeOffset = dataOffset - 4;
        int oldSize = BinaryPrimitives.ReadInt32LittleEndian(adt.AsSpan(sizeOffset, 4));
        byte[] prefix = adt[..sizeOffset];
        byte[] suffix = adt[(dataOffset + oldSize)..];

        byte[] replacement = Encoding.ASCII.GetBytes("new-name.blp\0");
        byte[] patched = UnifiedMergeService.ReplaceTopLevelChunk(adt, "MTEX", replacement);

        Assert.Equal(prefix, patched[..sizeOffset]);
        Assert.Equal(suffix, patched[^suffix.Length..]);
        Assert.Equal(replacement.Length, BinaryPrimitives.ReadInt32LittleEndian(patched.AsSpan(sizeOffset, 4)));
        Assert.Equal(replacement, ChunkPayload(patched, "MTEX"));
        Assert.Equal(mverPayload, ChunkPayload(patched, "MVER"));
        Assert.Equal(mfboPayload, ChunkPayload(patched, "MFBO"));
        Assert.Equal(adt.Length - oldSize + replacement.Length, patched.Length);
    }

    [Fact]
    public void ReplaceTopLevelChunkAppendsWhenAbsentWithoutTouchingExistingBytes()
    {
        byte[] adt = BuildAdt(Chunk("MVER", [17, 0, 0, 0]), Chunk("MFBO", new byte[36]));
        byte[] payload = Encoding.ASCII.GetBytes("added.blp\0");

        byte[] patched = UnifiedMergeService.ReplaceTopLevelChunk(adt, "MTEX", payload);

        Assert.Equal(adt, patched[..adt.Length]);
        Assert.Equal(payload, ChunkPayload(patched, "MTEX"));
    }

    // ---------------------------------------------------------------- manifest resolution

    [Fact]
    public void ResolveFromManifestsOnRealManifestsCoversEveryTileAndField()
    {
        string repo = FindRepoRoot();
        string terrain = Path.Combine(repo, "output", "exports", "terrain-harvest-311-t015", "terrain-harvest-manifest.json");
        string fields = Path.Combine(repo, "output", "exports", "field-harvest-311-t016-t019-final", "field-harvest-manifest.json");
        Assert.True(File.Exists(terrain), $"missing {terrain}");
        Assert.True(File.Exists(fields), $"missing {fields}");

        IReadOnlyList<UnifiedFieldWinner> winners = UnifiedMergeService.ResolveFromManifests(terrain, fields);
        Assert.Equal(12 * UnifiedFields.All.Length, winners.Count);

        var tiles = winners.Select(static w => w.Tile).Distinct(StringComparer.Ordinal).OrderBy(static t => t, StringComparer.Ordinal).ToArray();
        Assert.Equal(12, tiles.Length);
        foreach (string tile in tiles)
        {
            Assert.Equal(UnifiedFields.All.Length, winners.Count(w => w.Tile == tile));
            Assert.Equal(UnifiedFields.All, winners.Where(w => w.Tile == tile).Select(static w => w.Field).ToArray());
        }

        Assert.Contains(winners, static w => w.Field == UnifiedFields.Mcvt && w.Source == "donor" && w.Decision == "filled-missing");
        Assert.Contains(winners, static w => w.Field == UnifiedFields.Mccv && w.Source == "minimap" && w.Decision == "filled-missing");
        Assert.Contains(winners, static w => w.Field == UnifiedFields.Mh2o && w.Source == "base" && w.Decision == "deferred");
        Assert.All(winners.Where(static w => w.Field == UnifiedFields.AreaId), static w => Assert.Equal("kept-base", w.Decision));

        IReadOnlyList<UnifiedFieldWinner> again = UnifiedMergeService.ResolveFromManifests(terrain, fields);
        Assert.Equal(
            winners.Select(static w => $"{w.Tile}|{w.Field}|{w.Source}|{w.Decision}|{w.AfterSha256}"),
            again.Select(static w => $"{w.Tile}|{w.Field}|{w.Source}|{w.Decision}|{w.AfterSha256}"));
    }

    [Fact]
    public void ResolveFromManifestsHonoursTileFilter()
    {
        string repo = FindRepoRoot();
        string terrain = Path.Combine(repo, "output", "exports", "terrain-harvest-311-t015", "terrain-harvest-manifest.json");
        string fields = Path.Combine(repo, "output", "exports", "field-harvest-311-t016-t019-final", "field-harvest-manifest.json");

        IReadOnlyList<UnifiedFieldWinner> winners = UnifiedMergeService.ResolveFromManifests(terrain, fields, ["0_0"]);
        Assert.Equal(UnifiedFields.All.Length, winners.Count);
        Assert.All(winners, static w => Assert.Equal("0_0", w.Tile));
    }

    // ---------------------------------------------------------------- review-gated apply

    [Fact]
    public void ApplyWritesZeroAdtsWhenNoProposalIsAccepted()
    {
        string proposals = Path.Combine(_root, "proposals");
        string baseDirectory = Path.Combine(_root, "base");
        string output = Path.Combine(_root, "out");
        Directory.CreateDirectory(proposals);
        Directory.CreateDirectory(Path.Combine(baseDirectory, "World", "Maps", "development"));

        byte[] baseAdt = BuildAdt(Chunk("MVER", [17, 0, 0, 0]), Chunk("MTEX", Encoding.ASCII.GetBytes("base.blp\0")));
        File.WriteAllBytes(Path.Combine(baseDirectory, "World", "Maps", "development", "development_0_0.adt"), baseAdt);
        File.WriteAllText(Path.Combine(proposals, "0_0.json"), ProposalJson("0_0", "pending", "reject"));

        UnifiedApplyResult result = UnifiedMergeService.Apply(new UnifiedApplyOptions(
            proposals, baseDirectory, output, "development", "terrain.json", "fields.json", Path.Combine(_root, "candidates")));

        Assert.Equal(0, result.AdtFilesWritten);
        Assert.Equal(0, result.TilesApplied);
        Assert.Equal(0, result.ProposalsAccepted);
        Assert.Equal(2, result.ProposalsSkipped);
        Assert.Empty(result.Winners);
        Assert.False(Directory.Exists(output) && Directory.EnumerateFiles(output, "*.adt", SearchOption.AllDirectories).Any());
    }

    [Fact]
    public void ApplyWritesOnlyAcceptedProposalsAndPreservesNonTargetChunks()
    {
        string proposals = Path.Combine(_root, "proposals");
        string baseDirectory = Path.Combine(_root, "base");
        string output = Path.Combine(_root, "out");
        string candidates = Path.Combine(_root, "candidates");
        Directory.CreateDirectory(proposals);
        Directory.CreateDirectory(Path.Combine(baseDirectory, "World", "Maps", "development"));
        Directory.CreateDirectory(Path.Combine(candidates, "candidates"));

        byte[] mfboPayload = Enumerable.Range(0, 36).Select(static i => (byte)(200 - i)).ToArray();
        byte[] baseAdt = BuildAdt(
            Chunk("MVER", [17, 0, 0, 0]),
            Chunk("MTEX", Encoding.ASCII.GetBytes("base.blp\0")),
            Chunk("MFBO", mfboPayload));
        File.WriteAllBytes(Path.Combine(baseDirectory, "World", "Maps", "development", "development_0_0.adt"), baseAdt);
        File.WriteAllText(Path.Combine(proposals, "0_0.json"), ProposalJson("0_0", "accept", "reject"));
        File.WriteAllBytes(Path.Combine(candidates, "candidates", "0_0.texture.bin"), TexturePayload("accepted.blp"));

        // This fixture is a two-chunk byte-preservation probe, not a 256-MCNK tile; the G3s gate is
        // exercised separately in AdtStructuralValidatorTests with a full structural fixture.
        UnifiedApplyResult result = UnifiedMergeService.Apply(new UnifiedApplyOptions(
            proposals, baseDirectory, output, "development", "terrain.json", "fields.json", candidates,
            EnforceStructuralValidity: false));

        Assert.Equal(1, result.AdtFilesWritten);
        Assert.Equal(1, result.TilesApplied);
        Assert.Equal(1, result.ProposalsAccepted);
        Assert.Equal(1, result.ProposalsSkipped);
        Assert.Single(result.Winners);
        Assert.Equal(UnifiedFields.Mtex, result.Winners[0].Field);

        string outputPath = Path.Combine(output, "World", "Maps", "development", "development_0_0.adt");
        Assert.True(File.Exists(outputPath));
        byte[] written = File.ReadAllBytes(outputPath);
        Assert.Equal(Encoding.ASCII.GetBytes("accepted.blp\0"), ChunkPayload(written, "MTEX"));
        Assert.Equal(mfboPayload, ChunkPayload(written, "MFBO"));
        Assert.Equal(new byte[] { 17, 0, 0, 0 }, ChunkPayload(written, "MVER"));
        Assert.Equal(-1, UnifiedMergeService.FindChunk(written, "MCCV"));
    }

    // ---------------------------------------------------------------- schema superset

    [Fact]
    public void ExpandedProposalSchemaStillValidatesOldReviewFiles()
    {
        foreach (string old in new[] { "MCVT", "MCNR", "MH2O", "MCCV", "ghost-geometry", "object-anchor" })
            Assert.Contains(old, ThreeWayProposalFile.AllowedFields);
        foreach (string field in UnifiedFields.All)
            Assert.Contains(field, ThreeWayProposalFile.AllowedFields);
        foreach (string source in new[] { "donor", "pm4", "minimap", "original", "generated", "museum-guide", "base" })
            Assert.Contains(source, ThreeWayProposalFile.AllowedSources);
        foreach (string action in new[] { "replace", "fill", "add", "keep", "preserve", "convert" })
            Assert.Contains(action, ThreeWayProposalFile.AllowedActions);

        ThreeWayProposalFile oldStyle = BuildProposal("MCVT", "donor", "replace", "pending");
        Assert.Empty(ThreeWayProposalFile.Validate(oldStyle));

        ThreeWayProposalFile newStyle = BuildProposal("MTEX", "original", "keep", "accept");
        Assert.Empty(ThreeWayProposalFile.Validate(newStyle));
        Assert.Equal(1, ThreeWayProposalFile.CurrentSchemaVersion);
    }

    // ---------------------------------------------------------------- helpers

    private static ThreeWayProposalFile BuildProposal(string field, string source, string action, string decision)
        => new(
            ThreeWayProposalFile.CurrentSchemaVersion,
            "development",
            ValidSources(),
            "0_0",
            [
                new ThreeWayProposalItem(
                    $"{field}-0_0", field, source, action,
                    new ThreeWayProposalEvidence(null, null, "identity", null), decision)
            ]);

    private static ThreeWayProposalSources ValidSources()
        => new(
            "base",
            "pm4",
            new ThreeWayDonorSource("3.0.1.8303", "Expansion01", "expansion.MPQ", "World\\Maps\\Expansion01\\Expansion01_48_15.adt"),
            "minimap");

    private static string ProposalJson(string tile, string firstDecision, string secondDecision)
    {
        ThreeWayProposalFile file = new(
            ThreeWayProposalFile.CurrentSchemaVersion,
            "development",
            ValidSources(),
            tile,
            [
                new ThreeWayProposalItem(
                    $"MTEX-{tile}", UnifiedFields.Mtex, "donor", "replace",
                    new ThreeWayProposalEvidence(null, null, "identity", null), firstDecision),
                new ThreeWayProposalItem(
                    $"MCCV-{tile}", UnifiedFields.Mccv, "minimap", "fill",
                    new ThreeWayProposalEvidence(null, null, "identity", null), secondDecision)
            ]);
        return ThreeWayProposalFile.ToJson(file);
    }

    private static byte[] TexturePayload(string name)
    {
        byte[] nameBytes = Encoding.ASCII.GetBytes(name);
        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, Encoding.ASCII, leaveOpen: true))
        {
            writer.Write(Encoding.ASCII.GetBytes("TX16"));
            writer.Write(1);
            writer.Write(nameBytes.Length);
            writer.Write(nameBytes);
            writer.Write(0); // chunk count; no per-MCNK layers in this focused fixture
        }
        return stream.ToArray();
    }

    private static byte[] BuildAdt(params byte[][] chunks)
    {
        using var stream = new MemoryStream();
        foreach (byte[] chunk in chunks)
            stream.Write(chunk);
        return stream.ToArray();
    }

    private static byte[] Chunk(string tag, byte[] payload)
    {
        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, Encoding.ASCII, leaveOpen: true))
        {
            writer.Write(Encoding.ASCII.GetBytes(new string(tag.ToCharArray().Reverse().ToArray())));
            writer.Write(payload.Length);
            writer.Write(payload);
        }
        return stream.ToArray();
    }

    private static byte[] ChunkPayload(byte[] adt, string tag)
    {
        int offset = UnifiedMergeService.FindChunk(adt, tag);
        Assert.True(offset > 0, $"chunk {tag} not found");
        int size = BinaryPrimitives.ReadInt32LittleEndian(adt.AsSpan(offset - 4, 4));
        return adt[offset..(offset + size)];
    }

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
