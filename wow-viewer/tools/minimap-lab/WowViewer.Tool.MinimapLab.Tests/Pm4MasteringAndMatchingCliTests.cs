using System.Numerics;
using System.Text;
using System.Text.Json;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;
using WowViewer.Core.PM4.Mastering;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Tool.MinimapLab.Tests;

public sealed class Pm4MasteringAndMatchingCliTests
{
    private const string ExpectedWmoPath = "World/wmo/azeroth/buildings/spec329_test_house/spec329_house.wmo";
    private const string ExpectedM2Path = "World/doodad/spec329_test/spec329_crate.m2";

    private static readonly JsonSerializerOptions ProvenanceJsonOptions = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        WriteIndented = true,
        IncludeFields = true,
    };

    private static readonly JsonSerializerOptions ReadJsonOptions = new()
    {
        PropertyNameCaseInsensitive = true,
    };

    private static readonly byte[] PngSignature = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];

    [Theory]
    [InlineData("donor_3.3.5_wotlk")]
    [InlineData("donor_335_archive")]
    public void MprrDonorMatchCommand_Rejects335DonorRoot_ByDefault_AndAllowsWithFlag(string forbiddenLeaf)
    {
        using TempTestDir root = new();
        string targetDir = root.SubDir("target_pm4");
        string donorDir = root.SubDir(forbiddenLeaf);
        string outDir = root.SubDir("out_match");

        Pm4MasteredTile tile = BuildAsymmetricTile(tileX: 5, tileY: 6, includeCover: true, variant: 0);
        WriteMasteredTile(targetDir, "target", tile, writeProvenance: false);
        WriteMasteredTile(donorDir, "donor", tile, writeProvenance: false);

        (int rejectExit, string _, string rejectErr) = InvokeCapturingConsole(() =>
            MprrDonorMatchCommand.Run(
            [
                "--target-pm4-dir", targetDir,
                "--donor-pm4-dir", donorDir,
                "--out", outDir,
            ]));

        Assert.Equal(2, rejectExit);
        Assert.Contains("Amendment A4", rejectErr, StringComparison.OrdinalIgnoreCase);

        (int allowExit, string _, string allowErr) = InvokeCapturingConsole(() =>
            MprrDonorMatchCommand.Run(
            [
                "--target-pm4-dir", targetDir,
                "--donor-pm4-dir", donorDir,
                "--out", outDir,
                "--allow-any-era",
            ]));

        Assert.Equal(0, allowExit);
        Assert.DoesNotContain("Amendment A4", allowErr, StringComparison.OrdinalIgnoreCase);
        Assert.True(File.Exists(Path.Combine(outDir, "mprr-donor-matches.json")));
        Assert.True(File.Exists(Path.Combine(outDir, "mprr-match-pairs.png")));
    }

    [Fact]
    public void MprrDonorMatchCommand_SyntheticTiles_WritesJsonAndPng_AndRecoversRank1Match()
    {
        using TempTestDir root = new();
        string targetDir = root.SubDir("target_pm4");
        string donorDir = root.SubDir("donor_pm4");
        string outDir = root.SubDir("out_match");

        Pm4MasteredTile targetTile = BuildAsymmetricTile(tileX: 10, tileY: 12, includeCover: true, variant: 0);
        Pm4MasteredTile exactDonor = BuildAsymmetricTile(tileX: 10, tileY: 12, includeCover: true, variant: 0);
        Pm4MasteredTile decoyDonor = BuildAsymmetricTile(tileX: 11, tileY: 12, includeCover: true, variant: 1);

        WriteMasteredTile(targetDir, "target", targetTile, writeProvenance: false);
        WriteMasteredTile(donorDir, "donor_alpha", exactDonor, writeProvenance: false);
        WriteMasteredTile(donorDir, "donor_alpha", decoyDonor, writeProvenance: false);

        (int exit, string _, string err) = InvokeCapturingConsole(() =>
            MprrDonorMatchCommand.Run(
            [
                "--target-pm4-dir", targetDir,
                "--donor-pm4-dir", $"alpha={donorDir}",
                "--out", outDir,
                "--top-k", "2",
                "--min-score", "0.05",
            ]));

        Assert.True(exit == 0, $"Expected exit 0, got {exit}. Stderr: {err}");

        string jsonPath = Path.Combine(outDir, "mprr-donor-matches.json");
        string pngPath = Path.Combine(outDir, "mprr-match-pairs.png");
        Assert.True(File.Exists(jsonPath), "Expected mprr-donor-matches.json to be written.");
        Assert.True(File.Exists(pngPath), "Expected mprr-match-pairs.png to be written.");

        byte[] pngBytes = File.ReadAllBytes(pngPath);
        Assert.True(pngBytes.Length > PngSignature.Length, "Expected non-empty PNG contact sheet.");
        Assert.Equal(PngSignature, pngBytes[..PngSignature.Length]);

        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(jsonPath));
        JsonElement fineMatches = doc.RootElement.GetProperty("fine_matches");
        Assert.Equal(JsonValueKind.Array, fineMatches.ValueKind);
        Assert.True(fineMatches.GetArrayLength() >= 1, "Expected at least one fine match.");

        JsonElement rank1 = fineMatches.EnumerateArray()
            .First(e => e.GetProperty("rank").GetInt32() == 1);
        Assert.Equal(10, rank1.GetProperty("target_tile_x").GetInt32());
        Assert.Equal(12, rank1.GetProperty("target_tile_y").GetInt32());
        Assert.Equal("alpha", rank1.GetProperty("donor_map").GetString());
        Assert.Equal(10, rank1.GetProperty("donor_tile_x").GetInt32());
        Assert.Equal(12, rank1.GetProperty("donor_tile_y").GetInt32());
        Assert.Equal("Rot0", rank1.GetProperty("transform").GetString());
        Assert.True(rank1.GetProperty("score").GetSingle() > 0.99f,
            $"Expected near-exact score for identical donor tile, got {rank1.GetProperty("score").GetSingle()}.");
    }

    [Fact]
    public void Pm4ProvenanceMatchCommand_EmitsValidPm4MatchedPlacementManifest_ForWmoAndM2()
    {
        using TempTestDir root = new();
        string donorDir = root.SubDir("donor_pm4");
        string targetDir = root.SubDir("target_pm4");
        string manifestPath = Path.Combine(root.SubDir("out"), "matched-placements.json");

        Pm4MasteredTile donorTile = BuildAsymmetricTile(tileX: 5, tileY: 6, includeCover: true, variant: 0);
        Assert.Contains(donorTile.Provenance, p => string.Equals(p.AssetKind, "WMO", StringComparison.OrdinalIgnoreCase));
        Assert.Contains(donorTile.Provenance, p => string.Equals(p.AssetKind, "M2", StringComparison.OrdinalIgnoreCase));

        WriteMasteredTile(donorDir, "donor", donorTile, writeProvenance: true);
        WriteMasteredTile(targetDir, "development", donorTile, writeProvenance: false);

        (int exit, string _, string err) = InvokeCapturingConsole(() =>
            Pm4ProvenanceMatchCommand.Run(
            [
                "--target-pm4-dir", targetDir,
                "--donor-pm4-dir", donorDir,
                "--target-map", "development",
                "--out", manifestPath,
                "--min-score", "0.20",
            ]));

        Assert.True(exit == 0, $"Expected exit 0, got {exit}. Stderr: {err}");
        Assert.True(File.Exists(manifestPath), "Expected output manifest JSON to exist.");

        Pm4MatchedPlacementManifest? manifest = JsonSerializer.Deserialize<Pm4MatchedPlacementManifest>(
            File.ReadAllText(manifestPath), ReadJsonOptions);
        Assert.NotNull(manifest);
        Assert.Equal("development", manifest!.TargetMap);
        Assert.Equal(manifest.Entries.Count, manifest.TotalEntries);

        Pm4MatchedPlacementEntry wmoEntry = Assert.Single(
            manifest.Entries, e => string.Equals(e.AssetKind, "WMO", StringComparison.OrdinalIgnoreCase));
        Pm4MatchedPlacementEntry m2Entry = Assert.Single(
            manifest.Entries, e => string.Equals(e.AssetKind, "M2", StringComparison.OrdinalIgnoreCase));

        Assert.Equal(ExpectedWmoPath, wmoEntry.ModelPath);
        Assert.True(wmoEntry.Scale > 0f);
        Assert.Equal(5, wmoEntry.TileX);
        Assert.Equal(6, wmoEntry.TileY);

        Assert.Equal(ExpectedM2Path, m2Entry.ModelPath);
        Assert.True(m2Entry.Scale > 0f);
        Assert.Equal(5, m2Entry.TileX);
        Assert.Equal(6, m2Entry.TileY);
    }

    [Fact]
    public void Pm4ProvenanceMatchCommand_Refine7Dof_EnabledByDefaultAndDisabledWithFlag()
    {
        using TempTestDir root = new();
        string donorDir = root.SubDir("donor_pm4");
        string targetDir = root.SubDir("target_pm4");
        string outDefault = Path.Combine(root.SubDir("out_default"), "matched.json");
        string outNoRefine = Path.Combine(root.SubDir("out_norefine"), "matched.json");

        const int tileX = 5;
        const int tileY = 6;
        Pm4TerrainTileInput terrain = Pm4TerrainTileInput.CreateEmpty(tileX, tileY);
        Vector3 basePos = new(
            Pm4CoordinateService.MapOrigin - ((tileY + 0.45f) * Pm4CoordinateService.TileSize),
            Pm4CoordinateService.MapOrigin - ((tileX + 0.45f) * Pm4CoordinateService.TileSize),
            20.0f);

        Pm4M2PlacementInput BuildM2(Vector3 pos, Vector3 rot, int rawScale1024) => new(
            ModelPath: ExpectedM2Path,
            UniqueId: 500u,
            Position: pos,
            RotationDegrees: rot,
            RawScale1024: rawScale1024,
            HeaderBoundsMin: new Vector3(-5f, -4f, -1f),
            HeaderBoundsMax: new Vector3(5f, 4f, 4f),
            CollisionVertices:
            [
                new(-4f, -3f, 0f),
                new(5f, -3f, 0.5f),
                new(5f, 4f, 1.0f),
                new(-4f, 4f, 0.25f),
                new(0.5f, 0.5f, 1.5f),
            ],
            CollisionIndices: [0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4]);

        Pm4MasteredTile donorTile = Pm4NavmeshMasterBuilder.BuildTile(
            terrain, [], [BuildM2(basePos, Vector3.Zero, 1024)], [], Pm4MasteringOptions.Default);

        Vector3 trueTargetPos = basePos + new Vector3(1.25f, -0.75f, 0.5f);
        Vector3 trueTargetRot = new(4.0f, 6.0f, -2.0f);
        const int trueScale1024 = 1280; // 1.25
        Pm4MasteredTile targetTile = Pm4NavmeshMasterBuilder.BuildTile(
            terrain, [], [BuildM2(trueTargetPos, trueTargetRot, trueScale1024)], [], Pm4MasteringOptions.Default);

        WriteMasteredTile(donorDir, "donor", donorTile, writeProvenance: true);
        WriteMasteredTile(targetDir, "development", targetTile, writeProvenance: false);

        (int exitDef, string outDefText, string errDef) = InvokeCapturingConsole(() =>
            Pm4ProvenanceMatchCommand.Run(
            [
                "--target-pm4-dir", targetDir,
                "--donor-pm4-dir", donorDir,
                "--target-map", "development",
                "--out", outDefault,
                "--no-wmos",
                "--min-score", "0.10",
            ]));
        Assert.True(exitDef == 0, $"Expected exit 0, got {exitDef}. Stderr: {errDef}");
        Assert.Contains("7-DOF refinement:", outDefText, StringComparison.Ordinal);

        Pm4MatchedPlacementManifest? defManifest = JsonSerializer.Deserialize<Pm4MatchedPlacementManifest>(
            File.ReadAllText(outDefault), ReadJsonOptions);
        Assert.NotNull(defManifest);
        Pm4MatchedPlacementEntry refinedM2 = Assert.Single(defManifest!.Entries);
        Assert.Equal(trueScale1024, (int)MathF.Round(refinedM2.Scale * 1024f));
        Assert.True(Vector3.Distance(
            new Vector3(refinedM2.PositionX, refinedM2.PositionY, refinedM2.PositionZ),
            trueTargetPos) < 0.25f);

        (int exitOff, string outOffText, string errOff) = InvokeCapturingConsole(() =>
            Pm4ProvenanceMatchCommand.Run(
            [
                "--target-pm4-dir", targetDir,
                "--donor-pm4-dir", donorDir,
                "--target-map", "development",
                "--out", outNoRefine,
                "--no-wmos",
                "--no-refine-7dof",
                "--min-score", "0.10",
            ]));
        Assert.True(exitOff == 0, $"Expected exit 0, got {exitOff}. Stderr: {errOff}");
        Assert.DoesNotContain("7-DOF refinement:", outOffText, StringComparison.Ordinal);

        Pm4MatchedPlacementManifest? offManifest = JsonSerializer.Deserialize<Pm4MatchedPlacementManifest>(
            File.ReadAllText(outNoRefine), ReadJsonOptions);
        Assert.NotNull(offManifest);
        Pm4MatchedPlacementEntry unrefinedM2 = Assert.Single(offManifest!.Entries);
        Assert.Equal(1.0f, unrefinedM2.Scale, 3);
    }

    [Fact]
    public void MprrDonorMatchCommand_DonorRoot_DiscoversAllMapSubdirectories_AndEnforcesA4Guard()
    {
        using TempTestDir root = new();
        string targetDir = root.SubDir("target_pm4");
        string donorRoot = root.SubDir("donor_root");
        string donorAzeroth = root.SubDir(Path.Combine("donor_root", "Azeroth"));
        string donorNorthrend = root.SubDir(Path.Combine("donor_root", "Northrend"));
        string outDir = root.SubDir("out_match");
        string forbiddenRoot = root.SubDir("donor_3.3.5_root");

        Pm4MasteredTile targetTile = BuildAsymmetricTile(tileX: 10, tileY: 12, includeCover: true, variant: 0);
        Pm4MasteredTile decoyTile = BuildAsymmetricTile(tileX: 10, tileY: 12, includeCover: true, variant: 1);
        WriteMasteredTile(targetDir, "development", targetTile, writeProvenance: false);
        WriteMasteredTile(donorAzeroth, "Azeroth", decoyTile, writeProvenance: false);
        WriteMasteredTile(donorNorthrend, "Northrend", targetTile, writeProvenance: false);

        (int guardExit, string _, string guardErr) = InvokeCapturingConsole(() =>
            MprrDonorMatchCommand.Run(
            [
                "--target-pm4-dir", targetDir,
                "--donor-root", forbiddenRoot,
                "--out", outDir,
            ]));
        Assert.Equal(2, guardExit);
        Assert.Contains("Amendment A4", guardErr, StringComparison.OrdinalIgnoreCase);

        (int exit, string _, string err) = InvokeCapturingConsole(() =>
            MprrDonorMatchCommand.Run(
            [
                "--target-pm4-dir", targetDir,
                "--donor-root", donorRoot,
                "--out", outDir,
                "--min-score", "0.10",
            ]));
        Assert.True(exit == 0, $"Expected exit 0, got {exit}. Stderr: {err}");

        using JsonDocument json = JsonDocument.Parse(File.ReadAllText(Path.Combine(outDir, "mprr-donor-matches.json")));
        Assert.Equal(2, json.RootElement.GetProperty("donors").GetArrayLength());
        JsonElement first = json.RootElement.GetProperty("fine_matches")[0];
        Assert.Equal("Northrend", first.GetProperty("donor_map").GetString());
    }

    [Fact]
    public void Pm4ProvenanceMatchCommand_Rejects335DonorRoot_ByDefault()
    {
        using TempTestDir root = new();
        string targetDir = root.SubDir("target_pm4");
        string donorDir = root.SubDir("donor_3.3.5_forbidden");
        string manifestPath = Path.Combine(root.SubDir("out"), "matched.json");

        Pm4MasteredTile tile = BuildAsymmetricTile(tileX: 5, tileY: 6, includeCover: true, variant: 0);
        WriteMasteredTile(targetDir, "development", tile, writeProvenance: false);
        WriteMasteredTile(donorDir, "donor", tile, writeProvenance: true);

        (int exit, string _, string err) = InvokeCapturingConsole(() =>
            Pm4ProvenanceMatchCommand.Run(
            [
                "--target-pm4-dir", targetDir,
                "--donor-pm4-dir", donorDir,
                "--target-map", "development",
                "--out", manifestPath,
            ]));

        Assert.Equal(2, exit);
        Assert.Contains("Amendment A4", err, StringComparison.OrdinalIgnoreCase);
        Assert.False(File.Exists(manifestPath));
    }

    [Fact]
    public void Pm4ProvenanceMatchCommand_ApplyToMapDir_SkipsAuthenticTier1Tiles()
    {
        using TempTestDir root = new();
        string donorDir = root.SubDir("donor_pm4");
        string targetDir = root.SubDir("target_pm4");
        string applyDir = root.SubDir("apply_map");
        string manifestPath = Path.Combine(root.SubDir("out"), "matched.json");

        Pm4MasteredTile tileTier1 = BuildAsymmetricTile(tileX: 5, tileY: 6, includeCover: true, variant: 0);
        Pm4MasteredTile tileNonTier1 = BuildAsymmetricTile(tileX: 5, tileY: 7, includeCover: true, variant: 0);

        WriteMasteredTile(donorDir, "donor", tileTier1, writeProvenance: true);
        WriteMasteredTile(donorDir, "donor", tileNonTier1, writeProvenance: true);
        WriteMasteredTile(targetDir, "development", tileTier1, writeProvenance: false);
        WriteMasteredTile(targetDir, "development", tileNonTier1, writeProvenance: false);

        string authenticAdtPath = Path.Combine(applyDir, "development_5_6.adt");
        byte[] authenticBytes = Encoding.ASCII.GetBytes("AUTHENTIC-TIER1-ADT-SENTINEL");
        File.WriteAllBytes(authenticAdtPath, authenticBytes);

        (int exit, string outText, string err) = InvokeCapturingConsole(() =>
            Pm4ProvenanceMatchCommand.Run(
            [
                "--target-pm4-dir", targetDir,
                "--donor-pm4-dir", donorDir,
                "--target-map", "development",
                "--out", manifestPath,
                "--apply-to-map-dir", applyDir,
                "--min-score", "0.20",
            ]));

        Assert.True(exit == 0, $"Expected exit 0, got {exit}. Stderr: {err}");
        Assert.Equal(authenticBytes, File.ReadAllBytes(authenticAdtPath));
        Assert.False(
            File.Exists(Path.Combine(applyDir, "development_5_6.pm4-placements.json")),
            "Authentic Tier 1 tile must not receive a per-tile placement JSON.");
        Assert.Contains("SKIP Tier-1", outText, StringComparison.OrdinalIgnoreCase);

        string nonTier1PlacementsPath = Path.Combine(applyDir, "development_5_7.pm4-placements.json");
        Assert.True(
            File.Exists(nonTier1PlacementsPath),
            "Non-Tier-1 matched tile should receive a per-tile placement JSON.");

        Pm4MatchedPlacementManifest? perTile = JsonSerializer.Deserialize<Pm4MatchedPlacementManifest>(
            File.ReadAllText(nonTier1PlacementsPath), ReadJsonOptions);
        Assert.NotNull(perTile);
        Assert.True(perTile!.TotalEntries > 0);
        Assert.All(perTile.Entries, e =>
        {
            Assert.Equal(5, e.TileX);
            Assert.Equal(7, e.TileY);
        });
    }

    [Fact]
    public void Pm4MasterCommand_Resume_SkipsExistingFiles_AndJobsProducesIdenticalBytes()
    {
        using TempTestDir root = new();
        string mapDir = root.SubDir("map_src");
        string outJobs1 = root.SubDir("out_j1");
        string outJobs2 = root.SubDir("out_j2");

        File.WriteAllBytes(Path.Combine(mapDir, "testmap_0_0.adt"), BuildMinimalLkAdtBytes("testmap", 0, 0, 12f));
        File.WriteAllBytes(Path.Combine(mapDir, "testmap_1_0.adt"), BuildMinimalLkAdtBytes("testmap", 1, 0, 18f));

        (int exit1, string _, string err1) = InvokeCapturingConsole(() =>
            Pm4MasterCommand.Run(["--map-dir", mapDir, "--map", "testmap", "--out", outJobs1, "--mprr-only", "--jobs", "1"]));
        Assert.True(exit1 == 0, $"Expected exit 0 for jobs=1, got {exit1}. Stderr: {err1}");

        (int exit2, string _, string err2) = InvokeCapturingConsole(() =>
            Pm4MasterCommand.Run(["--map-dir", mapDir, "--map", "testmap", "--out", outJobs2, "--mprr-only", "--jobs", "2"]));
        Assert.True(exit2 == 0, $"Expected exit 0 for jobs=2, got {exit2}. Stderr: {err2}");

        string[] pm4Names = ["testmap_00_00.pm4", "testmap_01_00.pm4"];
        foreach (string name in pm4Names)
        {
            byte[] b1 = File.ReadAllBytes(Path.Combine(outJobs1, name));
            byte[] b2 = File.ReadAllBytes(Path.Combine(outJobs2, name));
            Assert.NotEmpty(b1);
            Assert.Equal(b1, b2);
        }

        // Write sentinel bytes to confirm --resume does not overwrite existing mastered outputs.
        string sentinelPath = Path.Combine(outJobs1, pm4Names[0]);
        byte[] sentinel = Encoding.ASCII.GetBytes("EXISTING-PM4-SENTINEL");
        File.WriteAllBytes(sentinelPath, sentinel);

        (int exitResume, string outResume, string errResume) = InvokeCapturingConsole(() =>
            Pm4MasterCommand.Run(["--map-dir", mapDir, "--map", "testmap", "--out", outJobs1, "--mprr-only", "--resume", "--jobs", "2"]));
        Assert.True(exitResume == 0, $"Expected exit 0 for --resume, got {exitResume}. Stderr: {errResume}");
        Assert.Equal(sentinel, File.ReadAllBytes(sentinelPath));
        Assert.Contains("skipped (resume)", outResume, StringComparison.OrdinalIgnoreCase);

        using JsonDocument report = JsonDocument.Parse(File.ReadAllText(Path.Combine(outJobs1, "pm4-master-report.json")));
        Assert.Equal(0, report.RootElement.GetProperty("tiles_mastered").GetInt32());
        Assert.Equal(2, report.RootElement.GetProperty("tiles_skipped").GetInt32());
    }

    [Fact]
    public void Pm4ProvenanceMatchCommand_PatchAdtDir_WritesPatchedLkAdts_AndProtectsTier1Tiles()
    {
        using TempTestDir root = new();
        string donorDir = root.SubDir("donor_pm4");
        string targetDir = root.SubDir("target_pm4");
        string sourceAdtDir = root.SubDir("source_adts");
        string guideMapDir = root.SubDir("guide_adts");
        string patchOutDir = root.SubDir("patch_out");
        string patchOutDir2 = root.SubDir("patch_out_2");
        string manifestPath = Path.Combine(root.SubDir("out"), "matched.json");

        Pm4MasteredTile tile56 = BuildAsymmetricTile(tileX: 5, tileY: 6, includeCover: true, variant: 0);
        Pm4MasteredTile tile57 = BuildAsymmetricTile(tileX: 5, tileY: 7, includeCover: true, variant: 0);
        WriteMasteredTile(donorDir, "donor", tile56, writeProvenance: true);
        WriteMasteredTile(donorDir, "donor", tile57, writeProvenance: true);
        WriteMasteredTile(targetDir, "development", tile56, writeProvenance: false);
        WriteMasteredTile(targetDir, "development", tile57, writeProvenance: false);

        byte[] base56 = BuildMinimalLkAdtBytes("development", 5, 6, 10f);
        byte[] base57 = BuildMinimalLkAdtBytes("development", 5, 7, 10f);
        byte[] tex0Bytes = Encoding.ASCII.GetBytes("FAKE-TEX0-SENTINEL");
        byte[] obj0Bytes = Encoding.ASCII.GetBytes("FAKE-OBJ0-SENTINEL");
        byte[] wdtBytes = Encoding.ASCII.GetBytes("FAKE-WDT-SENTINEL");
        File.WriteAllBytes(Path.Combine(sourceAdtDir, "development_5_6.adt"), base56);
        File.WriteAllBytes(Path.Combine(sourceAdtDir, "development_5_6_tex0.adt"), tex0Bytes);
        File.WriteAllBytes(Path.Combine(sourceAdtDir, "development_5_6_obj0.adt"), obj0Bytes);
        File.WriteAllBytes(Path.Combine(sourceAdtDir, "development_5_7.adt"), base57);
        File.WriteAllBytes(Path.Combine(sourceAdtDir, "development.wdt"), wdtBytes);

        // Authentic Tier 1 tile (5, 6) in guide dir must remain untouched verbatim.
        File.WriteAllBytes(Path.Combine(guideMapDir, "development_5_6.adt"), base56);

        (int exit, string outText, string err) = InvokeCapturingConsole(() =>
            Pm4ProvenanceMatchCommand.Run(
            [
                "--target-pm4-dir", targetDir,
                "--donor-pm4-dir", donorDir,
                "--target-map", "development",
                "--out", manifestPath,
                "--patch-adt-dir", sourceAdtDir,
                "--patch-out-dir", patchOutDir,
                "--guide-map-dir", guideMapDir,
                "--min-score", "0.20",
                "--jobs", "2",
            ]));

        Assert.True(exit == 0, $"Expected exit 0, got {exit}. Stderr: {err}");
        Assert.Contains("Patched LK v18 ADTs:", outText, StringComparison.Ordinal);
        Assert.Equal(wdtBytes, File.ReadAllBytes(Path.Combine(patchOutDir, "development.wdt")));
        Assert.Equal(base56, File.ReadAllBytes(Path.Combine(patchOutDir, "development_5_6.adt")));
        Assert.Equal(tex0Bytes, File.ReadAllBytes(Path.Combine(patchOutDir, "development_5_6_tex0.adt")));
        Assert.Equal(obj0Bytes, File.ReadAllBytes(Path.Combine(patchOutDir, "development_5_6_obj0.adt")));

        byte[] patched57Bytes = File.ReadAllBytes(Path.Combine(patchOutDir, "development_5_7.adt"));
        LkAdtData patched57 = LkAdtReader.Read(patched57Bytes, tex0Bytes: null, obj0Bytes: null, 5, 7);
        Assert.Contains(patched57.WorldModelNames, n => string.Equals(n.Replace('\\', '/'), ExpectedWmoPath, StringComparison.OrdinalIgnoreCase));
        Assert.Contains(patched57.ModelNames, n => string.Equals(n.Replace('\\', '/'), ExpectedM2Path, StringComparison.OrdinalIgnoreCase));
        Assert.NotEmpty(patched57.WorldModelPlacements);
        Assert.NotEmpty(patched57.ModelPlacements);
        Assert.All(patched57.WorldModelPlacements, w => Assert.True(w.UniqueId > 0));
        Assert.All(patched57.ModelPlacements, m => Assert.True(m.UniqueId > 0));
        Assert.Contains(patched57.Chunks, c => c.WorldModelRefs.Count > 0);
        Assert.Contains(patched57.Chunks, c => c.DoodadRefs.Count > 0);

        // Fast patch-only mode from saved JSON manifest produces identical bytes without PM4/client inputs.
        (int exit2, string _, string err2) = InvokeCapturingConsole(() =>
            Pm4ProvenanceMatchCommand.Run(
            [
                "--placements-json", manifestPath,
                "--patch-adt-dir", sourceAdtDir,
                "--patch-out-dir", patchOutDir2,
                "--guide-map-dir", guideMapDir,
            ]));
        Assert.True(exit2 == 0, $"Expected exit 0 in --placements-json mode, got {exit2}. Stderr: {err2}");
        Assert.Equal(patched57Bytes, File.ReadAllBytes(Path.Combine(patchOutDir2, "development_5_7.adt")));
        Assert.Equal(base56, File.ReadAllBytes(Path.Combine(patchOutDir2, "development_5_6.adt")));
    }

    private static byte[] BuildMinimalLkAdtBytes(string mapName, int tileX, int tileY, float height)
    {
        const float mapOrigin = 17066.6666667f;
        const float tileSize = 533.3333333f;
        const float chunkSize = 33.3333333f;
        List<LkMcnkData> chunks = new(256);
        for (int cy = 0; cy < TerrainVertexLattice.ChunksPerAxis; cy++)
        {
            for (int cx = 0; cx < TerrainVertexLattice.ChunksPerAxis; cx++)
            {
                chunks.Add(new LkMcnkData
                {
                    IndexX = cx,
                    IndexY = cy,
                    Flags = 0,
                    AreaId = 0,
                    NLayers = 0,
                    HoleMask = 0,
                    BaseHeight = height,
                    Heights = new float[TerrainVertexLattice.SamplesPerChunk],
                    Normals = new byte[448],
                    Layers = [],
                    MccvColors = null,
                    PosX = mapOrigin - (tileY * tileSize) - (cy * chunkSize),
                    PosY = mapOrigin - (tileX * tileSize) - (cx * chunkSize),
                    PosZ = height,
                });
            }
        }

        LkAdtData adt = new()
        {
            MapName = mapName,
            TileX = tileX,
            TileY = tileY,
            TextureNames = [],
            Chunks = chunks,
        };
        return LkAdtWriter.Build(adt, MapConversionTargetFormat.LkAdtV18);
    }

    [Fact]
    public void Program_HelpAndMissingArgs_HandlesNewCommandsCleanly()
    {
        string[] commands = ["master-pm4", "match-mprr-donors", "decode-pm4-objects"];

        foreach (string cmd in commands)
        {
            (int helpExit, string helpOut, string helpErr) = InvokeCapturingConsole(() => Program.Main([cmd, "--help"]));
            Assert.True(helpExit == 0, $"Expected '{cmd} --help' to return 0, got {helpExit}. Stderr: {helpErr}");
            Assert.False(string.IsNullOrWhiteSpace(helpOut));

            (int missingExit, string _, string missingErr) = InvokeCapturingConsole(() => Program.Main([cmd]));
            Assert.True(missingExit == 2, $"Expected '{cmd}' with no args to return 2, got {missingExit}.");
            Assert.Contains("Error:", missingErr, StringComparison.Ordinal);
        }
    }

    private static Pm4MasteredTile BuildAsymmetricTile(int tileX, int tileY, bool includeCover, int variant)
    {
        Pm4TerrainTileInput terrain = BuildAsymmetricTerrain(tileX, tileY, variant);
        List<Pm4WmoPlacementInput> wmos = [];
        List<Pm4M2PlacementInput> m2s = [];

        if (includeCover)
        {
            float centerX = Pm4CoordinateService.MapOrigin - ((tileY + 0.5f) * Pm4TitiPlacementMath.TileWidthFloat32);
            float centerY = Pm4CoordinateService.MapOrigin - ((tileX + 0.5f) * Pm4TitiPlacementMath.TileWidthFloat32);

            float wmoOffsetX = variant == 0 ? -90f : 110f;
            float wmoOffsetY = variant == 0 ? -60f : 95f;
            Vector3 wmoPos = new(centerX + wmoOffsetX, centerY + wmoOffsetY, 20f);
            wmos.Add(BuildSyntheticWmo(wmoPos, uniqueId: (uint)(1000 + tileX * 100 + tileY)));

            float m2OffsetX = variant == 0 ? 75f : -120f;
            float m2OffsetY = variant == 0 ? 85f : -80f;
            Vector3 m2Pos = new(centerX + m2OffsetX, centerY + m2OffsetY, 15f);
            m2s.Add(BuildSyntheticM2(m2Pos, uniqueId: (uint)(2000 + tileX * 100 + tileY)));
        }

        return Pm4NavmeshMasterBuilder.BuildTile(
            terrain,
            wmos,
            m2s,
            destructibles: [],
            Pm4MasteringOptions.Default);
    }

    private static Pm4TerrainTileInput BuildAsymmetricTerrain(int tileX, int tileY, int variant)
    {
        int outer = Pm4TerrainTileInput.OuterVertsPerTileSide;
        int cells = Pm4TerrainTileInput.CellsPerTileSide;
        int chunks = Pm4TerrainTileInput.ChunksPerSide * Pm4TerrainTileInput.ChunksPerSide;

        float[,] cornerHeights = new float[outer, outer];
        float[,] innerHeights = new float[cells, cells];
        byte[] chunkFlags = new byte[chunks];
        ushort[] chunkHoles = new ushort[chunks];
        float[,] liquidHeights = new float[outer, outer];
        bool[,] liquidWet = new bool[cells, cells];

        // Asymmetric steep ridge and liquid basin that break D4 symmetry.
        int steepY0 = variant == 0 ? 8 : 72;
        int steepY1 = variant == 0 ? 44 : 112;
        int steepX0 = variant == 0 ? 12 : 68;
        int steepX1 = variant == 0 ? 34 : 96;

        for (int y = steepY0; y <= steepY1; y++)
        {
            for (int x = steepX0; x <= steepX1; x++)
            {
                cornerHeights[y, x] = 180f;
                if (y < cells && x < cells)
                    innerHeights[y, x] = 180f;
            }
        }

        int wetY0 = variant == 0 ? 78 : 10;
        int wetY1 = variant == 0 ? 116 : 42;
        int wetX0 = variant == 0 ? 22 : 76;
        int wetX1 = variant == 0 ? 70 : 118;

        for (int y = wetY0; y < wetY1; y++)
        {
            for (int x = wetX0; x < wetX1; x++)
            {
                liquidWet[y, x] = true;
                liquidHeights[y, x] = 5f;
                liquidHeights[y, x + 1] = 5f;
                liquidHeights[y + 1, x] = 5f;
                liquidHeights[y + 1, x + 1] = 5f;
            }
        }

        return new Pm4TerrainTileInput(
            tileX,
            tileY,
            cornerHeights,
            innerHeights,
            chunkFlags,
            chunkHoles,
            liquidHeights,
            liquidWet);
    }

    private static Pm4WmoPlacementInput BuildSyntheticWmo(Vector3 position, uint uniqueId)
    {
        const float halfX = 12f;
        const float halfY = 8f;
        Vector3[] verts =
        [
            new(-halfX, -halfY, 0f),
            new(halfX, -halfY, 0f),
            new(halfX, halfY, 0f),
            new(-halfX, halfY, 0f),
            new(-halfX, -halfY, 6f),
            new(halfX, -halfY, 6f),
            new(halfX, halfY, 6f),
            new(-halfX, halfY, 6f),
        ];

        // Two collidable upward floors (ground level + elevated terrace) for asymmetric shape.
        ushort[] indices =
        [
            0, 1, 2,
            0, 2, 3,
            4, 5, 6,
            4, 6, 7,
        ];
        byte[] faceFlags = [0x28, 0x28, 0x28, 0x28];
        byte[] faceMaterials = [0, 0, 0, 0];

        Pm4WmoGroupInput group = new(
            GroupIndex: 0,
            Flags: 0x08, // exterior
            BoundsMin: new Vector3(-halfX, -halfY, 0f),
            BoundsMax: new Vector3(halfX, halfY, 6f),
            Vertices: verts,
            Indices: indices,
            FaceFlags: faceFlags,
            FaceMaterials: faceMaterials,
            Liquid: null);

        return new Pm4WmoPlacementInput(
            ModelPath: ExpectedWmoPath,
            UniqueId: uniqueId,
            Position: position,
            RotationDegrees: Vector3.Zero,
            Scale: 1f,
            BoundsMin: new Vector3(-halfX, -halfY, 0f),
            BoundsMax: new Vector3(halfX, halfY, 6f),
            Groups: [group]);
    }

    private static Pm4M2PlacementInput BuildSyntheticM2(Vector3 position, uint uniqueId)
    {
        const float halfX = 5f;
        const float halfY = 4f;
        Vector3[] verts =
        [
            new(-halfX, -halfY, 2f),
            new(halfX, -halfY, 2f),
            new(halfX, halfY, 2f),
            new(-halfX, halfY, 2f),
        ];
        ushort[] indices =
        [
            0, 1, 2,
            0, 2, 3,
        ];

        return new Pm4M2PlacementInput(
            ModelPath: ExpectedM2Path,
            UniqueId: uniqueId,
            Position: position,
            RotationDegrees: Vector3.Zero,
            RawScale1024: 1024,
            HeaderBoundsMin: new Vector3(-halfX, -halfY, 0f),
            HeaderBoundsMax: new Vector3(halfX, halfY, 2f),
            CollisionVertices: verts,
            CollisionIndices: indices);
    }

    private static string WriteMasteredTile(string directory, string mapName, Pm4MasteredTile tile, bool writeProvenance)
    {
        Directory.CreateDirectory(directory);
        string pm4Path = Path.Combine(directory, $"{mapName}_{tile.TileFileX:D2}_{tile.TileFileY:D2}.pm4");
        File.WriteAllBytes(pm4Path, Pm4BinaryWriter.WriteMastered(tile));

        if (writeProvenance)
        {
            string provPath = pm4Path + ".provenance.json";
            File.WriteAllText(provPath, JsonSerializer.Serialize(tile.Provenance, ProvenanceJsonOptions));
        }

        return pm4Path;
    }

    private static readonly object ConsoleLock = new();

    private static (int ExitCode, string StdOut, string StdErr) InvokeCapturingConsole(Func<int> action)
    {
        lock (ConsoleLock)
        {
            TextWriter prevOut = Console.Out;
            TextWriter prevErr = Console.Error;
            StringWriter outWriter = new();
            StringWriter errWriter = new();
            try
            {
                Console.SetOut(outWriter);
                Console.SetError(errWriter);
                int code = action();
                return (code, outWriter.ToString(), errWriter.ToString());
            }
            finally
            {
                Console.SetOut(prevOut);
                Console.SetError(prevErr);
            }
        }
    }

    private sealed class TempTestDir : IDisposable
    {
        public string RootPath { get; }

        public TempTestDir()
        {
            RootPath = Path.Combine(AppContext.BaseDirectory, "spec329_cli_tests", Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(RootPath);
        }

        public string SubDir(string relative)
        {
            string path = Path.Combine(RootPath, relative);
            Directory.CreateDirectory(path);
            return path;
        }

        public void Dispose()
        {
            if (Directory.Exists(RootPath))
                Directory.Delete(RootPath, recursive: true);
        }
    }
}
