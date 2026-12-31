using System.Numerics;
using System.Text.Json;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;
using WowViewer.Core.PM4.Mastering;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Tool.MinimapLab.Tests;

public sealed class DevelopmentDeterministicRestoreTests
{
    private static readonly JsonSerializerOptions JsonOptions = new() { WriteIndented = true };

    [Fact]
    public void RestoreDevelopment_Rejects335ClientRootAndDonorMprrRoot_ByDefault()
    {
        using TempTestDir root = new();
        string origDir = root.SubDir("orig");
        string outDir = root.SubDir("out");
        string forbiddenClient = root.SubDir("client_3.3.5_wotlk");
        string forbiddenMprr = root.SubDir("donor_335_mprr");

        int exit1 = DevelopmentDeterministicRestoreCommand.Run(
        [
            "--original-dev-dir", origDir,
            "--client-root", forbiddenClient,
            "--out", outDir,
        ]);
        Assert.Equal(2, exit1);

        int exit2 = DevelopmentDeterministicRestoreCommand.Run(
        [
            "--original-dev-dir", origDir,
            "--donor-mprr-root", forbiddenMprr,
            "--out", outDir,
        ]);
        Assert.Equal(2, exit2);
    }

    [Fact]
    public void RestoreDevelopment_ComposesTiers1_3_4_5_Deterministically_WithMccvAndPm4Objects()
    {
        using TempTestDir root = new();
        string origDir = root.SubDir(Path.Combine("orig", "World", "Maps", "development"));
        string minimapDir = root.SubDir(Path.Combine("orig", "World", "Textures", "Minimap"));
        string outDir = root.SubDir("restored");
        string outNoWdlDir = root.SubDir("restored_nowdl");

        // Tier 1 authentic tile (5, 5) with texture + placement.
        byte[] tier1Bytes = BuildSyntheticLkAdtBytes("development", 5, 5, height: 15f, addTextureAndPlacement: true);
        File.WriteAllBytes(Path.Combine(origDir, "development_5_5.adt"), tier1Bytes);

        // Tier 3 PM4-only tile (5, 6) containing a cross-tile MSLK portal targeting absent ghost tile (6, 6).
        Pm4MasteredTile pm4Tile56 = BuildPm4WithGhostPortal(tileX: 5, tileY: 6, portalTargetX: 6, portalTargetY: 6, portalZ: 28f);
        File.WriteAllBytes(Path.Combine(origDir, "development_05_06.pm4"), Pm4BinaryWriter.WriteMastered(pm4Tile56));

        // Write WDL covering Tier 1 (5,5), Tier 3 (5,6), and Tier 5 (7,7).
        string wdlPath = Path.Combine(origDir, "development.wdl");
        WdlWriter.Write(wdlPath,
        [
            MakeWdlTile(5, 5, 15f),
            MakeWdlTile(5, 6, 22f),
            MakeWdlTile(7, 7, 35f),
        ]);

        // Write minimaps for Tier 3, Tier 4, and Tier 5 so MCCV painting executes on all non-textured outputs.
        WriteSolidMinimapPng(Path.Combine(minimapDir, "development_5_6.png"), new Rgba32(90, 140, 80, 255));
        WriteSolidMinimapPng(Path.Combine(minimapDir, "development_6_6.png"), new Rgba32(110, 120, 130, 255));
        WriteSolidMinimapPng(Path.Combine(minimapDir, "development_7_7.png"), new Rgba32(180, 160, 120, 255));

        // Decoded PM4 placements manifest targeting Tier 1 (must be ignored!) and Tier 3 (must be attached!).
        const float mapOrigin = 17066.6666667f;
        const float tileSize = 533.3333333f;
        float t3X = mapOrigin - (6.5f * tileSize);
        float t3Y = mapOrigin - (5.5f * tileSize);
        float t1X = mapOrigin - (5.5f * tileSize);
        float t1Y = mapOrigin - (5.5f * tileSize);
        Pm4MatchedPlacementManifest placements = new(
            TargetMap: "development",
            TotalEntries: 2,
            Entries:
            [
                new Pm4MatchedPlacementEntry(5, 5, "world/wmo/fake_overwrite.wmo", "WMO", t1X, t1Y, 15f, 0, 0, 0, 1f, t1X - 5, t1Y - 5, 15, t1X + 5, t1Y + 5, 25, 0.9f),
                new Pm4MatchedPlacementEntry(5, 6, "world/wmo/test/tier3_hall.wmo", "WMO", t3X, t3Y, 22f, 0, 0, 0, 1f, t3X - 8, t3Y - 8, 22, t3X + 8, t3Y + 8, 34, 0.85f),
            ]);
        string placementsPath = Path.Combine(root.RootPath, "pm4-placements.json");
        File.WriteAllText(placementsPath, JsonSerializer.Serialize(placements, JsonOptions));

        int exit = DevelopmentDeterministicRestoreCommand.Run(
        [
            "--original-dev-dir", origDir,
            "--minimap-dir", minimapDir,
            "--wdl", wdlPath,
            "--pm4-placements", placementsPath,
            "--out", outDir,
        ]);
        Assert.Equal(0, exit);

        string outMapsDir = Path.Combine(outDir, "World", "Maps", "development");
        Assert.True(File.Exists(Path.Combine(outMapsDir, "development.wdt")));
        Assert.True(File.Exists(Path.Combine(outMapsDir, "development.wdl")));
        Assert.True(File.Exists(Path.Combine(outMapsDir, "development_05_06.pm4")));

        using JsonDocument report = JsonDocument.Parse(File.ReadAllText(Path.Combine(outDir, "restore-development-report.json")));
        Assert.Equal(1, report.RootElement.GetProperty("tier1_authentic").GetInt32());
        Assert.Equal(1, report.RootElement.GetProperty("tier3_pm4_wdl_mprl").GetInt32());
        Assert.Equal(1, report.RootElement.GetProperty("tier4_ghost_portals").GetInt32());
        Assert.Equal(1, report.RootElement.GetProperty("tier5_wdl_only").GetInt32());
        Assert.Equal(3, report.RootElement.GetProperty("mccv_painted_tiles").GetInt32());

        // Tier 1 authentic tile must keep original texture & placement and reject fake_overwrite.wmo.
        LkAdtData outT1 = LkAdtReader.Read(File.ReadAllBytes(Path.Combine(outMapsDir, "development_5_5.adt")), null, null, 5, 5);
        Assert.Contains(outT1.TextureNames, t => t.Contains("authentic_grass", StringComparison.OrdinalIgnoreCase));
        Assert.DoesNotContain(outT1.WorldModelNames, w => w.Contains("fake_overwrite", StringComparison.OrdinalIgnoreCase));
        Assert.Contains(outT1.WorldModelNames, w => w.Contains("authentic_house", StringComparison.OrdinalIgnoreCase));

        // Tier 3 PM4-only tile has minimap MCCV (flag 0x40) and decoded PM4 WMO placement + MCRF ref.
        LkAdtData outT3 = LkAdtReader.Read(File.ReadAllBytes(Path.Combine(outMapsDir, "development_5_6.adt")), null, null, 5, 6);
        Assert.All(outT3.Chunks, c =>
        {
            Assert.True((c.Flags & 0x40) != 0);
            Assert.NotNull(c.MccvColors);
            Assert.Equal(580, c.MccvColors!.Length);
        });
        Assert.Contains(outT3.WorldModelNames, w => w.Contains("tier3_hall", StringComparison.OrdinalIgnoreCase));
        Assert.Contains(outT3.Chunks, c => c.WorldModelRefs.Count > 0);

        // Tier 4 ghost tile (6, 6) created from PM4 cross-tile portal with minimap MCCV.
        LkAdtData outT4 = LkAdtReader.Read(File.ReadAllBytes(Path.Combine(outMapsDir, "development_6_6.adt")), null, null, 6, 6);
        Assert.Equal(256, outT4.Chunks.Count);
        Assert.All(outT4.Chunks, c => Assert.True((c.Flags & 0x40) != 0 && c.MccvColors is { Length: 580 }));

        // Tier 5 WDL-only tile (7, 7) has exact WDL height + minimap MCCV.
        LkAdtData outT5 = LkAdtReader.Read(File.ReadAllBytes(Path.Combine(outMapsDir, "development_7_7.adt")), null, null, 7, 7);
        Assert.Equal(35f, outT5.Chunks[0].BaseHeight, 1);
        Assert.All(outT5.Chunks, c => Assert.True((c.Flags & 0x40) != 0 && c.MccvColors is { Length: 580 }));

        // Verify --skip-wdl-only omits Tier 5 cleanly.
        int exitNoWdl = DevelopmentDeterministicRestoreCommand.Run(
        [
            "--original-dev-dir", origDir,
            "--minimap-dir", minimapDir,
            "--wdl", wdlPath,
            "--out", outNoWdlDir,
            "--skip-wdl-only",
        ]);
        Assert.Equal(0, exitNoWdl);
        Assert.False(File.Exists(Path.Combine(outNoWdlDir, "World", "Maps", "development", "development_7_7.adt")));
        Assert.True(File.Exists(Path.Combine(outNoWdlDir, "World", "Maps", "development", "development_6_6.adt")));
    }

    [Fact]
    public void Pm4M2LibraryMatcher_RecoversScaledRotatedM2FromPm4Hull()
    {
        using TempTestDir root = new();

        // Build a single connected asymmetric L-shaped M2 walkable platform (>= 12 tris, shared vertices).
        List<Vector3> localVerts = [];
        List<(int A, int B, int C)> localTris = [];
        Dictionary<(int, int, int), int> vertCache = [];
        int GetOrAddVert(float x, float y, float z)
        {
            var key = ((int)MathF.Round(x * 100f), (int)MathF.Round(y * 100f), (int)MathF.Round(z * 100f));
            if (vertCache.TryGetValue(key, out int existing))
                return existing;
            int idx = localVerts.Count;
            localVerts.Add(new Vector3(x, y, z));
            vertCache[key] = idx;
            return idx;
        }
        void AddQuad(float x0, float y0, float x1, float y1, float z00, float z10, float z11, float z01)
        {
            int v0 = GetOrAddVert(x0, y0, z00);
            int v1 = GetOrAddVert(x1, y0, z10);
            int v2 = GetOrAddVert(x1, y1, z11);
            int v3 = GetOrAddVert(x0, y1, z01);
            localTris.Add((v0, v1, v2));
            localTris.Add((v0, v2, v3));
        }

        // Connected 4x2 sloped deck (16 tris) + connected wing (6 tris) = 22 connected tris.
        for (int ix = 0; ix < 4; ix++)
        {
            float x0 = ix * 2.5f, x1 = (ix + 1) * 2.5f;
            float z0 = ix * 0.35f, z1 = (ix + 1) * 0.35f;
            AddQuad(x0, 0f, x1, 2.5f, z0, z1, z1 + 0.1f, z0 + 0.1f);
            AddQuad(x0, 2.5f, x1, 5f, z0 + 0.1f, z1 + 0.1f, z1 + 0.45f, z0 + 0.45f);
        }
        // Wing extending from x=0..2.5, y=5..11 (shares edge at y=5).
        AddQuad(0f, 5f, 2.5f, 7f, 0.45f, 0.80f, 0.90f, 0.55f);
        AddQuad(0f, 7f, 2.5f, 9f, 0.55f, 0.90f, 1.35f, 0.95f);
        AddQuad(0f, 9f, 2.5f, 11f, 0.95f, 1.35f, 1.65f, 1.25f);

        const string modelPath = @"world\doodads\test\asymmetric_deck.m2";
        WmoGeometrySignature? assetSig = Pm4ModelLibraryIndex.ExtractWmoGeometrySignatureFromTriangles(
            clientRoot: string.Empty,
            clientTag: "test",
            modelPath: modelPath,
            vertices: localVerts,
            triangles: localTris,
            mopyFlags: null,
            assetKind: "M2",
            useOriginRelativeZ: true,
            zOrigin: 0f,
            filterWalkable: true);
        Assert.NotNull(assetSig);

        // Place using Titi's exact forward placement rule: scale1024 = 1280 (1.25f), yaw = 37 deg.
        const int targetScale1024 = 1280;
        float targetScale = Pm4TitiPlacementMath.ScaleOf(targetScale1024);
        const float targetYawDeg = 37f;
        const float mapOrigin = 17066.6666667f;
        const float tileSize = 533.3333333f;
        Vector3 targetAdtPos = new(mapOrigin - (5.5f * tileSize), mapOrigin - (5.5f * tileSize), 24f);
        float[] mat = Pm4TitiPlacementMath.BuildPlacementMatrix([0f, targetYawDeg, 0f], targetScale);
        Vector3 storedPos = Pm4TitiPlacementMath.BuildStoredPosition(targetAdtPos);

        List<Vector3> msvt = localVerts
            .Select(v => Pm4TitiPlacementMath.PlaceVertex(mat, v, storedPos, Pm4PlacementVertexOrder.M2Corner12))
            .ToList();
        List<uint> msvi = [];
        List<Pm4GenerationMsur> msur = [];
        foreach ((int a, int b, int c) in localTris)
        {
            uint first = (uint)msvi.Count;
            msvi.Add((uint)a);
            msvi.Add((uint)b);
            msvi.Add((uint)c);

            Vector3 va = msvt[a];
            Vector3 vb = msvt[b];
            Vector3 vc = msvt[c];
            Vector3 n = Vector3.Normalize(Vector3.Cross(vb - va, vc - va));
            if (n.Z < 0f) n = -n;
            float dist = -Vector3.Dot(n, va);
            msur.Add(new Pm4GenerationMsur(0x03, 3, 0, 0, n, dist, first, 0u, 0u));
        }

        Pm4MasteredTile tile = new(
            Version: Pm4MasteringVersion.Pm4Version,
            TileFileX: 5,
            TileFileY: 5,
            Mshd: new Pm4GenerationMshd(534, 1, 534, 0, 0, 0, 0, 0),
            Mprl: [],
            Mprr: [Pm4MprrNode16.Leaf(0, 0, Pm4MprrQuadtreeBuilder.TypeWalkable, Pm4MprrNode16.DryLiquidSentinel, 0, 0, 31, 31)],
            DestructibleBuildings: [],
            Mspv: [],
            Mspi: [],
            Mscn: [],
            Mslk: [],
            Msvt: msvt,
            Msvi: msvi,
            Msur: msur,
            Mdos: [],
            Mdsf: [],
            Provenance: []);

        string pm4Path = Path.Combine(root.RootPath, "development_05_05.pm4");
        File.WriteAllBytes(pm4Path, Pm4BinaryWriter.WriteMastered(tile));

        IReadOnlyList<Pm4HullCandidate> hulls = Pm4ModelMatcherCommand.ExtractPm4HullsFromFile(
            pm4Path, tileX: 5, tileY: 5, includeM2Hulls: true);
        Pm4HullCandidate m2Hull = Assert.Single(hulls, h => h.SurfaceClass == 0x03);

        List<Pm4MatchManifestRecord> matches = Pm4M2LibraryMatcher.MatchM2Hulls(
            [m2Hull], [assetSig!], minScore: 0.40f, topK: 3);
        Pm4MatchManifestRecord match = Assert.Single(matches);

        Assert.Equal(modelPath, match.ModelPath);
        Assert.Equal("M2", match.AssetKind);
        Assert.InRange(match.Scale, targetScale - 0.05f, targetScale + 0.05f);
        float posErr = Vector3.Distance(
            new Vector3(match.PositionX, match.PositionY, match.PositionZ),
            targetAdtPos);
        Assert.True(posErr < 0.5f, $"Expected position error < 0.5 yd, got {posErr:F3} yd (matched scale={match.Scale:F4}, yaw={match.RotationY:F2}).");
    }

    [Fact]
    public void RestoreDevelopment_SelfMatchesAuthenticDevelopmentTileAsTier2Donor()
    {
        using TempTestDir root = new();
        string origDir = root.SubDir(Path.Combine("orig", "World", "Maps", "development"));
        string minimapDir = root.SubDir(Path.Combine("orig", "World", "Textures", "Minimap"));
        string outDir = root.SubDir("restored_self");

        // Authentic Tier 1 tile (5, 5) with texture + WMO placement.
        byte[] tier1Bytes = BuildSyntheticLkAdtBytes("development", 5, 5, height: 18f, addTextureAndPlacement: true);
        File.WriteAllBytes(Path.Combine(origDir, "development_5_5.adt"), tier1Bytes);

        // Build matching PM4 MPRR footprints for authentic (5, 5) and missing PM4-only (6, 5).
        Pm4MprrNode16[] mprrNodes =
        [
            Pm4MprrNode16.Leaf(0, 0, Pm4MprrQuadtreeBuilder.TypeSteep, Pm4MprrNode16.DryLiquidSentinel, 0, 0, 127, 255),
            Pm4MprrNode16.Leaf(0, 0, Pm4MprrQuadtreeBuilder.TypeWalkable, Pm4MprrNode16.DryLiquidSentinel, 128, 0, 511, 511),
            Pm4MprrNode16.Leaf(0, 0, Pm4MprrQuadtreeBuilder.TypeWalkable, Pm4MprrNode16.DryLiquidSentinel, 0, 256, 127, 511),
        ];
        File.WriteAllBytes(Path.Combine(origDir, "development_05_05.pm4"), Pm4BinaryWriter.WriteMastered(BuildMprrOnlyTile(5, 5, mprrNodes)));
        File.WriteAllBytes(Path.Combine(origDir, "development_06_05.pm4"), Pm4BinaryWriter.WriteMastered(BuildMprrOnlyTile(6, 5, mprrNodes)));

        // Identical non-constant minimap gradient for (5, 5) and (6, 5) so Pearson RGB correlation = 1.0.
        WriteGradientMinimapPng(Path.Combine(minimapDir, "development_5_5.png"));
        WriteGradientMinimapPng(Path.Combine(minimapDir, "development_6_5.png"));

        // Run match-mprr-donors with --include-self-authored (no external donor roots!).
        string mprrOutDir = root.SubDir("mprr_self");
        int matchExit = MprrDonorMatchCommand.Run(
        [
            "--target-pm4-dir", origDir,
            "--include-self-authored",
            "--no-reflections",
            "--out", mprrOutDir,
        ]);
        Assert.Equal(0, matchExit);

        // Run restore-development with NO --client-root: Tier 2 must copy Tier 1 (5, 5) -> (6, 5).
        int restoreExit = DevelopmentDeterministicRestoreCommand.Run(
        [
            "--original-dev-dir", origDir,
            "--minimap-dir", minimapDir,
            "--mprr-matches", Path.Combine(mprrOutDir, "mprr-donor-matches.json"),
            "--out", outDir,
            "--skip-wdl-only",
        ]);
        Assert.Equal(0, restoreExit);

        using JsonDocument report = JsonDocument.Parse(File.ReadAllText(Path.Combine(outDir, "restore-development-report.json")));
        Assert.Equal(1, report.RootElement.GetProperty("tier1_authentic").GetInt32());
        Assert.Equal(1, report.RootElement.GetProperty("tier2_verified_donors").GetInt32());
        Assert.Equal(0, report.RootElement.GetProperty("tier3_pm4_wdl_mprl").GetInt32());

        LkAdtData restored65 = LkAdtReader.Read(
            File.ReadAllBytes(Path.Combine(outDir, "World", "Maps", "development", "development_6_5.adt")),
            null, null, 6, 5);
        Assert.Contains(restored65.TextureNames, t => t.Contains("authentic_grass", StringComparison.OrdinalIgnoreCase));
        Assert.Contains(restored65.WorldModelNames, w => w.Contains("authentic_house", StringComparison.OrdinalIgnoreCase));
        Assert.Single(restored65.WorldModelPlacements);

        // Verify WMO position was translated by (dty - ty)*TileSize, (dtx - tx)*TileSize = (0, -533.3333).
        const float mapOrigin = 17066.6666667f;
        const float tileSize = 533.3333333f;
        float expectedX = mapOrigin - (5.1f * tileSize);
        float expectedY = mapOrigin - (6.1f * tileSize);
        Assert.Equal(expectedX, restored65.WorldModelPlacements[0].Position.X, 1);
        Assert.Equal(expectedY, restored65.WorldModelPlacements[0].Position.Y, 1);
    }

    [Fact]
    public void CataclysmSplitToLkConverter_InMemoryBytesOverload_ProducesIdenticalAdt()
    {
        using TempTestDir root = new();
        byte[] adtBytes = BuildSyntheticLkAdtBytes("development", 5, 5, height: 12f, addTextureAndPlacement: true);
        string rootPath = Path.Combine(root.RootPath, "development_5_5.adt");
        File.WriteAllBytes(rootPath, adtBytes);

        LkAdtData fromFile = CataclysmSplitToLkConverter.Convert(new SplitFamilyPaths(rootPath, null, null, "5_5", 5, 5));
        LkAdtData fromBytes = CataclysmSplitToLkConverter.Convert(adtBytes, null, null, 5, 5, "development_5_5");

        Assert.Equal(fromFile.TileX, fromBytes.TileX);
        Assert.Equal(fromFile.TileY, fromBytes.TileY);
        Assert.Equal(fromFile.TextureNames, fromBytes.TextureNames);
        Assert.Equal(fromFile.WorldModelNames, fromBytes.WorldModelNames);
        Assert.Equal(fromFile.WorldModelPlacements.Count, fromBytes.WorldModelPlacements.Count);
        Assert.Equal(fromFile.Chunks.Count, fromBytes.Chunks.Count);
        Assert.Equal(fromFile.Chunks[0].BaseHeight, fromBytes.Chunks[0].BaseHeight);
    }

    [Fact]
    public void Pm4Pd4LibraryBuilder_BakesStage1Pd4_SavesAndReloadsAndMatchesPm4Hull()
    {
        using TempTestDir root = new();
        string pd4Dir = root.SubDir("pd4_lib");

        // Build an asymmetric L-shaped WMO floor at z=0 (4x4 cell grid) plus a low ceiling slab at z=1.2
        // (< 2.0 yd clearance) over one quadrant so Stage-1 mastering exercises the clearance cut.
        List<Vector3> verts = [];
        List<ushort> indices = [];
        List<byte> faceFlags = [];
        List<byte> faceMats = [];
        void AddQuad(float x0, float y0, float x1, float y1, float z, bool faceUp)
        {
            ushort b = (ushort)verts.Count;
            verts.Add(new Vector3(x0, y0, z));
            verts.Add(new Vector3(x1, y0, z));
            verts.Add(new Vector3(x1, y1, z));
            verts.Add(new Vector3(x0, y1, z));
            if (faceUp)
            {
                indices.Add(b); indices.Add((ushort)(b + 1)); indices.Add((ushort)(b + 2));
                indices.Add(b); indices.Add((ushort)(b + 2)); indices.Add((ushort)(b + 3));
            }
            else
            {
                indices.Add(b); indices.Add((ushort)(b + 2)); indices.Add((ushort)(b + 1));
                indices.Add(b); indices.Add((ushort)(b + 3)); indices.Add((ushort)(b + 2));
            }
            faceFlags.Add(0x20); faceFlags.Add(0x20);
            faceMats.Add(0); faceMats.Add(0);
        }

        // Open L-shaped floor (12x8 + 4x12 wing)
        AddQuad(0f, 0f, 12f, 8f, 0f, faceUp: true);
        AddQuad(0f, 8f, 4f, 16f, 0f, faceUp: true);
        // Second elevated deck at z=4.0 for asymmetric 3D profile
        AddQuad(8f, 0f, 14f, 5f, 4f, faceUp: true);
        // Low ceiling at z=1.2 (< 2.0 yd room height) over x=4..8, y=4..8
        AddQuad(4f, 4f, 8f, 8f, 1.2f, faceUp: false);

        Pm4WmoGroupInput group = new(
            GroupIndex: 0,
            Flags: 0x08u,
            BoundsMin: new Vector3(0f, 0f, 0f),
            BoundsMax: new Vector3(14f, 16f, 4f),
            Vertices: verts.ToArray(),
            Indices: indices.ToArray(),
            FaceFlags: faceFlags.ToArray(),
            FaceMaterials: faceMats.ToArray(),
            Liquid: null);

        Pm4WmoPlacementInput wmo = new(
            ModelPath: @"world\wmo\test\pd4_hall.wmo",
            UniqueId: 100u,
            Position: Vector3.Zero,
            RotationDegrees: Vector3.Zero,
            Scale: 1f,
            BoundsMin: group.BoundsMin,
            BoundsMax: group.BoundsMax,
            Groups: [group]);

        Pm4MasteringOptions stage1Opts = new(MprrOnly: false, GeneratePd4: true, IncludeM2Hulls: false);
        Pm4Stage1WmoResult stage1 = Pm4NavmeshMasterBuilder.BuildStage1Wmo(wmo, stage1Opts);
        Assert.NotNull(stage1.Pd4Model);
        Assert.NotEmpty(stage1.Msur);

        // Save .pd4 and manifest, then reload via LoadFromPd4Directory (exercises WritePd4Msvt Y/X axis swap).
        string relPd4 = @"world\wmo\test\pd4_hall.pd4";
        string pd4Path = Path.Combine(pd4Dir, relPd4.Replace('\\', Path.DirectorySeparatorChar));
        Directory.CreateDirectory(Path.GetDirectoryName(pd4Path)!);
        File.WriteAllBytes(pd4Path, Pm4BinaryWriter.WritePd4(stage1.Pd4Model!));
        File.WriteAllText(
            Path.Combine(pd4Dir, Pm4Pd4LibraryBuilder.ManifestFileName),
            JsonSerializer.Serialize(new Pd4LibraryManifest(
                Pm4Pd4LibraryBuilder.ManifestVersion,
                DateTimeOffset.UtcNow.ToString("O"),
                [new Pd4ManifestEntry(wmo.ModelPath, relPd4, "test", root.RootPath, stage1.Msur.Count, stage1.LocalMsvt.Count)]), JsonOptions));

        List<WmoGeometrySignature> loadedSigs = Pm4Pd4LibraryBuilder.LoadFromPd4Directory(pd4Dir, TextWriter.Null, TextWriter.Null);
        WmoGeometrySignature loadedSig = Assert.Single(loadedSigs);
        WmoGeometrySignature? directSig = Pm4Pd4LibraryBuilder.ExtractSignatureFromStage1(root.RootPath, "test", wmo.ModelPath, stage1);
        Assert.NotNull(directSig);
        Assert.Equal(directSig!.SpanX, loadedSig.SpanX, 3);
        Assert.Equal(directSig.SpanY, loadedSig.SpanY, 3);
        Assert.Equal(directSig.SpanZ, loadedSig.SpanZ, 3);

        // Confirm the Stage-1 signature matches cleanly in-memory as a PM4 WMO hull (self-consistency of local axes).
        Pm4HullMatchResult match = Pm4ModelMatcherCommand.MatchInMemory(
            loadedSig, loadedSigs, tileX: 5, tileY: 5, ck24: 1u, minScore: 0.85f, topK: 3);
        Assert.NotNull(match.Best);
        Assert.Equal(wmo.ModelPath, match.Best!.Asset.ModelPath);
        Assert.True(match.Best.Score > 0.90f, $"Expected PD4 round-trip score > 0.90, got {match.Best.Score:F3}");
    }

    [Fact]
    public void DonorZAligner_NoWdlDonorAnchoredByWlGuideAndNeighbor_EliminatesCliffPedestalAndKeepsObjectsGrounded()
    {
        // Build a Northrend-like donor tile sitting at +320..+520 yd (200 yd relief) with sloped height along Y
        // plus MDDF and MODF placed flush on the donor terrain.
        const float mapOrigin = 17066.6666667f;
        const float tileSize = 533.3333333f;
        const int tx = 10, ty = 10;
        float[,] donor257 = new float[257, 257];
        for (int y = 0; y < 257; y++)
        {
            float t = y / 256f;
            float z = 320f + (200f * t);
            for (int x = 0; x < 257; x++)
                donor257[y, x] = z;
        }

        LkAdtData donorAdt = BuildAdtWithSlopeAndObjects(tx, ty, donor257, out float mddfGroundZ, out float modfGroundZ, out float origModfHeight);

        // WDL-less target has a WL* water surface at Z=10 covering the low edge (y in [0..64])
        // and an anchored west neighbor sloping from Z=10..60 yd (50 yd relief).
        GuidedTerrainFusionService.WlGuideData wl = BuildSyntheticWlGuide(coverTopRows: 32, surfaceZ: 10f);
        float[,] west257 = new float[257, 257];
        for (int y = 0; y < 257; y++)
            for (int x = 0; x < 257; x++)
                west257[y, x] = 10f + (50f * (y / 256f));

        Dictionary<(int X, int Y), float[,]> neighbors = new() { [(tx - 1, ty)] = west257 };
        List<DonorZAnchorSample> samples = DevelopmentDonorZAligner.CollectAnchorSamples(
            tx, ty, donor257, donorAdt, wdlTile: null, wlGuide: wl,
            mprlWorld: null, mprrGrid: null, neighbors, out string source);

        Assert.Contains("WL", source);
        Assert.Contains("Neighbor", source);

        (float zScale, float deltaZ, string finalSource) = DevelopmentDonorZAligner.SolveAffineZ(
            samples, donor257, hasTargetWdl: false,
            maxReliefNoWdl: DevelopmentDonorZAligner.DefaultMaxReliefNoWdlYards,
            primarySource: source);

        Assert.True(zScale < 0.6f, $"Expected vertical relief scaled down (< 0.6), got {zScale:F3} ({finalSource}).");

        DonorZAlignmentResult result = DevelopmentDonorZAligner.ApplyZAlignment(
            donorAdt, donor257, tx, ty, zScale, deltaZ, finalSource, samples.Count);

        // Water-bed region should sit near ~7 yd (WL* 10 yd - shallow bed depth), NOT floating at +320 yd.
        float alignedWaterBedZ = result.AlignedHeight257[16, 128];
        Assert.InRange(alignedWaterBedZ, 2f, 13f);

        // Verify MDDF & MODF stayed flush on aligned terrain and MODF vertical box height is preserved.
        float newMddfGround = result.AlignedHeight257[128, 128];
        float newModfGround = result.AlignedHeight257[192, 128];
        Assert.True(MathF.Abs(result.AlignedAdt.ModelPlacements[0].Position.Z - newMddfGround) < 0.5f,
            $"MDDF drifted from aligned terrain: objZ={result.AlignedAdt.ModelPlacements[0].Position.Z:F2}, ground={newMddfGround:F2} (orig={mddfGroundZ:F2})");
        Assert.True(MathF.Abs(result.AlignedAdt.WorldModelPlacements[0].Position.Z - newModfGround) < 0.5f,
            $"MODF drifted from aligned terrain: objZ={result.AlignedAdt.WorldModelPlacements[0].Position.Z:F2}, ground={newModfGround:F2} (orig={modfGroundZ:F2})");
        float newModfHeight = result.AlignedAdt.WorldModelPlacements[0].BoundsMax.Z - result.AlignedAdt.WorldModelPlacements[0].BoundsMin.Z;
        Assert.Equal(origModfHeight, newModfHeight, 3);
        _ = mapOrigin;
        _ = tileSize;
    }

    [Fact]
    public void DonorZAligner_MultiPassPropagation_AlignsAdjacentWdlLessDonorTileFromWlAnchoredNeighbor()
    {
        float[,] raw350 = new float[257, 257];
        for (int y = 0; y < 257; y++)
            for (int x = 0; x < 257; x++)
                raw350[y, x] = 350f;

        LkAdtData adt10 = BuildAdtWithSlopeAndObjects(10, 10, raw350, out _, out _, out _);
        LkAdtData adt11 = BuildAdtWithSlopeAndObjects(11, 10, raw350, out _, out _, out _);
        GuidedTerrainFusionService.WlGuideData wl = BuildSyntheticWlGuide(coverTopRows: 64, surfaceZ: 12f);

        // Step 1: Tile (10, 10) anchors directly against WL* water plane at Z=12 yd.
        Dictionary<(int X, int Y), float[,]> anchored = [];
        List<DonorZAnchorSample> s10 = DevelopmentDonorZAligner.CollectAnchorSamples(
            10, 10, raw350, adt10, null, wl, null, null, anchored, out string src10);
        Assert.Contains("WL", src10);
        (float zScale10, float dz10, string finalSrc10) = DevelopmentDonorZAligner.SolveAffineZ(
            s10, raw350, hasTargetWdl: false, DevelopmentDonorZAligner.DefaultMaxReliefNoWdlYards, src10);
        DonorZAlignmentResult r10 = DevelopmentDonorZAligner.ApplyZAlignment(adt10, raw350, 10, 10, zScale10, dz10, finalSrc10, s10.Count);
        anchored[(10, 10)] = r10.AlignedHeight257;

        // Step 2: Adjacent tile (11, 10) has NO WL* of its own — propagates from (10, 10)'s east border.
        List<DonorZAnchorSample> s11 = DevelopmentDonorZAligner.CollectAnchorSamples(
            11, 10, raw350, adt11, null, null, null, null, anchored, out string src11);
        Assert.Contains("Neighbor", src11);
        (float zScale11, float dz11, string finalSrc11) = DevelopmentDonorZAligner.SolveAffineZ(
            s11, raw350, hasTargetWdl: false, DevelopmentDonorZAligner.DefaultMaxReliefNoWdlYards, src11);
        DonorZAlignmentResult r11 = DevelopmentDonorZAligner.ApplyZAlignment(adt11, raw350, 11, 10, zScale11, dz11, finalSrc11, s11.Count);

        float borderErr = MathF.Abs(r10.AlignedHeight257[128, 256] - r11.AlignedHeight257[128, 0]);
        Assert.True(borderErr < 1.0f, $"Expected propagated border error < 1.0 yd, got {borderErr:F3} yd.");
        Assert.InRange(r11.AlignedHeight257[128, 128], 5f, 16f);
    }

    private static GuidedTerrainFusionService.WlGuideData BuildSyntheticWlGuide(int coverTopRows, float surfaceZ)
    {
        bool[,] covered = new bool[129, 129];
        float[,] surf = new float[129, 129];
        int count = 0;
        for (int r = 0; r < coverTopRows; r++)
        {
            for (int c = 0; c < 129; c++)
            {
                covered[r, c] = true;
                surf[r, c] = surfaceZ;
                count++;
            }
        }
        GuidedWaterwayPriorService.ComputeSignedShoreDistanceAndNearestSurface129(
            covered, surf, surfaceZ, out float[,] signedDist, out float[,] nearestSurf);
        return new GuidedTerrainFusionService.WlGuideData(
            surf, covered, signedDist, nearestSurf, surfaceZ, count, count / (129f * 129f), 64f, coverTopRows * 0.5f);
    }

    private static LkAdtData BuildAdtWithSlopeAndObjects(
        int tileX,
        int tileY,
        float[,] field257,
        out float mddfGroundZ,
        out float modfGroundZ,
        out float modfHeight)
    {
        const float mapOrigin = 17066.6666667f;
        const float tileSize = 533.3333333f;
        const float chunkSize = 33.3333333f;
        mddfGroundZ = field257[128, 128];
        modfGroundZ = field257[192, 128];
        modfHeight = 18f;

        List<LkMcnkData> chunks = new(256);
        for (int cy = 0; cy < 16; cy++)
        {
            for (int cx = 0; cx < 16; cx++)
            {
                float[] abs = new float[145];
                for (int i = 0; i < 145; i++)
                {
                    TerrainVertexLattice.ResolveDenseCoordinates(cx, cy, i, out int sx, out int sy);
                    abs[i] = field257[sy, sx];
                }
                float baseH = abs[0];
                float[] rel = new float[145];
                for (int i = 0; i < 145; i++)
                    rel[i] = abs[i] - baseH;
                chunks.Add(new LkMcnkData
                {
                    IndexX = cx,
                    IndexY = cy,
                    BaseHeight = baseH,
                    Heights = rel,
                    Normals = new byte[448],
                    PosX = mapOrigin - (tileY * tileSize) - (cy * chunkSize),
                    PosY = mapOrigin - (tileX * tileSize) - (cx * chunkSize),
                    PosZ = baseH,
                });
            }
        }

        Vector3 mddfPos = new(mapOrigin - ((tileY + 0.5f) * tileSize), mapOrigin - ((tileX + 0.5f) * tileSize), mddfGroundZ);
        Vector3 modfPos = new(mapOrigin - ((tileY + 0.75f) * tileSize), mapOrigin - ((tileX + 0.5f) * tileSize), modfGroundZ);
        return new LkAdtData
        {
            MapName = "development",
            TileX = tileX,
            TileY = tileY,
            ModelNames = [@"world\doodads\test\prop.m2"],
            WorldModelNames = [@"world\wmo\test\hall.wmo"],
            ModelPlacements = [new LkMddfEntry(0, 1, mddfPos, Vector3.Zero, 1f)],
            WorldModelPlacements = [new LkModfEntry(0, 2, modfPos, Vector3.Zero, modfPos - new Vector3(5, 5, 0), modfPos + new Vector3(5, 5, modfHeight), 0, 0, 0, 1f)],
            Chunks = chunks,
        };
    }

    private static Pm4MasteredTile BuildMprrOnlyTile(int tileX, int tileY, Pm4MprrNode16[] mprrNodes)
    {
        return new Pm4MasteredTile(
            Version: Pm4MasteringVersion.Pm4Version,
            TileFileX: tileX,
            TileFileY: tileY,
            Mshd: new Pm4GenerationMshd(534, 1, 534, 0, 0, 0, 0, 0),
            Mprl: [],
            Mprr: mprrNodes,
            DestructibleBuildings: [],
            Mspv: [],
            Mspi: [],
            Mscn: [],
            Mslk: [],
            Msvt: [],
            Msvi: [],
            Msur: [],
            Mdos: [],
            Mdsf: [],
            Provenance: []);
    }

    private static void WriteGradientMinimapPng(string path)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        using Image<Rgba32> img = new(256, 256);
        for (int y = 0; y < 256; y++)
        {
            for (int x = 0; x < 256; x++)
                img[x, y] = new Rgba32((byte)x, (byte)y, (byte)((x + y) / 2), 255);
        }
        img.SaveAsPng(path);
    }

    private static Pm4MasteredTile BuildPm4WithGhostPortal(
        int tileX,
        int tileY,
        int portalTargetX,
        int portalTargetY,
        float portalZ)
    {
        const float mapOrigin = 17066.6666667f;
        const float tileSize = 533.3333333f;
        float worldX = mapOrigin - ((tileY + 0.9f) * tileSize);
        float worldY = mapOrigin - ((tileX + 0.9f) * tileSize);
        Vector3 storedPt0 = new(mapOrigin - worldX, mapOrigin - worldY, portalZ);
        Vector3 storedPt1 = new(mapOrigin - (worldX - 4f), mapOrigin - (worldY - 4f), portalZ);

        uint ghostLinkId = 0xFFFF0000u | ((uint)portalTargetY << 8) | (uint)portalTargetX;
        return new Pm4MasteredTile(
            Version: Pm4MasteringVersion.Pm4Version,
            TileFileX: tileX,
            TileFileY: tileY,
            Mshd: new Pm4GenerationMshd(534, 1, 534, 0, 0, 0, 0, 0),
            Mprl: [],
            Mprr: [Pm4MprrNode16.Leaf(0, 0, Pm4MprrQuadtreeBuilder.TypeWalkable, Pm4MprrNode16.DryLiquidSentinel, 0, 0, 31, 31)],
            DestructibleBuildings: [],
            Mspv: [storedPt0, storedPt1],
            Mspi: [0u, 1u],
            Mscn: [],
            Mslk: [new Pm4GenerationMslk(1, 0, 0, 1u, 0, 2, ghostLinkId, 0, 0x8000)],
            Msvt: [],
            Msvi: [],
            Msur: [],
            Mdos: [],
            Mdsf: [],
            Provenance: []);
    }

    private static WdlHeightTile MakeWdlTile(int tileX, int tileY, float height)
    {
        short[] outer = new short[17 * 17];
        short[] inner = new short[16 * 16];
        Array.Fill(outer, (short)MathF.Round(height));
        Array.Fill(inner, (short)MathF.Round(height));
        return new WdlHeightTile(tileX, tileY, outer, inner);
    }

    private static void WriteSolidMinimapPng(string path, Rgba32 color)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        using Image<Rgba32> img = new(256, 256, color);
        img.SaveAsPng(path);
    }

    private static byte[] BuildSyntheticLkAdtBytes(string mapName, int tileX, int tileY, float height, bool addTextureAndPlacement)
    {
        const float mapOrigin = 17066.6666667f;
        const float tileSize = 533.3333333f;
        const float chunkSize = 33.3333333f;
        List<LkMcnkData> chunks = new(256);
        for (int cy = 0; cy < 16; cy++)
        {
            for (int cx = 0; cx < 16; cx++)
            {
                chunks.Add(new LkMcnkData
                {
                    IndexX = cx,
                    IndexY = cy,
                    Flags = 0,
                    AreaId = 0,
                    NLayers = addTextureAndPlacement ? 1 : 0,
                    HoleMask = 0,
                    BaseHeight = height,
                    Heights = new float[145],
                    Normals = new byte[448],
                    Layers = addTextureAndPlacement ? [new LkMclyEntry(0u, 0u, 0u, 0u)] : [],
                    WorldModelRefs = addTextureAndPlacement && cx == 0 && cy == 0 ? [0] : [],
                    PosX = mapOrigin - (tileY * tileSize) - (cy * chunkSize),
                    PosY = mapOrigin - (tileX * tileSize) - (cx * chunkSize),
                    PosZ = height,
                });
            }
        }

        Vector3 wmoPos = new(mapOrigin - ((tileY + 0.1f) * tileSize), mapOrigin - ((tileX + 0.1f) * tileSize), height);
        LkAdtData adt = new()
        {
            MapName = mapName,
            TileX = tileX,
            TileY = tileY,
            TextureNames = addTextureAndPlacement ? ["tileset\\generic\\authentic_grass.blp"] : [],
            WorldModelNames = addTextureAndPlacement ? ["world\\wmo\\authentic_house.wmo"] : [],
            WorldModelPlacements = addTextureAndPlacement
                ? [new LkModfEntry(0, 777, wmoPos, Vector3.Zero, wmoPos - new Vector3(5), wmoPos + new Vector3(5), 0, 0, 0, 1f)]
                : [],
            Chunks = chunks,
        };
        return LkAdtWriter.Build(adt, MapConversionTargetFormat.LkAdtV18);
    }

    private sealed class TempTestDir : IDisposable
    {
        public string RootPath { get; }

        public TempTestDir()
        {
            RootPath = Path.Combine(AppContext.BaseDirectory, "restore_dev_tests", Guid.NewGuid().ToString("N"));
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
