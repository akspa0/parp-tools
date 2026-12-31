using System.Numerics;
using System.Text.Json;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using WowViewer.Core.IO.Maps;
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
