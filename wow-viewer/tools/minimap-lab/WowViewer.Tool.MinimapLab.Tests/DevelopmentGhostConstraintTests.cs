using System.Numerics;
using System.Security.Cryptography;
using System.Text.Json;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;
using WowViewer.Core.PM4.Mastering;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Recovery;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Tool.MinimapLab.Tests;

/// <summary>
/// Focused tests for wiring the landed PM4 ghost-inference manifest into restore-development:
/// border/portal hard anchors, MPRL interior blends, liquid water table, shared model geometry,
/// Tier 1 byte preservation and two-run determinism.
/// </summary>
public sealed class DevelopmentGhostConstraintTests
{
    private const float MapOrigin = 17066.6666667f;
    private const float TileSize = 533.3333333f;
    private const float ChunkSize = TileSize / 16f;
    private const string SharedWmoPath = @"world\wmo\shared\hall.wmo";
    private const int SharedWmoUniqueId = 777;

    [Fact]
    public void RestoreDevelopment_AppliesGhostInferenceConstraints_PreservesTier1_AndIsDeterministic()
    {
        using TempTestDir root = new();
        string origDir = root.SubDir(Path.Combine("orig", "World", "Maps", "development"));
        string minimapDir = root.SubDir(Path.Combine("orig", "World", "Textures", "Minimap"));
        string outBaseline = root.SubDir("baseline");
        string outGhost = root.SubDir("ghost");
        string outGhostRepeat = root.SubDir("ghost_repeat");

        // Real Tier 1 tile (5,5) with a shared WMO placement.
        byte[] tier1Bytes = BuildRealTier1AdtBytes(5, 5, height: 15f);
        File.WriteAllBytes(Path.Combine(origDir, "development_5_5.adt"), tier1Bytes);

        // Ghost tile (5,6): PM4 present, no root ADT; WDL gives a 22 yd baseline height.
        File.WriteAllBytes(Path.Combine(origDir, "development_05_06.pm4"), BuildMinimalPm4Bytes(5, 6));
        string wdlPath = Path.Combine(origDir, "development.wdl");
        WdlWriter.Write(wdlPath, [MakeWdlTile(5, 5, 15f), MakeWdlTile(5, 6, 22f)]);
        WriteSolidMinimapPng(Path.Combine(minimapDir, "development_5_6.png"), new Rgba32(90, 140, 80, 255));

        string manifestPath = Path.Combine(root.RootPath, "ghost-inference.json");
        File.WriteAllText(manifestPath, JsonSerializer.Serialize(BuildManifest()));

        string[] commonArgs =
        [
            "--original-dev-dir", origDir,
            "--minimap-dir", minimapDir,
            "--wdl", wdlPath,
            "--tiles", "5_5,5_6",
        ];

        Assert.Equal(0, DevelopmentDeterministicRestoreCommand.Run([.. commonArgs, "--out", outBaseline]));
        Assert.Equal(0, DevelopmentDeterministicRestoreCommand.Run([.. commonArgs, "--ghost-inference", manifestPath, "--out", outGhost]));
        Assert.Equal(0, DevelopmentDeterministicRestoreCommand.Run([.. commonArgs, "--ghost-inference", manifestPath, "--out", outGhostRepeat]));

        string baselineT1 = Path.Combine(outBaseline, "World", "Maps", "development", "development_5_5.adt");
        string ghostT1 = Path.Combine(outGhost, "World", "Maps", "development", "development_5_5.adt");
        Assert.True(
            string.Equals(
                Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(baselineT1))),
                Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(ghostT1))),
                StringComparison.Ordinal),
            "Tier 1 authentic ADT must be byte-identical with and without --ghost-inference.");

        LkAdtData t1 = LkAdtReader.Read(File.ReadAllBytes(ghostT1), null, null, 5, 5);
        Assert.Contains(t1.TextureNames, t => t.Contains("authentic_grass", StringComparison.OrdinalIgnoreCase));
        Assert.Single(t1.WorldModelPlacements);
        Assert.Equal(SharedWmoUniqueId, t1.WorldModelPlacements[0].UniqueId);

        string reportText = File.ReadAllText(Path.Combine(outGhost, "restore-development-report.json"));
        using JsonDocument report = JsonDocument.Parse(reportText);
        JsonElement applied = report.RootElement.GetProperty("ghost_constraints_applied");
        Assert.Equal(1, applied.GetProperty("border_surface_z").GetInt32());
        Assert.Equal(1, applied.GetProperty("cross_tile_portal").GetInt32());
        Assert.Equal(1, applied.GetProperty("mprl_anchor").GetInt32());
        Assert.Equal(1, applied.GetProperty("liquid_water_table").GetInt32());
        Assert.Equal(1, applied.GetProperty("shared_model_geometry").GetInt32());
        Assert.True(applied.GetProperty("border_vertices_pinned").GetInt32() >= 2);
        Assert.Equal(1, applied.GetProperty("mprl_anchors_applied").GetInt32());
        Assert.Equal(256, applied.GetProperty("liquid_chunks_set").GetInt32());
        Assert.Equal(1, applied.GetProperty("shared_models_added").GetInt32());
        Assert.Equal(1, report.RootElement.GetProperty("ghost_tiles_affected").GetInt32());

        string ghostAdtPath = Path.Combine(outGhost, "World", "Maps", "development", "development_5_6.adt");
        LkAdtData ghostAdt = LkAdtReader.Read(File.ReadAllBytes(ghostAdtPath), null, null, 5, 6);
        float[,] field = GuidedTerrainFusionService.AssembleDenseAdtHeight257(ghostAdt);

        // border_surface_z at dense (0,64) and cross_tile_portal ReferenceZ at dense (0,192).
        Assert.InRange(field[64, 0], 14.75f, 15.25f);
        Assert.InRange(field[192, 0], 14.75f, 15.25f);

        // MPRL interior anchor at dense (2,128) blended to contact Z=24 with high confidence.
        Assert.InRange(field[128, 2], 23.5f, 24.5f);
        Assert.InRange(field[128, 2] - field[128, 0], -10f, 10f); // no spike

        // Liquid water table from ghost MPRR leaf.
        Assert.InRange(ghostAdt.Chunks[0].LiquidData!.Layers[0].MinHeight, 19.99f, 20.01f);
        Assert.All(ghostAdt.Chunks, c =>
        {
            Assert.True((c.Flags & 0x04) != 0);
            Assert.InRange(c.LiquidData!.Layers[0].MinHeight, 19.99f, 20.01f);
        });

        // Shared WMO placement copied from real tile with a fresh unique id, no mirroring.
        Assert.Contains(ghostAdt.WorldModelNames, n => string.Equals(n, SharedWmoPath, StringComparison.OrdinalIgnoreCase));
        LkModfEntry copied = Assert.Single(ghostAdt.WorldModelPlacements);
        Assert.True(copied.UniqueId > SharedWmoUniqueId);
        Assert.InRange(copied.Position.Z, 21.99f, 22.01f);
        Assert.Equal(t1.WorldModelPlacements[0].Rotation, copied.Rotation);
        Assert.InRange(t1.WorldModelPlacements[0].Scale - copied.Scale, -0.0001f, 0.0001f);

        // Two-run byte equality for every written ADT and the report's constraint counts.
        string repeatMaps = Path.Combine(outGhostRepeat, "World", "Maps", "development");
        foreach (string file in Directory.EnumerateFiles(Path.Combine(outGhost, "World", "Maps", "development"), "*.adt"))
        {
            string repeatFile = Path.Combine(repeatMaps, Path.GetFileName(file));
            Assert.True(File.Exists(repeatFile));
            Assert.True(
                string.Equals(
                    Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(file))),
                    Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(repeatFile))),
                    StringComparison.Ordinal),
                $"Non-deterministic ADT: {Path.GetFileName(file)}");
        }
        using JsonDocument repeatReport = JsonDocument.Parse(File.ReadAllText(Path.Combine(outGhostRepeat, "restore-development-report.json")));
        Assert.Equal(
            applied.GetRawText(),
            repeatReport.RootElement.GetProperty("ghost_constraints_applied").GetRawText());
    }

    [Fact]
    public void GhostConstraintApplier_AppliesLiquidWaterTableWithoutWlGuide()
    {
        LkAdtData adt = BuildBlankAdt(5, 6, 22f);
        GhostTileConstraints constraints = new(5, 6,
            [
                new Pm4RecoveredConstraint(
                    ConstraintKinds.LiquidWaterTable, "high", "5_6", "5_5", null, null,
                    20f, 20f, null, null, "mprr_block=0;quarter_yards=80;cell_bounds=(0,0)-(511,511)"),
            ],
            new Dictionary<int, IReadOnlyList<Pm4GhostPortalVertex>>(),
            []);
        GhostInferenceData inference = new([], [(5, 5)]);

        (LkAdtData result, GhostTileAppliedCounts counts) = DevelopmentGhostConstraintApplier.Apply(
            adt, constraints, inference,
            new Dictionary<(int X, int Y), string>(),
            new Dictionary<(int X, int Y), GuidedTerrainFusionService.WlGuideData>(),
            new Dictionary<(int X, int Y), List<(Vector3 Min, Vector3 Max)>>(),
            new Dictionary<(int X, int Y), TileObjectPlacements>());

        Assert.Equal(1, counts.LiquidWaterTable);
        Assert.Equal(256, counts.LiquidChunksSet);
        Assert.All(result.Chunks, c => Assert.InRange(c.LiquidData!.Layers[0].MinHeight, 19.99f, 20.01f));
    }

    [Fact]
    public void GhostConstraintApplier_SkipsLiquidWhereStrongerWlGuideExists()
    {
        using TempTestDir root = new();
        LkAdtData adt = BuildBlankAdt(5, 6, 22f);
        GhostTileConstraints constraints = new(5, 6,
            [
                new Pm4RecoveredConstraint(
                    ConstraintKinds.LiquidWaterTable, "high", "5_6", "5_5", null, null,
                    20f, 20f, null, null, "mprr_block=0;quarter_yards=80;cell_bounds=(0,0)-(511,511)"),
            ],
            new Dictionary<int, IReadOnlyList<Pm4GhostPortalVertex>>(),
            []);
        GhostInferenceData inference = new([], [(5, 5)]);

        bool[,] covered = new bool[129, 129];
        float[,] surface = new float[129, 129];
        for (int y = 0; y < 129; y++)
            for (int x = 0; x < 129; x++)
            {
                covered[y, x] = true;
                surface[y, x] = 30f;
            }
        GuidedTerrainFusionService.WlGuideData wl = new(
            surface, covered, new float[129, 129], surface, 30f, 129 * 129, 1f, 64f, 64f);

        (LkAdtData result, GhostTileAppliedCounts counts) = DevelopmentGhostConstraintApplier.Apply(
            adt, constraints, inference,
            new Dictionary<(int X, int Y), string>(),
            new Dictionary<(int X, int Y), GuidedTerrainFusionService.WlGuideData> { [(5, 6)] = wl },
            new Dictionary<(int X, int Y), List<(Vector3 Min, Vector3 Max)>>(),
            new Dictionary<(int X, int Y), TileObjectPlacements>());

        Assert.Equal(0, counts.LiquidWaterTable);
        Assert.Equal(0, counts.LiquidChunksSet);
        Assert.All(result.Chunks, c => Assert.Null(c.LiquidData));
    }

    // ================================================================ fixture construction

    private static Pm4GhostInferenceManifest BuildManifest()
    {
        float uLo = 6 * TileSize;      // ghost (5,6) u_low border, shared with real (5,5)
        float vLo = 5 * TileSize;      // ghost (5,6) v band
        float alongBorder = vLo + (TileSize * 0.25f);   // dense y = 64
        float alongPortal = vLo + (TileSize * 0.75f);   // dense y = 192
        float alongMprl = vLo + (TileSize * 0.50f);     // dense y = 128

        Pm4RecoveredConstraint[] constraints =
        [
            new Pm4RecoveredConstraint(
                ConstraintKinds.BorderSurfaceZ, "high", "5_6", null, 0, null,
                15f, null, null, null,
                $"side=u_low;border={uLo:F4};along={alongBorder:F4};corner_distance=0.0000;normal_z=-1.000000"),
            new Pm4RecoveredConstraint(
                ConstraintKinds.CrossTilePortal, "high", "5_6", "5_5", 0, 0,
                15f, 15f, null, null,
                "target_tile_id=0xFFFF0505;target_ref=0;target_is_real=true;type_flags=0x02;portal_z_min=14.8000;portal_z_max=15.2000"),
            new Pm4RecoveredConstraint(
                ConstraintKinds.MprlAnchor, "high", "5_6", "5_5", 0, null,
                24f, 15f, null, null,
                "side=u_low;border_distance=4.0000;neighbour=5_5"),
            new Pm4RecoveredConstraint(
                ConstraintKinds.LiquidWaterTable, "high", "5_6", "5_5", null, null,
                20f, 20f, null, null,
                "mprr_block=0;quarter_yards=80;cell_bounds=(0,0)-(511,511)"),
            new Pm4RecoveredConstraint(
                ConstraintKinds.SharedModelGeometry, "high", "5_6", "5_5", 0, null,
                22f, 15f, SharedWmoPath, SharedWmoUniqueId,
                "asset_kind=WMO;real_tile_count=1;real_bounds_min=(0.0000,0.0000,15.0000);real_bounds_max=(10.0000,10.0000,25.0000)"),
        ];

        Pm4GhostMslkCrossTileRow link = new(
            LinkIndex: 0, SourceSurfaceIndex: 0, SourceTileId: 0xFFFF_0605u,
            TargetTileId: 0xFFFF_0505u, TargetTileX: 5, TargetTileY: 5, TargetRefIndex: 0,
            TargetTileIsReal: true, GroupObjectId: 0, TypeFlags: 0x02, Subtype: 0,
            MspiFirstIndex: 0, MspiIndexCount: 1, PortalVertexCount: 1,
            PortalZMin: 15f, PortalZMax: 15f, PortalZMean: 15f,
            PortalVertices: [new Pm4GhostPortalVertex(0, uLo, alongPortal, 15f)],
            TargetPlaneD: 15f, TargetNormalZ: -1f, TargetPlacementZ: 15f,
            Status: "resolved", UnresolvedReason: null);

        Pm4GhostMprrSection mprr = new(
            BlockCount: 1, LeafCount: 1, InternalNodeCount: 0, UnclassifiedCount: 0,
            WalkableLeaves: 0, SteepLeaves: 0, LiquidLeaves: 1, CoveredLeaves: 0,
            LeafTypes: [new Pm4GhostMprrLeafTypeCount(0x09, 1)],
            LiquidHeights: [new Pm4GhostMprrLiquidLeaf(0, 80, 20f, 0, 0, 511, 511)],
            Coverage: new Pm4GhostMprrCoverage(0, 0, 511, 511));

        Pm4GhostMprlSection mprl = new(1,
            [new Pm4GhostMprlRow(0, 0xFFFF, uLo + 4f, alongMprl, 24f, -1, 0, 0x3FFF)]);

        Pm4GhostInferenceTile ghostTile = new(
            FileName: "development_05_06.pm4", TileX: 5, TileY: 6, TileId: 0xFFFF_0605u,
            IsGhost: true, RootAdtPath: null, Mprr: mprr, Mprl: mprl, Msur: [],
            MslkCrossTile: [link], MscnBorder: [], MspvBorder: [], ProvenanceModels: [],
            RecoveredConstraints: constraints, Diagnostics: []);

        Pm4GhostInferenceTile realTile = new(
            FileName: "development_05_05.pm4", TileX: 5, TileY: 5, TileId: 0xFFFF_0505u,
            IsGhost: false, RootAdtPath: "development_5_5.adt",
            Mprr: new Pm4GhostMprrSection(0, 0, 0, 0, 0, 0, 0, 0, [], [], null),
            Mprl: new Pm4GhostMprlSection(0, []), Msur: [], MslkCrossTile: [],
            MscnBorder: [], MspvBorder: [], ProvenanceModels: [],
            RecoveredConstraints: [], Diagnostics: []);

        return new Pm4GhostInferenceManifest(
            SchemaVersion: Pm4GhostInferenceService.SchemaVersion,
            Pm4Directory: ".",
            ProvenanceDirectory: null,
            Parameters: new Pm4GhostInferenceParameters(1f, 0.1f, 0.05f, 0.601815f, 0.5f, 0.25f),
            Summary: new Pm4GhostInferenceSummary(
                2, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 0),
            Tiles: [realTile, ghostTile],
            Notes: []);
    }

    private static byte[] BuildRealTier1AdtBytes(int tileX, int tileY, float height)
    {
        LkAdtData adt = BuildBlankAdt(tileX, tileY, height);
        Vector3 wmoPos = new(
            MapOrigin - ((tileY + 0.5f) * TileSize),
            MapOrigin - ((tileX + 0.5f) * TileSize),
            height);
        LkAdtData withPlacement = new()
        {
            MapName = adt.MapName,
            TileX = adt.TileX,
            TileY = adt.TileY,
            TextureNames = [@"tileset\generic\authentic_grass.blp"],
            WorldModelNames = [SharedWmoPath],
            WorldModelPlacements =
            [
                new LkModfEntry(
                    0, SharedWmoUniqueId, wmoPos, new Vector3(0f, 37f, 0f),
                    wmoPos - new Vector3(5f), wmoPos + new Vector3(5f, 5f, 10f),
                    0, 0, 0, 1f),
            ],
            Chunks = adt.Chunks,
        };
        return LkAdtWriter.Build(withPlacement, MapConversionTargetFormat.LkAdtV18);
    }

    private static LkAdtData BuildBlankAdt(int tileX, int tileY, float height)
    {
        List<LkMcnkData> chunks = new(256);
        for (int cy = 0; cy < 16; cy++)
        {
            for (int cx = 0; cx < 16; cx++)
            {
                chunks.Add(new LkMcnkData
                {
                    IndexX = cx,
                    IndexY = cy,
                    BaseHeight = height,
                    Heights = new float[145],
                    Normals = new byte[448],
                    PosX = MapOrigin - (tileY * TileSize) - (cy * ChunkSize),
                    PosY = MapOrigin - (tileX * TileSize) - (cx * ChunkSize),
                    PosZ = height,
                });
            }
        }
        return new LkAdtData
        {
            MapName = "development",
            TileX = tileX,
            TileY = tileY,
            Chunks = chunks,
        };
    }

    private static byte[] BuildMinimalPm4Bytes(int tileX, int tileY)
    {
        Pm4MasteredTile tile = new(
            Version: Pm4MasteringVersion.Pm4Version,
            TileFileX: tileX,
            TileFileY: tileY,
            Mshd: new Pm4GenerationMshd(534, 1, 534, 0, 0, 0, 0, 0),
            Mprl: [],
            Mprr: [Pm4MprrNode16.Leaf(0, 0, Pm4MprrQuadtreeBuilder.TypeWalkable, Pm4MprrNode16.DryLiquidSentinel, 0, 0, 31, 31)],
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
        return Pm4BinaryWriter.WriteMastered(tile);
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

    private sealed class TempTestDir : IDisposable
    {
        public string RootPath { get; }

        public TempTestDir()
        {
            RootPath = Path.Combine(AppContext.BaseDirectory, "ghost_constraint_tests", Guid.NewGuid().ToString("N"));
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
