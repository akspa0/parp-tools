using System.Numerics;
using System.Security.Cryptography;
using System.Text.Json;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;
using WowViewer.Core.PM4.Mastering;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Tool.MinimapLab.Tests;

/// <summary>
/// Verifies per-chunk MPRR/MCNR steepness filtering for Tier 2 donor patching in
/// <c>restore-development</c>, including Amendment A4 Tier 1 byte-identity and determinism.
/// </summary>
public sealed class DevelopmentSteepnessChunkFilterTests
{
    private const float MapOrigin = 17066.6666667f;
    private const float TileSize = 533.3333333f;
    private const float ChunkSize = TileSize / 16f;

    [Fact]
    public void BuildTargetChunkSteepness_MapsMprrSteepHalfToAdtWestHalf_AndExcludesLiquidLeaves()
    {
        using TempTestDir root = new();
        string pm4Path = Path.Combine(root.RootPath, "development_07_05.pm4");
        // MPRR cell (x,y) -> ADT (511-x, 511-y), so MPRR x>=256 is ADT west half (IndexX<8).
        // Liquid leaf (0x09) on one ADT chunk in the steep half must NOT count as steep.
        Pm4MprrNode16[] nodes =
        [
            Pm4MprrNode16.Leaf(0, 0, Pm4MprrQuadtreeBuilder.TypeWalkable, Pm4MprrNode16.DryLiquidSentinel, 0, 0, 255, 511),
            Pm4MprrNode16.Leaf(0, 0, Pm4MprrQuadtreeBuilder.TypeSteep, Pm4MprrNode16.DryLiquidSentinel, 256, 0, 511, 511),
            Pm4MprrNode16.Leaf(0, 0, Pm4MprrQuadtreeBuilder.TypeDeepLiquid, -1, 480, 480, 511, 511),
        ];
        File.WriteAllBytes(pm4Path, Pm4BinaryWriter.WriteMastered(BuildMprrOnlyTile(7, 5, nodes)));

        float[,] steep = DevelopmentSteepnessChunkFilter.BuildTargetChunkSteepness(pm4Path);
        Assert.Equal(16, steep.GetLength(0));
        Assert.Equal(16, steep.GetLength(1));
        for (int cy = 0; cy < 16; cy++)
        {
            for (int cx = 0; cx < 16; cx++)
            {
                float expected = cx < 8 ? 1f : 0f;
                if (cx == 0 && cy == 0)
                    expected = 0f; // ADT chunk (0,0) == MPRR chunk (15,15), fully liquid (0x09) -> not steep
                Assert.Equal(expected, steep[cx, cy], 5);
            }
        }
    }

    [Fact]
    public void BuildDonorChunkSteepness_UsesMcnrNormalZThreshold()
    {
        LkAdtData donor = BuildSyntheticDonorAdt("development", 5, 5, steepNormals: true, baseHeight: 10f);
        float[,] steep = DevelopmentSteepnessChunkFilter.BuildDonorChunkSteepness(donor);
        for (int cy = 0; cy < 16; cy++)
            for (int cx = 0; cx < 16; cx++)
                Assert.Equal(1f, steep[cx, cy]);

        LkAdtData flat = BuildSyntheticDonorAdt("development", 6, 5, steepNormals: false, baseHeight: 10f);
        float[,] flatSteep = DevelopmentSteepnessChunkFilter.BuildDonorChunkSteepness(flat);
        for (int cy = 0; cy < 16; cy++)
            for (int cx = 0; cx < 16; cx++)
                Assert.Equal(0f, flatSteep[cx, cy]);
    }

    [Fact]
    public void ChunkSteepnessAgreement_AndSelectChunksBySteepness_RespectToleranceAndRankTieBreak()
    {
        var exact = DevelopmentSteepnessChunkFilter.ChunkSteepnessAgreement(1f, 1f);
        Assert.Equal(1f, exact.Score, 5);
        Assert.True(exact.Passes(0f));

        var offByQuarter = DevelopmentSteepnessChunkFilter.ChunkSteepnessAgreement(1f, 0.75f);
        Assert.Equal(0.75f, offByQuarter.Score, 5);
        Assert.True(offByQuarter.Passes(0.25f));
        Assert.False(offByQuarter.Passes(0.24f));

        float[,] target = new float[16, 16];
        float[,] donor0 = new float[16, 16]; // top-ranked: flat everywhere
        float[,] donor1 = new float[16, 16]; // second-ranked: steep everywhere
        for (int cy = 0; cy < 16; cy++)
        {
            for (int cx = 0; cx < 16; cx++)
            {
                target[cx, cy] = cx < 8 ? 1f : 0f;
                donor1[cx, cy] = 1f;
            }
        }

        DevelopmentSteepnessChunkFilter.ChunkSteepnessSelection selection =
            DevelopmentSteepnessChunkFilter.SelectChunksBySteepness(target, [donor0, donor1], 0.25f);
        Assert.Equal(128, selection.Agreed);
        Assert.Equal(128, selection.Swapped);
        Assert.Equal(0, selection.UnmatchedCount);
        for (int cy = 0; cy < 16; cy++)
        {
            for (int cx = 0; cx < 16; cx++)
                Assert.Equal(cx < 8 ? 1 : 0, selection.DonorIndex[cx, cy]);
        }

        // Tight tolerance: no donor matches the 0.5 target -> top-ranked donor kept, marked unmatched.
        float[,] halfTarget = new float[16, 16];
        float[,] tieTarget = new float[16, 16];
        float[,] tieDonor1 = new float[16, 16];
        for (int cy = 0; cy < 16; cy++)
        {
            for (int cx = 0; cx < 16; cx++)
            {
                halfTarget[cx, cy] = 0.5f;
                tieTarget[cx, cy] = 0.5f;
                tieDonor1[cx, cy] = 0.5f;
            }
        }

        DevelopmentSteepnessChunkFilter.ChunkSteepnessSelection unmatched =
            DevelopmentSteepnessChunkFilter.SelectChunksBySteepness(halfTarget, [donor0, donor1], 0.25f);
        Assert.Equal(0, unmatched.Agreed);
        Assert.Equal(0, unmatched.Swapped);
        Assert.Equal(256, unmatched.UnmatchedCount);
        Assert.Equal(0, unmatched.DonorIndex[0, 0]);

        // Exact tie between donors must deterministically prefer the lower rank (donor 0).
        float[,] tieDonor0 = new float[16, 16];
        for (int cy = 0; cy < 16; cy++)
            for (int cx = 0; cx < 16; cx++)
                tieDonor0[cx, cy] = 0.5f;
        DevelopmentSteepnessChunkFilter.ChunkSteepnessSelection tie =
            DevelopmentSteepnessChunkFilter.SelectChunksBySteepness(tieTarget, [tieDonor0, tieDonor1], 0.25f);
        Assert.Equal(256, tie.Agreed);
        Assert.Equal(0, tie.Swapped);
    }

    [Fact]
    public void RestoreDevelopment_ChunkSteepnessFilter_SelectsSteepAndFlatDonorChunks_AndIsDeterministic()
    {
        using TempTestDir root = new();
        string origDir = root.SubDir(Path.Combine("orig", "World", "Maps", "development"));
        string minimapDir = root.SubDir(Path.Combine("orig", "World", "Textures", "Minimap"));
        string outDir = root.SubDir("restored_filtered");
        string outDirRepeat = root.SubDir("restored_filtered_repeat");
        string outDirDisabled = root.SubDir("restored_disabled");

        // Two authentic Tier 1 donors: (5,5) all-steep, (6,5) all-flat.
        string steepDonorPath = Path.Combine(origDir, "development_5_5.adt");
        string flatDonorPath = Path.Combine(origDir, "development_6_5.adt");
        File.WriteAllBytes(steepDonorPath, LkAdtWriter.Build(
            BuildSyntheticDonorAdt("development", 5, 5, steepNormals: true, baseHeight: 100f),
            MapConversionTargetFormat.LkAdtV18));
        File.WriteAllBytes(flatDonorPath, LkAdtWriter.Build(
            BuildSyntheticDonorAdt("development", 6, 5, steepNormals: false, baseHeight: 120f),
            MapConversionTargetFormat.LkAdtV18));
        byte[] steepShaBefore = SHA256.HashData(File.ReadAllBytes(steepDonorPath));
        byte[] flatShaBefore = SHA256.HashData(File.ReadAllBytes(flatDonorPath));

        // Target (7,5): steep west half (ADT IndexX < 8), flat east half.
        Pm4MprrNode16[] targetMprr =
        [
            Pm4MprrNode16.Leaf(0, 0, Pm4MprrQuadtreeBuilder.TypeWalkable, Pm4MprrNode16.DryLiquidSentinel, 0, 0, 255, 511),
            Pm4MprrNode16.Leaf(0, 0, Pm4MprrQuadtreeBuilder.TypeSteep, Pm4MprrNode16.DryLiquidSentinel, 256, 0, 511, 511),
        ];
        File.WriteAllBytes(Path.Combine(origDir, "development_07_05.pm4"),
            Pm4BinaryWriter.WriteMastered(BuildMprrOnlyTile(7, 5, targetMprr)));

        // Identical gradient minimaps so both donors pass the geometry gate with score 1.0.
        foreach ((int tx, int ty) in new[] { (5, 5), (6, 5), (7, 5) })
            WriteGradientMinimapPng(Path.Combine(minimapDir, $"development_{tx}_{ty}.png"));

        // Steep donor is top-ranked (0.90 > 0.89); without steepness filtering all 256 chunks come from it.
        string matchesPath = Path.Combine(root.RootPath, "mprr-donor-matches.json");
        File.WriteAllText(matchesPath, """
        {
          "fine_matches": [
            { "transform": "Rot0", "target_tile_x": 7, "target_tile_y": 5, "donor_map": "development", "donor_tile_x": 5, "donor_tile_y": 5, "score": 0.90, "steep_iou": 0.50, "cover_iou": 0.0 },
            { "transform": "Rot0", "target_tile_x": 7, "target_tile_y": 5, "donor_map": "development", "donor_tile_x": 6, "donor_tile_y": 5, "score": 0.89, "steep_iou": 0.50, "cover_iou": 0.0 }
          ]
        }
        """);

        string[] commonArgs =
        [
            "--original-dev-dir", origDir,
            "--minimap-dir", minimapDir,
            "--mprr-matches", matchesPath,
            "--donor-only",
            "--chunk-steepness-tolerance", "0.25",
        ];

        Assert.Equal(0, DevelopmentDeterministicRestoreCommand.Run([.. commonArgs, "--out", outDir]));
        Assert.Equal(0, DevelopmentDeterministicRestoreCommand.Run([.. commonArgs, "--out", outDirRepeat]));

        string outMapsDir = Path.Combine(outDir, "World", "Maps", "development");
        byte[] restored75 = File.ReadAllBytes(Path.Combine(outMapsDir, "development_7_5.adt"));
        byte[] restored75Repeat = File.ReadAllBytes(Path.Combine(outDirRepeat, "World", "Maps", "development", "development_7_5.adt"));
        Assert.Equal(restored75, restored75Repeat);

        // Amendment A4: Tier 1 authentic tiles remain byte-identical.
        Assert.Equal(steepShaBefore, SHA256.HashData(File.ReadAllBytes(Path.Combine(outMapsDir, "development_5_5.adt"))));
        Assert.Equal(flatShaBefore, SHA256.HashData(File.ReadAllBytes(Path.Combine(outMapsDir, "development_6_5.adt"))));

        using (JsonDocument report = JsonDocument.Parse(File.ReadAllText(Path.Combine(outDir, "restore-development-report.json"))))
        {
            JsonElement reportRoot = report.RootElement;
            Assert.Equal(2, reportRoot.GetProperty("tier1_authentic").GetInt32());
            Assert.Equal(1, reportRoot.GetProperty("tier2_verified_donors").GetInt32());
            Assert.Equal(0, reportRoot.GetProperty("tier3_pm4_wdl_mprl").GetInt32());
            Assert.Equal(0, reportRoot.GetProperty("tier4_ghost_portals").GetInt32());
            Assert.Equal(0, reportRoot.GetProperty("tier5_wdl_only").GetInt32());
            Assert.True(reportRoot.GetProperty("chunk_steepness_filter").GetBoolean());
            Assert.Equal(0.25f, reportRoot.GetProperty("chunk_steepness_tolerance").GetSingle(), 4);
            Assert.Equal(128, reportRoot.GetProperty("chunk_steepness_agreed").GetInt32());
            Assert.Equal(128, reportRoot.GetProperty("chunk_steepness_swapped").GetInt32());
            Assert.Equal(0, reportRoot.GetProperty("chunk_steepness_unmatched").GetInt32());

            JsonElement tile75 = reportRoot.GetProperty("tiles").EnumerateArray()
                .Single(t => t.GetProperty("TileX").GetInt32() == 7 && t.GetProperty("TileY").GetInt32() == 5);
            JsonElement cs = tile75.GetProperty("ChunkSteepness");
            Assert.Equal(128, cs.GetProperty("agreed").GetInt32());
            Assert.Equal(128, cs.GetProperty("swapped").GetInt32());
            Assert.Equal(0, cs.GetProperty("unmatched").GetInt32());
            Assert.Equal(2, cs.GetProperty("donor_count").GetInt32());
            Assert.Equal(0.25f, cs.GetProperty("tolerance").GetSingle(), 4);
        }

        LkAdtData restoredAdt = LkAdtReader.Read(restored75, null, null, 7, 5);
        Assert.Equal(256, restoredAdt.Chunks.Count);
        foreach (LkMcnkData chunk in restoredAdt.Chunks)
        {
            float nz = unchecked((sbyte)chunk.Normals[2]) / 127f;
            if (chunk.IndexX < 8)
                Assert.True(DevelopmentSteepnessChunkFilter.ChunkSteepnessAgreement(1f, nz < 0.601815f ? 1f : 0f).Passes(0f),
                    $"Steep target chunk ({chunk.IndexX},{chunk.IndexY}) must come from steep donor.");
            else
                Assert.True(DevelopmentSteepnessChunkFilter.ChunkSteepnessAgreement(0f, nz < 0.601815f ? 1f : 0f).Passes(0f),
                    $"Flat target chunk ({chunk.IndexX},{chunk.IndexY}) must come from flat donor.");
        }

        // Disabling the filter restores legacy whole-tile behaviour: all chunks from top-ranked steep donor.
        Assert.Equal(0, DevelopmentDeterministicRestoreCommand.Run(
            [.. commonArgs, "--no-chunk-steepness-filter", "--out", outDirDisabled]));
        using (JsonDocument disabledReport = JsonDocument.Parse(
            File.ReadAllText(Path.Combine(outDirDisabled, "restore-development-report.json"))))
        {
            JsonElement disabledRoot = disabledReport.RootElement;
            Assert.False(disabledRoot.GetProperty("chunk_steepness_filter").GetBoolean());
            Assert.Equal(0, disabledRoot.GetProperty("chunk_steepness_agreed").GetInt32());
            Assert.Equal(0, disabledRoot.GetProperty("chunk_steepness_swapped").GetInt32());
            Assert.Equal(0, disabledRoot.GetProperty("chunk_steepness_unmatched").GetInt32());
        }
        LkAdtData disabledAdt = LkAdtReader.Read(
            File.ReadAllBytes(Path.Combine(outDirDisabled, "World", "Maps", "development", "development_7_5.adt")),
            null, null, 7, 5);
        Assert.All(disabledAdt.Chunks, c => Assert.Equal(0, unchecked((sbyte)c.Normals[2])));
    }

    private static LkAdtData BuildSyntheticDonorAdt(string mapName, int tileX, int tileY, bool steepNormals, float baseHeight)
    {
        List<LkMcnkData> chunks = new(256);
        for (int cy = 0; cy < 16; cy++)
        {
            for (int cx = 0; cx < 16; cx++)
            {
                byte[] normals = new byte[448];
                for (int i = 0; i < 145; i++)
                    normals[(i * 3) + 2] = steepNormals ? (byte)0 : (byte)127;
                chunks.Add(new LkMcnkData
                {
                    IndexX = cx,
                    IndexY = cy,
                    Flags = 0,
                    AreaId = 0,
                    NLayers = 0,
                    HoleMask = 0,
                    BaseHeight = baseHeight,
                    Heights = new float[145],
                    Normals = normals,
                    Layers = [],
                    PosX = MapOrigin - (tileY * TileSize) - (cy * ChunkSize),
                    PosY = MapOrigin - (tileX * TileSize) - (cx * ChunkSize),
                    PosZ = baseHeight,
                });
            }
        }

        return new LkAdtData
        {
            MapName = mapName,
            TileX = tileX,
            TileY = tileY,
            Chunks = chunks,
        };
    }

    private static Pm4MasteredTile BuildMprrOnlyTile(int tileX, int tileY, Pm4MprrNode16[] mprrNodes)
        => new(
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

    private static void WriteGradientMinimapPng(string path)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        using Image<Rgba32> img = new(256, 256);
        for (int y = 0; y < 256; y++)
            for (int x = 0; x < 256; x++)
                img[x, y] = new Rgba32((byte)x, (byte)y, (byte)((x + y) / 2), 255);
        img.SaveAsPng(path);
    }

    private sealed class TempTestDir : IDisposable
    {
        public string RootPath { get; }

        public TempTestDir()
        {
            RootPath = Path.Combine(AppContext.BaseDirectory, "steepness_chunk_tests", Guid.NewGuid().ToString("N"));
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
