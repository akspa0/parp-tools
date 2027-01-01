using System.Numerics;
using System.Security.Cryptography;
using System.Text.Json;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;
using WowViewer.Core.PM4.Mastering;
using WowViewer.Core.PM4.Matching;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Tool.MinimapLab.Tests;

/// <summary>
/// Spec 330 Phase 2 (T014): verifies albedo-invariant geometry matching is decoupled from
/// RGB albedo texture copying, and that Amendment A4 guards remain intact.
/// </summary>
public sealed class RetexturedDonorMatchTests
{
    private const float MapOrigin = 17066.6666667f;
    private const float TileSize = 533.3333333f;
    private const float ChunkSize = TileSize / 16f;
    private const int MccvFlag = 0x40;

    [Fact]
    public void Pm4GeometryDescriptor_IdenticalHillshadeSwappedAlbedo_ScoresHighWhileRgbPearsonFails()
    {
        byte[] snow = BuildRetexturedMinimapRgb(snow: true, hillshadePhase: 0.0);
        byte[] grass = BuildRetexturedMinimapRgb(snow: false, hillshadePhase: 0.0);
        byte[] shiftedHillshade = BuildRetexturedMinimapRgb(snow: true, hillshadePhase: Math.PI / 2.0);

        Pm4GeometrySimilarity retextured = Pm4GeometryDescriptor.ComputeGeometrySimilarity(snow, grass);
        Assert.True(retextured.Score >= 0.90f,
            $"Expected geometry score >= 0.90, got {retextured.Score:F4} (mag={retextured.GradientMagnitudeNcc:F4}, orient={retextured.GradientOrientationSimilarity:F4}, hp={retextured.HighPassLuminanceNcc:F4}).");
        Assert.InRange(retextured.GradientMagnitudeNcc, 0.90f, 1.0f);
        Assert.InRange(retextured.HighPassLuminanceNcc, 0.90f, 1.0f);
        Assert.InRange(retextured.GradientOrientationSimilarity, 0.90f, 1.0f);
        Assert.True(ComputeRgbPearson(snow, grass) < 0.55f,
            $"Expected RGB Pearson < 0.55 for swapped albedo, got {ComputeRgbPearson(snow, grass):F3}.");

        Pm4GeometrySimilarity poorGeometry = Pm4GeometryDescriptor.ComputeGeometrySimilarity(snow, shiftedHillshade);
        Assert.True(poorGeometry.Score < 0.55f,
            $"Expected geometry score < 0.55 for shifted hillshade, got {poorGeometry.Score:F3}.");
    }

    [Fact]
    public void RestoreDevelopment_RetexturedClone_AcceptsGeometryAndObjects_WithholdsDonorTexturesAndBakesTargetSnowMccv()
    {
        using TempTestDir root = new();
        string origDir = root.SubDir(Path.Combine("orig", "World", "Maps", "development"));
        string minimapDir = root.SubDir(Path.Combine("orig", "World", "Textures", "Minimap"));
        string outDir = root.SubDir("restored");
        string mprrOutDir = root.SubDir("mprr_matches");

        // Tier 1 authentic donor (5,5): sloped grass terrain + WMO placement.
        byte[] donorAdtBytes = BuildSlopedGrassDonorAdtBytes(5, 5);
        string donorAdtPath = Path.Combine(origDir, "development_5_5.adt");
        File.WriteAllBytes(donorAdtPath, donorAdtBytes);
        byte[] tier1ShaBefore = SHA256.HashData(File.ReadAllBytes(donorAdtPath));

        // Identical MPRR footprints on (5,5), (6,5) retextured clone, and (7,5) poor-geometry tile.
        Pm4MprrNode16[] mprrNodes =
        [
            Pm4MprrNode16.Leaf(0, 0, Pm4MprrQuadtreeBuilder.TypeSteep, Pm4MprrNode16.DryLiquidSentinel, 0, 0, 127, 255),
            Pm4MprrNode16.Leaf(0, 0, Pm4MprrQuadtreeBuilder.TypeWalkable, Pm4MprrNode16.DryLiquidSentinel, 128, 0, 511, 511),
            Pm4MprrNode16.Leaf(0, 0, Pm4MprrQuadtreeBuilder.TypeWalkable, Pm4MprrNode16.DryLiquidSentinel, 0, 256, 127, 511),
        ];
        foreach ((int tx, int ty) in new[] { (5, 5), (6, 5), (7, 5) })
            File.WriteAllBytes(Path.Combine(origDir, $"development_{tx:D2}_{ty:D2}.pm4"),
                Pm4BinaryWriter.WriteMastered(BuildMprrOnlyTile(tx, ty, mprrNodes)));

        // Donor grass minimap, target snow minimap with identical hillshade, and a poor-geometry snow minimap.
        WriteRetexturedMinimapPng(Path.Combine(minimapDir, "development_5_5.png"), snow: false, hillshadePhase: 0.0);
        WriteRetexturedMinimapPng(Path.Combine(minimapDir, "development_6_5.png"), snow: true, hillshadePhase: 0.0);
        WriteRetexturedMinimapPng(Path.Combine(minimapDir, "development_7_5.png"), snow: true, hillshadePhase: Math.PI / 2.0);

        // WDL anchors matching the donor slope for (6,5) and a flat 20 yd anchor for Tier 3 (7,5).
        string wdlPath = Path.Combine(origDir, "development.wdl");
        WdlWriter.Write(wdlPath,
        [
            MakeSlopedWdlTile(6, 5),
            MakeWdlTile(7, 5, 20f),
        ]);

        int matchExit = MprrDonorMatchCommand.Run(
        [
            "--target-pm4-dir", origDir,
            "--include-self-authored",
            "--no-reflections",
            "--out", mprrOutDir,
        ]);
        Assert.Equal(0, matchExit);

        int restoreExit = DevelopmentDeterministicRestoreCommand.Run(
        [
            "--original-dev-dir", origDir,
            "--minimap-dir", minimapDir,
            "--wdl", wdlPath,
            "--mprr-matches", Path.Combine(mprrOutDir, "mprr-donor-matches.json"),
            "--out", outDir,
            "--skip-wdl-only",
        ]);
        Assert.Equal(0, restoreExit);

        string outMapsDir = Path.Combine(outDir, "World", "Maps", "development");
        byte[] tier1ShaAfter = SHA256.HashData(File.ReadAllBytes(Path.Combine(outMapsDir, "development_5_5.adt")));
        Assert.Equal(tier1ShaBefore, tier1ShaAfter);

        using JsonDocument report = JsonDocument.Parse(File.ReadAllText(Path.Combine(outDir, "restore-development-report.json")));
        JsonElement rootReport = report.RootElement;
        Assert.Equal(1, rootReport.GetProperty("tier1_authentic").GetInt32());
        Assert.Equal(1, rootReport.GetProperty("tier2_verified_donors").GetInt32());
        Assert.Equal(1, rootReport.GetProperty("tier2_geometry_accepted").GetInt32());
        Assert.Equal(1, rootReport.GetProperty("tier2_albedo_rejected").GetInt32());
        Assert.True(rootReport.GetProperty("tier2_rejected_candidates").GetInt32() >= 1);
        Assert.Equal(1, rootReport.GetProperty("tier3_pm4_wdl_mprl").GetInt32());
        Assert.Equal(0.55f, rootReport.GetProperty("thresholds").GetProperty("min_geometry_score").GetSingle(), 4);

        JsonElement tile65 = rootReport.GetProperty("tiles").EnumerateArray()
            .Single(t => t.GetProperty("TileX").GetInt32() == 6 && t.GetProperty("TileY").GetInt32() == 5);
        Assert.Equal("Tier2_VerifiedDonor", tile65.GetProperty("Tier").GetString());
        Assert.Equal("development", tile65.GetProperty("DonorMap").GetString());
        Assert.Equal(5, tile65.GetProperty("DonorTileX").GetInt32());
        Assert.Equal(5, tile65.GetProperty("DonorTileY").GetInt32());
        Assert.False(tile65.GetProperty("AlbedoAccepted").GetBoolean());
        Assert.True(tile65.GetProperty("GeometryScore").GetSingle() >= 0.55f);
        Assert.True(tile65.GetProperty("MinimapCorr").GetSingle() < 0.55f);
        Assert.True(tile65.GetProperty("MccvPainted").GetBoolean());
        Assert.Equal(1, tile65.GetProperty("ModfCount").GetInt32());

        // Tier 2 geometry-only donor: real donor height + objects applied, donor MCLY/MCAL/MTEX withheld,
        // and target snow minimap baked into MCCV.
        LkAdtData restored65 = LkAdtReader.Read(
            File.ReadAllBytes(Path.Combine(outMapsDir, "development_6_5.adt")), null, null, 6, 5);
        Assert.Empty(restored65.TextureNames);
        Assert.Contains(restored65.WorldModelNames, w => w.Contains("donor_hall", StringComparison.OrdinalIgnoreCase));
        LkModfEntry wmo = Assert.Single(restored65.WorldModelPlacements);
        float expectedX = MapOrigin - (5.1f * TileSize);
        float expectedY = MapOrigin - (6.1f * TileSize);
        Assert.Equal(expectedX, wmo.Position.X, 1);
        Assert.Equal(expectedY, wmo.Position.Y, 1);

        Assert.All(restored65.Chunks, c =>
        {
            Assert.Equal(0, c.NLayers);
            Assert.Empty(c.Layers);
            Assert.Null(c.AlphaMapData);
            Assert.True((c.Flags & MccvFlag) != 0);
            Assert.NotNull(c.MccvColors);
            Assert.Equal(580, c.MccvColors!.Length);
            // MCCV is BGRA with ~127.5 neutral: target snow is blue-dominant, donor grass is red-dominant.
            Assert.True(c.MccvColors[0] > 55, $"Expected snow blue MCCV > 55, got {c.MccvColors[0]}.");
            Assert.True(c.MccvColors[0] > c.MccvColors[2],
                $"Expected target snow MCCV (B={c.MccvColors[0]}, R={c.MccvColors[2]}), not donor grass.");
        });
        Assert.InRange(restored65.Chunks[0].BaseHeight, 19f, 21f);
        Assert.True(restored65.Chunks[255].BaseHeight - restored65.Chunks[0].BaseHeight > 20f,
            "Donor sloped height relief was not applied to the Tier 2 geometry-only tile.");

        // Poor-geometry tile (7,5) falls through cleanly to Tier 3 with no donor paste.
        LkAdtData restored75 = LkAdtReader.Read(
            File.ReadAllBytes(Path.Combine(outMapsDir, "development_7_5.adt")), null, null, 7, 5);
        Assert.DoesNotContain(restored75.TextureNames, t => t.Contains("donor_grass", StringComparison.OrdinalIgnoreCase));
        Assert.Empty(restored75.WorldModelNames);
        Assert.Empty(restored75.WorldModelPlacements);
        Assert.InRange(restored75.Chunks[0].BaseHeight, 19f, 21f);
        Assert.All(restored75.Chunks, c =>
            Assert.True((c.Flags & MccvFlag) != 0 && c.MccvColors is { Length: 580 }));
    }

    private static byte[] BuildRetexturedMinimapRgb(bool snow, double hillshadePhase)
    {
        byte[] rgb = new byte[256 * 256 * 3];
        for (int y = 0; y < 256; y++)
        {
            for (int x = 0; x < 256; x++)
            {
                double ridge = 0.5 + (0.5 * Math.Sin((2.0 * Math.PI * x / 64.0) + hillshadePhase)
                                          * Math.Cos((2.0 * Math.PI * y / 64.0) + hillshadePhase));
                double shade = 0.70 + (0.30 * ridge);

                // Luminance-neutral chromatic albedo swap: snow vs grass with opposite spatial hue pattern.
                // Amplitudes stay below 255 even at shade = 1.0 so byte clamping cannot distort luminance.
                double delta = 35.0 * Math.Sin((2.0 * Math.PI * x / 128.0) + (snow ? 0.0 : Math.PI));
                double dR = snow ? delta : -delta;
                double dB = snow ? delta : -delta;
                double dG = -((0.299 + 0.114) / 0.587) * dR;

                double baseR = snow ? 195.0 : 60.0;
                double baseG = snow ? 205.0 : 120.0;
                double baseB = snow ? 215.0 : 50.0;

                int off = ((y * 256) + x) * 3;
                rgb[off + 0] = ClampByte((baseR + dR) * shade);
                rgb[off + 1] = ClampByte((baseG + dG) * shade);
                rgb[off + 2] = ClampByte((baseB + dB) * shade);
            }
        }
        return rgb;
    }

    private static void WriteRetexturedMinimapPng(string path, bool snow, double hillshadePhase)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        byte[] rgb = BuildRetexturedMinimapRgb(snow, hillshadePhase);
        using Image<Rgba32> img = new(256, 256);
        for (int y = 0; y < 256; y++)
        {
            for (int x = 0; x < 256; x++)
            {
                int off = ((y * 256) + x) * 3;
                img[x, y] = new Rgba32(rgb[off], rgb[off + 1], rgb[off + 2], 255);
            }
        }
        img.SaveAsPng(path);
    }

    private static float ComputeRgbPearson(byte[] a, byte[] b)
    {
        double sumA = 0, sumB = 0;
        for (int i = 0; i < a.Length; i++) { sumA += a[i]; sumB += b[i]; }
        double meanA = sumA / a.Length, meanB = sumB / b.Length;
        double num = 0, denA = 0, denB = 0;
        for (int i = 0; i < a.Length; i++)
        {
            double da = a[i] - meanA, db = b[i] - meanB;
            num += da * db;
            denA += da * da;
            denB += db * db;
        }
        double denom = Math.Sqrt(denA * denB);
        return denom > 1e-6 ? (float)(num / denom) : 0f;
    }

    private static byte ClampByte(double value) =>
        (byte)Math.Clamp((int)MathF.Round((float)value), 0, 255);

    private static byte[] BuildSlopedGrassDonorAdtBytes(int tileX, int tileY)
    {
        List<LkMcnkData> chunks = new(256);
        for (int cy = 0; cy < 16; cy++)
        {
            for (int cx = 0; cx < 16; cx++)
            {
                float[] abs = new float[145];
                for (int i = 0; i < 145; i++)
                {
                    TerrainVertexLattice.ResolveDenseCoordinates(cx, cy, i, out _, out int sy);
                    abs[i] = 20f + (0.1f * sy);
                }
                float baseH = abs[0];
                float[] rel = new float[145];
                for (int i = 0; i < 145; i++)
                    rel[i] = abs[i] - baseH;

                chunks.Add(new LkMcnkData
                {
                    IndexX = cx,
                    IndexY = cy,
                    NLayers = 1,
                    BaseHeight = baseH,
                    Heights = rel,
                    Normals = new byte[448],
                    Layers = [new LkMclyEntry(0u, 0u, 0u, 0u)],
                    PosX = MapOrigin - (tileY * TileSize) - (cy * ChunkSize),
                    PosY = MapOrigin - (tileX * TileSize) - (cx * ChunkSize),
                    PosZ = baseH,
                });
            }
        }

        Vector3 wmoPos = new(
            MapOrigin - ((tileY + 0.1f) * TileSize),
            MapOrigin - ((tileX + 0.1f) * TileSize),
            20f + (0.1f * 25.6f));
        LkAdtData adt = new()
        {
            MapName = "development",
            TileX = tileX,
            TileY = tileY,
            TextureNames = ["tileset\\generic\\donor_grass.blp"],
            WorldModelNames = ["world\\wmo\\donor\\donor_hall.wmo"],
            WorldModelPlacements =
            [
                new LkModfEntry(0, 777, wmoPos, Vector3.Zero, wmoPos - new Vector3(5), wmoPos + new Vector3(5), 0, 0, 0, 1f),
            ],
            Chunks = chunks,
        };
        return LkAdtWriter.Build(adt, MapConversionTargetFormat.LkAdtV18);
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

    private static WdlHeightTile MakeSlopedWdlTile(int tileX, int tileY)
    {
        short[] outer = new short[17 * 17];
        short[] inner = new short[16 * 16];
        for (int r = 0; r < 17; r++)
            for (int c = 0; c < 17; c++)
                outer[(r * 17) + c] = (short)MathF.Round(20f + (1.6f * r));
        for (int r = 0; r < 16; r++)
            for (int c = 0; c < 16; c++)
                inner[(r * 16) + c] = (short)MathF.Round(20f + (1.6f * (r + 0.5f)));
        return new WdlHeightTile(tileX, tileY, outer, inner);
    }

    private static WdlHeightTile MakeWdlTile(int tileX, int tileY, float height)
    {
        short[] outer = new short[17 * 17];
        short[] inner = new short[16 * 16];
        Array.Fill(outer, (short)MathF.Round(height));
        Array.Fill(inner, (short)MathF.Round(height));
        return new WdlHeightTile(tileX, tileY, outer, inner);
    }

    private sealed class TempTestDir : IDisposable
    {
        public string RootPath { get; }

        public TempTestDir()
        {
            RootPath = Path.Combine(AppContext.BaseDirectory, "retextured_donor_tests", Guid.NewGuid().ToString("N"));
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
