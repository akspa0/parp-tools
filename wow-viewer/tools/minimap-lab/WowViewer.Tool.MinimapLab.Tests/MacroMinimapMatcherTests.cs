using System.Text.Json;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.MinimapLab.Tests;

public sealed class MacroMinimapMatcherTests
{
    private static byte[] MakeTilePng(Func<int, int, (byte R, byte G, byte B)> pixel, int size = 256)
    {
        using Image<Rgba32> image = new(size, size);
        for (int y = 0; y < size; y++)
        {
            for (int x = 0; x < size; x++)
            {
                (byte r, byte g, byte b) = pixel(x, y);
                image[x, y] = new Rgba32(r, g, b, 255);
            }
        }
        using MemoryStream ms = new();
        image.SaveAsPng(ms);
        return ms.ToArray();
    }

    private static byte[] FlatTile(byte value, int size = 256) =>
        MakeTilePng((_, _) => (value, value, value), size);

    private static byte[] TexturedTile(int seed, int size = 256) =>
        MakeTilePng((x, y) =>
        {
            int v = 128 + (int)(70 * MathF.Sin((x + seed) * 0.35f) * MathF.Cos((y + seed * 3) * 0.27f))
                + (((x / 8) + (y / 8) + seed) % 2 == 0 ? 28 : -28);
            byte c = (byte)Math.Clamp(v, 0, 255);
            return (c, c, c);
        }, size);

    [Fact]
    public void BuildMosaicFromReader_ExcludesBlackAndFlatTiles_KeepsTexturedSnow()
    {
        byte[] snow = TexturedTile(7);
        byte[] flatWhite = FlatTile(220);
        byte[] black = FlatTile(0);

        MacroMosaic mosaic = MacroMinimapMatcher.BuildMosaicFromReader((x, y) => (x, y) switch
        {
            (10, 10) => snow,
            (20, 20) => flatWhite,
            (30, 30) => black,
            _ => null,
        });

        Assert.Equal(64, mosaic.GridTiles);
        Assert.Equal(8, mosaic.PixelsPerTile);
        Assert.Equal(512, mosaic.SidePixels);
        Assert.True(mosaic.TilePresent[(10 * 64) + 10]);
        Assert.True(mosaic.TilePresent[(20 * 64) + 20]);
        Assert.True(mosaic.TilePresent[(30 * 64) + 30]);
        // The 2-px local-deviation blur marks the outer border of any isolated tile against
        // black background; flat/blank rejection is asserted on tile interiors.
        int snowValid = 0, flatInteriorValid = 0, blackValid = 0;
        for (int py = 0; py < 8; py++)
        {
            for (int px = 0; px < 8; px++)
            {
                snowValid += mosaic.Validity[((10 * 8 + py) * 512) + (10 * 8 + px)];
                if (px is >= 2 and <= 5 && py is >= 2 and <= 5)
                    flatInteriorValid += mosaic.Validity[((20 * 8 + py) * 512) + (20 * 8 + px)];
                blackValid += mosaic.Validity[((30 * 8 + py) * 512) + (30 * 8 + px)];
            }
        }
        Assert.True(snowValid >= 48, $"Expected textured snow to remain valid, got {snowValid}/64.");
        Assert.Equal(0, flatInteriorValid);
        Assert.Equal(0, blackValid);
        Assert.Equal(10, mosaic.MinTileX);
        Assert.Equal(20, mosaic.MaxTileX);
        Assert.Equal(10, mosaic.MinTileY);
        Assert.Equal(20, mosaic.MaxTileY);
    }

    [Fact]
    public void FindCandidates_RecoversSyntheticShiftedPatchAtNonTileAlignedOffset()
    {
        // Continuous synthetic texture sampled by development and by donor at a non-tile-aligned
        // shift (+19, -13) px = (+2.375, -1.625) tiles. Donor windows start on tile boundaries,
        // so the matched development offset is necessarily sub-tile.
        const int shiftX = 19, shiftY = -13;
        static byte Pattern(int x, int y)
        {
            int v = 128 + (int)(70 * MathF.Sin(x * 0.35f) * MathF.Cos(y * 0.27f))
                + (((x / 8) + (y / 8)) % 2 == 0 ? 28 : -28);
            return (byte)Math.Clamp(v, 0, 255);
        }

        MacroMosaic dev = MacroMinimapMatcher.BuildMosaicFromReader((tx, ty) =>
        {
            if (tx is < 8 or > 23 || ty is < 8 or > 23)
                return null;
            return MakeTilePng((lx, ly) =>
            {
                byte c = Pattern((tx * 8) + lx, (ty * 8) + ly);
                return (c, c, c);
            }, 8);
        });

        MacroMosaic donor = MacroMinimapMatcher.BuildMosaicFromReader((tx, ty) =>
        {
            if (tx is < 12 or > 27 || ty is < 12 or > 27)
                return null;
            return MakeTilePng((lx, ly) =>
            {
                byte c = Pattern((tx * 8) + lx + shiftX, (ty * 8) + ly + shiftY);
                return (c, c, c);
            }, 8);
        });

        MacroMatchOptions options = new(MinR: 0.90f, WindowTiles: [4], MaxRegions: 4);
        IReadOnlyList<MacroMatchCandidate> candidates =
            MacroMinimapMatcher.FindCandidates(dev, donor, "SyntheticDonor", "301", "synthetic-301", options);

        Assert.NotEmpty(candidates);
        MacroMatchCandidate best = candidates[0];
        // donor(x,y) = Pattern(x + shiftX, y + shiftY), so donor_px = dev_px - shift.
        Assert.Equal(-shiftX / 8.0, best.OffsetXTiles, 3);
        Assert.Equal(-shiftY / 8.0, best.OffsetYTiles, 3);
        Assert.NotEqual(0, best.DevPixelX % 8);
        Assert.True(best.Correlation > 0.95f, $"Expected near-perfect correlation, got {best.Correlation:F4}.");
    }

    [Fact]
    public void SelectNonOverlappingRegions_KeepsHighestCorrelationAndRejectsOverlaps()
    {
        MacroMatchCandidate a = new("Northrend", "301", "minimaps-all-301", 8, 0.72f, 2.5, 3.0, 80, 96, 100, 120, 500);
        MacroMatchCandidate b = new("Azeroth", "301", "minimaps-all-301", 8, 0.68f, 1.0, 1.0, 88, 104, 96, 112, 480); // overlaps a in dev
        MacroMatchCandidate c = new("Kalimdor", "053", "minimaps-all-053", 6, 0.61f, -3.0, 4.0, 240, 240, 216, 272, 300); // disjoint
        MacroMatchCandidate d = new("Northrend", "301", "minimaps-all-301", 4, 0.59f, 0.0, 0.0, 200, 200, 100, 120, 200); // overlaps a in donor

        IReadOnlyList<MacroRegion> regions = MacroMinimapMatcher.SelectNonOverlappingRegions([a, b, c, d], maxRegions: 10);

        Assert.Equal(2, regions.Count);
        Assert.Equal("Northrend", regions[0].DonorMap);
        Assert.Equal(0.72f, regions[0].Correlation);
        Assert.Equal(10, regions[0].DevTileMinX);
        Assert.Equal(17, regions[0].DevTileMaxX);
        Assert.Equal(12, regions[0].DevTileMinY);
        Assert.Equal(19, regions[0].DevTileMaxY);
        Assert.Equal("Kalimdor", regions[1].DonorMap);
        Assert.False(Overlaps(regions[0], regions[1]));
    }

    private static bool Overlaps(MacroRegion a, MacroRegion b) =>
        a.DevTileMinX <= b.DevTileMaxX && a.DevTileMaxX >= b.DevTileMinX &&
        a.DevTileMinY <= b.DevTileMaxY && a.DevTileMaxY >= b.DevTileMinY;

    [Fact]
    public void EnsureCanonicalDonorRoot_Rejects335_Allows301And053()
    {
        string root = Path.Combine(Path.GetTempPath(), "macro-restore-guard-" + Guid.NewGuid().ToString("N"));
        try
        {
            string dir301 = Path.Combine(root, "minimaps-all-301");
            string dir053 = Path.Combine(root, "minimaps-all-053");
            string dir335 = Path.Combine(root, "minimaps-all-335");
            string dir335Dotted = Path.Combine(root, "WoW335", "minimaps");
            foreach (string d in new[] { dir301, dir053, dir335, dir335Dotted })
                Directory.CreateDirectory(d);

            MacroRestoreCommand.EnsureCanonicalDonorRoot(dir301);
            MacroRestoreCommand.EnsureCanonicalDonorRoot(dir053);

            ArgumentException ex1 = Assert.Throws<ArgumentException>(() => MacroRestoreCommand.EnsureCanonicalDonorRoot(dir335));
            Assert.Contains("3.3.5", ex1.Message);
            ArgumentException ex2 = Assert.Throws<ArgumentException>(() => MacroRestoreCommand.EnsureCanonicalDonorRoot(dir335Dotted));
            Assert.Contains("3.3.5", ex2.Message);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void ParseAdtSourceOptions_RepeatableClientRootAndLooseRoot_EnforcesProvenanceGuard()
    {
        string root = Path.Combine(Path.GetTempPath(), "macro-restore-client-root-" + Guid.NewGuid().ToString("N"));
        try
        {
            string client301 = Path.Combine(root, "3.0.1.8303", "World of Warcraft");
            string client053 = Path.Combine(root, "0_5_3_3368", "World of Warcraft");
            string loose301 = Path.Combine(root, "loose-301");
            string forbidden335 = Path.Combine(root, "3.3.5a", "World of Warcraft");
            string forbiddenUnderscore = Path.Combine(root, "WoW_3_3_5", "client");
            string forbiddenDotted = Path.Combine(root, "WoW335", "client");
            foreach (string d in new[] { client301, client053, loose301, forbidden335, forbiddenUnderscore, forbiddenDotted })
                Directory.CreateDirectory(d);

            (IReadOnlyList<string> donorAdtRoots, IReadOnlyList<string> clientRoots) =
                MacroRestoreCommand.ParseAdtSourceOptions([
                    "--donor-adt-root", loose301,
                    "--client-root", client301,
                    "--client-root", client053,
                    "--apply",
                ]);
            Assert.Equal([loose301], donorAdtRoots);
            Assert.Equal([client301, client053], clientRoots);

            foreach (string forbidden in new[] { forbidden335, forbiddenUnderscore, forbiddenDotted })
            {
                ArgumentException ex = Assert.Throws<ArgumentException>(() =>
                    MacroRestoreCommand.ParseAdtSourceOptions(["--client-root", forbidden]));
                Assert.Contains("3.3.5", ex.Message);
            }

            Assert.Throws<DirectoryNotFoundException>(() =>
                MacroRestoreCommand.ParseAdtSourceOptions(["--client-root", Path.Combine(root, "missing-client")]));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void WriteManifestAndOverlay_EmitsExpectedFieldsAndPng()
    {
        string dir = Path.Combine(Path.GetTempPath(), "macro-restore-manifest-" + Guid.NewGuid().ToString("N"));
        try
        {
            Directory.CreateDirectory(dir);
            MacroRegion region = new(
                "Northrend", "301", "minimaps-all-301", 12, 0.540123f, 2.375, 16.0,
                19, 128, 38, 256, 2, 13, 16, 27, 4, 15, 32, 43, 2682);
            MacroMatchOptions options = new(0.50f, [4, 6, 8, 12], 24);
            string manifestPath = Path.Combine(dir, "macro-matches.json");
            string overlayPath = Path.Combine(dir, "macro-matches-overlay.png");

            MacroRestoreCommand.WriteManifest(
                manifestPath, "development", ["minimaps-all-301"], [region], options, applied: false);
            MacroMosaic dev = MacroMinimapMatcher.BuildMosaicFromReader((_, _) => null);
            MacroRestoreCommand.WriteOverlayPng(overlayPath, dev, [region]);

            using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(manifestPath));
            JsonElement root = doc.RootElement;
            Assert.False(root.GetProperty("applied").GetBoolean());
            Assert.Equal(1, root.GetProperty("region_count").GetInt32());
            Assert.Equal(0.5f, root.GetProperty("min_r").GetSingle());
            Assert.Equal(4, root.GetProperty("window_tiles").GetArrayLength());
            JsonElement row = root.GetProperty("regions")[0];
            Assert.Equal("Northrend", row.GetProperty("donor_map").GetString());
            Assert.Equal("301", row.GetProperty("donor_era").GetString());
            Assert.Equal(12, row.GetProperty("window_tiles").GetInt32());
            Assert.Equal(2.375, row.GetProperty("offset_tiles")[0].GetDouble(), 3);
            Assert.Equal(16.0, row.GetProperty("offset_tiles")[1].GetDouble(), 3);
            Assert.Equal(2682, row.GetProperty("valid_pixels").GetInt32());

            using Image<Rgba32> overlay = Image.Load<Rgba32>(overlayPath);
            Assert.Equal(512, overlay.Width);
            Assert.Equal(512, overlay.Height);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void ApplyCongealedRegions_CopiesRealAdtsVerbatimAndPaintsMccvOnMissingTiles()
    {
        string root = Path.Combine(Path.GetTempPath(), "macro-restore-apply-" + Guid.NewGuid().ToString("N"));
        try
        {
            string devMinimaps = Path.Combine(root, "World", "Textures", "Minimap");
            string devMaps = Path.Combine(root, "World", "Maps", "development");
            string donorDir = Path.Combine(root, "donor-301", "Northrend");
            string outDir = Path.Combine(root, "out");
            Directory.CreateDirectory(devMinimaps);
            Directory.CreateDirectory(devMaps);
            Directory.CreateDirectory(donorDir);

            LkAdtData MakeUntexturedAdt(int tx, int ty) => new()
            {
                MapName = "development",
                TileX = tx,
                TileY = ty,
                Chunks =
                [
                    new LkMcnkData
                    {
                        IndexX = 0,
                        IndexY = 0,
                        Heights = new float[145],
                        Normals = new byte[448],
                        PosX = 17066.6666667f - (ty * 533.3333333f),
                        PosY = 17066.6666667f - (tx * 533.3333333f),
                    },
                ],
            };

            byte[] realAdt = LkAdtWriter.Build(MakeUntexturedAdt(10, 10));
            File.WriteAllBytes(Path.Combine(devMaps, "development_10_10.adt"), realAdt);
            byte[] donorAdt = LkAdtWriter.Build(MakeUntexturedAdt(20, 18));
            File.WriteAllBytes(Path.Combine(donorDir, "Northrend_20_18.adt"), donorAdt);
            File.WriteAllBytes(Path.Combine(donorDir, "Northrend_20_18.png"), TexturedTile(3));

            string donorRoot = Path.Combine(root, "donor-301");
            MacroRegion realRegion = new("Northrend", "301", donorRoot, 1, 0.9f, 10, 8,
                80, 80, 160, 144, 10, 10, 10, 10, 20, 20, 18, 18, 64);
            MacroRegion missingRegion = new("Northrend", "301", donorRoot, 1, 0.8f, 8, 6,
                96, 96, 160, 144, 12, 12, 12, 12, 20, 20, 18, 18, 64);

            MacroRestoreCommand.ApplyResult result = MacroRestoreCommand.ApplyCongealedRegions(
                devMinimaps, [donorRoot], [donorRoot], outDir, [realRegion, missingRegion]);

            Assert.Equal(1, result.RealAdtsCopied);
            Assert.Equal(1, result.DonorTilesWritten);
            Assert.Equal(1, result.MccvPaintedTiles);
            Assert.Equal(1, result.SkippedRealTiles);
            Assert.Equal(0, result.SkippedMissingDonorAdts);

            string outMaps = Path.Combine(outDir, "World", "Maps", "development");
            Assert.Equal(realAdt, File.ReadAllBytes(Path.Combine(outMaps, "development_10_10.adt")));

            byte[] written = File.ReadAllBytes(Path.Combine(outMaps, "development_12_12.adt"));
            Assert.Contains("VCCM"u8, written); // chunk tokens are stored reversed in ADT files
            LkAdtData parsed = LkAdtReader.Read(written, null, null, 12, 12);
            LkMcnkData chunk = Assert.Single(parsed.Chunks);
            Assert.Equal(580, chunk.MccvColors?.Length);
            Assert.True((chunk.Flags & 0x40) != 0);
            Assert.Equal(17066.6666667f - (12 * 533.3333333f), chunk.PosX, 2);
            Assert.Equal(17066.6666667f - (12 * 533.3333333f), chunk.PosY, 2);
            Assert.True(File.Exists(Path.Combine(outDir, "World", "Textures", "Minimap", "development_12_12.png")));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }
}
