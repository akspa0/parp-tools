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
            int v = 128 + (int)(70 * MathF.Sin((x + (seed * 64)) * 0.012f) * MathF.Cos((y + (seed * 192)) * 0.010f))
                + (((x / 64) + (y / 64) + seed) % 2 == 0 ? 28 : -28);
            byte c = (byte)Math.Clamp(v, 0, 255);
            return (c, c, c);
        }, size);

    [Fact]
    public void EffectiveWindowTiles_DefaultsToLargeWindows_AllowsExplicitOverride()
    {
        MacroMatchOptions defaults = new();
        Assert.Equal([8, 12], defaults.EffectiveWindowTiles);

        MacroMatchOptions overridden = new(WindowTiles: [4, 6]);
        Assert.Equal([4, 6], overridden.EffectiveWindowTiles);
    }

    [Fact]
    public void StructuralFeature_RejectsColorMatchWithMisalignedEdges()
    {
        const int side = 64;
        float[] devLum = new float[side * side];
        float[] donorLum = new float[side * side];
        for (int y = 0; y < side; y++)
        {
            for (int x = 0; x < side; x++)
            {
                float ramp = 100f + (x * 1.5f);
                // Identical luminance trend and identical dark feature, placed at different
                // locations: raw luminance correlates strongly, edge geometry does not.
                bool devBlob = x is >= 12 and < 20 && y is >= 12 and < 20;
                bool donorBlob = x is >= 44 and < 52 && y is >= 44 and < 52;
                devLum[(y * side) + x] = ramp - (devBlob ? 60f : 0f);
                donorLum[(y * side) + x] = ramp - (donorBlob ? 60f : 0f);
            }
        }

        byte[] valid = new byte[side * side];
        Array.Fill(valid, (byte)1);
        MacroMosaic dev = new(8, 8, devLum, MacroMinimapMatcher.ComputeStructuralFeature(devLum, side),
            valid, new bool[64], 64, 0, 7, 0, 7);
        MacroMosaic donor = new(8, 8, donorLum, MacroMinimapMatcher.ComputeStructuralFeature(donorLum, side),
            valid, new bool[64], 64, 0, 7, 0, 7);

        float rawR = MacroMinimapMatcher.MaskedNcc(
            new MacroMosaic(8, 8, devLum, devLum, valid, new bool[64], 64, 0, 7, 0, 7),
            donorLum, valid, side, 0, 0, 0.75f, side * side, out _);
        float structuralR = MacroMinimapMatcher.MaskedNcc(
            dev, donor.Feature, valid, side, 0, 0, 0.75f, side * side, out _);

        Assert.True(rawR > 0.80f, $"Expected raw luminance to correlate, got {rawR:F4}.");
        Assert.True(structuralR < 0.30f, $"Expected structural correlation to stay low, got {structuralR:F4}.");
    }

    [Fact]
    public void BuildMosaicFromReader_RejectsTextUiAndDarkUniformTiles_KeepsTexturedSnow()
    {
        byte[] snow = MakeTilePng((x, y) =>
        {
            int v = 220 + (int)(10 * MathF.Sin(x * 0.08f) * MathF.Cos(y * 0.07f));
            byte c = (byte)Math.Clamp(v, 0, 255);
            return (c, c, c);
        });
        // Near-white background with bold dark text strokes (high local edge density).
        byte[] textUi = MakeTilePng((x, y) =>
        {
            bool stroke = (x / 24) % 2 == 0 && (y / 48) % 2 == 0 && (x % 24) < 14;
            byte c = stroke ? (byte)40 : (byte)250;
            return (c, c, c);
        });
        byte[] darkUniform = FlatTile(30);

        MacroMosaic mosaic = MacroMinimapMatcher.BuildMosaicFromReader((x, y) => (x, y) switch
        {
            (10, 10) => snow,
            (20, 20) => textUi,
            (30, 30) => darkUniform,
            _ => null,
        });

        int CountValid(int tx, int ty)
        {
            int count = 0;
            for (int py = 0; py < 8; py++)
            {
                for (int px = 0; px < 8; px++)
                    count += mosaic.Validity[(((ty * 8) + py) * 512) + ((tx * 8) + px)];
            }
            return count;
        }

        Assert.True(CountValid(10, 10) >= 30, $"Textured snow should stay valid, got {CountValid(10, 10)}/36 interior px.");
        Assert.Equal(0, CountValid(20, 20));
        Assert.Equal(0, CountValid(30, 30));
    }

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
        // Validity is restricted to tile interiors (6x6 at 8 px/tile) so tile-boundary
        // discontinuities never masquerade as terrain edges; flat/blank tiles are fully rejected.
        int snowValid = 0, flatValid = 0, blackValid = 0;
        for (int py = 0; py < 8; py++)
        {
            for (int px = 0; px < 8; px++)
            {
                snowValid += mosaic.Validity[((10 * 8 + py) * 512) + (10 * 8 + px)];
                flatValid += mosaic.Validity[((20 * 8 + py) * 512) + (20 * 8 + px)];
                blackValid += mosaic.Validity[((30 * 8 + py) * 512) + (30 * 8 + px)];
            }
        }
        Assert.True(snowValid >= 30, $"Expected textured snow to remain valid, got {snowValid}/36 interior px.");
        Assert.Equal(0, flatValid);
        Assert.Equal(0, blackValid);
        Assert.Equal(10, mosaic.MinTileX);
        Assert.Equal(10, mosaic.MaxTileX);
        Assert.Equal(10, mosaic.MinTileY);
        Assert.Equal(10, mosaic.MaxTileY);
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
            int v = 128 + (int)(55 * MathF.Sin(x * 0.012f) * MathF.Cos(y * 0.010f))
                + (((x / 64) + (y / 64)) % 2 == 0 ? 22 : -22);
            // Unique aperiodic landmark breaks the periodic texture's offset ambiguity.
            if (x is >= 96 and < 160 && y is >= 128 and < 192)
                v -= 65;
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
    public void FindCandidates_RecoversSyntheticShiftedAndMirroredPatch()
    {
        // Aperiodic texture with a unique dark landmark; development samples Pattern(x, y).
        static byte Pattern(int x, int y)
        {
            int v = 128 + (int)(55 * MathF.Sin(x * 0.012f) * MathF.Cos(y * 0.010f))
                + (((x / 64) + (y / 64)) % 2 == 0 ? 22 : -22);
            if (x is >= 96 and < 160 && y is >= 128 and < 192)
                v -= 65;
            return (byte)Math.Clamp(v, 0, 255);
        }

        MacroMosaic dev = MacroMinimapMatcher.BuildMosaicFromReader((tx, ty) =>
        {
            if (tx is < 8 or > 27 || ty is < 8 or > 27)
                return null;
            return MakeTilePng((lx, ly) =>
            {
                byte c = Pattern((tx * 8) + lx, (ty * 8) + ly);
                return (c, c, c);
            }, 8);
        });

        // Each case builds a donor containing a reflected copy of the development landmark;
        // donor window (176, 168), W=4 tiles, maps to dev patch (124, 136) => offset (6.5, 4.0).
        (MirrorMode Mirror, Func<int, int, (int X, int Y)> DonorToDev, double OffsetX, double OffsetY)[] cases =
        [
            (MirrorMode.FlipX, (x, y) => (331 - x, y - 32), 6.5, 4.0),
            (MirrorMode.FlipY, (x, y) => (x - 52, 335 - y), 6.5, 4.0),
            (MirrorMode.Rotate180, (x, y) => (331 - x, 335 - y), 6.5, 4.0),
        ];

        foreach ((MirrorMode mirror, Func<int, int, (int X, int Y)> donorToDev, double offsetX, double offsetY) in cases)
        {
            MacroMosaic donor = MacroMinimapMatcher.BuildMosaicFromReader((tx, ty) =>
            {
                if (tx is < 12 or > 29 || ty is < 12 or > 29)
                    return null;
                return MakeTilePng((lx, ly) =>
                {
                    (int sx, int sy) = donorToDev((tx * 8) + lx, (ty * 8) + ly);
                    byte c = Pattern(sx, sy);
                    return (c, c, c);
                }, 8);
            });

            MacroMatchOptions mirrored = new(MinR: 0.90f, WindowTiles: [4], MaxRegions: 4,
                MirrorModes: [mirror]);
            IReadOnlyList<MacroMatchCandidate> candidates =
                MacroMinimapMatcher.FindCandidates(dev, donor, "SyntheticDonor", "301", "synthetic-301", mirrored);

            Assert.NotEmpty(candidates);
            // The synthetic field is periodic, so several donor windows align exactly; at least
            // one candidate must recover the shifted+reflected patch at the expected offset.
            bool recovered = candidates.Any(c => c.Mirror == mirror &&
                Math.Abs(c.OffsetXTiles - offsetX) < 0.01 &&
                Math.Abs(c.OffsetYTiles - offsetY) < 0.01 &&
                c.Correlation > 0.95f);
            Assert.True(recovered,
                $"Expected near-perfect {mirror} match at offset ({offsetX},{offsetY}). Top: " +
                string.Join(" | ", candidates.Take(8).Select(c =>
                    $"r={c.Correlation:F3} off=({c.OffsetXTiles},{c.OffsetYTiles}) donor=({c.DonorPixelX},{c.DonorPixelY})")));
            Assert.All(candidates, c => Assert.Equal(mirror, c.Mirror));
        }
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
    public void ParseMirrorModes_DefaultsToAllFourAndAcceptsExplicitList()
    {
        Assert.Equal([MirrorMode.None, MirrorMode.FlipX, MirrorMode.FlipY, MirrorMode.Rotate180],
            MacroRestoreCommand.ParseMirrorModes(null));
        Assert.Equal([MirrorMode.FlipX, MirrorMode.Rotate180],
            MacroRestoreCommand.ParseMirrorModes("flipx,rot180"));
        Assert.Throws<ArgumentException>(() => MacroRestoreCommand.ParseMirrorModes("flipz"));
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
                19, 128, 38, 256, 2, 13, 16, 27, 4, 15, 32, 43, 2682, MirrorMode.FlipX);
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
            Assert.Equal(["none", "flipx", "flipy", "rot180"],
                root.GetProperty("mirror_modes").EnumerateArray().Select(e => e.GetString()!).ToArray());
            JsonElement row = root.GetProperty("regions")[0];
            Assert.Equal("Northrend", row.GetProperty("donor_map").GetString());
            Assert.Equal("301", row.GetProperty("donor_era").GetString());
            Assert.Equal("flipx", row.GetProperty("mirror_mode").GetString());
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
    public void WritePairSheetPng_EmitsSideBySideDevAndDonorPatchesFromActualPngs()
    {
        string dir = Path.Combine(Path.GetTempPath(), "macro-restore-pairs-" + Guid.NewGuid().ToString("N"));
        try
        {
            string devDir = Path.Combine(dir, "dev");
            string donorDir = Path.Combine(dir, "donor-301", "Northrend");
            Directory.CreateDirectory(devDir);
            Directory.CreateDirectory(donorDir);

            byte[] red = MakeTilePng((_, _) => (210, 40, 40), 256);
            byte[] green = MakeTilePng((_, _) => (40, 210, 40), 256);
            for (int ty = 0; ty < 8; ty++)
            {
                for (int tx = 0; tx < 8; tx++)
                    File.WriteAllBytes(Path.Combine(devDir, $"development_{tx}_{ty}.png"), red);
            }
            // Donor patch starts at (19, 128) mosaic px = (608, 4096) source px, spanning
            // tiles x=2..10, y=16..23.
            for (int ty = 16; ty < 24; ty++)
            {
                for (int tx = 2; tx <= 10; tx++)
                    File.WriteAllBytes(Path.Combine(donorDir, $"Northrend_{tx}_{ty}.png"), green);
            }

            MacroRegion region = new("Northrend", "301", Path.Combine(dir, "donor-301"), 8, 0.612f,
                2.375, 16.0, 0, 0, 19, 128, 0, 7, 0, 7, 2, 9, 16, 23, 4096);
            string pairsPath = Path.Combine(dir, "macro-match-pairs.png");
            MacroRestoreCommand.WritePairSheetPng(pairsPath, devDir, [Path.Combine(dir, "donor-301")], [region]);

            using Image<Rgba32> sheet = Image.Load<Rgba32>(pairsPath);
            Assert.Equal(360 + (256 * 2) + (8 * 3), sheet.Width);
            Assert.Equal(28 + 256 + 8 + 8, sheet.Height);
            Rgba32 devPixel = sheet[360 + 128, 28 + 128];
            Rgba32 donorPixel = sheet[360 + 256 + 8 + 128, 28 + 128];
            Assert.True(devPixel.R > 180 && devPixel.G < 80, $"Expected dev red patch, got {devPixel}.");
            Assert.True(donorPixel.G > 180 && donorPixel.R < 80, $"Expected donor green patch, got {donorPixel}.");
            // Label column contains yellow glyph pixels.
            bool hasLabel = false;
            for (int y = 28; y < 28 + 120 && !hasLabel; y++)
            {
                for (int x = 8; x < 350; x++)
                {
                    Rgba32 p = sheet[x, y];
                    if (p.R > 200 && p.G > 180 && p.B < 140)
                    {
                        hasLabel = true;
                        break;
                    }
                }
            }
            Assert.True(hasLabel, "Expected map/era/r/offset labels in the pair sheet.");
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void WritePairSheetPng_LabelsAndReflectsMirroredDonorPatch()
    {
        string dir = Path.Combine(Path.GetTempPath(), "macro-restore-pairs-mirror-" + Guid.NewGuid().ToString("N"));
        try
        {
            string devDir = Path.Combine(dir, "dev");
            string donorRoot = Path.Combine(dir, "donor-301");
            string donorDir = Path.Combine(donorRoot, "Northrend");
            Directory.CreateDirectory(devDir);
            Directory.CreateDirectory(donorDir);

            byte[] blue = MakeTilePng((_, _) => (40, 40, 210), 256);
            byte[] split = MakeTilePng((x, _) => x < 128 ? ((byte)210, (byte)40, (byte)40) : ((byte)40, (byte)210, (byte)40), 256);
            File.WriteAllBytes(Path.Combine(devDir, "development_0_0.png"), blue);
            File.WriteAllBytes(Path.Combine(donorDir, "Northrend_0_0.png"), split);

            MacroRegion region = new("Northrend", "301", donorRoot, 1, 0.77f, 0, 0,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 256, MirrorMode.FlipX);
            string pairsPath = Path.Combine(dir, "macro-match-pairs.png");
            MacroRestoreCommand.WritePairSheetPng(pairsPath, devDir, [donorRoot], [region]);

            using Image<Rgba32> sheet = Image.Load<Rgba32>(pairsPath);
            int donorX = 360 + 256 + 8;
            Rgba32 left = sheet[donorX + 64, 28 + 128];
            Rgba32 right = sheet[donorX + 192, 28 + 128];
            Assert.True(left.G > 180 && left.R < 80, $"Expected FlipX to move green to the left, got {left}.");
            Assert.True(right.R > 180 && right.G < 80, $"Expected FlipX to move red to the right, got {right}.");
            bool hasMirrorLabel = false;
            for (int y = 28 + 128; y < 28 + 144 && !hasMirrorLabel; y++)
            {
                for (int x = 8; x < 350; x++)
                {
                    Rgba32 p = sheet[x, y];
                    if (p.R > 200 && p.G > 180 && p.B < 140)
                    {
                        hasMirrorLabel = true;
                        break;
                    }
                }
            }
            Assert.True(hasMirrorLabel, "Expected MIRROR=FLIPX label in the pair sheet.");
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void MirrorHelpers_ReflectTileCoordinatesAndRgbPixels()
    {
        MacroRegion region = new("Northrend", "301", "minimaps-all-301", 4, 0.8f, 0, 0,
            80, 80, 160, 160, 10, 13, 10, 13, 20, 23, 20, 23, 256, MirrorMode.FlipX);
        MacroRestoreCommand.TransformDonorTileCoordinate(region, 10, 11, out int x, out int y);
        Assert.Equal(23, x);
        Assert.Equal(21, y);

        // 2x2 RGB tile: TL=red, TR=green, BL=blue, BR=white.
        byte[] rgb =
        [
            210, 40, 40, 40, 210, 40,
            40, 40, 210, 220, 220, 220,
        ];
        Assert.Equal([40, 210, 40, 210, 40, 40, 220, 220, 220, 40, 40, 210],
            MacroRestoreCommand.ApplyMirrorToRgb(rgb, 2, 2, MirrorMode.FlipX));
        Assert.Equal([40, 40, 210, 220, 220, 220, 210, 40, 40, 40, 210, 40],
            MacroRestoreCommand.ApplyMirrorToRgb(rgb, 2, 2, MirrorMode.FlipY));
        Assert.Equal([220, 220, 220, 40, 40, 210, 40, 210, 40, 210, 40, 40],
            MacroRestoreCommand.ApplyMirrorToRgb(rgb, 2, 2, MirrorMode.Rotate180));
    }

    [Fact]
    public void ApplyCongealedRegions_MirroredRegionWritesReflectedMinimapAndSkipsDonorAdt()
    {
        string root = Path.Combine(Path.GetTempPath(), "macro-restore-apply-mirror-" + Guid.NewGuid().ToString("N"));
        try
        {
            string devMinimaps = Path.Combine(root, "World", "Textures", "Minimap");
            string devMaps = Path.Combine(root, "World", "Maps", "development");
            string donorRoot = Path.Combine(root, "donor-301");
            string donorDir = Path.Combine(donorRoot, "Northrend");
            string outDir = Path.Combine(root, "out");
            Directory.CreateDirectory(devMinimaps);
            Directory.CreateDirectory(devMaps);
            Directory.CreateDirectory(donorDir);

            // Window 2 tiles wide starting at donor tile (20,18); dev (12,12) is local (0,0)
            // so FlipX maps it to donor tile (21,18).
            byte[] split = MakeTilePng((x, _) => x < 128 ? ((byte)210, (byte)40, (byte)40) : ((byte)40, (byte)210, (byte)40), 256);
            File.WriteAllBytes(Path.Combine(donorDir, "Northrend_21_18.png"), split);
            File.WriteAllBytes(Path.Combine(donorDir, "Northrend_21_18.adt"),
                LkAdtWriter.Build(new LkAdtData { MapName = "Northrend", TileX = 21, TileY = 18, Chunks = [] }));

            MacroRegion region = new("Northrend", "301", donorRoot, 2, 0.8f, 8, 0,
                96, 96, 160, 144, 12, 13, 12, 13, 20, 21, 18, 19, 256, MirrorMode.FlipX);
            MacroRestoreCommand.ApplyResult result = MacroRestoreCommand.ApplyCongealedRegions(
                devMinimaps, [donorRoot], [donorRoot], outDir, [region]);

            Assert.Equal(0, result.DonorTilesWritten);
            Assert.Equal(4, result.SkippedMirroredDonorAdts);
            Assert.False(File.Exists(Path.Combine(outDir, "World", "Maps", "development", "development_12_12.adt")));
            string outPng = Path.Combine(outDir, "World", "Textures", "Minimap", "development_12_12.png");
            Assert.True(File.Exists(outPng));
            using Image<Rgba32> image = Image.Load<Rgba32>(outPng);
            Assert.True(image[64, 128].G > 180 && image[64, 128].R < 80);
            Assert.True(image[192, 128].R > 180 && image[192, 128].G < 80);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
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
