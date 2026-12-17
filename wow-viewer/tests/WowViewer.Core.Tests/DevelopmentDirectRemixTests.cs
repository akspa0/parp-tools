using System.Buffers.Binary;
using System.Text;
using System.Text.Json;
using Parquet;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;
using WowViewer.Core.Tests;
using WowViewer.Tool.Inspect;

/// <summary>
/// Epic 321 T012 (US3): the direct client → output path. Fixtures are a synthetic MPQ holding a
/// donor ADT and a synthetic PAINT1 dump; no real client root and no coarse index is read.
/// The fine-path guard asserts the writer source never references an archive reader.
/// </summary>
public sealed class DevelopmentDirectRemixTests
{
    private const string Spec = "321-epic-native-client-signal-path";
    private const string Build = "3.0.1.8303";
    private const string DonorMap = "Donor";
    private const string OutputMap = "northrend_prealpha";
    private const int TargetX = 5, TargetY = 7;

    // -- plan contract ----------------------------------------------------------

    [Fact]
    public void LoadPlan_AcceptsValidDirectRemixPlan()
    {
        DevelopmentDirectRemixSupport.DirectRemixPlan plan =
            DevelopmentDirectRemixSupport.LoadPlan(PlanJson(0));
        Assert.Equal(OutputMap, plan.MapName);
        Assert.Equal(TargetX, plan.TileX);
        Assert.Equal(TargetY, plan.TileY);
        Assert.Equal(Build, plan.Build);
        Assert.Equal(DonorMap, plan.Donor.Map);
        Assert.Equal(2, plan.Donor.TileX);
        Assert.Equal(0, plan.Donor.TileY);
        Assert.Equal(256, plan.Chunks.Count);
        Assert.Equal(256, plan.Sourced);
        Assert.Equal(0, plan.Holes);
        Assert.Equal("sourced", plan.Chunks[0].Verdict);
        Assert.Equal(15, plan.Chunks[255].Source!.ChunkY);
    }

    [Fact]
    public void LoadPlan_RejectsUnknownFieldAndBadCoverage()
    {
        string unknown = PlanJson(0).Replace("\"spec\":", "\"extra\": 1, \"spec\":");
        Assert.Contains("unknown field extra", Assert.Throws<InvalidDataException>(
            () => DevelopmentDirectRemixSupport.LoadPlan(unknown)).Message);

        string coverage = PlanJson(0).Replace("\"holes\":0", "\"holes\":1");
        Assert.Contains("partition 256", Assert.Throws<InvalidDataException>(
            () => DevelopmentDirectRemixSupport.LoadPlan(coverage)).Message);
    }

    [Fact]
    public void LoadPlan_RejectsSourceOutsideTheNamedDonorTile()
    {
        string json = PlanJson(0).Replace("\"tile_y\":0,\"chunk_x\"", "\"tile_y\":9,\"chunk_x\"");
        Assert.Contains("plan-level build/map/tile", Assert.Throws<InvalidDataException>(
            () => DevelopmentDirectRemixSupport.LoadPlan(json)).Message);
    }

    [Fact]
    public void LoadPlan_AcceptsMultiTilePlan()
    {
        DevelopmentDirectRemixSupport.DirectRemixPlan plan =
            DevelopmentDirectRemixSupport.LoadPlan(MultiPlanJson("CLIENT_ROOT", "PAINT_DIR", 2));
        Assert.True(plan.MultiTile);
        Assert.Equal(2, plan.Tiles.Count);
        Assert.Equal(5, plan.Tiles[0].TileX);
        Assert.Equal(7, plan.Tiles[0].TileY);
        Assert.Equal(6, plan.Tiles[1].TileX);
        Assert.Equal(7, plan.Tiles[1].TileY);
        Assert.Equal(3, plan.Tiles[1].Donor.TileX);
        Assert.Equal(256, plan.Tiles[1].Chunks.Count);
        Assert.Equal(512, plan.Tiles.Sum(t => t.Sourced));
    }

    // -- direct path ------------------------------------------------------------

    [Fact]
    public void Run_SyntheticMpqAndPaint_WritesValidAdtWithNativeAlpha()
    {
        string root = MpqArchiveCatalogTests.CreateTempDirectory();
        try
        {
            string planPath = CreateFixture(root, holes: 0, alphaByte: 0x80);
            string outDir = Path.Combine(root, "out");

            Assert.Equal(0, DevelopmentDirectRemixSupport.Run(["--plan", planPath, "--out", outDir]));

            string adtPath = Path.Combine(
                outDir, "World", "Maps", OutputMap, $"{OutputMap}_{TargetX}_{TargetY}.adt");
            Assert.True(File.Exists(adtPath));

            AdtValidateReport report = AdtValidateSupport.Validate(adtPath);
            Assert.Equal(1, report.Passed);
            Assert.Equal(0, report.Failed);

            // The native PAINT1 layer stack and 64x64 alpha reached the output, not a placeholder.
            LkAdtData written = LkAdtReader.Read(File.ReadAllBytes(adtPath), null, null, TargetX, TargetY);
            Assert.Equal(256, written.Chunks.Count);
            Assert.Equal(2, written.Chunks[0].NLayers);
            Assert.Equal(4096, written.Chunks[0].AlphaMapData?.Length);
            Assert.Contains(written.Chunks[0].AlphaMapData!, b => b == 0x80);

            Assert.True(File.Exists(Path.Combine(outDir, $"{OutputMap}.wdt")));
            Assert.True(File.Exists(Path.Combine(outDir, $"{OutputMap}.wdl")));
            string manifest = Path.Combine(outDir, "manifest.parquet");
            Assert.True(File.Exists(manifest));
            using FileStream stream = File.OpenRead(manifest);
            using ParquetReader reader = ParquetReader.CreateAsync(stream).GetAwaiter().GetResult();
            using ParquetRowGroupReader group = reader.OpenRowGroupReader(0);
            Assert.Equal(257, (int)group.RowCount); // one tile row + 256 chunk rows
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void Run_HolesStayFlatAndAreRecordedInManifest()
    {
        string root = MpqArchiveCatalogTests.CreateTempDirectory();
        try
        {
            string planPath = CreateFixture(root, holes: 3, alphaByte: 0x40);
            string outDir = Path.Combine(root, "out");

            Assert.Equal(0, DevelopmentDirectRemixSupport.Run(["--plan", planPath, "--out", outDir]));

            string adtPath = Path.Combine(
                outDir, "World", "Maps", OutputMap, $"{OutputMap}_{TargetX}_{TargetY}.adt");
            LkAdtData written = LkAdtReader.Read(File.ReadAllBytes(adtPath), null, null, TargetX, TargetY);
            Assert.Equal(0, written.Chunks[255].NLayers);
            Assert.Null(written.Chunks[255].AlphaMapData);
            Assert.All(written.Chunks[255].Heights, h => Assert.Equal(0f, h));
            Assert.Equal(2, written.Chunks[0].NLayers);
            Assert.Equal(1, AdtValidateSupport.Validate(adtPath).Passed);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void Run_TwoRunsAreByteIdentical()
    {
        string root = MpqArchiveCatalogTests.CreateTempDirectory();
        try
        {
            string planPath = CreateFixture(root, holes: 2, alphaByte: 0x33);
            string outA = Path.Combine(root, "out-a");
            string outB = Path.Combine(root, "out-b");
            Assert.Equal(0, DevelopmentDirectRemixSupport.Run(["--plan", planPath, "--out", outA]));
            Assert.Equal(0, DevelopmentDirectRemixSupport.Run(["--plan", planPath, "--out", outB]));

            foreach (string relative in new[]
            {
                $@"World\Maps\{OutputMap}\{OutputMap}_{TargetX}_{TargetY}.adt",
                $"{OutputMap}.wdt", $"{OutputMap}.wdl", "manifest.parquet",
            })
            {
                string name = relative.Replace('\\', Path.DirectorySeparatorChar);
                Assert.Equal(
                    File.ReadAllBytes(Path.Combine(outA, name)),
                    File.ReadAllBytes(Path.Combine(outB, name)));
            }
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void Run_MultiTilePlan_WritesAllTilesAndIsDeterministic()
    {
        string root = MpqArchiveCatalogTests.CreateTempDirectory();
        try
        {
            string planPath = CreateMultiFixture(root, 2);
            string outA = Path.Combine(root, "out-a");
            string outB = Path.Combine(root, "out-b");

            Assert.Equal(0, DevelopmentDirectRemixSupport.Run(["--plan", planPath, "--out", outA]));
            Assert.Equal(0, DevelopmentDirectRemixSupport.Run(["--plan", planPath, "--out", outB]));

            string adtDir = Path.Combine(outA, "World", "Maps", OutputMap);
            foreach ((int x, int y) in new[] { (5, 7), (6, 7) })
            {
                string adtPath = Path.Combine(adtDir, $"{OutputMap}_{x}_{y}.adt");
                Assert.True(File.Exists(adtPath));
                AdtValidateReport report = AdtValidateSupport.Validate(adtPath);
                Assert.Equal(1, report.Passed);
                Assert.Equal(0, report.Failed);
            }

            WdtSummary wdt = WdtSummaryReader.Read(Path.Combine(outA, $"{OutputMap}.wdt"));
            Assert.Equal(2, wdt.TilesWithData);
            Assert.Equal(2, wdt.MainFlags.CellsWithHasAdt);

            string manifest = Path.Combine(outA, "manifest.parquet");
            using (FileStream stream = File.OpenRead(manifest))
            using (ParquetReader reader = ParquetReader.CreateAsync(stream).GetAwaiter().GetResult())
            using (ParquetRowGroupReader group = reader.OpenRowGroupReader(0))
                Assert.Equal(2 * 257, (int)group.RowCount); // N tile rows + N*256 chunk rows

            foreach (string relative in new[]
            {
                $@"World\Maps\{OutputMap}\{OutputMap}_5_7.adt",
                $@"World\Maps\{OutputMap}\{OutputMap}_6_7.adt",
                $"{OutputMap}.wdt", $"{OutputMap}.wdl", "manifest.parquet",
            })
            {
                string name = relative.Replace('\\', Path.DirectorySeparatorChar);
                Assert.Equal(
                    File.ReadAllBytes(Path.Combine(outA, name)),
                    File.ReadAllBytes(Path.Combine(outB, name)));
            }
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void Run_MissingDonorAdt_IsNamedSkip()
    {
        string root = MpqArchiveCatalogTests.CreateTempDirectory();
        try
        {
            string clientRoot = Path.Combine(root, "client");
            Directory.CreateDirectory(clientRoot);
            string paintDir = Path.Combine(root, "paint");
            Directory.CreateDirectory(paintDir);
            WritePaint(Path.Combine(paintDir, $"{DonorMap}_2_0_paint.bin"), 2, 0, 0x80);
            string planPath = Path.Combine(root, "plan.json");
            File.WriteAllText(planPath, PlanJson(0, clientRoot, paintDir));

            Assert.Equal(2, DevelopmentDirectRemixSupport.Run(
                ["--plan", planPath, "--out", Path.Combine(root, "out")]));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    // -- fine-path guard --------------------------------------------------------

    [Fact]
    public void FinePath_NeverReferencesACoarseIndexOrArchiveReader()
    {
        string source = File.ReadAllText(Path.Combine(
            GetWowViewerRoot(), "tools", "inspect", "WowViewer.Tool.Inspect",
            "DevelopmentDirectRemixSupport.cs"));
        foreach (string forbidden in new[]
        {
            "DonorArchiveReader", "ReadChunkSignal", "ReadSignal", "alpha_256",
            "NativeMpqService", "\"--archive\"",
        })
        {
            Assert.DoesNotContain(forbidden, source);
        }

        // The command surface itself has no archive option: passing one is a contract error.
        (_, _, string? error) = DevelopmentDirectRemixSupport.ParseArguments(["--archive", "somewhere"]);
        Assert.Contains("unknown option --archive", error);
    }

    // -- fixtures ---------------------------------------------------------------

    private static string CreateFixture(string root, int holes, byte alphaByte)
    {
        string clientRoot = Path.Combine(root, "client");
        Directory.CreateDirectory(clientRoot);
        string paintDir = Path.Combine(root, "paint");
        Directory.CreateDirectory(paintDir);

        MpqArchiveCatalogTests.CreateMpqArchive(
            Path.Combine(clientRoot, "common.mpq"),
            new MpqArchiveCatalogTests.MpqEntry(
                $@"World\Maps\{DonorMap}\{DonorMap}_2_0.adt", BuildDonorAdt()));
        WritePaint(Path.Combine(paintDir, $"{DonorMap}_2_0_paint.bin"), 2, 0, alphaByte);

        string planPath = Path.Combine(root, "plan.json");
        File.WriteAllText(planPath, PlanJson(holes, clientRoot, paintDir));
        return planPath;
    }

    private static byte[] BuildDonorAdt(int tileX = 2, int tileY = 0)
    {
        LkAdtData blank = BlankAdtFactory.CreateBlank(DonorMap, tileX, tileY);
        var donor = new LkAdtData
        {
            MapName = DonorMap,
            TileX = tileX,
            TileY = tileY,
            TextureNames = ["a.blp", "b.blp"],
            ModelNames = blank.ModelNames,
            WorldModelNames = blank.WorldModelNames,
            ModelPlacements = blank.ModelPlacements,
            WorldModelPlacements = blank.WorldModelPlacements,
            MhdrFlags = blank.MhdrFlags,
            MfboFlightBounds = blank.MfboFlightBounds,
            Chunks = blank.Chunks,
        };
        return LkAdtWriter.Build(donor);
    }

    private static void WritePaint(string path, int tileX, int tileY, byte alphaByte)
    {
        using var buffer = new MemoryStream();
        using (var writer = new BinaryWriter(buffer, Encoding.UTF8, leaveOpen: true))
        {
            writer.Write(Encoding.ASCII.GetBytes("PAINT1"));
            writer.Write(tileX);
            writer.Write(tileY);
            writer.Write(256);
            for (int chunk = 0; chunk < 256; chunk++)
            {
                writer.Write(2); // layer 0 (opaque base) + layer 1 (native alpha)
                writer.Write(0); writer.Write(0); writer.Write(0); writer.Write(0);
                writer.Write(new byte[4096]);
                writer.Write(1); writer.Write(0x100); writer.Write(0); writer.Write(0);
                writer.Write(Enumerable.Repeat(alphaByte, 4096).ToArray());
            }
        }

        File.WriteAllBytes(path, buffer.ToArray());
    }

    private static string PlanJson(int holes, string? clientRoot = null, string? paintDir = null)
    {
        var chunks = new List<object>(256);
        for (int i = 0; i < 256; i++)
        {
            if (i >= 256 - holes)
            {
                chunks.Add(new { verdict = "hole", hole_reason = "no_candidate" });
                continue;
            }

            chunks.Add(new
            {
                verdict = "sourced",
                source = new
                {
                    build = Build, map = DonorMap, tile_x = 2, tile_y = 0,
                    chunk_x = i % 16, chunk_y = i / 16,
                },
            });
        }

        return JsonSerializer.Serialize(new
        {
            spec = "321-epic-native-client-signal-path",
            map_name = "northrend_prealpha",
            tile_x = 5,
            tile_y = 7,
            client_root = clientRoot ?? "CLIENT_ROOT",
            build = Build,
            donor = new { map = DonorMap, tile_x = 2, tile_y = 0 },
            paint_dir = paintDir ?? "PAINT_DIR",
            chunks,
            coverage = new { sourced = 256 - holes, holes },
        });
    }

    private static string CreateMultiFixture(string root, int tileCount)
    {
        string clientRoot = Path.Combine(root, "client");
        Directory.CreateDirectory(clientRoot);
        string paintDir = Path.Combine(root, "paint");
        Directory.CreateDirectory(paintDir);

        var entries = new List<MpqArchiveCatalogTests.MpqEntry>(tileCount);
        for (int i = 0; i < tileCount; i++)
        {
            int donorX = 2 + i;
            entries.Add(new MpqArchiveCatalogTests.MpqEntry(
                $@"World\Maps\{DonorMap}\{DonorMap}_{donorX}_0.adt",
                BuildDonorAdt(donorX, 0)));
            WritePaint(Path.Combine(paintDir, $"{DonorMap}_{donorX}_0_paint.bin"), donorX, 0, 0x80);
        }
        MpqArchiveCatalogTests.CreateMpqArchive(
            Path.Combine(clientRoot, "common.mpq"), entries.ToArray());

        string planPath = Path.Combine(root, "plan.json");
        File.WriteAllText(planPath, MultiPlanJson(clientRoot, paintDir, tileCount));
        return planPath;
    }

    private static string MultiPlanJson(string? clientRoot, string? paintDir, int tileCount)
    {
        var tiles = new List<object>(tileCount);
        for (int i = 0; i < tileCount; i++)
        {
            int donorX = 2 + i;
            var chunks = new List<object>(256);
            for (int c = 0; c < 256; c++)
            {
                chunks.Add(new
                {
                    verdict = "sourced",
                    source = new
                    {
                        build = Build, map = DonorMap, tile_x = donorX, tile_y = 0,
                        chunk_x = c % 16, chunk_y = c / 16,
                    },
                });
            }
            tiles.Add(new
            {
                tile_x = 5 + i,
                tile_y = 7,
                donor = new { map = DonorMap, tile_x = donorX, tile_y = 0 },
                chunks,
                coverage = new { sourced = 256, holes = 0 },
            });
        }

        return JsonSerializer.Serialize(new
        {
            spec = Spec,
            map_name = OutputMap,
            client_root = clientRoot ?? "CLIENT_ROOT",
            build = Build,
            paint_dir = paintDir ?? "PAINT_DIR",
            tiles,
        });
    }

    private static string GetWowViewerRoot()
    {
        DirectoryInfo? current = new(AppContext.BaseDirectory);
        while (current is not null)
        {
            if (File.Exists(Path.Combine(current.FullName, "WowViewer.slnx")))
                return current.FullName;
            current = current.Parent;
        }

        throw new DirectoryNotFoundException("Could not locate the wow-viewer repository root.");
    }
}
