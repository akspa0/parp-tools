using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;
using WowViewer.Core.Tests;
using WowViewer.Tool.Inspect;

/// <summary>
/// Spec 319 US2 (T020): stitch-plan contract validation, 256-chunk coverage, byte-copy
/// identity and two-run determinism. Fixtures are synthetic (a tiny zarr archive + chunk-dump
/// under the test output dir); no client MPQ or real archive is read.
/// </summary>
public sealed class DevelopmentChunkStitchTests
{
    private const string Spec = "319-northrend-prealpha-remix";

    // -- plan contract ----------------------------------------------------------

    [Fact]
    public void LoadPlan_AcceptsValidChunkStitchPlan()
    {
        string json = ChunkStitchPlanJson(sourced: 254, holes: 2);
        DevelopmentChunkStitchSupport.StitchPlanModel plan = DevelopmentChunkStitchSupport.LoadPlan(json);
        Assert.Equal("northrend_prealpha", plan.MapName);
        Assert.Equal(0.6, plan.ConsensusGate);
        Assert.Single(plan.Tiles);
        Assert.Equal("chunk-stitch", plan.Tiles[0].Mode);
        Assert.Equal(256, plan.Tiles[0].Chunks!.Count);
        Assert.Equal(254, plan.Tiles[0].Sourced);
        Assert.Equal(2, plan.Tiles[0].Holes);
        Assert.Equal("hole", plan.Tiles[0].Chunks![255].Verdict);
        Assert.Equal("no_candidate", plan.Tiles[0].Chunks![255].HoleReason);
    }

    [Fact]
    public void LoadPlan_AcceptsByteCopyPlan()
    {
        string json = ByteCopyPlanJson();
        DevelopmentChunkStitchSupport.StitchPlanModel plan = DevelopmentChunkStitchSupport.LoadPlan(json);
        Assert.Equal("byte-copy", plan.Tiles[0].Mode);
        Assert.Equal("Northrend", plan.Tiles[0].Donor!.Map);
        Assert.Equal(26, plan.Tiles[0].Donor!.TileX);
        Assert.Null(plan.Tiles[0].Chunks);
    }

    [Fact]
    public void LoadPlan_RejectsUnknownRootField()
    {
        string json = ChunkStitchPlanJson(254, 2).Replace("\"spec\":", "\"extra\": 1, \"spec\":");
        InvalidDataException error = Assert.Throws<InvalidDataException>(
            () => DevelopmentChunkStitchSupport.LoadPlan(json));
        Assert.Contains("unknown field extra", error.Message);
    }

    [Fact]
    public void LoadPlan_RejectsUnknownTileField()
    {
        string json = ChunkStitchPlanJson(254, 2).Replace("\"mode\":", "\"bogus\": true, \"mode\":");
        InvalidDataException error = Assert.Throws<InvalidDataException>(
            () => DevelopmentChunkStitchSupport.LoadPlan(json));
        Assert.Contains("unknown field bogus", error.Message);
    }

    [Fact]
    public void LoadPlan_RejectsUnknownChunkField()
    {
        string json = ChunkStitchPlanJson(254, 2).Replace("\"verdict\":", "\"mystery\": 0, \"verdict\":");
        InvalidDataException error = Assert.Throws<InvalidDataException>(
            () => DevelopmentChunkStitchSupport.LoadPlan(json));
        Assert.Contains("unknown field mystery", error.Message);
    }

    [Fact]
    public void LoadPlan_RejectsWrongChunkCount()
    {
        string json = ChunkStitchPlanJson(254, 2, chunkCount: 255);
        InvalidDataException error = Assert.Throws<InvalidDataException>(
            () => DevelopmentChunkStitchSupport.LoadPlan(json));
        Assert.Contains("256 chunk entries", error.Message);
    }

    [Fact]
    public void LoadPlan_RejectsByteCopyWithChunks()
    {
        string json = ByteCopyPlanJson().Replace(
            "\"coverage\":", "\"chunks\": [], \"coverage\":");
        InvalidDataException error = Assert.Throws<InvalidDataException>(
            () => DevelopmentChunkStitchSupport.LoadPlan(json));
        Assert.Contains("byte-copy tiles carry no chunk entries", error.Message);
    }

    [Fact]
    public void LoadPlan_RejectsChunkStitchWithDonor()
    {
        string json = ChunkStitchPlanJson(254, 2).Replace(
            "\"mode\":\"chunk-stitch\"",
            "\"mode\":\"chunk-stitch\",\"donor\":{\"rev\":\"r\",\"map\":\"m\",\"tile_x\":0,\"tile_y\":0}");
        InvalidDataException error = Assert.Throws<InvalidDataException>(
            () => DevelopmentChunkStitchSupport.LoadPlan(json));
        Assert.Contains("chunk-stitch tiles carry no donor", error.Message);
    }

    [Fact]
    public void LoadPlan_RejectsUnsortedTiles()
    {
        string tileA = ByteCopyTileJson(0, 5);
        string tileB = ByteCopyTileJson(0, 1);
        string json = $$"""
            {"spec":"{{Spec}}","map_name":"northrend_prealpha","donor_builds":["r"],
             "consensus_gate":0.6,"conflict_policy":"score-then-coherence",
             "tiles":[{{tileA}},{{tileB}}]}
            """;
        InvalidDataException error = Assert.Throws<InvalidDataException>(
            () => DevelopmentChunkStitchSupport.LoadPlan(json));
        Assert.Contains("sorted by (tile_y, tile_x)", error.Message);
    }

    [Fact]
    public void LoadPlan_RejectsBadSpecAndPolicy()
    {
        string badSpec = ChunkStitchPlanJson(254, 2).Replace(Spec, "999-wrong");
        Assert.Contains("spec", Assert.Throws<InvalidDataException>(
            () => DevelopmentChunkStitchSupport.LoadPlan(badSpec)).Message);

        string badPolicy = ChunkStitchPlanJson(254, 2).Replace("score-then-coherence", "majority");
        Assert.Contains("conflict_policy", Assert.Throws<InvalidDataException>(
            () => DevelopmentChunkStitchSupport.LoadPlan(badPolicy)).Message);
    }

    [Fact]
    public void LoadPlan_RejectsBadHoleReasonAndMissingSource()
    {
        string badReason = ChunkStitchPlanJson(254, 2).Replace("\"no_candidate\"", "\"made_up\"");
        Assert.Contains("unknown hole_reason", Assert.Throws<InvalidDataException>(
            () => DevelopmentChunkStitchSupport.LoadPlan(badReason)).Message);

        string missingSource = ChunkStitchPlanJson(254, 2).Replace(
            "\"verdict\":\"sourced\",\"source\":", "\"verdict\":\"sourced\",\"source_removed\":");
        Assert.Throws<InvalidDataException>(
            () => DevelopmentChunkStitchSupport.LoadPlan(missingSource));
    }

    [Fact]
    public void LoadPlan_RejectsCoverageMismatch()
    {
        string json = ChunkStitchPlanJson(254, 2).Replace("\"holes\":2", "\"holes\":3");
        InvalidDataException error = Assert.Throws<InvalidDataException>(
            () => DevelopmentChunkStitchSupport.LoadPlan(json));
        Assert.Contains("coverage must partition 256 chunks", error.Message);
    }

    // -- byte-copy + MCNK relocation (ADR 319) ----------------------------------

    [Fact]
    public void RelocateMcnkPositions_RewritesAll256Chunks()
    {
        // Build a synthetic ADT with 256 KNCM tokens, each with a 0x80 header carrying
        // donor positions at 0x68/0x6C and chunk indices at 0x04/0x08.
        byte[] adt = new byte[256 * (4 + 4 + 0x80)];
        for (int c = 0; c < 256; c++)
        {
            int at = c * (4 + 4 + 0x80);
            Encoding.ASCII.GetBytes("KNCM").CopyTo(adt, at);
            BinaryPrimitives.WriteInt32LittleEndian(adt.AsSpan(at + 4), 0x80);
            int h = at + 8;
            BinaryPrimitives.WriteInt32LittleEndian(adt.AsSpan(h + 0x04), c % 16);
            BinaryPrimitives.WriteInt32LittleEndian(adt.AsSpan(h + 0x08), c / 16);
            BinaryPrimitives.WriteSingleLittleEndian(adt.AsSpan(h + 0x68), 533.3f); // donor PosX
            BinaryPrimitives.WriteSingleLittleEndian(adt.AsSpan(h + 0x6C), -1066.7f); // donor PosY
            BinaryPrimitives.WriteSingleLittleEndian(adt.AsSpan(h + 0x70), 9.7f); // base height
        }

        byte[] relocated = DevelopmentChunkStitchSupport.RelocateMcnkPositions(adt, 57, 15);

        const float origin = 17066.6666667f, tile = 533.3333333f, chunk = 33.3333333f;
        for (int c = 0; c < 256; c++)
        {
            int h = c * (4 + 4 + 0x80) + 8;
            int ix = c % 16, iy = c / 16;
            float wantX = origin - (15 * tile) - (iy * chunk);
            float wantY = origin - (57 * tile) - (ix * chunk);
            Assert.Equal(wantX, BinaryPrimitives.ReadSingleLittleEndian(relocated.AsSpan(h + 0x68)), 2);
            Assert.Equal(wantY, BinaryPrimitives.ReadSingleLittleEndian(relocated.AsSpan(h + 0x6C)), 2);
            Assert.Equal(9.7f, BinaryPrimitives.ReadSingleLittleEndian(relocated.AsSpan(h + 0x70)), 2);
            Assert.Equal(ix, BinaryPrimitives.ReadInt32LittleEndian(relocated.AsSpan(h + 0x04)));
            Assert.Equal(iy, BinaryPrimitives.ReadInt32LittleEndian(relocated.AsSpan(h + 0x08)));
        }
        // Input is not mutated.
        Assert.Equal(533.3f, BinaryPrimitives.ReadSingleLittleEndian(adt.AsSpan(8 + 0x68)), 2);
    }

    [Fact]
    public void WriteByteCopyBytes_RelocatesAndRecordsWrittenHash()
    {
        string work = NewWorkDir();
        try
        {
            byte[] donor = new byte[256 * (4 + 4 + 0x80)];
            for (int c = 0; c < 256; c++)
            {
                int at = c * (4 + 4 + 0x80);
                Encoding.ASCII.GetBytes("KNCM").CopyTo(donor, at);
                BinaryPrimitives.WriteInt32LittleEndian(donor.AsSpan(at + 4), 0x80);
                int h = at + 8;
                BinaryPrimitives.WriteInt32LittleEndian(donor.AsSpan(h + 0x04), c % 16);
                BinaryPrimitives.WriteInt32LittleEndian(donor.AsSpan(h + 0x08), c / 16);
            }
            var tile = new DevelopmentChunkStitchSupport.PlanTile(
                3, 4, "byte-copy",
                new DevelopmentChunkStitchSupport.PlanDonor("revA", "Northrend", 26, 25),
                null, 0, 256);
            string adtDir = Path.Combine(work, "World", "Maps", "northrend_prealpha");

            DevelopmentChunkStitchSupport.TileResult result =
                DevelopmentChunkStitchSupport.WriteByteCopyBytes(tile, donor, "northrend_prealpha", adtDir);

            Assert.Equal("written", result.Status);
            Assert.True(result.Valid);
            string output = Path.Combine(adtDir, "northrend_prealpha_3_4.adt");
            byte[] written = File.ReadAllBytes(output);
            Assert.NotEqual(donor, written); // positions changed
            Assert.Equal(Convert.ToHexString(SHA256.HashData(written)).ToLowerInvariant(), result.Sha256);
            float wantX = 17066.6666667f - (4 * 533.3333333f);
            float wantY = 17066.6666667f - (3 * 533.3333333f);
            Assert.Equal(wantX, BinaryPrimitives.ReadSingleLittleEndian(written.AsSpan(8 + 0x68)), 2);
            Assert.Equal(wantY, BinaryPrimitives.ReadSingleLittleEndian(written.AsSpan(8 + 0x6C)), 2);
        }
        finally
        {
            DeleteWorkDir(work);
        }
    }

    // -- chunk-dump Z anchor ----------------------------------------------------

    [Fact]
    public void ReadChunkdumpBases_ReadsPerChunkBase()
    {
        string work = NewWorkDir();
        try
        {
            WriteChunkdump(work, 7, 8, chunk => 100f + chunk);
            float[] bases = DevelopmentChunkStitchSupport.ReadChunkdumpBases(work, 7, 8);
            Assert.Equal(256, bases.Length);
            Assert.Equal(100f, bases[0]);
            Assert.Equal(355f, bases[255]);
        }
        finally
        {
            DeleteWorkDir(work);
        }
    }

    // -- end-to-end chunk-stitch assembly + determinism -------------------------

    [Fact]
    public void Assemble_ChunkStitchTile_IsDeterministicAndValid()
    {
        string work = NewWorkDir();
        try
        {
            string archive = Path.Combine(work, "archive");
            string dumpDir = Path.Combine(work, "chunkdump");
            WriteDonorArchive(archive, "revA", "Northrend", 0, 0);
            WriteChunkdump(dumpDir, 0, 0, chunk => 100f + chunk);
            string planPath = Path.Combine(work, "stitch-plan.json");
            // A 2x2 hole block at the bottom-right corner: chunk 255 borders only holes, so it
            // stays flat; chunk 254 borders sourced chunk 253 and is feathered.
            File.WriteAllText(planPath, ChunkStitchPlanJson(252, 4, holeChunks: [238, 239, 254, 255]));

            string outA = Path.Combine(work, "out-a");
            string outB = Path.Combine(work, "out-b");
            string[] argsA = ["--plan", planPath, "--out", outA, "--archive", archive, "--chunkdump-dir", dumpDir];
            string[] argsB = ["--plan", planPath, "--out", outB, "--archive", archive, "--chunkdump-dir", dumpDir];

            Assert.Equal(0, DevelopmentChunkStitchSupport.Run(argsA));
            Assert.Equal(0, DevelopmentChunkStitchSupport.Run(argsB));

            string adtRel = Path.Combine("World", "Maps", "northrend_prealpha", "northrend_prealpha_0_0.adt");
            byte[] adtA = File.ReadAllBytes(Path.Combine(outA, adtRel));
            byte[] adtB = File.ReadAllBytes(Path.Combine(outB, adtRel));
            Assert.Equal(adtA, adtB);
            Assert.Equal(
                File.ReadAllBytes(Path.Combine(outA, "northrend_prealpha.wdt")),
                File.ReadAllBytes(Path.Combine(outB, "northrend_prealpha.wdt")));
            Assert.Equal(
                File.ReadAllBytes(Path.Combine(outA, "northrend_prealpha.wdl")),
                File.ReadAllBytes(Path.Combine(outB, "northrend_prealpha.wdl")));
            Assert.Equal(
                File.ReadAllBytes(Path.Combine(outA, "manifest.parquet")),
                File.ReadAllBytes(Path.Combine(outB, "manifest.parquet")));

            // 256 chunks; sourced chunk 0 is Z-anchored to the dev base (100) with the donor
            // relative heights; hole chunk 255 (not adjacent to a sourced chunk) stays flat at
            // its dev base (355) — never invented detail.
            LkAdtData adt = LkAdtReader.Read(adtA, null, null, 0, 0);
            Assert.Equal(256, adt.Chunks.Count);
            LkMcnkData first = adt.Chunks[0];
            Assert.Equal(100f, first.BaseHeight);
            Assert.Equal(1f, first.Heights[0]);
            Assert.Equal(2f, first.Heights[1]);
            LkMcnkData hole = adt.Chunks[255];
            Assert.Equal(355f, hole.BaseHeight);
            Assert.All(hole.Heights, h => Assert.Equal(0f, h));
            Assert.Empty(hole.Layers);
        }
        finally
        {
            DeleteWorkDir(work);
        }
    }

    // -- fixtures ---------------------------------------------------------------

    private static string NewWorkDir()
    {
        string dir = Path.Combine(AppContext.BaseDirectory, "v319-stitch-tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        return dir;
    }

    private static void DeleteWorkDir(string dir)
    {
        try
        {
            if (Directory.Exists(dir))
                Directory.Delete(dir, recursive: true);
        }
        catch (IOException)
        {
        }
    }

    private static object ByteCopyTile(int x, int y) => new
    {
        tile_x = x,
        tile_y = y,
        mode = "byte-copy",
        donor = new { rev = "revA", map = "Northrend", tile_x = 26, tile_y = 25 },
        coverage = new { sourced = 0, holes = 256 },
    };

    private static string ByteCopyTileJson(int x, int y) => JsonSerializer.Serialize(ByteCopyTile(x, y));

    private static string ByteCopyPlanJson() => JsonSerializer.Serialize(new
    {
        spec = Spec,
        map_name = "northrend_prealpha",
        donor_builds = new[] { "revA" },
        consensus_gate = 0.6,
        conflict_policy = "score-then-coherence",
        tiles = new[] { ByteCopyTile(0, 0) },
    });

    private static string ChunkStitchPlanJson(
        int sourced, int holes, int chunkCount = 256, int[]? holeChunks = null)
    {
        var holesSet = holeChunks is null ? null : new HashSet<int>(holeChunks);
        var chunks = new List<object>(chunkCount);
        for (int i = 0; i < chunkCount; i++)
        {
            bool isHole = holesSet is null ? i >= sourced : holesSet.Contains(i);
            if (!isHole)
            {
                chunks.Add(new
                {
                    verdict = "sourced",
                    source = new
                    {
                        rev = "revA",
                        map = "Northrend",
                        tile_x = 0,
                        tile_y = 0,
                        chunk_x = i % 16,
                        chunk_y = i / 16,
                        score = 0.9,
                    },
                });
            }
            else
            {
                chunks.Add(new { verdict = "hole", hole_reason = "no_candidate" });
            }
        }

        return JsonSerializer.Serialize(new
        {
            spec = Spec,
            map_name = "northrend_prealpha",
            donor_builds = new[] { "revA" },
            consensus_gate = 0.6,
            conflict_policy = "score-then-coherence",
            tiles = new[]
            {
                new
                {
                    tile_x = 0,
                    tile_y = 0,
                    mode = "chunk-stitch",
                    chunks,
                    coverage = new { sourced, holes },
                },
            },
        });
    }

    private static void WriteChunkdump(string dir, int tileX, int tileY, Func<int, float> baseAt)
    {
        Directory.CreateDirectory(dir);
        var grid = new float[256 * 146];
        for (int chunk = 0; chunk < 256; chunk++)
            grid[chunk * 146] = baseAt(chunk);
        var bytes = new byte[grid.Length * 4];
        Buffer.BlockCopy(grid, 0, bytes, 0, bytes.Length);
        File.WriteAllBytes(Path.Combine(dir, $"development_{tileX}_{tileY}_chunkdump.bin"), bytes);
    }

    private static void WriteDonorArchive(string archive, string rev, string map, int tileX, int tileY)
    {
        string signals = Path.Combine(archive, "revisions", rev, "signals", map);
        WriteSignal(signals, "mcvt", [64, 64, 256, 145], [1, 1, 256, 145], "float32",
            256 * 145, static i => 1f + (i % 5));
        WriteSignal(signals, "mcnr", [64, 64, 256, 448], [1, 1, 256, 448], "uint8",
            256 * 448, static i => (byte)(i % 3 == 2 ? 127 : 0));
        WriteSignal(signals, "mcsh", [64, 64, 256, 512], [1, 1, 256, 512], "uint8",
            256 * 512, static _ => (byte)0);
        WriteSignal(signals, "mcnk_flags_16", [64, 64, 256], [1, 1, 256], "int32",
            256, static _ => 0);
        WriteSignal(signals, "hole_mask_16", [64, 64, 256], [1, 1, 256], "uint16",
            256, static _ => 0);
        WriteSignal(signals, "mcly_texture_ids", [64, 64, 1024], [1, 1, 1024], "int32",
            1024, static i => i % 4 == 0 ? 1 : 0);
        WriteSignal(signals, "mccv_rgb", [64, 64, 257, 257, 3], [1, 1, 257, 257, 3], "uint8",
            257 * 257 * 3, static _ => (byte)128);
        WriteSignal(signals, "alpha_256", [64, 64, 256, 256, 4], [1, 1, 256, 256, 4], "float32",
            256 * 256 * 4, static _ => 0f);

        // Ragged MTEX: two length-prefixed texture paths.
        string ragged = Path.Combine(signals, "mtex_texture_paths", "tiles");
        Directory.CreateDirectory(ragged);
        string[] names = ["Tileset\\A.blp", "Tileset\\B.blp"];
        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true))
        {
            writer.Write(names.Length);
            writer.Write(0);
            foreach (string name in names)
            {
                byte[] utf8 = Encoding.UTF8.GetBytes(name);
                writer.Write(utf8.Length);
                writer.Write(utf8);
            }
        }

        File.WriteAllBytes(Path.Combine(ragged, $"{tileY}_{tileX}.bin"), stream.ToArray());
    }

    private static void WriteSignal(
        string signals, string kind, long[] shape, int[] chunkShape, string dataType,
        int count, Func<int, float> valueAt)
    {
        string path = DonorArchiveReaderTests.WriteArray(signals, shape, chunkShape, dataType);
        string target = Path.Combine(signals, kind);
        if (Directory.Exists(target))
            Directory.Delete(target, recursive: true);
        Directory.Move(path, target);

        string chunkPath = Path.Combine(target, "c", "0", "0", "0", "0");
        Directory.CreateDirectory(Path.GetDirectoryName(chunkPath)!);
        byte[] bytes = dataType switch
        {
            "float32" => EncodeFloats(count, valueAt),
            "int32" => EncodeInts(count, i => (int)valueAt(i)),
            "uint16" => EncodeUInt16(count, i => (ushort)valueAt(i)),
            _ => EncodeBytes(count, i => (byte)valueAt(i)),
        };
        File.WriteAllBytes(chunkPath, bytes);
    }

    private static byte[] EncodeFloats(int count, Func<int, float> valueAt)
    {
        var bytes = new byte[count * 4];
        for (int i = 0; i < count; i++)
            BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(i * 4, 4), valueAt(i));
        return bytes;
    }

    private static byte[] EncodeInts(int count, Func<int, int> valueAt)
    {
        var bytes = new byte[count * 4];
        for (int i = 0; i < count; i++)
            BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(i * 4, 4), valueAt(i));
        return bytes;
    }

    private static byte[] EncodeUInt16(int count, Func<int, ushort> valueAt)
    {
        var bytes = new byte[count * 2];
        for (int i = 0; i < count; i++)
            BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(i * 2, 2), valueAt(i));
        return bytes;
    }

    private static byte[] EncodeBytes(int count, Func<int, byte> valueAt)
    {
        var bytes = new byte[count];
        for (int i = 0; i < count; i++)
            bytes[i] = valueAt(i);
        return bytes;
    }
}
