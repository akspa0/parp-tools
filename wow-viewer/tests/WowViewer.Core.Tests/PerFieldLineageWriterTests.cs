using System.Buffers.Binary;
using System.Text;
using System.Text.Json;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Core.Tests;

/// <summary>
/// Epic 311 T029 contract tests for <see cref="PerFieldLineageWriter"/>. The fixture is a synthetic
/// byte-level 256-MCNK ADT (base and merged) plus synthetic terrain/field manifests and a review
/// file covering all 28 fields, because the bounded real corpus has only two merged tiles. Temp
/// dirs live under the managed output root (<c>output/tmp/tests</c>), not OS temp.
/// </summary>
public sealed class PerFieldLineageWriterTests : IDisposable
{
    private readonly string _root;

    public PerFieldLineageWriterTests()
    {
        string repo = FindRepoRoot();
        _root = Path.Combine(repo, "output", "tmp", "tests", $"lineage-{Guid.NewGuid():N}");
        Directory.CreateDirectory(_root);
    }

    public void Dispose()
    {
        try { Directory.Delete(_root, recursive: true); }
        catch (IOException) { /* best-effort cleanup inside the managed output root */ }
    }

    [Fact]
    public void EmitsOneRowPerFieldPerTileWithRealBeforeAfterHashes()
    {
        (LineageWriteOptions options, string outPath) = SetupTile();

        LineageWriteResult result = PerFieldLineageWriter.Write(options);

        Assert.Equal(1, result.Tiles);
        Assert.Equal(UnifiedFields.All.Length, result.Rows);
        Assert.True(File.Exists(outPath));

        List<LineageRow> rows = ReadRows(outPath);
        Assert.Equal(UnifiedFields.All.Length, rows.Count);

        // MCVT changed between base and merged: real, distinct hashes.
        LineageRow mcvt = rows.Single(r => r.Field == "MCVT");
        Assert.NotNull(mcvt.BeforeSha256);
        Assert.NotNull(mcvt.AfterSha256);
        Assert.NotEqual(mcvt.BeforeSha256, mcvt.AfterSha256);

        // MCNR unchanged: real, identical hashes.
        LineageRow mcnr = rows.Single(r => r.Field == "MCNR");
        Assert.NotNull(mcnr.BeforeSha256);
        Assert.NotNull(mcnr.AfterSha256);
        Assert.Equal(mcnr.BeforeSha256, mcnr.AfterSha256);

        // Every field has a recorded decision (no silent base attribution).
        Assert.All(rows, r => Assert.Contains(r.Decision, new[] { "kept-base", "replaced", "filled-missing", "deferred" }));
    }

    [Fact]
    public void AbsentBeforeFieldYieldsNullBeforeSha256()
    {
        (LineageWriteOptions options, string outPath) = SetupTile();

        PerFieldLineageWriter.Write(options);

        List<LineageRow> rows = ReadRows(outPath);
        // MCCV is absent in the base ADT but present in the merged ADT.
        LineageRow mccv = rows.Single(r => r.Field == "MCCV");
        Assert.Null(mccv.BeforeSha256);
        Assert.NotNull(mccv.AfterSha256);
    }

    [Fact]
    public void AtlasRowsCarryAtlasCompatibleKeys()
    {
        (LineageWriteOptions options, string outPath) = SetupTile();

        PerFieldLineageWriter.Write(options);

        string atlasPath = outPath + ".atlas.json";
        Assert.True(File.Exists(atlasPath));

        List<LineageAtlasRow> atlas = JsonSerializer.Deserialize<List<LineageAtlasRow>>(
            File.ReadAllText(atlasPath), ReadOptions)!;
        Assert.NotEmpty(atlas);

        // MCVT is a donor replace/accept contributor (cellSsd 12.5 distinguishes it from MCNR,
        // which shares the same donorBuild/donorTile), so it must appear in the atlas.
        LineageAtlasRow mcvt = atlas.Single(r => r.CellSsd == 12.5);
        Assert.Equal("0_0", mcvt.DonorTile);
        Assert.Equal("3.0.1.8303", mcvt.DonorBuild);
        Assert.Equal("Expansion01", mcvt.DonorMap);
        Assert.Equal("768_241", mcvt.Window);
        Assert.Equal("identity", mcvt.Transform);
        Assert.Equal(3.25, mcvt.WdlDeltaYd);
    }

    [Fact]
    public void OutputIsDeterministicAndSortedByTileThenField()
    {
        (LineageWriteOptions options, string outPath) = SetupTile();
        string outPath2 = Path.Combine(_root, "lineage-2.json");
        LineageWriteOptions options2 = options with { OutputPath = outPath2 };

        PerFieldLineageWriter.Write(options);
        PerFieldLineageWriter.Write(options2);

        Assert.Equal(File.ReadAllBytes(outPath), File.ReadAllBytes(outPath2));

        List<LineageRow> rows = ReadRows(outPath);
        for (int i = 1; i < rows.Count; i++)
        {
            int c = string.CompareOrdinal(rows[i - 1].Tile, rows[i].Tile);
            if (c == 0)
                c = string.CompareOrdinal(rows[i - 1].Field, rows[i].Field);
            Assert.True(c <= 0, $"rows not sorted at index {i}: {rows[i - 1].Field} > {rows[i].Field}");
        }
    }

    // ---------------------------------------------------------------- fixture setup

    private (LineageWriteOptions Options, string OutPath) SetupTile()
    {
        string baseDir = Path.Combine(_root, "base");
        string mergedDir = Path.Combine(_root, "merged");
        string reviewsDir = Path.Combine(_root, "reviews");
        string outPath = Path.Combine(_root, "lineage.json");
        Directory.CreateDirectory(Path.Combine(baseDir, "World", "Maps", "development"));
        Directory.CreateDirectory(Path.Combine(mergedDir, "World", "Maps", "development"));
        Directory.CreateDirectory(reviewsDir);

        File.WriteAllBytes(
            Path.Combine(baseDir, "World", "Maps", "development", "development_0_0.adt"),
            BuildAdt(mcvtFill: 0x11, mcnrFill: 0x22, withMccv: false));
        File.WriteAllBytes(
            Path.Combine(mergedDir, "World", "Maps", "development", "development_0_0.adt"),
            BuildAdt(mcvtFill: 0x33, mcnrFill: 0x22, withMccv: true));
        File.WriteAllText(Path.Combine(reviewsDir, "0_0.json"), BuildReviewJson("0_0"));
        File.WriteAllText(Path.Combine(_root, "terrain.json"), TerrainManifestJson());
        File.WriteAllText(Path.Combine(_root, "fields.json"), FieldManifestJson());

        var options = new LineageWriteOptions(
            Path.Combine(_root, "terrain.json"),
            Path.Combine(_root, "fields.json"),
            reviewsDir,
            mergedDir,
            baseDir,
            outPath,
            "development",
            null);
        return (options, outPath);
    }

    private static List<LineageRow> ReadRows(string outPath)
        => JsonSerializer.Deserialize<List<LineageRow>>(File.ReadAllText(outPath), ReadOptions)!;

    private static string BuildReviewJson(string tile)
    {
        var proposals = new List<ThreeWayProposalItem>();
        foreach (string field in UnifiedFields.All)
        {
            string source = field switch
            {
                "MCVT" or "MCNR" => "donor",
                "MCCV" => "minimap",
                "MTEX" or "MCLY" or "MCAL" or "MCSH" or "MDDF" or "MODF" or "MMDX" or "MMID" or "MWMO" or "MWID" => "original",
                _ => "base"
            };
            string action = field switch
            {
                "MCVT" or "MCNR" => "replace",
                "MCCV" => "fill",
                _ => "keep"
            };
            string decision = field switch
            {
                "MCVT" or "MCNR" or "MCCV" or "MTEX" => "accept",
                _ => "pending"
            };
            double? cellSsd = field == "MCVT" ? 12.5 : null;
            double? wdlDeltaYd = field == "MCVT" ? 3.25 : null;
            proposals.Add(new ThreeWayProposalItem(
                $"{field}-{tile}", field, source, action,
                new ThreeWayProposalEvidence(cellSsd, wdlDeltaYd, "identity", null), decision));
        }

        var file = new ThreeWayProposalFile(
            ThreeWayProposalFile.CurrentSchemaVersion,
            "development",
            new ThreeWayProposalSources(
                "base", "pm4",
                new ThreeWayDonorSource("3.0.1.8303", "Expansion01", "expansion.MPQ", "World\\Maps\\Expansion01\\Expansion01_48_15.adt"),
                "minimap"),
            tile,
            proposals);
        return ThreeWayProposalFile.ToJson(file);
    }

    private static string TerrainManifestJson()
        => """
           {
             "summary": { "tiles": 1, "originalDevelopment": 0, "donor": 1, "ghostLowRes": 0, "generatedWdlMprr": 0, "failed": 0 },
             "candidates": [
               {
                 "tile": "0_0",
                 "source": "Donor",
                 "evidence": {
                   "ssd": 12.5, "wdlDeltaYd": 3.25, "transform": "identity",
                   "windowX": 768, "windowY": 241,
                   "virtualPath": "World\\Maps\\Expansion01\\Expansion01_48_15.adt",
                   "archivePath": "H:/CLIENTS/Wrath/expansion.MPQ",
                   "donorMap": "Expansion01", "donorBuild": "3.0.1.8303", "exact": true
                 },
                 "latticeSha256": "aa", "mcnrSha256": "bb", "warnings": []
               }
             ]
           }
           """;

    private static string FieldManifestJson()
        => """
           {
             "summary": { "tiles": 1, "failed": 0 },
             "candidates": [
               {
                 "tile": "0_0",
                 "fields": [
                   {
                     "field": "texture", "source": "OriginalDevelopment", "decision": "kept-original-present",
                     "evidence": {
                       "sourcePath": "base.adt", "virtualPath": "World\\Maps\\development\\development_0_0.adt",
                       "archivePath": "<loose-original-development>", "donorMap": "development",
                       "donorBuild": "original-development", "transform": "identity",
                       "windowX": 0, "windowY": 0, "ssd": 0, "wdlDeltaYd": 0, "exact": false,
                       "reason": "original-development ADT present; wins unless a donor is strictly more complete"
                     },
                     "donorEvidence": {
                       "sourcePath": "donor.adt", "virtualPath": "World\\Maps\\Expansion01\\Expansion01_48_15.adt",
                       "archivePath": "H:/CLIENTS/Wrath/expansion.MPQ", "donorMap": "Expansion01",
                       "donorBuild": "3.0.1.8303", "transform": "identity",
                       "windowX": 768, "windowY": 241, "ssd": 12.5, "wdlDeltaYd": 3.25, "exact": true,
                       "reason": "cell-ledger donor row within tolerance; fills missing fields and wins if strictly more complete"
                     },
                     "payloadSha256": "cc", "payloadBytes": 0, "counts": {}, "warnings": []
                   }
                 ]
               }
             ]
           }
           """;

    // ---------------------------------------------------------------- ADT fixture builders

    private static byte[] BuildAdt(byte mcvtFill, byte mcnrFill, bool withMccv)
    {
        using var stream = new MemoryStream();
        WriteChunk(stream, "MVER", new byte[] { 17, 0, 0, 0 });
        WriteChunk(stream, "MHDR", new byte[64]);

        for (int i = 0; i < 256; i++)
        {
            var mcnk = new MemoryStream();
            byte[] header = new byte[0x80];
            BinaryPrimitives.WriteUInt32LittleEndian(header.AsSpan(0x00), 0x8000u | (withMccv ? 0x40u : 0u));
            BinaryPrimitives.WriteInt32LittleEndian(header.AsSpan(0x0C), 1);
            BinaryPrimitives.WriteInt32LittleEndian(header.AsSpan(0x34), 1200 + (i % 7));
            BinaryPrimitives.WriteInt32LittleEndian(header.AsSpan(0x3C), i % 3 == 0 ? 0xA5A5 : 0);
            mcnk.Write(header);
            WriteChunk(mcnk, "MCVT", Filled(145 * 4, mcvtFill));
            WriteChunk(mcnk, "MCNR", Filled(448, mcnrFill));
            if (withMccv)
                WriteChunk(mcnk, "MCCV", Filled(64, 0x44));
            WriteChunk(stream, "MCNK", mcnk.ToArray());
        }

        WriteChunk(stream, "MTEX", Encoding.ASCII.GetBytes("texture.blp\0"));
        WriteChunk(stream, "MFBO", Filled(36, 7));
        return stream.ToArray();
    }

    private static byte[] Filled(int length, byte value)
    {
        byte[] bytes = new byte[length];
        Array.Fill(bytes, value);
        return bytes;
    }

    private static void WriteChunk(Stream stream, string tag, byte[] payload)
    {
        byte[] reversed = Encoding.ASCII.GetBytes(new string(tag.ToCharArray().Reverse().ToArray()));
        stream.Write(reversed);
        Span<byte> size = stackalloc byte[4];
        BinaryPrimitives.WriteInt32LittleEndian(size, payload.Length);
        stream.Write(size);
        stream.Write(payload);
    }

    private static string FindRepoRoot()
    {
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
            if (File.Exists(Path.Combine(dir.FullName, "WowViewer.slnx")))
                return dir.FullName;
        throw new InvalidOperationException("Could not locate WowViewer.slnx above the test binary.");
    }

    private static readonly JsonSerializerOptions ReadOptions = new() { PropertyNameCaseInsensitive = true };
}