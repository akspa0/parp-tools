using System.Buffers.Binary;
using System.Text;
using System.Text.Json;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Core.Tests;

/// <summary>
/// Epic 311 E-05: review-gated three-way merge. These tests pin the Slice A review-file schema,
/// the zero-ADT propose contract, accept-only writes, byte preservation outside MCVT/MCNR, and
/// deterministic output. All scratch files stay under the repository's output/tmp root.
/// </summary>
public sealed class ThreeWayMergeTests
{
    private const string Map = "development";
    private const int McvtFloats = 145;
    private const int McnrBytes = 448;

    [Fact]
    public void Propose_WritesReviewFilesAndZeroAdts()
    {
        using var ws = new Workspace();
        WriteAdt(Path.Combine(ws.Base, $"{Map}_0_0.adt"), 10f, 1f);
        WriteAdt(Path.Combine(ws.Donor, "donor_0_0.adt"), 20f, 2f);
        WriteLedger(ws.Ledger, ("0_0", 10831.766, 13.25, "identity"));

        ThreeWayProposeResult result = ThreeWayMergeEngine.Propose(Options(ws));

        Assert.Equal(1, result.ReviewFilesWritten);
        Assert.Equal(0, result.AdtFilesWritten);
        Assert.Empty(Directory.EnumerateFiles(ws.Out, "*.adt", SearchOption.AllDirectories));
        string review = Path.Combine(ws.Out, "0_0.json");
        Assert.True(File.Exists(review));

        ThreeWayProposalFile? file = ThreeWayProposalFile.FromJson(File.ReadAllText(review));
        Assert.NotNull(file);
        Assert.Empty(ThreeWayProposalFile.Validate(file));
        Assert.Equal(1, file!.SchemaVersion);
        Assert.Equal("0_0", file.Tile);
        Assert.Equal(2, file.Proposals.Count);
        Assert.All(file.Proposals, p => Assert.Equal(ThreeWayProposalFile.DecisionPending, p.Decision));
        Assert.Equal("MCVT", file.Proposals[0].Field);
        Assert.Equal("MCNR", file.Proposals[1].Field);
        Assert.Equal(10831.766, file.Proposals[0].Evidence.CellSsd);
        Assert.Equal(13.25, file.Proposals[0].Evidence.WdlDeltaYd);
        Assert.Null(file.Proposals[0].Evidence.AnchorResidualYd);
    }

    [Fact]
    public void Schema_EmitsExactSliceAFieldNames()
    {
        var file = SampleFile("0_0", ThreeWayProposalFile.DecisionPending);
        using JsonDocument doc = JsonDocument.Parse(ThreeWayProposalFile.ToJson(file));
        JsonElement root = doc.RootElement;

        Assert.Equal(
            ["schemaVersion", "map", "sources", "tile", "proposals"],
            root.EnumerateObject().Select(static p => p.Name).ToArray());
        Assert.Equal(
            ["base", "pm4", "donor"],
            root.GetProperty("sources").EnumerateObject().Select(static p => p.Name).ToArray());
        Assert.Equal(
            ["clientBuild", "map", "archive", "wdlVirtualPath"],
            root.GetProperty("sources").GetProperty("donor").EnumerateObject().Select(static p => p.Name).ToArray());
        Assert.Equal(
            ["id", "field", "source", "action", "evidence", "decision"],
            root.GetProperty("proposals")[0].EnumerateObject().Select(static p => p.Name).ToArray());
        Assert.Equal(
            ["cellSsd", "wdlDeltaYd", "transform", "anchorResidualYd"],
            root.GetProperty("proposals")[0].GetProperty("evidence").EnumerateObject().Select(static p => p.Name).ToArray());
        Assert.Equal(JsonValueKind.Null,
            root.GetProperty("proposals")[0].GetProperty("evidence").GetProperty("anchorResidualYd").ValueKind);

        // The worked example from Slice A evidence §3.2 must validate unchanged.
        const string workedExample = """
            {
              "schemaVersion": 1,
              "map": "development",
              "sources": {
                "base": "test_data/original_development/World/Maps/development",
                "pm4": "test_data/development/World/Maps/development",
                "donor": {
                  "clientBuild": "3.0.1.8303",
                  "map": "EmeraldDream",
                  "archive": "common-2.MPQ",
                  "wdlVirtualPath": "World\\Maps\\EmeraldDream\\EmeraldDream.wdl"
                }
              },
              "tile": "0_0",
              "proposals": [
                {
                  "id": "donor-mcv-0_0-emeralddream-3018303",
                  "field": "MCVT",
                  "source": "donor",
                  "action": "replace",
                  "evidence": {
                    "cellSsd": 10831.766,
                    "wdlDeltaYd": 13.25,
                    "transform": "identity",
                    "anchorResidualYd": null
                  },
                  "decision": "pending"
                }
              ]
            }
            """;
        ThreeWayProposalFile? parsed = ThreeWayProposalFile.FromJson(workedExample);
        Assert.NotNull(parsed);
        Assert.Empty(ThreeWayProposalFile.Validate(parsed));
    }

    [Fact]
    public void Apply_WritesOnlyAcceptedProposals()
    {
        using var ws = new Workspace();
        foreach (string tile in new[] { "0_0", "0_1", "0_2" })
        {
            WriteAdt(Path.Combine(ws.Base, $"{Map}_{tile}.adt"), 10f, 1f);
            WriteAdt(Path.Combine(ws.Donor, $"donor_{tile}.adt"), 20f, 2f);
            WriteReview(ws.Proposals, tile, tile == "0_0" ? ThreeWayProposalFile.DecisionAccept : tile == "0_1" ? ThreeWayProposalFile.DecisionReject : ThreeWayProposalFile.DecisionPending);
        }

        ThreeWayApplyResult result = ThreeWayMergeEngine.Apply(ApplyOptions(ws));

        Assert.Equal(1, result.AdtFilesWritten);
        Assert.Equal(1, result.AcceptedTerrainProposals);
        string[] adts = Directory.EnumerateFiles(ws.Out, "*.adt", SearchOption.AllDirectories).ToArray();
        Assert.Single(adts);
        Assert.Equal($"{Map}_0_0.adt", Path.GetFileName(adts[0]));
    }

    [Fact]
    public void Apply_PreservesEveryNonTerrainByte()
    {
        using var ws = new Workspace();
        string basePath = Path.Combine(ws.Base, $"{Map}_0_0.adt");
        WriteAdt(basePath, 10f, 1f);
        WriteAdt(Path.Combine(ws.Donor, "donor_0_0.adt"), 20f, 2f);
        WriteReview(ws.Proposals, "0_0", ThreeWayProposalFile.DecisionAccept);

        ThreeWayApplyResult result = ThreeWayMergeEngine.Apply(ApplyOptions(ws));
        Assert.Equal(1, result.AdtFilesWritten);

        byte[] before = File.ReadAllBytes(basePath);
        byte[] after = File.ReadAllBytes(Path.Combine(ws.Out, $"{Map}_0_0.adt"));
        Assert.Equal(before.Length, after.Length);
        Assert.Equal(MaskTerrain(before), MaskTerrain(after));

        // The terrain itself must actually have changed, otherwise the equality above is vacuous.
        Assert.NotEqual(before, after);
    }

    [Fact]
    public void Apply_IsDeterministicBySha256()
    {
        using var ws = new Workspace();
        WriteAdt(Path.Combine(ws.Base, $"{Map}_0_0.adt"), 10f, 1f);
        WriteAdt(Path.Combine(ws.Donor, "donor_0_0.adt"), 20f, 2f);
        WriteReview(ws.Proposals, "0_0", ThreeWayProposalFile.DecisionAccept);

        string outA = Path.Combine(ws.Root, "run-a");
        string outB = Path.Combine(ws.Root, "run-b");
        ThreeWayMergeEngine.Apply(ApplyOptions(ws) with { OutputDirectory = outA });
        ThreeWayMergeEngine.Apply(ApplyOptions(ws) with { OutputDirectory = outB });

        string a = ThreeWayMergeEngine.Sha256(Path.Combine(outA, $"{Map}_0_0.adt"));
        string b = ThreeWayMergeEngine.Sha256(Path.Combine(outB, $"{Map}_0_0.adt"));
        Assert.Equal(64, a.Length);
        Assert.Equal(a, b);
    }

    [Fact]
    public void Apply_RejectAndPendingWriteNoAdt()
    {
        using var ws = new Workspace();
        foreach (string tile in new[] { "0_0", "0_1" })
        {
            WriteAdt(Path.Combine(ws.Base, $"{Map}_{tile}.adt"), 10f, 1f);
            WriteAdt(Path.Combine(ws.Donor, $"donor_{tile}.adt"), 20f, 2f);
        }
        WriteReview(ws.Proposals, "0_0", ThreeWayProposalFile.DecisionReject);
        WriteReview(ws.Proposals, "0_1", ThreeWayProposalFile.DecisionPending);

        ThreeWayApplyResult result = ThreeWayMergeEngine.Apply(ApplyOptions(ws));

        Assert.Equal(0, result.AdtFilesWritten);
        Assert.Empty(Directory.EnumerateFiles(ws.Out, "*.adt", SearchOption.AllDirectories));
    }

    private static ThreeWayProposeOptions Options(Workspace ws)
        => new(ws.Base, ws.Pm4, ws.Ledger, ws.Donor, ws.Out, Map,
            "3.0.1.8303", "EmeraldDream", "common-2.MPQ",
            @"World\Maps\EmeraldDream\EmeraldDream.wdl");

    private static ThreeWayApplyOptions ApplyOptions(Workspace ws)
        => new(ws.Proposals, ws.Base, ws.Out, Map, ws.Donor, ws.Pm4);

    private static ThreeWayProposalFile SampleFile(string tile, string decision)
        => new(1, Map,
            new ThreeWayProposalSources("base", "pm4",
                new ThreeWayDonorSource("3.0.1.8303", "EmeraldDream", "common-2.MPQ", @"World\Maps\EmeraldDream\EmeraldDream.wdl")),
            tile,
            [
                new ThreeWayProposalItem($"donor-mcv-{tile}-emeralddream-3018303", "MCVT", "donor", "replace",
                    new ThreeWayProposalEvidence(10831.766, 13.25, "identity", null), decision)
            ]);

    private static void WriteReview(string dir, string tile, string decision)
    {
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, $"{tile}.json"), ThreeWayProposalFile.ToJson(SampleFile(tile, decision)));
    }

    private static void WriteLedger(string path, params (string Tile, double Ssd, double Delta, string Transform)[] rows)
    {
        var sb = new StringBuilder();
        sb.AppendLine("{ \"tiles\": [");
        for (int i = 0; i < rows.Length; i++)
        {
            var r = rows[i];
            sb.Append("  { \"developmentTile\": \"").Append(r.Tile)
              .Append("\", \"ssd\": ").Append(r.Ssd.ToString(System.Globalization.CultureInfo.InvariantCulture))
              .Append(", \"meanAbsZd\": ").Append(r.Delta.ToString(System.Globalization.CultureInfo.InvariantCulture))
              .Append(", \"transform\": \"").Append(r.Transform).Append("\" }");
            sb.AppendLine(i == rows.Length - 1 ? string.Empty : ",");
        }
        sb.AppendLine("] }");
        File.WriteAllText(path, sb.ToString());
    }

    /// <summary>
    /// Minimal development-format ADT: one KNCM chunk with an MCVT subchunk (145 relative floats)
    /// and an MCNR subchunk (448 bytes), plus a trailing non-zero MODF so trailing-zero trimming
    /// cannot alter unrelated bytes.
    /// </summary>
    private static void WriteAdt(string path, float baseHeight, float heightStep)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        var mcnk = new byte[0x80 + 8 + (McvtFloats * 4) + 8 + McnrBytes];
        BinaryPrimitives.WriteInt32LittleEndian(mcnk.AsSpan(0x04), 0); // cx
        BinaryPrimitives.WriteInt32LittleEndian(mcnk.AsSpan(0x08), 0); // cy
        BinaryPrimitives.WriteInt32LittleEndian(mcnk.AsSpan(0x14), 0x80); // ofsHeight
        BinaryPrimitives.WriteInt32LittleEndian(mcnk.AsSpan(0x18), 0x80 + 8 + (McvtFloats * 4)); // ofsNormal
        BinaryPrimitives.WriteSingleLittleEndian(mcnk.AsSpan(0x70), baseHeight);
        Encoding.ASCII.GetBytes("TVCM").CopyTo(mcnk, 0x80);
        BinaryPrimitives.WriteInt32LittleEndian(mcnk.AsSpan(0x84), McvtFloats * 4);
        for (int v = 0; v < McvtFloats; v++)
            BinaryPrimitives.WriteSingleLittleEndian(mcnk.AsSpan(0x88 + (v * 4)), v * heightStep);
        int mcnr = 0x80 + 8 + (McvtFloats * 4);
        Encoding.ASCII.GetBytes("RNCM").CopyTo(mcnk, mcnr);
        BinaryPrimitives.WriteInt32LittleEndian(mcnk.AsSpan(mcnr + 4), McnrBytes);

        using var ms = new MemoryStream();
        WriteChunk(ms, "MVER", [1, 0, 0, 0]);
        WriteChunk(ms, "MHDR", new byte[64]);
        WriteChunk(ms, "MCIN", new byte[64]);
        WriteChunk(ms, "MTEX", [0, 0, 0, 0]);
        WriteChunk(ms, "KNCM", mcnk);
        WriteChunk(ms, "FDOM", [0, 0, 0, 0, 0, 0, 0, 1]); // MODF on disk, last byte non-zero
        File.WriteAllBytes(path, ms.ToArray());
    }

    private static void WriteChunk(Stream stream, string tag, byte[] payload)
    {
        stream.Write(Encoding.ASCII.GetBytes(tag));
        Span<byte> size = stackalloc byte[4];
        BinaryPrimitives.WriteInt32LittleEndian(size, payload.Length);
        stream.Write(size);
        stream.Write(payload);
    }

    /// <summary>Zeroes MCVT floats and MCNR bytes so the rest of the ADT can be compared exactly.</summary>
    private static byte[] MaskTerrain(byte[] adt)
    {
        byte[] copy = (byte[])adt.Clone();
        int pos = 0;
        while (pos + 8 <= copy.Length)
        {
            string tag = Encoding.ASCII.GetString(copy, pos, 4);
            int size = BinaryPrimitives.ReadInt32LittleEndian(copy.AsSpan(pos + 4, 4));
            if (size < 0 || pos + 8 + size > copy.Length) break;
            if (tag is "MCNK" or "KNCM" && size >= 0x80)
            {
                int off = pos + 8;
                int ofsHeight = BinaryPrimitives.ReadInt32LittleEndian(copy.AsSpan(off + 0x14, 4));
                int ofsNormal = BinaryPrimitives.ReadInt32LittleEndian(copy.AsSpan(off + 0x18, 4));
                if (ofsHeight > 0)
                    Array.Clear(copy, pos + ofsHeight + 8, McvtFloats * 4);
                if (ofsNormal > 0)
                    Array.Clear(copy, pos + ofsNormal + 8, McnrBytes);
            }
            pos += 8 + size;
        }
        return copy;
    }

    private sealed class Workspace : IDisposable
    {
        public string Root { get; }
        public string Base { get; }
        public string Pm4 { get; }
        public string Donor { get; }
        public string Out { get; }
        public string Proposals { get; }
        public string Ledger { get; }

        public Workspace()
        {
            string repo = FindRepoRoot();
            Root = Path.Combine(repo, "output", "tmp", "three-way-tests", Guid.NewGuid().ToString("N"));
            Base = Path.Combine(Root, "base");
            Pm4 = Path.Combine(Root, "pm4");
            Donor = Path.Combine(Root, "donor");
            Out = Path.Combine(Root, "out");
            Proposals = Path.Combine(Root, "proposals");
            Ledger = Path.Combine(Root, "ledger.json");
            foreach (string dir in new[] { Base, Pm4, Donor, Out, Proposals })
                Directory.CreateDirectory(dir);
        }

        public void Dispose()
        {
            if (Directory.Exists(Root)) Directory.Delete(Root, recursive: true);
        }

        private static string FindRepoRoot()
        {
            for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
                if (File.Exists(Path.Combine(dir.FullName, "WowViewer.slnx"))) return dir.FullName;
            throw new InvalidOperationException("Could not locate WowViewer.slnx above the test binary.");
        }
    }
}
