using System.Buffers.Binary;
using System.Text;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Core.Tests;

/// <summary>
/// Epic 311 Slice E: byte-level minimap→MCCV bake. Pins the insert path (valid strict chunk walk,
/// fixed MCIN/MHDR offsets), the overwrite path (every non-MCCV byte preserved), flag 0x40
/// semantics, the halved brightness mapping, determinism, and the MCCV proposal schema/gate.
/// </summary>
public sealed class MccvMinimapBakerTests
{
    private const int McvtBytes = 580;
    private const int McnrDeclared = 435;
    private const int McnrConsumed = 448;
    private const int MccvBytes = 580;
    private const int MccvSubchunkBytes = 588;

    // ------------------------------------------------------------------
    // Insert path
    // ------------------------------------------------------------------

    [Fact]
    public void Bake_InsertPath_ProducesValidStrictChunkWalkAndFixedOffsets()
    {
        byte[] baseAdt = BuildAdt(includeMcin: true, mccvPerChunk: [null, null]);
        var colors = new Dictionary<int, byte[]>
        {
            [0] = CreateChunkColors(10, 20, 30),
            [1] = CreateChunkColors(40, 50, 60),
        };

        var warnings = new List<string>();
        byte[] baked = MccvMinimapBaker.Bake(baseAdt, colors, MccvBrightnessMode.Halved,
            out int overwritten, out int inserted, out int total, warnings);

        Assert.Empty(warnings);
        Assert.Equal(0, overwritten);
        Assert.Equal(2, inserted);
        Assert.Equal(2, total);
        Assert.Equal(baseAdt.Length + (2 * MccvSubchunkBytes), baked.Length);

        // Strict top-level walk: offset + 8 + size must land exactly on EOF.
        List<(string Tag, int Hdr, int Size)> chunks = WalkTopLevel(baked);
        Assert.Equal(2, chunks.Count(static c => c.Tag == "MCNK"));

        foreach ((string tag, int hdr, int size) in chunks)
        {
            if (tag != "MCNK") continue;
            Assert.Equal(0, size % 2); // even-sized chunks only, like real ADTs

            int data = hdr + 8;
            uint flags = BinaryPrimitives.ReadUInt32LittleEndian(baked.AsSpan(data, 4));
            Assert.True((flags & MccvMinimapBaker.McnkHasMccvFlag) != 0, "flag 0x40 must be set where MCCV was inserted");

            int cx = BinaryPrimitives.ReadInt32LittleEndian(baked.AsSpan(data + 0x04, 4));
            byte[] mccv = ReadSubchunk(baked, data, size, "MCCV");
            Assert.Equal(MccvBytes, mccv.Length);
            var expected = new byte[MccvBytes];
            MccvMinimapBaker.MapColors(colors[(0 * 16) + cx], MccvBrightnessMode.Halved, expected);
            Assert.Equal(expected, mccv);
        }

        // MCIN entries must point at the shifted MCNK headers.
        (string _, int mcinHdr, int mcinSize) = chunks.Single(static c => c.Tag == "MCIN");
        int mcinData = mcinHdr + 8;
        for (int i = 0; i < 2; i++)
        {
            int entry = mcinData + (i * 16);
            int ofs = BinaryPrimitives.ReadInt32LittleEndian(baked.AsSpan(entry, 4));
            Assert.Equal("MCNK", Encoding.ASCII.GetString(baked, ofs, 4));
            int cx = BinaryPrimitives.ReadInt32LittleEndian(baked.AsSpan(ofs + 8 + 0x04, 4));
            Assert.Equal(i, cx);
        }

        // MHDR.ofsMCIN must still resolve to the MCIN chunk.
        (string _, int mhdrHdr, int _) = chunks.Single(static c => c.Tag == "MHDR");
        int ofsMcin = BinaryPrimitives.ReadInt32LittleEndian(baked.AsSpan(mhdrHdr + 8 + 4, 4));
        Assert.Equal(mcinHdr + 8, mhdrHdr + 8 + ofsMcin);
    }

    // ------------------------------------------------------------------
    // Overwrite path
    // ------------------------------------------------------------------

    [Fact]
    public void Bake_OverwritePath_PreservesEveryNonMccvByte()
    {
        byte[] original0 = CreateChunkColors(200, 100, 50);
        byte[] original1 = CreateChunkColors(1, 2, 3);
        byte[] baseAdt = BuildAdt(includeMcin: false, mccvPerChunk: [original0, original1]);

        var colors = new Dictionary<int, byte[]>
        {
            [0] = CreateChunkColors(250, 150, 75),
            [1] = CreateChunkColors(9, 8, 7),
        };

        var warnings = new List<string>();
        byte[] baked = MccvMinimapBaker.Bake(baseAdt, colors, MccvBrightnessMode.Halved,
            out int overwritten, out int inserted, out _, warnings);

        Assert.Empty(warnings);
        Assert.Equal(2, overwritten);
        Assert.Equal(0, inserted);
        Assert.Equal(baseAdt.Length, baked.Length);

        // Reconstruct the expected bytes: base with MCCV payloads replaced and flags 0x40 set.
        byte[] expected = baseAdt.ToArray();
        List<(string Tag, int Hdr, int Size)> chunks = WalkTopLevel(expected);
        foreach ((string tag, int hdr, int size) in chunks)
        {
            if (tag != "MCNK") continue;
            int data = hdr + 8;
            int cx = BinaryPrimitives.ReadInt32LittleEndian(expected.AsSpan(data + 0x04, 4));
            int payload = LocateSubchunk(expected, data, size, "MCCV");
            Assert.True(payload >= 0);
            MapExpected(colors[(0 * 16) + cx], expected.AsSpan(data + payload, MccvBytes));
            uint flags = BinaryPrimitives.ReadUInt32LittleEndian(expected.AsSpan(data, 4));
            BinaryPrimitives.WriteUInt32LittleEndian(expected.AsSpan(data, 4), flags | MccvMinimapBaker.McnkHasMccvFlag);
        }

        Assert.Equal(expected, baked);
    }

    // ------------------------------------------------------------------
    // Flag 0x40 only where MCCV is written
    // ------------------------------------------------------------------

    [Fact]
    public void Bake_SetsFlag0x40OnlyWhereMccvWritten()
    {
        byte[] baseAdt = BuildAdt(includeMcin: false, mccvPerChunk: [null, null]);
        var colors = new Dictionary<int, byte[]> { [0] = CreateChunkColors(80, 160, 240) };

        var warnings = new List<string>();
        byte[] baked = MccvMinimapBaker.Bake(baseAdt, colors, MccvBrightnessMode.Halved,
            out _, out int inserted, out _, warnings);

        Assert.Equal(1, inserted);
        List<(string Tag, int Hdr, int Size)> chunks = WalkTopLevel(baked);
        foreach ((string tag, int hdr, int size) in chunks)
        {
            if (tag != "MCNK") continue;
            int data = hdr + 8;
            int cx = BinaryPrimitives.ReadInt32LittleEndian(baked.AsSpan(data + 0x04, 4));
            uint flags = BinaryPrimitives.ReadUInt32LittleEndian(baked.AsSpan(data, 4));
            if (cx == 0)
            {
                Assert.True((flags & MccvMinimapBaker.McnkHasMccvFlag) != 0);
                Assert.True(LocateSubchunk(baked, data, size, "MCCV") >= 0);
            }
            else
            {
                Assert.False((flags & MccvMinimapBaker.McnkHasMccvFlag) != 0, "flag 0x40 must not be set without an MCCV payload");
                Assert.True(LocateSubchunk(baked, data, size, "MCCV") < 0);
                // The untouched chunk's bytes must be identical to the base.
                int baseData = FindChunk(baseAdt, "MCNK", cx) + 8;
                Assert.True(baseAdt.AsSpan(baseData, size).SequenceEqual(baked.AsSpan(data, size)));
            }
        }
    }

    // ------------------------------------------------------------------
    // Determinism + brightness mapping
    // ------------------------------------------------------------------

    [Fact]
    public void Bake_IsDeterministic()
    {
        byte[] baseAdt = BuildAdt(includeMcin: true, mccvPerChunk: [null, CreateChunkColors(5, 6, 7)]);
        var colors = new Dictionary<int, byte[]>
        {
            [0] = CreateChunkColors(255, 128, 1),
            [1] = CreateChunkColors(254, 127, 2),
        };

        var warningsA = new List<string>();
        var warningsB = new List<string>();
        byte[] a = MccvMinimapBaker.Bake(baseAdt, colors, MccvBrightnessMode.Halved, out _, out _, out _, warningsA);
        byte[] b = MccvMinimapBaker.Bake(baseAdt, colors, MccvBrightnessMode.Halved, out _, out _, out _, warningsB);

        Assert.Equal(a, b);
        Assert.Equal(Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(a)).ToLowerInvariant(),
                     Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(b)).ToLowerInvariant());
    }

    [Fact]
    public void MapColors_HalvedMode_MapsWhiteToNeutralAndPreservesAlpha()
    {
        // The viewer multiplies MCCV by rgb*2 with neutral 127: halving reconstructs the minimap
        // colour instead of doubling its brightness.
        byte[] sampled = new byte[MccvBytes];
        for (int v = 0; v < 145; v++)
        {
            sampled[(v * 4) + 0] = 255; // B
            sampled[(v * 4) + 1] = 200; // G
            sampled[(v * 4) + 2] = 100; // R
            sampled[(v * 4) + 3] = 7;   // A (always rewritten to 255)
        }

        var destination = new byte[MccvBytes];
        MccvMinimapBaker.MapColors(sampled, MccvBrightnessMode.Halved, destination);

        Assert.Equal(127, destination[0]); // 255 >> 1 → neutral
        Assert.Equal(100, destination[1]); // 200 >> 1
        Assert.Equal(50, destination[2]);  // 100 >> 1
        Assert.Equal(255, destination[3]);

        var raw = new byte[MccvBytes];
        MccvMinimapBaker.MapColors(sampled, MccvBrightnessMode.Raw, raw);
        Assert.Equal(255, raw[0]);
    }

    [Fact]
    public void BakeTileFile_SamplesMinimapPngWithHalvedBrightness()
    {
        string root = Path.Combine(Path.GetTempPath(), "mccv-bake-tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            string png = Path.Combine(root, "development_0_0.png");
            const byte r = 250, g = 150, b = 50;
            using (var image = new Image<Rgba32>(256, 256))
            {
                image.ProcessPixelRows(accessor =>
                {
                    for (int y = 0; y < accessor.Height; y++)
                    {
                        accessor.GetRowSpan(y).Fill(new Rgba32(r, g, b, 255));
                    }
                });
                image.SaveAsPng(png);
            }

            string adtPath = Path.Combine(root, "development_0_0.adt");
            File.WriteAllBytes(adtPath, BuildAdt(includeMcin: false, mccvPerChunk: [null, null]));
            string outPath = Path.Combine(root, "out", "development_0_0.adt");

            var warnings = new List<string>();
            MccvBakeTileResult result = MccvMinimapBaker.BakeTileFile(
                adtPath, png, outPath, MccvBrightnessMode.Halved, warnings);

            Assert.True(result.Baked);
            Assert.Empty(warnings);
            Assert.Equal(2, result.InsertedChunks);
            Assert.NotNull(result.Sha256);

            byte[] baked = File.ReadAllBytes(outPath);
            (string _, int hdr, int size) = WalkTopLevel(baked).First(static c => c.Tag == "MCNK");
            int data = hdr + 8;
            int payload = LocateSubchunk(baked, data, size, "MCCV");
            Assert.Equal(b >> 1, baked[data + payload + 0]);       // B
            Assert.Equal(g >> 1, baked[data + payload + 1]);       // G
            Assert.Equal(r >> 1, baked[data + payload + 2]);       // R
            Assert.Equal(255, baked[data + payload + 3]);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    // ------------------------------------------------------------------
    // Masked identity verification
    // ------------------------------------------------------------------

    [Fact]
    public void VerifyNonMccvIdentity_AcceptsBakeAndRejectsCorruption()
    {
        string root = Path.Combine(Path.GetTempPath(), "mccv-bake-tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            string baseAdt = Path.Combine(root, "development_0_0.adt");
            string bakedAdt = Path.Combine(root, "baked_0_0.adt");
            File.WriteAllBytes(baseAdt, BuildAdt(includeMcin: true, mccvPerChunk: [null, null]));
            var colors = new Dictionary<int, byte[]>
            {
                [0] = CreateChunkColors(10, 20, 30),
                [1] = CreateChunkColors(40, 50, 60),
            };
            byte[] baked = MccvMinimapBaker.Bake(File.ReadAllBytes(baseAdt), colors, MccvBrightnessMode.Halved,
                out _, out _, out _, new List<string>());
            File.WriteAllBytes(bakedAdt, baked);

            MccvMaskedIdentityResult ok = MccvMinimapBaker.VerifyNonMccvIdentity(baseAdt, bakedAdt);
            Assert.True(ok.Ok, string.Join("; ", ok.Differences));

            // Corrupt one MCVT float in the baked file: the check must fail.
            byte[] corrupted = baked.ToArray();
            (string _, int hdr, int size) = WalkTopLevel(corrupted).First(static c => c.Tag == "MCNK");
            int mcvt = LocateSubchunk(corrupted, hdr + 8, size, "MCVT");
            corrupted[hdr + 8 + mcvt + 16] ^= 0xFF;
            string corruptedPath = Path.Combine(root, "corrupt_0_0.adt");
            File.WriteAllBytes(corruptedPath, corrupted);

            MccvMaskedIdentityResult bad = MccvMinimapBaker.VerifyNonMccvIdentity(baseAdt, corruptedPath);
            Assert.False(bad.Ok);
            Assert.NotEmpty(bad.Differences);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    // ------------------------------------------------------------------
    // Proposal schema + review gate
    // ------------------------------------------------------------------

    [Fact]
    public void ProposalSchema_MccvMinimapRoundTripsAndValidates()
    {
        var file = new ThreeWayProposalFile(
            1, "development",
            new ThreeWayProposalSources("base-dir", null, null, "minimap-dir"),
            "0_0",
            [new ThreeWayProposalItem("minimap-mccv-0_0", "MCCV", "minimap", "replace",
                new ThreeWayProposalEvidence(null, null, "none", null), ThreeWayProposalFile.DecisionPending)]);

        string json = ThreeWayProposalFile.ToJson(file);
        Assert.Contains("\"minimap\"", json);
        // Explicit nulls are the schema style; donor/pm4 are null for MCCV-only files.
        Assert.Contains("\"donor\": null", json);
        Assert.Contains("\"pm4\": null", json);

        ThreeWayProposalFile? parsed = ThreeWayProposalFile.FromJson(json);
        Assert.NotNull(parsed);
        Assert.Empty(ThreeWayProposalFile.Validate(parsed));
        Assert.Equal("minimap-dir", parsed!.Sources.Minimap);
    }

    [Fact]
    public void ProposalSchema_LegacyDonorFilesRemainParseable()
    {
        // A Slice A review file (no minimap member) must still parse and validate.
        const string legacy = """
            {
              "schemaVersion": 1,
              "map": "development",
              "sources": {
                "base": "base",
                "pm4": "pm4",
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
                  "evidence": { "cellSsd": 1.0, "wdlDeltaYd": 2.0, "transform": "identity", "anchorResidualYd": null },
                  "decision": "pending"
                }
              ]
            }
            """;
        ThreeWayProposalFile? parsed = ThreeWayProposalFile.FromJson(legacy);
        Assert.NotNull(parsed);
        Assert.Null(parsed!.Sources.Minimap);
        Assert.Empty(ThreeWayProposalFile.Validate(parsed));
    }

    [Fact]
    public void Apply_BakesOnlyAcceptedMccvProposals()
    {
        string root = Path.Combine(Path.GetTempPath(), "mccv-bake-tests", Guid.NewGuid().ToString("N"));
        string baseDir = Path.Combine(root, "base");
        string minimapDir = Path.Combine(root, "minimap");
        string proposalsDir = Path.Combine(root, "proposals");
        string outDir = Path.Combine(root, "out");
        Directory.CreateDirectory(baseDir);
        Directory.CreateDirectory(minimapDir);
        Directory.CreateDirectory(proposalsDir);
        try
        {
            File.WriteAllBytes(Path.Combine(baseDir, "development_0_0.adt"),
                BuildAdt(includeMcin: false, mccvPerChunk: [null, null]));
            File.WriteAllBytes(Path.Combine(baseDir, "development_0_1.adt"),
                BuildAdt(includeMcin: false, mccvPerChunk: [null, null]));

            foreach (string tile in new[] { "0_0", "0_1" })
            {
                using (var image = new Image<Rgba32>(256, 256))
                {
                    image.ProcessPixelRows(accessor =>
                    {
                        for (int y = 0; y < accessor.Height; y++)
                            accessor.GetRowSpan(y).Fill(new Rgba32(120, 60, 30, 255));
                    });
                    image.SaveAsPng(Path.Combine(minimapDir, $"development_{tile}.png"));
                }

                var file = new ThreeWayProposalFile(
                    1, "development",
                    new ThreeWayProposalSources(baseDir, null, null, minimapDir),
                    tile,
                    [new ThreeWayProposalItem($"minimap-mccv-{tile}", "MCCV", "minimap", "replace",
                        new ThreeWayProposalEvidence(null, null, "none", null),
                        tile == "0_0" ? ThreeWayProposalFile.DecisionAccept : ThreeWayProposalFile.DecisionPending)]);
                File.WriteAllText(Path.Combine(proposalsDir, $"{tile}.json"), ThreeWayProposalFile.ToJson(file));
            }

            ThreeWayApplyResult result = ThreeWayMergeEngine.Apply(new ThreeWayApplyOptions(
                proposalsDir, baseDir, outDir, "development"));

            Assert.Equal(1, result.AdtFilesWritten);
            Assert.Equal(1, result.MccvBakesApplied);
            string baked = Path.Combine(outDir, "development_0_0.adt");
            Assert.True(File.Exists(baked));
            Assert.False(File.Exists(Path.Combine(outDir, "development_0_1.adt")));

            (string _, int hdr, int size) = WalkTopLevel(File.ReadAllBytes(baked)).First(static c => c.Tag == "MCNK");
            int data = hdr + 8;
            uint flags = BinaryPrimitives.ReadUInt32LittleEndian(File.ReadAllBytes(baked).AsSpan(data, 4));
            Assert.True((flags & MccvMinimapBaker.McnkHasMccvFlag) != 0);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    // ------------------------------------------------------------------
    // Synthetic ADT builder (direct FourCC orientation; the baker handles both)
    // ------------------------------------------------------------------

    private static byte[] CreateChunkColors(byte b, byte g, byte r)
    {
        var data = new byte[MccvBytes];
        for (int v = 0; v < 145; v++)
        {
            data[(v * 4) + 0] = b;
            data[(v * 4) + 1] = g;
            data[(v * 4) + 2] = r;
            data[(v * 4) + 3] = 255;
        }
        return data;
    }

    private static void MapExpected(byte[] colors, Span<byte> destination)
        => MccvMinimapBaker.MapColors(colors, MccvBrightnessMode.Halved, destination);

    /// <summary>
    /// Minimal root ADT: MVER, MHDR, optional MCIN (2 entries), two MCNK chunks (cx 0/1, cy 0) with
    /// MCVT + MCNR sub-chunks (and optional MCCV), and a trailing non-zero MODF so trailing-zero
    /// trimming cannot alter unrelated bytes.
    /// </summary>
    private static byte[] BuildAdt(bool includeMcin, byte[]?[] mccvPerChunk)
    {
        var payloads = new List<byte[]>();
        foreach (byte[]? mccv in mccvPerChunk)
        {
            using var p = new MemoryStream();
            var header = new byte[128];
            BinaryPrimitives.WriteUInt32LittleEndian(header.AsSpan(0x00), 0x01); // flags: has shadows
            BinaryPrimitives.WriteInt32LittleEndian(header.AsSpan(0x04), payloads.Count); // cx
            BinaryPrimitives.WriteInt32LittleEndian(header.AsSpan(0x08), 0); // cy
            BinaryPrimitives.WriteInt32LittleEndian(header.AsSpan(0x14), 128); // ofsHeight
            BinaryPrimitives.WriteInt32LittleEndian(header.AsSpan(0x18), 128 + 8 + McvtBytes); // ofsNormal
            p.Write(header);
            WriteChunk(p, "MCVT", new byte[McvtBytes]);
            WriteChunk(p, "MCNR", new byte[McnrConsumed], McnrDeclared);
            if (mccv is not null)
                WriteChunk(p, "MCCV", mccv);
            payloads.Add(p.ToArray());
        }

        using var ms = new MemoryStream();
        WriteChunk(ms, "MVER", BitConverter.GetBytes(18));
        int mhdrData = (int)ms.Position + 8;
        WriteChunk(ms, "MHDR", new byte[64]);

        int mcinData = 0;
        if (includeMcin)
        {
            mcinData = (int)ms.Position + 8;
            WriteChunk(ms, "MCIN", new byte[16 * payloads.Count]);
            BinaryPrimitives.WriteInt32LittleEndian(
                ms.GetBuffer().AsSpan(mhdrData + 4), mcinData - mhdrData);
        }

        var mcnkHeaders = new List<int>();
        for (int i = 0; i < payloads.Count; i++)
        {
            mcnkHeaders.Add((int)ms.Position);
            WriteChunk(ms, "MCNK", payloads[i]);
        }

        if (includeMcin)
        {
            for (int i = 0; i < payloads.Count; i++)
            {
                int entry = mcinData + (i * 16);
                BinaryPrimitives.WriteInt32LittleEndian(ms.GetBuffer().AsSpan(entry), mcnkHeaders[i]);
                BinaryPrimitives.WriteInt32LittleEndian(ms.GetBuffer().AsSpan(entry + 8), i); // ix
            }
        }

        byte[] modf = new byte[64];
        modf[0] = 0x7F;
        WriteChunk(ms, "MODF", modf);

        return ms.ToArray();
    }

    private static void WriteChunk(Stream stream, string tag, byte[] payload, int? declaredSize = null)
    {
        byte[] id = Encoding.ASCII.GetBytes(tag);
        stream.Write(id);
        var sizeBytes = new byte[4];
        BinaryPrimitives.WriteInt32LittleEndian(sizeBytes, declaredSize ?? payload.Length);
        stream.Write(sizeBytes);
        stream.Write(payload);
    }

    private static List<(string Tag, int Hdr, int Size)> WalkTopLevel(byte[] data)
    {
        var chunks = new List<(string, int, int)>();
        int pos = 0;
        while (pos + 8 <= data.Length)
        {
            string tag = Encoding.ASCII.GetString(data, pos, 4);
            int size = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(pos + 4, 4));
            Assert.True(size >= 0, $"negative size at {pos}");
            Assert.True(pos + 8 + size <= data.Length, $"chunk at {pos} overruns file");
            chunks.Add((tag, pos, size));
            pos += 8 + size;
        }
        Assert.Equal(data.Length, pos); // strict walk lands exactly on EOF
        return chunks;
    }

    private static int FindChunk(byte[] data, string tag, int cx)
    {
        foreach ((string t, int hdr, int size) in WalkTopLevel(data))
        {
            if (t != tag) continue;
            int cxFound = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(hdr + 8 + 0x04, 4));
            if (cxFound == cx) return hdr;
        }
        return -1;
    }

    /// <summary>Walks MCNK sub-chunks (client consumed-size rule for MCNR) and returns the payload
    /// offset of <paramref name="tag"/> relative to the MCNK data start, or -1.</summary>
    private static int LocateSubchunk(byte[] data, int mcnkData, int mcnkSize, string tag)
    {
        int position = 128;
        while (position + 8 <= mcnkSize)
        {
            string id = Encoding.ASCII.GetString(data, mcnkData + position, 4);
            int declared = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(mcnkData + position + 4, 4));
            int consumed = string.Equals(id, "MCNR", StringComparison.Ordinal)
                ? Math.Max(declared, McnrConsumed)
                : declared;
            if (string.Equals(id, tag, StringComparison.Ordinal))
                return position + 8;
            position += 8 + consumed;
        }
        return -1;
    }

    private static byte[] ReadSubchunk(byte[] data, int mcnkData, int mcnkSize, string tag)
    {
        int payload = LocateSubchunk(data, mcnkData, mcnkSize, tag);
        Assert.True(payload >= 0, $"sub-chunk {tag} not found");
        return data.AsSpan(mcnkData + payload, MccvBytes).ToArray();
    }
}
