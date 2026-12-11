using System.Buffers.Binary;
using System.Text;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Core.Tests;

/// <summary>
/// Epic 311 T025 / G3s contract tests. The fixture is a synthetic byte-level 256-MCNK ADT because
/// the bounded real corpus has only two merged tiles; the validator itself is also run against the
/// real merged output by the G3 CLI (see the T027 receipt).
/// </summary>
public sealed class AdtStructuralValidatorTests : IDisposable
{
    private readonly string _root;

    public AdtStructuralValidatorTests()
    {
        string repo = FindRepoRoot();
        _root = Path.Combine(repo, "output", "tmp", "tests", $"g3s-{Guid.NewGuid():N}");
        Directory.CreateDirectory(_root);
    }

    public void Dispose()
    {
        try { Directory.Delete(_root, recursive: true); }
        catch (IOException) { /* best-effort cleanup inside the managed output root */ }
    }

    [Fact]
    public void UnchangedAdtPassesWithFullFieldCoverage()
    {
        byte[] adt = BuildStructuralAdt();
        StructuralValidationResult result = AdtStructuralValidator.Validate(adt, adt, "0_0");

        Assert.True(result.Valid, string.Join("; ", result.Violations));
        Assert.Equal(256, result.ChunksChecked);
        Assert.Equal(256 * 9, result.FieldsChecked);
        Assert.Equal(256, result.SubchunksChecked); // one MCSE per MCNK
        Assert.Empty(result.Violations);
    }

    [Fact]
    public void MccvInsertionWithFlagIsAllowed()
    {
        byte[] baseAdt = BuildStructuralAdt();
        byte[] output = BuildStructuralAdt(withMccv: true);

        StructuralValidationResult result = AdtStructuralValidator.Validate(baseAdt, output, "0_0");

        Assert.True(result.Valid, string.Join("; ", result.Violations));
        Assert.Equal(256, result.SubchunksChecked);
    }

    [Fact]
    public void NegativeControlDefaultedHoleMaskFails()
    {
        byte[] baseAdt = BuildStructuralAdt();
        byte[] output = BuildStructuralAdt();
        // MCNK[6] carries a non-zero HoleMask in the fixture (index % 3 == 0); zeroing it is the
        // exact "silently cleared PM4 underground path" failure this gate must catch.
        int mcnk = FindNthChunk(output, "MCNK", 6) + 8;
        BinaryPrimitives.WriteUInt32LittleEndian(output.AsSpan(mcnk + 0x3C, 4), 0);

        StructuralValidationResult result = AdtStructuralValidator.Validate(baseAdt, output, "0_0");

        Assert.False(result.Valid);
        Assert.Contains(result.Violations, static v => v.Contains("MCNK[6]: HoleMask changed", StringComparison.Ordinal));
    }

    [Fact]
    public void NegativeControlDefaultedAreaIdFails()
    {
        byte[] baseAdt = BuildStructuralAdt();
        byte[] output = BuildStructuralAdt();
        int mcnk = FindNthChunk(output, "MCNK", 11) + 8;
        BinaryPrimitives.WriteUInt32LittleEndian(output.AsSpan(mcnk + 0x34, 4), 0);

        StructuralValidationResult result = AdtStructuralValidator.Validate(baseAdt, output, "0_0");

        Assert.False(result.Valid);
        Assert.Contains(result.Violations, static v => v.Contains("MCNK[11]: AreaId changed", StringComparison.Ordinal));
    }

    [Fact]
    public void NegativeControlMissingMcseFails()
    {
        byte[] baseAdt = BuildStructuralAdt();
        byte[] output = RemoveSubchunkFromMcnk(BuildStructuralAdt(), 3, "MCSE");

        StructuralValidationResult result = AdtStructuralValidator.Validate(baseAdt, output, "0_0");

        Assert.False(result.Valid);
        Assert.Contains(result.Violations, static v => v.Contains("MCNK[3]: MCSE count", StringComparison.Ordinal));
    }

    [Fact]
    public void NegativeControlFrankensteinSubchunkFails()
    {
        byte[] baseAdt = BuildStructuralAdt();
        byte[] output = BuildStructuralAdt(withUnexpectedSubchunk: true);

        StructuralValidationResult result = AdtStructuralValidator.Validate(baseAdt, output, "0_0");

        Assert.False(result.Valid);
        Assert.Contains(result.Violations, static v => v.Contains("unexpected new subchunk", StringComparison.Ordinal));
    }

    [Fact]
    public void SkyboxWmoAndM2RowsAreCheckedAndDroppingThemFails()
    {
        byte[] baseAdt = BuildStructuralAdt(withSkybox: true);
        byte[] output = BuildStructuralAdt(withSkybox: true);

        StructuralValidationResult intact = AdtStructuralValidator.Validate(baseAdt, output, "0_0");
        Assert.True(intact.Valid, string.Join("; ", intact.Violations));
        Assert.Equal(2, intact.SkyboxRowsChecked); // one ShowSkybox WMO row + one backdrop M2 row

        int modf = FindNthChunk(output, "MODF", 0) + 8;
        BinaryPrimitives.WriteUInt32LittleEndian(output.AsSpan(modf + 56, 4), 0);
        StructuralValidationResult cleared = AdtStructuralValidator.Validate(baseAdt, output, "0_0");
        Assert.False(cleared.Valid);
        Assert.Contains(cleared.Violations, static v => v.Contains("WMO ShowSkybox placement row", StringComparison.Ordinal));
    }

    [Fact]
    public void ApplyFailsClosedWhenTileIsStructurallyIncomplete()
    {
        string proposals = Path.Combine(_root, "proposals");
        string baseDirectory = Path.Combine(_root, "base");
        string output = Path.Combine(_root, "out");
        string candidates = Path.Combine(_root, "candidates");
        Directory.CreateDirectory(proposals);
        Directory.CreateDirectory(Path.Combine(baseDirectory, "World", "Maps", "development"));
        Directory.CreateDirectory(Path.Combine(candidates, "candidates"));

        // 200 MCNKs is a partial tile: the gate must refuse to write it even though the byte-level
        // MTEX stage itself would succeed.
        byte[] partial = BuildStructuralAdt(mcnkCount: 200);
        File.WriteAllBytes(
            Path.Combine(baseDirectory, "World", "Maps", "development", "development_0_0.adt"), partial);
        File.WriteAllText(Path.Combine(proposals, "0_0.json"), ProposalJson());
        File.WriteAllBytes(Path.Combine(candidates, "candidates", "0_0.texture.bin"), TexturePayload());

        UnifiedApplyResult result = UnifiedMergeService.Apply(new UnifiedApplyOptions(
            proposals, baseDirectory, output, "development", "terrain.json", "fields.json", candidates));

        Assert.Equal(0, result.AdtFilesWritten);
        Assert.Equal(0, result.TilesApplied);
        Assert.NotNull(result.StructuralViolations);
        Assert.Contains(result.StructuralViolations!, static v => v.Contains("MCNK count 200", StringComparison.Ordinal));
        Assert.False(File.Exists(Path.Combine(output, "World", "Maps", "development", "development_0_0.adt")));
    }

    [Fact]
    public void ApplyWritesStructurallyCompleteTile()
    {
        string proposals = Path.Combine(_root, "proposals-ok");
        string baseDirectory = Path.Combine(_root, "base-ok");
        string output = Path.Combine(_root, "out-ok");
        string candidates = Path.Combine(_root, "candidates-ok");
        Directory.CreateDirectory(proposals);
        Directory.CreateDirectory(Path.Combine(baseDirectory, "World", "Maps", "development"));
        Directory.CreateDirectory(Path.Combine(candidates, "candidates"));

        // The rebuild stage (Epic 311) reconstructs a complete LK ADT via LkAdtReader/LkAdtWriter, so
        // the base must be a valid round-trippable LK ADT. A BlankAdtFactory ADT serialized through
        // LkAdtWriter is exactly that; the raw byte-probe fixture (MVER=17, zero subchunk offsets) is
        // used by the validator contract tests below, not by the full Apply pipeline.
        byte[] baseAdt = LkAdtWriter.Build(BlankAdtFactory.CreateBlank("development", 0, 0));
        File.WriteAllBytes(
            Path.Combine(baseDirectory, "World", "Maps", "development", "development_0_0.adt"),
            baseAdt);
        File.WriteAllText(Path.Combine(proposals, "0_0.json"), ProposalJson());
        File.WriteAllBytes(Path.Combine(candidates, "candidates", "0_0.texture.bin"), TexturePayload());

        UnifiedApplyResult result = UnifiedMergeService.Apply(new UnifiedApplyOptions(
            proposals, baseDirectory, output, "development", "terrain.json", "fields.json", candidates));

        Assert.Equal(1, result.AdtFilesWritten);
        Assert.Empty(result.StructuralViolations ?? []);
    }

    // ---------------------------------------------------------------- fixture builders

    private static byte[] BuildStructuralAdt(
        int mcnkCount = 256, bool withMccv = false, bool withSkybox = false, bool withUnexpectedSubchunk = false)
    {
        using var stream = new MemoryStream();
        WriteChunk(stream, "MVER", new byte[] { 17, 0, 0, 0 });
        WriteChunk(stream, "MHDR", new byte[64]);

        for (int i = 0; i < mcnkCount; i++)
        {
            var mcnk = new MemoryStream();
            byte[] header = new byte[0x80];
            BinaryPrimitives.WriteUInt32LittleEndian(header.AsSpan(0x00), 0x8000u | (withMccv ? 0x40u : 0u));
            BinaryPrimitives.WriteInt32LittleEndian(header.AsSpan(0x04), i % 16);
            BinaryPrimitives.WriteInt32LittleEndian(header.AsSpan(0x08), i / 16);
            BinaryPrimitives.WriteInt32LittleEndian(header.AsSpan(0x0C), 1);
            BinaryPrimitives.WriteInt32LittleEndian(header.AsSpan(0x34), 1200 + (i % 7));
            BinaryPrimitives.WriteInt32LittleEndian(header.AsSpan(0x3C), i % 3 == 0 ? 0xA5A5 : 0);
            BinaryPrimitives.WriteSingleLittleEndian(header.AsSpan(0x68), i * 0.5f);
            BinaryPrimitives.WriteSingleLittleEndian(header.AsSpan(0x6C), i * 0.25f);
            BinaryPrimitives.WriteSingleLittleEndian(header.AsSpan(0x70), i * 0.125f);
            mcnk.Write(header);
            WriteChunk(mcnk, "MCVT", Filled(145 * 4, (byte)(i % 251)));
            WriteChunk(mcnk, "MCNR", Filled(448, (byte)(i % 253)));
            WriteChunk(mcnk, "MCSE", Filled(16, (byte)(i % 239)));
            if (withMccv)
                WriteChunk(mcnk, "MCCV", Filled(64, (byte)(i % 241)));
            if (withUnexpectedSubchunk)
                WriteChunk(mcnk, "ZZZZ", [1, 2, 3, 4]);
            WriteChunk(stream, "MCNK", mcnk.ToArray());
        }

        WriteChunk(stream, "MFBO", Filled(36, 7));
        if (withSkybox)
        {
            WriteChunk(stream, "MMDX", Encoding.ASCII.GetBytes("World\\Skybox\\sky.m2\0"));
            WriteChunk(stream, "MMID", new byte[] { 0, 0, 0, 0 });
            WriteChunk(stream, "MWMO", Encoding.ASCII.GetBytes("World\\skybox.wmo\0"));
            WriteChunk(stream, "MWID", new byte[] { 0, 0, 0, 0 });

            byte[] mddf = new byte[36];
            BinaryPrimitives.WriteUInt32LittleEndian(mddf.AsSpan(0), 0); // nameId -> sky.m2
            WriteChunk(stream, "MDDF", mddf);

            byte[] modf = new byte[64];
            BinaryPrimitives.WriteUInt32LittleEndian(modf.AsSpan(0), 0); // nameId -> skybox.wmo
            BinaryPrimitives.WriteUInt32LittleEndian(modf.AsSpan(56), 0x40000); // ShowSkybox
            WriteChunk(stream, "MODF", modf);
        }
        return stream.ToArray();
    }

    private static byte[] RemoveSubchunkFromMcnk(byte[] adt, int mcnkIndex, string tag)
    {
        var chunks = ReadChunks(adt);
        using var stream = new MemoryStream();
        int seen = 0;
        foreach ((string name, byte[] payload) in chunks)
        {
            if (name != "MCNK")
            {
                WriteChunk(stream, name, payload);
                continue;
            }
            if (seen++ != mcnkIndex)
            {
                WriteChunk(stream, name, payload);
                continue;
            }
            var filtered = new MemoryStream();
            filtered.Write(payload.AsSpan(0, 0x80));
            foreach ((string sub, byte[] subPayload) in ReadChunks(payload, 0x80))
                if (sub != tag)
                    WriteChunk(filtered, sub, subPayload);
            WriteChunk(stream, name, filtered.ToArray());
        }
        return stream.ToArray();
    }

    private static List<(string Tag, byte[] Payload)> ReadChunks(byte[] data, int start = 0)
    {
        var result = new List<(string, byte[])>();
        int position = start;
        while (position + 8 <= data.Length)
        {
            int size = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(position + 4, 4));
            if (size < 0 || position + 8 + size > data.Length)
                break;
            string tag = Encoding.ASCII.GetString(data, position, 4);
            result.Add((new string(tag.ToCharArray().Reverse().ToArray()), data.AsSpan(position + 8, size).ToArray()));
            position += 8 + size;
        }
        return result;
    }

    private static int FindNthChunk(byte[] data, string tag, int ordinal)
    {
        int seen = 0;
        int position = 0;
        while (position + 8 <= data.Length)
        {
            int size = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(position + 4, 4));
            if (size < 0 || position + 8 + size > data.Length)
                break;
            string found = Encoding.ASCII.GetString(data, position, 4);
            if (found == tag || found == new string(tag.ToCharArray().Reverse().ToArray()))
            {
                if (seen++ == ordinal)
                    return position;
            }
            position += 8 + size;
        }
        throw new InvalidOperationException($"chunk {tag}[{ordinal}] not found");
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

    private static string ProposalJson()
    {
        var file = new ThreeWayProposalFile(
            ThreeWayProposalFile.CurrentSchemaVersion,
            "development",
            new ThreeWayProposalSources(
                "base", "pm4",
                new ThreeWayDonorSource("3.0.1.8303", "Expansion01", "expansion.MPQ", "World\\Maps\\Expansion01\\Expansion01_0_0.adt"),
                "minimap"),
            "0_0",
            [
                new ThreeWayProposalItem(
                    "MTEX-0_0", UnifiedFields.Mtex, "donor", "replace",
                    new ThreeWayProposalEvidence(null, null, "identity", null), "accept")
            ]);
        return ThreeWayProposalFile.ToJson(file);
    }

    private static byte[] TexturePayload()
    {
        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, Encoding.ASCII, leaveOpen: true))
        {
            writer.Write(Encoding.ASCII.GetBytes("TX16"));
            writer.Write(1);
            writer.Write(9);
            writer.Write(Encoding.ASCII.GetBytes("new.blp\0"));
            writer.Write(0);
        }
        return stream.ToArray();
    }

    private static string FindRepoRoot()
    {
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
            if (File.Exists(Path.Combine(dir.FullName, "WowViewer.slnx")))
                return dir.FullName;
        throw new InvalidOperationException("Could not locate WowViewer.slnx above the test binary.");
    }
}
