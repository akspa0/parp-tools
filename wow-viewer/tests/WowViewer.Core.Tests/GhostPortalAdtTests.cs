using System.Buffers.Binary;
using System.Text;
using System.Text.Json;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Core.Tests;

/// <summary>Focused tests for Slice G ghost-portal ADT orchestration.</summary>
public sealed class GhostPortalAdtTests
{
    [Fact]
    public void ComputeNonMeshHash_IgnoresMcvtAndMcnrBytes()
    {
        byte[] adt = MakeAdt();
        string before = GhostPortalAdtWriter.ComputeNonMeshHash(adt);

        int mcnk = McnkOffset + (256 * 16);
        int mcvtPayload = mcnk + 8 + 0x80 + 8;
        int mcnrPayload = mcnk + 8 + 0x80 + 8 + 580 + 8;
        BinaryPrimitives.WriteSingleLittleEndian(adt.AsSpan(mcvtPayload), 1234.5f);
        adt[mcnrPayload] = 0x7F;

        Assert.Equal(before, GhostPortalAdtWriter.ComputeNonMeshHash(adt));
    }

    [Fact]
    public void ComputeNonMeshHash_DetectsNonTerrainByteChange()
    {
        byte[] adt = MakeAdt();
        string before = GhostPortalAdtWriter.ComputeNonMeshHash(adt);

        // MCNK base height at header +0x70 is outside MCVT/MCNR and must be detected.
        adt[McnkOffset + 8 + 0x70] = 0x55;

        Assert.NotEqual(before, GhostPortalAdtWriter.ComputeNonMeshHash(adt));
    }

    [Fact]
    public void WriteManifest_ProducesExpectedShape()
    {
        string dir = Path.Combine(Path.GetTempPath(), "ghost-portal-adt-tests-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            var result = MakeResult(dir);
            GhostPortalAdtWriter.WriteManifest(result, "development", "base", "pm4", null);

            using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(result.ManifestPath));
            JsonElement root = doc.RootElement;
            Assert.Equal("311-G", root.GetProperty("spec").GetString());
            Assert.Equal(59, root.GetProperty("referencedAbsentTiles").GetInt32());
            Assert.Equal(2, root.GetProperty("rebuiltTiles").GetInt32());
            Assert.Equal(1, root.GetProperty("noGeometryTiles").GetInt32());
            Assert.Equal(0, root.GetProperty("problemTiles").GetInt32());
            Assert.Contains("never a height source", root.GetProperty("heightSource").GetString());

            JsonElement tiles = root.GetProperty("tiles");
            Assert.Equal(2, tiles.GetArrayLength());
            Assert.Equal("1_2", tiles[0].GetProperty("Tile").GetString());
            Assert.Equal(7, tiles[0].GetProperty("PortalSamples").GetInt32());
            Assert.True(tiles[0].GetProperty("Rebuilt").GetBoolean());
            Assert.True(tiles[0].GetProperty("NonMeshIdentity").GetBoolean());
            Assert.Equal("9_9", root.GetProperty("noGeometryTileIds")[0].GetString());
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void WriteManifest_IsByteDeterministic()
    {
        string dir = Path.Combine(Path.GetTempPath(), "ghost-portal-adt-tests-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            var result = MakeResult(dir);
            GhostPortalAdtWriter.WriteManifest(result, "development", "base", "pm4", null);
            byte[] first = File.ReadAllBytes(result.ManifestPath);
            GhostPortalAdtWriter.WriteManifest(result, "development", "base", "pm4", null);
            byte[] second = File.ReadAllBytes(result.ManifestPath);
            Assert.Equal(first, second);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void SharedByteLevelPatch_ChangesOnlyMcvtAndMcnrOnGhostLayout()
    {
        // T013: the ghost ADT layout (MCIN + MCNK + MCVT + MCNR) must be patchable through the
        // same byte-level path used for WDL / original / MPRR terrain. No reader/writer round-trip.
        string dir = Path.Combine(Path.GetTempPath(), "ghost-portal-patch-tests-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            byte[] source = MakeAdt();
            string sourcePath = Path.Combine(dir, "development_1_2.adt");
            string outPath = Path.Combine(dir, "patched.adt");
            File.WriteAllBytes(sourcePath, source);

            string before = GhostPortalAdtWriter.ComputeNonMeshHash(source);
            var donor = new float[257, 257];
            for (int y = 0; y < 257; y++)
                for (int x = 0; x < 257; x++)
                    donor[y, x] = 10.0f;

            var warnings = new List<string>();
            (int replaced, int kept) = MuseumPm4MapMerger.PatchTileTerrainFromHeight257(
                sourcePath, donor, outPath, warnings);

            Assert.Equal(1, replaced);
            Assert.Equal(0, kept);
            byte[] patched = File.ReadAllBytes(outPath);
            Assert.Equal(before, GhostPortalAdtWriter.ComputeNonMeshHash(patched));

            int mcvtPayload = McnkOffset + (256 * 16) + 8 + 0x80 + 8;
            Assert.Equal(10.0f, BinaryPrimitives.ReadSingleLittleEndian(patched.AsSpan(mcvtPayload)));
            Assert.NotEqual(
                BinaryPrimitives.ReadSingleLittleEndian(source.AsSpan(mcvtPayload)),
                BinaryPrimitives.ReadSingleLittleEndian(patched.AsSpan(mcvtPayload)));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    private static GhostPortalAdtResult MakeResult(string dir) => new(
        dir,
        Path.Combine(dir, GhostPortalAdtWriter.ManifestFileName),
        Path.Combine(dir, "development.wdt"),
        null,
        59, 2, 1, 0, 4, 616,
        new[]
        {
            new GhostPortalAdtTile("1_2", 1, 2, "development_1_2.adt", 7, true, true, "abc", null),
            new GhostPortalAdtTile("3_4", 3, 4, "development_3_4.adt", 3, true, true, "def", null),
        },
        new[] { "9_9" },
        Array.Empty<string>());

    private const int McnkOffset = 20; // MVER(8+4) + MCIN header(8) => MCIN payload starts at 20

    /// <summary>Minimal ADT: MVER, MCIN (one MCNK), MCNK with MCVT + MCNR subchunks.</summary>
    private static byte[] MakeAdt()
    {
        const int mcinPayload = 256 * 16;
        const int mcnkHeader = 0x80;
        const int mcvtPayload = 145 * 4;
        const int mcnrPayload = 448;
        int mcnk = 8 + 4 + 8 + mcinPayload;
        int total = mcnk + 8 + mcnkHeader + 8 + mcvtPayload + 8 + mcnrPayload;
        var adt = new byte[total];

        WriteTag(adt, 0, "MVER");
        BinaryPrimitives.WriteInt32LittleEndian(adt.AsSpan(4), 4);
        BinaryPrimitives.WriteInt32LittleEndian(adt.AsSpan(8), 18);

        WriteTag(adt, 12, "MCIN");
        BinaryPrimitives.WriteInt32LittleEndian(adt.AsSpan(16), mcinPayload);
        BinaryPrimitives.WriteInt32LittleEndian(adt.AsSpan(20), mcnk);

        WriteTag(adt, mcnk, "MCNK");
        BinaryPrimitives.WriteInt32LittleEndian(adt.AsSpan(mcnk + 4), mcnkHeader + 8 + mcvtPayload + 8 + mcnrPayload);
        BinaryPrimitives.WriteInt32LittleEndian(adt.AsSpan(mcnk + 8 + 0x04), 1);
        BinaryPrimitives.WriteInt32LittleEndian(adt.AsSpan(mcnk + 8 + 0x08), 2);
        BinaryPrimitives.WriteInt32LittleEndian(adt.AsSpan(mcnk + 8 + 0x14), 8 + mcnkHeader);
        BinaryPrimitives.WriteInt32LittleEndian(adt.AsSpan(mcnk + 8 + 0x18), 8 + mcnkHeader + 8 + mcvtPayload);

        int mcvt = mcnk + 8 + mcnkHeader;
        WriteTag(adt, mcvt, "MCVT");
        BinaryPrimitives.WriteInt32LittleEndian(adt.AsSpan(mcvt + 4), mcvtPayload);
        int mcnr = mcvt + 8 + mcvtPayload;
        WriteTag(adt, mcnr, "MCNR");
        BinaryPrimitives.WriteInt32LittleEndian(adt.AsSpan(mcnr + 4), mcnrPayload);
        return adt;
    }

    private static void WriteTag(byte[] data, int offset, string tag)
    {
        byte[] reversed = Encoding.ASCII.GetBytes(tag).Reverse().ToArray();
        Array.Copy(reversed, 0, data, offset, reversed.Length);
    }
}
