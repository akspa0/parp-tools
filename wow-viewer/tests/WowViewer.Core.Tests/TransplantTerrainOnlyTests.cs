using System.Buffers.Binary;
using System.Text;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Core.Tests;

/// <summary>
/// Epic 311 T047 regression: <see cref="MuseumPm4MapMerger.TransplantTerrainOnly"/> must patch
/// MCVT/MCNR/BaseHeight per MCNK byte-level in place and preserve every other byte of the target
/// frame. The first implementation added the chunk-relative subchunk offsets to the header start
/// (a +16 shift), which wrote the donor's MCCV tag bytes over the target's MCNR tag and shifted
/// every height by two floats — caught by the G3s structural gate as "MCSE appeared although
/// absent in base" on all 119 mixed-base tiles.
/// </summary>
public sealed class TransplantTerrainOnlyTests
{
    // Resolved from the test DLL's bin directory (bin/Debug/net10.0).
    private const string MuseumDir = "../../../../../test_data/WoWMuseum/335-dev/World/Maps/development";
    private const string WorkDir = "../../../../../output/tmp/transplant-tests";

    [Fact]
    public void Transplant_PatchesTerrainAndPreservesFrameStructure()
    {
        Directory.CreateDirectory(WorkDir);
        string framePath = Path.Combine(WorkDir, $"frame_{Guid.NewGuid():N}.adt");
        string outPath = framePath + ".out";
        try
        {
            byte[] frame = LkAdtWriter.Build(BlankAdtFactory.CreateBlank("development", 47, 28));
            File.WriteAllBytes(framePath, frame);

            var warnings = new List<string>();
            int chunks = MuseumPm4MapMerger.TransplantTerrainOnly(
                Path.Combine(MuseumDir, "development_47_28.adt"), framePath, outPath, warnings);

            Assert.Empty(warnings);
            Assert.Equal(256, chunks);

            byte[] outBytes = File.ReadAllBytes(outPath);
            Assert.Equal(frame.Length, outBytes.Length);

            int mcnk = FindFirstMcnk(frame);
            Assert.True(mcnk > 0);
            int hdr = mcnk + 8;
            int ofsMcvt = BinaryPrimitives.ReadInt32LittleEndian(frame.AsSpan(hdr + 0x14));
            int ofsMcnr = BinaryPrimitives.ReadInt32LittleEndian(frame.AsSpan(hdr + 0x18));

            // Subchunk tags and sizes are untouched: the frame structure survives byte-level.
            Assert.Equal("TVCM", Encoding.ASCII.GetString(outBytes, mcnk + ofsMcvt, 4));
            Assert.Equal("RNCM", Encoding.ASCII.GetString(outBytes, mcnk + ofsMcnr, 4));
            Assert.Equal(
                frame.AsSpan(mcnk + ofsMcnr, 8).ToArray(),
                outBytes.AsSpan(mcnk + ofsMcnr, 8).ToArray());

            // BaseHeight (header 0x70) carries the donor's value.
            float frameBase = BinaryPrimitives.ReadSingleLittleEndian(frame.AsSpan(hdr + 0x70));
            float outBase = BinaryPrimitives.ReadSingleLittleEndian(outBytes.AsSpan(hdr + 0x70));
            Assert.NotEqual(frameBase, outBase);

            // MCVT floats changed (donor terrain, not the blank's zeros).
            Assert.NotEqual(
                frame.AsSpan(mcnk + ofsMcvt + 8, 580).ToArray(),
                outBytes.AsSpan(mcnk + ofsMcvt + 8, 580).ToArray());

            // MCNR payload changed (donor normals, not the blank's up-normals).
            Assert.NotEqual(
                frame.AsSpan(mcnk + ofsMcnr + 8, 448).ToArray(),
                outBytes.AsSpan(mcnk + ofsMcnr + 8, 448).ToArray());

            // The rebuilt file still parses through LkAdtReader with 256 chunks.
            WowViewer.Core.Maps.LkAdtData parsed = LkAdtReader.Read(outBytes, null, null, 47, 28);
            Assert.Equal(256, parsed.Chunks.Count);
        }
        finally
        {
            File.Delete(framePath);
            if (File.Exists(outPath)) File.Delete(outPath);
        }
    }

    private static int FindFirstMcnk(byte[] data)
    {
        int pos = 0;
        while (pos + 8 <= data.Length)
        {
            string tag = Encoding.ASCII.GetString(data, pos, 4);
            int size = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(pos + 4, 4));
            if (size < 0 || pos + 8 + size > data.Length)
                break;
            if (tag is "MCNK" or "KNCM")
                return pos;
            pos += 8 + size;
        }
        return -1;
    }
}
