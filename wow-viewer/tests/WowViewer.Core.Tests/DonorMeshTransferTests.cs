using System.Buffers.Binary;
using System.Text;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Core.Tests;

/// <summary>
/// Spec 307 T021/T022: the self-donor mesh transfer samples a matched development tile's 257x257
/// height lattice into the source tile's 145 MCVT positions and patches only MCVT/MCNR through the
/// existing byte-level writer. These tests pin the lattice reader, the byte-preservation contract,
/// and run-to-run determinism. No client MPQ or machine-local corpus is read.
/// </summary>
public sealed class DonorMeshTransferTests
{
    private const int McvtFloats = 145;
    private const int McnrBytes = 448;
    private const int McnkSize = 0x80 + 8 + (McvtFloats * 4) + 8 + McnrBytes; // 1172
    private const int McvtOffset = 0x80 + 8;                                  // 136, payload-relative
    private const int McnrOffset = McvtOffset + (McvtFloats * 4) + 8;         // 724, payload-relative

    private const float SourceBaseHeight = 10f;
    private const float DonorBaseHeight = 100f;

    [Fact]
    public void ReadDevelopmentAdtHeight257_PlacesSameParityVerticesAtTheirDenseCoordinates()
    {
        string work = NewWorkDirectory();
        try
        {
            string donorPath = Path.Combine(work, "development_1_2.adt");
            File.WriteAllBytes(donorPath, BuildDevelopmentAdt(DonorRelative, DonorBaseHeight));

            float[,] lattice = MuseumPm4MapMerger.ReadDevelopmentAdtHeight257(donorPath);

            Assert.Equal(DonorHeight257Sampler.DenseSize, lattice.GetLength(0));
            Assert.Equal(DonorHeight257Sampler.DenseSize, lattice.GetLength(1));

            for (int cy = 0; cy < 16; cy++)
            {
                for (int cx = 0; cx < 16; cx++)
                {
                    for (int v = 0; v < McvtFloats; v++)
                    {
                        (int lx, int ly) = DonorHeight257Sampler.McvtToLocalDense(v);
                        int gx = (cx * 16) + lx;
                        int gy = (cy * 16) + ly;
                        Assert.Equal(DonorAbsolute(gx, gy), lattice[gy, gx]);
                    }
                }
            }
        }
        finally
        {
            DeleteWorkDirectory(work);
        }
    }

    [Fact]
    public void PatchTileTerrainFromHeight257_ChangesOnlyMcvtAndMcnr()
    {
        string work = NewWorkDirectory();
        try
        {
            string sourcePath = Path.Combine(work, "development_0_0.adt");
            string donorPath = Path.Combine(work, "development_1_2.adt");
            string outPath = Path.Combine(work, "out.adt");
            File.WriteAllBytes(sourcePath, BuildDevelopmentAdt(static (_, _, _) => 0f, SourceBaseHeight));
            File.WriteAllBytes(donorPath, BuildDevelopmentAdt(DonorRelative, DonorBaseHeight));

            byte[] source = File.ReadAllBytes(sourcePath);
            float[,] donor = MuseumPm4MapMerger.ReadDevelopmentAdtHeight257(donorPath);
            var warnings = new List<string>();

            (int replaced, int kept) = MuseumPm4MapMerger.PatchTileTerrainFromHeight257(
                sourcePath, donor, outPath, warnings);

            Assert.Empty(warnings);
            Assert.Equal(256, replaced);
            Assert.Equal(0, kept);

            byte[] output = File.ReadAllBytes(outPath);
            Assert.Equal(source.Length, output.Length);

            // Every chunk's MCVT is the donor absolute height relative to the source's own base.
            int pos = 0;
            int chunks = 0;
            while (pos + 8 <= output.Length)
            {
                int size = BinaryPrimitives.ReadInt32LittleEndian(output.AsSpan(pos + 4, 4));
                Assert.True(size >= 0 && pos + 8 + size <= output.Length);
                if (Encoding.ASCII.GetString(output, pos, 4) == "KNCM")
                {
                    int data = pos + 8;
                    int cx = BinaryPrimitives.ReadInt32LittleEndian(output.AsSpan(data + 0x04, 4));
                    int cy = BinaryPrimitives.ReadInt32LittleEndian(output.AsSpan(data + 0x08, 4));
                    float baseHeight = BinaryPrimitives.ReadSingleLittleEndian(output.AsSpan(data + 0x70, 4));
                    Assert.Equal(SourceBaseHeight, baseHeight);

                    for (int v = 0; v < McvtFloats; v++)
                    {
                        (int lx, int ly) = DonorHeight257Sampler.McvtToLocalDense(v);
                        float relative = BinaryPrimitives.ReadSingleLittleEndian(
                            output.AsSpan(data + McvtOffset + (v * 4), 4));
                        Assert.Equal(DonorAbsolute((cx * 16) + lx, (cy * 16) + ly) - SourceBaseHeight, relative);
                    }
                    chunks++;
                }
                pos += 8 + size;
            }
            Assert.Equal(256, chunks);

            // MCVT and MCNR changed; every other byte is identical to the source.
            (int meshDiffs, List<int> nonMeshDiffs) = CompareMeshAndNonMesh(source, output);
            Assert.True(meshDiffs > 0, "expected MCVT/MCNR bytes to change");
            Assert.Empty(nonMeshDiffs);
        }
        finally
        {
            DeleteWorkDirectory(work);
        }
    }

    [Fact]
    public void PatchTileTerrainFromHeight257_SecondRunIsByteIdentical()
    {
        string work = NewWorkDirectory();
        try
        {
            string sourcePath = Path.Combine(work, "development_0_0.adt");
            string donorPath = Path.Combine(work, "development_1_2.adt");
            string firstPath = Path.Combine(work, "first.adt");
            string secondPath = Path.Combine(work, "second.adt");
            string repatchedPath = Path.Combine(work, "repatched.adt");
            File.WriteAllBytes(sourcePath, BuildDevelopmentAdt(static (_, _, _) => 0f, SourceBaseHeight));
            File.WriteAllBytes(donorPath, BuildDevelopmentAdt(DonorRelative, DonorBaseHeight));

            float[,] donor = MuseumPm4MapMerger.ReadDevelopmentAdtHeight257(donorPath);
            var warnings = new List<string>();

            MuseumPm4MapMerger.PatchTileTerrainFromHeight257(sourcePath, donor, firstPath, warnings);
            MuseumPm4MapMerger.PatchTileTerrainFromHeight257(sourcePath, donor, secondPath, warnings);
            MuseumPm4MapMerger.PatchTileTerrainFromHeight257(firstPath, donor, repatchedPath, warnings);

            Assert.Empty(warnings);
            byte[] first = File.ReadAllBytes(firstPath);
            Assert.Equal(first, File.ReadAllBytes(secondPath));
            Assert.Equal(first, File.ReadAllBytes(repatchedPath));
        }
        finally
        {
            DeleteWorkDirectory(work);
        }
    }

    private static float DonorAbsolute(int gx, int gy) => DonorBaseHeight + gx + (0.5f * gy);

    private static float DonorRelative(int cx, int cy, int v)
    {
        (int lx, int ly) = DonorHeight257Sampler.McvtToLocalDense(v);
        return DonorAbsolute((cx * 16) + lx, (cy * 16) + ly) - DonorBaseHeight;
    }

    /// <summary>
    /// Counts differing bytes inside MCVT/MCNR data and returns the offsets of any differing byte
    /// outside them. The synthetic layout is fixed, so the mesh regions are known exactly.
    /// </summary>
    private static (int MeshDiffs, List<int> NonMeshDiffs) CompareMeshAndNonMesh(byte[] source, byte[] output)
    {
        var nonMesh = new List<int>();
        int meshDiffs = 0;
        int pos = 0;
        while (pos + 8 <= source.Length)
        {
            int size = BinaryPrimitives.ReadInt32LittleEndian(source.AsSpan(pos + 4, 4));
            Assert.True(size >= 0 && pos + 8 + size <= source.Length);
            int data = pos + 8;
            bool isMcnk = Encoding.ASCII.GetString(source, pos, 4) == "KNCM";
            int mcvt = data + McvtOffset;
            int mcnr = data + McnrOffset;

            for (int i = 0; i < 8 + size; i++)
            {
                int at = pos + i;
                bool mesh = isMcnk
                    && ((at >= mcvt && at < mcvt + (McvtFloats * 4))
                        || (at >= mcnr && at < mcnr + McnrBytes));
                if (source[at] == output[at]) continue;
                if (mesh) meshDiffs++;
                else nonMesh.Add(at);
            }

            pos += 8 + size;
        }
        return (meshDiffs, nonMesh);
    }

    private static byte[] BuildDevelopmentAdt(Func<int, int, int, float> relativeAt, float baseHeight)
    {
        var chunks = new List<byte[]>
        {
            Chunk("REVM", new byte[4]),
            Chunk("RDHM", new byte[64]),
        };
        for (int i = 0; i < 256; i++)
            chunks.Add(BuildMcnk(i % 16, i / 16, baseHeight, relativeAt));
        return chunks.SelectMany(static c => c).ToArray();
    }

    private static byte[] BuildMcnk(int cx, int cy, float baseHeight, Func<int, int, int, float> relativeAt)
    {
        var payload = new byte[McnkSize];
        BinaryPrimitives.WriteInt32LittleEndian(payload.AsSpan(0x04, 4), cx);
        BinaryPrimitives.WriteInt32LittleEndian(payload.AsSpan(0x08, 4), cy);
        BinaryPrimitives.WriteInt32LittleEndian(payload.AsSpan(0x14, 4), McvtOffset);
        BinaryPrimitives.WriteInt32LittleEndian(payload.AsSpan(0x18, 4), McnrOffset);
        BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(0x70, 4), baseHeight);

        // MCVT subchunk header at 0x80, data at McvtOffset.
        Encoding.ASCII.GetBytes("TVCM").CopyTo(payload, 0x80);
        BinaryPrimitives.WriteInt32LittleEndian(payload.AsSpan(0x84, 4), McvtFloats * 4);
        for (int v = 0; v < McvtFloats; v++)
            BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(McvtOffset + (v * 4), 4), relativeAt(cx, cy, v));

        // MCNR subchunk header at McnrOffset - 8, data at McnrOffset (left zeroed: flat source).
        Encoding.ASCII.GetBytes("RNCM").CopyTo(payload, McnrOffset - 8);
        BinaryPrimitives.WriteInt32LittleEndian(payload.AsSpan(McnrOffset - 4, 4), McnrBytes);

        return Chunk("KNCM", payload);
    }

    private static byte[] Chunk(string tag, byte[] payload)
    {
        byte[] result = new byte[8 + payload.Length];
        Encoding.ASCII.GetBytes(tag).CopyTo(result, 0);
        BinaryPrimitives.WriteInt32LittleEndian(result.AsSpan(4, 4), payload.Length);
        Array.Copy(payload, 0, result, 8, payload.Length);
        return result;
    }

    private static string NewWorkDirectory()
    {
        string work = Path.Combine(Path.GetTempPath(), "spec307-t021-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(work);
        return work;
    }

    private static void DeleteWorkDirectory(string work)
    {
        if (Directory.Exists(work)) Directory.Delete(work, recursive: true);
    }
}
