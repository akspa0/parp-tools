using System.Buffers.Binary;
using System.Text;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Core.Tests;

/// <summary>
/// Spec 314 S5: the donor <c>height_257</c> → LK ADT patch is terrain-only and review-gated. These
/// tests pin the propose/apply gate, the non-mesh byte-identity contract, the preserved MCNK base
/// height and hole mask, the NPY reader, and run-to-run determinism. No client MPQ or machine-local
/// corpus is read; every artifact is written under <c>output/tmp</c>.
/// </summary>
public sealed class WdlDonorAdtPatchSupportTests
{
    private const int McvtFloats = 145;
    private const int McnrBytes = 448;
    private const int McnkSize = 0x80 + 8 + (McvtFloats * 4) + 8 + McnrBytes; // 1172
    private const int McvtOffset = 0x80 + 8;                                  // 136, payload-relative
    private const int McnrOffset = McvtOffset + (McvtFloats * 4) + 8;         // 724, payload-relative
    private const byte HoleMask = 0x0F;

    private const float SourceBaseHeight = 10f;

    [Fact]
    public void Propose_WritesReviewOnlyAndNoAdt()
    {
        string work = NewWorkDirectory();
        try
        {
            string adtPath = Path.Combine(work, "development_30_26.adt");
            File.WriteAllBytes(adtPath, BuildAdt(static (_, _, _) => 0f, SourceBaseHeight));
            string outDir = Path.Combine(work, "propose");

            WdlDonorAdtPatchSupport.WdlDonorPatchReview review = WdlDonorAdtPatchSupport.Propose(
                Options(adtPath, outDir), BuildLattice());

            Assert.Equal(WdlDonorAdtPatchSupport.ModePropose, review.Mode);
            Assert.Equal(WdlDonorAdtPatchSupport.DecisionPending, review.Decision);
            Assert.Equal(256, review.Chunks.Count);
            Assert.Equal(256, review.ChunksChanged);
            Assert.Equal(0, review.ChunksKept);
            Assert.True(review.NonMeshIdentity, string.Join("; ", review.NonMeshViolations));
            Assert.Empty(review.NonMeshViolations);
            Assert.Null(review.OutputAdtPath);

            Assert.True(File.Exists(Path.Combine(outDir, WdlDonorAdtPatchSupport.ReviewFileName)));
            Assert.Empty(Directory.EnumerateFiles(outDir, "*.adt", SearchOption.AllDirectories));
        }
        finally
        {
            DeleteWorkDirectory(work);
        }
    }

    [Fact]
    public void Apply_WithoutAccept_WritesNothing()
    {
        string work = NewWorkDirectory();
        try
        {
            string adtPath = Path.Combine(work, "development_30_26.adt");
            File.WriteAllBytes(adtPath, BuildAdt(static (_, _, _) => 0f, SourceBaseHeight));
            string outDir = Path.Combine(work, "apply-pending");

            WdlDonorAdtPatchSupport.Propose(Options(adtPath, outDir), BuildLattice());

            Assert.Throws<InvalidOperationException>(
                () => WdlDonorAdtPatchSupport.Apply(Options(adtPath, outDir), BuildLattice()));
            Assert.Empty(Directory.EnumerateFiles(outDir, "*.adt", SearchOption.AllDirectories));
        }
        finally
        {
            DeleteWorkDirectory(work);
        }
    }

    [Fact]
    public void Apply_WithAccept_WritesPatchedAdtAndPreservesEveryNonMeshByte()
    {
        string work = NewWorkDirectory();
        try
        {
            string adtPath = Path.Combine(work, "development_30_26.adt");
            byte[] source = BuildAdt(static (_, _, _) => 0f, SourceBaseHeight);
            File.WriteAllBytes(adtPath, source);
            string outDir = Path.Combine(work, "apply-accept");

            WdlDonorAdtPatchSupport.Propose(Options(adtPath, outDir), BuildLattice());
            WdlDonorAdtPatchSupport.WdlDonorPatchReview applied = WdlDonorAdtPatchSupport.Apply(
                Options(adtPath, outDir) with { Accept = true }, BuildLattice());

            Assert.Equal(WdlDonorAdtPatchSupport.ModeApply, applied.Mode);
            Assert.Equal(WdlDonorAdtPatchSupport.DecisionAccept, applied.Decision);
            Assert.True(applied.NonMeshIdentity, string.Join("; ", applied.NonMeshViolations));
            Assert.NotNull(applied.OutputAdtPath);
            Assert.True(File.Exists(applied.OutputAdtPath));

            byte[] patched = File.ReadAllBytes(applied.OutputAdtPath!);
            Assert.Equal(source.Length, patched.Length);

            (bool identity, List<string> violations) = WdlDonorAdtPatchSupport.VerifyNonMeshIdentity(source, patched);
            Assert.True(identity, string.Join("; ", violations));

            // MCVT/MCNR really changed, and each chunk kept its own base height and hole mask.
            int chunks = 0;
            int pos = 0;
            while (pos + 8 <= patched.Length)
            {
                int size = BinaryPrimitives.ReadInt32LittleEndian(patched.AsSpan(pos + 4, 4));
                Assert.True(size >= 0 && pos + 8 + size <= patched.Length);
                if (Encoding.ASCII.GetString(patched, pos, 4) == "KNCM")
                {
                    int data = pos + 8;
                    Assert.Equal(SourceBaseHeight, BinaryPrimitives.ReadSingleLittleEndian(patched.AsSpan(data + 0x70, 4)));
                    Assert.Equal(HoleMask, patched[data + 0x3C]);
                    chunks++;
                }
                pos += 8 + size;
            }
            Assert.Equal(256, chunks);
            Assert.True(applied.McvtChangedTotal > 0, "expected MCVT floats to change");
            Assert.True(applied.McnrChangedTotal > 0, "expected MCNR bytes to change");
        }
        finally
        {
            DeleteWorkDirectory(work);
        }
    }

    [Fact]
    public void Apply_TwoRuns_AreByteIdentical()
    {
        string work = NewWorkDirectory();
        try
        {
            string adtPath = Path.Combine(work, "development_30_26.adt");
            File.WriteAllBytes(adtPath, BuildAdt(static (_, _, _) => 0f, SourceBaseHeight));

            string firstDir = Path.Combine(work, "run-a");
            string secondDir = Path.Combine(work, "run-b");

            WdlDonorAdtPatchSupport.Propose(Options(adtPath, firstDir), BuildLattice());
            WdlDonorAdtPatchSupport.WdlDonorPatchReview first = WdlDonorAdtPatchSupport.Apply(
                Options(adtPath, firstDir) with { Accept = true }, BuildLattice());

            WdlDonorAdtPatchSupport.Propose(Options(adtPath, secondDir), BuildLattice());
            WdlDonorAdtPatchSupport.WdlDonorPatchReview second = WdlDonorAdtPatchSupport.Apply(
                Options(adtPath, secondDir) with { Accept = true }, BuildLattice());

            Assert.Equal(first.OutputAdtSha256, second.OutputAdtSha256);
            Assert.Equal(
                File.ReadAllBytes(first.OutputAdtPath!),
                File.ReadAllBytes(second.OutputAdtPath!));
        }
        finally
        {
            DeleteWorkDirectory(work);
        }
    }

    [Fact]
    public void Apply_PreservesReviewedMatchMetricsAndDescriptors()
    {
        string work = NewWorkDirectory();
        try
        {
            string adtPath = Path.Combine(work, "development_30_26.adt");
            File.WriteAllBytes(adtPath, BuildAdt(static (_, _, _) => 0f, SourceBaseHeight));
            string outDir = Path.Combine(work, "apply-metrics");

            WdlDonorAdtPatchSupport.WdlDonorPatchOptions reviewed = Options(adtPath, outDir) with
            {
                DonorDescriptor = "wdl/v1/native/donor",
                TargetDescriptor = "wdl/v1/native/target",
                MatchCenteredMaeYd = 27.5725,
                MatchAbsoluteMaeYd = 26.2312,
                MatchOffsetYd = -4.0624,
                MatchTransform = "identity",
                MatchOffsetCellX = 0,
                MatchOffsetCellY = 0,
            };

            WdlDonorAdtPatchSupport.Propose(reviewed, BuildLattice());

            // Apply deliberately omits the metrics: the review is the authority for them.
            WdlDonorAdtPatchSupport.WdlDonorPatchReview applied = WdlDonorAdtPatchSupport.Apply(
                Options(adtPath, outDir) with { Accept = true }, BuildLattice());

            Assert.Equal("wdl/v1/native/donor", applied.Inputs.DonorDescriptor);
            Assert.Equal("wdl/v1/native/target", applied.Inputs.TargetDescriptor);
            Assert.Equal(27.5725, applied.Inputs.MatchCenteredMaeYd);
            Assert.Equal(26.2312, applied.Inputs.MatchAbsoluteMaeYd);
            Assert.Equal(-4.0624, applied.Inputs.MatchOffsetYd);
            Assert.Equal("identity", applied.Inputs.MatchTransform);
            Assert.Equal(0, applied.Inputs.MatchOffsetCellX);
            Assert.Equal(0, applied.Inputs.MatchOffsetCellY);
        }
        finally
        {
            DeleteWorkDirectory(work);
        }
    }

    [Fact]
    public void VerifyNonMeshIdentity_DetectsTamperedNonMeshByte()
    {
        byte[] source = BuildAdt(static (_, _, _) => 0f, SourceBaseHeight);
        byte[] patched = (byte[])source.Clone();

        // Flip a byte inside the MCNK header (hole mask) — outside MCVT/MCNR.
        int mcnk = FindFirstMcnk(patched);
        patched[mcnk + 8 + 0x3C] ^= 0xFF;

        (bool identity, List<string> violations) = WdlDonorAdtPatchSupport.VerifyNonMeshIdentity(source, patched);
        Assert.False(identity);
        Assert.NotEmpty(violations);
    }

    [Fact]
    public void ReadHeight257Npy_RoundTripsFloat32Lattice()
    {
        string work = NewWorkDirectory();
        try
        {
            float[,] lattice = BuildLattice();
            string path = Path.Combine(work, "height_257.npy");
            File.WriteAllBytes(path, BuildNpy(lattice));

            float[,] read = WdlDonorAdtPatchSupport.ReadHeight257Npy(path);

            Assert.Equal(DonorHeight257Sampler.DenseSize, read.GetLength(0));
            Assert.Equal(DonorHeight257Sampler.DenseSize, read.GetLength(1));
            for (int y = 0; y < DonorHeight257Sampler.DenseSize; y += 16)
            {
                for (int x = 0; x < DonorHeight257Sampler.DenseSize; x += 16)
                    Assert.Equal(lattice[y, x], read[y, x]);
            }
        }
        finally
        {
            DeleteWorkDirectory(work);
        }
    }

    // ------------------------------------------------------------------ fixtures

    private static WdlDonorAdtPatchSupport.WdlDonorPatchOptions Options(string adtPath, string outDir)
    {
        Directory.CreateDirectory(outDir);
        string heightPath = Path.Combine(outDir, "height_257.npy");
        File.WriteAllBytes(heightPath, BuildNpy(BuildLattice()));

        return new WdlDonorAdtPatchSupport.WdlDonorPatchOptions
        {
            Height257Path = heightPath,
            TargetAdtPath = adtPath,
            OutputDirectory = outDir,
            Map = "development",
            Tile = "30_26",
        };
    }

    /// <summary>A smooth 257x257 lattice in yards; distinct from the flat source so MCVT changes.</summary>
    private static float[,] BuildLattice()
    {
        var lattice = new float[DonorHeight257Sampler.DenseSize, DonorHeight257Sampler.DenseSize];
        for (int y = 0; y < DonorHeight257Sampler.DenseSize; y++)
        {
            for (int x = 0; x < DonorHeight257Sampler.DenseSize; x++)
                lattice[y, x] = 100f + x + (0.5f * y);
        }
        return lattice;
    }

    private static byte[] BuildAdt(Func<int, int, int, float> relativeAt, float baseHeight)
    {
        var chunks = new List<byte[]>
        {
            Chunk("REVM", new byte[4]),
            Chunk("RDHM", new byte[64]),
        };
        for (int i = 0; i < 256; i++)
            chunks.Add(BuildMcnk(i % 16, i / 16, baseHeight, relativeAt));
        chunks.Add(Chunk("XETM", Encoding.ASCII.GetBytes("terrain-only-test")));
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
        payload[0x3C] = HoleMask;

        Encoding.ASCII.GetBytes("TVCM").CopyTo(payload, 0x80);
        BinaryPrimitives.WriteInt32LittleEndian(payload.AsSpan(0x84, 4), McvtFloats * 4);
        for (int v = 0; v < McvtFloats; v++)
            BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(McvtOffset + (v * 4), 4), relativeAt(cx, cy, v));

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

    private static int FindFirstMcnk(byte[] data)
    {
        int pos = 0;
        while (pos + 8 <= data.Length)
        {
            int size = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(pos + 4, 4));
            if (Encoding.ASCII.GetString(data, pos, 4) == "KNCM") return pos;
            pos += 8 + size;
        }
        throw new InvalidDataException("no MCNK chunk found");
    }

    /// <summary>Minimal NumPy v1.0 <c><f4</c> writer, C order, 2-D.</summary>
    private static byte[] BuildNpy(float[,] lattice)
    {
        int rows = lattice.GetLength(0);
        int cols = lattice.GetLength(1);
        string dict = $"{{'descr': '<f4', 'fortran_order': False, 'shape': ({rows}, {cols}), }}";
        int unpadded = 10 + dict.Length + 1;
        int pad = (64 - (unpadded % 64)) % 64;
        string header = dict + new string(' ', pad) + "\n";

        using var stream = new MemoryStream();
        stream.Write([0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y', 1, 0]);
        Span<byte> length = stackalloc byte[2];
        BinaryPrimitives.WriteUInt16LittleEndian(length, (ushort)header.Length);
        stream.Write(length);
        stream.Write(Encoding.ASCII.GetBytes(header));

        Span<byte> value = stackalloc byte[4];
        for (int y = 0; y < rows; y++)
        {
            for (int x = 0; x < cols; x++)
            {
                BinaryPrimitives.WriteSingleLittleEndian(value, lattice[y, x]);
                stream.Write(value);
            }
        }

        return stream.ToArray();
    }

    private static string NewWorkDirectory()
    {
        string root = FindWowViewerRoot();
        string work = Path.Combine(root, "output", "tmp", "wdl-donor-patch-tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(work);
        return work;
    }

    private static void DeleteWorkDirectory(string work)
    {
        if (Directory.Exists(work)) Directory.Delete(work, recursive: true);
    }

    private static string FindWowViewerRoot()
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
